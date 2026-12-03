"""Erasing the bubbles — the step everything downstream depends on.

Whatever fills the hole leaves a signature, and a placer can score well by finding that signature
instead of reading the art. So this module is pluggable and every backend is *measured* rather
than assumed (see `scripts/leak_probe.py`).

Backends:

* ``cv2`` — Telea inpainting. Instant, no GPU, but leaves an obvious smooth smear on line art.
* ``manga`` — MangaInpaintor via ComfyUI's `LayerUtility: LaMa` node on the GPU host. Purpose-built for
  line art, and — the reason it beats SDXL here — it has **no generative prior**. An SDXL/Flux
  inpaint asked to fill a bubble-shaped hole in a comic panel will cheerfully draw a speech
  bubble, because that is what the prior says belongs there. That does not reduce the leak, it
  turns a texture leak into a semantic one, which is strictly worse.
* ``lama`` — plain LaMa through the same node; better on photographic/painted panels.

All backends take the FULL PAGE, not a panel crop: more context means a better fill, and one
network call per page instead of one per bubble.
"""
from __future__ import annotations

import io
import json
import os
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np
from PIL import Image

from .schema import Box, clip

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


def _fill_once(img: np.ndarray, text_box: Box, grow: float, tol: int):
    """One flood-fill attempt at a given ROI size.

    Returns (filled_mask, roi_origin, touches_roi_edge, filled_fraction) — the last two are what
    the caller needs to decide whether the ROI was too small (fill hit the wall) or too generous
    (fill escaped the balloon and is eating the page).
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = clip(text_box, w, h)
    bw, bh = x1 - x0, y1 - y0
    rx0 = int(max(0, x0 - bw * (grow - 1) / 2))
    ry0 = int(max(0, y0 - bh * (grow - 1) / 2))
    rx1 = int(min(w, x1 + bw * (grow - 1) / 2))
    ry1 = int(min(h, y1 + bh * (grow - 1) / 2))
    roi = img[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape[:2]
    if rh < 3 or rw < 3:
        return None, (0, 0), False, 0.0

    ff = np.zeros((rh + 2, rw + 2), np.uint8)
    # FIXED_RANGE is not optional here: without it the tolerance is measured against the
    # *neighbouring* pixel, so on the soft gradients comic colourists love the fill creeps across
    # the whole ROI and the "balloon mask" comes out a rectangle.
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    sx0, sy0 = int(x0 - rx0), int(y0 - ry0)
    sx1, sy1 = int(x1 - rx0), int(y1 - ry0)
    pad_s = max(3, int(0.04 * min(bw, bh)))
    seeds = []
    for t in (0.25, 0.5, 0.75):
        seeds += [(int(sx0 + t * (sx1 - sx0)), sy0 - pad_s),
                  (int(sx0 + t * (sx1 - sx0)), sy1 + pad_s),
                  (sx0 - pad_s, int(sy0 + t * (sy1 - sy0))),
                  (sx1 + pad_s, int(sy0 + t * (sy1 - sy0)))]
    for sx, sy in seeds:
        if 0 <= sx < rw and 0 <= sy < rh:
            try:
                cv2.floodFill(roi.copy(), ff, (sx, sy), 255, (tol,) * 3, (tol,) * 3, flags)
            except cv2.error:
                pass

    filled = ff[1:-1, 1:-1]
    filled[sy0:sy1, sx0:sx1] = 255  # the glyphs are inside the balloon but are not fill colour
    k = max(5, int(0.06 * min(bw, bh)) | 1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # "Touches the edge" is judged only on sides that are not the page border — a balloon running
    # off the page legitimately reaches the edge and must not trigger endless expansion.
    edge = False
    if ry0 > 0:
        edge |= bool(filled[0].any())
    if ry1 < h:
        edge |= bool(filled[-1].any())
    if rx0 > 0:
        edge |= bool(filled[:, 0].any())
    if rx1 < w:
        edge |= bool(filled[:, -1].any())
    return filled, (rx0, ry0), edge, float(filled.mean() / 255)


def bubble_mask(img: np.ndarray, text_box: Box, grow: float = 1.9,
                tol: int = 26, protect: list[Box] | None = None,
                max_grow: float = 6.0) -> np.ndarray:
    """Grow a *text* box into the *bubble* that contains it.

    Magi (and Manga109) annotate the text region, not the balloon. Erasing only the text leaves
    an empty balloon shell sitting in the art — a far louder signal than any inpainting artifact,
    and one that hands a placer the answer outright.

    So: flood-fill the balloon's flat interior, seeded from just outside the text box (which is
    balloon fill by construction), then dilate to take the outline stroke and any glow with it.

    The ROI bound is grown **adaptively**. A fixed 1.9x the text box is fine for a tight manga
    balloon but far too small for a webtoon balloon with wide margins, and there the fill gets
    clipped by the ROI while the outline sits outside it — leaving a clean drawn ellipse around
    the erased text. That is the same class of bug as leaving the tail: the answer, still in
    frame. So expand while the fill is hitting the ROI wall, and stop expanding the moment the
    fill starts eating the page instead (a thin or antialiased outline can leak, and on a
    white-on-white balloon there is nothing else to stop it).
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = clip(text_box, w, h)
    bw, bh = x1 - x0, y1 - y0
    out = np.zeros((h, w), np.uint8)
    if bw <= 2 or bh <= 2:
        return out

    # A balloon is bounded and not much larger than the text it holds. These caps are what stops
    # expansion from turning into a leak: on a B/W page the balloon interior and the paper are the
    # same white, so an antialiased break in the outline lets the fill escape and then every
    # further ROI expansion just feeds it more page. Judging "too big" against the ROI is useless
    # for that — the fill grows with the ROI. Judge against the TEXT BOX, which does not move.
    tb_area = bw * bh
    MAX_AREA = 12.0        # filled area, in text-box areas
    MAX_SPAN = 4.0         # filled bbox, in text-box widths/heights

    def plausible(filled):
        ys, xs = np.nonzero(filled)
        if not len(xs):
            return False
        fw = xs.max() - xs.min() + 1
        fh = ys.max() - ys.min() + 1
        return (filled.sum() / 255 <= MAX_AREA * tb_area
                and fw <= MAX_SPAN * bw and fh <= MAX_SPAN * bh)

    best = None
    g = grow
    while g <= max_grow:
        filled, origin, edge, _ = _fill_once(img, text_box, g, tol)
        if filled is None:
            break
        if not plausible(filled):
            break            # this attempt leaked; keep the last well-behaved one
        best = (filled, origin)
        if not edge:
            break            # the balloon is fully enclosed at this size — done
        g *= 1.6
    if best is None:
        # Every attempt leaked (usually a borderless caption on flat paper). Fall back to the
        # text box itself, generously padded — worse than a true balloon mask, but bounded.
        pad = 0.35 * min(bw, bh)
        box = [x0 - pad, y0 - pad, x1 + pad, y1 + pad]
        return mask_for(img.shape, [box], pad=0, dilate=int(max(9, pad)) | 1)
    filled, (rx0, ry0) = best
    ry1, rx1 = ry0 + filled.shape[0], rx0 + filled.shape[1]

    # Grow off the BALLOON's size, not the text box's. Modern digital comics ring the balloon
    # with an outer glow that is several times thicker than the outline; sized off the text box
    # the dilation stops short and leaves a bright halo exactly where the balloon was — which is
    # the giveaway the erasure exists to remove.
    ys, xs = np.nonzero(filled)
    if not len(xs):
        return out
    fw, fh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    core = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    # The outer glow is wide and fades smoothly, so a conservative dilation always leaves a
    # halo. Dilate aggressively instead, and subtract the character boxes: over flat background
    # the extra reach costs nothing, and over a character the glow is hidden by the art anyway —
    # while erasing the character would be a far worse corruption than leaving the halo.
    g = max(15, int(0.35 * min(fw, fh)) | 1)
    wide = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)), iterations=1)

    # Dilating that far unconditionally was wrong: it assumes every balloon has a glow. Golden-age
    # and manga balloons have none, and there the wide ring is just line art being destroyed —
    # measured at ~33% of the page masked on golden-age pages, which corrupts far more than it
    # hides. So keep only ring pixels that actually look like a glow: flat (a halo has almost no
    # gradient) and bright relative to the page. On hatched line art that selects nearly nothing,
    # and on a neon webtoon balloon it selects the whole halo.
    roi_img = img[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    flat = cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3),
                                          cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)), (9, 9), 0)
    ring = cv2.bitwise_and(wide, cv2.bitwise_not(core))
    is_glow = ((flat < 18) & (gray > float(np.median(gray)))).astype(np.uint8) * 255
    glow = np.maximum(filled, cv2.bitwise_and(ring, is_glow))
    # Close the halo so a speckled selection becomes one region rather than confetti.
    glow = cv2.morphologyEx(glow, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    out[ry0:ry1, rx0:rx1] = glow
    if protect:
        keep = np.zeros((h, w), np.uint8)
        for p in protect:
            x0p, y0p, x1p, y1p = (int(round(v)) for v in clip(p, w, h))
            if x1p > x0p and y1p > y0p:
                keep[y0p:y1p, x0p:x1p] = 255
        out[keep > 0] = 0
    # the balloon itself is never negotiable, protected or not
    out[ry0:ry1, rx0:rx1] = np.maximum(out[ry0:ry1, rx0:rx1], core)
    return out


def mask_for(shape: tuple[int, int], boxes: list[Box], pad: int = 3,
             dilate: int = 9) -> np.ndarray:
    """Binary mask over `boxes`, dilated with an ellipse so the seam is not a clean rectangle."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for b in boxes:
        x0, y0, x1, y1 = (int(round(v)) for v in clip(b, w, h))
        cv2.rectangle(m, (max(0, x0 - pad), max(0, y0 - pad)),
                      (min(w, x1 + pad), min(h, y1 + pad)), 255, -1)
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        m = cv2.dilate(m, k, iterations=1)
    return m


# ---------------------------------------------------------------- cv2

def _cv2_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


# ---------------------------------------------------------------- ComfyUI

def _post(path: str, obj: dict) -> dict:
    req = urllib.request.Request(COMFY + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def _upload(img: np.ndarray, name: str, gray: bool = False) -> str:
    """Upload a numpy image to ComfyUI's input dir; returns the filename it stored it under."""
    if gray:
        pil = Image.fromarray(img).convert("RGB")
    else:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    body, boundary = [], uuid.uuid4().hex
    body.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="{name}"\r\nContent-Type: image/png\r\n\r\n'.encode())
    body.append(buf.getvalue())
    body.append(f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"'
                f'\r\n\r\ntrue\r\n--{boundary}--\r\n'.encode())
    data = b"".join(body)
    req = urllib.request.Request(COMFY + "/upload/image", data=data,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["name"]


def _graph(image_name: str, mask_name: str, model: str, prefix: str) -> dict:
    """image -> LaMa(mask) -> SaveImage. The mask arrives as an image, so it is converted with
    ImageToMask on the red channel (our mask is white-on-black, so any channel works)."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "LoadImage", "inputs": {"image": mask_name}},
        "3": {"class_type": "ImageToMask", "inputs": {"image": ["2", 0], "channel": "red"}},
        "4": {"class_type": "LayerUtility: LaMa",
              "inputs": {"image": ["1", 0], "mask": ["3", 0], "lama_model": model,
                         "device": "cuda", "invert_mask": False,
                         # our mask is already dilated on the client; growing again would eat art
                         "mask_grow": 4, "mask_blur": 4}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": prefix}},
    }


def _run(graph: dict, timeout: int = 600) -> np.ndarray:
    import time
    pid = _post("/prompt", {"prompt": graph})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=30) as r:
            hist = json.loads(r.read())
        if pid in hist:
            outs = hist[pid].get("outputs", {})
            for node in outs.values():
                for im in node.get("images", []):
                    q = urllib.parse.urlencode({"filename": im["filename"],
                                                "subfolder": im.get("subfolder", ""),
                                                "type": im.get("type", "output")})
                    with urllib.request.urlopen(f"{COMFY}/view?{q}", timeout=120) as r:
                        arr = np.array(Image.open(io.BytesIO(r.read())).convert("RGB"))
                    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            raise RuntimeError(f"prompt {pid} produced no image: {hist[pid].get('status')}")
        time.sleep(0.25)
    raise TimeoutError(f"prompt {pid} timed out")


def _comfy_inpaint(img: np.ndarray, mask: np.ndarray, model: str, tag: str) -> np.ndarray:
    # Reflect-pad before sending. A balloon touching the panel/page edge is common, and there the
    # inpainter has context on one side only — it fills from the interior and smears a band along
    # the border. Padding gives it plausible context beyond the edge; the pad is cropped back off.
    src, msk = img, mask
    pad = 0
    if (mask[:1].any() or mask[-1:].any() or mask[:, :1].any() or mask[:, -1:].any()):
        pad = max(32, int(0.08 * min(img.shape[:2])))
        src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        msk = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    stamp = uuid.uuid4().hex[:8]
    iname = _upload(src, f"bp_{stamp}_img.png")
    mname = _upload(msk, f"bp_{stamp}_mask.png", gray=True)
    out = _run(_graph(iname, mname, model, f"bubbleplacer/{tag}"))
    if out.shape[:2] != src.shape[:2]:
        out = cv2.resize(out, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    if pad:
        out = out[pad:pad + img.shape[0], pad:pad + img.shape[1]]
    # Keep untouched pixels bit-identical to the original. The node re-encodes the whole image,
    # and a global re-encode is itself a signature a discriminator could pick up.
    keep = mask == 0
    out[keep] = img[keep]
    return out


# ---------------------------------------------------------------- dispatch

BACKENDS = {
    "cv2": lambda img, m: _cv2_inpaint(img, m),
    "manga": lambda img, m: _comfy_inpaint(img, m, "manga", "manga"),
    "lama": lambda img, m: _comfy_inpaint(img, m, "lama", "lama"),
}


def inpaint(img: np.ndarray, boxes: list[Box], backend: str = "cv2") -> np.ndarray:
    """Erase `boxes` from `img`. Falls back to cv2 if the GPU backend is unreachable, loudly."""
    if not boxes:
        return img
    m = mask_for(img.shape, boxes)
    fn = BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f"unknown inpaint backend {backend!r}; have {sorted(BACKENDS)}")
    try:
        return fn(img, m)
    except Exception as e:
        if backend == "cv2":
            raise
        print(f"  ! inpaint backend {backend} failed ({type(e).__name__}: {e}); using cv2",
              flush=True)
        return _cv2_inpaint(img, m)
