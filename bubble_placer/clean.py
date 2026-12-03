"""Page-level erasure: build the mask, erase, cache the result.

Split out of `dataset.py` for three reasons:

* one network call per page instead of one per panel, and the inpainter sees full context;
* the mask is a first-class artifact — `scripts/leak_probe.py` needs to know exactly which
  pixels are synthetic in order to measure how detectable they are;
* results are cached, so switching backends or rebuilding panels costs nothing.

**Decoy shapes are copied from real balloons.** An earlier version drew decoys as rectangles,
which quietly defeats the control: a discriminator (or a placer) could separate "synthetic
rectangle" from "synthetic balloon" on outline shape alone and go right on cheating. Decoys are
now real balloon masks from the same page, translated to empty space, so shape carries no
information about which region held a bubble.
"""
from __future__ import annotations

import json
import os
import random
import zlib

import cv2
import numpy as np

from .inpaint import bubble_mask, inpaint, mask_for
from .schema import Box, clip, intersect


def _components(mask: np.ndarray) -> list[tuple[np.ndarray, Box]]:
    """Split a mask into per-balloon (patch, bbox) pairs."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 64:
            continue
        out.append(((lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255,
                    [float(x), float(y), float(x + w), float(y + h)]))
    return out


def _place_decoys(shape: tuple[int, int], parts: list[tuple[np.ndarray, Box]],
                  avoid: list[Box], panels: list[Box], n: int,
                  rng: random.Random) -> tuple[np.ndarray, list[Box]]:
    """Stamp `n` copies of real balloon shapes into empty space inside panels."""
    h, w = shape[:2]
    out = np.zeros((h, w), np.uint8)
    boxes: list[Box] = []
    if not parts or not panels:
        return out, boxes
    for _ in range(n * 25):
        if len(boxes) >= n:
            break
        patch, bb = parts[rng.randrange(len(parts))]
        ph, pw = patch.shape
        panel = panels[rng.randrange(len(panels))]
        px0, py0, px1, py1 = clip(panel, w, h)
        if px1 - px0 <= pw + 4 or py1 - py0 <= ph + 4:
            continue
        x = rng.randrange(int(px0), int(px1 - pw))
        y = rng.randrange(int(py0), int(py1 - ph))
        box = [float(x), float(y), float(x + pw), float(y + ph)]
        if any(intersect(box, a) > 0 for a in avoid + boxes):
            continue
        region = out[y:y + ph, x:x + pw]
        out[y:y + ph, x:x + pw] = np.maximum(region, patch)
        boxes.append(box)
    return out, boxes


def balloon_masks_for(img: np.ndarray, texts: list[Box], chars: list[Box],
                      essential: list[bool] | None = None) -> tuple[np.ndarray, int]:
    """Page-wide erase mask for every balloon, plus how many text boxes a balloon was found for.

    Primary source is the YOLO segmentation model, which returns the balloon's actual pixels. The
    flood-fill remains only as a per-text fallback, because a detector that misses a balloon
    would otherwise leave it — lettering and all — sitting in the "erased" art.

    Not every text box should get a balloon: SFX and burned-in captions have none, and running
    the flood-fill on them is actively harmful — on flat art it escapes, hits its guard and
    returns a large padded box, which is how a single sound effect ended up masking a fifth of a
    webtoon strip. Non-dialogue text gets a tight box instead: it still must not survive the
    erase (leftover lettering says "text belongs here"), but it is not a balloon and must not be
    treated as one.
    """
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.uint8)
    matched = 0
    try:
        from .bubbleseg import balloon_instances
        inst = balloon_instances(img)
    except Exception as e:
        print(f"  ! balloon segmentation unavailable ({type(e).__name__}: {e}); flood-fill only",
              flush=True)
        inst = []

    for ti, tb in enumerate(texts):
        x0, y0, x1, y1 = (int(round(v)) for v in clip(tb, w, h))
        if x1 <= x0 or y1 <= y0:
            continue
        is_dialogue = essential[ti] if essential and ti < len(essential) else True
        # The balloon for this line is the instance covering most of its text box.
        best, best_cov = None, 0.0
        for m in inst:
            cov = float(np.count_nonzero(m[y0:y1, x0:x1])) / ((x1 - x0) * (y1 - y0))
            if cov > best_cov:
                best, best_cov = m, cov
        if best is not None and best_cov > 0.5:
            out = np.maximum(out, best)
            matched += 1
        elif is_dialogue:
            out = np.maximum(out, bubble_mask(img, tb, protect=chars))
        else:
            pad = 0.25 * min(x1 - x0, y1 - y0)
            out = np.maximum(out, mask_for(img.shape, [[x0 - pad, y0 - pad, x1 + pad, y1 + pad]],
                                           pad=0, dilate=11))

    # A thin dilation closes the antialiased rim the segmentation stops just inside of; without
    # it a one-or-two-pixel outline survives the erase, which is exactly the giveaway to avoid.
    if out.any():
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    return out, matched


def clean_page(label_path: str, pages_dir: str, out_dir: str, backend: str = "lama",
               decoy: int = 2, seed: int = 0) -> dict | None:
    """Erase every balloon (plus decoys) from one page. Returns a manifest, or None if skipped.

    Cached: if the cleaned page and its manifest already exist, nothing is recomputed.
    """
    with open(label_path) as f:
        lab = json.load(f)
    stem = os.path.splitext(lab["page"])[0]
    os.makedirs(out_dir, exist_ok=True)
    clean_p = os.path.join(out_dir, f"{stem}.jpg")
    mask_p = os.path.join(out_dir, f"{stem}_mask.png")
    man_p = os.path.join(out_dir, f"{stem}.json")
    if os.path.exists(clean_p) and os.path.exists(man_p) and os.path.exists(mask_p):
        with open(man_p) as f:
            return json.load(f)

    img = cv2.imread(os.path.join(pages_dir, lab["page"]))
    if img is None:
        return None

    texts: list[Box] = lab.get("texts") or []
    chars: list[Box] = lab.get("characters") or []
    panels: list[Box] = lab.get("panels") or [[0, 0, lab["width"], lab["height"]]]
    if not texts:
        return None

    real, matched = balloon_masks_for(img, texts, chars, lab.get("is_essential_text"))
    # Tails are a separate Magi class and are NOT inside the text box. Left unmasked they survive
    # the erase as a bare spike pointing at the speaker — which is not merely an artifact, it is
    # the answer: it marks both that a balloon was here and who was talking.
    tails: list[Box] = lab.get("tails") or []
    if tails:
        real = np.maximum(real, mask_for(img.shape, tails, pad=2, dilate=15))

    # zlib.crc32, not hash(): Python randomises string hashing per process, so hash()-seeded
    # decoys land somewhere different on every run. That silently made the cv2 and lama passes
    # use different masks — the two sides of the leak comparison were not the same experiment,
    # and no run was reproducible.
    rng = random.Random(zlib.crc32(f"{seed}:{stem}".encode()))
    parts = _components(real)
    decoy_mask, decoy_boxes = _place_decoys(
        img.shape, parts, [list(t) for t in texts], panels, decoy * max(1, len(panels)), rng)

    mask = np.maximum(real, decoy_mask)
    if not mask.any():
        return None
    out, used = _apply(img, mask, backend, tag=stem)

    cv2.imwrite(clean_p, out, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(mask_p, mask)
    man = {"page": lab["page"], "clean": clean_p, "mask": mask_p,
           "decoys": [[round(v, 1) for v in b] for b in decoy_boxes],
           "backend": used, "requested": backend,
           # how many of the page's text boxes got a real segmented balloon vs a flood-fill
           # fallback — a page dominated by fallbacks has a lower-quality erase and the leak
           # numbers should be readable per this.
           "seg_matched": matched, "n_texts": len(texts)}
    with open(man_p, "w") as f:
        json.dump(man, f)
    return man


def _apply(img: np.ndarray, mask: np.ndarray, backend: str, tag: str = "") -> tuple[np.ndarray, str]:
    """inpaint() takes boxes and builds its own mask; here the mask is already balloon-shaped.

    Returns the image AND the backend that actually produced it. A GPU timeout under contention
    silently drops a page to cv2, and recording the requested backend rather than the real one
    puts a cv2 page inside the lama sample — which is exactly the comparison the leak measurement
    exists to make. The manifest must record what happened, not what was asked for.
    """
    from .inpaint import BACKENDS, _cv2_inpaint
    fn = BACKENDS[backend]
    try:
        return fn(img, mask), backend
    except Exception as e:
        if backend == "cv2":
            raise
        print(f"  ! {tag}: {backend} failed ({type(e).__name__}: {e}); cv2 fallback", flush=True)
        return _cv2_inpaint(img, mask), "cv2"


def clean_all(labels_dir: str, pages_dir: str, out_dir: str, backend: str = "lama",
              decoy: int = 2) -> int:
    names = sorted(n for n in os.listdir(labels_dir)
                   if n.endswith(".json") and not n.startswith("_"))
    ok = 0
    for i, name in enumerate(names, 1):
        try:
            if clean_page(os.path.join(labels_dir, name), pages_dir, out_dir,
                          backend=backend, decoy=decoy):
                ok += 1
        except Exception as e:
            print(f"  ! {name}: {type(e).__name__}: {e}", flush=True)
        if i % 10 == 0:
            print(f"  {i}/{len(names)} ({ok} cleaned)", flush=True)
    return ok


__all__ = ["clean_page", "clean_all", "mask_for"]
