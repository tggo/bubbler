"""Turn Magi page labels into training/eval samples.

The core trick of this project: **the label is free**. A published comic already contains a
letterer's answer to "where should this bubble go" — the bubble's own position. So we take the
page, erase the bubble, and ask a placer to put it back. Ground truth is where it was.

The catch is that erasing leaves a trace. cv2 inpainting on a white bubble on busy line art
produces a smooth blob that a model can learn to find, and then it is detecting our inpainter,
not composing a page. Mitigations here:

  * inpaint radius is small and the mask is dilated, so the seam is not a clean rectangle;
  * `--decoy` fills N random non-bubble rectangles per panel through the *same* inpaint path, so
    "smooth blob" stops being evidence of a bubble;
  * `evaluate.py` reports a decoy-confusion number — if a placer picks decoys as often as it
    picks true spots, it is cheating on the artifact rather than reading the art.

That last one is the honest check and it should be run before believing any model's IoU.
"""
from __future__ import annotations

import json
import os
import random
import zlib

import cv2
import numpy as np
from PIL import Image

from .schema import Box, Sample, area, center, clip, intersect, shift
from .sources import source_of

MIN_PANEL = 220        # px; tiny panels have no room to place anything
MAX_BUBBLE_FRAC = 0.45  # a "bubble" covering half the panel is a splash-page title, not dialogue
MIN_BUBBLE_FRAC = 0.004


def _inside(box: Box, panel: Box, need: float = 0.85) -> bool:
    """Is `box` mostly inside `panel`? Bubbles hanging into the gutter are skipped."""
    a = area(box)
    return a > 0 and intersect(box, panel) / a >= need


def erase(img: np.ndarray, boxes: list[Box], pad: int = 3) -> np.ndarray:
    """Inpaint `boxes` away. Mask is dilated with an irregular kernel so the seam is not a rectangle."""
    if not boxes:
        return img
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for b in boxes:
        x0, y0, x1, y1 = (int(round(v)) for v in clip(b, w, h))
        cv2.rectangle(mask, (max(0, x0 - pad), max(0, y0 - pad)), (min(w, x1 + pad), min(h, y1 + pad)), 255, -1)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def _decoys(panel_w: int, panel_h: int, avoid: list[Box], n: int, rng: random.Random) -> list[Box]:
    """Random boxes of bubble-ish size that do NOT overlap real bubbles — the anti-cheat control."""
    out: list[Box] = []
    for _ in range(n * 12):
        if len(out) >= n:
            break
        bw = rng.uniform(0.12, 0.30) * panel_w
        bh = bw * rng.uniform(0.5, 1.1)
        if bw >= panel_w or bh >= panel_h:
            continue
        x = rng.uniform(0, panel_w - bw)
        y = rng.uniform(0, panel_h - bh)
        b = [x, y, x + bw, y + bh]
        if any(intersect(b, a) > 0 for a in avoid + out):
            continue
        out.append(b)
    return out


def scroll_windows(lab: dict) -> list[Box]:
    """Sampling units for a vertical webtoon strip.

    A webtoon is not a grid of panels. Frames are often absent entirely, and balloons legitimately
    sit in the whitespace *between* art blocks — so panel-based sampling both drops most of the
    dialogue and misrepresents the decision the letterer actually made. The real unit is what the
    reader sees at once: a window of the strip.

    One window per dialogue balloon, centred on it, so every balloon gets a sample framed the way
    a reader would encounter it. Overlap between windows is expected and harmless: each sample is
    scored independently.
    """
    W, H = lab["width"], lab["height"]
    wh = min(H, int(W * 1.3))
    texts = lab.get("texts") or []
    ess = lab.get("is_essential_text") or [True] * len(texts)
    out: list[Box] = []
    for ti, tb in enumerate(texts):
        if ti < len(ess) and not ess[ti]:
            continue
        cy = (tb[1] + tb[3]) / 2
        y0 = max(0.0, min(H - wh, cy - wh / 2))
        box = [0.0, y0, float(W), y0 + wh]
        # Collapse near-duplicate windows so two balloons a few pixels apart do not produce two
        # nearly identical samples that then double-count in the metric.
        if any(abs(b[1] - box[1]) < wh * 0.25 for b in out):
            continue
        out.append(box)
    return out or [[0, 0, W, min(H, wh)]]


def reading_order(boxes: list[Box], rtl: bool, vertical: bool) -> list[int]:
    """Sort balloon indices into the order a reader meets them.

    Magi's own ordering cannot be used. `sort_texts_within_panel` is manga-specific — right to
    left — so on Western pages it comes out reversed; measured against it, the letterer appeared
    to violate reading order 83% of the time on golden-age pages. And the windowed pass for tall
    strips merges duplicate detections with NMS sorted by area, which destroys ordering entirely:
    on webtoon the "previous line" was effectively random.

    vertical (webtoon): pure top-to-bottom, there are no rows.
    otherwise: group into rows by a band on the vertical centres, then left-to-right within a row
    (right-to-left for manga).
    """
    if not boxes:
        return []
    cys = [(b[1] + b[3]) / 2 for b in boxes]
    if vertical:
        return sorted(range(len(boxes)), key=lambda i: cys[i])

    heights = [max(1.0, b[3] - b[1]) for b in boxes]
    band = 0.6 * (sum(heights) / len(heights))
    idx = sorted(range(len(boxes)), key=lambda i: cys[i])
    rows: list[list[int]] = []
    for i in idx:
        if rows and abs(cys[i] - cys[rows[-1][0]]) <= band:
            rows[-1].append(i)
        else:
            rows.append([i])
    out: list[int] = []
    for row in rows:
        cx = lambda i: (boxes[i][0] + boxes[i][2]) / 2      # noqa: E731
        out += sorted(row, key=lambda i: -cx(i) if rtl else cx(i))
    return out


def build_page(label_path: str, pages_dir: str, out_dir: str, decoy: int = 2, seed: int = 0,
               clean_dir: str | None = None) -> list[Sample]:
    """Cut one page into samples.

    With `clean_dir`, the erased page produced by `clean.py` is used (balloon-shaped masks,
    tails, glow, and a real inpainter) and panels are simply cropped from it. Without it, the
    legacy path inpaints each panel crop with cv2 — kept only as a no-GPU fallback.
    """
    with open(label_path) as f:
        lab = json.load(f)

    img_path = os.path.join(pages_dir, lab["page"])
    if not os.path.exists(img_path):
        return []
    page = cv2.imread(img_path)
    if page is None:
        return []

    stem0 = os.path.splitext(lab["page"])[0]
    clean_page_img, clean_decoys = None, []
    if clean_dir:
        man_p = os.path.join(clean_dir, f"{stem0}.json")
        if not os.path.exists(man_p):
            return []
        with open(man_p) as f:
            man = json.load(f)
        clean_page_img = cv2.imread(man["clean"])
        if clean_page_img is None or clean_page_img.shape[:2] != page.shape[:2]:
            return []
        clean_decoys = man.get("decoys") or []

    stem = os.path.splitext(lab["page"])[0]
    src = source_of(stem)
    panels = lab.get("panels") or [[0, 0, lab["width"], lab["height"]]]
    if src.key == "wt":
        panels = scroll_windows(lab)
    texts: list[Box] = lab.get("texts") or []
    chars: list[Box] = lab.get("characters") or []
    faces: list[Box] = lab.get("faces") or []   # Manga109 only; Magi labels have no face class
    tails: list[Box] = lab.get("tails") or []
    essential = lab.get("is_essential_text") or [True] * len(texts)
    speaker_of = {t: c for t, c in (lab.get("associations") or [])}
    tail_of = {t: c for t, c in (lab.get("text_tail") or [])}

    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(zlib.crc32(f"{seed}:{stem}".encode()))  # see clean.py
    samples: list[Sample] = []

    for pi, pb in enumerate(panels):
        px0, py0, px1, py1 = (int(round(v)) for v in clip(pb, lab["width"], lab["height"]))
        pw, ph = px1 - px0, py1 - py0
        if pw < MIN_PANEL or ph < MIN_PANEL:
            continue

        mine = [ti for ti, tb in enumerate(texts)
                if _inside(tb, pb) and (essential[ti] if ti < len(essential) else True)]
        # Panels with no dialogue teach nothing about placement; panels with a wall of text are
        # usually narration-heavy splash pages with no real choice to make.
        if not mine or len(mine) > 4:
            continue

        local_texts = {ti: shift(texts[ti], -px0, -py0) for ti in mine}
        keep = [ti for ti in mine
                if MIN_BUBBLE_FRAC <= area(local_texts[ti]) / (pw * ph) <= MAX_BUBBLE_FRAC]
        if not keep:
            continue

        crop_raw = page[py0:py1, px0:px1].copy()
        if clean_page_img is not None:
            crop_art = clean_page_img[py0:py1, px0:px1].copy()
            decoy_boxes = [shift(d, -px0, -py0) for d in clean_decoys
                           if intersect(d, pb) > 0.5 * area(d)]
        else:
            # Legacy no-GPU path. Erase EVERY text box overlapping the panel, not just the kept
            # ones: a caption clipped by the panel edge is not a valid target, but leaving half of
            # it in the crop still tells the placer "lettering lives here".
            all_local = [shift(texts[ti], -px0, -py0) for ti in range(len(texts))
                         if _inside(texts[ti], pb, need=0.15)]
            decoy_boxes = _decoys(pw, ph, all_local, decoy, rng)
            crop_art = erase(crop_raw, all_local + decoy_boxes)

        raw_p = os.path.join(out_dir, f"{stem}_p{pi:02d}_raw.jpg")
        art_p = os.path.join(out_dir, f"{stem}_p{pi:02d}_art.jpg")
        cv2.imwrite(raw_p, crop_raw, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(art_p, crop_art, [cv2.IMWRITE_JPEG_QUALITY, 92])

        local_chars = [shift(c, -px0, -py0) for c in chars if _inside(c, pb, need=0.4)]
        local_faces = [shift(c, -px0, -py0) for c in faces if _inside(c, pb, need=0.4)]

        # Re-sort into reading order ourselves — Magi's order is manga-specific and, on windowed
        # strips, not an order at all. Position in the script is an input, not the answer: a
        # letterer knows the line order before deciding where anything goes.
        keep = [keep[i] for i in reading_order([local_texts[t] for t in keep],
                                               rtl=src.rtl, vertical=(src.key == "wt"))]
        for oi, ti in enumerate(keep):
            gt = local_texts[ti]
            prev = local_texts[keep[oi - 1]] if oi > 0 else None
            spk = None
            if ti in speaker_of and speaker_of[ti] < len(chars):
                cb = chars[speaker_of[ti]]
                if _inside(cb, pb, need=0.3):
                    spk = shift(cb, -px0, -py0)
            tail_pt = None
            if ti in tail_of and tail_of[ti] < len(tails):
                # Magi's `tails` are bounding boxes of the whole tail SHAPE. Its centre sits
                # midway along the tail, not at the tip — using it put the "tail point" on a
                # character's chest instead of the mouth, and every tail rule was then fitted to
                # that wrong target. The tip is the corner of that box furthest from the balloon.
                tb_local = shift(tails[tail_of[ti]], -px0, -py0)
                bx, by = center(gt)
                tail_pt = max(
                    ((tb_local[0], tb_local[1]), (tb_local[2], tb_local[1]),
                     (tb_local[0], tb_local[3]), (tb_local[2], tb_local[3])),
                    key=lambda p: (p[0] - bx) ** 2 + (p[1] - by) ** 2)

            samples.append(Sample(
                id=f"{stem}_p{pi:02d}_t{ti:02d}",
                page_id=stem,
                panel_index=pi,
                art_path=art_p,
                raw_path=raw_p,
                width=pw,
                height=ph,
                gt_box=[round(v, 1) for v in gt],
                other_gt_boxes=[[round(v, 1) for v in local_texts[t]] for t in keep if t != ti],
                characters=[[round(v, 1) for v in c] for c in local_chars],
                faces=[[round(v, 1) for v in c] for c in local_faces],
                source=lab.get("source") or source_of(stem).key,
                speaker=[round(v, 1) for v in spk] if spk else None,
                text="",
                n_chars=0,
                order_index=oi,
                prev_box=[round(v, 1) for v in prev] if prev else None,
                gt_tail=[round(v, 1) for v in tail_pt] if tail_pt else None,
                decoys=[[round(v, 1) for v in d] for d in decoy_boxes],
            ))

    return samples


def build_all(labels_dir: str, pages_dir: str, out_dir: str, decoy: int = 2,
              clean_dir: str | None = None) -> list[Sample]:
    out: list[Sample] = []
    for name in sorted(os.listdir(labels_dir)):
        if not name.endswith(".json") or name.startswith("_"):
            continue
        try:
            out += build_page(os.path.join(labels_dir, name), pages_dir, out_dir, decoy=decoy,
                              clean_dir=clean_dir)
        except Exception as e:
            print(f"  ! {name}: {e}", flush=True)
    return out
