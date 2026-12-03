#!/usr/bin/env python3
"""Put one balloon train on a page, aimed at the detected face.

    python3 scripts/train_page.py page.png "Hey," "second beat" "third beat" --out out.png
    python3 scripts/train_page.py page.png "One whole speech, split into beats." --out out.png

Placement is a plain search over the train's bounding box: cheap where the art is flat, banned
on the face, pulled toward the speaker's mouth. Not the full letter_page placer — this is the
drawing on a real page, so it can be judged by eye before being wired into the script format.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bubble_placer.letter import detect_faces, mouth_of          # noqa: E402
from bubble_placer.placers.heuristic import best_window          # noqa: E402
from bubble_placer.beats import split_beats                       # noqa: E402
from bubble_placer.train import aim_tail, bounds, draw_train, layout_train, shift  # noqa: E402


def person_mask_for(page: np.ndarray):
    """SAM3 silhouette via ComfyUI (BP_COMFY), or None when it cannot be had."""
    from PIL import Image
    from bubble_placer.person_mask import person_mask
    return person_mask(Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)))


DEFAULT_FONT = os.path.join(ROOT, "assets", "fonts", "GloriaHallelujah.ttf")


def letter_train(page: np.ndarray, beats: list[str], size: float = 40.0, split: str = "auto",
                 max_chars: int = 64, font: str = DEFAULT_FONT, faces=None, person=None,
                 log=print, mouth=None, keep_off=(), below=None):
    """One train on one page. Returns (train, info) — info carries what an eval checks.

    mouth: the speaker's mouth in px, when the caller already resolved who speaks (the service
    does); faces then are only the boxes to keep off, and the largest is not taken as speaker.
    keep_off: px boxes already lettered on the page (the panel's other balloons).
    below: px y the train must not rise above — the centre of the lowest line read before it.
    Western order reads top down, so a train above an earlier line reads before it."""
    H, W = page.shape[:2]
    # Sized the service's way, not by the reference's 2.3% of page width: that reference is a
    # close-up with no face in frame, and its ratio set this page's type at 31px — half of what
    # the rest of the pipeline letters the same page with, and visibly too small beside the face.
    from bubble_placer.panel import MIN_SIZE, MAX_SIZE
    px = int(round(min(MAX_SIZE, max(MIN_SIZE, size)) * W / 1080))
    # Several beats are the writer's own split. One is a whole speech: `auto` leaves it alone
    # while it fits one block and breaks it, unasked, once it does not; `on` always breaks at
    # the pauses, `off` never does.
    if len(beats) > 1 or split == "off":
        beats = list(beats)
    elif split == "on" or len(beats[0]) > max_chars or "\n\n" in beats[0].strip():
        beats = split_beats(beats[0], max_chars=max_chars)
    else:
        beats = list(beats)
    log("beats: " + " | ".join(beats))
    # Where the art is busy, the face, the pull toward the mouth, the page edge — computed once,
    # then every candidate layout is placed on the same surface so their costs compare.
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = cv2.GaussianBlur(e, (0, 0), 6)
    cost = e / max(1e-6, float(np.percentile(e, 99)))
    if faces is None:
        faces = detect_faces(page)
    face = None
    if faces:
        if mouth is None:
            face = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            mouth = mouth_of(face)
        else:     # the speaker's own face: the one the mouth sits in, if any
            face = next((f for f in faces if f[0] <= mouth[0] <= f[2] and f[1] <= mouth[1] <= f[3]),
                        None)
        for f in faces:
            pad = 0.15 * (f[2] - f[0])
            cost[int(max(0, f[1] - pad)):int(f[3] + pad),
                 int(max(0, f[0] - pad)):int(f[2] + pad)] += 25
    if below is not None and below > 0:
        cost[:int(min(H, below))] += 25
    for b in keep_off:
        cost[int(max(0, b[1])):int(b[3]), int(max(0, b[0])):int(b[2])] += 25
    if mouth is not None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cost += 0.8 * np.hypot((xx - mouth[0]) / W, (yy - mouth[1]) / H)
    # Bodies are soft, faces hard — the service's split (panel.py). Without this the cheapest
    # flat region on the page was her bare midriff, and the train went there: skin has no edges.
    if person is None:
        person = person_mask_for(page)
    if person is not None:
        cost += 3.0 * (cv2.resize(person, (W, H)) > 127).astype(np.float32)
    else:
        log("  ! no person mask (SAM3 unreachable at BP_COMFY) — bodies are not avoided")
    m = int(0.03 * W)                     # keep off the page edge
    cost[:m] += 25
    cost[-m:] += 25
    cost[:, :m] += 25
    cost[:, -m:] += 25

    # Proportions. A train is budgeted against the page the way the reference sits on its own:
    # fill 6.4% of the page and 36% of its height there, so ours may take at most 8.5% and 42%
    # (eval_train holds 9% / 45%). At each type size, every wrap width and every arrangement is
    # tried — a column, a staircase, a right-step every second or third block — at every type
    # size down to 70%, and the one that sits cheapest on the page wins, smaller type paying a
    # little for being smaller. Past 70% the train is too long for the page, and the eval says
    # so rather than the letters quietly shrinking to nothing.
    n = len(beats) - 1
    patterns = {
        "column": ["down"] * n,
        "stairs": ["right" if j % 2 == 0 else "down" for j in range(n)],
        "stairs2": ["down" if j % 2 == 0 else "right" for j in range(n)],
        "third": ["right" if j % 3 == 2 else "down" for j in range(n)],
    }
    # Candidates are compared on a quarter-size surface (box sums scale, rankings hold); the
    # winner is placed on the full one below. Full size for 64 candidates took 95s per eval.
    small = cv2.resize(cost, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    best, fallback = None, None
    for k in (1.0, 0.9, 0.8, 0.7):
        for chars in (16, 20, 24, 28):
            for name, steps in patterns.items():
                cand = layout_train(beats, font, int(round(px * k)), chars=chars, steps=steps)
                bx = bounds(cand)
                cw, ch = bx[2] - bx[0], bx[3] - bx[1]
                fill = sum((q.box[2] - q.box[0]) * (q.box[3] - q.box[1])
                           for q in cand.blocks) / (W * H)
                # If nothing fits, the least-bad train still has to be on the page: smallest
                # fill among those inside it. Picking the shortest put a staircase 2500px wide
                # onto a 1344px page.
                if k == 0.7 and cw < 0.92 * W and ch < 0.92 * H \
                        and (fallback is None or fill < fallback[0]):
                    fallback = (fill, cand, name)
                if cw >= 0.6 * W or ch > 0.42 * H or fill > 0.085:
                    continue
                cx_, cy_, csc = best_window(small, int(cw / 4), int(ch / 4))
                # Smaller type pays for itself: 0.1 per 10% shrink. Taking the first size where
                # anything fitted put a 40px train on her midriff when a 35px one fitted on the
                # empty wall beside her.
                csc += 1.0 * (1.0 - k)
                if best is None or csc < best[0]:
                    best = (csc, cand, name)
    if best is None and fallback is None:     # not even the smallest fits inside the page
        fallback = (0, layout_train(beats, font, int(round(px * 0.7)), chars=28), "column")
    _, t, arrangement = best or (None, fallback[1], fallback[2])
    if best is None:
        log("type: the train does not fit this page at any arrangement down to 70% type")
    elif t.font_px != px:
        log(f"type: {px}px would not fit the train on the page — set at {t.font_px}px")
    px = t.font_px
    # The reference's 222 grey suits its saturated red; on a pale page it reads as dirty.
    # Lift the fill toward the page's own light tone instead of a fixed grey.
    light = np.percentile(page.reshape(-1, 3), 90, axis=0)[::-1]
    t.fill = tuple(int(round(0.85 * 245 + 0.15 * float(c))) for c in light)
    bx = bounds(t)
    tw, th = int(bx[2] - bx[0]), int(bx[3] - bx[1])
    x, y, sc = best_window(cost, tw, th)
    t = shift(t, x - bx[0], y - bx[1])
    if mouth:
        aim_tail(t, mouth, reach=px * 1.4, longest=px * 5, gap=px * 0.8)
    log(f"font {px}px, train {tw}x{th} at ({x},{y}), cost {sc:.3f}, "
        f"faces {[[round(v) for v in f] for f in faces]}")
    return t, {"px": px, "beats": beats, "face": face, "mouth": mouth, "cost": sc,
               "person": person, "cost_map": cost,
               "arrangement": arrangement, "fits": best is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("beats", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--font", default=DEFAULT_FONT)
    ap.add_argument("--split", choices=("auto", "on", "off"), default="auto",
                    help="break one speech into beats: auto = only once it outgrows a block")
    ap.add_argument("--max-chars", type=int, default=64,
                    help="one block's budget in characters (reference: 61 in four lines)")
    ap.add_argument("--size", type=float, default=40.0,
                    help="font px at a 1080-wide page, scaled to this one — the service's "
                         "convention (bubble_placer/panel.py), clamped to the same 16-56")
    a = ap.parse_args()
    page = cv2.imread(a.page)
    if page is None:
        raise SystemExit(f"cannot read {a.page}")
    t, _ = letter_train(page, a.beats, a.size, a.split, a.max_chars, a.font)
    cv2.imwrite(a.out, draw_train(page, t))


if __name__ == "__main__":
    main()
