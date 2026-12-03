#!/usr/bin/env python3
"""Draw our balloon train over a reference one and measure how far apart they are.

    python3 scripts/train_ref.py ref.jpg --out DIR

The reference is a lettered page with a train (four blocks, three necks, one tail). Its balloon
is segmented as the low-saturation light region, erased by inpainting, and ours is drawn in its
place with the same text and block boxes. Outputs:

    side.png     reference | ours, cropped to the train, 2x
    overlay.png  reference outline red, ours green, on the reference
    printed      mask IoU, and per-row width error

The geometry below was measured off the reference mask (row-by-row runs); the point is to check
that the *drawing* matches when the layout is right, before any placement logic is involved.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bubble_placer.train import Block, Train, draw_train, page_mask  # noqa: E402

CROP = (280, 80, 650, 525)      # x0, y0, x1, y1 around the reference train

REF = Train(
    blocks=[
        Block([301, 108, 373, 175], ["HI,"], radius=30, font_px=30),
        Block([317, 198, 546, 326], ["I ADMIT THAT", "WHILE TRYING ON", "MY COLLARS TO",
                                     "MAKE THE DRAWIGS,"], radius=20),
        Block([300, 350, 511, 400], ["I PLAYED AROUND", "A BIT."], radius=20),
        Block([431, 424, 636, 515], ["PUTTING THEM ON", "TURNS ME ON", "INSTANTLY!!!"],
              radius=22),
    ],
    necks=[(356.5, 10), (404, 10), (479.5, 8)],
    tail=((316, 90), (314, 116), (330, 110)),
    font=os.path.join(ROOT, "assets", "fonts", "GloriaHallelujah.ttf"),
    font_px=19,
)


def ref_mask(img: np.ndarray) -> np.ndarray:
    """The reference train's fill as 0/1, text holes filled."""
    x0, y0, x1, y1 = CROP
    c = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    m = ((hsv[..., 1] < 40) & (g > 150)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    m = m | (1 - ff)
    full = np.zeros(img.shape[:2], np.uint8)
    full[y0:y1, x0:x1] = m
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = cv2.imread(a.ref)
    if img is None:
        raise SystemExit(f"cannot read {a.ref}")
    rm = ref_mask(img)
    # Erase the reference balloon, outline included, so ours is drawn on bare art.
    hole = cv2.dilate(rm, np.ones((9, 9), np.uint8))
    bare = cv2.inpaint(img, hole * 255, 7, cv2.INPAINT_TELEA)
    ours = draw_train(bare, REF)
    om = page_mask(REF, (img.shape[1], img.shape[0])) > 127

    inter = np.logical_and(om, rm > 0).sum()
    union = np.logical_or(om, rm > 0).sum()
    print(f"mask IoU {inter / union:.3f}  (ours {om.sum()} px, ref {int(rm.sum())} px)")

    x0, y0, x1, y1 = CROP
    side = np.hstack([img[y0:y1, x0:x1], np.full((y1 - y0, 6, 3), 255, np.uint8),
                      ours[y0:y1, x0:x1]])
    cv2.imwrite(os.path.join(a.out, "side.png"), cv2.resize(side, None, fx=2, fy=2))
    ov = img.copy()
    for m, col in ((rm > 0, (0, 0, 255)), (om, (0, 255, 0))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, col, 1)
    cv2.imwrite(os.path.join(a.out, "overlay.png"),
                cv2.resize(ov[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
