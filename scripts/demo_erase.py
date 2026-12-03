#!/usr/bin/env python3
"""Erase the balloons from one page with every backend and lay the results out side by side.

    python3 scripts/demo_erase.py demo/pages/<page>.jpg demo/labels/<page>.json [backends]

Produces demo/<stem>__<backend>.jpg plus demo/<stem>__compare.jpg.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bubble_placer.inpaint import BACKENDS, bubble_mask, mask_for, _cv2_inpaint  # noqa: E402


def label(img, text, h=46):
    bar = np.full((h, img.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text, (14, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 240, 240), 2,
                cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    page, lab_path = sys.argv[1], sys.argv[2]
    backends = (sys.argv[3].split(",") if len(sys.argv) > 3 else ["cv2", "manga", "lama"])
    out_dir = os.path.dirname(page).replace("/pages", "")
    stem = os.path.splitext(os.path.basename(page))[0]

    img = cv2.imread(page)
    lab = json.load(open(lab_path))
    texts = lab["texts"]
    print(f"{stem}: {img.shape[1]}x{img.shape[0]}, {len(texts)} text boxes")

    protect = lab.get("characters") or []
    mask = np.zeros(img.shape[:2], np.uint8)
    for tb in texts:
        mask = np.maximum(mask, bubble_mask(img, tb, protect=protect))
    if lab.get("tails"):
        mask = np.maximum(mask, mask_for(img.shape, lab["tails"], pad=2, dilate=15))
    print(f"mask covers {100*mask.mean()/255:.1f}% of the page")

    shots = [label(img, "original"),
             label(cv2.addWeighted(img, 0.55,
                                   cv2.applyColorMap(mask, cv2.COLORMAP_HOT), 0.45, 0),
                   "balloon mask (+tails, glow, char-protect)")]

    for b in backends:
        fn = BACKENDS[b]
        try:
            out = fn(img, mask)
        except Exception as e:
            print(f"  ! {b}: {type(e).__name__}: {e}")
            continue
        cv2.imwrite(os.path.join(out_dir, f"{stem}__{b}.jpg"), out,
                    [cv2.IMWRITE_JPEG_QUALITY, 94])
        shots.append(label(out, f"erased - {b}"))
        print(f"  {b}: ok")

    cmp_path = os.path.join(out_dir, f"{stem}__compare.jpg")
    cv2.imwrite(cmp_path, np.hstack(shots), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"-> {cmp_path}")


if __name__ == "__main__":
    main()
