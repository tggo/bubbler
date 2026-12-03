#!/usr/bin/env python3
"""Read a comic's balloon style off a lettered reference page.

    python3 scripts/measure_style.py refs/ghost_gf.png [--out styles.json]

Emits a style table that a script file can carry, so `letter_page.py` draws balloons that belong
to the comic instead of the house default. A page usually holds more than one style — a ghost
lettered in dark slate beside a human lettered in white — so they come back clustered and keyed
`s0`, `s1`, … in order of how many balloons each covers. Assign them to speakers in the script:

    {"cast": {...},
     "styles": { ... pasted from here ... },
     "speaker_styles": {"GHOST": "s1"},
     "lines": [...]}

The page this reads must already be lettered. That is the point: the reference is the answer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from bubble_placer.bubbleseg import balloon_instances   # noqa: E402
from bubble_placer.style import measure_page            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    img = cv2.imread(a.page)
    if img is None:
        raise SystemExit(f"cannot read {a.page}")
    masks = balloon_instances(img)
    if not masks:
        raise SystemExit("no balloons found — is this page lettered?")
    styles, readings = measure_page(img, masks)

    print(f"{os.path.basename(a.page)}: {len(readings)} balloons, {len(styles)} styles\n")
    for r in readings:
        print(f"  {str([round(v) for v in r['box']]):<28} fill {str(r['fill']):<18} "
              f"ink {str(r['ink']):<18} stroke {r['stroke']:>3} ({r['stroke_frac']:.4f})  "
              f"wobble {r['wobble']:.3f}")
    print()
    table = {}
    for i, s in enumerate(styles):
        key = "default" if i == 0 else f"s{i}"
        table[key] = s.as_dict()
        print(f"  {key:<8} n={s.n}  fill={s.fill}  ink={s.ink}  text={s.text_ink}  "
              f"stroke_frac={s.stroke_frac:.4f}  wobble={s.wobble:.3f}")

    if a.out:
        with open(a.out, "w") as f:
            json.dump({"styles": table}, f, indent=1)
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
