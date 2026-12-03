#!/usr/bin/env python3
"""Measure erase quality against a real original, which no real comic can provide.

    python3 scripts/erase_truth.py [--n 60] [--backends cv2,lama]

Every number we have about the erase so far is indirect. `leak_probe` asks "is the erasure
detectable", which is a proxy: it cannot say whether the fill is *right*, only whether it is
distinguishable. It cannot be more than that on real comics, because the page under the balloon
does not exist — the balloon was always there.

Generated art gives us the one thing the real corpus never can: the page before the balloon. So

    clean generated panel                    <- the truth
      + composite a balloon at a known spot
    lettered panel                           <- stands in for a real comic
      -> the actual pipeline: YOLO balloon segmentation -> mask -> inpaint
    restored panel                           <- compare against the truth

which yields a reconstruction error in pixels rather than an AUC, and localises where the erase
fails: the balloon body, its outline, or the tail.

Caveat worth keeping in view: a composited balloon is a clean geometric shape and is easier to
segment than one an artist drew into the art. The reconstruction error is therefore a lower
bound — the real corpus is harder than this.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from bubble_placer.bubbleseg import balloon_instances       # noqa: E402
from bubble_placer.inpaint import BACKENDS                  # noqa: E402
from bubble_placer.render import draw_bubble                # noqa: E402

OUT = os.path.join(ROOT, "variants", "erase_truth")
LINES = [
    "I TOLD YOU THIS WOULD HAPPEN.",
    "WAIT. DO YOU HEAR THAT?",
    "IT'S BEEN THREE DAYS.",
    "DON'T TOUCH ANYTHING.",
    "THAT'S NOT WHAT I MEANT.",
]


def panels_from(strip: str) -> list[np.ndarray]:
    im = cv2.imread(strip)
    if im is None:
        return []
    h, w = im.shape[:2]
    n = max(1, round(w / h))
    return [im[:, i * (w // n):(i + 1) * (w // n)] for i in range(n)]


def place_balloon(panel: np.ndarray, rng: np.random.Generator):
    """Composite a balloon somewhere plausible and return (lettered, true_mask)."""
    h, w = panel.shape[:2]
    bw = int(w * rng.uniform(0.30, 0.46))
    bh = int(bw * rng.uniform(0.42, 0.62))
    x = int(rng.uniform(0.04, 0.96 - bw / w) * w)
    y = int(rng.uniform(0.03, 0.35) * h)          # balloons sit high, as letterers put them
    box = [x, y, x + bw, y + bh]
    tail = (x + bw * rng.uniform(0.25, 0.75), y + bh + h * rng.uniform(0.06, 0.16))
    lettered = draw_bubble(panel, box, str(rng.choice(LINES)), tail)

    # The true mask is exactly the pixels the composite changed — no detector involved, so this
    # is the real answer the pipeline is being scored against.
    diff = np.abs(lettered.astype(np.int16) - panel.astype(np.int16)).max(2)
    true_mask = (diff > 6).astype(np.uint8) * 255
    true_mask = cv2.morphologyEx(true_mask, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return lettered, true_mask, box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--backends", default="cv2,lama")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)

    strips = sorted(glob.glob("comics/*_s1*.png"))
    panels: list[tuple[str, np.ndarray]] = []
    for s in strips:
        for i, p in enumerate(panels_from(s)):
            panels.append((f"{os.path.basename(s)[:-4]}_p{i}", p))
    rng.shuffle(panels)
    panels = panels[: a.n]
    print(f"{len(strips)} strips -> {len(panels)} panels tested")

    backends = [b for b in a.backends.split(",") if b in BACKENDS]
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    rows = []

    for i, (pid, clean) in enumerate(panels, 1):
        lettered, true_mask, box = place_balloon(clean, rng)

        # The pipeline as it actually runs: detect the balloon, build the mask from that.
        inst = balloon_instances(lettered)
        pred_mask = np.zeros(true_mask.shape, np.uint8)
        for m in inst:
            pred_mask = np.maximum(pred_mask, m)
        if pred_mask.any():
            pred_mask = cv2.dilate(pred_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        tm, pm = true_mask > 0, pred_mask > 0
        inter = int((tm & pm).sum())
        rec = {"id": pid,
               "mask_recall": inter / max(1, int(tm.sum())),
               "mask_iou": inter / max(1, int((tm | pm).sum()))}

        for b in backends:
            try:
                restored = BACKENDS[b](lettered, pred_mask)
            except Exception as e:
                print(f"  ! {pid} {b}: {type(e).__name__}")
                continue
            # Error only where the balloon actually was: elsewhere both images are identical by
            # construction and averaging over the whole panel would hide the failure.
            sel = tm
            err = float(np.abs(restored[sel].astype(np.int16)
                               - clean[sel].astype(np.int16)).mean())
            mse = float(((restored[sel].astype(np.float32)
                          - clean[sel].astype(np.float32)) ** 2).mean())
            psnr = 10 * np.log10(255.0 ** 2 / max(1e-6, mse))
            stats[b]["mae"].append(err)
            stats[b]["psnr"].append(psnr)
            rec[b] = {"mae": round(err, 2), "psnr": round(psnr, 2)}
            if i <= 6:
                strip = np.hstack([clean, lettered, restored])
                cv2.imwrite(os.path.join(OUT, f"{pid}__{b}.jpg"), strip,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        stats["_mask"]["recall"].append(rec["mask_recall"])
        stats["_mask"]["iou"].append(rec["mask_iou"])
        rows.append(rec)
        if i % 10 == 0:
            print(f"  {i}/{len(panels)}", flush=True)

    json.dump(rows, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(f"\nballoon detection vs the true composite mask:")
    print(f"  recall {np.mean(stats['_mask']['recall']):.3f}   IoU {np.mean(stats['_mask']['iou']):.3f}")
    print(f"\nreconstruction against the real original, inside the balloon area:")
    print(f"  {'backend':<8}{'MAE':>9}{'PSNR dB':>10}")
    for b in backends:
        if stats[b]["mae"]:
            print(f"  {b:<8}{np.mean(stats[b]['mae']):>9.2f}{np.mean(stats[b]['psnr']):>10.2f}")


if __name__ == "__main__":
    main()
