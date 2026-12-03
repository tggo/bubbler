#!/usr/bin/env python3
"""Score every placer on the pages the model never trained on.

Uses train_heatmap's own split so the held-out set is exactly the one the model was validated
against — evaluating a learned placer on its training pages would report memorisation as skill.
"""
from __future__ import annotations

import collections
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.metrics import score_one            # noqa: E402
from bubble_placer.placers.heuristic import REGISTRY, _edge_energy  # noqa: E402
from bubble_placer.schema import load_samples          # noqa: E402
from bubble_placer.sources import source_of            # noqa: E402
from train_heatmap import split                        # noqa: E402

KEYS = ("pct", "craft", "order_ok", "iou", "face_occl", "decoy_hit")


def main():
    samples = load_samples("data/samples.json")
    _, va = split(samples)
    print(f"held-out: {len(va)} samples / {len({s.page_id for s in va})} pages")

    names = [n for n in ("heuristic", "heatmap", "hybrid", "top-center", "random")
             if n in REGISTRY]
    placers = {}
    for n in names:
        try:
            placers[n] = REGISTRY[n]()
        except Exception as e:
            print(f"  (skipping {n}: {type(e).__name__})")
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    bysrc = collections.defaultdict(list)

    for s in va:
        art = cv2.imread(s.art_path)
        if art is None:
            continue
        e = _edge_energy(art)
        src = source_of(s.id)
        for n, p in placers.items():
            m = score_one(p.place(s, art), s, e, rtl=src.rtl)
            for k in KEYS:
                if m.get(k) is not None:
                    agg[n][k].append(m[k])
            bysrc[(n, src.key)].append(m["pct"])

    print(f"\n{'placer':<11}" + "".join(f"{k:>10}" for k in KEYS))
    for n in placers:
        print(f"{n:<11}" + "".join(
            f"{np.mean(agg[n][k]):>10.3f}" if agg[n][k] else f"{'—':>10}" for k in KEYS))

    srcs = sorted({k[1] for k in bysrc})
    print(f"\npct by source:\n{'placer':<11}" + "".join(f"{s:>10}" for s in srcs))
    for n in placers:
        print(f"{n:<11}" + "".join(
            f"{np.mean(bysrc[(n,s)]):>10.3f}" if bysrc[(n, s)] else f"{'—':>10}" for s in srcs))


if __name__ == "__main__":
    main()
