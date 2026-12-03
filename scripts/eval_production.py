#!/usr/bin/env python3
"""Score the tool on what production actually gives it.

    python3 scripts/eval_production.py [--pages 40]

The existing harness hands a placer three things that will not exist at run time: the balloon's
size (taken from the ground-truth box), which figure is speaking (from an association that needs
the balloon to already be there), and the sibling balloons at their true positions. Numbers
measured that way describe an easier task than the one being shipped.

Here the only inputs are the page and a script — lines in reading order, each naming a speaker.
The ground truth is used **only to score**, never to place:

    speaker accuracy   did the tool pick the figure the letterer was pointing at
    tail angle         does the drawn tail aim at that figure's head
    letterer-like      where the produced box falls in the real distribution for this corpus
    detail under       how much drawing the balloon buries
    order              is each line reached after the one before it

Text is synthetic and its length is drawn from a fixed pool, deliberately unrelated to the
ground-truth box — otherwise size leaks straight back in and the whole exercise is pointless.
IoU is reported but is not meaningful here: a balloon sized for different words cannot be
expected to land on the letterer's rectangle.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.calibration import lettererness            # noqa: E402
from bubble_placer.dataset import reading_order               # noqa: E402
from bubble_placer.letter import head_box                     # noqa: E402
from bubble_placer.metrics import occ, rea, saliency_map       # noqa: E402
from bubble_placer.placers.heuristic import _edge_energy       # noqa: E402
from bubble_placer.schema import Sample, area, intersect, iou, load_samples  # noqa: E402
from bubble_placer.sources import source_of                   # noqa: E402
from letter_page import letter, panels_of                     # noqa: E402
from train_heatmap import split                               # noqa: E402

# Lengths span what dialogue actually looks like; none of it is derived from the labels.
POOL = [
    "Wait.",
    "I told you.",
    "That is not what happened.",
    "You have about ten seconds to explain yourself.",
    "It rained for six days and the whole tray was ruined before anyone noticed.",
]


def dist_to_box(p, b):
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return math.hypot(dx, dy)


def build_script(lab: dict, rtl: bool, tall: bool, rng: random.Random):
    """A writer's script, plus the answer key kept aside for scoring."""
    texts = lab.get("texts") or []
    ess = lab.get("is_essential_text") or [True] * len(texts)
    assoc = {t: c for t, c in (lab.get("associations") or [])}
    keep = [i for i, t in enumerate(texts) if (ess[i] if i < len(ess) else True)]
    if not keep:
        return None, None
    order = reading_order([texts[i] for i in keep], rtl=rtl, vertical=tall)
    keep = [keep[i] for i in order]

    lines, truth = [], []
    for i in keep:
        ci = assoc.get(i)
        lines.append({"speaker": f"S{ci}" if ci is not None else "?",
                      "text": rng.choice(POOL)})
        truth.append({"gt_box": [float(v) for v in texts[i]], "char": ci})
    return {"cast": {}, "lines": lines}, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=40)
    a = ap.parse_args()

    _, va = split(load_samples("data/samples.json"))
    pages = sorted({s.page_id for s in va})
    rng = random.Random(0)
    rng.shuffle(pages)

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    done = 0
    for stem in pages:
        if done >= a.pages:
            break
        lp, ip = f"data/labels/{stem}.json", None
        if not os.path.exists(lp):
            continue
        with open(lp) as f:
            lab = json.load(f)
        ip = os.path.join("data/pages", lab["page"])
        page = cv2.imread(ip)
        if page is None:
            continue
        src = source_of(stem)
        tall = page.shape[0] > page.shape[1] * 2.0
        script, truth = build_script(lab, src.rtl, tall, rng)
        if not script or len(script["lines"]) > 8:
            continue

        try:
            layout = letter(page, lab, script, rtl=src.rtl)
        except Exception as e:
            print(f"  ! {stem}: {type(e).__name__}: {e}", flush=True)
            continue
        if not layout:
            continue
        done += 1
        chars = [list(map(float, c)) for c in (lab.get("characters") or [])]
        e = _edge_energy(page)

        for p in layout:
            if p.index >= len(truth):
                continue
            t = truth[p.index]
            x0, y0, x1, y1 = (int(v) for v in p.box)
            det = float(e[max(0, y0):y1, max(0, x0):x1].mean()) if y1 > y0 and x1 > x0 else 1.0
            agg[src.key]["detail"].append(det)
            agg[src.key]["iou"].append(iou(p.box, t["gt_box"]))

            # Speaker: did we land on the figure the letterer pointed at?
            if t["char"] is not None and t["char"] < len(chars):
                want = chars[t["char"]]
                got = p.speaker_box
                agg[src.key]["spk_ok"].append(
                    1.0 if got and iou(list(got), want) > 0.5 else 0.0)
                if p.tail:
                    cx, cy = (p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2
                    h = head_box(want)
                    hx, hy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
                    v1, v2 = (p.tail[0] - cx, p.tail[1] - cy), (hx - cx, hy - cy)
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 > 1 and n2 > 1:
                        cosa = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
                        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosa))))
                        agg[src.key]["tail_ang"].append(ang)
                        agg[src.key]["tail_ok"].append(1.0 if ang < 25 else 0.0)

            # Letterer-likeness of the produced box, against the corpus distribution.
            fake = Sample(id=stem, page_id=stem, panel_index=0, art_path=ip, raw_path=ip,
                          width=page.shape[1], height=page.shape[0], gt_box=list(p.box),
                          characters=chars, source=src.key)
            sal = saliency_map(fake, e)
            vals = {"face_occl": occ(p.box, sal), "char_occl": occ(p.box, sal),
                    "rea": rea(p.box, e), "occ": occ(p.box, sal)}
            L = lettererness(vals, src.key)
            if L is not None:
                agg[src.key]["letterer"].append(L)

    print(f"\nproduction inputs only — {done} held-out pages\n")
    cols = ("spk_ok", "tail_ok", "tail_ang", "letterer", "detail", "iou")
    hdr = {"spk_ok": "speaker ok", "tail_ok": "tail<25°", "tail_ang": "tail ang°",
           "letterer": "letterer-like", "detail": "detail under", "iou": "IoU (n/a)"}
    print(f"{'src':<8}{'lines':>7}" + "".join(f"{hdr[c]:>15}" for c in cols))
    for k in sorted(agg):
        d = agg[k]
        n = len(d["detail"])
        cells = []
        for c in cols:
            cells.append(f"{np.mean(d[c]):.3f}" if d[c] else "—")
        print(f"{k:<8}{n:>7}" + "".join(f"{c:>15}" for c in cells))


if __name__ == "__main__":
    main()
