#!/usr/bin/env python3
"""Measure what a real tail looks like, so one can be drawn rather than detected.

    python3 scripts/tail_stats.py

Detecting tails turned out to be the wrong problem: morphology and flood-fill emit a tail for
every balloon including the ones that have none, so they carry no information. Drawing the tail
instead makes it a rendering parameter — but only if we know the parameters, and those have to
come from letterers rather than from taste.

Each label already carries the three things needed to link them up: the balloon (a text box), the
tail box (via text_tail), and the speaker (via associations). From that triple:

    reach       tip distance from the balloon edge, in balloon widths
    base        tail width where it meets the balloon, in balloon widths
    aim         how far the tip stops short of the speaker's head, as a fraction of the gap
    side        does the tail leave the balloon on the side facing the speaker

Reported per corpus, because these are drawing conventions and conventions differ — golden-age
tails are short and blunt, webtoon tails are long and thin, and averaging the two describes
neither.
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from bubble_placer.sources import source_of   # noqa: E402


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def far_corner(box, frm):
    """Corner of `box` furthest from point `frm` — the tail's tip."""
    return max(((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])),
               key=lambda p: (p[0] - frm[0]) ** 2 + (p[1] - frm[1]) ** 2)


def near_corner(box, frm):
    return min(((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])),
               key=lambda p: (p[0] - frm[0]) ** 2 + (p[1] - frm[1]) ** 2)


def head_of(char):
    """Top 45% of a character box — the region a tail actually aims into."""
    return [char[0], char[1], char[2], char[1] + 0.45 * (char[3] - char[1])]


def dist_to_box(p, b):
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return math.hypot(dx, dy)


def main():
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for lp in glob.glob("data/labels/*.json"):
        if "_status" in lp:
            continue
        with open(lp) as f:
            lab = json.load(f)
        texts = lab.get("texts") or []
        tails = lab.get("tails") or []
        chars = lab.get("characters") or []
        t2t = {a: b for a, b in (lab.get("text_tail") or [])}
        t2c = {a: b for a, b in (lab.get("associations") or [])}
        src = source_of(os.path.basename(lp)[:-5]).key

        for ti, bb in enumerate(texts):
            if ti not in t2t or t2t[ti] >= len(tails):
                continue
            tb = tails[t2t[ti]]
            bw = max(1.0, bb[2] - bb[0])
            bh = max(1.0, bb[3] - bb[1])
            bc = centre(bb)
            tip = far_corner(tb, bc)
            attach = near_corner(tb, bc)

            # Reach: how far past the balloon edge the tip travels.
            agg[src]["reach"].append(dist_to_box(tip, bb) / bw)
            # Base: the tail's extent at the balloon end. Its box is axis-aligned, so the shorter
            # side is the better estimate of the width where it attaches.
            agg[src]["base"].append(min(tb[2] - tb[0], tb[3] - tb[1]) / bw)
            agg[src]["aspect_bal"].append(bw / bh)

            if ti in t2c and t2c[ti] < len(chars):
                head = head_of(chars[t2c[ti]])
                hc = centre(head)
                gap = max(1.0, dist_to_box(bc, head))
                # Aim: 0 means the tip lands on the head, 1 means it never leaves the balloon.
                agg[src]["aim"].append(dist_to_box(tip, head) / gap)
                # Side: is the attachment point on the half of the balloon facing the speaker?
                v = (hc[0] - bc[0], hc[1] - bc[1])
                a = (attach[0] - bc[0], attach[1] - bc[1])
                dot = v[0] * a[0] + v[1] * a[1]
                agg[src]["side_ok"].append(1.0 if dot > 0 else 0.0)

    keys = ("reach", "base", "aim", "side_ok")
    print(f"{'corpus':<8}{'tails':>7}{'reach':>18}{'base':>18}{'aim':>18}{'side':>8}")
    print(f"{'':<8}{'':>7}{'(balloon widths)':>18}{'(balloon widths)':>18}{'(0=on the head)':>18}")
    for src in sorted(agg):
        d = agg[src]
        n = len(d["reach"])
        cells = []
        for k in keys[:3]:
            v = np.array(d[k])
            cells.append(f"{np.median(v):.2f} ±{np.percentile(v,75)-np.percentile(v,25):.2f}")
        side = np.mean(d["side_ok"]) if d["side_ok"] else float("nan")
        print(f"{src:<8}{n:>7}" + "".join(f"{c:>18}" for c in cells) + f"{side:>8.2f}")

    out = {}
    for src, d in agg.items():
        out[src] = {k: {"median": float(np.median(d[k])),
                        "p25": float(np.percentile(d[k], 25)),
                        "p75": float(np.percentile(d[k], 75)),
                        "n": len(d[k])}
                    for k in keys if d[k]}
    os.makedirs("variants", exist_ok=True)
    with open("variants/tail_geometry.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\n-> variants/tail_geometry.json")


if __name__ == "__main__":
    main()
