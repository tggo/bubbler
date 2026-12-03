#!/usr/bin/env python3
"""Our placer vs agent-comic-kit's auto_place, on the same held-out pages, same inputs.

    python3 scripts/eval_ack.py [--pages 40] [--render 6]

Both get the same thing: the page, a script (synthetic text, speaker per line), and the speaker
already resolved by our letter() — so only *placement* is compared, not speaker matching.
agent-comic-kit expects face centres in `positions`; we hand it the head of every Magi figure in
the panel (their workflow has an agent type them in by hand; a detector is the fair stand-in).
Scored with the same metrics as eval_production.py, plus face cover and bubble overlap.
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
from bubble_placer.letter import detect_faces, head_box                     # noqa: E402
from bubble_placer.metrics import occ, rea, saliency_map       # noqa: E402
from bubble_placer.placers.heuristic import _edge_energy       # noqa: E402
from bubble_placer.schema import Sample, iou, load_samples     # noqa: E402
from bubble_placer.sources import source_of                   # noqa: E402
from eval_production import build_script                      # noqa: E402
from letter_page import letter, panels_of                     # noqa: E402
from bubble_placer import ack         # noqa: E402
from train_heatmap import split                               # noqa: E402

FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def ack_layout(page, lab, ours, rtl, faces):
    """Re-place every line of `ours` with agent-comic-kit, panel by panel. Returns
    [(index, box, tail)] in page px."""
    H, W = page.shape[:2]
    panels = panels_of(lab, H > W * 2.0)
    chars = [list(map(float, c)) for c in (lab.get("characters") or [])]
    out = []
    by_panel = collections.defaultdict(list)
    for p in ours:
        by_panel[p.panel].append(p)
    for pi, lines in by_panel.items():
        if pi >= len(panels):
            continue
        x0, y0, x1, y1 = panels[pi]
        sw, sh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        positions, spk = {}, {}
        for ci, c in enumerate(chars):
            cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            h = head_box(c, faces)
            positions[f"c{ci}"] = [((h[0] + h[2]) / 2 - x0) / sw, ((h[1] + h[3]) / 2 - y0) / sh]
        for p in lines:
            if p.speaker_box:
                best = max(positions, default=None,
                           key=lambda k: iou(list(p.speaker_box), chars[int(k[1:])]))
                if best and iou(list(p.speaker_box), chars[int(best[1:])]) > 0.5:
                    spk[p.index] = best
        size = float(np.median([p.font_px for p in lines]))
        scale = sw / 1080

        def measure_fn(kind, text, width_px, size_px):
            b = ack.Bubble(kind=kind, text=text, at=(0, 0), width=width_px, size=size_px)
            _l, _tw, _th, ex, ey = ack.measure(b, FONT, scale)
            return ex, ey

        entries = [(p.index, "narration" if p.kind == "caption" else "speech", p.text,
                    spk.get(p.index)) for p in sorted(lines, key=lambda q: q.index)]
        place = ack.auto_place(entries, int(sw), int(sh), None, "rtl" if rtl else "ltr",
                               size, scale, measure_fn, positions or None)
        for p in lines:
            pl = place.get(p.index)
            if not pl:
                continue
            kind = "narration" if p.kind == "caption" else "speech"
            ex, ey = measure_fn(kind, p.text, pl["width"] * sw, size)
            cx, cy = x0 + pl["at"][0] * sw, y0 + pl["at"][1] * sh
            tail = (x0 + pl["tail"][0] * sw, y0 + pl["tail"][1] * sh) if pl.get("tail") else None
            out.append((p.index, [cx - ex, cy - ey, cx + ex, cy + ey], tail))
    return out


def overlap_frac(b, others):
    a = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    s = 0.0
    for o in others:
        w = min(b[2], o[2]) - max(b[0], o[0])
        h = min(b[3], o[3]) - max(b[1], o[1])
        if w > 0 and h > 0:
            s += w * h
    return min(1.0, s / a)


def score(name, items, page, lab, truth, src, e, agg, faces):
    chars = [list(map(float, c)) for c in (lab.get("characters") or [])]
    heads = faces  # detected faces only: the top-45% band fallback overstates occupancy
    H, W = page.shape[:2]
    boxes = {i: b for i, b, _ in items}
    for idx, box, tail in items:
        if idx >= len(truth):
            continue
        t = truth[idx]
        d = agg[(src.key, name)]
        x0, y0, x1, y1 = (int(max(0, v)) for v in box)
        d["detail"].append(float(e[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 1.0)
        if heads:
            d["face_cov"].append(overlap_frac(box, heads))
        d["bub_ovl"].append(overlap_frac(box, [b for j, b in boxes.items() if j != idx]))
        d["off_page"].append(1.0 if box[0] < -1 or box[1] < -1 or box[2] > W + 1 or box[3] > H + 1 else 0.0)
        if t["char"] is not None and t["char"] < len(chars) and tail:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            h = head_box(chars[t["char"]], faces)
            hx, hy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
            v1, v2 = (tail[0] - cx, tail[1] - cy), (hx - cx, hy - cy)
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 > 1 and n2 > 1:
                ang = math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
                d["tail_ok"].append(1.0 if ang < 25 else 0.0)
        fake = Sample(id="x", page_id="x", panel_index=0, art_path="", raw_path="",
                      width=W, height=H, gt_box=list(box), characters=chars, source=src.key)
        sal = saliency_map(fake, e)
        L = lettererness({"face_occl": occ(box, sal), "char_occl": occ(box, sal),
                          "rea": rea(box, e), "occ": occ(box, sal)}, src.key)
        if L is not None:
            d["letterer"].append(L)


def draw(page, items, color):
    img = page.copy()
    for _i, b, t in items:
        b = [int(v) for v in b]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 255, 255), -1)
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), color, 4)
        if t:
            cv2.line(img, ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2), (int(t[0]), int(t[1])), color, 4)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--render", type=int, default=6)
    a = ap.parse_args()
    _, va = split(load_samples("data/samples.json"))
    pages = sorted({s.page_id for s in va})
    rng = random.Random(0)
    rng.shuffle(pages)
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    os.makedirs("reports/ack", exist_ok=True)
    done = 0
    for stem in pages:
        if done >= a.pages:
            break
        lp = f"data/labels/{stem}.json"
        if not os.path.exists(lp):
            continue
        lab = json.load(open(lp))
        page = cv2.imread(os.path.join("data/pages", lab["page"]))
        if page is None:
            continue
        src = source_of(stem)
        script, truth = build_script(lab, src.rtl, page.shape[0] > page.shape[1] * 2.0, rng)
        if not script or len(script["lines"]) > 8:
            continue
        try:
            ours = letter(page, lab, script, rtl=src.rtl)
            faces = detect_faces(page)
            theirs = ack_layout(page, lab, ours, src.rtl, faces)
        except Exception as ex:
            print(f"  ! {stem}: {type(ex).__name__}: {ex}", flush=True)
            continue
        if not ours:
            continue
        done += 1
        e = _edge_energy(page)
        mine = [(p.index, list(p.box), p.tail) for p in ours]
        score("ours", mine, page, lab, truth, src, e, agg, faces)
        score("ack", theirs, page, lab, truth, src, e, agg, faces)
        if done <= a.render:
            pair = np.hstack([draw(page, mine, (40, 160, 40)), draw(page, theirs, (40, 40, 220))])
            s = 1400 / pair.shape[1]
            cv2.imwrite(f"reports/ack/{done:02d}_{stem}.jpg", cv2.resize(pair, None, fx=s, fy=s),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
    cols = ("tail_ok", "letterer", "detail", "face_cov", "bub_ovl", "off_page")
    res = {}
    print(f"\n{done} held-out pages, production inputs, same speakers\n")
    print(f"{'src':<10}{'placer':<7}{'n':>5}" + "".join(f"{c:>10}" for c in cols))
    for (k, name) in sorted(agg):
        d = agg[(k, name)]
        row = {c: (float(np.mean(d[c])) if d[c] else None) for c in cols}
        row["n"] = len(d["detail"])
        res.setdefault(k, {})[name] = row
        print(f"{k:<10}{name:<7}{row['n']:>5}" + "".join(
            f"{row[c]:>10.3f}" if row[c] is not None else f"{'—':>10}" for c in cols))
    json.dump(res, open("reports/ack/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
