#!/usr/bin/env python3
"""Render what happens under the hood, step by step, for one panel and one script.

    python3 scripts/explain.py PANEL SCRIPT.json OUT_DIR [--strip STRIP.png MAGI.json]

Writes one JPEG per step into OUT_DIR plus steps.json (what each step found, in numbers).
It runs the real service path (bubble_placer.panel.letter_panel) once and records along the way:
nothing here re-implements placement. The candidate costs come from ack.TRACE, the train's cost
surface from letter_train's own info.

Person silhouettes need SAM3 on ComfyUI at BP_COMFY; without it the step says "fallback".
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from bubble_placer import ack, panel                      # noqa: E402
import train_page                                         # noqa: E402

GREEN, RED, YELLOW, CYAN = (80, 200, 80), (60, 60, 230), (0, 210, 255), (230, 200, 40)


def save(out_dir, name, img_bgr, width=1000):
    h, w = img_bgr.shape[:2]
    if w > width:
        img_bgr = cv2.resize(img_bgr, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, name), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return name


def heat(base_bgr, values, alpha=0.6):
    """values HxW 0..1 -> base dimmed, values coloured on top (turbo)."""
    v = np.clip(values, 0, 1)
    col = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dim = (base_bgr * 0.35).astype(np.uint8)
    return cv2.addWeighted(dim, 1 - alpha, col, alpha, 0)


def thick(w):
    return max(2, w // 300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--strip", nargs=2, metavar=("STRIP", "MAGI_JSON"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sc = json.load(open(a.script))
    im = Image.open(a.panel).convert("RGB")
    src = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    H, W = src.shape[:2]
    t = thick(W)
    steps = []

    # 0. A whole strip is cut into panels first (Magi, precomputed: it runs on a GPU).
    if a.strip:
        strip = cv2.imread(a.strip[0])
        mg = json.load(open(a.strip[1]))
        v = strip.copy()
        for n, p in enumerate(mg["panels"]):
            x0, y0, x1, y1 = map(int, p)
            cv2.rectangle(v, (x0, y0), (x1, y1), YELLOW, 8)
        for c in mg.get("characters", []):
            x0, y0, x1, y1 = map(int, c)
            cv2.rectangle(v, (x0, y0), (x1, y1), CYAN, 5)
        steps.append({"id": "strip", "img": save(a.out, "00_strip.jpg", v, 1400),
                      "found": {"panels": len(mg["panels"]), "characters": len(mg.get("characters", []))}})

    steps.append({"id": "input", "img": save(a.out, "01_input.jpg", src)})

    # 1. Faces (YOLOv8 face model) and the mouth point under each.
    det = panel.detect(src)
    v = src.copy()
    for (mx, my), r in det:
        cv2.rectangle(v, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), GREEN, t)
        cv2.circle(v, (int(mx * W), int(my * H)), 3 * t, RED, -1)
    steps.append({"id": "faces", "img": save(a.out, "02_faces.jpg", v),
                  "found": {"faces": len(det)}})

    # 2. Who speaks: each `at` hint snaps to the nearest face.
    faces = [m for m, _ in det]
    pts = panel.resolve_speakers(sc["lines"], faces)
    v = src.copy()
    for ln, p in zip(sc["lines"], pts):
        if ln.get("at") and p:
            ax, ay = ln["at"][0] * W, ln["at"][1] * H
            cv2.arrowedLine(v, (int(ax), int(ay)), (int(p[0] * W), int(p[1] * H)), YELLOW, t, tipLength=0.15)
            cv2.circle(v, (int(ax), int(ay)), 4 * t, YELLOW, t)
            cv2.putText(v, ln["speaker"], (int(ax) + 6 * t, int(ay) - 4 * t), cv2.FONT_HERSHEY_SIMPLEX,
                        t * 0.6, YELLOW, t)
    steps.append({"id": "speakers", "img": save(a.out, "03_speakers.jpg", v)})

    # 3. Person silhouettes (SAM3) — bodies are a soft obstacle.
    from bubble_placer.person_mask import person_mask
    pm = person_mask(im)
    if pm is not None:
        pm = cv2.resize(pm, (W, H))
        col = (src * 0.25).astype(np.uint8)          # everything that is not a person, dimmed
        col[pm > 127] = (0.5 * src[pm > 127] + 0.5 * np.array(CYAN)).astype(np.uint8)
        steps.append({"id": "people", "img": save(a.out, "04_people.jpg", col),
                      "found": {"person_share": round(float((pm > 127).mean()), 3)}})
    else:
        steps.append({"id": "people", "img": None, "found": {"mode": "fallback (SAM3 unreachable)"}})

    # 4. Busy art: edge density. Flat walls are cheap, hands and props are not.
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    k = min(1.0, 512 / max(H, W))
    small = cv2.resize(g, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)
    edges = (cv2.Canny(small, 60, 160) > 0).astype(np.float32)
    dens = cv2.blur(edges, (15, 15)) / 0.25
    steps.append({"id": "busy", "img": save(a.out, "05_busy.jpg", heat(src, cv2.resize(dens, (W, H))))})

    # 5. Run the real thing, recording every candidate centre the ack placer scored.
    ack.TRACE = []
    caught = {}
    real = train_page.letter_train

    def spy(*args, **kw):
        tr, info = real(*args, **kw)
        caught.update(info=info, kw=kw, page=args[0].copy())
        return tr, info
    train_page.letter_train = spy
    out, lay = panel.letter_panel(im, sc["lines"], placer=sc.get("placer", "ack"), font=sc.get("font"),
                                  people=pm if pm is not None else False)
    train_page.letter_train = real
    trace, ack.TRACE = ack.TRACE, None

    # Cost surface per ordinary line: the cheapest candidate at each centre (over widths).
    lines_rest = [ln for ln in sc["lines"] if not panel.wants_train(ln)]
    for i, ln in enumerate(lines_rest):
        pts_i = [(cx, cy, c) for idx, _wi, cx, cy, c in trace if idx == i]
        if not pts_i:
            continue
        xs = sorted({p[0] for p in pts_i}); ys = sorted({p[1] for p in pts_i})
        grid = np.full((len(ys), len(xs)), np.nan, np.float32)
        xi = {x: n for n, x in enumerate(xs)}; yi = {y: n for n, y in enumerate(ys)}
        for cx, cy, c in pts_i:
            g0 = grid[yi[cy], xi[cx]]
            grid[yi[cy], xi[cx]] = c if np.isnan(g0) else min(g0, c)
        lo = np.nanmin(grid)
        hi = np.nanpercentile(grid, 60)          # anything worse than the median reads as "bad"
        norm = np.clip((grid - lo) / max(1e-6, hi - lo), 0, 1)
        norm = np.nan_to_num(norm, nan=1.0)
        full = np.ones((H, W), np.float32)
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])
        full[y0:y1 + 1, x0:x1 + 1] = cv2.resize(norm, (x1 - x0 + 1, y1 - y0 + 1), interpolation=cv2.INTER_NEAREST)
        v = heat(src, 1 - full)                  # bright = cheap = good spot
        b = lay["balloons"][[n for n, l in enumerate(sc["lines"]) if not panel.wants_train(l)][i]]
        cv2.drawMarker(v, (int(b["at"][0]), int(b["at"][1])), (255, 255, 255), cv2.MARKER_CROSS, 30 * t, 2 * t)
        steps.append({"id": f"cost{i}", "img": save(a.out, f"06_cost_{i}.jpg", v),
                      "found": {"line": ln["text"], "candidates": len(pts_i),
                                "best_cost": round(float(lo), 3)}})

    # 6. The ordinary balloons on the panel.
    if "page" in caught:
        steps.append({"id": "balloons", "img": save(a.out, "07_balloons.jpg", caught["page"])})

    # 7. The train: beats, then its own cost surface (faces, balloons already drawn, the area
    #    above the last line read, page edges are walls; bodies and busy art are soft).
    if "info" in caught:
        info, kw = caught["info"], caught["kw"]
        cm = info["cost_map"]
        ok = cm < 20                              # +25 walls: faces, drawn balloons, above `below`, edges
        lo, hi = float(cm[ok].min()), float(np.percentile(cm[ok], 95))
        good = np.where(ok, 1 - np.clip((cm - lo) / max(1e-6, hi - lo), 0, 1), 0)
        v = heat(caught["page"], good)
        for b in kw.get("keep_off", ()):
            cv2.rectangle(v, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), t)
        if kw.get("below"):
            cv2.line(v, (0, int(kw["below"])), (W, int(kw["below"])), YELLOW, t)
        steps.append({"id": "train_cost", "img": save(a.out, "08_train_cost.jpg", v),
                      "found": {"beats": info["beats"], "arrangement": info["arrangement"],
                                "font_px": info["px"], "below": kw.get("below")}})

    steps.append({"id": "result", "img": save(a.out, "09_result.jpg", cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)),
                  "found": {"warnings": lay.get("warnings", [])}})
    json.dump(steps, open(os.path.join(a.out, "steps.json"), "w"), indent=1, ensure_ascii=False)
    for s in steps:
        print(s["id"], s.get("img"), s.get("found", ""))


if __name__ == "__main__":
    main()
