#!/usr/bin/env python3
"""Eval for balloon trains: splitting, the drawn shape, and trains placed on real pages.

    python3 scripts/eval_train.py [--out DIR]     # renders go to DIR (default lettered/train_eval)

Cases live in tests/train_cases.json. Same split as scripts/golden.py: **invariants fail the
run**, numbers that move when placement improves are printed and never fail.

Invariants:
    split     a speech breaks into exactly the frozen beats (the first is the reference train,
              split by its own letterer)
    auto      `split=auto` leaves a short line whole and breaks a long one unasked
    shape     our drawing of the reference layout matches the reference's fill, mask IoU
    face      a train covers at most 10% of the speaker's face
    page      the train stays on the page
    tail      exactly one tail, leaving the first block, aimed within 35° of the mouth
    fit       every line fits inside its block
    stack     no two blocks overlap, and each consecutive pair is joined by a neck (vertical or
              horizontal) that lands on both
    para      no beat runs across a blank line, and every paragraph gets at least one beat
    svc       through the service (letter_panel): a long line among short ones becomes a train,
              has a tail, and its top does not rise above the centre of any line read before it;
              too much text for the panel warns (`warnings`), a fitting train does not
    footprint the train's fill is at most 9% of the page and its height at most 45% — the
              reference train is 6.4% and 36%. This is the "proportions" check: a train that
              towers over the figure is a layout failure, not a matter of taste.

Drift (printed): arrangement, font px, beats count, fill, height, share of the train on a body
(person mask cached as <page>.person.png), placement cost.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.beats import split_beats                          # noqa: E402
from bubble_placer.letter import detect_faces                        # noqa: E402
from bubble_placer.train import bounds, draw_train, neck, page_mask       # noqa: E402
from train_page import letter_train                                  # noqa: E402
import train_ref                                                     # noqa: E402

CASES = os.path.join(ROOT, "tests", "train_cases.json")
MAX_FACE_COVER = 0.10
MAX_FILL = 0.09
MAX_HEIGHT = 0.45
MAX_TAIL_ANGLE = 35.0


def check_page(page, case, faces, person, out_dir, n):
    fails = []
    t, info = letter_train(page, [case["text"]], faces=faces, person=person,
                           log=lambda *_: None)
    H, W = page.shape[:2]
    m = page_mask(t, (W, H)) > 127
    bx = bounds(t)

    if info["face"] is not None:
        f = [int(round(v)) for v in info["face"]]
        cov = m[f[1]:f[3], f[0]:f[2]].mean() if f[3] > f[1] and f[2] > f[0] else 0.0
        if cov > MAX_FACE_COVER:
            fails.append(f"face: train covers {cov:.0%} of the face")
    if bx[0] < 0 or bx[1] < 0 or bx[2] > W or bx[3] > H:
        fails.append(f"page: train {[round(v) for v in bx]} leaves the {W}x{H} page")

    if info["mouth"] is None:
        fails.append("tail: no face found, so no tail to check")
    elif not t.tail:
        fails.append("tail: none drawn")
    else:
        tip, ba, bb = t.tail
        b0 = t.blocks[0].box
        mid = ((ba[0] + bb[0]) / 2, (ba[1] + bb[1]) / 2)
        if not (b0[0] <= mid[0] <= b0[2] and b0[1] <= mid[1] <= b0[3]):
            fails.append("tail: does not leave the first block")
        mx, my = info["mouth"]
        a1 = math.atan2(tip[1] - mid[1], tip[0] - mid[0])
        a2 = math.atan2(my - mid[1], mx - mid[0])
        err = abs((math.degrees(a1 - a2) + 180) % 360 - 180)
        if err > MAX_TAIL_ANGLE:
            fails.append(f"tail: aimed {err:.0f}° off the mouth")

    for i, b in enumerate(t.blocks):
        px = b.font_px or t.font_px
        f = ImageFont.truetype(t.font, px)
        widest = max(f.getlength(ln) for ln in b.lines)
        if widest > b.box[2] - b.box[0] - 0.3 * px:
            fails.append(f"fit: block {i} text {widest:.0f}px in a {b.box[2] - b.box[0]:.0f}px block")
    for i, (a, b) in enumerate(zip(t.blocks, t.blocks[1:])):
        o, p, _ = neck(t.necks[i])
        ax = 0 if o == "v" else 1          # the axis the neck's position is measured on
        if (o == "v" and b.box[1] < a.box[3]) or (o == "h" and b.box[0] < a.box[2]):
            fails.append(f"stack: blocks {i} and {i + 1} overlap")
        if not (max(a.box[ax], b.box[ax]) < p < min(a.box[ax + 2], b.box[ax + 2])):
            fails.append(f"stack: {o}-neck {i} at {p:.0f} misses one of its blocks")
    for i, a in enumerate(t.blocks):       # any pair, not only neighbours
        for j in range(i + 1, len(t.blocks)):
            b = t.blocks[j].box
            if a.box[0] < b[2] and b[0] < a.box[2] and a.box[1] < b[3] and b[1] < a.box[3]:
                fails.append(f"stack: blocks {i} and {j} overlap")

    # A blank line is the writer's pause: no beat may run across one.
    paras = [" ".join(x.split()) for x in case["text"].split("\n\n") if x.strip()]
    if len(paras) > 1:
        for b in info["beats"]:
            if not any(" ".join(b.split()) in x for x in paras):
                fails.append(f"para: beat {b[:30]!r} runs across a paragraph break")
        if len(info["beats"]) < len(paras):
            fails.append(f"para: {len(paras)} paragraphs became {len(info['beats'])} beats")

    # Body cover is reported, never failed: the reference train sits wholly on a body, and real
    # letterers cover characters 23% of a balloon's area on average.
    body = (float((cv2.resize(person, (W, H)) > 127)[m].mean()) if person is not None and m.any()
            else float("nan"))
    fill = m.mean()
    height = (bx[3] - bx[1]) / H
    if fill > MAX_FILL:
        fails.append(f"footprint: fill {fill:.1%} of the page (max {MAX_FILL:.0%})")
    if height > MAX_HEIGHT:
        fails.append(f"footprint: {height:.0%} of the page tall (max {MAX_HEIGHT:.0%})")

    out = os.path.join(out_dir, f"page{n}.png")
    cv2.imwrite(out, draw_train(page, t))
    drift = (f"{info['arrangement']}, px {info['px']}, beats {len(info['beats'])}, fill {fill:.1%}, "
             f"height {height:.0%}, on body {body:.0%}, cost {info['cost']:.3f}")
    return fails, drift, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "lettered", "train_eval"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(CASES) as f:
        cases = json.load(f)
    fails = 0

    for c in cases["split"]:
        got = split_beats(c["text"])
        ok = got == c["beats"]
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} split  {c['why']}")
        if not ok:
            print(f"       want {c['beats']}\n       got  {got}")

    for c in cases["auto"]:
        _, info = letter_train(np.full((1080, 1080, 3), 200, np.uint8), [c["text"]],
                               faces=[], log=lambda *_: None)
        ok = len(info["beats"]) == c["beats"]
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} auto   {c['why']} (got {len(info['beats'])} beats)")

    sh = cases["shape"]
    rm = cv2.imread(sh["mask"], cv2.IMREAD_GRAYSCALE) > 127
    H, W = rm.shape
    om = page_mask(train_ref.REF, (W, H)) > 127
    iou = np.logical_and(om, rm).sum() / np.logical_or(om, rm).sum()
    ok = iou >= sh["min_iou"]
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} shape  IoU {iou:.3f} (min {sh['min_iou']})")

    face_cache = {}
    for n, c in enumerate(cases["pages"]):
        page = cv2.imread(c["page"])
        if page is None:
            print(f"FAIL page  cannot read {c['page']}")
            fails += 1
            continue
        if c["page"] not in face_cache:
            # The person mask is cached beside the page so the eval does not need the GPU host.
            pm_path = os.path.splitext(c["page"])[0] + ".person.png"
            pm = cv2.imread(pm_path, cv2.IMREAD_GRAYSCALE)
            if pm is None:
                print(f"       ! no {pm_path} — bodies not avoided on this page")
            face_cache[c["page"]] = (detect_faces(page), pm)
        fc, pm = face_cache[c["page"]]
        pf, drift, out = check_page(page, c, fc, pm, a.out, n)
        fails += bool(pf)
        print(f"{'ok  ' if not pf else 'FAIL'} page{n}  {c.get('why') or c['text'][:40]!r}  [{drift}]")
        for x in pf:
            print(f"       {x}")
        print(f"       -> {out}")

    # Through the service path (bubble_placer.panel): trains among ordinary balloons.
    from PIL import Image
    from bubble_placer.panel import letter_panel, _centre_y
    for n, c in enumerate(cases.get("service", [])):
        if not os.path.exists(c["page"]):
            print(f"FAIL svc{n}  cannot read {c['page']}")
            fails += 1
            continue
        sc = c["script"]
        out, lay = letter_panel(Image.open(c["page"]), sc["lines"], placer=sc.get("placer", "ack"),
                                font=sc.get("font"))
        pf, seen = [], []
        for i, b in enumerate(lay["balloons"]):
            if b["kind"] == "train":
                if not b["tail"]:
                    pf.append(f"line {i}: train has no tail")
                late = [y for y in seen if b["box"][1] < y - 1]
                if late:
                    pf.append(f"order: line {i} train top {b['box'][1]:.0f} rises above an earlier "
                              f"line's centre {max(late):.0f}")
            seen.append(_centre_y(b) if b["kind"] != "train" else (b["box"][1] + b["box"][3]) / 2)
        if "warn" in c and bool(lay.get("warnings")) != c["warn"]:
            pf.append(f"warning: expected {'one' if c['warn'] else 'none'}, got {lay.get('warnings')}")
        if not any(b["kind"] == "train" for b in lay["balloons"]):
            pf.append("no line became a train")
        fails += bool(pf)
        o = os.path.join(a.out, f"svc{n}.png")
        out.save(o)
        print(f"{'ok  ' if not pf else 'FAIL'} svc{n}  {c['why']}")
        for x in pf:
            print(f"       {x}")
        print(f"       -> {o}")

    print(f"\n{'all passed' if not fails else f'{fails} case(s) failed'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
