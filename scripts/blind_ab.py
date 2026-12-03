#!/usr/bin/env python3
"""Blind A/B: our placer vs agent-comic-kit on LaMa-erased pages, both drawn by OUR renderer.

    python3 scripts/blind_ab.py OUT_DIR [--n 20]

Only placement differs: same page, same script, same speakers, same balloon size (theirs is
handed our box size through measure_fn), same renderer. Left/right is shuffled per item; the key
goes to OUT_DIR/key.json and is not shown on the page.
"""
from __future__ import annotations

import argparse, copy, json, os, random, sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.letter import detect_faces, render           # noqa: E402
from bubble_placer.schema import load_samples                   # noqa: E402
from bubble_placer.sources import source_of                     # noqa: E402
from eval_production import build_script                        # noqa: E402
from letter_page import letter                                  # noqa: E402
from train_heatmap import split                                 # noqa: E402
import eval_ack                                                 # noqa: E402


def theirs_as_placed(page, lab, ours, rtl, faces):
    size = {p.text: ((p.box[2] - p.box[0]) / 2, (p.box[3] - p.box[1]) / 2) for p in ours}
    orig = eval_ack.ack.measure

    def fake_measure(b, font, scale):          # their search sees our balloon size
        ex, ey = size[b.text]
        return [], 0, 0, ex, ey
    eval_ack.ack.measure = fake_measure
    try:
        alt = {i: (box, tail) for i, box, tail in eval_ack.ack_layout(page, lab, ours, rtl, faces)}
    finally:
        eval_ack.ack.measure = orig
    out = []
    for p in ours:
        q = copy.deepcopy(p)
        if p.index in alt:
            box, tail = alt[p.index]
            q.box = [float(v) for v in box]
            q.tail = tail if p.kind != "caption" else None
        out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ours", action="store_true", help="use our own unlettered pages in lettered/")
    a = ap.parse_args()
    if a.ours:
        return main_ours(a)
    os.makedirs(os.path.join(a.out, "v"), exist_ok=True)
    _, va = split(load_samples("data/samples.json"))
    pages = sorted({s.page_id for s in va})
    rng = random.Random(7); rng.shuffle(pages)
    key, done = {}, 0
    for stem in pages:
        if done >= a.n:
            break
        cp = f"data/clean/lama/{stem}.jpg"
        lp = f"data/labels/{stem}.json"
        if not (os.path.exists(cp) and os.path.exists(lp)):
            continue
        lab = json.load(open(lp)); page = cv2.imread(cp)
        if page is None or (page.shape[1], page.shape[0]) != (lab.get("width", page.shape[1]), lab.get("height", page.shape[0])):
            continue
        src = source_of(stem)
        tall = page.shape[0] > page.shape[1] * 2.0
        if tall:
            continue                                   # webtoon strips are too long to judge side by side
        script, _t = build_script(lab, src.rtl, tall, rng)
        if not script or not 2 <= len(script["lines"]) <= 6:
            continue
        try:
            faces = detect_faces(page)
            ours = letter(page, lab, script, rtl=src.rtl)
            if not ours:
                continue
            theirs = theirs_as_placed(page, lab, ours, src.rtl, faces)
            imgs = {"ours": render(page, ours, faces=faces), "ack": render(page, theirs, faces=faces)}
        except Exception as ex:
            print(f"  ! {stem}: {type(ex).__name__}: {ex}", flush=True); continue
        done += 1
        order = ["ours", "ack"]; rng.shuffle(order)
        iid = f"p{done:02d}"
        for side, who in zip("AB", order):
            im = imgs[who]; s = min(1.0, 1100 / im.shape[1])
            cv2.imwrite(os.path.join(a.out, "v", f"{iid}{side}.jpg"), cv2.resize(im, None, fx=s, fy=s),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        key[iid] = {"A": order[0], "B": order[1], "page": stem, "source": src.key}
        print(f"{iid} {stem}", flush=True)
    json.dump(key, open(os.path.join(a.out, "key.json"), "w"), indent=1)


def main_ours(a):
    """Our generated, never-lettered pages with their real scripts (lettered/*.png + .magi.json).
    `cast` is dropped: it routes speakers through the VLM, which hangs when ComfyUI is busy;
    speakers then come from position — identical for both placers, so the A/B stays fair."""
    import glob
    os.makedirs(os.path.join(a.out, "v"), exist_ok=True)
    rng = random.Random(int(os.environ.get('AB_SEED', 7)))
    items = []
    for mj in sorted(glob.glob("lettered/*.magi.json")):
        stem = os.path.basename(mj)[:-len(".magi.json")]
        if stem.endswith("_kinds"):
            continue
        sc = f"lettered/{stem}.script.json"
        if not os.path.exists(sc):
            cands = [f for f in glob.glob("lettered/*.script.json")
                     if stem.startswith(os.path.basename(f)[:-len(".script.json")])]
            if not cands:
                continue
            sc = cands[0]
        items.append((stem, sc))
    rng.shuffle(items)
    key, done = {}, 0
    for stem, sc in items:
        page = cv2.imread(f"lettered/{stem}.png")
        lab = json.load(open(f"lettered/{stem}.magi.json"))
        script = json.load(open(sc)); script["cast"] = {}
        try:
            faces = detect_faces(page)
            ours = letter(page, lab, script)
            if not ours:
                continue
            theirs = theirs_as_placed(page, lab, ours, False, faces)
            tall = page.shape[0] > page.shape[1] * 2
            from bubble_placer.style import BalloonStyle
            st = {k: BalloonStyle(**v) if isinstance(v, dict) else v
                  for k, v in (script.get("styles") or {}).items()}
            imgs = {"ours": render(page, ours, tall=tall, faces=faces, styles=st),
                    "ack": render(page, theirs, tall=tall, faces=faces, styles=st)}
        except Exception as ex:
            print(f"  ! {stem}: {type(ex).__name__}: {ex}", flush=True); continue
        done += 1
        # Balanced sides: round 1's shuffle put ack on A in 15 of 19 pairs, which a side
        # preference could explain. Alternate, then the page order itself is shuffled.
        order = ["ours", "ack"] if done % 2 else ["ack", "ours"]
        iid = f"q{done:02d}"
        for side, who in zip("AB", order):
            im = imgs[who]; s = min(1.0, 3000 / max(im.shape[:2]))
            cv2.imwrite(os.path.join(a.out, "v", f"{iid}{side}.jpg"), cv2.resize(im, None, fx=s, fy=s),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        key[iid] = {"A": order[0], "B": order[1], "page": stem}
        print(f"{iid} {stem} {page.shape[1]}x{page.shape[0]}", flush=True)
    json.dump(key, open(os.path.join(a.out, "key.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
