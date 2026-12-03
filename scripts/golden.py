#!/usr/bin/env python3
"""Regression check over a small set of hand-verified strips.

    python3 scripts/golden.py            # check
    python3 scripts/golden.py --update   # re-freeze, after looking at the renders

Every strip in `tests/golden/` was lettered and then **inspected by eye** — that inspection is
the only thing that makes this a golden set, and it is what `--update` throws away. Re-freeze
only after looking at the new renders, never to make a red run go green.

Two kinds of expectation, deliberately kept apart:

**Invariants** fail the run. They are properties a letterer would send the page back over, and
none of them encode a particular placement — so a genuinely better layout still passes:

    order      lines come out in script order
    speaker    the line is attributed to the same figure as in the frozen run
    tail       the tail tip lands on that figure's face (or head band, if no face was detected)
    face       no balloon buries a detected face
    panel      the balloon stays inside its panel

**Drift** is reported and never fails: how far the box moved from the frozen one, its aspect, its
area. A change that improves placement moves these, and a test that fails on movement would make
every improvement look like a regression. Read the numbers, then decide.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.letter import detect_faces, face_of, head_box  # noqa: E402
from bubble_placer.schema import iou                              # noqa: E402
from letter_page import label_page, letter, panels_of             # noqa: E402

GOLDEN = os.path.join(ROOT, "tests", "golden.json")
SCRIPT = {"kem_strip": "kem"}    # the one strip whose script file is not named after it
# Panel count for strips concatenated with no gutter, where the aspect heuristic guesses wrong.
PANELS = {"love_search": 4, "love_ua_small": 4, "love_ua_wait": 4,
          "love_ua_ordinary": 4}
DIR = os.path.join(ROOT, "lettered")

# A balloon may sit on a figure — letterers do it constantly — but not on the face.
MAX_FACE_COVER = 0.10
# The tail may stop just outside the face box; measured shortfall is a few percent of the gap.
TAIL_SLACK = 0.35        # of the face's own width


def inside(inner, outer, slack: float = 2.0) -> bool:
    return (inner[0] >= outer[0] - slack and inner[1] >= outer[1] - slack
            and inner[2] <= outer[2] + slack and inner[3] <= outer[3] + slack)


def cover(box, face) -> float:
    ix = max(0.0, min(box[2], face[2]) - max(box[0], face[0]))
    iy = max(0.0, min(box[3], face[3]) - max(box[1], face[1]))
    return ix * iy / max(1.0, (face[2] - face[0]) * (face[3] - face[1]))


def dist_to(p, b) -> float:
    return math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))


def run_strip(stem: str):
    """Letter one strip exactly as production would, and return what a check needs.

    Magi's labels are cached beside the image, so this costs no GPU after the first run — which
    is what makes the set cheap enough to run on every change.
    """
    path = os.path.join(DIR, f"{stem}.png")
    page = cv2.imread(path)
    with open(os.path.join(DIR, SCRIPT.get(stem, stem) + ".script.json")) as f:
        script = json.load(f)
    lab = label_page(path, os.environ["BP_GPU_HOST"], os.environ.get("BP_GPU_PYTHON", "python3"))
    panels = panels_of(lab, page.shape[0] > page.shape[1] * 2.0, PANELS.get(stem))
    return page, detect_faces(page), panels, letter(page, lab, script,
                                                    n_panels=PANELS.get(stem))


def observed(stem: str) -> list[dict]:
    _, _, _, layout = run_strip(stem)
    return [{"index": p.index, "speaker": p.speaker,
             "speaker_box": [round(v, 1) for v in p.speaker_box] if p.speaker_box else None,
             "box": [round(v, 1) for v in p.box],
             "tail": [round(v, 1) for v in p.tail] if p.tail else None,
             "panel": p.panel} for p in layout]


def check(stem: str, frozen: list[dict]) -> tuple[list[str], list[str]]:
    page, faces, panels, layout = run_strip(stem)
    fails, drift = [], []
    got = {p.index: p for p in layout}

    if [p.index for p in layout] != sorted(got):
        fails.append(f"{stem}: lines not in script order: {[p.index for p in layout]}")

    for exp in frozen:
        i = exp["index"]
        p = got.get(i)
        if p is None:
            fails.append(f"{stem}[{i}]: no balloon produced")
            continue
        tag = f"{stem}[{i}] {exp['speaker']}"

        # A caption has no speaker and must have no tail; everything else must keep both.
        if exp["speaker_box"] is None:
            if p.tail:
                fails.append(f"{tag}: caption grew a tail")
            if p.speaker_box:
                fails.append(f"{tag}: caption was attributed to a figure")
        elif p.speaker_box is None:
            fails.append(f"{tag}: speaker lost")
        elif iou(list(p.speaker_box), exp["speaker_box"]) < 0.5:
            fails.append(f"{tag}: speaker moved to a different figure {[round(v) for v in p.speaker_box]}")
        elif p.tail:
            f = face_of(list(p.speaker_box), faces)
            target = list(f) if f else head_box(list(p.speaker_box))
            w = target[2] - target[0]
            d = dist_to(p.tail, target)
            if d > TAIL_SLACK * w:
                where = "face" if f else "head band"
                fails.append(f"{tag}: tail {d / w:.2f} face-widths off the {where}")
        elif exp["tail"]:
            fails.append(f"{tag}: tail disappeared")

        for fb in faces:
            c = cover(list(p.box), fb)
            if c > MAX_FACE_COVER:
                fails.append(f"{tag}: buries a face by {c:.0%}")
                break

        if p.panel < len(panels) and not inside(list(p.box), list(panels[p.panel])):
            fails.append(f"{tag}: balloon breaks out of its panel")

        bw, bh = p.box[2] - p.box[0], p.box[3] - p.box[1]
        drift.append(f"  {tag:<28} IoU {iou(list(p.box), exp['box']):.2f}  "
                     f"aspect {bw / max(1, bh):.2f}")

    # A tail must not travel across another balloon. Layering the render hides such a crossing;
    # it does not make it right, and the placement is what has to avoid it.
    for p in layout:
        if not p.tail:
            continue
        cx, cy = (p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2
        for q in layout:
            if q is p:
                continue
            hit = False
            for t in range(1, 41):                      # sample the segment centre -> tip
                x, y = cx + (p.tail[0] - cx) * t / 40, cy + (p.tail[1] - cy) * t / 40
                if q.box[0] <= x <= q.box[2] and q.box[1] <= y <= q.box[3]:
                    hit = True
                    break
            if hit:
                fails.append(f"{stem}[{p.index}]: tail crosses balloon {q.index}")
                break

    # Two lines in one panel must not sit on top of each other, and the later one must not be
    # read first — a reader takes the upper-left balloon first on a left-to-right page.
    by_panel: dict[int, list] = {}
    for p in layout:
        by_panel.setdefault(p.panel, []).append(p)
    for pan, group in by_panel.items():
        group.sort(key=lambda q: q.index)
        for a_, b_ in zip(group, group[1:]):
            ov = (max(0.0, min(a_.box[2], b_.box[2]) - max(a_.box[0], b_.box[0]))
                  * max(0.0, min(a_.box[3], b_.box[3]) - max(a_.box[1], b_.box[1])))
            if ov > 0.05 * (a_.box[2] - a_.box[0]) * (a_.box[3] - a_.box[1]):
                fails.append(f"{stem}: balloons {a_.index} and {b_.index} overlap in panel {pan}")
            if b_.box[1] < a_.box[1] - 0.5 * (a_.box[3] - a_.box[1]):
                fails.append(f"{stem}: balloon {b_.index} sits well above {a_.index} "
                             f"in panel {pan} — it would be read first")
            # Side by side at the same height, the left one is read first regardless of order.
            elif (b_.box[1] < a_.box[1] + 0.5 * (a_.box[3] - a_.box[1])
                    and b_.box[0] < a_.box[0] - 0.25 * (a_.box[2] - a_.box[0])):
                fails.append(f"{stem}: balloon {b_.index} sits beside {a_.index} but further "
                             f"back in panel {pan} — it would be read first")
    return fails, drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true",
                    help="re-freeze from the current output — only after viewing the renders")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    with open(GOLDEN) as f:
        book = json.load(f)
    stems = [s for s in book if not a.only or s == a.only]

    if a.update:
        for s in stems:
            book[s] = observed(s)
            print(f"  refroze {s}: {len(book[s])} lines", flush=True)
        with open(GOLDEN, "w") as f:
            json.dump(book, f, indent=1)
        print(f"-> {GOLDEN}   (visual check is what makes these golden; do it)")
        return

    all_fails, all_drift = [], []
    for s in stems:
        fails, drift = check(s, book[s])
        all_fails += fails
        all_drift += drift
        print(f"{'FAIL' if fails else 'ok  '}  {s}  ({len(book[s])} lines)", flush=True)

    print("\ndrift (reported, never fatal):")
    print("\n".join(all_drift))
    if all_fails:
        print(f"\n{len(all_fails)} failures:")
        for f in all_fails:
            print(f"  {f}")
        sys.exit(1)
    print(f"\nall {len(stems)} strips pass")


if __name__ == "__main__":
    main()
