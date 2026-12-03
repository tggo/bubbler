#!/usr/bin/env python3
"""Letter an unlettered page from a script.

    python3 scripts/letter_page.py <page.jpg> <script.json> [--out out/]

The script is what a writer hands over:

    {"cast": {"MARA": "shaved head, red bomber jacket"},
     "lines": [{"speaker": "MARA", "text": "..."}, ...]}

Nothing else is assumed. Panels and characters come from Magi run on the page itself; balloon
size comes from the words; the speaker is resolved by name against the detected figures; reading
order is imposed rather than read back from an existing layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from bubble_placer.dataset import reading_order            # noqa: E402
from bubble_placer.letter import (ASPECT, ASPECT_CAPTION, ASPECT_TALL, Placed,  # noqa: E402
                                  detect_faces, dump, face_of, fit_text, head_box,
                                  is_reaction, render, tail_for)
from bubble_placer.placers.heuristic import _edge_energy, best_window  # noqa: E402
from bubble_placer.schema import Box, Sample, area, center, clip, intersect  # noqa: E402
from bubble_placer.style import BalloonStyle  # noqa: E402

REMOTE = "~/bp-letter"


def _sh(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"$ {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def label_page(page: str, host: str, python: str) -> dict:
    """Run Magi on one page. Cached next to the image so re-runs are free."""
    cache = os.path.splitext(page)[0] + ".magi.json"
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    stem = os.path.basename(os.path.splitext(page)[0])
    _sh(["ssh", host, f"rm -rf {REMOTE} && mkdir -p {REMOTE}/pages {REMOTE}/labels"])
    _sh(["scp", "-q", page, f"{host}:{REMOTE}/pages/"])
    _sh(["scp", "-q", os.path.join(ROOT, "scripts", "magi_label.py"), f"{host}:{REMOTE}/"])
    _sh(["ssh", host, f"cd {REMOTE} && {python} magi_label.py pages labels 1 > label.log 2>&1"])
    out = _sh(["ssh", host, f"cat {REMOTE}/labels/{stem}.json"])
    lab = json.loads(out)
    with open(cache, "w") as f:
        json.dump(lab, f)
    return lab


def lab_from_layout(path: str):
    """Panels straight from a panel-layout export instead of recovered by Magi.

    Magi is here to answer "where are the panels" on a page that arrives as flat
    pixels. When the page was composed by panel-layout, that question is already
    answered exactly — polygons, reading order and all — and re-deriving it can
    only lose information: the detector merges butted panels, splits wide ones by
    an aspect guess, and returns axis-aligned boxes for frames that are sheared.

    Two things come across that a detector cannot supply:

    * reading order, which on a staircase or an L-wrap is not what sorting boxes
      top-to-bottom produces, and which for a gag is the joke;
    * the panel *polygon*. Sheared panels have overlapping bounding boxes — on
      this page p0's box runs to y=1269 while p1's starts at y=1140 — so a box is
      not a place a balloon may go. The mask says where the panel actually is.
    """
    with open(path) as f:
        man = json.load(f)
    W, H = man["size"]
    ents = sorted(man["panels"],
                  key=lambda e: (e.get("read_index") is None, e.get("read_index")))
    base = os.path.dirname(os.path.abspath(path))
    panels, masks = [], []
    for e in ents:
        panels.append([float(v) for v in e["bbox_px"]])
        m = cv2.imread(os.path.join(base, e["mask"]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SystemExit(f"missing mask {e['mask']} beside {path}")
        masks.append(m)
    lab = {"width": W, "height": H, "panels": panels, "characters": [],
           "sources": [{"src_path": e.get("src_path"), "transform": e.get("transform")}
                       for e in ents]}
    return lab, masks, faces_from_sources(ents, base)


def faces_from_sources(ents: list[dict], base: str) -> list[Box]:
    """Faces detected on the source frames, mapped onto the page.

    Detecting on the composed page is detecting on evidence the composition has
    already damaged: a panel is a crop of its source, often a tight one, and a
    face clipped by the frame is a face the detector declines. That is how the
    son's line ended up tailed to his father — the boy's head sits at the panel
    edge, only the father was found, and one candidate means no choice to make.

    The export records the exact source->page transform per panel, so the same
    detector run on the clean full-resolution frame lands its boxes on the page
    without a second guess. Faces outside the panel are dropped: the source
    holds the whole frame, the panel shows part of it.
    """
    out: list[Box] = []
    for e in ents:
        src, t = e.get("src_path"), e.get("transform")
        if not src or not t or not os.path.exists(src):
            continue
        img = cv2.imread(src)
        if img is None:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in e["bbox_px"])
        sc, left, top = t["scale"], t["left"], t["top"]
        for f in detect_faces(img):
            b = [bx0 + f[0] * sc - left, by0 + f[1] * sc - top,
                 bx0 + f[2] * sc - left, by0 + f[3] * sc - top]
            # Trim to the panel and keep what is mostly still visible. Requiring
            # the whole box to fall inside threw away exactly the faces this is
            # here to recover — the ones the frame clips — and both speech lines
            # came back untailed.
            c = [max(bx0, b[0]), max(by0, b[1]), min(bx1, b[2]), min(by1, b[3])]
            if c[2] - c[0] < 8 or c[3] - c[1] < 8:
                continue
            if (c[2] - c[0]) * (c[3] - c[1]) < 0.20 * (b[2] - b[0]) * (b[3] - b[1]):
                continue
            out.append([float(v) for v in c])
    return out


def panels_of(lab: dict, tall: bool, n_hint: int | None = None) -> list[Box]:
    """Sampling units. A vertical strip has no panel grid worth trusting, so it is cut into
    reader-sized windows the way the corpus builder does."""
    W, H = lab["width"], lab["height"]
    if tall:
        wh = min(H, int(W * 1.3))
        step = int(wh * 0.85)
        return [[0.0, float(y), float(W), float(min(H, y + wh))] for y in range(0, H, step)]
    out: list[Box] = []
    for b in (lab.get("panels") or []):
        b = list(map(float, b))
        bw, bh = b[2] - b[0], b[3] - b[1]
        # A panel far wider than tall is usually several panels the detector merged, which
        # happens whenever they are butted together with no gutter — as in a concatenated strip.
        # Split it back into roughly square parts so each line is placed against its own panel
        # rather than against a third of the page.
        # How many panels a merged block holds is guessed from its aspect, which silently
        # assumes the panels are roughly square. A strip of portrait panels breaks that: four
        # 832x1216 frames concatenated measure 2.74 wide and split into three. When the caller
        # knows the count — the generator that concatenated them does — it says so.
        n = n_hint if (n_hint and len(lab.get("panels") or []) <= 1) \
            else int(round(bw / max(1.0, bh)))
        if n >= 2 and bw > 1.6 * bh:
            step = bw / n
            out += [[b[0] + i * step, b[1], b[0] + (i + 1) * step, b[3]] for i in range(n)]
        else:
            out.append(b)

    # Detections overlap. On this strip Magi returned both [2839..3613] and [3082..4093] for one
    # physical panel, so two lines that a reader sees inside the same frame were placed against
    # different "panels" — and the second could not be kept below the first, because as far as
    # the code was concerned they did not share a panel at all. Keep the larger of any pair that
    # covers most of the smaller.
    kept: list[Box] = []
    for b in sorted(out, key=lambda q: -area(q)):
        if all(intersect(b, k) < 0.5 * area(b) for k in kept):
            kept.append(b)
    return kept or [[0.0, 0.0, float(W), float(H)]]


def assign_lines(lines: list[dict], panels: list[Box], chars: list[Box],
                 rtl: bool, tall: bool, order: list[int] | None = None) -> list[int]:
    """Spread the script across panels in reading order.

    With no existing balloons there is nothing to read the mapping off, so it is imposed: panels
    in reading order, lines dealt into them in order, weighted by how many figures each panel
    holds — a panel with nobody in it rarely carries dialogue.
    """
    # A line may name its own panel. The deal below exists because nothing in a
    # bare script says where a line belongs; when the script does say, it wins.
    # This is what lets two speakers share one panel on purpose — a reply placed
    # in the same frame as the line it answers, so the frame that only existed
    # to hold the reply can be dropped.
    pins = {i: int(l["panel"]) for i, l in enumerate(lines)
            if isinstance(l.get("panel"), int)}
    if pins:
        bad = {p for p in pins.values() if not 0 <= p < len(panels)}
        if bad:
            raise SystemExit(f"script pins line(s) to panel(s) {sorted(bad)}, "
                             f"but the page has {len(panels)}")
        loose = [i for i in range(len(lines)) if i not in pins]
        rest = assign_lines([lines[i] for i in loose], panels, chars, rtl, tall,
                            order=order) if loose else []
        out = [0] * len(lines)
        for i, pi in pins.items():
            out[i] = pi
        for i, pi in zip(loose, rest):
            out[i] = pi
        return out

    order = order if order is not None else reading_order(panels, rtl=rtl, vertical=tall)
    weights = []
    for i in order:
        pb = panels[i]
        n = sum(1 for c in chars if intersect(c, pb) > 0.5 * area(c))
        weights.append(max(0.35, float(n)))
    total = sum(weights)
    out, cursor = [], 0.0
    per = len(lines) / max(1e-6, total)
    quota = [max(0, round(w * per)) for w in weights]
    while sum(quota) < len(lines):
        quota[int(np.argmax(weights))] += 1
    while sum(quota) > len(lines):
        j = int(np.argmax(quota))
        quota[j] -= 1
    # Weighting by figure count alone piles lines onto whichever panel has the most bodies in it.
    # On a four-panel strip it handed one panel three balloons while its neighbours took one each
    # — and three balloons in a portrait panel is a placement problem no cost surface can solve,
    # because the space genuinely is not there. Even the load out, as long as the receiving panel
    # has someone in it.
    while max(quota) - min(quota) >= 2:
        hi = int(np.argmax(quota))
        lo = min((i for i in range(len(quota)) if weights[i] >= 1.0),
                 key=lambda i: quota[i], default=None)
        if lo is None or quota[hi] - quota[lo] < 2:
            break
        quota[hi] -= 1
        quota[lo] += 1
    for pi, q in zip(order, quota):
        out += [pi] * q
    return out[: len(lines)]


def faces_expected(page: np.ndarray, pb: Box, faces: list[Box], need: int,
                   src: str | None = None, transform: dict | None = None) -> list[Box]:
    """Make the detector find `need` faces in this panel, or say it could not.

    The script already knows how many people speak in a panel: two named
    speakers means two characters are in it, whatever the detector returns. Run
    at the default confidence it returned one — the father — and the son's line
    was attributed to him, because one candidate reads as a settled question
    rather than as a miss.

    So the count is a requirement, not an observation. Below the target the
    threshold is lowered in steps, on the panel crop (where the face fills more
    of the frame than it does on the page) and on the clean source frame, until
    the count is met. Everything found is still verified against the cast, so a
    low-confidence box that is not a person costs nothing but a rejected match.

    Detection is not made to succeed by fiat: if the passes run out, the caller
    gets fewer figures than it asked for and knows the count was not reached.
    """
    have = [f for f in faces if intersect(f, pb) > 0.5 * area(f)]
    if len(have) >= need:
        return have
    x0, y0, x1, y1 = (int(v) for v in clip(pb, page.shape[1], page.shape[0]))
    crop = page[y0:y1, x0:x1]
    for conf in (0.12, 0.05):
        for f in detect_faces(crop, conf=conf):
            b = [f[0] + x0, f[1] + y0, f[2] + x0, f[3] + y0]
            if all(intersect(b, k) < 0.35 * min(area(b), area(k)) for k in have):
                have.append(b)
        if len(have) >= need:
            return have
    if src and transform and os.path.exists(src):
        img = cv2.imread(src)
        if img is not None:
            sc, left, top = transform["scale"], transform["left"], transform["top"]
            for conf in (0.12, 0.05):
                for f in detect_faces(img, conf=conf):
                    b = [pb[0] + f[0] * sc - left, pb[1] + f[1] * sc - top,
                         pb[0] + f[2] * sc - left, pb[1] + f[3] * sc - top]
                    c = [max(pb[0], b[0]), max(pb[1], b[1]),
                         min(pb[2], b[2]), min(pb[3], b[3])]
                    if c[2] - c[0] < 8 or c[3] - c[1] < 8:
                        continue
                    if all(intersect(c, k) < 0.35 * min(area(c), area(k)) for k in have):
                        have.append([float(v) for v in c])
                if len(have) >= need:
                    return have
    return have


def figures_in(chars: list[Box], faces: list[Box], pb: Box) -> list[Box]:
    """Candidate speakers in this panel: Magi's figures, plus anyone it merged away.

    In a crowd Magi returns one box spanning several overlapping people, so a panel with three
    speakers offers one candidate and every line in it is attributed to the same figure. A face
    the figure boxes do not account for is a person Magi lost; a body is estimated below it so the
    rest of the pipeline — proximity cost, head band, tail — has something to work with.
    """
    here = [c for c in chars if intersect(c, pb) > 0.5 * area(c)]
    inside = [f for f in faces if intersect(f, pb) > 0.5 * area(f)]

    def body(f):
        fw, fh = f[2] - f[0], f[3] - f[1]
        return [f[0] - 0.7 * fw, f[1], f[2] + 0.7 * fw, min(pb[3], f[3] + 3.2 * fh)]

    out, taken = [], []
    for c in here:
        mine = [f for f in inside if intersect(f, c) > 0.5 * area(f)]
        taken += mine
        # One face (or none) means Magi found a person; keep its box, which is better than an
        # estimate. Several means it merged a crowd — split it, or every line in the panel is
        # attributed to the same figure. Adding an estimate *beside* a box that is already
        # correct is worse than useless: the matcher then sees two crops of one person, cannot
        # separate them, and declines — falling back to position, which is what it was there to
        # avoid.
        out += [body(f) for f in mine] if len(mine) > 1 else [c]
    out += [body(f) for f in inside if f not in taken]
    return out


def assign_speakers(names: list[str], cands: list[Box], cast: dict,
                    page: np.ndarray, rtl: bool) -> dict:
    """Match every name speaking in this panel to a figure, all at once.

    Resolving line by line is first-come-first-served: the first line takes the figure the matcher
    likes best, and later lines get whatever is left. With a kid standing behind an adult that
    reliably swapped the two — the kid's line scored highest on the adult (bigger, sharper crop),
    claimed her, and the adult was pushed onto the kid. Scoring the whole panel and taking the
    strongest pairs first costs the same number of model calls and gets both right.
    """
    if len(names) < 2 or len(cands) < 2:
        return {}
    try:
        from vlm_match import score
    except Exception:
        return {}
    grid = {}
    for n in names:
        desc = (cast or {}).get(n, "").strip()
        if not desc:
            return {}
        for j, c in enumerate(cands):
            s = score(page, c, desc)
            if s is not None:
                grid[(n, j)] = s
    if not grid:
        return {}
    out, done, taken = {}, set(), set()
    for (n, j), _ in sorted(grid.items(), key=lambda kv: -kv[1]):
        if n not in done and j not in taken:
            out[n] = list(cands[j])
            done.add(n)
            taken.add(j)
    return out


def resolve_speaker(name: str, cast: dict, panel_chars: list[Box], page: np.ndarray,
                    used: dict, rtl: bool = False, faces: list[Box] | None = None) -> Box | None:
    """Which detected figure is this line's speaker.

    One figure in the panel settles it. With several, the cast description decides — that is the
    only place a vision model earns its cost here, since Magi already located the figures and a
    VLM is both slower and vaguer about coordinates than a detector.
    """
    if not panel_chars:
        return None
    # Two lines in a panel under different names are two different people. That comes free from
    # the script, and without it the matcher can hand both to the same figure — which it did,
    # putting a kid's line on the woman standing in front of him.
    free = [c for c in panel_chars if used.get(tuple(c), name) == name]
    cands = free or panel_chars
    if len(cands) == 1:
        # One candidate is not proof it is the speaker — it is often proof the
        # detector missed someone. The son's line was tailed to his father in a
        # panel where the boy is plainly in frame and simply was not detected,
        # and a tail aimed at the wrong character is a worse error than no tail:
        # it does not look like a miss, it looks like the wrong person spoke.
        desc = (cast or {}).get(name, "").strip()
        if desc:
            try:
                from vlm_match import score
                s = score(page, cands[0], desc)
                if s is not None and s < 4.0:
                    return None
            except Exception:
                pass
        return cands[0]
    desc = (cast or {}).get(name, "").strip()
    if desc:
        try:
            from vlm_match import best_match          # optional, see scripts/vlm_match.py
            hit = best_match(page, cands, desc)
            if hit is not None:
                return cands[hit]
        except Exception:
            pass
    # Fall back to reading order by first appearance, and avoid giving every line to one figure.
    # The direction has to follow the page: sorting left-to-right on manga picks the last speaker
    # first, which measured as 0.15 speaker accuracy on Manga109 — worse than chance with two
    # figures, and a sign of a systematic flip rather than a hard problem.
    #
    # Only among candidates that have a face, when any does. Magi counts a hamster in its cage as
    # a character, and the hamster sat furthest left, so "leftmost unused" handed a boy's line to
    # the pet. This narrowing is deliberately confined to the fallback: a speaker with their back
    # turned is a real case, and when the matcher answers it should be trusted over this rule.
    facing = [c for c in cands if face_of(c, faces)] if faces else []
    order = sorted(facing or cands, key=lambda b: -b[0] if rtl else b[0])
    for c in order:
        if tuple(c) not in used:
            return c
    return order[0]


def letter(page: np.ndarray, lab: dict, script: dict, rtl: bool = False,
           n_panels: int | None = None,
           masks: list[np.ndarray] | None = None,
           faces: list[Box] | None = None) -> list[Placed]:
    H, W = page.shape[:2]
    tall = H > W * 2.0
    # An authored layout is used as given: its panels are exact and already in
    # reading order, so neither the splitting heuristics in panels_of nor the
    # geometric reading_order should get a vote.
    authored = masks is not None
    panels = lab["panels"] if authored else panels_of(lab, tall, n_panels)
    order = list(range(len(panels))) if authored else None
    chars = [list(map(float, c)) for c in (lab.get("characters") or [])]
    lines = script["lines"]
    cast = script.get("cast", {})

    # Union, not replacement. The two runs fail in opposite directions: on the
    # composed page a face the frame clips is often not found at all, while on
    # the source frame a face can be too small for the detector that the 2x
    # render then makes obvious — panel6.png returned nothing at 1024px and its
    # face is unmissable on the page. Each covers the other's blind spot, so
    # both run and the boxes are merged.
    faces = _merge_boxes(detect_faces(page), faces or [])
    # Physical reading order, computed from geometry directly. The panels list itself is
    # area-sorted (the overlap dedup did that), and trusting any downstream permutation cost a
    # punchline: "panel 2" in the script landed on the largest panel, not the third one.
    if authored:
        order_ro = list(range(len(panels)))
    else:
        bh_ = float(np.median([b[3] - b[1] for b in panels])) if panels else 1.0
        order_ro = sorted(range(len(panels)),
                          key=lambda i: (round(panels[i][1] / max(1.0, bh_)),
                                         -panels[i][0] if rtl else panels[i][0]))
    # Balloon look, measured off a reference page by scripts/measure_style.py and carried in the
    # script. Absent one, the house default applies.
    styles = {k: BalloonStyle(**v) if isinstance(v, dict) else v
              for k, v in (script.get("styles") or {}).items()}
    spk_styles = script.get("speaker_styles") or {}
    assign = assign_lines(lines, panels, chars, rtl, tall, order=order)
    # A line may pin its panel explicitly: {"panel": 2} is the third panel in reading order.
    # The dealer guesses from figure counts; on this strip it put the punchline in panel one.
    for i, line in enumerate(lines):
        if isinstance(line.get("panel"), int) and 0 <= line["panel"] < len(order_ro):
            assign[i] = order_ro[line["panel"]]
    energy = _edge_energy(page)
    placed: list[Placed] = []
    used: dict = {}
    grounded: dict = {}          # speaker -> VLM head box, asked once per speaker
    heads: list = []             # grounded heads, used for aiming and costing only

    def is_caption(line: dict) -> bool:
        return bool(line.get("caption")) or \
            line.get("speaker", "").strip().upper() in ("", "NARRATOR", "CAPTION")

    def aspect_for(cap: bool) -> float:
        return ASPECT_CAPTION if cap else (ASPECT_TALL if tall else ASPECT)

    # One type size for the page. Each balloon shrinking on its own until it fits gave 34, 29, 34
    # and 25 pixels across four panels of one strip — four different letterers, not four moments.
    # So: find the size the tightest line can hold, then set everything at it.
    px_all = []
    for line, pi in zip(lines, assign):
        pb = clip(panels[pi], W, H)
        pw, ph = int(pb[2] - pb[0]), int(pb[3] - pb[1])
        if pw >= 60 and ph >= 60:
            key = ("caption" if is_caption(line) and "caption" in styles
                   else spk_styles.get(line.get("speaker", "").strip(), "default"))
            face = (styles.get(key) or styles.get("default") or BalloonStyle()).font
            px_all.append(fit_text(line["text"], pw, ph, font=face,
                                   aspect=aspect_for(is_caption(line)))[2])
    # One size for everything on the page, captions included. Sizing the two kinds separately put
    # 25px narration beside 33px dialogue, which reads as two hands rather than one voice.
    #
    # But the tightest panel may only lower it so far. fit_text seeds from the *panel* height, so
    # on a uniform grid every panel proposes the same size and the min is that size — invisible.
    # Give the page a hero panel beside a short strip, which is the whole point of a composed
    # layout, and the strip sets the type for the page: this one came out at 11px on a 2100x2970
    # sheet, half the size the same script got on a plain 2x3 grid, and unreadable at print size.
    # Type size belongs to the page, so it has a page-derived floor; a panel that then cannot hold
    # its line is a layout problem and is reported as one rather than silently shrinking the book.
    floor_px = int(min(W, H) * 0.0105)
    page_px = min(px_all) if px_all else None
    if page_px is not None and page_px < floor_px:
        print(f"  type: tightest panel wanted {page_px}px — held at {floor_px}px for the page")
        page_px = floor_px

    # How many people speak in a panel is a fact from the script, so it is used as the number of
    # faces that must be found there before anyone is matched. Detection alone under-counts, and
    # an under-count does not look like one: one candidate is indistinguishable from a settled
    # question, and every line in the panel goes to that figure.
    srcs = lab.get("sources") or []
    for pi in set(assign):
        # Speakers are a lower bound, not the count: a panel can hold a character
        # who says nothing that beat, and in this gag it does — the son is in
        # frame for four panels and speaks in one. A line may therefore name who
        # is present with `"with": ["DAD", "SON"]`, which is the author asserting
        # the number rather than the detector guessing it.
        here = {l.get("speaker", "").strip() for l, p in zip(lines, assign)
                if p == pi and not is_caption(l) and l.get("speaker", "").strip()}
        for l, p in zip(lines, assign):
            if p == pi:
                here |= {str(n).strip() for n in (l.get("with") or []) if str(n).strip()}
        need = len(here)
        if need < 1:
            continue
        src = srcs[pi] if pi < len(srcs) else {}
        got = faces_expected(page, panels[pi], faces, need,
                             src.get("src_path"), src.get("transform"))
        faces = _merge_boxes(faces, got)
        if len(got) < need:
            print(f"  panel {pi}: script needs {need} speakers, found {len(got)} faces — "
                  f"tails may be withheld")

    # Speakers are settled per panel before any balloon is placed, so that two lines in one panel
    # are matched against each other rather than in the order they happen to be processed.
    pinned: dict = {}
    for pi in set(assign):
        names, seen = [], set()
        for line, p in zip(lines, assign):
            n = line.get("speaker", "").strip()
            if p == pi and n and not line.get("caption") and n.upper() not in ("NARRATOR", "CAPTION") \
                    and n not in seen:
                names.append(n)
                seen.add(n)
        if len(names) > 1:
            pinned[pi] = assign_speakers(names, figures_in(chars, faces, panels[pi]),
                                         cast, page, rtl)

    for i, (line, pi) in enumerate(zip(lines, assign)):
        pb = panels[pi]
        px0, py0, px1, py1 = (int(v) for v in clip(pb, W, H))
        pw, ph = px1 - px0, py1 - py0
        if pw < 60 or ph < 60:
            continue
        crop = page[py0:py1, px0:px1]

        # A caption is the author speaking, not a figure: no speaker to resolve, no tail to draw,
        # and it belongs against the frame rather than out in the art where a balloon lives.
        is_cap = is_caption(line)
        style_key = ("caption" if is_cap and "caption" in styles
                     else spk_styles.get(line.get("speaker", "").strip(), "default"))

        face = (styles.get(style_key) or styles.get("default") or BalloonStyle()).font
        bw, bh, px, wrapped = fit_text(line["text"], pw, ph, aspect=aspect_for(is_cap),
                                       force_px=page_px, font=face)
        # A shout's spikes and a thought's lobes sit outside the text ellipse. Grow the body the
        # placer reserves so the search accounts for them, rather than letting the drawing spill
        # past the box it was given (spike/lobe sizes from agent-comic-kit's renderer).
        kind = line.get("kind") if line.get("kind") in ("shout", "thought", "crystal") else "speech"
        if not is_cap and kind != "speech":
            bw, bh = bw * 1.22, bh * 1.22
        if not is_cap and is_reaction(line["text"]):
            # A reaction is one mark, not a sentence: an upright balloon around it (reference
            # 2026-12-04: the heart fills ~a third of the width, the balloon ~1.15x taller than wide).
            bw = px * 2.8
            bh = bw * 1.15
        panel_chars = figures_in(chars, faces, pb)
        # Rivals for a face are figures the script gives to *another* speaker. Not every Magi box:
        # Magi returns duplicates of one person (joke3's son came back as a 479px box and a 316px
        # box inside it), and "the smaller box owns the face" then took the son's face away from
        # the son. And not figures_in()'s estimates, which are built from the face itself.
        me = line.get("speaker", "").strip()
        magi_here = [list(b) for n, b in (pinned.get(pi) or {}).items() if n != me]
        magi_here += [list(k) for k, n in used.items() if n != me]
        spk = None
        if not is_cap:
            # The script may say where the speaker is outright: {"at": [x, y]} in page pixels.
            # On stylised art the face detector goes blind and the positional fallback guesses;
            # the writer placing one point beats both, and it is the same authority the panel
            # pin already grants.
            spk = None
            if isinstance(line.get("at"), (list, tuple)) and len(line["at"]) == 2:
                ax, ay = float(line["at"][0]), float(line["at"][1])
                spk = [ax - 70, ay - 70, ax + 70, ay + 70]
            if spk is None:
                spk = (pinned.get(pi) or {}).get(line.get("speaker", "").strip())
            if spk is None:
                spk = resolve_speaker(line.get("speaker", ""), cast, panel_chars, page,
                                      used, rtl=rtl, faces=faces)
            if spk:
                used[tuple(spk)] = line.get("speaker", "")
            # A speaker with no face of its own — not human, or turned away — has only the top
            # band of its rectangle to aim at. Ask the VLM where the described head is, once per
            # speaker, and treat the answer as a detected face if it lies inside the figure.
            desc = (cast or {}).get(line.get("speaker", "").strip(), "").strip()
            if spk and desc and not face_of(spk, own_faces(spk, magi_here, faces + heads)):
                key = line.get("speaker", "").strip()
                if key not in grounded:
                    try:
                        from vlm_match import locate_head
                        grounded[key] = locate_head(page, desc)
                    except Exception:
                        grounded[key] = None
                hb = grounded[key]
                if hb and intersect(hb, spk) > 0.6 * area(hb):
                    # Kept apart from `faces`: that list also seeds figures_in(), and a grounded
                    # head there grew a phantom figure that took a later line in pair_kitchen.
                    heads.append(hb)

        # Cost surface. Figure cost is modulated by local detail rather than filled flat across
        # the character's bounding box: a rectangle around a standing figure also covers the wall
        # behind their shoulder, and charging that as occupied is what pushed balloons into the
        # margins of crowded panels. Where the box is flat, it is cheap; where the drawing is, it
        # is not. The head keeps a floor, because a face must stay expensive even when it is
        # smoothly shaded.
        e = _edge_energy(crop)
        cost = 0.55 * e
        if masks is not None:
            # Outside the polygon is not expensive, it is unavailable: those
            # pixels belong to the next panel or to the gutter. Priced as a ban
            # for the same reason overlapping a sibling balloon is — a finite
            # cost is a bargain the optimiser will take when the panel is tight.
            out_of = masks[pi][py0:py1, px0:px1] <= 128
            cost = cost + 60.0 * out_of.astype(np.float32)
        det = cv2.GaussianBlur(e, (0, 0), max(3, min(crop.shape[:2]) / 40))
        det = det / max(1e-6, float(det.max()))
        for c in panel_chars:
            lc = [c[0] - px0, c[1] - py0, c[2] - px0, c[3] - py0]
            _mul_fill(cost, lc, det, 1.5)
            # The head band is the top of the character's *rectangle*, so it stretches across
            # whatever the figure happens to be standing in front of. Narrow it to where the
            # drawing actually is before charging for it, or a wall beside someone's head costs
            # as much as the face — which is what drove balloons into the panel margins.
            fb = face_of(c, own_faces(c, magi_here, faces + heads))
            if fb is not None:
                # A known face is a better head than the top 45% of a rectangle. Pad it by half a
                # face for hair and headgear; the band itself, on a figure whose limbs span the
                # frame, priced the whole top of the page as a head.
                pw_, ph_ = (fb[2] - fb[0]) * 0.5, (fb[3] - fb[1]) * 0.5
                band = [max(lc[0], fb[0] - px0 - pw_), max(lc[1], fb[1] - py0 - ph_),
                        min(lc[2], fb[2] - px0 + pw_), min(lc[3], fb[3] - py0 + ph_)]
            else:
                band = _head_region(lc, det)
            _mul_fill(cost, band, det, 2.2)
            if fb is not None:
                _mul_fill(cost, [fb[0] - px0, fb[1] - py0, fb[2] - px0, fb[3] - py0],
                          det, 2.0, floor=0.8)   # a detected face is never cheap to cover
        # An explicit speaker point is a face by declaration, and a face is never covered. The
        # small box carries no drawing-detail cost on flat art, so without a ban the proximity
        # pull parked the balloon exactly on top of the head it was pointing at.
        if spk is not None and isinstance(line.get("at"), (list, tuple)):
            # Keep a balloon's width of air around the declared face, not a 20px sliver: the
            # proximity pull parks the balloon flush against whatever edge the ban allows, and
            # glued to the chin it read as a sticker on the drawing. The tail exists precisely
            # so the balloon does not have to stand next to the mouth.
            _fill(cost, [spk[0] - px0 - bw * 0.45, spk[1] - py0 - bh * 2.2,
                         spk[2] - px0 + bw * 0.45, spk[3] - py0 + bh * 2.2], 25.0)
        prior = [q for q in placed if q.panel == pi]
        for q in prior:
            # Overlapping a sibling is not a trade-off a letterer makes, so it is priced as a ban
            # rather than a cost. At 2.5 the optimiser bought a 7% overlap because everywhere else
            # in a crowded panel scored worse — which is exactly the sort of bargain a finite
            # penalty invites. The pad scales with the balloon so it holds at any panel size.
            pad = max(4.0, bw * 0.05)
            _fill(cost, [q.box[0] - px0 - pad, q.box[1] - py0 - pad,
                         q.box[2] - px0 + pad, q.box[3] - py0 + pad], 25.0)
        for q in prior:
            # The converse of the shade below: this balloon must not sit on a sibling's tail.
            # Placed second, "Yamete!" landed squarely across the octopus's tail and the eye read
            # the tail as leaving the new balloon — the maid's shout, attributed to the octopus.
            if q.tail:
                qc = center(q.box)
                lw = int(max(12.0, bw * 0.12))
                lane = np.zeros(cost.shape, np.uint8)
                cv2.line(lane, (int(qc[0] - px0), int(qc[1] - py0)),
                         (int(q.tail[0] - px0), int(q.tail[1] - py0)), 1, lw)
                cost += 25.0 * lane.astype(np.float32)
        if prior:
            # Two balloons in one panel are read top-down (and start-to-end across), so a reply
            # placed above the line it answers inverts the exchange. Merely avoiding overlap does
            # not prevent that: the top of the panel stays the cheapest region, so the second
            # balloon drifts up beside the first and gets read first.
            # The line just before this one, not the topmost in the panel. With three balloons the
            # min is the first one, which sits at the top of the panel and forbids nothing — so
            # the third landed above the second and the exchange read backwards.
            last = max(prior, key=lambda q: q.index)
            top, left = last.box[1] - py0, last.box[0] - px0
            yy, xx = np.mgrid[0:cost.shape[0], 0:cost.shape[1]].astype(np.float32)
            above = np.clip((top + bh * 0.5 - yy) / max(1.0, bh), 0.0, 1.0)
            cost += 1.2 * above
            # Two balloons at the same height read left to right, so a reply beside its own line
            # rather than under it is read first even though nothing overlaps. Charge for sitting
            # back along the reading direction unless it is clearly below.
            back = np.clip(((left - xx) if not rtl else (xx - left)) / max(1.0, bw), 0.0, 1.0)
            # "Beside" is a looser gate than "above": a balloon half a height lower still reads as
            # being on the same line. Reusing the strict gate made this term vanish exactly where
            # it was needed — the reply sat 111px below a 228px-tall balloon and scored 0.01.
            beside = np.clip((top + bh - yy) / max(1.0, bh), 0.0, 1.0)
            # Weighted above the speaker-proximity pull (0.90). When the second speaker stands to
            # the left of the first, those two want opposite things, and proximity winning means
            # the reply is read before the line it answers. Losing the pull costs a longer tail;
            # losing the order costs the joke.
            cost += 1.8 * back * beside

        # A tail has to travel from the balloon to its speaker's face, and a letterer never routes
        # one across another balloon. So the region hidden behind an already-placed balloon, as
        # seen from this speaker, is not available: sitting there means the tail crosses. Two
        # stacked balloons under one figure produced exactly that — the lower one's tail ran up
        # through the upper one's last line of text.
        if spk and prior:
            # Cast from the head, not the figure's centre: the tail aims at the mouth, and a
            # standing figure's centre sits at the waist — low enough that the shadow fell
            # somewhere the tail never travels.
            sx, sy = center(head_box(spk, own_faces(spk, magi_here, faces + heads)))
            shade = np.zeros(cost.shape, np.float32)
            far = float(max(pw, ph)) * 3.0
            for q in prior:
                pts = []
                for qx, qy in ((q.box[0], q.box[1]), (q.box[2], q.box[1]),
                               (q.box[2], q.box[3]), (q.box[0], q.box[3])):
                    vx, vy = qx - sx, qy - sy
                    n = max(1e-6, math.hypot(vx, vy))
                    pts.append((qx - px0, qy - py0))
                    pts.append((qx + vx / n * far - px0, qy + vy / n * far - py0))
                hull = cv2.convexHull(np.array(pts, np.float32)).astype(np.int32)
                cv2.fillConvexPoly(shade, hull, 1.0)
            cost += 3.0 * shade
        ys = np.linspace(0.0, 1.0, cost.shape[0], dtype=np.float32)[:, None]
        cost += 0.30 * ys
        if is_cap:
            # The margin rule is inverted for narration: where a balloon must stay clear of the
            # frame, a caption is pinned to it — the reader takes the corner box as the author's
            # voice precisely because it sits outside the space the figures occupy.
            cost -= 0.70 * _edge_margin(cost.shape, bw * 0.20)
            xs = np.linspace(0.0, 1.0, cost.shape[1], dtype=np.float32)[None, :]
            cost += 0.50 * (1.0 - xs if rtl else xs)      # start-of-line corner
        else:
            # Keep off the panel border. Real balloons sit 0.28 of their own width in from the
            # edge on single-artist colour pages and 0.64 on webtoon; ours were landing at 0.01, hard
            # against the frame, because a corner is always the cheapest flat region on the map.
            # …unless this comic lets balloons cross the frame. On pages that do it, a balloon
            # riding the border is a deliberate device, not an error, and charging to avoid it
            # throws away the best space in a crowded panel.
            if not (styles.get(style_key) or styles.get("default") or BalloonStyle()).breakout:
                cost += 0.55 * _edge_margin(cost.shape, bw * (0.55 if tall else 0.28))
        if spk:
            # Pull toward the head, not the rectangle's centre. For a standing figure the two are
            # close enough; for one whose tentacles span the frame the centre is the middle of the
            # page — on somebody else — and the cheapest spot "near" it was the floor.
            hb = head_box(spk, own_faces(spk, magi_here, faces + heads))
            sx, sy = center([hb[0] - px0, hb[1] - py0, hb[2] - px0, hb[3] - py0])
            yy, xx = np.mgrid[0:cost.shape[0], 0:cost.shape[1]].astype(np.float32)
            d = np.sqrt(((xx - sx) / max(1, pw)) ** 2 + ((yy - sy) / max(1, ph)) ** 2)
            # Weighted to actually decide the placement. At 0.45 it lost to the top bias and the
            # edge margin, so a balloon would settle at the far end of a wide panel from its own
            # speaker — and the tail, clamped to its measured length, then stopped on whoever
            # stood in between.
            cost += 0.90 * (d / max(1e-6, d.max()))

        x, y, sc = best_window(cost, int(round(bw)), int(round(bh)))
        if not is_cap and not is_reaction(line["text"]):   # one mark: nothing to re-wrap
            # A letterer re-wraps a line to fit the space it has. Sized only at the measured 2:1,
            # a three-line balloon outgrew the gap beside the octopus's head by 60px and the
            # placer sent it to the floor, 900px from the speaker, rather than set the same words
            # in two wider lines or four narrower ones. Each alternative is placed on this same
            # surface — cost is per pixel, so sizes compare — and pays a little for leaving the
            # measured aspect, so the default still wins wherever it fits.
            grow = 1.22 if kind != "speech" else 1.0
            for k_asp in (0.65, 1.5):
                a_bw, a_bh, _, a_lines = fit_text(line["text"], pw, ph,
                                                  aspect=aspect_for(False) * k_asp,
                                                  force_px=px, font=face)
                if a_lines == wrapped:
                    continue
                a_bw, a_bh = a_bw * grow, a_bh * grow
                if a_bw > pw * 0.95 or a_bh > ph * 0.95:
                    continue
                ax, ay, asc = best_window(cost, int(round(a_bw)), int(round(a_bh)))
                if asc + 0.12 * abs(math.log(k_asp)) < sc:
                    x, y, sc, bw, bh, wrapped = ax, ay, asc + 0.12 * abs(math.log(k_asp)), \
                        a_bw, a_bh, a_lines
        if os.environ.get("BP_DEBUG_DIR"):
            # Render the intermediate: the cost surface this balloon was placed on, with the box.
            dbg = cv2.applyColorMap(np.uint8(255 * np.clip(cost / max(1e-6, float(
                np.percentile(cost, 99))), 0, 1)), cv2.COLORMAP_INFERNO)
            cv2.rectangle(dbg, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 255, 0), 3)
            cv2.imwrite(os.path.join(os.environ["BP_DEBUG_DIR"], f"cost_{i:02d}.png"), dbg)
            print(f"  [debug] line {i} spk={spk and [round(v) for v in spk]} "
                  f"faces={[[round(v) for v in f] for f in (faces or [])]}", flush=True)
        box = [float(x + px0), float(y + py0), float(x + px0 + round(bw)),
               float(y + py0 + round(bh))]
        placed.append(Placed(index=i, speaker=line.get("speaker", ""), text=line["text"],
                             box=box,
                             tail=None if is_cap else tail_for(
                                 box, spk, tall=tall, faces=own_faces(spk, magi_here, faces + heads)),
                             speaker_box=spk, panel=pi, font_px=px, lines=wrapped,
                             kind="caption" if is_cap else kind, style=style_key))
    return placed


def own_faces(fig: Box | None, figs: list[Box], faces: list[Box] | None) -> list[Box] | None:
    """The faces that belong to `fig`: not ones a smaller figure in the panel already contains.

    A figure box is a rectangle, and a sprawling one — an octopus whose tentacles reach both
    edges of the frame — contains everybody else's face too. face_of() then handed the octopus the
    maid's face, its line got a tail into her mouth, and its head band (the top 45% of a page-wide
    box) banned the top half of the page, so both balloons sank to the floor. A face inside two
    figures is the smaller one's: the big box contains it by accident, the small one by fact.
    """
    if not faces or fig is None:
        return faces
    a = area(fig)
    out = []
    for f in faces:
        rivals = [g for g in figs if g is not fig and list(g) != list(fig) and area(g) < a
                  and intersect(f, g) > 0.6 * area(f)]
        if not rivals:
            out.append(f)
    return out


def _merge_boxes(a: list[Box], b: list[Box], iou: float = 0.35) -> list[Box]:
    """a plus whatever in b it does not already cover — one head, one box."""
    out = [list(map(float, x)) for x in a]
    for c in b:
        ac = area(c)
        if all(intersect(c, k) < iou * min(ac, area(k)) for k in out):
            out.append([float(v) for v in c])
    return out


def _edge_margin(shape, gap: float) -> np.ndarray:
    """1 at the panel border, falling to 0 once `gap` pixels inside."""
    h, w = shape
    g = max(2.0, gap)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.minimum.reduce([xx, yy, (w - 1) - xx, (h - 1) - yy])
    return np.clip(1.0 - d / g, 0.0, 1.0)


def _head_region(char_local, det: np.ndarray):
    """Tighten the top band of a character box onto the detailed part of it — the head."""
    h, w = det.shape
    x0, y0, x1, y1 = (int(round(v)) for v in char_local)
    y1h = y0 + int(0.45 * (y1 - y0))
    x0, y0, x1, y1h = max(0, x0), max(0, y0), min(w, x1), min(h, y1h)
    if x1 - x0 < 8 or y1h - y0 < 8:
        return [x0, y0, x1, y1h]
    band = det[y0:y1h, x0:x1]
    col = band.mean(0)
    thr = float(np.percentile(col, 55))
    idx = np.nonzero(col >= thr)[0]
    if len(idx) < 4:
        return [x0, y0, x1, y1h]
    return [x0 + int(idx.min()), y0, x0 + int(idx.max()) + 1, y1h]


def _mul_fill(cost: np.ndarray, box, det: np.ndarray, value: float, floor: float = 0.0) -> None:
    """Add cost across `box` in proportion to how much drawing is actually there."""
    h, w = cost.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        cost[y0:y1, x0:x1] += value * np.maximum(det[y0:y1, x0:x1], floor)


def _fill(cost: np.ndarray, box, value: float) -> None:
    h, w = cost.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        cost[y0:y1, x0:x1] += value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("script")
    ap.add_argument("--out", default="lettered")
    ap.add_argument("--host", default=os.environ.get("BP_GPU_HOST", ""))
    ap.add_argument("--python", default=os.environ.get("BP_GPU_PYTHON", "python3"))
    ap.add_argument("--rtl", action="store_true")
    ap.add_argument("--panels", type=int, default=0,
                    help="panel count, for a concatenated strip with no gutters to detect")
    ap.add_argument("--layout", default="",
                    help="panel-layout export (layout.json): use its panels, "
                         "polygons and reading order instead of running Magi")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    page = cv2.imread(a.page)
    if page is None:
        raise SystemExit(f"cannot read {a.page}")
    with open(a.script) as f:
        script = json.load(f)

    masks = faces = None
    if a.layout:
        lab, masks, faces = lab_from_layout(a.layout)
        if (lab["width"], lab["height"]) != (page.shape[1], page.shape[0]):
            raise SystemExit(f"layout is {lab['width']}x{lab['height']} but the page is "
                             f"{page.shape[1]}x{page.shape[0]} — they must match")
        src = "layout"
    else:
        lab = label_page(a.page, a.host, a.python)
        src = "magi"
    print(f"{os.path.basename(a.page)}: {page.shape[1]}x{page.shape[0]}, "
          f"{len(lab.get('panels') or [])} panels ({src}), "
          f"{len(faces) if faces is not None else len(lab.get('characters') or [])} figures, "
          f"{len(script['lines'])} lines")

    layout = letter(page, lab, script, rtl=a.rtl, n_panels=a.panels or None,
                    masks=masks, faces=faces)
    stem = os.path.splitext(os.path.basename(a.page))[0]
    dump(layout, os.path.join(a.out, f"{stem}.layout.json"))
    out_img = os.path.join(a.out, f"{stem}.lettered.png")
    st = {k: BalloonStyle(**v) if isinstance(v, dict) else v
          for k, v in (script.get('styles') or {}).items()}
    # PNG, not JPEG: q92 rang around every black-on-white edge, and that halo is exactly what the
    # anti-aliasing removed — the outline and the letters looked badly aliased again on output.
    cv2.imwrite(out_img, render(page, layout, tall=page.shape[0] > page.shape[1] * 2, styles=st))
    for p in layout:
        print(f"  panel {p.panel:>2}  {p.speaker:<8} {'tail' if p.tail else 'no tail':<8} "
              f"{p.text[:44]}")
    print(f"-> {out_img}\n-> {os.path.join(a.out, f'{stem}.layout.json')}")


if __name__ == "__main__":
    main()
