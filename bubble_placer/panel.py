"""Letter ONE finished panel: art in, the same art with balloons out.

This is the production path picked on 2026-11-22 (alex-comic-lora lettering comparison): balloons go
inside the panel, agent-comic-kit places and draws them by default, bubble-placer on panels where it
reads better. Which one suits a frame is not predictable yet, so `placer` is a per-panel choice.

    lines = [{"speaker": "ALEX", "text": "Hmm...", "kind": "speech", "at": [0.7, 0.2]}, ...]
    img, layout = letter_panel(pil_image, lines, placer="ack")

Who speaks is resolved to a face, and the tail aims at that face's MOUTH:
  - `at` [x, y] (fractions of the panel) given: faces go to speakers nearest first, one face per
    speaker name. A rough guess is enough; hand-typed points missed faces by 0.2-0.3 of the
    panel, which is what produced tails pointing at bare wall. A speaker left without a face (an
    octopus the detector cannot see) keeps its own point.
  - no `at`: speakers get faces left to right in the order they first speak.
  - no face found: the point itself (or no tail if there is no point either).
  - `"object": true` (a lamp, a phone, a radio talks): faces are not searched for that line; `at` is
    a point on the thing, the tail aims at it and the balloon may sit right next to it.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
from PIL import Image

from . import rich

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(ROOT, "assets", "fonts")
DEFAULT_FONT = "ComicNeue"
FREE_TILT = 8.0                  # default tilt of bubble-less text, degrees (alternates sign)
FALLBACK_FONT = "BalsamiqSans"   # comic-looking and has Cyrillic; used when the chosen font lacks a letter
PLACERS = ("ack", "bp")
KINDS = ("speech", "shout", "thought", "whisper", "free", "caption")
# `size` is px at a 1080-wide panel and scales with the panel. Clients that pre-scale it to their own
# width (166 on a 4096 panel) got it scaled twice: a one-line shout 34% of the page wide
# ("занадто великий бабл", 2026-11-29). Outside this range it is clamped and the layout says so.
MIN_SIZE, MAX_SIZE = 16.0, 56.0
CAPTION_SCALE = 0.8   # caption text vs speech text; full size read as shouting (Paris, 2026-11-23)


def font_path(name: str | None) -> str:
    """A font from assets/fonts by name (no extension), or an absolute path."""
    name = name or DEFAULT_FONT
    if os.path.isabs(name):
        return name
    p = os.path.join(FONT_DIR, name + ".ttf")
    if not os.path.exists(p):
        raise ValueError(f"unknown font {name!r}; have: "
                         + ", ".join(sorted(f[:-4] for f in os.listdir(FONT_DIR) if f.endswith(".ttf"))))
    return p


def covers(path: str, text: str) -> bool:
    """True if the font has a glyph for every non-space character of text."""
    from fontTools.ttLib import TTFont
    cmap = TTFont(path, lazy=True).getBestCmap()
    return all(ord(c) in cmap for c in text if not c.isspace())


FACE_PAD = 0.05   # a detected face box grows by this share of its size on each side (0.25 left no room beside a head)


def detect(img_bgr: np.ndarray) -> list[tuple[tuple[float, float], list[float]]]:
    """(mouth point as fractions, padded face box in px) per detected face, left to right.
    Mouth = 0.78 down the face box."""
    from .letter import detect_faces
    h, w = img_bgr.shape[:2]
    out = []
    for b in detect_faces(img_bgr):
        # a speck under 3% of the short side is a false hit (a lamp highlight was a 'face', 2026-11-23)
        if max(b[2] - b[0], b[3] - b[1]) < 0.03 * min(w, h):
            continue
        pw, ph = FACE_PAD * (b[2] - b[0]), FACE_PAD * (b[3] - b[1])
        box = [max(0.0, b[0] - pw), max(0.0, b[1] - ph), min(float(w), b[2] + pw), min(float(h), b[3] + ph)]
        out.append((((b[0] + b[2]) / 2 / w, (b[1] + 0.78 * (b[3] - b[1])) / h), box))
    return sorted(out)


def mouths(img_bgr: np.ndarray) -> list[tuple[float, float]]:
    """Mouth point of every detected face, as fractions, left to right."""
    return [m for m, _ in detect(img_bgr)]


NO_FACE_KINDS = ("caption", "narration", "free")   # no tail, so they never claim a mouth


def _assign(dist: dict[str, list[float]], n_faces: int) -> dict[str, int]:
    """Speaker -> face index, as many speakers matched as there are faces, least total distance.

    Not greedy. Nearest-first gave the man's face to ALEX, whose point (0.235 away) happened to be
    nearer it than MAN's own (0.342), and pushed MAN onto the woman — the totals are 0.86 that way
    and 0.69 the right way (prod history 2026-11-23 134117). Speakers on one panel are few, so
    every assignment is tried.
    """
    import itertools
    names = list(dist)
    best, best_cost = {}, None
    k = min(len(names), n_faces)
    if k > 6 or n_faces > 10:      # a crowd: exhaustive search explodes, nearest-first is fine
        pairs = sorted((dist[w][j], w, j) for w in names for j in range(n_faces))
        taken: set = set()
        for _, w, j in pairs:
            if w not in best and j not in taken:
                best[w] = j
                taken.add(j)
        return best
    for who in itertools.combinations(names, k):
        for faces in itertools.permutations(range(n_faces), k):
            c = sum(dist[w][j] for w, j in zip(who, faces))
            if best_cost is None or c < best_cost:
                best, best_cost = dict(zip(who, faces)), c
    return best


def resolve_speakers(lines: list[dict], faces: list[tuple[float, float]]) -> list[tuple[float, float] | None]:
    """One speaker point per line (fractions), see the module docstring for the rules.

    With `at`, faces are handed out per speaker, nearest first, one speaker per face. Snapping each
    line to its own nearest face let two speakers share one mouth: an octopus the face detector
    cannot see, clicked on its head 0.44 of the panel away, still got the only face found — the
    maid's — and both tails went to her (prod history 2026-11-25 191343, rated bad). A distance
    cap was tried first and is wrong: typed points miss their own face by 0.3 routinely (1238 prod
    requests replayed), so the only reliable signal is that two names are two people.
    """
    # Distance from each speaker to each face: the nearest of that speaker's own `at` points.
    dist: dict[str, list[float]] = {}
    for ln in lines:
        at = ln.get("at")
        if at is None or ln.get("object") or ln.get("kind") in NO_FACE_KINDS:
            continue
        ds = [math.hypot(f[0] - at[0], f[1] - at[1]) for f in faces]
        who = ln.get("speaker", "")
        dist[who] = [min(a, b) for a, b in zip(dist[who], ds)] if who in dist else ds
    face_of = _assign(dist, len(faces))
    order: dict[str, int] = {}
    pts = []
    for ln in lines:
        at = ln.get("at")
        who = ln.get("speaker", "")
        if at is not None and not ln.get("object") and who in face_of \
                and ln.get("kind") not in NO_FACE_KINDS:
            pts.append(faces[face_of[who]])
        elif at is not None and faces and ln.get("kind") in NO_FACE_KINDS and not ln.get("object"):
            # unchanged from before: these lines were snapped too, and they have no tail to aim
            pts.append(min(faces, key=lambda f: math.hypot(f[0] - at[0], f[1] - at[1])))
        elif at is not None:
            pts.append((float(at[0]), float(at[1])))
        elif ln.get("kind") in ("caption", "narration"):
            pts.append(None)
        else:
            k = order.setdefault(who, len(order))
            pts.append(faces[k] if k < len(faces) else None)
    return pts


def busy_map(im: Image.Image):
    """busy(rect_px) -> 0..1: share of edge pixels under a rect (Canny at <=512 px, summed-area table).
    Flat sky, walls and floor score near 0; faces, hands, props and textures score high."""
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    k = min(1.0, 512 / max(h, w))
    small = cv2.resize(g, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    edges = (cv2.Canny(small, 60, 160) > 0).astype(np.float64)
    return coverage(edges, k, norm=0.25)   # an edge share of 25% already counts as fully busy


def coverage(mask: np.ndarray, k: float, norm: float = 1.0):
    """cov(rect_px) -> 0..1: mean of `mask` (values 0..1, drawn at k x the panel size) under a rect,
    divided by norm and capped at 1. A summed-area table: 4 lookups per rect, whatever the shape."""
    sat = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sh, sw = mask.shape

    def busy(r):
        x0, y0 = int(max(0, r[0] * k)), int(max(0, r[1] * k))
        x1, y1 = int(min(sw, r[2] * k)), int(min(sh, r[3] * k))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        tot = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
        return min(1.0, tot / ((x1 - x0) * (y1 - y0)) / norm)
    return busy


def shape_mask(shapes: list, w: int, h: int):
    """Rasterise avoid shapes (fractions) at <=512 px -> (mask 0/1, k). Rect [x0,y0,x1,y1] or polygon
    [[x,y], ...]."""
    from PIL import ImageDraw
    k = min(1.0, 512 / max(w, h))
    sw, sh = max(1, int(w * k)), max(1, int(h * k))
    canvas = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(canvas)
    for sh_ in shapes:
        pts = _poly(sh_)
        d.polygon([(x * sw, y * sh) for x, y in pts], fill=1)
    return np.array(canvas, np.uint8), k


def _poly(shape) -> list[tuple[float, float]]:
    if isinstance(shape[0], (int, float)):
        x0, y0, x1, y1 = shape
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(float(p[0]), float(p[1])) for p in shape]


def check_avoid(avoid) -> list:
    """Validate avoid shapes: rect [x0, y0, x1, y1] (x0<x1, y0<y1) or polygon [[x, y], ...] (>=3 points),
    all fractions 0..1."""
    out = []
    for b in avoid or []:
        if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            b = [float(v) for v in b]
            if not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
                raise ValueError(f"avoid rect must be [x0, y0, x1, y1] fractions with x0<x1, y0<y1, got {b}")
            out.append(b)
        elif (isinstance(b, (list, tuple)) and len(b) >= 3
              and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in b)):
            b = [[float(p[0]), float(p[1])] for p in b]
            if not all(0 <= v <= 1 for p in b for v in p):
                raise ValueError(f"avoid polygon points must be fractions 0..1, got {b}")
            out.append(b)
        else:
            raise ValueError(f"avoid item must be a rect [x0, y0, x1, y1] or a polygon [[x, y], ...], got {b}")
    return out


def _ack(im: Image.Image, lines, pts, font: str, size: float, faces=(), avoid=(), rects=(), people=None):
    from . import ack
    w, h = im.size
    scale = w / 1080

    def ksize(kind, s):
        return s * CAPTION_SCALE if kind == "narration" else s * 0.85 if kind == "whisper" else s * 1.6 if kind == "free" else s

    def measure_fn(kind, text, width_px, size_px):
        b = ack.Bubble(kind=kind, text=text, at=(0, 0), width=width_px, size=ksize(kind, size_px))
        return ack.measure(b, font, scale)[3:5]
    positions = {f"s{n}": list(p) for n, p in enumerate(pts) if p is not None}
    # every detected face is an obstacle, not only the speakers': a silent character's face got
    # covered by the other one's balloon (fireworks p2/p3, 2026-11-22)
    for n, f in enumerate(faces):
        if all(math.hypot(f[0] - p[0], f[1] - p[1]) > 1e-6 for p in positions.values()):
            positions[f"f{n}"] = list(f)
    entries = [(f"k{n}", ln.get("kind", "speech"), ln["text"], f"s{n}") for n, ln in enumerate(lines)]
    avoid_cov = coverage(*shape_mask(avoid, w, h)) if avoid else None
    body_cov = None
    if people is not None:
        k = min(1.0, 512 / max(w, h))
        small = cv2.resize(people, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        body_cov = coverage(small / 255.0, k)
    face_rects = {}                       # each position that IS a detected mouth gets that face's real box
    for key, p in positions.items():
        for f, r in zip(faces, rects):
            if math.hypot(f[0] - p[0], f[1] - p[1]) < 1e-6:
                face_rects[key] = tuple(r)
    place = ack.auto_place(entries, w, h, None, "ltr", size, scale, measure_fn, positions, (),
                           busy_map(im), face_rects, avoid_cov, body_cov,
                           objects=[f"s{n}" for n, ln in enumerate(lines) if ln.get("object")])
    bubbles, layout = [], []
    n_free = 0
    for key, kind, text, _s in entries:
        p = place[key]
        tilt = 0.0
        if kind == "free":  # the line's own tilt, else alternate +8 / -8 degrees like hand lettering
            given = lines[int(key[1:])].get("tilt")
            tilt = float(given) if given is not None else (FREE_TILT if n_free % 2 == 0 else -FREE_TILT)
            n_free += 1
        b = ack.Bubble(kind=kind, text=text, at=(p["at"][0] * w, p["at"][1] * h), width=p["width"] * w,
                       size=ksize(kind, size), tail=(p["tail"][0] * w, p["tail"][1] * h) if p.get("tail") else None,
                       tilt=tilt)
        bubbles.append(b)
        layout.append({"kind": kind, "text": text, "at": list(b.at), "width": b.width,
                       "tail": list(b.tail) if b.tail else None, **({"tilt": tilt} if kind == "free" else {})})
    out = ack.render(im, bubbles, font, scale)
    for b, rec in zip(bubbles, layout):
        if rec["tail"] is not None:
            rec["tail_drawn"] = list(b.info["tip"]) if b.info.get("tip") else None   # after length cap
    return out, layout


def _bp(im: Image.Image, lines, pts, font: str):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from letter_page import letter            # noqa: E402  (the whole-page letterer, run on one panel)
    from .letter import render
    from .style import BalloonStyle
    arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    lab = {"width": w, "height": h, "panels": [[0, 0, w, h]], "characters": []}
    script_lines = []
    for n, (ln, p) in enumerate(zip(lines, pts)):
        d = {"speaker": f"S{n}", "text": ln["text"], "kind": ln.get("kind", "speech")}
        if p is not None:
            d["at"] = [p[0] * w, p[1] * h]
        script_lines.append(d)
    placed = letter(arr, lab, {"cast": {}, "lines": script_lines},
                    masks=[np.full((h, w), 255, np.uint8)], faces=[])
    out = render(arr, placed, faces=[], styles={"default": BalloonStyle(font=font)})
    layout = [{"kind": p.kind, "text": p.text, "box": list(p.box), "tail": list(p.tail) if p.tail else None}
              for p in placed]
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)), layout


TRAIN_CHARS = 64   # one block's budget; a speech longer than this goes out as a train
# A train past these shares of the panel is too much text for one frame (the eval's footprint
# limits; the reference train is 6.4% fill, 36% height). Still lettered, but the layout warns —
# splitting the speech across panels is the writer's call, not the letterer's (operator, 2026-12-03).
TRAIN_MAX_FILL, TRAIN_MAX_HEIGHT = 0.09, 0.45


def wants_train(ln: dict) -> bool:
    """`"train": true/false` decides; unset, a long speech or one with paragraphs becomes a train.
    Only speech: a shout or a caption keeps its own shape."""
    t = ln.get("train")
    if t is not None:
        if not isinstance(t, bool):
            raise ValueError(f"train must be true or false, got {t!r}")
        return t
    text = rich.plain(str(ln["text"]))
    return ln.get("kind", "speech") == "speech" and (len(text) > TRAIN_CHARS or "\n\n" in text.strip())


def _in_order(lines, is_train, balloons, extra):
    it, ie = iter(balloons), iter(extra)
    return [next(ie) if t else next(it) for t in is_train]


def _centre_y(b: dict) -> float:
    """Centre y, px, of a placed balloon: `box` from bp, `at` from ack."""
    return (b["box"][1] + b["box"][3]) / 2 if b.get("box") else b["at"][1]


def _trains(im, out, trains, fp, size, rects, mask, floors):
    """Draw each train onto the already lettered panel. What the other balloons drew (the pixels
    that changed) is kept off, as are all faces; the tail goes to the resolved speaker."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from train_page import letter_train          # noqa: E402
    from .train import draw_train, bounds
    src = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    page = cv2.cvtColor(np.array(out.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = page.shape[:2]
    person = mask          # None: letter_train asks SAM3 itself (bp never did)
    layout = []
    for (ln, p), floor in zip(trains, floors):
        drawn = (np.abs(page.astype(np.int16) - src).max(axis=2) > 24).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(drawn, np.ones((15, 15), np.uint8)))
        keep_off = [(x, y, x + bw, y + bh) for x, y, bw, bh, a in st[1:] if a > 200]
        mouth = (p[0] * w, p[1] * h) if p else None
        t, info = letter_train(page, [rich.plain(str(ln["text"]))], size=size, font=fp,
                               faces=[list(r) for r in rects], person=person, mouth=mouth,
                               keep_off=keep_off, below=floor or None, log=lambda *_: None)
        page = draw_train(page, t)
        bx = bounds(t)
        fill = sum((b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) for b in t.blocks) / (w * h)
        tall = (bx[3] - bx[1]) / h
        warn = None
        if not info["fits"] or fill > TRAIN_MAX_FILL or tall > TRAIN_MAX_HEIGHT:
            warn = (f"too much text for one panel: the train takes {fill:.0%} of the panel and "
                    f"{tall:.0%} of its height (fits up to {TRAIN_MAX_FILL:.0%} / "
                    f"{TRAIN_MAX_HEIGHT:.0%}) at {t.font_px}px — split this speech across panels")
        layout.append({"kind": "train", "text": ln["text"], "beats": info["beats"],
                       "box": [float(v) for v in bounds(t)],
                       "blocks": [[float(v) for v in b.box] for b in t.blocks],
                       "font_size_px": t.font_px,
                       "tail": [float(v) for v in t.tail[0]] if t.tail else None,
                       **({"warning": warn} if warn else {})})
    return Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)), layout


def letter_panel(im: Image.Image, lines: list[dict], placer: str = "ack", font: str | None = None,
                 size: float = 40.0, avoid: list | None = None,
                 people: bool | np.ndarray = True) -> tuple[Image.Image, dict]:
    """Returns the lettered panel and a layout record (pixels of this image) for checking or editing.

    avoid: rects [x0, y0, x1, y1] or polygons [[x, y], ...], fractions of the panel: things balloons
    should not cover (a prop the face detector cannot know about). A weighted cost, not a ban: when
    there is no other room a balloon may still go there. Placer "ack" only.
    people: True = ask SAM3 (ComfyUI) for person silhouettes, False = guess bodies from faces, or a
    ready HxW uint8 mask. layout["person_mask"] says which was used; layout["_people"] holds the mask.
    """
    asked = size
    size = min(max(float(size), MIN_SIZE), MAX_SIZE)
    avoid = check_avoid(avoid)
    if avoid and placer != "ack":
        raise ValueError("avoid works with placer 'ack' only")
    if placer not in PLACERS:
        raise ValueError(f"placer must be one of {PLACERS}, got {placer!r}")
    lines = [dict(ln) for ln in lines]
    for ln in lines:
        if not rich.plain(str(ln.get("text", ""))).strip():
            raise ValueError("every line needs non-empty text")
        kind = ln.get("kind") or "speech"
        kind = "caption" if kind == "narration" else kind
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if ln.get("tilt") is not None:
            t = ln["tilt"]
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not -45 <= t <= 45:
                raise ValueError(f"tilt must be degrees between -45 and 45, got {t!r}")
        if ln.get("object") is not None and not isinstance(ln["object"], bool):
            raise ValueError(f"object must be true or false, got {ln['object']!r}")
        # agent-comic-kit calls a caption box "narration"; bubble-placer calls it "caption"
        ln["kind"] = "narration" if (kind == "caption" and placer == "ack") else kind
    im = im.convert("RGB")
    fp = font_path(font)
    if not covers(fp, "".join(rich.plain(ln["text"]) for ln in lines)):
        fp = font_path(FALLBACK_FONT)   # e.g. ComicNeue has no Cyrillic: letters came out as boxes
    if not lines:
        return im, {"placer": placer, "faces": [], "balloons": []}
    det = detect(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
    faces, rects = [m for m, _ in det], [r for _, r in det]
    pts = resolve_speakers(lines, faces)
    mask, mode = None, "off"
    if placer == "ack" and people is not False:
        if isinstance(people, np.ndarray):
            mask, mode = people, "given"
        else:
            from .person_mask import person_mask
            mask = person_mask(im)
            mode = "sam3" if mask is not None else "fallback"
    # Long speech becomes a balloon train (bubble_placer/train.py): placed after the ordinary
    # balloons, on the lettered panel, so it keeps off them.
    is_train = [wants_train(ln) for ln in lines]
    rest = [(ln, p) for ln, p, t in zip(lines, pts, is_train) if not t]
    if rest:
        rl, rp = [x[0] for x in rest], [x[1] for x in rest]
        out, balloons = (_ack(im, rl, rp, fp, size, faces, avoid, rects, mask) if placer == "ack"
                         else _bp(im, rl, rp, fp))
    else:
        out, balloons = im, []
    w, h = im.size
    trains = [(ln, p) for ln, p, t in zip(lines, pts, is_train) if t]
    if trains:
        # Each train reads after every line before it: its top may not rise above their centres.
        cy = iter(_centre_y(b) for b in balloons)
        before, floor = [], 0.0
        for t in is_train:
            before.append(floor)
            if not t:
                floor = max(floor, next(cy))
        floors = [f for f, t in zip(before, is_train) if t]
        out, extra = _trains(im, out, trains, fp, size, rects, mask, floors)
        balloons = _in_order(lines, is_train, balloons, extra)
    return out, {"placer": placer, "font": os.path.basename(fp), "size": [w, h],
                 **({"font_size": size, "font_size_asked": asked} if size != asked else {}),
                 "faces": [[x * w, y * h] for x, y in faces],
                 "speakers": [[p[0] * w, p[1] * h] if p else None for p in pts],
                 "avoid": [[[x * w, y * h] for x, y in _poly(b)] for b in avoid],   # polygons, px
                 "person_mask": mode, "_people": mask,
                 "balloons": balloons,
                 **({"warnings": [f"line {i}: {b['warning']}" for i, b in enumerate(balloons)
                                  if b.get("warning")]}
                    if any(b.get("warning") for b in balloons) else {})}
