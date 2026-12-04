"""Letter a page: unlettered art + a script -> balloons as data.

Input is what production actually has — a page that was never lettered, and a script of lines in
order, each naming its speaker. Everything the evaluation harness used to hand the placer for
free (the balloon's size, which character was speaking, where the sibling balloons sat) has to be
derived here instead.

Output is a layout, not a picture: boxes, tails, order, per line. A render is produced for
looking at, but the JSON is the artifact — a line can be rewritten or translated and only the
affected balloon needs recomputing.

    layout = letter_page(page, labels, script)
    render(page, layout) -> image
"""
from __future__ import annotations

import json
import math
import random
import os
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .placers.base import bubble_size  # noqa: F401  (kept for callers)
from . import rich
from .render import FONT_CANDIDATES
from .style import BalloonStyle
from .schema import Box, Sample, area, center, clip, intersect

# Measured over 6671 real tails (scripts/tail_stats.py). Conventions differ by corpus, so these
# are the drawing defaults rather than a universal truth; webtoon tails run longer than western.
TAIL_BASE = 0.22       # width where the tail meets the balloon, in balloon widths
MIN_BALLOON_W, MIN_BALLOON_H = 3.4, 2.4  # smallest balloon, in type sizes
TAIL_THIN = 0.65       # drawn mouth as a share of TAIL_BASE (operator: "товстий хвостик", 2026-12-03)
TAIL_REACH = 0.34      # how far past the balloon edge the tip travels, in balloon widths
TAIL_REACH_TALL = 0.48  # the same for vertical-scroll pages
AIM_SHORTFALL = 0.05   # fraction of the balloon-to-head gap the tip stops short of


@dataclass
class Placed:
    index: int                    # position in the script
    speaker: str
    text: str
    box: Box
    tail: tuple[float, float] | None
    speaker_box: Box | None
    panel: int
    font_px: int
    lines: list[str] = field(default_factory=list)
    kind: str = "speech"          # "speech" | "shout" | "thought" | "crystal" | "caption"
    style: str = "default"        # key into the page's style table


_FONT_WARNED: set = set()


def _font(size: int, path: str = "", text: str = "") -> ImageFont.FreeTypeFont:
    """The chosen face — unless it cannot draw this text, in which case the next one that can.

    A face without the glyph draws nothing and says nothing, so a Ukrainian line in a Latin-only
    display face renders as a balloon of gaps. Two thirds of the display faces on Google Fonts
    are Latin-only, so the fallback is the normal path, not the corner case, and it says so once
    rather than failing quietly.
    """
    if path and os.path.exists(path):
        from .typeface import can_set
        if not text or can_set(path, text):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
        elif path not in _FONT_WARNED:
            _FONT_WARNED.add(path)
            print(f"  ! {os.path.basename(path)} cannot set this text — falling back", flush=True)
    from .typeface import can_set
    for p in FONT_CANDIDATES:
        # The fallbacks are checked too: the house face may not cover a script the chosen face
        # also lacked, and an unchecked fallback draws the same silent gaps.
        if os.path.exists(p) and (not text or can_set(p, text)):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# Balloon shape, measured over the corpus (gt_box aspect w/h, median [IQR]):
#   golden 1.98 [1.39-2.71]   gz 1.99 [1.49-2.72]   webtoon 2.44 [1.82-3.22]
#   Manga109 0.64 — vertical Japanese text, a different writing direction entirely.
# A balloon is roughly twice as wide as it is tall. Targeting 1.5 and padding each line by 1.9x
# produced 206x376 boxes — taller than wide, i.e. a manga column on Western art.
ASPECT = 2.0
ASPECT_TALL = 2.4          # vertical-scroll pages run wider still
ASPECT_CAPTION = 3.4       # a narration box is a band, not a bubble
PAD_X, PAD_Y = 1.30, 1.35  # ellipse padding around the text block


LEADING = 1.70     # line pitch in cap heights


def _cap(f) -> float:
    b = f.getbbox("H")
    return float(b[3] - b[1])


def line_pitch(f) -> float:
    """Baseline-to-baseline distance for a face, from its cap height.

    Was the ink height of "Ag" × 1.32. That tracks each face's descender, not its letters: in
    GloriaHallelujah the "g" hangs so far that the pitch came out at 2.5 cap heights (77px at
    40px type, against 45 for ComicNeue) and lines read as separate sentences ("інтервал між
    рядками завеликий", prod 2026-12-03 161231, 161237, 161318). Cap height is what the eye
    measures; 1.7 of it reproduces the old pitch for ComicNeue (46 vs 45) and BalsamiqSans.
    """
    return _cap(f) * LEADING


def baselines(f, cy: float, n: int) -> list[float]:
    """Baselines for n lines centred on cy, by cap height — not the face's ascent metric,
    which in hand-lettering faces sits far above the letters and pushed the block off centre."""
    pitch, cap = line_pitch(f), _cap(f)
    first = cy - (pitch * (n - 1) + cap) / 2 + cap
    return [first + k * pitch for k in range(n)]


def _inscribe(widths: list[float], lh: float, bw: float, bh: float,
              fill: float = 0.90) -> tuple[float, float]:
    """Grow (bw, bh) until every line's ink rectangle sits inside the balloon's ellipse.

    PAD_X and PAD_Y pad the text *block*, but a rectangle padded 1.30 x 1.35 is not inside the
    ellipse through those padded edges: (1/1.30)^2 + (1/1.35)^2 = 1.14 > 1, so the outer corners
    of the top and bottom lines always crossed the outline — "review is due." put its full stop
    on the ink. Each line is tested at its own width (a short last line sits lower but narrower),
    against an ellipse shrunk to `fill` of the balloon to leave the stroke and some air.
    """
    n = len(widths)
    if not n:
        return bw, bh
    a, b = bw / 2 * fill, bh / 2 * fill
    inset = (lh - lh / 1.34) / 2          # the slot carries leading; the ink does not
    worst = 0.0
    for k, w in enumerate(widths):
        top = -n * lh / 2 + k * lh + inset
        bot = top + lh - 2 * inset
        y = max(abs(top), abs(bot))
        worst = max(worst, (w / 2 / a) ** 2 + (y / b) ** 2)
    g = math.sqrt(worst) if worst > 1.0 else 1.0
    return bw * g, bh * g


def fit_text(text: str, panel_w: int, panel_h: int, aspect: float = ASPECT,
             max_w_frac: float = 0.42,
             force_px: int | None = None,
             font: str = "") -> tuple[float, float, int, list[str]]:
    """Size a balloon from the words in it.

    Production has no ground-truth box to take a size from — the text is new, so the balloon is
    whatever encloses it. The wrap width is chosen to land on the measured aspect rather than
    fixed in advance: wrapping at a guessed width and accepting whatever shape falls out is how
    a forty-character line became five stacked lines.

    `font` must be the face the render will actually use. Sizing with one face and drawing with
    another puts the words outside the balloon — the metrics differ by more than the padding
    covers — and that became possible the moment style could choose a face per speaker.

    Pass `force_px` to hold the type size instead of letting it shrink. A page is lettered at one
    size — the wrap changes, the type does not — and letting each balloon pick its own produced
    34, 29, 34 and 25 pixels across four panels of one strip, which reads as four different
    letterers rather than four moments.
    """
    probe = Image.new("L", (8, 8))
    d = ImageDraw.Draw(probe)
    px = force_px or max(11, int(panel_h * 0.034))

    # `text` may carry **bold** / _italic_ / {red:...} markup (bubble_placer/rich.py). Widths are
    # measured run by run — bold is wider — and each returned line is itself a markup string.
    runs, plain_text, spans = rich.words(text)
    for _ in range(1 if force_px else 10):
        f = _font(px, font, plain_text)
        fc = rich.face(f)
        lh = line_pitch(f)
        full = fc.width(text)
        best = None
        # One line, two lines, three... whichever comes closest to the target proportions.
        for n in range(1, 7):
            target = full / n * 1.12          # wrapping is never perfectly even
            cut, cur = [], None
            for a, b in spans:
                if cur is None or fc.span_width(runs, cur[0], b) <= target:
                    cur = (cur[0] if cur else a, b)
                else:
                    cut.append(cur)
                    cur = (a, b)
            if cur:
                cut.append(cur)
            lines = [rich.emit(rich.slice_runs(runs, a, b)) for a, b in cut]
            widths = [fc.span_width(runs, a, b) for a, b in cut]
            tw = max(widths, default=1.0)
            bw, bh = _inscribe(widths, lh, tw * PAD_X, lh * len(lines) * PAD_Y)
            # Compare aspects in log space. A ratio twice too wide and one twice too tall are
            # equally wrong, but linear difference makes "too tall" look cheaper — which is how
            # a 0.92 candidate beat a 3.34 one against a target of 2.0 and produced a column.
            err = abs(math.log((bw / max(1.0, bh)) / aspect))
            if best is None or err < best[0]:
                best = (err, bw, bh, list(lines))
        _, bw, bh, lines = best
        # A one-word line wrapped tight came out 88x72 at 37px — "бабли маленькі" (prod
        # 2026-12-03 161318). A letterer's smallest balloon still has air around the word.
        bw, bh = max(bw, MIN_BALLOON_W * px), max(bh, MIN_BALLOON_H * px)
        if force_px:
            # Held size: return what it measures, fitting or not. Falling through to the shrink
            # step returned a px the box had not been measured at, so a page set at one size
            # reported three.
            return bw, bh, px, lines
        if bw <= panel_w * max_w_frac and bh <= panel_h * 0.40:
            return bw, bh, px, lines
        px = int(px * 0.88)
    return bw, bh, px, lines


_FACE = {}


def detect_faces(img: np.ndarray, conf: float = 0.25) -> list[Box]:
    """Actual face boxes, via the ADetailer face model.

    The fallback below — the top 45% of a character's bounding rectangle — is a band across
    whatever the figure is doing with its arms. On a hunched figure reaching forward, the nearest
    point of that band to the balloon is over a hand, and the tail ends up pointing at it. A face
    box is a face.
    """
    import os as _os
    path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                         "models", "face_yolov8m.pt")
    if not _os.path.exists(path):
        return []
    if "m" not in _FACE:
        import warnings
        warnings.filterwarnings("ignore")
        from ultralytics import YOLO
        _FACE["m"] = YOLO(path)
    dev = os.environ.get("BP_DEVICE", "mps")
    try:
        r = _FACE["m"].predict(img, imgsz=1280, conf=conf, verbose=False, device=dev)[0]
    except Exception:
        try:
            r = _FACE["m"].predict(img, imgsz=1280, conf=conf, verbose=False, device="cpu")[0]
        except Exception as e:
            # Loud, not silent: a broken torch/torchvision pair failed every detection here and
            # the service lettered panels with no faces at all (Docker image, 2026-12-03).
            import sys as _sys
            print(f"detect_faces: face model failed: {e!r}", file=_sys.stderr)
            return []
    if r.boxes is None:
        return []
    return [[float(v) for v in b] for b in r.boxes.xyxy.cpu().numpy()]


def head_box(char: Box, faces: list[Box] | None = None) -> Box:
    """The region a tail should aim into: a detected face inside this figure, else the top band."""
    f = face_of(char, faces)
    return list(f) if f else [char[0], char[1], char[2], char[1] + 0.45 * (char[3] - char[1])]


def face_of(char: Box, faces: list[Box] | None = None) -> Box | None:
    """The detected face belonging to this figure, if one sits mostly inside its box."""
    if faces:
        best, cover = None, 0.0
        for f in faces:
            ix = max(0.0, min(char[2], f[2]) - max(char[0], f[0]))
            iy = max(0.0, min(char[3], f[3]) - max(char[1], f[1]))
            a = max(1.0, (f[2] - f[0]) * (f[3] - f[1]))
            if ix * iy / a > cover:
                best, cover = f, ix * iy / a
        if best is not None and cover > 0.6:
            return list(best)
    return None


def mouth_of(face: Box) -> tuple[float, float]:
    """Roughly where the mouth sits in a face box — lower third, on the centre line."""
    return ((face[0] + face[2]) / 2, face[1] + 0.72 * (face[3] - face[1]))


def tail_for(box: Box, speaker: Box | None, tall: bool = False,
             faces: list[Box] | None = None) -> tuple[float, float] | None:
    """Where the tail tip lands, per the measured geometry.

    The tip stops just short of the head rather than on its centre: measured aim is 0.00-0.03 of
    the gap on western and single-artist colour pages, 0.27 on webtoon. Pointing at the centre would run the
    tail across the face, which is the one thing a letterer never does.
    """
    if not speaker:
        return None
    cx, cy = center(box)

    face = face_of(speaker, faces)
    if face is not None:
        # Aim at the mouth, then stop where the ray meets the face. The nearest-point rule below
        # was written for the wide head *band*, where any of its points is a fair entry; against a
        # tight face box its answer is always a corner, so the tail touches the side of the head
        # and never reads as coming from the mouth.
        mx, my = mouth_of(face)
        dx, dy = mx - cx, my - cy
        t = None
        for i in range(1, 65):                       # first step of the ray that is inside the box
            s = i / 64.0
            if face[0] <= cx + dx * s <= face[2] and face[1] <= cy + dy * s <= face[3]:
                t = s
                break
        if t is not None and t > 0.02:
            t *= 1.0 - AIM_SHORTFALL * (0.27 / 0.03 if tall else 1.0) * 0.1
            return (cx + dx * t, cy + dy * t)

    h = head_box(speaker, faces)
    # Nearest point of the head region to the balloon.
    nx, ny = min(max(cx, h[0]), h[2]), min(max(cy, h[1]), h[3])
    d = math.hypot(nx - cx, ny - cy)
    if d < 1:
        # The balloon centre is inside the head band — which happens often, because the band
        # spans the figure's whole width. Clamping to the nearest point then returns the centre
        # itself, the tail direction is undefined, and it renders as nothing at all. Aim at the
        # head's own centre instead; if that coincides too, drop straight down.
        hx, hy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        if math.hypot(hx - cx, hy - cy) < 1:
            return (cx, cy + (box[3] - box[1]))
        return (hx, hy)
    k = 1.0 - AIM_SHORTFALL * (0.27 / 0.03 if tall else 1.0) * 0.1
    return (cx + (nx - cx) * k, cy + (ny - cy) * k)


def _rgb(bgr) -> tuple[int, int, int]:
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def wobble_ring(cx: float, cy: float, rx: float, ry: float, amp: float,
                seed: int, n: int = 96) -> list[tuple[float, float]]:
    """An ellipse whose radius breathes — a drawn outline rather than a plotted one.

    Three sinusoids of different periods, phased off `seed` so a balloon looks the same every
    time it is rendered but not the same as its neighbour. `amp` is the measured wobble: the
    radial deviation as a fraction of the local radius, ~0.03 on the reference page.
    """
    pts = []
    ph = [(seed % 97) / 97.0, (seed % 61) / 61.0, (seed % 43) / 43.0]
    for i in range(n):
        th = 2 * math.pi * i / n
        k = (math.sin(3 * th + ph[0] * 6.283) * 0.55
             + math.sin(5 * th + ph[1] * 6.283) * 0.30
             + math.sin(8 * th + ph[2] * 6.283) * 0.15)
        f = 1.0 + amp * k
        pts.append((cx + rx * f * math.cos(th), cy + ry * f * math.sin(th)))
    return pts


def _bezier(p0, p1, p2, n: int = 14):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(n + 1))]


# Crystal balloon: an upright hexagon-ish outline with a peak left of centre, near-vertical sides,
# a kink low on the right and a V at the bottom — traced off a manga reference (2026-12-04), in
# units of the half-box. Edges bow *inward* by CRYSTAL_SAG of their length; 0.02 was picked by eye
# against the reference over 0 and 0.04 (0.04 reads as a shield).
CRYSTAL_UNIT = [(-0.22, -1.0), (0.92, -0.7), (1.0, 0.5), (0.9, 0.62), (0.1, 1.0),
                (-0.85, 0.8), (-1.0, -0.68)]
CRYSTAL_SAG = 0.02

# Reactions drawn as a shape, not set as a glyph: most lettering faces have no U+2665, and PIL
# draws a missing glyph as nothing — an empty balloon, not an error.
HEART_TEXTS = {"♥", "❤", "❤️", "<3"}


def is_reaction(text: str) -> bool:
    """A one-mark balloon (♥, !, ?!, …): sized upright around the mark, not wrapped like prose."""
    t = text.strip()
    return t in HEART_TEXTS or (0 < len(t) <= 3 and not any(ch.isalnum() for ch in t))


def heart_points(hx: float, hy: float, w: float, n: int = 120) -> list:
    """Classic parametric heart, `w` wide, centred on (hx, hy)."""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((hx + x * w / 32, hy - (y + 2.5) * w / 32))
    return pts


def crystal_vertices(cx: float, cy: float, rx: float, ry: float, seed: int) -> list:
    """The reference crystal, varied per balloon so a page of them does not read as one stamp.

    Every change is bounded and low-frequency — a different family member, not noise: the peak
    slides along the top, the shape may mirror, one long side may gain a kink, each corner moves
    a little. Sides stay near-vertical and the bottom keeps its V, which is what makes it read as
    the same kind of balloon. Seeded from the balloon's position, so a re-render is identical.
    """
    rnd = random.Random(seed)
    u = [list(v) for v in CRYSTAL_UNIT]
    u[0][0] = rnd.uniform(-0.40, 0.15)                 # where the roof peaks
    u[4][0] = rnd.uniform(-0.15, 0.30)                 # where the bottom V points
    u[3][1] = rnd.uniform(0.50, 0.72)                  # how high the right-hand kink sits
    for v in u:
        v[0] += rnd.uniform(-0.05, 0.05)
        v[1] += rnd.uniform(-0.05, 0.05)
    if rnd.random() < 0.4:                             # a second kink, on the left side
        y = rnd.uniform(-0.2, 0.3)
        u.insert(6, [-1.0 + rnd.uniform(0.03, 0.08), y])
    if rnd.random() < 0.5:                             # mirror: the peak and kink swap sides
        u = [[-x, y] for x, y in reversed(u)]
    return [(cx + rx * x, cy + ry * y) for x, y in u]


def crystal_ring(cx: float, cy: float, rx: float, ry: float, seed: int,
                 tip: tuple | None = None, base: float = 0.0,
                 sag: float = CRYSTAL_SAG) -> list:
    """Closed outline of a crystal balloon, tail included.

    The tail is a straight-flanked spike set into whichever side the ray centre->tip crosses,
    mouth `base` wide, centred on the crossing and slid along the side so it never reaches a
    corner (a mouth on a corner collapses the spike into a line — seen on the first try). Side
    edges are quadratics bowed toward the centre; the spike's flanks stay straight.
    """
    V = crystal_vertices(cx, cy, rx, ry, seed)
    spike = None
    if tip:
        dx, dy = tip[0] - cx, tip[1] - cy
        for k in range(len(V)):
            a, b = V[k], V[(k + 1) % len(V)]
            ex, ey = b[0] - a[0], b[1] - a[1]
            den = dx * ey - dy * ex
            if abs(den) < 1e-9:
                continue
            t = ((a[0] - cx) * dy - (a[1] - cy) * dx) / den    # along the edge
            u = ((a[0] - cx) * ey - (a[1] - cy) * ex) / den     # along the ray
            if 0 <= t <= 1 and u > 0:
                L = math.hypot(ex, ey)
                h = min(base / 2, 0.4 * L) / L
                t = min(max(t, 0.1 + h), 0.9 - h)
                spike = (k, t - h, t + h)
                break
    pts = []
    for k in range(len(V)):
        a, b = V[k], V[(k + 1) % len(V)]
        segs = [(a, b)]
        if spike and spike[0] == k:
            m0 = (a[0] + (b[0] - a[0]) * spike[1], a[1] + (b[1] - a[1]) * spike[1])
            m1 = (a[0] + (b[0] - a[0]) * spike[2], a[1] + (b[1] - a[1]) * spike[2])
            segs = [(a, m0), None, (m1, b)]
        for sg in segs:
            if sg is None:                       # the spike: straight flanks, no bow
                pts += [m0, tuple(tip)]
                continue
            p0, p1 = sg
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            vx, vy = cx - mx, cy - my
            vn = max(1e-6, math.hypot(vx, vy))
            c = (mx + vx / vn * 2 * sag * L, my + vy / vn * 2 * sag * L)
            pts += _bezier(p0, c, p1)[:-1]
    return pts


def ink_outline(d, ring: list, width: float, color, brush: float, seed: int) -> None:
    """Stroke a closed outline. brush=0: the even line it always was. brush>0: a pen-pressure
    line whose weight swells and thins along the contour.

    The swing is a sum of three sinusoids over arc length, 2-3, 4-6 and 9-13 cycles per loop,
    phases and counts drawn from `seed` — so no two balloons share a line, and one balloon
    re-renders identically. Never thinner than 40% of the nominal weight: below that the line
    breaks up and reads as a gap, not a lighter stroke.
    """
    if brush <= 0:
        d.line(ring + [ring[0]], fill=color, width=max(1, int(round(width))), joint="curve")
        return
    rnd = random.Random(seed)
    waves = [(rnd.randint(2, 3), rnd.uniform(0, 6.283), 0.55),
             (rnd.randint(4, 6), rnd.uniform(0, 6.283), 0.30),
             (rnd.randint(9, 13), rnd.uniform(0, 6.283), 0.15)]
    n = len(ring)
    seg = [math.hypot(ring[(i + 1) % n][0] - ring[i][0], ring[(i + 1) % n][1] - ring[i][1])
           for i in range(n)]
    total = max(1e-6, sum(seg))
    acc, w = 0.0, []
    for i in range(n):
        s_ = acc / total
        k = sum(a * math.sin(2 * math.pi * c * s_ + ph) for c, ph, a in waves)
        w.append(width * max(0.4, 1.0 + brush * k))
        acc += seg[i]
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        L = max(1e-6, seg[i])
        nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
        wa, wb = w[i] / 2, w[(i + 1) % n] / 2
        d.polygon([(a[0] + nx * wa, a[1] + ny * wa), (b[0] + nx * wb, b[1] + ny * wb),
                   (b[0] - nx * wb, b[1] - ny * wb), (a[0] - nx * wa, a[1] - ny * wa)], fill=color)
        d.ellipse([a[0] - wa, a[1] - wa, a[0] + wa, a[1] + wa], fill=color)


def splice_tail(ring: list, cx: float, cy: float, tip: tuple, base: float,
                curve: float = 0.30) -> list:
    """One closed outline: the balloon's ring with the tail grafted into it.

    Drawing the tail as its own polygon and the balloon over it leaves the balloon's own outline
    running straight across the tail's mouth — the white of the tail and the white of the balloon
    read as two shapes that happen to touch. A letterer draws one contour. So the arc the tail
    covers is dropped from the ring and replaced by the tail's two flanks, and the whole thing is
    filled once and stroked once.

    Order is the whole difficulty. Points are taken in the angle measured *from the tail*, so the
    walk starts just past one side of the mouth, runs the long way round, and arrives at the
    other side — where the graft closes it. Joining the ends any other way gives a polygon that
    crosses itself, which fills as a bowtie.

    The flanks are quadratic curves, both bowed the same way, so the spike hooks slightly instead
    of standing as an isoceles triangle. `curve` is the swing in units of the tail's length; 0
    reproduces the old straight wedge.
    """
    tx, ty = tip
    dx, dy = tx - cx, ty - cy
    n = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / n, dy / n
    ang = math.atan2(dy, dx)

    def t_of(q):                       # angle from the tail direction, 0..2pi
        return (math.atan2(q[1] - cy, q[0] - cx) - ang) % (2 * math.pi)

    # The mouth is `base` wide *along the outline*, walked off the ring point by point. Turning
    # the width into an angle instead needs a radius, and the ring is an ellipse: using its
    # smallest radius opened a 31-degree mouth on a balloon twice as wide as tall, which fills as
    # a sail. Arc length has no such ambiguity.
    order = sorted(ring, key=t_of)
    if len(order) < 12:
        return ring
    m = len(order)
    drop = {0}
    for step in (1, -1):
        acc, i = 0.0, 0
        while acc < base / 2 and len(drop) < m - 8:
            j = (i + step) % m
            acc += math.hypot(order[j][0] - order[i][0], order[j][1] - order[i][1])
            drop.add(j)
            i = j
    keep = [q for k, q in enumerate(order) if k not in drop]
    if len(keep) < 8:
        return ring
    a_pt, b_pt = keep[-1], keep[0]     # the two lips of the mouth, in walking order

    px_, py_ = -uy, ux
    L = math.hypot(tx - a_pt[0], ty - a_pt[1])
    c1 = (a_pt[0] + ux * L * 0.55 + px_ * L * curve,
          a_pt[1] + uy * L * 0.55 + py_ * L * curve)
    c2 = (b_pt[0] + ux * L * 0.55 + px_ * L * curve * 0.35,
          b_pt[1] + uy * L * 0.55 + py_ * L * curve * 0.35)
    return keep + _bezier(a_pt, c1, (tx, ty))[1:] + _bezier((tx, ty), c2, b_pt)[1:-1]


def _thought(img, im, d, p, cx, cy, bw, bh, tip, fill_c, ink_c, stroke, stage, _text,
             _body_out=None):
    """Cloud body + a chain of shrinking circles toward the thinker instead of a spike.

    Geometry ported from agent-comic-kit (Apache-2.0, comic/imaging/letter.py): 12 lobes of
    radius 0.42*min(a, b) on a 0.92/0.88 ellipse, chain circles at 30/62/90% of the gap.
    Here a, b are fitted so lobes + body stay inside the placed box.
    """
    if stage == "tail":
        return img
    if stage == "text":
        return _text()
    k = 1 / (0.92 + 0.42)          # outer extent of the cloud = (0.92 + 0.42) * a
    a, b = bw / 2 * k, bh / 2 * k
    r = min(a, b) * 0.42
    centres = [(cx + a * 0.92 * math.cos(2 * math.pi * i / 12),
                cy + b * 0.88 * math.sin(2 * math.pi * i / 12)) for i in range(12)]
    for x, y in centres:
        d.ellipse([x - r - stroke, y - r - stroke, x + r + stroke, y + r + stroke], fill=ink_c)
    for x, y in centres:
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill_c)
    d.ellipse([cx - a * 0.95, cy - b * 0.95, cx + a * 0.95, cy + b * 0.95], fill=fill_c)
    if tip:
        ang = math.atan2(tip[1] - cy, tip[0] - cx)
        sx, sy = cx + bw / 2 * math.cos(ang), cy + bh / 2 * math.sin(ang)
        unit = max(4.0, min(bw, bh) * 0.09)
        for t, rr in ((0.30, 1.0), (0.62, 0.65), (0.90, 0.42)):
            x, y = sx + (tip[0] - sx) * t, sy + (tip[1] - sy) * t
            d.ellipse([x - rr * unit, y - rr * unit, x + rr * unit, y + rr * unit],
                      fill=fill_c, outline=ink_c, width=stroke)
    if stage == "body":
        return _body_out() if _body_out else cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    return _text()


def burst_ring(ring: list, cx: float, cy: float, bh: float, depth: float = 0.82) -> list:
    """A shout's spiky outline: peaks on `ring`, valleys pulled `depth` of the way in.

    The spike count used to be fixed by the ring's 96 samples (every 4th point = 24 spikes), so a
    small "Ямете!" balloon wore as many spikes as a big one and read as a sawblade. Spikes are now
    spaced by arc length at ~0.28 of the balloon's height, the same way the thought cloud spaces its
    lobes: a bigger balloon gets more spikes, each of similar proportions.
    """
    pts = ring + [ring[0]]
    seg = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
           for i in range(len(ring))]
    total = sum(seg)
    n = int(max(10, min(24, round(total / max(8.0, 0.28 * bh)))))
    out, acc, i = [], 0.0, 0
    for k in range(2 * n):
        target = total * k / (2 * n)
        while i < len(seg) - 1 and acc + seg[i] < target:
            acc += seg[i]
            i += 1
        t = (target - acc) / max(1e-6, seg[i])
        x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t
        y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
        f = 1.0 if k % 2 == 0 else depth
        out.append((cx + (x - cx) * f, cy + (y - cy) * f))
    return out


class AADraw:
    """ImageDraw's subset used for balloon bodies, drawn at k× and filtered down.

    PIL's polygon, line and ellipse are not anti-aliased: every edge steps between ink and
    background in one pixel. Generated art has a 1-2px soft transition on every contour,
    including the balloons an image model letters itself (measured on the reference "Yamete!"
    balloon: 52 → 5 → 0 → 108 → 255 across its rim). The hard stair-step is what made our
    balloons read as a layer stuck on top of the picture rather than part of it. Drawing at 4×
    on a transparent layer the size of the balloon alone, then LANCZOS-downscaling, gives the
    same soft edge without touching the geometry.
    """

    def __init__(self, im: Image.Image, region, k: int = 4):
        W, H = im.size
        x0, y0 = max(0, int(math.floor(region[0]))), max(0, int(math.floor(region[1])))
        x1, y1 = min(W, int(math.ceil(region[2]))), min(H, int(math.ceil(region[3])))
        self.im, self.k, self.ox, self.oy = im, k, x0, y0
        self.size = (max(1, x1 - x0), max(1, y1 - y0))
        self.layer = None              # allocated on first draw; the text stage never draws
        self.done = False

    @property
    def d(self):
        if self.layer is None:
            self.layer = Image.new("RGBA", (self.size[0] * self.k, self.size[1] * self.k),
                                   (0, 0, 0, 0))
            self._d = ImageDraw.Draw(self.layer)
        return self._d

    def _pts(self, pts):
        k = self.k
        return [((x - self.ox) * k, (y - self.oy) * k) for x, y in pts]

    def _box(self, b):
        k = self.k
        return [(b[0] - self.ox) * k, (b[1] - self.oy) * k, (b[2] - self.ox) * k,
                (b[3] - self.oy) * k]

    @staticmethod
    def _c(c):
        return None if c is None else (tuple(c) + (255,))[:4] if len(c) == 3 else tuple(c)

    def polygon(self, pts, fill=None, outline=None, width=1):
        self.d.polygon(self._pts(pts), fill=self._c(fill), outline=self._c(outline),
                       width=max(1, int(round(width * self.k))))

    def line(self, pts, fill=None, width=1, joint=None):
        w = max(1, int(round(width * self.k)))
        sp = self._pts(pts)
        self.d.line(sp, fill=self._c(fill), width=w, joint=joint)
        # Round the ends too: joint="curve" rounds the interior joins only, so the closing vertex
        # of a ring showed a notch at 4x that survived the downscale as a dent.
        r = w / 2
        for x, y in (sp[0], sp[-1]):
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=self._c(fill))

    def ellipse(self, b, fill=None, outline=None, width=1):
        self.d.ellipse(self._box(b), fill=self._c(fill), outline=self._c(outline),
                       width=max(1, int(round(width * self.k))))

    def rectangle(self, b, fill=None, outline=None, width=1):
        self.d.rectangle(self._box(b), fill=self._c(fill), outline=self._c(outline),
                         width=max(1, int(round(width * self.k))))

    def commit(self, grain: float = 0.0, seed: int = 0) -> None:
        if self.done or self.layer is None:
            return
        self.done = True
        small = self.layer.resize(self.size, Image.LANCZOS)
        if grain > 0:
            # Measured inside three image-model balloons: the "white" is 252-253 with sigma ~1 in
            # soft blotches, not 255 flat. A flat field is the one thing the art around it never
            # has. Blotchy (quarter-res, upsampled) plus a little fine noise, applied to the
            # balloon's own pixels only — alpha is untouched, so the edge stays where it was.
            rng = np.random.default_rng(seed)
            w, h = self.size
            lo = rng.normal(0, 1, (max(2, h // 4), max(2, w // 4))).astype(np.float32)
            lo = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
            n = grain * (0.8 * lo + 0.6 * rng.normal(0, 1, (h, w)).astype(np.float32))
            a = np.array(small).astype(np.float32)
            a[..., :3] = np.clip(a[..., :3] + n[..., None], 0, 255)
            small = Image.fromarray(a.astype(np.uint8), "RGBA")
        self.im.paste(small, (self.ox, self.oy), small)


def draw_balloon(img: np.ndarray, p: Placed, tall: bool = False,
                 faces: list[Box] | None = None, stage: str = "all",
                 styles: dict | None = None) -> np.ndarray:
    """Ellipse, tail, text. The tail is drawn, not detected — its shape comes from the corpus.

    `styles` maps a style key to a BalloonStyle measured off a reference page. Without one the
    house default applies: white fill, near-black outline, smooth outline, inside the panel.
    """
    st = (styles or {}).get(p.style) or (styles or {}).get("default") or BalloonStyle()
    fill_c, ink_c, text_c = _rgb(st.fill), _rgb(st.ink), _rgb(st.text_ink)
    if p.kind == "caption" and not (styles or {}).get("caption") and st.fill == (255, 255, 255):
        fill_c = (240, 250, 252)      # the house caption stock: off-white, warmer than a balloon
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    x0, y0, x1, y1 = p.box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = x1 - x0, y1 - y0
    stroke = max(2, int(round(bw * st.stroke_frac)))
    # The body is drawn anti-aliased on a layer covering the balloon and wherever its tail can
    # reach; the tip is not known yet, so the region is grown to the stored tail point, which is
    # as far as the drawn tip ever goes.
    reg = [x0, y0, x1, y1]
    if p.tail:
        reg = [min(reg[0], p.tail[0]), min(reg[1], p.tail[1]),
               max(reg[2], p.tail[0]), max(reg[3], p.tail[1])]
    pad = stroke * 3 + 0.25 * max(bw, bh)
    d = AADraw(im, [reg[0] - pad, reg[1] - pad, reg[2] + pad, reg[3] + pad])

    # Not paper-white: take 3.5% of the scene around the balloon into the fill, the way a
    # balloon an image model paints picks up the room's light (warm under lamps, measured).
    ex = [int(max(0, reg[0] - pad)), int(max(0, reg[1] - pad)),
          int(min(img.shape[1], reg[2] + pad)), int(min(img.shape[0], reg[3] + pad))]
    patch = img[ex[1]:ex[3], ex[0]:ex[2]]
    if patch.size and st.fill == BalloonStyle().fill:
        b_, g_, r_ = (float(v) for v in np.median(patch.reshape(-1, 3), axis=0))
        fill_c = tuple(int(round(0.965 * f + 0.035 * c)) for f, c in zip(fill_c, (r_, g_, b_)))
        fill_c = tuple(min(v, 253) for v in fill_c)
    seed = int(x0) * 31 + int(y0)

    def _body_out():
        d.commit(grain=1.0, seed=seed)
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

    def _text():
        if p.text.strip() in HEART_TEXTS:
            d.polygon(heart_points(cx, cy, bw * 0.36), fill=text_c)
            d.commit(grain=1.0, seed=seed)
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        d.commit(grain=1.0, seed=seed)
        f = _font(p.font_px, st.font, rich.plain(' '.join(p.lines)))
        fc = rich.face(f)
        for ln, base in zip(p.lines, baselines(f, cy, len(p.lines))):
            fc.draw(im, cx - fc.width(ln) / 2, base, ln, text_c)   # markup, drawn run by run
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

    if p.kind == "caption":
        if stage == "tail":
            return img
        if stage == "text":
            return _text()
        # The narrator is not in the scene, so the box is square-cornered, tailless, and set
        # flush against the frame rather than floating in the art like a balloon.
        if st.brush > 0:
            box_ring = [(x0 + (x1 - x0) * i / 24, y0) for i in range(24)] + \
                       [(x1, y0 + (y1 - y0) * i / 12) for i in range(12)] + \
                       [(x1 - (x1 - x0) * i / 24, y1) for i in range(24)] + \
                       [(x0, y1 - (y1 - y0) * i / 12) for i in range(12)]
            d.polygon(box_ring, fill=fill_c)
            ink_outline(d, box_ring, stroke, ink_c, st.brush, seed=int(x0) * 17 + int(y0) * 3)
        else:
            d.rectangle([x0, y0, x1, y1], fill=fill_c, outline=ink_c, width=stroke)
        if stage == "body":
            return _body_out()
        d.commit(grain=1.0, seed=seed)
        f = _font(p.font_px, st.font, rich.plain(' '.join(p.lines)))
        fc = rich.face(f)
        for ln, base in zip(p.lines, baselines(f, cy, len(p.lines))):
            fc.draw(im, cx - fc.width(ln) / 2, base, ln, text_c)   # markup, drawn run by run
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

    if stage == "text":
        return _text()

    tip = None
    if p.tail:
        vx, vy = p.tail[0] - cx, p.tail[1] - cy
        n = max(1e-6, math.hypot(vx, vy))
        ux, uy = vx / n, vy / n
        rx, ry = bw / 2, (y1 - y0) / 2
        # Leave the balloon on the side facing the speaker — measured at 0.86-0.98 of real tails.
        ex, ey = cx + ux * rx * 0.94, cy + uy * ry * 0.94
        half = max(4.0, bw * TAIL_BASE / 2)
        px_, py_ = -uy * half, ux * half
        reach = TAIL_REACH_TALL if tall else TAIL_REACH
        want = math.hypot(p.tail[0] - ex, p.tail[1] - ey)
        # Clamp to the measured reach, but keep a floor: a spike shorter than a third of the
        # measured length reads as a nick in the outline rather than as a tail.
        span = max(bw * reach * 0.45, min(want, bw * reach * 1.6))
        # …unless the clamp would strand the tip on somebody else's face. The stored tail is
        # correct in that case but the drawing lies, and the drawing is what a reader judges: a
        # tail that ends on the wrong face reads as the wrong speaker. Better a long tail.
        if faces and want > span:
            tx, ty = ex + ux * span, ey + uy * span
            if any(f[0] <= tx <= f[2] and f[1] <= ty <= f[3]
                   and not (f[0] <= p.tail[0] <= f[2] and f[1] <= p.tail[1] <= f[3])
                   for f in faces):
                span = want
        tip = (ex + ux * span, ey + uy * span)

    # The tail is no longer a separate shape, so there is nothing to lay down before the body.
    if stage == "tail":
        return img

    if p.kind == "thought":
        return _thought(img, im, d, p, cx, cy, bw, bh, tip, fill_c, ink_c, stroke, stage, _text,
                        _body_out)

    if p.kind == "crystal":
        base = max(8.0, min(bw, bh) * 0.16)
        ring = crystal_ring(cx, cy, bw / 2, bh / 2, seed=int(x0) * 31 + int(y0), tip=tip, base=base)
        d.polygon(ring, fill=fill_c)
        ink_outline(d, ring, stroke, ink_c, st.brush, seed=int(x0) * 17 + int(y0) * 3)
        if stage == "body":
            return _body_out()
        return _text()

    ring = wobble_ring(cx, cy, bw / 2, (y1 - y0) / 2, st.wobble if st.wobble > 0.008 else 0.0,
                       seed=int(x0) * 31 + int(y0))
    if p.kind == "shout":
        # Burst outline: alternate the ring between the box edge and 0.82 of it. The box was grown
        # 1.22x for shouts in letter_page, so the valleys still clear the text.
        ring = burst_ring(ring, cx, cy, bh)
    if tip:
        # The measured base, 0.22 of the balloon's width, was measured on tails of the measured
        # length. Held constant while the tail runs long — which happens whenever the speaker is
        # across the panel — it draws a sail rather than a spike, because the triangle's area
        # grows with the run. Narrow the mouth in proportion to how far past nominal it reaches.
        span_now = math.hypot(tip[0] - cx, tip[1] - cy)
        nominal = bw * (0.5 + (TAIL_REACH_TALL if tall else TAIL_REACH))
        base = bw * TAIL_BASE * max(0.40, min(1.0, nominal / max(1.0, span_now)))
        # TAIL_BASE is 0.22 of the balloon's *width*, measured over a corpus whose balloons run
        # about twice as wide as tall — so it is also about 0.44 of their height. On a flatter
        # balloon the width-only rule keeps the mouth while the balloon loses its depth: 88px of
        # mouth on 119px of height, which reads as a sail rather than a spike. Hold the corpus
        # ratio against height too and take whichever is smaller.
        base = max(8.0, min(base, bh * 0.55))
        # "товстий хвостик" (prod 2026-12-03 161217): a 46px mouth on a 212px two-line balloon
        # still read as a wedge. Thinner by TAIL_THIN; the tip keeps its hook.
        base = max(8.0, base * TAIL_THIN)
        ring = splice_tail(ring, cx, cy, tip, base, curve=st.tail_curve)
    d.polygon(ring, fill=fill_c)
    ink_outline(d, ring, stroke, ink_c, st.brush, seed=int(x0) * 17 + int(y0) * 3)
    if stage == "body":
        return _body_out()
    return _text()


def render(page: np.ndarray, layout: list[Placed], tall: bool = False,
           faces: list[Box] | None = None, styles: dict | None = None) -> np.ndarray:
    """Tails first for the whole page, then bodies, then text.

    Drawing each balloon complete before the next puts a later balloon's tail on top of an
    earlier balloon's lettering — which is what happened when two balloons stacked under one
    speaker and the lower one's tail ran up through the upper one's last line. Layering by kind
    means a tail can never sit above a body. It does not make the crossing correct, only
    invisible; the cost surface is what keeps a balloon out of a sibling's line of sight.
    """
    out = page.copy()
    if faces is None:
        faces = detect_faces(page)
    for stage in ("tail", "body", "text"):
        for p in layout:
            out = draw_balloon(out, p, tall=tall, faces=faces, stage=stage, styles=styles)
    return out


def dump(layout: list[Placed], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(p) for p in layout], f, indent=1)
