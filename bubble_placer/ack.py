# The "ack" placer: balloon placement and drawing, the service's default (bubble_placer/panel.py).
#
# Originally from agent-comic-kit (https://github.com/Saeyeon-developer/agent-comic-kit, commit
# 5e0e8d6, comic/imaging/letter.py), Apache-2.0 — see licenses/agent-comic-kit-APACHE-2.0.txt.
# This file stays under Apache-2.0. Modified since: placement costs for faces, bodies, busy art,
# avoid regions, reading order, tail length and reach, flat balloons, the under-the-chin spot,
# and the drawing of tails, captions and free text — each change commented where it was made.
"""Overlay speech bubbles (speech / shout / thought / narration) onto a composed page.

Geometry here is in page pixels; the command layer converts the fractional
placements of lettering.yaml (fractions of the panel slot) to pixels.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from bubble_placer import rich

SS = 3  # supersampling factor
INK, PAPER = (20, 20, 20, 255), (255, 255, 255, 255)
WEIGHT = {"speech": 600, "shout": 900, "thought": 500, "narration": 500, "whisper": 500, "free": 800}
KINDS = tuple(WEIGHT)
LINE_HEIGHT = 1.32
TAIL_MAX = 220 # px at a 1080 px wide canvas, measured from the outer edge of the body
TAIL_DRAW_MAX = 400  # drawing cap; was TAIL_MAX, which cut aimed tails ~130 px short of the face when the
                     # balloon had to sit far (alexmeme fridge panel, 2026-11-25). TAIL_MAX still prices reach.
TAIL_MIN = {"speech": 24, "shout": 24, "thought": 40, "whisper": 24}  # shortest drawable tail, px at 1080
TAIL_CROSS_W = 30.0  # a tail through another balloon, or a balloon on another's tail
ORDER_W = 20.0  # a later line placed so it reads before an earlier one (was 1.5: lost to reach/body, 2026-11-23)
REACH_W = 40.0  # cost per panel-height a mouth lies beyond what a capped tail reaches
BODY_W = 10.0   # cost per covered fraction of a character's body box
BELOW_W = 6.0   # cost per panel height the balloon centre sits below the speaker's mouth
TAIL_LEN_W = 30.0  # cost per panel height the mouth lies beyond TAIL_REL balloon sizes (prod 2026-12-03)
TAIL_REL = 1.5     # tail length, in balloon sizes (2*sqrt(ex*ey)), that costs nothing extra
CHIN_DEPTH = 0.6     # the zone under the speaker's own face, in face heights, that is cheaper
CHIN_DISCOUNT = 0.7  # share of body and below-mouth cost forgiven there (prod 2026-12-03)
AVOID_W = 20.0  # cost per covered fraction of the balloon over an "avoid" shape: weighted, not banned,
                # because sometimes there is no other room (operator, 2026-11-23)
TRACE = None   # set to a list to record every candidate: (line, width index, cx, cy, cost) — scripts/explain.py
BUSY_W = 3.0    # cost per unit of picture detail covered (0..1); tuned on history 2026-11-22
FLAT_RATIO, FLAT_W = 2.5, 0.8  # width:height past which a balloon pays, per unit; 0.5 let a one-line
#   banner beat a two-line balloon once long tails paid (Paris replay, 2026-12-03)
DEFAULT_WIDTH = 0.34  # was 0.24: long lines wrapped into 4-word towers; max text width, fraction of the slot (auto placement, and placements without width)
CLOSING = set("!?.,…・、。，．！？）」』】〉》)]}~ー-")


# --------------------------------------------------------------------------- fonts


@lru_cache(maxsize=64)
def load_font(path: str, size: int, weight: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(path), max(1, int(size)))
    try:
        font.set_variation_by_axes([weight])
    except Exception:  # not a variable font
        pass
    return font


# --------------------------------------------------------------------------- wrapping


def _tokens(runs, para: tuple[int, int], fc, width: float) -> list[tuple[int, int]]:
    """(start, end) spans of the plain text, one per wrap unit. Space-separated words; a word
    wider than `width` is split into characters (closing punctuation stays with the previous
    character). Spans, not strings, so a wrapped line keeps the markup of what it covers."""
    p = "".join(t for t, _ in runs)
    a, b = para
    toks: list[tuple[int, int]] = []
    for m in re.finditer(r"[^ ]+", p[a:b]):
        s, e = a + m.start(), a + m.end()
        word = p[s:e]
        # only scripts without spaces (CJK) may break inside a word; Latin/Cyrillic words stay
        # whole and the balloon grows instead ("пограємо" came out as "пог/ра/є/мо")
        if fc.span_width(runs, s, e) <= width or not any(ord(c) >= 0x2E80 for c in word):
            toks.append((s, e))
            continue
        for k in range(s, e):
            if k > s and p[k] in CLOSING:
                toks[-1] = (toks[-1][0], k + 1)
            else:
                toks.append((k, k + 1))
    return toks


def _greedy(toks, runs, fc, width: float) -> list[tuple[int, int]]:
    lines: list[tuple[int, int]] = []
    line = None
    for s, e in toks:
        if line is None or fc.span_width(runs, line[0], e) <= width:
            line = (line[0] if line else s, e)
        else:
            lines.append(line)
            line = (s, e)
    if line:
        lines.append(line)
    return lines


def wrap_balanced(text: str, font, width: float) -> list[str]:
    """Wrap to at most `width` px with lines of similar length.

    The line count is what greedy wrapping needs at `width`; then the narrowest
    width that keeps that count is searched, which evens the lines out. Breaks
    at spaces; inside a word only when the word alone is wider than `width`.
    `text` may carry **bold** / _italic_ / {red:colour} markup; widths are measured with the
    styled runs and each returned line is a markup string.
    """
    fc = rich.face(font)
    runs = rich.parse(text)
    p = "".join(t for t, _ in runs)
    lines: list[str] = []
    pos = 0
    for para in p.split("\n"):
        span = (pos, pos + len(para))
        pos += len(para) + 1
        toks = _tokens(runs, span, fc, width)
        if not toks:
            lines.append("")
            continue
        best = _greedy(toks, runs, fc, width)
        n = len(best)
        if n > 1:
            lo = max(fc.span_width(runs, s, e) for s, e in toks)
            hi = float(width)
            for _ in range(14):
                mid = (lo + hi) / 2
                if len(_greedy(toks, runs, fc, mid)) <= n:
                    hi = mid
                else:
                    lo = mid
            cand = _greedy(toks, runs, fc, hi)
            if len(cand) <= n:
                best = cand
        lines += [rich.emit(rich.slice_runs(runs, s, e)) for s, e in best]
    return lines


# --------------------------------------------------------------------------- geometry


def _ellipse_point(cx, cy, a, b, ang):
    return cx + a * math.cos(ang), cy + b * math.sin(ang)


def _angle(cx, cy, a, b, target):
    return math.atan2((target[1] - cy) / b, (target[0] - cx) / a)


def _tail_room(cx, cy, ex, ey, target) -> float:
    """Distance from the body's outer edge (ellipse ex x ey) to target along the ray
    from the centre; negative when target lies inside."""
    dx, dy = target[0] - cx, target[1] - cy
    r = math.hypot(dx / ex, dy / ey)
    if r == 0:
        return -1.0
    d = math.hypot(dx, dy) * abs(1 - 1 / r)
    return d if r > 1 else -d


def _cap_tip(cx, cy, a, b, target, max_len):
    """Move the tail tip so it is at most max_len from the bubble edge."""
    ex, ey = _ellipse_point(cx, cy, a, b, _angle(cx, cy, a, b, target))
    dx, dy = target[0] - ex, target[1] - ey
    dist = math.hypot(dx, dy)
    if dist <= max_len or dist == 0:
        return tuple(target)
    return ex + dx / dist * max_len, ey + dy / dist * max_len


# cloud lobes: 12 lobes of 0.42 x the short axis sat OUTSIDE the speech-sized ellipse and left a wide
# white ring around the text (kitchen panel, 2026-11-24); smaller, more lobes hug the same ellipse
THOUGHT_LOBES = 16
THOUGHT_LOBE = 0.26
THOUGHT_SPACING = 1.7   # lobe centres this many lobe radii apart along the outline


def _cloud_centres(cx, cy, ea, eb, r):
    """Lobe centres spaced evenly along the ellipse's ARC LENGTH, THOUGHT_SPACING x r apart.
    Spacing by angle with a fixed count bunched lobes at the ends of a wide cloud and left long flat
    runs along its top and bottom (billiards panel, 2026-11-25, a 4:1 cloud read as a caterpillar)."""
    m = 720
    pts = [_ellipse_point(cx, cy, ea, eb, 2 * math.pi * i / m) for i in range(m)]
    seg = [math.dist(pts[i], pts[(i + 1) % m]) for i in range(m)]
    perim = sum(seg)
    n = max(THOUGHT_LOBES // 2, round(perim / (THOUGHT_SPACING * r)))
    step, out, acc, k = perim / n, [], 0.0, 0
    for i in range(m):
        while k < n and acc + seg[i] >= k * step:
            t = (k * step - acc) / seg[i] if seg[i] else 0.0
            p, q = pts[i], pts[(i + 1) % m]
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
            k += 1
        acc += seg[i]
    return out


def shape_axes(kind: str, tw: float, th: float, u: float) -> tuple[float, float]:
    """Half-axes (a, b) of the bubble body for a text block tw x th; u = px per design unit."""
    if kind == "narration":
        pad = 18 * u
        return tw / 2 + pad, th / 2 + pad
    if kind == "free":  # bare text: only room for its white outline and the tilt
        return tw / 2 * 1.06 + 10 * u, th / 2 + 10 * u + tw * 0.07
    return tw / 2 * 1.32 + 20 * u, th / 2 * 1.42 + 18 * u


def shape_extents(kind: str, a: float, b: float, spike: float = 1.22) -> tuple[float, float]:
    """Half-size of everything drawn for the body (spikes, lobes) around the centre."""
    if kind == "shout":
        k = spike + 0.06
        return a * k, b * k
    if kind == "thought":
        r = min(a, b) * THOUGHT_LOBE
        return a * 0.95 + r, b * 0.92 + r
    return a, b


def _fit_axis(c, half, lo, hi):
    if hi - lo <= 2 * half:
        return (lo + hi) / 2
    return min(max(c, lo + half), hi - half)


# --------------------------------------------------------------------------- drawing


@dataclass
class Bubble:
    kind: str
    text: str
    at: tuple[float, float]           # centre, page px
    width: float                      # max text line width, page px
    size: float                       # font size, page px
    tail: tuple[float, float] | None = None
    clamp: bool = False
    slot: tuple[int, int, int, int] | None = None   # page px, used by clamp
    key: str = ""
    info: dict = field(default_factory=dict)
    tilt: float = 0.0                 # degrees counter-clockwise; used by kind 'free'


def measure(bubble: Bubble, font_path, scale: float) -> tuple[list[str], float, float, float, float]:
    """(lines, text_w, text_h, extent_x, extent_y) in page px (extents without tail)."""
    font = load_font(str(font_path), round(bubble.size * SS), WEIGHT.get(bubble.kind, 600))
    lines = wrap_balanced(bubble.text, font, bubble.width * SS)
    tw = max(rich.face(font).width(line) for line in lines) / SS
    th = bubble.size * LINE_HEIGHT * len(lines)
    a, b = shape_axes(bubble.kind, tw, th, scale)
    ex, ey = shape_extents(bubble.kind, a, b)
    return lines, tw, th, ex, ey


def _tail(cx, cy, a, b, tip, n=12):
    """Tail with concave sides that flare out of the body: two quadratic curves from the base
    (inside the body) to the tip, bent toward the tail's centre line near the body."""
    ang = _angle(cx, cy, a, b, tip)
    p1 = _ellipse_point(cx, cy, a * 0.85, b * 0.85, ang - 0.42)
    p2 = _ellipse_point(cx, cy, a * 0.85, b * 0.85, ang + 0.42)
    edge = _ellipse_point(cx, cy, a, b, ang)
    root = (edge[0] + 0.3 * (tip[0] - edge[0]), edge[1] + 0.3 * (tip[1] - edge[1]))  # sides bend in here

    def quad(p, c, q):
        return [((1 - t) ** 2 * p[0] + 2 * (1 - t) * t * c[0] + t * t * q[0],
                 (1 - t) ** 2 * p[1] + 2 * (1 - t) * t * c[1] + t * t * q[1])
                for t in (i / n for i in range(n + 1))]
    tip = tuple(tip)
    return quad(p1, root, tip) + quad(tip, root, p2)[1:]


def _dashed(d, pts, dash, gap, width):
    """Draw a polyline as dashes of length `dash` separated by `gap` (px)."""
    on, left, seg = True, dash, [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while L - pos > left:
            pos += left
            p = (x0 + (x1 - x0) * pos / L, y0 + (y1 - y0) * pos / L)
            if on:
                d.line(seg + [p], fill=INK, width=width, joint="curve")
            on, left, seg = not on, (gap if on else dash), [p]
        left -= L - pos
        seg.append((x1, y1))
    if on and len(seg) > 1:
        d.line(seg, fill=INK, width=width, joint="curve")


def _draw_body(d, kind, cx, cy, a, b, tip, stroke, u, spike):
    if kind == "free":
        return
    if kind == "narration":
        d.rectangle([cx - a, cy - b, cx + a, cy + b], fill=PAPER, outline=INK, width=stroke)
        return
    if kind == "speech":
        # one outline for body + tail: ink = both shapes grown by the stroke, paper = both shapes on
        # top. The old way gave the tail its own outline, which made a step where it met the ring.
        tail = _tail(cx, cy, a, b, tip) if tip else None
        d.ellipse([cx - a - stroke, cy - b - stroke, cx + a + stroke, cy + b + stroke], fill=INK)
        if tail:
            d.polygon(tail, fill=INK)
            d.line(tail + [tail[0]], fill=INK, width=2 * stroke, joint="curve")
        d.ellipse([cx - a, cy - b, cx + a, cy + b], fill=PAPER)
        if tail:
            d.polygon(tail, fill=PAPER)
    elif kind == "whisper":
        # comic convention for a whisper: the speech shape with a dashed outline
        tail = _tail(cx, cy, a, b, tip) if tip else None
        d.ellipse([cx - a, cy - b, cx + a, cy + b], fill=PAPER)
        if tail:
            d.polygon(tail, fill=PAPER)
        outside = lambda p: ((p[0] - cx) / a) ** 2 + ((p[1] - cy) / b) ** 2 >= 1.0
        if tail:  # outline = tail sides outside the body, then the body arc back to where the tail began
            side = [p for p in tail if outside(p)]
            a0, a1 = (math.atan2((q[1] - cy) / b, (q[0] - cx) / a) for q in (side[-1], side[0]))
        else:
            side, a0, a1 = [], 0.0, 0.0
        span = (a1 - a0) % (2 * math.pi) or 2 * math.pi
        arc = [(cx + a * math.cos(a0 + span * i / 180), cy + b * math.sin(a0 + span * i / 180)) for i in range(181)]
        _dashed(d, side + arc, 14 * u, 9 * u, stroke)
    elif kind == "shout":
        n, pts = 22, []
        tip_ang = _angle(cx, cy, a, b, tip) if tip else None
        for i in range(n * 2):
            ang = 2 * math.pi * i / (n * 2)
            r = 1.0 if i % 2 else spike + 0.06 * math.sin(i * 2.3)
            p = _ellipse_point(cx, cy, a * r, b * r, ang)
            if tip and i % 2 == 0 and abs((ang - tip_ang + math.pi) % (2 * math.pi) - math.pi) < math.pi / n:
                p = tuple(tip)
            pts.append(p)
        d.polygon(pts, fill=PAPER, outline=INK, width=stroke)
    elif kind == "thought":
        r = min(a, b) * THOUGHT_LOBE
        centres = _cloud_centres(cx, cy, a * 0.95, b * 0.92, r)
        for x, y in centres:
            d.ellipse([x - r - stroke, y - r - stroke, x + r + stroke, y + r + stroke], fill=INK)
        for x, y in centres:
            d.ellipse([x - r, y - r, x + r, y + r], fill=PAPER)
        d.ellipse([cx - a * 0.95, cy - b * 0.95, cx + a * 0.95, cy + b * 0.95], fill=PAPER)
        if tip:
            # small circles between the outer edge of the cloud and the tip
            oa, ob = shape_extents("thought", a, b)
            sx, sy = _ellipse_point(cx, cy, oa, ob, _angle(cx, cy, oa, ob, tip))
            room = math.hypot(tip[0] - sx, tip[1] - sy)
            k_size = max(0.6, min(1.0, room / (70 * u)))
            for t, rr in ((0.30, 14), (0.62, 9), (0.90, 6)):
                x, y = sx + (tip[0] - sx) * t, sy + (tip[1] - sy) * t
                rr *= u * k_size
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=PAPER, outline=INK, width=stroke)


def render(base: Image.Image, bubbles: list[Bubble], font_path, scale: float = 1.0, border: int = 4) -> Image.Image:
    """Draw bubbles over base (3x supersampled). scale = canvas_width / 1080.

    A bubble with clamp=True and a slot keeps its body inside the slot's inner
    border: shout spikes shrink first, then the bubble moves inward.
    Each bubble's `info` gets {"moved": (dx, dy)} in page px when clamping moved it.
    Tails start at the final (clamped) bubble; when the tail target lies inside the
    body or closer than TAIL_MIN to its edge no tail is drawn and `info` gets
    {"tail_skipped": True}.
    """
    base = base.convert("RGBA")
    layer = Image.new("RGBA", (base.width * SS, base.height * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    u = scale * SS
    stroke = max(1, round(3 * u))
    for bb in bubbles:
        kind = bb.kind if bb.kind in WEIGHT else "speech"
        font = load_font(str(font_path), round(bb.size * SS), WEIGHT[kind])
        lines = wrap_balanced(bb.text, font, bb.width * SS)
        lh = bb.size * SS * LINE_HEIGHT
        fc = rich.face(font)
        tw = max(fc.width(line) for line in lines)
        th = lh * len(lines)
        cx, cy = bb.at[0] * SS, bb.at[1] * SS
        a, b = shape_axes(kind, tw, th, u)
        spike = 1.22
        if bb.clamp and bb.slot:
            x0, y0, x1, y1 = bb.slot
            inset = (border + 2 * scale) * SS
            ix0, iy0, ix1, iy1 = x0 * SS + inset, y0 * SS + inset, x1 * SS - inset, y1 * SS - inset
            ex, ey = shape_extents(kind, a, b, spike)
            if kind == "shout" and (cx - ex < ix0 or cx + ex > ix1 or cy - ey < iy0 or cy + ey > iy1):
                spike = 1.10
                ex, ey = shape_extents(kind, a, b, spike)
            ncx, ncy = _fit_axis(cx, ex, ix0, ix1), _fit_axis(cy, ey, iy0, iy1)
            if (ncx, ncy) != (cx, cy):
                bb.info["moved"] = (round((ncx - cx) / SS), round((ncy - cy) / SS))
            cx, cy = ncx, ncy
        tip = None
        if bb.tail and kind not in ("narration", "free"):
            # the tail always starts from the final (clamped) body position
            ex, ey = shape_extents(kind, a, b, spike)
            tip = _cap_tip(cx, cy, ex, ey, (bb.tail[0] * SS, bb.tail[1] * SS), TAIL_DRAW_MAX * u)
            if bb.clamp and bb.slot:
                x0, y0, x1, y1 = bb.slot
                tip = (min(max(tip[0], x0 * SS), x1 * SS), min(max(tip[1], y0 * SS), y1 * SS))
            if _tail_room(cx, cy, ex, ey, tip) < TAIL_MIN[kind] * u:
                tip = None  # target inside or right at the edge of the bubble: a tail would be drawn inside
                bb.info["tail_skipped"] = True
        bb.info["tip"] = (round(tip[0] / SS, 1), round(tip[1] / SS, 1)) if tip else None   # where the tail really ends
        _draw_body(d, kind, cx, cy, a, b, tip, stroke, u, spike)
        if kind == "free":
            # text with no balloon (sound, a moan, an off-panel shout): white outline, tilted a little
            ow = round(4 * u)
            tile = Image.new("RGBA", (int(tw + 4 * ow), int(th + 4 * ow)), (0, 0, 0, 0))
            td = ImageDraw.Draw(tile)
            mid = (fc.ascent - fc.descent) / 2      # line middle -> baseline, as anchor "mm" did
            for i, line in enumerate(lines):
                fc.draw(tile, tile.width / 2 - fc.width(line) / 2, 2 * ow + lh * i + lh / 2 + mid, line,
                        INK, halo=ow, halo_fill=PAPER)
            tile = tile.rotate(bb.tilt, resample=Image.BICUBIC, expand=True)
            layer.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))
            continue
        for i, line in enumerate(lines):
            y = cy - th / 2 + lh * i + lh / 2
            fc.draw(layer, cx - fc.width(line) / 2, y + (fc.ascent - fc.descent) / 2, line, INK)
    layer = layer.resize(base.size, Image.LANCZOS)
    return Image.alpha_composite(base, layer).convert("RGB")


# --------------------------------------------------------------------------- automatic placement

_REGIONS_X = {"left": (0.02, 0.60), "right": (0.40, 0.98), "centre": (0.15, 0.85), None: (0.02, 0.98)}


def parse_bubble_space(text) -> tuple[str, str | None]:
    """'top-left' / 'upper right' / 'bottom centre' ... -> (vertical, horizontal). Unparseable -> ('top', None)."""
    t = str(text or "").lower()
    vertical = "bottom" if any(w in t for w in ("bottom", "lower", "below")) else "top"
    if "left" in t:
        horizontal = "left"
    elif "right" in t:
        horizontal = "right"
    elif any(w in t for w in ("centre", "center", "middle")):
        horizontal = "centre"
    else:
        horizontal = None
    return vertical, horizontal


FACE_HALF = 0.16   # half-size of the face box around a listed position, fraction of the panel height
MOUTH_DROP = 0.04  # the mouth is this far below the face centre, fraction of the panel height
TAIL_SHORT = 0.07  # auto tails stop this far before the mouth, fraction of the panel height


def face_boxes(positions: dict, slot_w: float, slot_h: float) -> dict:
    """{name: (x0, y0, x1, y1)} in slot px: a square of FACE_HALF * slot_h on each side
    of every listed face centre (fractions of the slot), clipped to the slot."""
    h = FACE_HALF * slot_h
    out = {}
    for name, (fx, fy) in (positions or {}).items():
        px, py = fx * slot_w, fy * slot_h
        out[name] = (max(0.0, px - h), max(0.0, py - h), min(float(slot_w), px + h), min(float(slot_h), py + h))
    return out


def mouth_point(position, slot_w: float, slot_h: float) -> tuple[float, float]:
    """Where an aimed tail points: just below the face centre, slot px."""
    return position[0] * slot_w, min(position[1] * slot_h + MOUTH_DROP * slot_h, float(slot_h))


def bubble_region(bubble_space, slot_w: float, slot_h: float) -> tuple[float, float, float, float]:
    """The preferred area for bubble centres parsed from bubble_space, slot px."""
    vertical, horizontal = parse_bubble_space(bubble_space)
    rx0, rx1 = (v * slot_w for v in _REGIONS_X[horizontal])
    ry0, ry1 = (0.0, 0.5 * slot_h) if vertical == "top" else (0.5 * slot_h, float(slot_h))
    return rx0, ry0, rx1, ry1


def _entry(e):
    """(key, kind, text, speaker) from a 3- or 4-tuple."""
    return (e[0], e[1], e[2], e[3] if len(e) > 3 else None)


def auto_place(entries, slot_w: int, slot_h: int, bubble_space, reading_direction: str, size_px: float,
               scale: float, measure_fn, positions: dict | None = None, avoid=(), busy=None,
               face_rects: dict | None = None, avoid_cov=None, body_cov=None, objects=()) -> dict:
    """objects: speaker keys whose position is a point on a thing (lamp, phone), not a face: no face
    box is kept around it, the tail just aims at it.
    avoid_cov(rect_px) / body_cov(rect_px) -> 0..1: share of the balloon over avoid shapes / people
    (masks, any shape); body_cov replaces the guessed body boxes under faces when given.

    Guess placements (fractions of the slot) for dialogue entries of one panel.

    entries: [(key, kind, text[, speaker])] in script order. measure_fn(kind, text,
    width_px, size_px) returns (extent_x, extent_y) of the bubble body in px.

    With `positions` ({character: [x, y]} face centres, fractions of the slot) the
    bubbles are searched for on a grid: never on a face box (see face_boxes) or on
    another bubble, near the speaker's mouth, preferring the bubble_space area and
    keeping the reading order; the tail aims at the speaker's mouth. Narration and
    speakers without a position get no aimed tail.

    Without positions bubbles are packed in reading order into rows inside the
    bubble_space area (top area when it cannot be parsed): left to right (right to
    left for rtl), a new row below (above, for bottom areas) when a row is full.
    Speech/shout/thought get a provisional tail pointing into the panel.
    """
    if not entries:
        return {}
    entries = [_entry(e) for e in entries]
    if positions or avoid or avoid_cov:   # avoid: [(x0, y0, x1, y1)] px, objects balloons should not cover
        return _auto_place_faces(entries, slot_w, slot_h, bubble_space, reading_direction, size_px,
                                 scale, measure_fn, positions or {}, avoid, busy, face_rects, avoid_cov, body_cov,
                                 objects)
    vertical, horizontal = parse_bubble_space(bubble_space)
    rtl = reading_direction == "rtl"
    rx0, rx1 = (v * slot_w for v in _REGIONS_X[horizontal])
    align = horizontal or ("right" if rtl else "left")
    width_px = max(0.12 * slot_w, min(DEFAULT_WIDTH * slot_w, ((rx1 - rx0) - 44 * scale) / 1.32))
    gap = 0.02 * slot_w
    pad = 0.03 * slot_h
    stagger = 0.03 * slot_h

    sized = [(key, kind, *measure_fn(kind, text, width_px, size_px)) for key, kind, text, _sp in entries]
    rows, row, row_w = [], [], 0.0
    for item in sized:
        w = 2 * item[2]
        if row and row_w + gap + w > rx1 - rx0:
            rows.append(row)
            row, row_w = [], 0.0
        row_w += (gap if row else 0) + w
        row.append(item)
    rows.append(row)

    out = {}
    edge = pad if vertical == "top" else slot_h - pad
    for row in rows:
        total = sum(2 * ex for _, _, ex, _ in row) + gap * (len(row) - 1)
        if align == "left":
            start = rx0
        elif align == "right":
            start = rx1 - total
        else:
            start = (rx0 + rx1 - total) / 2
        row_h = max(2 * ey + k * stagger for k, (_, _, _, ey) in enumerate(row))
        # x positions left to right; reading order runs right to left for rtl
        xs, x = [], start
        for _, _, ex, _ in (reversed(row) if rtl else row):
            xs.append(x + ex)
            x += 2 * ex + gap
        if rtl:
            xs.reverse()
        for k, ((key, kind, ex, ey), cx) in enumerate(zip(row, xs)):
            if vertical == "top":
                cy = edge + ey + k * stagger
            else:
                cy = edge - row_h + ey + k * stagger
            cx = _fit_axis(cx, ex, 0.02 * slot_w, 0.98 * slot_w)
            cy = _fit_axis(cy, ey, 0.02 * slot_h, 0.98 * slot_h)
            place = {"at": [round(cx / slot_w, 3), round(cy / slot_h, 3)], "width": round(width_px / slot_w, 3)}
            if kind != "narration":
                ty = cy + ey + 0.10 * slot_h if vertical == "top" else cy - ey - 0.10 * slot_h
                tx = cx + (0.5 * slot_w - cx) * 0.25
                ty = min(max(ty, 0.02 * slot_h), 0.98 * slot_h)
                place["tail"] = [round(tx / slot_w, 3), round(ty / slot_h, 3)]
            place["auto"] = True
            out[key] = place
        edge = edge + row_h + stagger if vertical == "top" else edge - row_h - stagger
    return out


def _overlap(r1, r2) -> float:
    w = min(r1[2], r2[2]) - max(r1[0], r2[0])
    h = min(r1[3], r2[3]) - max(r1[1], r2[1])
    return w * h if w > 0 and h > 0 else 0.0


def _rect_dist(r, p) -> float:
    dx = max(r[0] - p[0], 0.0, p[0] - r[2])
    dy = max(r[1] - p[1], 0.0, p[1] - r[3])
    return math.hypot(dx, dy)


def _inside(r, p) -> bool:
    return r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3]


def _reads_before(n, p, rtl: bool) -> bool:
    """True when bubble rect n would be read before the already placed rect p."""
    ncx, pcx = (n[0] + n[2]) / 2, (p[0] + p[2]) / 2
    ncy, pcy = (n[1] + n[3]) / 2, (p[1] + p[3]) / 2
    if ncy < p[1] + 0.25 * (p[3] - p[1]):  # centre above p's top quarter: the eye gets there first
        return True
    earlier_side = ncx >= pcx if rtl else ncx <= pcx
    return earlier_side and ncy < pcy + 0.25 * (p[3] - p[1])


def _span(lo, hi, step):
    if hi < lo:
        return [(lo + hi) / 2]
    n = max(1, int((hi - lo) / step))
    return [lo + (hi - lo) * i / n for i in range(n + 1)]



def _auto_place_faces(entries, slot_w, slot_h, bubble_space, reading_direction, size_px, scale, measure_fn,
                      positions, avoid=(), busy=None, face_rects=None, avoid_cov=None, body_cov=None,
                      objects=()) -> dict:
    """busy(rect) -> 0..1, how much picture detail a rect covers (None = unknown)."""
    rtl = reading_direction == "rtl"
    vertical, _horizontal = parse_bubble_space(bubble_space)
    faces = face_boxes(positions, slot_w, slot_h)
    # real detected boxes (px) replace the 0.32-panel-high guess squares: those left no room above
    # a head, so balloons slid down onto the body (Christmas panels, 2026-11-22)
    faces.update({k: v for k, v in (face_rects or {}).items() if k in faces})
    # a talking object is not a face: the box around its point pushed the balloon off the very spot
    # the user clicked (lamp panel, 2026-11-23)
    for k in objects:
        faces.pop(k, None)
    clear = 1.0  # px; keeps placements rounded to 3 decimals off the boxes too
    face_list = [(b[0] - clear, b[1] - clear, b[2] + clear, b[3] + clear) for b in faces.values()]
    avoid_boxes = [tuple(float(v) for v in b) for b in avoid]   # weighted like avoid_cov, not a hard rule
    # the body below each face: a softer obstacle (bubbles belong above or beside heads)
    bodies = [(max(0.0, b[0] - 0.2 * (b[2] - b[0])), b[3], min(float(slot_w), b[2] + 0.2 * (b[2] - b[0])),
               float(slot_h)) for b in faces.values()]
    region = bubble_region(bubble_space, slot_w, slot_h)
    mx, my = 0.02 * slot_w, 0.02 * slot_h
    nmx, nmy = 0.01 * slot_w, 0.01 * slot_h   # captions sit closer to the panel edge
    gap = 0.015 * slot_w
    base_w = max(0.12 * slot_w, DEFAULT_WIDTH * slot_w)
    widths = [base_w, max(0.12 * slot_w, 0.75 * base_w), max(0.12 * slot_w, 0.55 * base_w)]
    widths.append(min(0.6 * slot_w, 1.5 * base_w))  # a wide, flat option for big fonts over a sky strip (lamp panel, 2026-11-23)
    # a caption may run as a wide 1-2 line strip; narrow only it became a 4-line tower (Paris, 2026-11-23)
    caption_widths = [0.7 * slot_w, 0.5 * slot_w] + widths
    reach = TAIL_MAX * scale + TAIL_SHORT * slot_h  # farthest mouth a capped tail still points at
    corner = (float(slot_w) if rtl else 0.0, 0.0 if vertical == "top" else float(slot_h))
    def _run(banned):
        # greedy, line by line in reading order; `banned` = centres the FIRST balloon may not use
        total = 0.0
        placed: list[tuple[float, float, float, float]] = []
        free_rects: list[tuple[float, float, float, float]] = []
        tails: list[tuple[float, float, float, float]] = []  # (bubble centre, mouth) of placed tails
        out = {}
        for idx, (key, kind, text, speaker) in enumerate(entries):
            aimed = kind != "narration" and speaker in positions
            # a detected face's position IS its mouth already (panel.detect: 0.78 down the face box);
            # dropping it another MOUTH_DROP aimed tails at the neck and shoulder (alexmeme fridge
            # panel, 2026-11-25: tail ended 138 px from the mouth). A listed face centre still drops.
            mouth = None
            if aimed:
                mouth = ((positions[speaker][0] * slot_w, positions[speaker][1] * slot_h)
                         if speaker in (face_rects or {}) else mouth_point(positions[speaker], slot_w, slot_h))
            best = None
            narr = kind == "narration"
            emx, emy = (nmx, nmy) if narr else (mx, my)
            for wi, wpx in enumerate(caption_widths if narr else widths):
                ex, ey = measure_fn(kind, text, wpx, size_px)
                area = max(1.0, 4 * ex * ey)
                for cx in _span(emx + ex, slot_w - emx - ex, slot_w / 48):
                    # a caption is glued to the top or bottom edge of the panel, never floating mid-frame
                    # (it drifted onto a dresser in the middle of 'Meeting his mom', 2026-11-23)
                    cys = [emy + ey, slot_h - emy - ey] if narr else _span(emy + ey, slot_h - emy - ey, slot_h / 48)
                    for cy in cys:
                        if idx == 0 and any(abs(cx - bx) < 0.12 * slot_w and abs(cy - by) < 0.12 * slot_h for bx, by in banned):
                            continue
                        r = (cx - ex, cy - ey, cx + ex, cy + ey)
                        cost = 0.15 * wi if not narr else 0.0
                        # a one-line strip across the panel reads as a banner, not a balloon: widths are
                        # page fractions, so a smaller font fit a whole shout on one 1393-px row
                        # ("занадто великий бабл", 2026-11-29). Captions may run as strips.
                        if not narr:
                            cost += FLAT_W * max(0.0, ex / max(ey, 1.0) - FLAT_RATIO)
                        for box in face_list:
                            hit = _overlap(r, box)
                            if hit and kind == "narration":  # narration ignores positions: only a soft nudge
                                cost += 12 * hit / area
                            elif hit:  # never on a face, unless nothing else fits
                                cost += 100 + 12 * hit / area
                        # Under the speaker's own chin is a letterer's ordinary spot: the body there
                        # is theirs, and the tail is a stub. Priced like any body it lost to a bare
                        # panel edge three faces away — "yes дуже далеко, можна було знизу під
                        # підборіддям" (prod 2026-12-03 161327/161650/161710). Someone else's body
                        # keeps the full price ("на хлопці і на дівчині бабл", 2026-11-23).
                        own = 0.0
                        fb_ = faces.get(speaker) if aimed else None
                        if fb_:
                            fw_, fh_ = fb_[2] - fb_[0], fb_[3] - fb_[1]
                            chin = (fb_[0] - 0.5 * fw_, fb_[3], fb_[2] + 0.5 * fw_, fb_[3] + CHIN_DEPTH * fh_)
                            own = _overlap(r, chin) / area
                        body_k = 1.0 - CHIN_DISCOUNT * own
                        if body_cov is not None:   # real silhouettes (person mask)
                            cost += BODY_W * body_cov(r) * body_k
                        else:
                            for box in bodies:
                                cost += BODY_W * _overlap(r, box) / area * body_k
                        for box in avoid_boxes:
                            cost += AVOID_W * _overlap(r, box) / area
                        if avoid_cov is not None:
                            cost += AVOID_W * avoid_cov(r)
                        if busy is not None:
                            cost += BUSY_W * busy(r)
                        padded = (r[0] - gap, r[1] - gap, r[2] + gap, r[3] + gap)
                        for q in placed:
                            hit = _overlap(padded, q)
                            if hit:  # balloons never overlap each other unless nothing else fits
                                cost += 50 + 12 * hit / area
                            # bubble-less sound text is not part of the reading order (lamp panel, 2026-11-23)
                            if kind != "free" and q not in free_rects and _reads_before(r, q, rtl):
                                cost += ORDER_W
                        # centre inside the bubble_space area, and close to its top (bottom) edge
                        cost += 1.0 * (max(region[0] - cx, 0, cx - region[2]) / slot_w
                                       + max(region[1] - cy, 0, cy - region[3]) / slot_h)
                        cost += 0.3 * (cy / slot_h if vertical == "top" else 1 - cy / slot_h)
                        if mouth:
                            dist = _rect_dist(r, mouth)
                            cost += 2.5 * dist / slot_h + REACH_W * max(0.0, dist - reach) / slot_h
                            # A tail several times the balloon's own size reads as the balloon having
                            # wandered off: a 130 px "Yes" with a 280 px tail (prod 2026-12-03 161327).
                            # The same 260 px beside a bigger balloon was rated good (11-23 061845), so
                            # the measure is relative — to the balloon's size as sqrt(area), not its
                            # width: against width the placer stretched "You are serios?" into a
                            # one-line banner to buy a longer tail; a banner's area hardly grows.
                            free = TAIL_REL * 2 * math.sqrt(ex * ey)
                            cost += TAIL_LEN_W * max(0.0, dist - free) / slot_h
                            cost += BELOW_W * max(0.0, cy - mouth[1]) / slot_h * body_k  # below the speaker's mouth
                            # a tail running through another balloon (over its text) is unreadable
                            steps = [(cx + (mouth[0] - cx) * t, cy + (mouth[1] - cy) * t) for t in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)]
                            if any(_inside(q, p) and not _inside(r, p) for q in placed for p in steps):
                                cost += TAIL_CROSS_W
                            # a tail crossing someone else's face reads as the wrong speaker
                            for name, box in faces.items():
                                if name == speaker or _inside(box, mouth):
                                    continue
                                if any(_inside(box, (cx + (mouth[0] - cx) * t, cy + (mouth[1] - cy) * t))
                                       for t in (0.2, 0.4, 0.6, 0.8)):
                                    cost += 0.8
                                    break
                        elif kind == "narration":
                            cost += 1.0 * math.hypot(cx - corner[0], cy - corner[1]) / slot_h
                        # ... and so is a balloon sitting on an earlier balloon's tail
                        for x0, y0, x1, y1 in tails:
                            if any(_inside(r, (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)) for t in (0.3, 0.5, 0.7, 0.9)):
                                cost += TAIL_CROSS_W
                                break
                        if TRACE is not None:
                            TRACE.append((idx, wi, cx, cy, cost))
                        if best is None or cost < best[0]:
                            best = (cost, cx, cy, ex, ey, wpx)
            if best is None:
                return None
            _cost, cx, cy, ex, ey, wpx = best
            total += _cost
            if idx == 0:
                first = (cx, cy)
            rect = (cx - ex, cy - ey, cx + ex, cy + ey)
            placed.append(rect)
            if kind == "free":
                free_rects.append(rect)
            if mouth:
                tails.append((cx, cy, mouth[0], mouth[1]))
            place = {"at": [round(cx / slot_w, 3), round(cy / slot_h, 3)], "width": round(wpx / slot_w, 3)}
            if mouth:
                # stop a little before the mouth so the tail does not cover the face
                dx, dy = cx - mouth[0], cy - mouth[1]
                dist = math.hypot(dx, dy) or 1.0
                # stop just outside the speaker's face box along the ray: a fixed 7% of the panel landed
                # on the chest of a man lying on the floor (Paris, 2026-11-23)
                ux, uy = dx / dist, dy / dist
                fb = faces.get(speaker)
                if fb:
                    # walk from the mouth toward the bubble; the tip goes just past the last point still
                    # inside the speaker's face box, so the tail never crosses the face (garden panels,
                    # 2026-11-23: a mouth point below the box let tails run over nose and lips)
                    # The face is the oval inscribed in its box, not the box: toward a corner the box
                    # is hair or background, and stopping at the box corner left the tip ~1 face width
                    # off the mouth (alexmeme fridge panel, 2026-11-25). Margin scales with the face.
                    fcx, fcy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
                    fa, fbb = max(1.0, (fb[2] - fb[0]) / 2), max(1.0, (fb[3] - fb[1]) / 2)
                    last_in, t = 0.0, 0.0
                    while t < dist:
                        px, py = mouth[0] + ux * t, mouth[1] + uy * t
                        if ((px - fcx) / fa) ** 2 + ((py - fcy) / fbb) ** 2 <= 1.0:
                            last_in = t
                        t += 2.0
                    face_out = last_in + 0.08 * 2 * fa
                else:
                    face_out = TAIL_SHORT * slot_h
                short = min(face_out, max(0.0, _rect_dist(rect, mouth) - 0.02 * slot_h))
                tx, ty = mouth[0] + dx / dist * short, mouth[1] + dy / dist * short
                place["tail"] = [round(tx / slot_w, 3), round(ty / slot_h, 3)]
            elif kind != "narration":
                below = cy < slot_h / 2
                ty = cy + ey + 0.10 * slot_h if below else cy - ey - 0.10 * slot_h
                tx = cx + (0.5 * slot_w - cx) * 0.25
                ty = min(max(ty, 0.02 * slot_h), 0.98 * slot_h)
                place["tail"] = [round(tx / slot_w, 3), round(ty / slot_h, 3)]
            place["auto"] = True
            out[key] = place
        return total, out, first

    # try a few places for the first balloon and keep the best whole layout: greedy alone parked the
    # first line on the other speaker and left the second only spots whose tail ran through it
    # (desert panels, 2026-11-23)
    best_run, banned = None, []
    for _ in range(6 if len(entries) > 1 else 1):
        run = _run(banned)
        if run is None:
            break
        if best_run is None or run[0] < best_run[0]:
            best_run = run
        banned.append(run[2])
    return best_run[1]


# --------------------------------------------------------------------------- debug overlay


def debug_overlay(img: Image.Image, slots: dict, faces: dict, mouths: dict, regions: dict) -> Image.Image:
    """Translucent overlay of what auto placement assumed, all in page px:
    slots {id: box} (blue outline), regions {id: box} bubble_space area (green),
    faces {label: box} (red), mouths {label: (x, y)} (red dot)."""
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = max(2, round(base.width / 360))
    try:
        font = ImageFont.load_default(size=max(12, base.width // 60))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for _sid, box in regions.items():
        d.rectangle(box, fill=(60, 200, 90, 40), outline=(60, 200, 90, 200), width=lw)
    for sid, box in slots.items():
        d.rectangle(box, outline=(40, 110, 255, 220), width=lw * 2)
        d.text((box[0] + 4 * lw, box[1] + 3 * lw), f"slot {sid}", fill=(40, 110, 255, 255), font=font)
    for label, box in faces.items():
        d.rectangle(box, fill=(255, 40, 40, 60), outline=(255, 40, 40, 220), width=lw)
        d.text((box[0] + 3 * lw, box[3] - 3 * lw), label, fill=(255, 40, 40, 255), font=font, anchor="ld")
    for _label, (x, y) in mouths.items():
        r = 3 * lw
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 40, 40, 230))
    return Image.alpha_composite(base, layer).convert("RGB")
