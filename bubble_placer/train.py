"""Balloon train: one speaker's lines as rounded blocks joined by short necks.

Drawn after a reference page (measured and compared by scripts/train_ref.py):
the blocks are rounded rectangles hugging their text, the necks are narrow vertical bars, and
where a neck meets a block the corner is filleted, so the whole train is one filled shape with
one outline — not separate balloons with sticks between them.

Built as a mask, not as a path: the union of blocks, necks and tail is drawn at k×, a
morphological close puts the concave fillets in, and the outline is the mask dilated by the
stroke. A union of shapes has no inside lines to erase, which is what made the spliced version
fragile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import copy
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Block:
    box: list[float]                 # x0, y0, x1, y1 of the fill (outline sits outside it)
    lines: list[str] = field(default_factory=list)
    radius: float = 0.0              # corner radius; 0 = 0.30 of the block's shorter side
    font_px: int = 0                 # 0 = the train's size; a one-word opener is set larger
    angle: float = 0.0               # degrees, positive = clockwise on the page; text follows
    corners: list | None = None      # four hand-drawn corners (see lean()); None = the box's


@dataclass
class Train:
    blocks: list[Block]
    necks: list[tuple[float, float]]  # (x centre, width) joining block i to block i+1
    tail: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    fill: tuple[int, int, int] = (222, 222, 222)   # RGB
    ink: tuple[int, int, int] = (55, 51, 59)
    stroke: float = 3.0
    fillet: float = 6.0              # radius of the neck-to-block rounding
    font: str = ""
    font_px: int = 18
    line_h: float = 1.15             # line pitch in font px
    bulge: float = 0.012             # sides bow outward by this fraction of their length
    wobble: float = 0.8              # hand tremor of the outline, px (low frequency)
    seed: int = 0


def pillow(box, r: float, bulge: float, wobble: float, seed: int, step: float = 2.0,
           corners: list | None = None) -> list:
    """A hand-drawn rounded quadrilateral: corners rounded, sides bowed out, a slow tremor.

    `corners` are four points, top-left then clockwise; without them the box's own corners —
    a rounded rectangle. With them every side may lean a little and no two are parallel, which
    is what a block drawn by hand looks like, without turning the whole block.

    Each corner is rounded by a quadratic curve from r before it to r after it; each side is
    pushed out along its normal by a sine bump (`bulge` × its length mid-side), and every point
    then gets two slow sines phased off `seed`, so no two blocks share a wobble.
    """
    x0, y0, x1, y1 = box
    C = corners or [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    # A vertex may carry its own radius as a third value: the in-between points lean() adds
    # along each side are rounded gently, the four real corners by r.
    rad = [c[2] if len(c) > 2 else r for c in C]
    C = [(c[0], c[1]) for c in C]

    def toward(p, q, dist):
        d = max(1e-6, math.hypot(q[0] - p[0], q[1] - p[1]))
        return (p[0] + (q[0] - p[0]) * dist / d, p[1] + (q[1] - p[1]) * dist / d)

    pts = []
    n_c = len(C)
    for i in range(n_c):
        c, nxt, prv = C[i], C[(i + 1) % n_c], C[i - 1]
        ri = min(rad[i], 0.5 * math.hypot(c[0] - prv[0], c[1] - prv[1]),
                 0.5 * math.hypot(c[0] - nxt[0], c[1] - nxt[1]))
        rn = min(rad[(i + 1) % n_c], 0.5 * math.hypot(c[0] - nxt[0], c[1] - nxt[1]))
        a_, b_ = toward(c, prv, ri), toward(c, nxt, ri)
        m = max(3, int(ri * math.pi / 2 / step))
        for j in range(m):                       # corner: A -> (corner) -> B
            u = j / m
            pts.append(((1 - u) ** 2 * a_[0] + 2 * (1 - u) * u * c[0] + u * u * b_[0],
                        (1 - u) ** 2 * a_[1] + 2 * (1 - u) * u * c[1] + u * u * b_[1]))
        e = toward(nxt, c, rn)                   # side: B -> just before the next corner
        L = math.hypot(e[0] - b_[0], e[1] - b_[1])
        dx, dy = (e[0] - b_[0]) / max(1e-6, L), (e[1] - b_[1]) / max(1e-6, L)
        nx, ny = dy, -dx                         # outward, for clockwise corners on screen
        n = max(2, int(L / step))
        for k in range(n):
            t = k / n
            bb = bulge * L * math.sin(math.pi * t)
            pts.append((b_[0] + dx * L * t + nx * bb, b_[1] + dy * L * t + ny * bb))
    ph = [(seed * 37 % 101) / 101 * 6.283, (seed * 53 % 89) / 89 * 6.283]
    gx, gy = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    N = len(pts)
    for i, (x, y) in enumerate(pts):
        th = 2 * math.pi * i / N
        w = wobble * (0.65 * math.sin(3 * th + ph[0]) + 0.35 * math.sin(7 * th + ph[1]))
        vx, vy = x - gx, y - gy
        d = max(1e-6, math.hypot(vx, vy))
        out.append((x + vx / d * w, y + vy / d * w))
    return out


def lean(box, i: int, seed: int, amp: float) -> list:
    """Four corners for block i: each edge leans a little, the top edge's lean alternating
    block to block — the rhythm a hand falls into — and the rest set by `seed`.

    Corners only ever move by up to `amp`, which is kept under the text padding, so the
    lettering inside stays level and never touches the outline.
    """
    x0, y0, x1, y1 = box

    def u(k):                                    # repeatable 0..1 per block, corner, seed
        return (math.sin(12.9898 * (i + 1) + 78.233 * (k + 1) + 37.719 * (seed + 1))
                * 43758.5453) % 1.0
    sign = 1.0 if (i + seed) % 2 == 0 else -1.0
    top = sign * amp * (0.5 + 0.5 * u(0))        # top edge: always leans, sign alternates
    bot = -sign * amp * (0.4 + 0.6 * u(1))       # bottom: the other way, often the most —
                                                 # the reference's bottoms lean up to 6.5 deg
    j = [amp * 0.5 * (2 * u(k) - 1) for k in (2, 3, 4, 5)]   # sides: a little either way
    corners = [(x0 + j[0], y0 + top), (x1 + j[1], y0 - top),
               (x1 + j[2], y1 + bot), (x0 + j[3], y1 - bot)]
    # Two in-between points per side, at a third and two thirds, nudged across the side by up
    # to 0.6 amp: a hand draws a long side as a few strokes with soft breaks, not one ruled
    # line. Rounded with a radius of a third of the side's length, so a break is a bend, not
    # a kink.
    out = []
    for c in range(4):
        p, q = corners[c], corners[(c + 1) % 4]
        out.append(corners[c])
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        nx, ny = (q[1] - p[1]) / max(1e-6, L), -(q[0] - p[0]) / max(1e-6, L)
        for t_, k in ((1 / 3, 6 + 2 * c), (2 / 3, 7 + 2 * c)):
            off = amp * 0.6 * (2 * u(k) - 1)
            out.append((p[0] + (q[0] - p[0]) * t_ + nx * off,
                        p[1] + (q[1] - p[1]) * t_ + ny * off, L / 3))
    return out


def _turn(pts: list, cx: float, cy: float, deg: float) -> list:
    """Points rotated `deg` clockwise (image y points down) about (cx, cy)."""
    if not deg:
        return pts
    a = math.radians(deg)
    c, s_ = math.cos(a), math.sin(a)
    return [(cx + (x - cx) * c - (y - cy) * s_, cy + (x - cx) * s_ + (y - cy) * c)
            for x, y in pts]


def tilts(n: int, seed: int = 0, lo: float = 1.0, hi: float = 3.0) -> list[float]:
    """Hand-drawn tilt for n blocks: sign alternates (left, right, left…) — the rhythm — and the
    size varies between `lo` and `hi` degrees, fixed by `seed` so a train renders the same way
    every time. 2-9 degrees read as blocks tumbling off the page (judged by eye, 2026-12-03);
    the default is now off altogether, with lean() giving the hand-drawn look instead."""
    out, sign = [], -1.0 if seed % 2 == 0 else 1.0
    for i in range(n):
        u = (math.sin(12.9898 * (i + 1) + 78.233 * (seed + 1)) * 43758.5453) % 1.0
        out.append(sign * (lo + (hi - lo) * u))
        sign = -sign
    return out


def neck(n) -> tuple[str, float, float]:
    """(orientation, position, width). "v" joins a block to the one below at x = position;
    "h" joins it to the one on its right at y = position. A bare (x, width) is vertical."""
    return ("v", n[0], n[1]) if len(n) == 2 else (n[0], n[1], n[2])


def train_mask(t: Train, size: tuple[int, int], k: int = 4) -> np.ndarray:
    """The filled train at k× resolution, uint8 0/255, fillets included."""
    W, H = size
    im = Image.new("L", (W * k, H * k), 0)
    d = ImageDraw.Draw(im)
    for b in t.blocks:
        x0, y0, x1, y1 = b.box
        r = b.radius or 0.30 * min(x1 - x0, y1 - y0)
        poly = _turn(pillow(b.box, r, t.bulge, t.wobble, t.seed + 7 * t.blocks.index(b),
                            corners=b.corners),
                     (x0 + x1) / 2, (y0 + y1) / 2, b.angle)
        d.polygon([(px * k, py * k) for px, py in poly], fill=255)
    for i, n in enumerate(t.necks):
        o, p, w = neck(n)
        a, b = t.blocks[i].box, t.blocks[i + 1].box
        # From inside one block to inside the other; the blocks cover the overlap.
        if o == "v":
            ya = a[3] - min(a[3] - a[1], 4 * t.fillet)
            yb = b[1] + min(b[3] - b[1], 4 * t.fillet)
            d.rectangle([(p - w / 2) * k, ya * k, (p + w / 2) * k, yb * k], fill=255)
        else:
            xa = a[2] - min(a[2] - a[0], 4 * t.fillet)
            xb = b[0] + min(b[2] - b[0], 4 * t.fillet)
            d.rectangle([xa * k, (p - w / 2) * k, xb * k, (p + w / 2) * k], fill=255)
    if t.tail:
        tip, ba, bb = t.tail
        # Flanks bowed the same way, so the tip leans instead of standing as a straight wedge.
        mx, my = (ba[0] + bb[0]) / 2, (ba[1] + bb[1]) / 2
        bend = (-(tip[1] - my) * 0.12, (tip[0] - mx) * 0.12)
        def q(p0, p2):
            c = ((p0[0] + p2[0]) / 2 + bend[0], (p0[1] + p2[1]) / 2 + bend[1])
            return [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * c[0] + u * u * p2[0],
                     (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * c[1] + u * u * p2[1])
                    for u in (i / 12 for i in range(13))]
        poly = q(ba, tip) + q(tip, bb)[1:]
        d.polygon([(px * k, py * k) for px, py in poly], fill=255)
    m = np.array(im)
    r = max(1, int(round(t.fillet * k)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc)
    # The close is kept only around each neck. Applied everywhere it also bridges any two blocks
    # that sit closer than two fillet radii — the reference's 3rd and 4th blocks, 10px apart,
    # fused into one slab and the neck between them vanished.
    zone = np.zeros_like(m)
    for i, n in enumerate(t.necks):
        o, p, w = neck(n)
        a, b = t.blocks[i].box, t.blocks[i + 1].box
        f2 = 2 * t.fillet
        if o == "v":
            zone[int((a[3] - f2) * k):int((b[1] + f2) * k),
                 int((p - w / 2 - f2) * k):int((p + w / 2 + f2) * k)] = 255
        else:
            zone[int((p - w / 2 - f2) * k):int((p + w / 2 + f2) * k),
                 int((a[2] - f2) * k):int((b[0] + f2) * k)] = 255
    return np.maximum(m, closed & zone)


def _region(t: Train, W: int, H: int) -> tuple[int, int, int, int]:
    """The page rectangle the train (tail and outline included) can touch."""
    x0, y0, x1, y1 = bounds(t)
    if t.tail:
        xs, ys = [p[0] for p in t.tail], [p[1] for p in t.tail]
        x0, y0, x1, y1 = min(x0, *xs), min(y0, *ys), max(x1, *xs), max(y1, *ys)
    # A turned block reaches past its box by up to sin(angle) of its other side.
    turn = max([abs(math.sin(math.radians(b.angle))) * max(b.box[2] - b.box[0], b.box[3] - b.box[1])
                for b in t.blocks] + [0.0])
    pad = 2 * t.stroke + 2 * t.fillet + 4 + turn
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)),
            min(W, int(math.ceil(x1 + pad))), min(H, int(math.ceil(y1 + pad))))


def page_mask(t: Train, size: tuple[int, int], k: int = 4) -> np.ndarray:
    """The train's fill on the whole page at 1× (0..255, anti-aliased edge).

    Drawn only over the train's own rectangle: the k× mask of a whole 1344x1792 page took 3.5s
    per call, which was most of the eval's runtime.
    """
    W, H = size
    x0, y0, x1, y1 = _region(t, W, H)
    out = np.zeros((H, W), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return out
    local = shift(copy.deepcopy(t), -x0, -y0)
    m = train_mask(local, (x1 - x0, y1 - y0), k)
    out[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return out


def draw_train(img: np.ndarray, t: Train, k: int = 4) -> np.ndarray:
    """Composite the train onto a BGR image: outline, fill, then text."""
    H0, W0 = img.shape[:2]
    rx0, ry0, rx1, ry1 = _region(t, W0, H0)
    if rx1 <= rx0 or ry1 <= ry0:
        return img
    # Outline and fill are composited over the train's own rectangle only; text is drawn on the
    # full page afterwards in page coordinates.
    full = img
    img = img[ry0:ry1, rx0:rx1]
    H, W = img.shape[:2]
    m = train_mask(shift(copy.deepcopy(t), -rx0, -ry0), (W, H), k)
    s = max(1, int(round(t.stroke * k)))
    ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1, 2 * s + 1)))
    a_out = cv2.resize(ring, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    a_in = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    ink = np.array(t.ink[::-1], np.float32)
    fill = np.array(t.fill[::-1], np.float32)
    out = img.astype(np.float32) * (1 - a_out) + ink * a_out
    out = out * (1 - a_in) + fill * a_in
    page = full.copy()
    page[ry0:ry1, rx0:rx1] = out.clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)).convert("RGBA")
    d = ImageDraw.Draw(pil)
    for b in t.blocks:
        if not b.lines:
            continue
        px = b.font_px or t.font_px
        f = ImageFont.truetype(t.font, px) if t.font else ImageFont.load_default()
        asc, desc = f.getmetrics()
        pitch = px * t.line_h
        x0, y0, x1, y1 = b.box
        widest = max(d.textlength(ln, font=f) for ln in b.lines)
        block_h = pitch * (len(b.lines) - 1) + asc + desc
        # Set level on a tile of the box's size, then turned with the block: lettering written
        # inside a tilted balloon follows its baseline.
        bw_, bh_ = int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0))
        tile = Image.new("RGBA", (bw_, bh_), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        tx = max(0.0, (bw_ - widest) / 2)                  # text block centred in the box…
        ty = bh_ / 2 - block_h / 2
        for ln in b.lines:                                 # …lines left-aligned within it
            td.text((tx, ty), ln, font=f, fill=tuple(t.ink) + (255,))
            ty += pitch
        if b.angle:
            tile = tile.rotate(-b.angle, resample=Image.BICUBIC, expand=True)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        pil.alpha_composite(tile, (int(round(cx - tile.width / 2)), int(round(cy - tile.height / 2))))
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def _greedy(words: list[str], f: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    lines, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cur and f.getlength(t) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def _wrap(text: str, f: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    """Greedy line count, then the narrowest width that keeps it — so lines come out even.

    Plain greedy filling left "is?" alone on the last line of "You know what the worst part
    is?": a widow, and a block as wide as its longest line around mostly empty space. Shrinking
    the width until the line count would grow spreads the words evenly instead.
    """
    words = text.split()
    best = _greedy(words, f, max_w)
    n = len(best)
    lo = max(f.getlength(w) for w in words)
    hi = max_w
    for _ in range(18):
        mid = (lo + hi) / 2
        if len(_greedy(words, f, mid)) <= n:
            hi = mid
        else:
            lo = mid
    return _greedy(words, f, hi)


def layout_train(beats: list[str], font: str, font_px: int, x: float = 0, y: float = 0,
                 chars: int = 16, line_h: float = 1.15, steps: list[str] | None = None,
                 tilt: bool = False, seed: int = 0, lean_em: float = 0.25) -> Train:
    """Blocks sized from their text, stacked as the reference page stacks them.

    Proportions measured off the reference (font 19px): pad ~0.45 em at the sides and ~0.55 em
    top and bottom, necks one em long and half an em wide, corner radius ~1 em. A line wraps at
    about `chars` characters — the reference runs 12–17. A single short word gets a near-round
    block, set a size up (the reference's "Hi," is ~1.6× the body text).

    `steps[i]` says where block i+1 goes: "down" (below block i — the reference only ever does
    this) or "right" (beside it, joined by a horizontal neck). Down and right are the only two:
    both keep reading order, and a neck that has to run left or diagonally reads backwards.

    Stagger on a down step: shift right of the block above by a fifth of the narrower width,
    except every third, which steps back left — the reference reads right, left, right. A neck
    sits in the middle of the two blocks' straight (non-corner) overlap.
    """
    steps = list(steps or [])
    angs = tilts(len(beats), seed) if tilt else [0.0] * len(beats)
    em = float(font_px)
    blocks: list[Block] = []
    cy = y
    left = x
    for i, text in enumerate(beats):
        single = len(text.split()) == 1 and len(text) <= 6
        px = int(round(em * 1.6)) if single else font_px
        f = ImageFont.truetype(font, px)
        lines = [text] if single else _wrap(text, f, f.getlength("M") * 0.62 * chars)
        asc, desc = f.getmetrics()
        tw = max(f.getlength(ln) for ln in lines)
        th = px * line_h * (len(lines) - 1) + asc + desc
        if single:
            side = max(tw, th) + 1.0 * em
            w, h, r = side, side * 0.95, side * 0.45
        else:
            w, h, r = tw + 0.9 * em, th + 1.1 * em, 1.0 * em
        if blocks:
            a = blocks[-1].box
            # A turned block's corner reaches past its box by sin(angle) × half its other side;
            # the gap grows by that much on both sides, or the neck between two tilted blocks
            # shrank to nothing (seen: the 3rd and 4th blocks of the reference text, side by
            # side, all but touching).
            s0, s1 = abs(math.sin(math.radians(angs[i - 1]))), abs(math.sin(math.radians(angs[i])))
            if i - 1 < len(steps) and steps[i - 1] == "right":
                # Beside the last block, a neck's length away, top dropped a third of an em so
                # the pair does not read as a table row.
                gap = 1.0 * em + s0 * (a[3] - a[1]) / 2 + s1 * h / 2
                left, cy = a[2] + gap, a[1] + 0.35 * em
            else:
                pw = a[2] - a[0]
                step = 0.2 * min(pw, w)
                left = a[0] + (-step if i % 3 == 2 else step)
                cy = a[3] + 1.0 * em + s0 * pw / 4 + s1 * w / 4
        blocks.append(Block([left, cy, left + w, cy + h], lines, radius=r,
                            font_px=px if single else 0))
    necks = []
    for i, (a, b) in enumerate(zip(blocks, blocks[1:])):
        ax = 1 if i < len(steps) and steps[i] == "right" else 0   # 0: x-overlap, 1: y-overlap
        lo = max(a.box[ax] + a.radius, b.box[ax] + b.radius)
        hi = min(a.box[ax + 2] - a.radius, b.box[ax + 2] - b.radius)
        if hi < lo:      # no straight overlap: take the middle of the plain overlap
            lo, hi = max(a.box[ax], b.box[ax]), min(a.box[ax + 2], b.box[ax + 2])
        necks.append(("h" if ax else "v", (lo + hi) / 2, 0.5 * em))
    for i, (b, a) in enumerate(zip(blocks, angs)):
        # A near-round opener turned reads as nothing but a wobble; it keeps a third.
        b.angle = a / 3 if b.font_px else a
        if lean_em and not b.font_px:
            # Measured off the reference (scripts/eval_train.py shape case): its edges lean
            # 0.5-4 deg on top and sides and up to 6.5 deg at the bottom, corners moving up to
            # ~0.45 em. 0.5 em matched that and still read as too crooked (judged by eye,
    # 2026-12-03); 0.25 em, with the extra in-between points, reads as drawn rather than bent.
    # Capped at 12% of the block's short side so a small block is not skewed
            # into a lozenge.
            amp = min(lean_em * em, 0.12 * min(b.box[2] - b.box[0], b.box[3] - b.box[1]))
            b.corners = lean(b.box, i, seed, amp)
    return Train(blocks=blocks, necks=necks, font=font, font_px=font_px, line_h=line_h,
                 stroke=max(2.0, em * 0.15), fillet=em * 0.3, seed=seed)


def shift(t: Train, dx: float, dy: float) -> Train:
    """The same train moved; tail moved too."""
    for b in t.blocks:
        b.box = [b.box[0] + dx, b.box[1] + dy, b.box[2] + dx, b.box[3] + dy]
        if b.corners:
            b.corners = [(c[0] + dx, c[1] + dy, *c[2:]) for c in b.corners]
    t.necks = [(o, p + (dx if o == "v" else dy), w) for o, p, w in map(neck, t.necks)]
    if t.tail:
        t.tail = tuple((px + dx, py + dy) for px, py in t.tail)
    return t


def bounds(t: Train) -> list[float]:
    bs = [b.box for b in t.blocks]
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs),
            max(b[3] for b in bs)]


def aim_tail(t: Train, target: tuple[float, float], reach: float, longest: float | None = None,
             gap: float = 0.0) -> None:
    """One tail, on the first block, leaving its edge toward the speaker.

    The first block, not the nearest: the train is read from its first block, and a tail on the
    third made the speech read as starting in the middle (tried on a real page — it looked like
    the girl began at "That was two glasses ago"). The reference's tail is short (≈1 em) and
    thin; it points at the speaker rather than reaching them. `reach` caps its length.
    """
    b = t.blocks[0]
    x0, y0, x1, y1 = b.box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    vx, vy = target[0] - cx, target[1] - cy
    n = max(1e-6, math.hypot(vx, vy))
    ux, uy = vx / n, vy / n
    # Exit point on the block's inscribed ellipse, pulled in a little so the base sits inside
    # the fill and the union closes. Not the rectangle's edge: toward a corner of a near-round
    # block that point is outside the shape, and the tail came out floating beside "Hey,".
    a_, b_ = (x1 - x0) / 2, (y1 - y0) / 2
    s = 1.0 / math.sqrt((ux / a_) ** 2 + (uy / b_) ** 2)
    ex, ey = cx + ux * s * 0.85, cy + uy * s * 0.85
    half = t.font_px * 0.45
    # Reach is measured past the block's bounding box, not from the base: toward a corner the
    # base sits far inside the shape, and a reach counted from there left a 10px nub.
    s_box = min(a_ / max(1e-6, abs(ux)), b_ / max(1e-6, abs(uy)))
    if longest is not None:
        # A speaker further off than the reference's: a 1-em nub pointed at someone half a panel
        # away and read as no tail at all (service, 2026-12-03). Run toward the mouth, stopping
        # `gap` short of it, never shorter than `reach` nor longer than `longest`.
        reach = min(longest, max(reach, n - s_box - gap))
    tip = (cx + ux * (s_box + reach), cy + uy * (s_box + reach))
    t.tail = (tip, (ex - uy * half, ey + ux * half), (ex + uy * half, ey - ux * half))
