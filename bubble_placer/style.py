"""What a balloon looks like on *this* comic, measured off a reference page.

Until now every balloon was drawn the same way: white fill, near-black outline, smooth ellipse,
kept inside its panel. That is one house style among many, and on a page that does not share it
the lettering reads as pasted on. The Ghost-gf page is the plain case — the human's balloons are
white with a heavy black outline, the ghost's are dark slate with pale type and a soft glow, the
outlines wobble rather than run true, and one balloon crosses the panel border.

So style is measured, not assumed. Given a page that already has balloons and their masks, this
reads back the handful of properties that decide whether a drawn balloon belongs:

    fill, ink        the two colours, taken from inside the mask and from its rim
    stroke           outline weight, in pixels and relative to balloon width
    wobble           how far the outline departs from the fitted ellipse, in units of its radius
    text_ink         the lettering colour, the darkest (or lightest) cluster inside the fill
    breakout         does any balloon cross its panel border

Two of these come with a warning already paid for elsewhere in this project. Segmentation
smooths the outline — 77 of 79 balloons classified as `round`, a spiky shout balloon among them —
so `wobble` measured off a mask understates the real thing and must be read off the *image* rim.
And a page can hold more than one style: measuring the mean across all balloons on this page
would blend the ghost's dark bubble with the human's white one and produce a grey that belongs
to neither. Styles are clustered, and the caller picks per speaker.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class BalloonStyle:
    fill: tuple[int, int, int] = (255, 255, 255)      # BGR
    ink: tuple[int, int, int] = (20, 20, 20)
    text_ink: tuple[int, int, int] = (15, 15, 15)
    stroke_frac: float = 1 / 70                       # of balloon width
    wobble: float = 0.0                               # outline deviation / mean radius
    glow: tuple[int, int, int] | None = None          # halo colour, if the balloon has one
    brush: float = 0.0                                # ink-line pressure swing: 0 even, ~0.4 brush
    tail_curve: float = 0.30                          # how far the tail's flanks bow
    font: str = ""                                    # lettering face; empty = house default
    breakout: bool = False                            # may cross the panel border
    n: int = 0                                        # balloons this was measured from

    def as_dict(self) -> dict:
        return asdict(self)


def _rim(mask: np.ndarray, px: int) -> np.ndarray:
    """The band just inside the mask edge — where the outline lives."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.subtract(mask, cv2.erode(mask, k))


def _dominant(pixels: np.ndarray) -> tuple[int, int, int]:
    """A representative colour: the median, which survives the odd letterform or highlight."""
    if pixels.size == 0:
        return (255, 255, 255)
    return tuple(int(v) for v in np.median(pixels.reshape(-1, 3), axis=0))


def measure_one(img: np.ndarray, mask: np.ndarray) -> dict | None:
    """Read one balloon's style off the page. `mask` is uint8 0/255, same size as `img`."""
    m = (mask > 0).astype(np.uint8) * 255
    area = int(m.sum() // 255)
    if area < 400:
        return None
    x, y, w, h = cv2.boundingRect(m)
    if w < 12 or h < 12:
        return None

    # Outline weight from the rim's own darkness profile: walk inward from the edge and find
    # where the colour stops matching the rim and starts matching the interior.
    core = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fill = _dominant(img[core > 0]) if core.sum() else _dominant(img[m > 0])
    edge = _rim(m, 2)
    ink = _dominant(img[edge > 0]) if edge.sum() else (20, 20, 20)

    stroke = 1
    for px in range(1, max(2, int(0.06 * min(w, h)))):
        band = cv2.subtract(_rim(m, px + 1), _rim(m, px))
        if not band.sum():
            break
        c = _dominant(img[band > 0])
        # Still ink while the band is closer to the rim colour than to the interior.
        if sum((a - b) ** 2 for a, b in zip(c, ink)) > sum((a - b) ** 2 for a, b in zip(c, fill)):
            break
        stroke = px + 1
    # …and outward. A segmentation mask often ends partway through the outline, so walking only
    # inward measured the reference "Yamete!" balloon at 1px where the pixels show 4-5: the outer
    # half of the stroke lies outside the mask. Comparing against the fill does not say where it
    # ends — against a dark curtain the background is "nearer the ink than the fill" too, and that
    # read 13px. The stroke ends where brightness is halfway from the stroke's core to the
    # background beyond it.
    lum = lambda c: 0.299 * c[2] + 0.587 * c[1] + 0.114 * c[0]
    prof = []
    for px in range(1, max(4, int(0.06 * min(w, h)))):
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        k0 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px - 1, 2 * px - 1))
        band = cv2.subtract(cv2.dilate(m, k1), cv2.dilate(m, k0))
        if not band.sum():
            break
        prof.append(lum(_dominant(img[band > 0])))
    if len(prof) >= 4:
        # The stroke's core is whichever early reading is nearest the ink — the darkest one for
        # black ink, the brightest for the ghost's pale outline on navy.
        li = lum(ink)
        dark = min(prof[:len(prof) // 2 + 1], key=lambda v: abs(v - li))
        far = float(np.median(prof[-3:]))
        cut = (dark + far) / 2
        for v in prof:
            if (v > cut) if far > dark else (v < cut):
                break
            stroke += 1

    # Wobble: the outline's radius against the ellipse fitted to it — measured on the *body*,
    # with the tail opened away. Fitting to the whole mask counts the tail spike as deviation and
    # reports 1.24, i.e. a wobble larger than the balloon's own radius. Same failure as any
    # recall figure quoted without its false positives: the number was real, it just was not
    # measuring wobble.
    from .shape import analyse
    body = analyse(m).body
    cnt, _ = cv2.findContours(body if body is not None and body.sum() else m,
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    wobble = 0.0
    if cnt:
        c = max(cnt, key=cv2.contourArea)
        if len(c) >= 5:
            (ex, ey), (ea, eb), ang = cv2.fitEllipse(c)
            # Keep each semi-axis paired with its own direction. Sorting them into major/minor
            # and rotating by `ang` breaks that pairing whenever the fit comes back rotated near
            # 90 degrees — which it does for any balloon wider than it is tall — and the radial
            # error then reads 1.26 for an outline the eye sees as a clean ellipse.
            a, b = ea / 2, eb / 2
            t = math.radians(ang)
            devs = []
            for pt in c[::3, 0, :]:
                dx, dy = float(pt[0]) - ex, float(pt[1]) - ey
                u = dx * math.cos(t) + dy * math.sin(t)
                v = -dx * math.sin(t) + dy * math.cos(t)
                r = math.hypot(u, v)
                th = math.atan2(v / max(1e-6, b), u / max(1e-6, a))
                rr = math.hypot(a * math.cos(th), b * math.sin(th))
                devs.append(abs(r - rr) / max(1e-6, rr))
            if devs:
                wobble = float(np.percentile(devs, 80))

    # Lettering colour: inside the fill, the pixels furthest from it in luminance.
    inside = img[core > 0] if core.sum() else img[m > 0]
    text_ink = fill
    if inside.size:
        lum = inside.reshape(-1, 3) @ np.array([0.114, 0.587, 0.299])
        fl = sum(f * c for f, c in zip(fill, (0.114, 0.587, 0.299)))
        far = inside.reshape(-1, 3)[np.abs(lum - fl) > 60]
        if len(far) > 0.02 * len(inside.reshape(-1, 3)):
            text_ink = _dominant(far)

    # Glow: a halo just outside the outline that is neither ink nor background-dark.
    out = cv2.subtract(cv2.dilate(m, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * stroke + 9, 2 * stroke + 9))), cv2.dilate(m, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * stroke + 1, 2 * stroke + 1))))
    glow = _dominant(img[out > 0]) if out.sum() else None

    return {"fill": fill, "ink": ink, "text_ink": text_ink, "stroke": stroke,
            "stroke_frac": stroke / max(1.0, w), "wobble": wobble, "glow": glow,
            "box": [float(x), float(y), float(x + w), float(y + h)], "area": float(area)}


def _dist(a: tuple, b: tuple) -> float:
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def cluster(readings: list[dict], tol: float = 60.0) -> list[BalloonStyle]:
    """Group balloons that share a look. A page can letter two characters differently.

    Averaging instead would blend a dark bubble with a white one into a grey that belongs to
    neither — the same mistake as a single corpus-wide metric over corpora whose conventions
    differ, which this project has already paid for once.
    """
    groups: list[list[dict]] = []
    for r in readings:
        for g in groups:
            if _dist(r["fill"], g[0]["fill"]) < tol and _dist(r["ink"], g[0]["ink"]) < tol:
                g.append(r)
                break
        else:
            groups.append([r])

    out = []
    for g in sorted(groups, key=len, reverse=True):
        out.append(BalloonStyle(
            fill=_dominant(np.array([x["fill"] for x in g], np.uint8)),
            ink=_dominant(np.array([x["ink"] for x in g], np.uint8)),
            text_ink=_dominant(np.array([x["text_ink"] for x in g], np.uint8)),
            stroke_frac=float(np.median([x["stroke_frac"] for x in g])),
            wobble=float(np.median([x["wobble"] for x in g])),
            glow=None,
            n=len(g)))
    return out


def measure_page(img: np.ndarray, masks: list[np.ndarray],
                 panels: list | None = None) -> tuple[list[BalloonStyle], list[dict]]:
    """Every balloon on a reference page, clustered into the styles actually in use."""
    readings = [r for r in (measure_one(img, m) for m in masks) if r]
    for r, m in zip(readings, masks):
        r["mask"] = m
    styles = cluster(readings)

    # Lettering face, from the glyphs inside the balloons of each cluster. Ranked, not decided:
    # the matcher is right first 63% of the time and within three 89%, so the shortlist is kept
    # in `font_choices` and only the leader is used.
    try:
        from .typeface import match_font, profile_binary, text_binary
        for st in styles:
            bins = [text_binary(img, r["mask"], r["fill"]) for r in readings
                    if _dist(r["fill"], st.fill) < 60.0]
            votes: dict[str, float] = {}
            for b in bins:
                pr = profile_binary(b)
                if pr.n >= 4:
                    for rank, (path, d) in enumerate(match_font(pr)[:3]):
                        votes[path] = votes.get(path, 0.0) + (3 - rank)
            if votes:
                st.font = max(votes, key=votes.get)
    except Exception:
        pass
    if panels and readings:
        # Breakout is a property of the page, not of one balloon: if any balloon crosses a panel
        # border here, the convention allows it and the placer should stop paying to avoid it.
        broke = False
        for r in readings:
            b = r["box"]
            for p in panels:
                inside_x = b[0] >= p[0] - 2 and b[2] <= p[2] + 2
                inside_y = b[1] >= p[1] - 2 and b[3] <= p[3] + 2
                overlaps = not (b[2] < p[0] or b[0] > p[2] or b[3] < p[1] or b[1] > p[3])
                if overlaps and not (inside_x and inside_y):
                    broke = True
        for s in styles:
            s.breakout = broke
    return styles, readings
