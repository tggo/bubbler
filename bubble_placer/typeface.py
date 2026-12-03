"""Pick the lettering face by measuring it, not by taste.

Comic Sans on every page is the same failure as a white ellipse on every page: it is one house
style presented as a universal. But a font cannot be read off a page by name — there is no
metadata in ink — so what is compared is *behaviour*: the handful of shape statistics that
separate a comic-lettering face from a grotesque from a script.

The whole method is one rule: **the reference and the candidates are measured by the same
function.** Statistics taken from photographed lettering and statistics taken from a font's own
metrics are not comparable, however similar the names — so candidates are rendered to pixels
first and go through the identical pipeline. That is also what makes the result checkable: run
the matcher on a page lettered in a font you know, and it should name that font.

What is measured, all normalised by cap height so size drops out:

    case        all-caps or mixed. Comic lettering is overwhelmingly caps; a page in mixed case
                is telling you something about its register
    weight      stroke thickness / cap height — the single strongest discriminator
    width       glyph width / cap height, i.e. condensed vs extended
    slant       degrees off vertical
    roundness   how much stroke thickness varies within a glyph; a monoline hand is flat, a
                broad-nib or brush face is not

Deliberately not measured: serifs. Detecting them reliably at lettering sizes needs more
resolution than a balloon usually gives, and a wrong serif verdict is worse than none — comic
lettering is nearly always sans, so the prior does more work than a shaky measurement would.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# A small catalogue, tagged by what it is for rather than by name. Paths are checked at use time;
# missing ones are skipped, so this list is a wish, not a requirement.
def _catalogue() -> list[str]:
    """System faces plus whatever scripts/fetch_fonts.py has pulled from Google Fonts."""
    out = list(_SYSTEM)
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")
    if os.path.isdir(d):
        out += sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".ttf"))
    return [p for p in out if os.path.exists(p)]


_COVER: dict[tuple[str, str], bool] = {}


def can_set(path: str, text: str) -> bool:
    """Does this face have ink for every character in `text`?

    PIL draws a missing glyph as nothing at all — no exception, no tofu box — so a Ukrainian line
    in a Latin-only face comes out as a balloon of gaps that reads as a broken layout rather than
    a missing font. Two thirds of the display faces on Google Fonts are Latin-only, so this is
    the common case, not the corner one.
    """
    chars = "".join(sorted(set(c for c in text if not c.isspace())))
    key = (path, chars)
    if key in _COVER:
        return _COVER[key]
    # The font's own character map is the authority. Asking whether the rendered glyph has ink
    # looked more direct and is wrong: an unmapped codepoint falls back to .notdef, and in most
    # display faces .notdef is a drawn rectangle — ink, and plenty of it. That test passed
    # Bangers, Comic Neue, Anton and five more as Ukrainian-capable, and a specimen sheet showed
    # twenty rows of tofu. Here the indirect measurement beats the direct one.
    ok = True
    try:
        from fontTools.ttLib import TTFont
        tt = TTFont(path, fontNumber=0, lazy=True)
        cmap = tt.getBestCmap()
        ok = all(ord(ch) in cmap for ch in chars)
        tt.close()
    except Exception:
        # No fontTools: compare against a codepoint nothing maps, so tofu matches tofu.
        try:
            f = ImageFont.truetype(path, 48)
            tofu = f.getmask("\uE000").tobytes()
            ok = all(f.getmask(ch).tobytes() != tofu for ch in chars)
        except Exception:
            ok = False
    _COVER[key] = ok
    return ok


_SYSTEM = [
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/Chalkduster.ttf",
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Futura.ttc",
    "/System/Library/Fonts/Supplemental/GillSans.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Copperplate.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]
CATALOGUE = _SYSTEM      # kept for callers; match_font() uses _catalogue() when given nothing

SAMPLE_CAPS = "HAMBURGEFONTIV KLMNOPQ"
SAMPLE_MIXED = "Hamburgefontiv klmnopq"


@dataclass
class TypeProfile:
    weight: float = 0.0        # stroke thickness / cap height
    width: float = 0.0         # glyph width / cap height
    slant: float = 0.0         # degrees off vertical
    roundness: float = 0.0     # stroke-thickness variation within glyphs
    caps: float = 1.0          # 1.0 all-caps, 0.0 clearly mixed case
    cap_px: float = 0.0        # cap height in pixels, so candidates can be rendered to match
    n: int = 0                 # glyphs measured

    def as_dict(self) -> dict:
        return asdict(self)


def _components(binary: np.ndarray, min_px: int = 12) -> list[np.ndarray]:
    """Glyph-sized blobs. Punctuation and speckle are dropped by area and by height."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    out = []
    hs = [stats[i, cv2.CC_STAT_HEIGHT] for i in range(1, n)
          if stats[i, cv2.CC_STAT_AREA] >= min_px]
    if not hs:
        return out
    tall = np.percentile(hs, 75)
    for i in range(1, n):
        x, y, w, h, a = (stats[i, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                               cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT,
                                               cv2.CC_STAT_AREA))
        if a < min_px or h < 0.35 * tall or w < 2:
            continue          # commas, dots, and the odd fragment
        out.append((lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255)
    return out


def profile_binary(binary: np.ndarray) -> TypeProfile:
    """Measure glyph shape from a binary image of lettering. The one function both sides use."""
    comps = _components(binary)
    if len(comps) < 4:
        return TypeProfile()

    heights = np.array([c.shape[0] for c in comps], float)
    cap = float(np.percentile(heights, 85))          # cap height, robust to a stray tall glyph
    if cap < 6:
        return TypeProfile()

    weights, widths, slants, rounds = [], [], [], []
    for c in comps:
        dt = cv2.distanceTransform(c, cv2.DIST_L2, 3)
        core = dt[dt > 0.6]                           # skeleton-ish: ignore the anti-aliased rim
        if core.size < 4:
            continue
        weights.append(2 * float(np.median(core)) / cap)
        widths.append(c.shape[1] / cap)
        rounds.append(float(np.std(core)) / max(1e-6, float(np.mean(core))))
        pts = cv2.findNonZero(c)
        if pts is not None and len(pts) >= 5:
            (_, _), (w_, h_), ang = cv2.minAreaRect(pts)
            if h_ > 1e-6 and w_ > 1e-6:
                a = ang if h_ >= w_ else ang + 90.0
                slants.append(((a + 45) % 90) - 45)

    # All-caps shows one height cluster; mixed case shows two, x-height near 0.7 of cap.
    short = float(np.mean(heights < 0.82 * cap))
    caps = 1.0 - min(1.0, short / 0.35)

    return TypeProfile(
        cap_px=cap,
        weight=float(np.median(weights)) if weights else 0.0,
        width=float(np.median(widths)) if widths else 0.0,
        slant=float(np.median(slants)) if slants else 0.0,
        roundness=float(np.median(rounds)) if rounds else 0.0,
        caps=float(max(0.0, min(1.0, caps))),
        n=len(comps))


def profile_font(path: str, px: int = 96, mixed: bool = False) -> TypeProfile | None:
    """Render a font to pixels and measure it exactly as a page is measured.

    Rendered at the reference's own cap height, not at a fixed size. Stroke thickness read off a
    distance transform is not scale-free — anti-aliasing makes a thin stroke measure relatively
    heavier the smaller it is drawn — so a font compared against itself at a different size does
    not score zero. Which is how this was found: the self-test, where a face is asked to name
    itself, put Comic Sans second behind Gill Sans.
    """
    if not os.path.exists(path):
        return None
    try:
        f = ImageFont.truetype(path, px)
    except Exception:
        return None
    text = SAMPLE_MIXED if mixed else SAMPLE_CAPS
    im = Image.new("L", (px * len(text), int(px * 2.2)), 0)
    ImageDraw.Draw(im).text((px // 2, px // 2), text, font=f, fill=255)
    a = np.array(im)
    return profile_binary((a > 96).astype(np.uint8) * 255)


def text_binary(img: np.ndarray, mask: np.ndarray, fill: tuple[int, int, int]) -> np.ndarray:
    """The lettering inside one balloon: pixels far in luminance from the balloon's own fill.

    Thresholding on darkness alone would find nothing in a balloon lettered pale-on-dark, which
    is exactly the case this project ran into first.
    """
    m = cv2.erode((mask > 0).astype(np.uint8) * 255,
                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    if not m.sum():
        return np.zeros(img.shape[:2], np.uint8)
    lum = (img @ np.array([0.114, 0.587, 0.299])).astype(np.float32)
    fl = float(np.dot(fill, (0.114, 0.587, 0.299)))
    out = ((np.abs(lum - fl) > 70) & (m > 0)).astype(np.uint8) * 255
    return out


# Chosen by measurement, not by intuition: 144 renders of 12 faces at 3 sizes and 4 texts, scored
# on whether a face names itself. weight+width gives top-1 0.63 / top-3 0.89. Adding roundness
# *drops* top-1 to 0.56 — it varies more with which letters happen to be in a line than with the
# face, so on a page whose text we do not choose it is noise. Slant and caps carry nothing here
# because every sample was upright and capitalised; caps is used as a rendering choice instead,
# so candidates are sampled in the same case as the reference.
_FEATS = ("weight", "width")
# Spread of each feature across the catalogue, used to normalise before comparing. Weight and
# width vary a lot between faces; slant barely, unless a face is an italic.
_SCALE = {"weight": 0.06, "width": 0.30, "slant": 8.0, "roundness": 0.15, "caps": 0.5}


def distance(a: TypeProfile, b: TypeProfile) -> float:
    return math.sqrt(sum(((getattr(a, k) - getattr(b, k)) / _SCALE[k]) ** 2 for k in _FEATS))


def match_font(ref: TypeProfile, catalogue: list[str] | None = None,
               must_set: str = "") -> list[tuple[str, float]]:
    """Catalogue faces ranked by how closely they behave like the reference lettering.

    Read it as a shortlist, not a verdict. Over 12 system faces the top choice is right 63% of
    the time and the right face is in the top three 89%. Growing the catalogue to 42 with Google
    Fonts moves that to 50% / 94% — more faces means more near-identical neighbours competing for
    first place, and a better chance the right one is somewhere in the shortlist. Both numbers
    say the same thing: trust the ranking, not the winner. A page lettered in a face outside the
    catalogue has no right answer at all, only a nearest neighbour, and nothing here will say so.
    """
    out = []
    # Render candidates at the reference's own cap height so the comparison is like for like.
    px = int(max(24, min(220, ref.cap_px * 1.35))) if ref.cap_px else 96
    pool = catalogue or _catalogue()
    if must_set:
        pool = [p for p in pool if can_set(p, must_set)] or pool
    for p in pool:
        pr = profile_font(p, px=px, mixed=ref.caps < 0.5)
        if pr and pr.n >= 4:
            out.append((p, distance(ref, pr), pr))
    out.sort(key=lambda t: t[1])
    return [(p, d) for p, d, _ in out]
