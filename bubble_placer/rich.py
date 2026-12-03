"""Emphasis inside a line: **bold**, _italic_, {red:colour}. Plain text renders as before.

A line used to be one string drawn with one `d.text` call. Now it is parsed into runs, each with
its own face and colour, and wrapping measures the runs — bold is wider than the base face, so a
line wrapped by plain-text width would push its emphasised word past the balloon.

Wrapping keeps the markup: a wrapped line is itself a markup string (`"I said **NO**"`), re-emitted
from the runs it covers, so every caller that stores `lines: list[str]` keeps working and a line
can be drawn later without knowing where it came from.

Faces: the fonts in assets/fonts are already the Bold cut, so **bold** is drawn heavier than that
synthetically — a stroke in the text's own colour, plus that much extra letter spacing so the
thickened letters don't run together. Italic uses a real italic file from assets/fonts/italic/
(same file name) when there is one and it has every glyph, otherwise the upright face is sheared.
"""
from __future__ import annotations

import os
import math
import re
from dataclasses import dataclass

from PIL import Image, ImageColor, ImageDraw, ImageFont

BOLD_FRAC = 0.035     # synthetic bold: stroke width as a fraction of the type size
SKEW = 0.21           # synthetic italic: horizontal shear (~12 degrees)
ITALIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "assets", "fonts", "italic")


@dataclass(frozen=True)
class Style:
    bold: bool = False
    italic: bool = False
    color: str | None = None      # as written in the markup ("red", "#c00"); None = the text ink


_COLOR = re.compile(r"\{(#?[A-Za-z0-9]+):")


def _color_ok(name: str) -> bool:
    try:
        ImageColor.getrgb(name)
        return True
    except ValueError:
        return False


def _close_brace(s: str, i: int) -> int:
    """Index of the '}' closing the '{' at i, counting nesting; -1 if none."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _parse(s: str, st: Style, out: list):
    buf, i = "", 0

    def flush():
        nonlocal buf
        if buf:
            out.append((buf, st))
            buf = ""

    while i < len(s):
        if s.startswith("**", i):
            j = s.find("**", i + 2)
            if j > i + 2:
                flush()
                _parse(s[i + 2:j], Style(True, st.italic, st.color), out)
                i = j + 2
                continue
        # _x_ only at word edges, so snake_case and "a_b" stay literal
        if s[i] == "_" and (i == 0 or not s[i - 1].isalnum()):
            j = i + 1
            while True:
                j = s.find("_", j)
                if j < 0 or j + 1 >= len(s) or not s[j + 1].isalnum():
                    break
                j += 1
            if j > i + 1:
                flush()
                _parse(s[i + 1:j], Style(st.bold, True, st.color), out)
                i = j + 1
                continue
        if s[i] == "{":
            m = _COLOR.match(s, i)
            j = _close_brace(s, i)
            if m and j > m.end() and _color_ok(m.group(1)):
                flush()
                _parse(s[m.end():j], Style(st.bold, st.italic, m.group(1)), out)
                i = j + 1
                continue
        buf += s[i]
        i += 1
    flush()


def parse(text: str) -> list[tuple[str, Style]]:
    """Runs of (text, style). Unmatched or unknown markup stays literal text."""
    out: list = []
    _parse(str(text), Style(), out)
    merged: list = []
    for t, st in out:                      # adjacent runs of one style are one run
        if merged and merged[-1][1] == st:
            merged[-1] = (merged[-1][0] + t, st)
        else:
            merged.append((t, st))
    return merged


def plain(text: str) -> str:
    """The text with markup removed — what a reader sees."""
    return "".join(t for t, _ in parse(text))


def emit(runs: list[tuple[str, Style]]) -> str:
    """Runs back to markup (inverse of parse for anything parse produced)."""
    out = ""
    for t, st in runs:
        if st.bold:
            t = f"**{t}**"
        if st.italic:
            t = f"_{t}_"
        if st.color:
            t = f"{{{st.color}:{t}}}"
        out += t
    return out


def slice_runs(runs: list[tuple[str, Style]], a: int, b: int) -> list[tuple[str, Style]]:
    """The runs covering plain-text characters [a, b)."""
    out, pos = [], 0
    for t, st in runs:
        lo, hi = max(a, pos), min(b, pos + len(t))
        if lo < hi:
            out.append((t[lo - pos:hi - pos], st))
        pos += len(t)
    return out


class Face:
    """One base font at one size, plus what it takes to draw styled runs in it."""

    def __init__(self, font: ImageFont.FreeTypeFont):
        self.base = font
        self.size = getattr(font, "size", 16)
        self.bold_px = max(1, round(self.size * BOLD_FRAC))
        self.ascent, self.descent = font.getmetrics()
        self._italic = None
        path = getattr(font, "path", None)
        if path:
            ip = os.path.join(ITALIC_DIR, os.path.basename(str(path)))
            if os.path.exists(ip):
                try:
                    self._italic = ImageFont.truetype(ip, self.size)
                    from fontTools.ttLib import TTFont
                    self._italic_cmap = set(TTFont(ip, lazy=True).getBestCmap())
                except Exception:
                    self._italic = None

    def _font(self, st: Style, text: str) -> tuple[ImageFont.FreeTypeFont, bool]:
        """(font, shear?) for a run."""
        if st.italic:
            if self._italic is not None and all(ord(c) in self._italic_cmap for c in text if not c.isspace()):
                return self._italic, False
            return self.base, True
        return self.base, False

    def run_width(self, text: str, st: Style) -> float:
        f, _ = self._font(st, text)
        w = f.getlength(text)
        if st.bold:
            w += self.bold_px * len(text)
        return w

    def width(self, markup: str) -> float:
        return sum(self.run_width(t, st) for t, st in parse(markup))

    def span_width(self, runs, a: int, b: int) -> float:
        return sum(self.run_width(t, st) for t, st in slice_runs(runs, a, b))

    def draw(self, img: Image.Image, x: float, baseline: float, markup: str, fill,
             halo: int = 0, halo_fill=(255, 255, 255, 255)):
        """Draw a markup line starting at x, on baseline. `halo` > 0 draws a paper-coloured
        outline of that width under every run first (bubble-less 'free' text)."""
        runs = parse(markup)
        passes = ([(halo, halo_fill, True)] if halo else []) + [(0, fill, False)]
        for extra, colour, is_halo in passes:
            cx = x
            for t, st in runs:
                ink = colour if is_halo or not st.color else ImageColor.getrgb(st.color)
                self._run(img, cx, baseline, t, st, ink, extra)
                cx += self.run_width(t, st)

    def _run(self, img, x, baseline, text, st, colour, extra):
        f, shear = self._font(st, text)
        stroke = extra + (self.bold_px if st.bold else 0)
        pad = stroke + 2
        h = self.ascent + self.descent + 2 * pad
        w = int(self.run_width(text, st) + 2 * pad + (SKEW * h if shear else 0)) + 2
        by = pad + self.ascent
        # Drawn at K x and filtered down. FreeType at 1x hints glyphs onto the pixel grid and
        # anti-aliases with a single coverage sample; beside generated art, whose every contour
        # has a soft 1-2px transition, those edges read as jagged. Same remedy as the body.
        K = 4
        fk = f.font_variant(size=f.size * K)
        fx = (x - pad) - int(math.floor(x - pad))          # keep the sub-pixel start, too
        mask = Image.new("L", (w * K, h * K), 0)
        md = ImageDraw.Draw(mask)
        if st.bold:   # letter by letter, each moved over by the stroke it gained
            for k, ch in enumerate(text):
                md.text(((pad + fx + f.getlength(text[:k]) + k * self.bold_px) * K, by * K), ch,
                        font=fk, fill=255, anchor="ls", stroke_width=stroke * K, stroke_fill=255)
        else:
            md.text(((pad + fx) * K, by * K), text, font=fk, fill=255, anchor="ls",
                    stroke_width=stroke * K, stroke_fill=255)
        if shear:     # lean the top right, pivoting on the baseline
            mask = mask.transform(mask.size, Image.AFFINE, (1, SKEW, -SKEW * by * K, 0, 1, 0),
                                  resample=Image.BICUBIC)
        mask = mask.resize((w, h), Image.LANCZOS)
        ox, oy = int(math.floor(x - pad)), int(round(baseline - by))
        rgb = colour[:3] if len(colour) >= 3 else colour
        if img.mode == "RGBA":
            alpha = tuple(colour)[3] if len(colour) == 4 else 255
            tile = Image.new("RGBA", mask.size, tuple(rgb) + (0,))
            tile.putalpha(mask.point(lambda v: v * alpha // 255))
            img.alpha_composite(tile, (ox, oy)) if ox >= 0 and oy >= 0 else img.paste(tile, (ox, oy), tile)
        else:
            img.paste(tuple(rgb), (ox, oy, ox + mask.width, oy + mask.height), mask)


# ---------------------------------------------------------------------------------- wrapping

def words(markup: str) -> tuple[list, str, list[tuple[int, int]]]:
    """(runs, plain text, [(start, end) of each space-separated word in the plain text])."""
    runs = parse(markup)
    p = "".join(t for t, _ in runs)
    return runs, p, [m.span() for m in re.finditer(r"[^ \n]+", p)]


_FACES: dict = {}


def face(font: ImageFont.FreeTypeFont) -> Face:
    """The Face for a loaded font, built once (it opens the italic file and reads its cmap)."""
    key = (getattr(font, "path", None), getattr(font, "size", None), id(font))
    if key not in _FACES:
        if len(_FACES) > 256:
            _FACES.clear()
        _FACES[key] = Face(font)
    return _FACES[key]
