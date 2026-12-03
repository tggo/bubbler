"""Draw the thing. Two jobs: a real speech bubble (the product) and a debug overlay (the review)."""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import Box, Placement, Sample

# House lettering faces, tried in order; _font() skips any that cannot set the text. Comic Sans MS
# regular was the default, and beside a balloon an image model letters itself (bold, condensed,
# brush-slanted) its thin stroke read as typed rather than lettered. Kalam Bold is the nearest
# free face on a specimen sheet against those references but is Latin-only (Devanagari + Latin),
# so Ukrainian falls through to Balsamiq Sans Bold Italic. Both OFL, both in the repo.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_CANDIDATES = [
    # Latin-only. Chosen by eye on a real page (2026-12-03) after matching a hand-lettered
    # balloon train; Cyrillic falls through to Balsamiq below exactly as it did past Kalam.
    os.path.join(_HERE, "assets", "fonts", "GloriaHallelujah.ttf"),
    os.path.join(_HERE, "assets", "fonts", "Kalam-Bold.ttf"),
    os.path.join(_HERE, "assets", "fonts", "italic", "BalsamiqSans.ttf"),
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_bubble(img_bgr: np.ndarray, box: Box, text: str = "",
                tail: tuple[float, float] | None = None) -> np.ndarray:
    """Composite an ellipse bubble with a triangular tail and centred, wrapped text."""
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGB")
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    if tail is not None:
        # Tail as a triangle from the bubble edge to the tip. The base straddles the point on the
        # ellipse nearest the tip, which keeps the join clean at any angle.
        vx, vy = tail[0] - cx, tail[1] - cy
        n = max(1e-6, (vx * vx + vy * vy) ** 0.5)
        ux, uy = vx / n, vy / n
        rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
        ex, ey = cx + ux * rx * 0.95, cy + uy * ry * 0.95
        half = max(6.0, min(rx, ry) * 0.35)
        px, py = -uy * half, ux * half
        d.polygon([(ex + px, ey + py), (ex - px, ey - py), tail], fill=(255, 255, 255),
                  outline=(0, 0, 0))

    d.ellipse([x0, y0, x1, y1], fill=(255, 255, 255), outline=(0, 0, 0),
              width=max(2, int((x1 - x0) / 90)))

    if text:
        size = max(9, int((y1 - y0) / 5))
        for _ in range(8):  # shrink until the wrapped block fits the ellipse's inner box
            f = _font(size)
            lines = _wrap(d, text, f, (x1 - x0) * 0.72)
            lh = (f.getbbox("Ag")[3] - f.getbbox("Ag")[1]) * 1.25
            if lh * len(lines) <= (y1 - y0) * 0.70 or size <= 9:
                break
            size = int(size * 0.85)
        ty = cy - lh * len(lines) / 2
        for ln in lines:
            d.text((cx - d.textlength(ln, font=f) / 2, ty), ln, font=f, fill=(0, 0, 0))
            ty += lh

    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def abstract(art: np.ndarray) -> np.ndarray:
    """A line-drawing stand-in for panels that must not be reproduced in a shared report.

    Placement quality is judged from composition — where the figures are, where the flat space
    is, whether the balloon lands on a face. An edge map preserves exactly that and discards the
    depiction, so an eval over a private corpus stays reviewable without republishing it.
    """
    g = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.bilateralFilter(g, 7, 60, 60), 40, 110)
    e = cv2.dilate(e, np.ones((2, 2), np.uint8))
    out = np.full_like(art, 248)
    out[e > 0] = (40, 40, 40)
    return out


def debug_overlay(art: np.ndarray, sample: Sample, pred: Placement | None) -> np.ndarray:
    """GT in green, prediction in magenta, characters in blue, speaker thicker, decoys dotted grey."""
    im = art.copy()

    def rect(b, color, t=2):
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, t)

    for d in sample.decoys:
        rect(d, (140, 140, 140), 1)
    for c in sample.characters:
        rect(c, (40, 160, 255), 1)          # BGR — orange
    for f in sample.faces:
        rect(f, (0, 120, 255), 2)           # BGR — deeper orange, real face boxes only
    if sample.speaker:
        rect(sample.speaker, (0, 200, 255), 3)  # BGR — amber, thicker
    for b in sample.other_gt_boxes:
        rect(b, (0, 170, 0), 1)
    rect(sample.gt_box, (0, 220, 0), 3)
    if sample.gt_tail:
        cv2.circle(im, (int(sample.gt_tail[0]), int(sample.gt_tail[1])), 6, (0, 220, 0), -1)
    if pred is not None:
        rect(pred.box, (220, 0, 220), 3)
        if pred.tail:
            cv2.circle(im, (int(pred.tail[0]), int(pred.tail[1])), 6, (220, 0, 220), -1)
    return im


def cost_heatmap(cost: np.ndarray, art: np.ndarray) -> np.ndarray:
    """The placer's cost surface blended over the art — the single most useful debugging view."""
    c = cost - cost.min()
    c = c / c.max() if c.max() > 0 else c
    hm = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(art, 0.45, hm, 0.55, 0)
