"""Heuristic placer v0 — the baseline every learned model has to beat.

Method: build a per-pixel *cost of covering this pixel*, then find the cheapest axis-aligned
window of the required size. The window search is exact and O(HW) via a summed-area table, so
there is no sampling noise to argue with.

Cost terms, in rough order of importance:

  faces/characters   covering a character is the cardinal sin of lettering
  art business       local edge density — a bubble belongs on flat sky, not on hatching
  already placed     sibling bubbles in this panel must not be overlapped
  top prior          Western and Japanese comics both letter high; readers enter the panel there
  speaker distance   the bubble should sit near whoever is talking, above them where possible
  border pull        bubbles touch the panel edge far more often than they float in the middle

Everything is normalised to 0..1 before weighting, so the weights below are comparable and
tunable in one place.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..schema import Placement, Sample, center
from .base import bubble_size, tail_for

W_CHAR = 1.00
W_FACE = 1.60      # extra on top of W_CHAR for the head region
W_EDGE = 0.55
W_SIBLING = 2.50   # hard-ish: overlapping another bubble is unreadable
W_TOP = 0.30
W_SPEAKER = 0.45
W_BORDER = 0.20
W_ORDER = 0.45   # reading tempo: positions the eye would reach before the previous line


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def _edge_energy(art: np.ndarray) -> np.ndarray:
    """Blurred gradient magnitude = "how much drawing is here". Cheap stand-in for saliency."""
    g = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    k = max(9, (min(art.shape[:2]) // 20) | 1)
    return _norm(cv2.GaussianBlur(mag, (k, k), 0))


def _fill(cost: np.ndarray, box, value: float) -> None:
    h, w = cost.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        cost[y0:y1, x0:x1] += value


def build_cost(sample: Sample, art: np.ndarray, rtl: bool = False) -> np.ndarray:
    h, w = art.shape[:2]
    cost = np.zeros((h, w), np.float32)

    cost += W_EDGE * _edge_energy(art)

    for c in sample.characters:
        _fill(cost, c, W_CHAR)
    for f in sample.head_boxes():
        _fill(cost, f, W_FACE)

    for b in sample.other_gt_boxes:
        _fill(cost, [b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4], W_SIBLING)

    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    cost += W_TOP * ys                       # cheaper up top

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    # U-shaped in x and y: pull toward the panel border rather than the dead centre
    cost += W_BORDER * (1.0 - (np.abs(xs - 0.5) * 2) ** 2) * (1.0 - (np.abs(ys - 0.5) * 2) ** 2)

    if sample.speaker:
        sx, sy = center(sample.speaker)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - sx) / w) ** 2 + ((yy - sy) / h) ** 2)
        cost += W_SPEAKER * _norm(d)

    # Reading tempo. The 2013 optimisation formulation pairs the intra-panel cost with an
    # inter-panel one that builds tempo; without it every balloon is placed as if it were the
    # only one, and a panel can come out with line 2 sitting where the eye lands first.
    # The line's position in the script is an input, not the answer — a letterer knows the order
    # before choosing any position.
    if sample.prev_box is not None:
        px, py = center(sample.prev_box)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        band = 0.35 * max(1.0, sample.prev_box[3] - sample.prev_box[1])
        same_row = np.abs(yy - py) <= band
        before = np.where(same_row,
                          (xx > px) if rtl else (xx < px),   # same row, wrong side
                          yy < py - band)                    # above the previous line
        cost += W_ORDER * before.astype(np.float32)

    return cost


def best_window(cost: np.ndarray, bw: int, bh: int, margin: int = 4) -> tuple[int, int, float]:
    """Cheapest top-left corner for a bw x bh window, by summed-area table. Exact, O(HW)."""
    h, w = cost.shape
    bw, bh = max(4, min(bw, w - 2 * margin)), max(4, min(bh, h - 2 * margin))
    ii = cv2.integral(cost)  # (h+1, w+1)
    # window sum at (y, x) = ii[y+bh, x+bw] - ii[y, x+bw] - ii[y+bh, x] + ii[y, x]
    s = ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
    s = s[: h - bh + 1, : w - bw + 1].copy()
    if margin:
        m = min(margin, (s.shape[0] - 1) // 2, (s.shape[1] - 1) // 2)
        if m > 0:
            block = np.full_like(s, np.inf)
            block[m:-m, m:-m] = s[m:-m, m:-m]
            s = block
    idx = int(np.argmin(s))
    y, x = divmod(idx, s.shape[1])
    return x, y, float(s[y, x] / (bw * bh))


class HeuristicPlacer:
    name = "heuristic"

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        bw, bh = bubble_size(sample)
        from ..sources import source_of
        cost = build_cost(sample, art, rtl=source_of(sample.id).rtl)
        x, y, mean_cost = best_window(cost, int(round(bw)), int(round(bh)))
        box = [float(x), float(y), float(x + round(bw)), float(y + round(bh))]

        return Placement(box=box, tail=tail_for(box, sample.speaker), score=-mean_cost,
                         debug={"mean_cost": round(mean_cost, 4)})


class TopCenterPlacer:
    """Trivial control: always top-centre. If a placer cannot beat this, it is not doing anything."""

    name = "top-center"

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        bw, bh = bubble_size(sample)
        x = (sample.width - bw) / 2
        return Placement(box=[x, 6.0, x + bw, 6.0 + bh], tail=None)


class RandomPlacer:
    """Second control: uniform random legal box. The floor of every metric."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        bw, bh = bubble_size(sample)
        x = float(self.rng.uniform(0, max(1.0, sample.width - bw)))
        y = float(self.rng.uniform(0, max(1.0, sample.height - bh)))
        return Placement(box=[x, y, x + bw, y + bh], tail=None)


REGISTRY = {
    "heuristic": HeuristicPlacer,
    "top-center": TopCenterPlacer,
    "random": RandomPlacer,
}


def _register_learned():
    """Registered lazily: the learned placers need torch and trained weights, and the heuristic
    baseline must stay runnable on a machine that has neither."""
    try:
        from .learned import HeatmapPlacer, HybridPlacer
        REGISTRY["heatmap"] = HeatmapPlacer
        REGISTRY["hybrid"] = HybridPlacer
    except Exception:
        pass


_register_learned()
