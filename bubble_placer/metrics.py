"""Scoring a placement.

IoU against the letterer's choice is reported but is deliberately NOT the headline number: a
panel usually has several equally good spots, and a placer that picks the other good one is not
wrong. The headline is `craft` — a weighted mix of the things a letterer would actually object to.
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import Box, Placement, Sample, area, center, clip, intersect, iou


def occlusion(box: Box, boxes: list[Box]) -> float:
    """Fraction of `box` that sits on top of any of `boxes` (union-approximated by a mask-free max)."""
    a = area(box)
    if a <= 0 or not boxes:
        return 0.0
    covered = sum(intersect(box, b) for b in boxes)
    return min(1.0, covered / a)


def face_occlusion(box: Box, heads: list[Box]) -> float:
    return occlusion(box, heads)


def containment(box: Box, w: float, h: float) -> float:
    """How much of the bubble is inside the panel. 1.0 = fully inside."""
    a = area(box)
    return intersect(box, [0, 0, w, h]) / a if a > 0 else 0.0


def sibling_overlap(box: Box, others: list[Box]) -> float:
    return occlusion(box, others)


def tail_error(pred: Placement, sample: Sample) -> float | None:
    """Distance from the predicted tail tip to the true one, in panel diagonals. None if no GT."""
    if pred.tail is None or sample.gt_tail is None:
        return None
    diag = (sample.width ** 2 + sample.height ** 2) ** 0.5
    dx = pred.tail[0] - sample.gt_tail[0]
    dy = pred.tail[1] - sample.gt_tail[1]
    return float((dx * dx + dy * dy) ** 0.5 / diag)


def art_energy(box: Box, energy: np.ndarray) -> float:
    """Mean edge energy under the bubble — proxy for "did we cover interesting drawing"."""
    h, w = energy.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    return float(energy[y0:y1, x0:x1].mean())


def saliency_map(sample: Sample, energy: np.ndarray) -> np.ndarray:
    """What must not be covered, as a 0..1 map.

    PosterLayout computes Occlusion against a learned saliency map. Comics have something better
    and cheaper: Magi already tells us where the characters and faces are, and those *are* the
    salient regions a letterer works around. Edge energy fills in the rest of the drawing so a
    detailed background still counts as something worth not burying.
    """
    h, w = energy.shape
    sal = 0.45 * energy
    for c in sample.characters:
        x0, y0, x1, y1 = (int(round(v)) for v in clip(c, w, h))
        if x1 > x0 and y1 > y0:
            sal[y0:y1, x0:x1] = np.maximum(sal[y0:y1, x0:x1], 0.8)
    for f in sample.head_boxes():
        x0, y0, x1, y1 = (int(round(v)) for v in clip(f, w, h))
        if x1 > x0 and y1 > y0:
            sal[y0:y1, x0:x1] = 1.0
    return np.clip(sal, 0.0, 1.0)


def occ(box: Box, sal: np.ndarray) -> float:
    """PosterLayout's Occlusion: mean saliency under the element. Lower is better."""
    h, w = sal.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    return float(sal[y0:y1, x0:x1].mean())


def rea(box: Box, energy: np.ndarray) -> float:
    """PosterLayout's Readability: mean image gradient under the text. Lower is flatter, better."""
    return art_energy(box, energy)


def eval_cost_map(sample: Sample, energy: np.ndarray) -> np.ndarray:
    """Per-pixel cost used ONLY for scoring — deliberately not the heuristic's own cost surface.

    If the percentile were computed against the cost the placer minimised, the placer would be
    marking its own homework and would score ~100th by construction.
    """
    sal = saliency_map(sample, energy)
    cost = sal + 0.4 * energy
    h, w = cost.shape
    for b in sample.other_gt_boxes:
        x0, y0, x1, y1 = (int(round(v)) for v in clip(b, w, h))
        if x1 > x0 and y1 > y0:
            cost[y0:y1, x0:x1] += 2.0        # colliding with another balloon is unreadable
    return cost


def percentile(box: Box, sample: Sample, energy: np.ndarray) -> float:
    """Where this placement ranks among every legal position of the same size, 0..1.

    This is the metric that does not saturate. Absolute scores collapse on easy layouts — a
    mostly-empty webtoon window gives random placement a craft of 0.59, so a perfect placer and
    a mediocre one both read ~0.98 and cannot be told apart. A percentile is defined relative to
    the alternatives that actually existed on *this* panel, so:

        random placement -> ~0.50 on every corpus, by construction
        difficulty normalises itself, and there is headroom all the way to 1.0

    It also reports something IoU cannot: if 40% of positions are as good as ours, then low IoU
    against the letterer was never evidence of a mistake.
    """
    cost = eval_cost_map(sample, energy)
    bw = max(2, int(round(box[2] - box[0])))
    bh = max(2, int(round(box[3] - box[1])))
    h, w = cost.shape
    if bw >= w or bh >= h:
        return 0.5
    ii = cv2.integral(cost)
    s = ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
    s = s[: h - bh + 1, : w - bw + 1] / (bw * bh)

    x = int(np.clip(round(box[0]), 0, s.shape[1] - 1))
    y = int(np.clip(round(box[1]), 0, s.shape[0] - 1))
    ours = float(s[y, x])
    return float((s > ours).mean())


def reads_after(box: Box, prev: Box, rtl: bool = False, band: float = 0.35) -> bool:
    """Would a reader reach `box` after `prev`?

    The 2013 formulation of balloon placement splits the objective into an intra-panel cost —
    do not occlude, guide the gaze — and an **inter-panel cost that builds reading tempo**. Every
    metric here so far scores each balloon alone, which cannot see the error that ruins a page:
    balloons placed so the eye meets line 2 before line 1.

    Same-row is decided by a band on the vertical centres, because two balloons at the same
    height are read left-to-right (right-to-left in manga), not by whichever is a few pixels
    higher.
    """
    cy, py = (box[1] + box[3]) / 2, (prev[1] + prev[3]) / 2
    hh = max(1.0, (prev[3] - prev[1]))
    if abs(cy - py) > band * hh:
        return cy > py                      # different rows: lower is later
    cx, px = (box[0] + box[2]) / 2, (prev[0] + prev[2]) / 2
    return cx < px if rtl else cx > px      # same row: reading direction decides


def score_one(pred: Placement, sample: Sample, energy: np.ndarray | None = None,
              rtl: bool = False) -> dict:
    box = pred.box
    m = {
        "iou": iou(box, sample.gt_box),
        "char_occl": occlusion(box, sample.characters),
        "face_occl": face_occlusion(box, sample.head_boxes()),
        "sibling_overlap": sibling_overlap(box, sample.other_gt_boxes),
        "containment": containment(box, sample.width, sample.height),
        "decoy_hit": max((iou(box, d) for d in sample.decoys), default=0.0),
    }
    # Reading tempo: only defined for a line that has a predecessor in the panel.
    m["order_ok"] = (float(reads_after(box, sample.prev_box, rtl))
                     if sample.prev_box else None)
    m["tail_err"] = tail_error(pred, sample)
    m["art_energy"] = art_energy(box, energy) if energy is not None else None
    if energy is not None:
        # PosterLayout's names and definitions, so these numbers mean the same thing they mean
        # in the content-aware layout literature.
        m["occ"] = occ(box, saliency_map(sample, energy))
        m["rea"] = rea(box, energy)
        m["pct"] = percentile(box, sample, energy)
    else:
        m["occ"] = m["rea"] = m["pct"] = None

    # Calibrated against what letterers actually do on this corpus (see calibration.py). The
    # raw craft below is kept for continuity but is known to be anti-correlated with practice.
    from .calibration import lettererness
    from .sources import source_of
    m["letterer"] = lettererness(m, source_of(sample.id).key) if energy is not None else None

    # craft: 1.0 is a placement a letterer would sign off on. Face occlusion and sibling overlap
    # are the two errors that make a page unreadable, so they dominate.
    m["craft"] = float(np.clip(
        1.0
        - 1.6 * m["face_occl"]
        - 0.7 * m["char_occl"]
        - 1.5 * m["sibling_overlap"]
        - 1.0 * (1.0 - m["containment"])
        - (0.5 * m["art_energy"] if m["art_energy"] is not None else 0.0),
        0.0, 1.0))
    return m


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = ["letterer", "iou", "pct", "craft", "order_ok", "occ", "rea", "char_occl",
            "face_occl", "sibling_overlap", "containment", "decoy_hit", "art_energy", "tail_err"]
    out: dict = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    # "clean" = nothing a letterer would send back
    out["clean_rate"] = round(float(np.mean([
        1.0 if (r["face_occl"] < 0.02 and r["sibling_overlap"] < 0.02 and r["containment"] > 0.99)
        else 0.0 for r in rows])), 4)
    return out
