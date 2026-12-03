"""The one interface every placer implements, so the ML model can swap in behind the same eval."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ..schema import Placement, Sample


class Placer(Protocol):
    name: str

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        """Return where the bubble should go.

        `art` is the panel with existing bubbles erased (BGR, `sample.height` x `sample.width`).
        The placer may read `sample.characters`, `sample.speaker`, `sample.other_gt_boxes`
        (bubbles already placed in this panel) and `sample.text`.

        It must NOT read `sample.gt_box` / `sample.gt_tail` — that is the answer.
        """
        ...


def tail_for(box, speaker):
    """Where the tail tip should point: the point on the speaker's head nearest the balloon.

    The obvious rule — aim at the centre of the head — is wrong whenever the balloon is off to
    one side, which is most of the time: the tail then crosses the face to reach the middle of it.
    A letterer runs the tail to the near edge, at the mouth. Measured against Magi's detected
    tails on 3635 samples: mean error 0.103 panel diagonals for the nearest point, 0.175 for
    centre-of-head — the naive rule is 70% worse.
    """
    if not speaker:
        return None
    x0, y0, x1, y1 = speaker
    hy1 = y0 + 0.45 * (y1 - y0)          # head region of the character box
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (min(max(cx, x0), x1), min(max(cy, y0), hy1))


def bubble_size(sample: Sample, aspect: float = 1.45) -> tuple[float, float]:
    """How big should the bubble be?

    In production this comes from the text: characters -> wrapped lines -> box. In evaluation we
    do not have the transcription (Magi's OCR is off by default), so we take the GT bubble's AREA
    but not its shape or position. That is deliberate: the question under test is *where*, not
    *how big*, and giving every placer the same area budget keeps the comparison honest.
    """
    if sample.text:
        # ~2.1 chars per unit width at the default font metric, wrapped to `aspect`
        n = max(8, len(sample.text))
        a = n * 0.030 * sample.width * 0.030 * sample.width
    else:
        a = max(1.0, (sample.gt_box[2] - sample.gt_box[0]) * (sample.gt_box[3] - sample.gt_box[1]))
    h = (a / aspect) ** 0.5
    w = a / h
    return min(w, sample.width * 0.9), min(h, sample.height * 0.9)
