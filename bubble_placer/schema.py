"""Shared data types.

Everything is expressed in **panel-local pixel coordinates** once a sample is built, so a
placer never has to care about where the panel sat on the original page.

Box convention is [x0, y0, x1, y1], floats, inclusive-exclusive, origin top-left.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


Box = list[float]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def iou(a: Box, b: Box) -> float:
    inter = intersect(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def clip(b: Box, w: float, h: float) -> Box:
    return [max(0.0, b[0]), max(0.0, b[1]), min(w, b[2]), min(h, b[3])]


def shift(b: Box, dx: float, dy: float) -> Box:
    return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]


@dataclass
class Placement:
    """What a placer returns for one bubble."""

    box: Box                      # bubble bounding box, panel-local px
    tail: tuple[float, float] | None = None   # where the tail tip points (usually the speaker's mouth)
    score: float = 0.0            # placer's own confidence; only used for ranking/debug
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sample:
    """One panel + one bubble to place. The unit of both training and evaluation.

    `art_path` is the panel with the ORIGINAL bubbles erased — that is the placer's input.
    `gt_box` is where the real bubble was, i.e. the label.
    """

    id: str
    page_id: str
    panel_index: int
    art_path: str                 # cleaned panel (bubbles inpainted away)
    raw_path: str                 # original panel, for the report's "before" column
    width: int
    height: int
    gt_box: Box                   # ground-truth bubble box, panel-local
    other_gt_boxes: list[Box] = field(default_factory=list)  # sibling bubbles in the same panel
    characters: list[Box] = field(default_factory=list)      # character bodies, panel-local
    faces: list[Box] = field(default_factory=list)           # real face boxes when the source has
                                                             # them (Manga109); else derived from
                                                             # the top of each character box
    source: str = "magi"                                     # which labeller produced this sample
    speaker: Box | None = None    # the character Magi associated with this bubble
    text: str = ""                # transcribed text if we have it (drives bubble size)
    n_chars: int = 0              # fallback size signal when text is unknown: GT area proxy
    order_index: int = 0          # position of this line in the panel's reading order
    prev_box: Box | None = None   # GT box of the line read immediately before this one
    gt_tail: tuple[float, float] | None = None  # Magi-detected tail centre, panel-local
    decoys: list[Box] = field(default_factory=list)  # inpainted non-bubble rects (anti-cheat control)

    def head_boxes(self) -> list[Box]:
        """Where the faces are. Real boxes if the labeller gave them, else the top 35% of each
        character box — a crude but reliable proxy for standing/bust framing."""
        if self.faces:
            return list(self.faces)
        return [[c[0], c[1], c[2], c[1] + 0.35 * (c[3] - c[1])] for c in self.characters]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Sample":
        d = dict(d)
        if d.get("speaker") is not None:
            d["speaker"] = list(d["speaker"])
        return cls(**d)


def load_samples(path: str) -> list[Sample]:
    with open(path) as f:
        return [Sample.from_json(d) for d in json.load(f)]


def dump_samples(samples: list[Sample], path: str) -> None:
    with open(path, "w") as f:
        json.dump([s.to_json() for s in samples], f, indent=1)
