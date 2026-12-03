"""Affordance heatmap: per-pixel P(bubble centre here).

Why a heatmap and not regression of (cx, cy, w, h): the target is multimodal. A panel routinely
has three equally good spots, and a regressor trained on them converges to their average, which
is usually the middle of a face. A heatmap represents all three and lets the search pick one.

This is the CGL-GAN / PosterLayout paradigm — content-aware layout via a spatial density map —
rather than something invented here. That lineage is well tested, and adopting it means the
numbers stay comparable with published work.

Input channels (the model gets exactly what the heuristic gets, so the comparison is about
composition, not about who has better features):

    0-2  cleaned panel art, RGB
    3    characters
    4    heads
    5    balloons already placed in this panel
    6    the previous line in reading order  (the tempo signal)
    7-8  target balloon width / height, as constant planes

With ~2k samples, handing over detection would be asking too much; what is being learned is
where lettering belongs given the composition.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CH = 9
SIZE = 256          # input resolution
OUT = 64            # heatmap resolution


def _paint(plane: np.ndarray, boxes, sx: float, sy: float, value: float = 1.0) -> None:
    h, w = plane.shape
    for b in boxes or []:
        x0, y0 = int(max(0, b[0] * sx)), int(max(0, b[1] * sy))
        x1, y1 = int(min(w, b[2] * sx)), int(min(h, b[3] * sy))
        if x1 > x0 and y1 > y0:
            plane[y0:y1, x0:x1] = value


def encode(sample, art: np.ndarray, box_wh: tuple[float, float]) -> np.ndarray:
    """Sample + art -> (IN_CH, SIZE, SIZE) float32 in 0..1."""
    import cv2
    h, w = art.shape[:2]
    sx, sy = SIZE / w, SIZE / h
    rgb = cv2.cvtColor(cv2.resize(art, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    ch = np.zeros((IN_CH, SIZE, SIZE), np.float32)
    ch[0:3] = rgb.transpose(2, 0, 1)
    _paint(ch[3], sample.characters, sx, sy)
    _paint(ch[4], sample.head_boxes(), sx, sy)
    _paint(ch[5], sample.other_gt_boxes, sx, sy)
    if sample.prev_box:
        _paint(ch[6], [sample.prev_box], sx, sy)
    ch[7] = min(1.0, box_wh[0] / w)
    ch[8] = min(1.0, box_wh[1] / h)
    return ch


def target_heatmap(cx: float, cy: float, w: int, h: int, radius: float) -> np.ndarray:
    """CenterNet-style Gaussian at the GT centre, in OUT x OUT space."""
    gx, gy = cx / w * OUT, cy / h * OUT
    ys, xs = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
    r = max(1.5, radius)
    return np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2 * r * r)).astype(np.float32)


class Block(nn.Module):
    def __init__(self, a: int, b: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.n1 = nn.BatchNorm2d(b)
        self.c2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.n2 = nn.BatchNorm2d(b)
        self.skip = (nn.Sequential() if stride == 1 and a == b else
                     nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b)))

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)), inplace=True)
        y = self.n2(self.c2(y))
        return F.relu(y + self.skip(x), inplace=True)


class HeatNet(nn.Module):
    """Small U-Net. Deliberately small: 2k samples cannot support a big backbone, and a model
    that overfits the corpus would score well here and place badly on anything new."""

    def __init__(self, ch: int = 32):
        super().__init__()
        self.e1 = Block(IN_CH, ch, 2)        # 128
        self.e2 = Block(ch, ch * 2, 2)       # 64
        self.e3 = Block(ch * 2, ch * 4, 2)   # 32
        self.e4 = Block(ch * 4, ch * 4, 2)   # 16
        self.d3 = Block(ch * 4 + ch * 4, ch * 4)
        self.d2 = Block(ch * 4 + ch * 2, ch * 2)
        self.head = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 1, 1))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        d3 = self.d3(torch.cat([F.interpolate(e4, scale_factor=2, mode="nearest"), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2, mode="nearest"), e2], 1))
        return self.head(d2)          # (B, 1, 64, 64) logits


def focal_loss(logit: torch.Tensor, target: torch.Tensor,
               alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss.

    Plain BCE would be swamped: one positive pixel against 4095 negatives. The (1-target)^beta
    term also stops the loss from punishing near-misses as hard as far ones, which matters here
    because a centre a few pixels off is not a wrong answer.
    """
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 0.99).float()
    pos_loss = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_loss = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    n = pos.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / n
