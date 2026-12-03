"""The learned placer, behind the same interface as the heuristic.

The network predicts where a balloon *centre* belongs; the box still comes from the same
summed-area window search the heuristic uses. That is deliberate — it keeps the comparison
about the cost surface rather than about the search, and it means hard constraints (stay inside
the panel, respect the size budget) live in one place for every placer.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from ..schema import Placement, Sample
from .base import bubble_size, tail_for
from .heuristic import best_window

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WEIGHTS = os.path.join(ROOT, "models", "heatnet.pt")


class HeatmapPlacer:
    name = "heatmap"

    def __init__(self, weights: str = DEFAULT_WEIGHTS, device: str | None = None):
        import torch
        from ..model import HeatNet
        self.torch = torch
        self.device = device or os.environ.get(
            "BP_DEVICE",
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available() else "cpu")
        self.net = HeatNet().to(self.device).eval()
        ck = torch.load(weights, map_location=self.device)
        self.net.load_state_dict(ck["state"])

    def cost(self, sample: Sample, art: np.ndarray, box_wh) -> np.ndarray:
        from ..model import encode
        x = self.torch.from_numpy(encode(sample, art, box_wh))[None].to(self.device)
        with self.torch.no_grad():
            logit = self.net(x)[0, 0]
            heat = self.torch.sigmoid(logit).cpu().numpy()
        heat = cv2.resize(heat, (sample.width, sample.height), interpolation=cv2.INTER_CUBIC)
        return -heat.astype(np.float32)     # window search minimises

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        bw, bh = bubble_size(sample)
        cost = self.cost(sample, art, (bw, bh))
        x, y, mean_cost = best_window(cost, int(round(bw)), int(round(bh)))
        box = [float(x), float(y), float(x + round(bw)), float(y + round(bh))]

        return Placement(box=box, tail=tail_for(box, sample.speaker), score=-mean_cost)


class HybridPlacer(HeatmapPlacer):
    """Learned surface plus the heuristic's hard constraints.

    The network is trained on ~2k panels and will occasionally like a spot that sits on a face,
    because it has seen too few faces to be sure. The heuristic's occlusion terms cost nothing to
    keep and turn that from an error into a near-miss.
    """

    name = "hybrid"
    W_LEARNED = 1.6

    def place(self, sample: Sample, art: np.ndarray) -> Placement:
        from .heuristic import build_cost
        from ..sources import source_of
        bw, bh = bubble_size(sample)
        learned = self.cost(sample, art, (bw, bh))
        rule = build_cost(sample, art, rtl=source_of(sample.id).rtl)
        rule = (rule - rule.min()) / max(1e-6, rule.max() - rule.min())
        cost = self.W_LEARNED * learned + rule
        x, y, mc = best_window(cost, int(round(bw)), int(round(bh)))
        box = [float(x), float(y), float(x + round(bw)), float(y + round(bh))]
        return Placement(box=box, tail=tail_for(box, sample.speaker), score=-mc)
