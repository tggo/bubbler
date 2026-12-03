#!/usr/bin/env python3
"""Train the affordance-heatmap placer.

    python3 scripts/train_heatmap.py --epochs 40

Split is by PAGE, never by sample: panels from one page share art and often share balloons, so a
random sample split would put near-copies on both sides and report a score the model has not
earned.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bubble_placer.model import HeatNet, OUT, SIZE, encode, focal_loss, target_heatmap  # noqa
from bubble_placer.placers.base import bubble_size  # noqa
from bubble_placer.schema import load_samples  # noqa
from bubble_placer.sources import source_of  # noqa


class Panels(Dataset):
    def __init__(self, samples, train: bool):
        self.samples = samples
        self.train = train
        self._cache: dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.samples)

    def art(self, path):
        if path not in self._cache:
            if len(self._cache) > 300:
                self._cache.clear()
            self._cache[path] = cv2.imread(path)
        return self._cache[path]

    def __getitem__(self, i):
        s = self.samples[i]
        art = self.art(s.art_path)
        if art is None:
            art = np.zeros((s.height, s.width, 3), np.uint8)
        bw, bh = bubble_size(s)
        x = encode(s, art, (bw, bh))
        cx = (s.gt_box[0] + s.gt_box[2]) / 2
        cy = (s.gt_box[1] + s.gt_box[3]) / 2

        if self.train and random.random() < 0.5:
            # Horizontal flip only. Vertical would invert reading order, and the model is being
            # given the previous line precisely so it can learn tempo — flipping it teaches the
            # opposite of the thing.
            x = x[:, :, ::-1].copy()
            cx = s.width - cx

        # Gaussian radius scales with the balloon: a big balloon's centre is genuinely less
        # precisely determined than a small one's.
        r = max(1.5, 0.12 * (bw / s.width + bh / s.height) * OUT * 3)
        y = target_heatmap(cx / s.width * s.width, cy / s.height * s.height,
                           s.width, s.height, r)
        return torch.from_numpy(x), torch.from_numpy(y)[None]


def split(samples, val_frac: float = 0.2, seed: int = 0):
    pages = sorted({s.page_id for s in samples})
    random.Random(seed).shuffle(pages)
    n_val = max(1, int(len(pages) * val_frac))
    val_pages = set(pages[:n_val])
    tr = [s for s in samples if s.page_id not in val_pages]
    va = [s for s in samples if s.page_id in val_pages]
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/samples.json")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="models/heatnet.pt")
    ap.add_argument("--device", default="")
    a = ap.parse_args()

    dev = a.device or ("mps" if torch.backends.mps.is_available() else
                       "cuda" if torch.cuda.is_available() else "cpu")
    samples = load_samples(a.samples)
    tr, va = split(samples)
    from collections import Counter
    print(f"{len(samples)} samples | train {len(tr)} / val {len(va)} | device {dev}")
    print("  val by source:", dict(Counter(source_of(s.id).key for s in va)))

    dl_tr = DataLoader(Panels(tr, True), batch_size=a.batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(Panels(va, False), batch_size=a.batch, shuffle=False, num_workers=0)

    net = HeatNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl_tr))

    best = 1e9
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ep in range(1, a.epochs + 1):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            loss = focal_loss(net(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(x)
            n += len(x)
        net.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev)
                vtot += float(focal_loss(net(x), y)) * len(x)
                vn += len(x)
        vl = vtot / max(1, vn)
        flag = ""
        if vl < best:
            best = vl
            torch.save({"state": net.state_dict()}, a.out)
            flag = "  *saved"
        print(f"ep {ep:>3}  train {tot/max(1,n):.4f}  val {vl:.4f}  {time.time()-t0:.0f}s{flag}",
              flush=True)
    print(f"best val {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
