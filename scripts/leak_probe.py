#!/usr/bin/env python3
"""How detectable is our erasure? Answer as one number.

Train a small classifier to tell an *erased* patch from a *real art* patch of the same page,
using only cheap local statistics. Cross-validated ROC-AUC is the leak:

    0.50  the erasure is indistinguishable from real art — the control is honest
    0.75  a placer could get real signal from the artifact alone
    1.00  the erasure is a beacon; every reported IoU is suspect

This matters because the decoy control in `evaluate.py` only proves a placer is not preferring
decoys over true spots. It says nothing about whether *both* are trivially findable — and if
they are, the task the model actually learned is "find the inpainter", not "letter a page".

Patches are sampled at matched sizes and matched positions-in-panel between the two classes, so
the classifier cannot win on "erased regions are bigger" or "erased regions sit up top".

    python3 scripts/leak_probe.py data/clean/lama data/clean/cv2 ...
"""
from __future__ import annotations

import json
import os
import random
import sys

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATCH = 48
PER_PAGE = 24


def features(p: np.ndarray) -> list[float]:
    """Cheap statistics an inpainter is likely to distort: detail, edges, colour spread."""
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, 3)
    mag = cv2.magnitude(gx, gy)
    f = np.fft.fftshift(np.abs(np.fft.fft2(g)))
    c = f.shape[0] // 2
    r = max(4, c // 3)
    yy, xx = np.mgrid[0:f.shape[0], 0:f.shape[1]]
    hi = ((yy - c) ** 2 + (xx - c) ** 2) > r * r
    return [
        float(g.std()),
        float(np.abs(lap).mean()),
        float(np.abs(lap).std()),
        float(mag.mean()),
        float(mag.std()),
        float((mag > 30).mean()),          # share of strong edges — line art has many
        float(f[hi].sum() / (f.sum() + 1e-6)),  # high-frequency energy ratio
        float(p.reshape(-1, 3).std(0).mean()),  # colour spread
        float(np.percentile(g, 95) - np.percentile(g, 5)),
    ]


def sample_patches(img: np.ndarray, mask: np.ndarray, rng: random.Random):
    """Yield (features, label): 1 = fully inside the erased region, 0 = fully outside it."""
    h, w = mask.shape
    half = PATCH // 2
    ys, xs = np.nonzero(mask)
    if len(xs) < PATCH * PATCH:
        return
    inside, outside = [], []

    # Positives: patch centres well inside the erased region.
    idx = rng.sample(range(len(xs)), min(len(xs), 4000))
    for i in idx:
        if len(inside) >= PER_PAGE:
            break
        y, x = int(ys[i]), int(xs[i])
        if not (half <= x < w - half and half <= y < h - half):
            continue
        if mask[y - half:y + half, x - half:x + half].min() == 0:
            continue      # touches real art — mixed patches would blur the question
        inside.append(features(img[y - half:y + half, x - half:x + half]))

    # Negatives: same count, same patch size, never touching the erased region. Positions are
    # drawn uniformly so the classifier cannot key on where in the page a patch came from.
    for _ in range(6000):
        if len(outside) >= len(inside):
            break
        x = rng.randrange(half, max(half + 1, w - half))
        y = rng.randrange(half, max(half + 1, h - half))
        if mask[y - half:y + half, x - half:x + half].max() > 0:
            continue
        outside.append(features(img[y - half:y + half, x - half:x + half]))

    n = min(len(inside), len(outside))
    for i in range(n):
        yield inside[i], 1
        yield outside[i], 0


def probe_discriminative(clean_dir: str, limit: int = 0, only: set | None = None) -> dict:
    """The question that actually decides whether the eval is sound.

    `probe()` asks "is the erasure detectable" and the answer on comic art is yes, for every
    inpainter — flat colour and crisp linework make any fill statistically obvious. But a
    detectable erasure is only a *cheat* if it says WHICH erased region held a real bubble.

    So: classify patches from real erased balloons against patches from decoys, which went
    through the identical mask-and-inpaint path with shapes copied from real balloons.

        0.50  the leak is uninformative — a placer cannot use it to find the answer
        1.00  real bubbles and decoys are distinguishable; the decoy control is void
    """
    rng = random.Random(0)
    X, y = [], []
    mans = sorted(f for f in os.listdir(clean_dir) if f.endswith(".json"))
    if only is not None:
        mans = [m for m in mans if m in only]
    if limit:
        mans = mans[:limit]
    pages = 0
    for name in mans:
        with open(os.path.join(clean_dir, name)) as f:
            man = json.load(f)
        if man.get("requested") and man.get("backend") != man["requested"]:
            continue   # this page fell back to another inpainter; it is not this sample
        img = cv2.imread(man["clean"])
        mask = cv2.imread(man["mask"], cv2.IMREAD_GRAYSCALE)
        boxes = man.get("decoys") or []
        if img is None or mask is None or not boxes:
            continue
        decoy_m = np.zeros_like(mask)
        for b in boxes:
            x0, y0, x1, y1 = (int(round(v)) for v in b)
            decoy_m[max(0, y0):y1, max(0, x0):x1] = mask[max(0, y0):y1, max(0, x0):x1]
        real_m = mask.copy()
        real_m[decoy_m > 0] = 0
        got = 0
        for feat, lab in _two_masks(img, real_m, decoy_m, rng):
            X.append(feat)
            y.append(lab)
            got += 1
        pages += got > 0
    if len(set(y)) < 2 or len(y) < 40:
        return {"dir": clean_dir, "error": "not enough patches", "n": len(y)}
    X, y = np.array(X), np.array(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    auc = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    return {"dir": clean_dir, "pages": pages, "patches": len(y),
            "auc": round(float(auc.mean()), 4), "auc_std": round(float(auc.std()), 4)}


def _two_masks(img, m_a, m_b, rng, per_page: int = PER_PAGE):
    """Balanced patches fully inside mask A (label 1) and fully inside mask B (label 0)."""
    def grab(m, cap):
        h, w = m.shape
        half = PATCH // 2
        ys, xs = np.nonzero(m)
        out = []
        if not len(xs):
            return out
        for i in rng.sample(range(len(xs)), min(len(xs), 3000)):
            if len(out) >= cap:
                break
            y, x = int(ys[i]), int(xs[i])
            if not (half <= x < w - half and half <= y < h - half):
                continue
            if m[y - half:y + half, x - half:x + half].min() == 0:
                continue
            out.append(features(img[y - half:y + half, x - half:x + half]))
        return out

    a, b = grab(m_a, per_page), grab(m_b, per_page)
    n = min(len(a), len(b))
    for i in range(n):
        yield a[i], 1
        yield b[i], 0


def probe(clean_dir: str, limit: int = 0, only: set | None = None) -> dict:
    rng = random.Random(0)
    X, y = [], []
    mans = sorted(f for f in os.listdir(clean_dir)
                  if f.endswith(".json") and not f.endswith("_mask.json"))
    if only is not None:
        mans = [m for m in mans if m in only]
    if limit:
        mans = mans[:limit]
    pages = 0
    for name in mans:
        with open(os.path.join(clean_dir, name)) as f:
            man = json.load(f)
        if man.get("requested") and man.get("backend") != man["requested"]:
            continue   # fell back to another inpainter — would contaminate this backend's score
        img = cv2.imread(man["clean"])
        mask = cv2.imread(man["mask"], cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or img.shape[:2] != mask.shape[:2]:
            continue
        got = 0
        for feat, lab in sample_patches(img, mask, rng):
            X.append(feat)
            y.append(lab)
            got += 1
        pages += got > 0
    if len(set(y)) < 2 or len(y) < 40:
        return {"dir": clean_dir, "error": "not enough patches", "n": len(y)}

    X, y = np.array(X), np.array(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    auc = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    return {"dir": clean_dir, "pages": pages, "patches": len(y),
            "auc": round(float(auc.mean()), 4), "auc_std": round(float(auc.std()), 4)}


def main():
    dirs = sys.argv[1:] or ["data/clean/lama"]
    print(f"{'backend':<12} {'pages':>6} {'patches':>8} {'leak AUC':>10}")
    for d in dirs:
        r = probe(d)
        if "error" in r:
            print(f"{os.path.basename(d):<12} {'-':>6} {r['n']:>8} {r['error']:>10}")
            continue
        print(f"{os.path.basename(d):<12} {r['pages']:>6} {r['patches']:>8} "
              f"{r['auc']:>10.4f} ±{r['auc_std']:.3f}")


if __name__ == "__main__":
    main()
