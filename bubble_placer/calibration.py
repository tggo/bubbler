"""Score a placement by how *letterer-like* it is, not by how much it avoids.

The metric this replaces was built from assumptions. Measured against the letterers themselves,
those assumptions were wrong in a way that inverted the result: the ground truth scored craft
0.687 while the heuristic scored 0.940, i.e. the metric said a professional letterer works worse
than a rule that avoids everything. And it does avoid everything — real letterers cover
characters 23% of the time and faces 12%, because a balloon has to sit near the person speaking
and pages are crowded. A placer optimising "cover nothing" is optimising away from the craft.

What is worse, the error was not uniform. Golden-age letterers really do avoid figures
(char 0.048); the single-artist colour corpus covers them half the time (char 0.485). One global rule cannot describe
both, so the reference is per source.

So: build the empirical distribution of what letterers do on each corpus, and score a placement
by where it falls in it.

    lettererness = 1 - (share of real placements closer to the corpus centre than this one)

    0.5   as typical as the median real placement
    →1    squarely inside normal practice
    →0    an outlier no letterer on this corpus would produce

Both failure modes now score low: covering a face on a golden-age page, and refusing to overlap
anything on a modern colour page.
"""
from __future__ import annotations

import json
import os

import numpy as np

METRICS = ("face_occl", "char_occl", "rea", "occ")
REF_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "variants", "gt_reference.json")
_REF: dict | None = None


def _dist(vals: dict, ref: dict) -> float:
    """Distance from the corpus centre, in per-metric standard deviations."""
    out = 0.0
    for k in METRICS:
        v = vals.get(k)
        if v is None:
            continue
        mu, sd = ref[k]["mean"], max(1e-3, ref[k]["std"])
        out += abs(v - mu) / sd
    return out / len(METRICS)


def build(samples, score_fn, out_path: str = REF_PATH) -> dict:
    """Measure the letterers: score every GT box and record the per-source distribution.

    `score_fn(sample) -> dict` must return the raw metrics for that sample's ground-truth box.
    """
    from .sources import source_of
    raw: dict[str, dict[str, list]] = {}
    for s in samples:
        m = score_fn(s)
        if m is None:
            continue
        d = raw.setdefault(source_of(s.id).key, {k: [] for k in METRICS})
        for k in METRICS:
            if m.get(k) is not None:
                d[k].append(float(m[k]))

    ref: dict = {}
    for src, d in raw.items():
        ref[src] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                    for k, v in d.items() if v}
        n = min(len(v) for v in d.values())
        dists = sorted(_dist({k: d[k][i] for k in METRICS}, ref[src]) for i in range(n))
        ref[src]["_dists"] = [round(x, 4) for x in dists]
        ref[src]["_n"] = n

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(ref, f, indent=1)
    return ref


def load(path: str = REF_PATH) -> dict | None:
    global _REF
    if _REF is None and os.path.exists(path):
        with open(path) as f:
            _REF = json.load(f)
    return _REF


def lettererness(vals: dict, source_key: str) -> float | None:
    """Where this placement falls in the letterer distribution for its corpus. Higher is better."""
    ref = load()
    if not ref or source_key not in ref:
        return None
    r = ref[source_key]
    dists = r.get("_dists") or []
    if not dists:
        return None
    d = _dist(vals, r)
    # share of real placements that are further from the centre than this one
    return float(np.searchsorted(dists, d, side="right") / len(dists) * -1 + 1)
