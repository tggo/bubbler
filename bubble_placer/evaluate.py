"""Run placers over the sample set and produce the numbers + the review images."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .metrics import aggregate, score_one
from .placers.heuristic import REGISTRY, build_cost
from .render import abstract, cost_heatmap, debug_overlay, draw_bubble
from .sources import DEFAULT, SOURCES, source_of
from .placers.heuristic import _edge_energy
from .schema import Sample

DEMO_TEXT = "SO THIS IS WHERE THE BUBBLE GOES."


def run(samples: list[Sample], placer_names: list[str], out_dir: str,
        n_visual: int = 24) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    placers = {n: REGISTRY[n]() for n in placer_names}
    results: dict[str, list[dict]] = {n: [] for n in placer_names}
    per_sample: list[dict] = []

    # Deterministic, spread-out visual subset: one panel per page, round-robined across sources so
    # the report is neither 24 crops of one comic nor 24 crops of whichever source sorts first.
    order = sorted(samples, key=lambda s: s.id)
    per_source: dict[str, list[str]] = {}
    seen_pages: set[str] = set()
    for s in order:
        if s.page_id in seen_pages:
            continue
        seen_pages.add(s.page_id)
        per_source.setdefault(s.source, []).append(s.id)
    visual: list[str] = []
    queues = list(per_source.values())
    while len(visual) < n_visual and any(queues):
        for q in queues:
            if q and len(visual) < n_visual:
                visual.append(q.pop(0))
    visual_ids = set(visual)

    for i, s in enumerate(samples):
        art = cv2.imread(s.art_path)
        if art is None:
            continue
        src = source_of(s.id)
        # Placers always see the real art; only what gets written into the report is abstracted.
        shown = art if src.showable else abstract(art)
        raw_shown = None
        energy = _edge_energy(art)
        row: dict = {"id": s.id, "art": s.art_path, "raw": s.raw_path, "source": src.key,
                     "w": s.width, "h": s.height, "placers": {}}

        for name, p in placers.items():
            pred = p.place(s, art)
            m = score_one(pred, s, energy, rtl=src.rtl)
            results[name].append(m)
            row["placers"][name] = {"box": [round(v, 1) for v in pred.box],
                                    "tail": pred.tail, "metrics": m}

            if s.id in visual_ids:
                vis_dir = os.path.join(out_dir, "vis")
                os.makedirs(vis_dir, exist_ok=True)
                cv2.imwrite(os.path.join(vis_dir, f"{s.id}__{name}__overlay.jpg"),
                            debug_overlay(shown, s, pred), [cv2.IMWRITE_JPEG_QUALITY, 88])
                cv2.imwrite(os.path.join(vis_dir, f"{s.id}__{name}__render.jpg"),
                            draw_bubble(shown, pred.box, DEMO_TEXT, pred.tail),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])

        if s.id in visual_ids:
            vis_dir = os.path.join(out_dir, "vis")
            cv2.imwrite(os.path.join(vis_dir, f"{s.id}__cost.jpg"),
                        cost_heatmap(build_cost(s, art, rtl=src.rtl), shown), [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(os.path.join(vis_dir, f"{s.id}__gt.jpg"),
                        debug_overlay(shown, s, None), [cv2.IMWRITE_JPEG_QUALITY, 88])
            if src.showable:
                raw = cv2.imread(s.raw_path)
                if raw is not None:
                    raw_shown = os.path.join(vis_dir, f"{s.id}__raw.jpg")
                    cv2.imwrite(raw_shown, raw, [cv2.IMWRITE_JPEG_QUALITY, 88])
            row["visual"] = True
            row["source"] = src.key
            row["raw_shown"] = raw_shown

        per_sample.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(samples)}", flush=True)

    # Headline = target domains only. Manga109 is 8x the size of the golden-age set and would
    # otherwise decide a number that is supposed to describe webtoon/colour comics, and 'own' has
    # no ground truth at all.
    idx = {s.id: s.source for s in samples}
    head_ok = [i for i, r in enumerate(per_sample)
               if SOURCES.get(idx.get(r["id"], ""), DEFAULT).headline]
    summary = {n: aggregate([rows[i] for i in head_ok]) for n, rows in results.items()}
    summary_all = {n: aggregate(rows) for n, rows in results.items()}

    # Per-source breakdown. Manga and Western comics letter differently (right-to-left reading
    # order, much heavier use of borderless/overlapping bubbles), so a single averaged number
    # across both hides exactly the failure we would want to see.
    sources = sorted({s.source for s in samples})
    by_source: dict[str, dict] = {}
    if len(sources) > 1:
        for src in sources:
            by_source[src] = {
                n: aggregate([m for r, m in zip(per_sample, rows) if idx.get(r["id"]) == src])
                for n, rows in results.items()
            }

    out = {"summary": summary, "summary_all": summary_all, "by_source": by_source,
           "sources": {k: {"label": v.label, "diverse": v.diverse, "showable": v.showable,
                           "headline": v.headline, "note": v.note}
                       for k, v in SOURCES.items() if k in sources},
           "samples": per_sample}
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out
