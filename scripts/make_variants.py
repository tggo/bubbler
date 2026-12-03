#!/usr/bin/env python3
"""Score every placer on held-out pages, render side-by-side variants, write an HTML deck.

    python3 scripts/make_variants.py [--n 18]

Ground truth is scored as a placer, because that is the only way to see whether a metric agrees
with the craft it claims to measure. Everything lands in variants/.
"""
from __future__ import annotations

import argparse
import base64
import collections
import html
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.metrics import score_one                       # noqa: E402
from bubble_placer.placers.heuristic import REGISTRY, _edge_energy  # noqa: E402
from bubble_placer.render import abstract, draw_bubble             # noqa: E402
from bubble_placer.schema import Placement, load_samples           # noqa: E402
from bubble_placer.sources import SOURCES, source_of               # noqa: E402
from train_heatmap import split                                    # noqa: E402

OUT = os.path.join(ROOT, "variants")
KEYS = ("letterer", "iou", "pct", "craft", "order_ok", "tail_err", "face_occl",
        "char_occl", "rea")
DEMO = "SO THIS IS WHERE THE BUBBLE GOES."
COLORS = {"GROUND TRUTH": (60, 200, 60), "heuristic": (220, 120, 40),
          "hybrid": (220, 60, 220), "heatmap": (60, 160, 240)}


def draw(art, box, label, color, tail=None, speaker=None):
    im = draw_bubble(art, box, DEMO, tail)
    if speaker:
        cv2.rectangle(im, (int(speaker[0]), int(speaker[1])), (int(speaker[2]), int(speaker[3])),
                      (150, 150, 150), 1)
    cv2.rectangle(im, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 3)
    bar = np.full((30, im.shape[1], 3), 22, np.uint8)
    cv2.putText(bar, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return np.vstack([bar, im])


def b64(path, width=430):
    im = cv2.imread(path)
    if im is None:
        return ""
    if im.shape[1] > width:
        im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])),
                        interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=18)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    samples = load_samples("data/samples.json")
    _, va = split(samples)
    placers = {}
    for n in ("heuristic", "hybrid", "heatmap"):
        try:
            placers[n] = REGISTRY[n]()
        except Exception as e:
            print(f"  (skip {n}: {type(e).__name__})")

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    bysrc = collections.defaultdict(lambda: collections.defaultdict(list))

    # visual subset: round-robin across sources, one panel per page
    seen_pages, per_src = set(), collections.defaultdict(list)
    for s in sorted(va, key=lambda s: s.id):
        if s.page_id in seen_pages or not s.prev_box and len(s.other_gt_boxes) == 0:
            continue
        seen_pages.add(s.page_id)
        per_src[source_of(s.id).key].append(s)
    picks, qs = [], list(per_src.values())
    while len(picks) < a.n and any(qs):
        for q in qs:
            if q and len(picks) < a.n:
                picks.append(q.pop(0))
    pick_ids = {s.id for s in picks}

    cards = []
    for i, s in enumerate(va, 1):
        art = cv2.imread(s.art_path)
        if art is None:
            continue
        e = _edge_energy(art)
        src = source_of(s.id)
        from bubble_placer.placers.base import tail_for
        preds = {"GROUND TRUTH": Placement(
            box=list(s.gt_box),
            tail=tuple(s.gt_tail) if s.gt_tail else tail_for(s.gt_box, s.speaker))}
        preds.update({n: p.place(s, art) for n, p in placers.items()})
        row = {}
        for n, pr in preds.items():
            m = score_one(pr, s, e, rtl=src.rtl)
            row[n] = m
            for k in KEYS:
                if m.get(k) is not None:
                    agg[n][k].append(m[k])
                    bysrc[(n, src.key)][k].append(m[k])

        if s.id in pick_ids:
            shown = art if src.showable else abstract(art)
            tiles = [draw(shown, preds[n].box, n, COLORS[n], preds[n].tail, s.speaker)
                     for n in preds]
            h = max(t.shape[0] for t in tiles)
            tiles = [np.vstack([t, np.full((h - t.shape[0], t.shape[1], 3), 22, np.uint8)])
                     for t in tiles]
            path = os.path.join(OUT, f"{s.id}.jpg")
            cv2.imwrite(path, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cards.append({"id": s.id, "src": src.key, "path": path,
                          "metrics": {n: {k: row[n].get(k) for k in KEYS} for n in preds}})
        if i % 200 == 0:
            print(f"  {i}/{len(va)}", flush=True)

    names = list(next(iter(cards))["metrics"].keys()) if cards else list(agg)
    summary = {n: {k: (float(np.mean(agg[n][k])) if agg[n][k] else None) for k in KEYS}
               for n in names}
    per_source = {s: {n: {k: (float(np.mean(bysrc[(n, s)][k])) if bysrc[(n, s)][k] else None)
                          for k in KEYS} for n in names}
                  for s in sorted({k[1] for k in bysrc})}
    json.dump({"summary": summary, "by_source": per_source, "n": len(va)},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)

    write_html(summary, per_source, cards, names, len(va))
    print(f"-> {os.path.join(OUT, 'index.html')}  ({len(cards)} variant strips)")


CSS = """
:root{--bg:#12100e;--panel:#1b1815;--line:#2e2823;--fg:#ece5db;--dim:#a2988a;--accent:#e0a45e}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:40px 20px 90px}
h1{font-size:32px;margin:0 0 8px;letter-spacing:-.02em}
h2{font-size:21px;margin:46px 0 14px;padding-top:20px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:24px 0 8px;color:var(--dim)}
.sub{color:var(--dim);margin:0 0 26px;max-width:80ch}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.07em}
td.k{color:var(--accent);font-weight:700}
tr.gt td{background:rgba(96,200,96,.10)}
.scroll{overflow-x:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;margin:14px 0}
.card img{width:100%;border-radius:8px;display:block}
.card h4{margin:0 0 9px;font:600 12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--dim)}
.m{font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--dim);margin-top:9px}
.m b{color:var(--fg);font-weight:600}
.note{background:var(--panel);border-left:3px solid var(--accent);border-radius:0 8px 8px 0;
      padding:14px 18px;margin:20px 0;color:var(--dim)}
.note b{color:var(--fg)}
.key{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;color:var(--dim);margin:6px 0 18px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;
    vertical-align:middle}
@media (prefers-color-scheme:light){
 :root{--bg:#faf7f2;--panel:#fff;--line:#e6ded2;--fg:#221d18;--dim:#6d6257}}
"""

HB = {"letterer", "iou", "pct", "craft", "order_ok"}
LABEL = {"letterer": "letterer-like ↑", "iou": "IoU ↑", "pct": "percentile ↑",
         "craft": "craft ↑", "order_ok": "order ↑", "tail_err": "tail err ↓",
         "face_occl": "face", "char_occl": "char", "rea": "Rea"}


def table(summary, names, mark_gt=True):
    head = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    rows = []
    for k in KEYS:
        vals = [summary[n].get(k) for n in names]
        nums = [v for v in vals if v is not None]
        if not nums:
            continue
        # "best" is only meaningful for the directional metrics; face/char/rea are descriptive —
        # there is no good value for them, only the letterer's value.
        best = (max(nums) if k in HB else None)
        cells = "".join(
            f'<td class="{"k" if best is not None and v == best else ""}">'
            f'{"—" if v is None else f"{v:.3f}"}</td>' for v in vals)
        rows.append(f"<tr><td>{LABEL[k]}</td>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr><th>metric</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def write_html(summary, per_source, cards, names, n):
    key = "".join(
        f'<span><span class="sw" style="background:rgb({c[2]},{c[1]},{c[0]})"></span>{html.escape(k)}</span>'
        for k, c in COLORS.items() if k in names)

    blocks = []
    for src, s in per_source.items():
        info = SOURCES.get(src)
        note = info.note if info else ""
        flags = []
        if info and not info.diverse:
            flags.append("one artist — not a generalisation claim")
        if info and not info.showable:
            flags.append("art shown as edge map only")
        blocks.append(f"<h3>{html.escape(info.label if info else src)}</h3>"
                      f'<div class="m">{html.escape(note)}'
                      + "".join(" · " + html.escape(f) for f in flags) + "</div>"
                      + table(s, names))

    cs = []
    for c in cards:
        img = b64(c["path"], 1200)
        if not img:
            continue
        stat = " &nbsp;|&nbsp; ".join(
            f'{html.escape(nm)} <b>L {c["metrics"][nm]["letterer"]:.2f}</b> / IoU '
            f'{c["metrics"][nm]["iou"]:.2f}' for nm in names
            if c["metrics"][nm].get("letterer") is not None)
        cs.append(f'<div class="card"><h4>{html.escape(c["id"])} · {html.escape(c["src"])}</h4>'
                  f'<img src="{img}" alt=""><div class="m">{stat}</div></div>')

    doc = f"""<title>bubble-placer — placers vs the letterer</title><style>{CSS}</style>
<div class="wrap">
<h1>Placers vs the letterer</h1>
<p class="sub">{n} held-out bubbles on pages no placer was trained on. The ground truth is scored
as if it were a placer — without that, a metric can disagree with the craft it claims to measure
and nothing in the numbers will say so.</p>

<div class="note"><b>What went wrong before this.</b> The earlier headline metric was built from
assumptions — cover no faces, cover no characters, find the flattest spot. Scored against it,
a professional letterer came out worse than a rule that avoids everything. Measured: real
letterers cover characters 23% and faces 12% of a balloon's area, because balloons belong near
whoever is speaking and pages are crowded. And the split by corpus is wide — golden-age letterers
really do avoid figures (char 0.05), the single-artist colour corpus covers them half the time (char 0.49). One global
rule cannot describe both.<br><br>
<b>letterer-like</b> replaces it: where a placement falls in the empirical distribution of real
placements <i>on that corpus</i>. 0.50 is the median real placement. Both failure modes score
low — covering a face on a golden-age page, and refusing to overlap anything on a modern colour
page. The reference is built from training pages only.</div>

<h2>Held-out summary</h2>
{table(summary, names)}

<div class="key">{key}</div>

<h2>By corpus</h2>
{"".join(blocks)}

<h2>Panels</h2>
<p class="sub">Same panel, four placements, with the balloon actually rendered. Left to right:
the letterer's own choice, then each placer.</p>
{"".join(cs)}
</div>"""
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write(doc)


if __name__ == "__main__":
    main()
