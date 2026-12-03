"""Self-contained dark HTML report: the numbers, then the panels to argue with.

Images are base64-inlined so the file can be opened anywhere / sent to a phone.
"""
from __future__ import annotations

import base64
import html
import os

CSS = """
:root{--bg:#12100e;--panel:#1b1815;--line:#2e2823;--fg:#ece5db;--dim:#a2988a;
      --accent:#e0a45e;--good:#7fbf7f;--bad:#e07a7a;--pred:#d76fd7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:36px 20px 80px}
h1{font-size:30px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:20px;margin:44px 0 12px;padding-top:18px;border-top:1px solid var(--line)}
.sub{color:var(--dim);margin:0 0 28px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
tr.best td{background:rgba(224,164,94,.09)}
td.k{color:var(--accent);font-weight:600}
.scroll{overflow-x:auto}
.legend{display:flex;gap:18px;flex-wrap:wrap;color:var(--dim);font-size:13px;margin:10px 0 0}
.legend b{font-weight:600}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
      padding:14px;margin:16px 0}
.card h3{margin:0 0 10px;font-size:14px;color:var(--dim);font-weight:600;
         font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
figure{margin:0}
figure img{width:100%;border-radius:7px;display:block;background:#000}
figcaption{color:var(--dim);font-size:12px;margin-top:6px}
.m{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--dim)}
.m .v{color:var(--fg)}
.note{background:var(--panel);border-left:3px solid var(--accent);border-radius:0 8px 8px 0;
      padding:12px 16px;margin:18px 0;color:var(--dim)}
.note b{color:var(--fg)}
.warn{color:var(--accent)}
@media (prefers-color-scheme:light){
  :root{--bg:#faf7f2;--panel:#fff;--line:#e6ded2;--fg:#221d18;--dim:#6d6257}
}
"""

ROW_KEYS = [
    ("letterer", "letterer-like ↑",
     "headline: where this falls in the real letterer distribution for this corpus (GT median = 0.50)"),
    ("pct", "percentile ↑", "headline: rank among all legal positions on this panel — random = 0.50"),
    ("craft", "craft ↑", "absolute: would a letterer sign this off (saturates on easy panels)"),
    ("order_ok", "order ↑", "reading tempo: is this line reached after the previous one"),
    ("occ", "Occ ↓", "PosterLayout occlusion: mean saliency under the balloon"),
    ("rea", "Rea ↓", "PosterLayout readability: mean image gradient under the balloon"),
    ("clean_rate", "clean ↑", "share with no face/sibling/overflow error"),
    ("face_occl", "face ↓", "fraction of bubble over a head"),
    ("char_occl", "char ↓", "fraction over any character"),
    ("sibling_overlap", "sibling ↓", "overlap with other bubbles"),
    ("containment", "inside ↑", "fraction of bubble inside the panel"),
    ("art_energy", "art ↓", "edge energy covered"),
    ("iou", "IoU ↑", "vs the real letterer (secondary — many spots are valid)"),
    ("decoy_hit", "decoy ↓", "IoU with fake inpainted rects = artifact cheating"),
    ("tail_err", "tail ↓", "tail tip error, panel diagonals"),
]

HIGHER_BETTER = {"letterer", "pct", "craft", "order_ok", "clean_rate", "containment", "iou"}


THUMB_W = 460  # the report is meant to be sent around; full-res crops made it a 50 MB file


def _b64(path: str) -> str:
    """Inline a JPEG, downscaled to display width. Keeps a 300-panel report a few MB."""
    if not path or not os.path.exists(path):
        return ""
    try:
        import cv2
        im = cv2.imread(path)
        if im is not None and im.shape[1] > THUMB_W:
            h = round(im.shape[0] * THUMB_W / im.shape[1])
            im = cv2.resize(im, (THUMB_W, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    except Exception:
        pass
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def _fig(path: str, cap: str) -> str:
    src = _b64(path)
    if not src:
        return ""
    return f'<figure><img src="{src}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}</figcaption></figure>'


def _table(summary: dict, names: list[str], hints: bool = True) -> str:
    head = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    rows = []
    for key, label, hint in ROW_KEYS:
        vals = [summary[n].get(key) for n in names]
        nums = [v for v in vals if v is not None]
        if not nums:
            continue
        best = max(nums) if key in HIGHER_BETTER else min(nums)
        cells = "".join(
            f'<td class="{"k" if v == best else ""}">{"—" if v is None else f"{v:.3f}"}</td>'
            for v in vals)
        cap = f'{label}<div class="m">{html.escape(hint)}</div>' if hints else label
        rows.append(f"<tr><td>{cap}</td>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr><th>metric</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def build(res: dict, out_dir: str, out_html: str, title: str = "bubble-placer — eval") -> str:
    summary: dict = res["summary"]
    names = list(summary)
    vis = os.path.join(out_dir, "vis")
    n = summary[names[0]].get("n", 0) if names else 0

    by_source = res.get("by_source") or {}
    meta = res.get("sources") or {}
    src_html = ""
    if by_source:
        blocks = []
        for src, s in by_source.items():
            cnt = s[names[0]].get("n", 0)
            info = meta.get(src, {})
            flags = []
            if not info.get("diverse", True):
                flags.append('<span class="warn">one artist &mdash; not a generalisation claim</span>')
            if not info.get("headline", True):
                flags.append('<span class="warn">excluded from the headline</span>')
            if not info.get("showable", True):
                flags.append('<span class="warn">art shown as edge map only</span>')
            blocks.append(
                f'<h3 style="margin:22px 0 6px;font-size:15px">'
                f'{html.escape(info.get("label", src))} <span class="m">({cnt} bubbles)</span></h3>'
                f'<div class="m" style="margin-bottom:8px">{html.escape(info.get("note",""))}'
                + ("".join(" &middot; " + f for f in flags)) + "</div>"
                + _table(s, names, hints=False))
        src_html = ('<h2>By source</h2><p class="sub">The headline above counts only the target '
                    'domains. Each corpus below letters differently &mdash; and two of them are a '
                    'single artist, where a score measures how well we match that artist rather '
                    'than how well the task is solved.</p>' + "".join(blocks))

    # per-sample cards
    cards = []
    for s in res["samples"]:
        if not s.get("visual"):
            continue
        raw_src = s.get("raw_shown")
        figs = [_fig(raw_src, "original crop (bubbles intact)") if raw_src else "",
                _fig(os.path.join(vis, f'{s["id"]}__gt.jpg'), "cleaned art + ground truth"),
                _fig(os.path.join(vis, f'{s["id"]}__cost.jpg'), "heuristic cost surface")]
        for name in names:
            figs.append(_fig(os.path.join(vis, f'{s["id"]}__{name}__overlay.jpg'), f"{name}: GT vs pred"))
            figs.append(_fig(os.path.join(vis, f'{s["id"]}__{name}__render.jpg'), f"{name}: rendered"))
        figs = [f for f in figs if f]
        if not figs:
            continue
        stats = " · ".join(
            f'{name} <span class="v">craft {s["placers"][name]["metrics"]["craft"]:.2f}</span>'
            f' / IoU {s["placers"][name]["metrics"]["iou"]:.2f}'
            for name in names)
        cards.append(
            f'<div class="card"><h3>{html.escape(s["id"])} · {s["w"]}×{s["h"]}</h3>'
            f'<div class="grid">{"".join(figs)}</div>'
            f'<div class="m" style="margin-top:10px">{stats}</div></div>')

    return f"""<title>{html.escape(title)}</title><style>{CSS}</style>
<div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="sub">{n} bubbles · {html.escape(", ".join(by_source) or "golden-age comics")} · Magiv2 auto-labels on the GPU host + Manga109-s human GT</p>

<div class="note"><b>How to read this.</b> The label is the real letterer's bubble position, so
IoU measures agreement with one valid answer out of several — it is reported, not optimised.
<b>craft</b> is the headline: it penalises the errors a letterer would actually send back
(covering a face, overlapping another bubble, spilling out of the panel, burying detailed art).
<b>decoy</b> is the anti-cheat control: fake rectangles are inpainted into every panel through the
same code path as the erased bubbles, so a placer that scores well by finding inpainting artifacts
shows up here.</div>

<h2>Summary</h2>
{_table(summary, names)}

{src_html}

<h2>Panels</h2>
<div class="legend">
  <span><b style="color:var(--good)">green</b> ground truth</span>
  <span><b style="color:var(--pred)">magenta</b> prediction</span>
  <span><b style="color:#ffa028">orange</b> characters (thick = speaker)</span>
  <span><b style="color:#8c8c8c">grey</b> decoys</span>
</div>
{"".join(cards)}
</div>"""
