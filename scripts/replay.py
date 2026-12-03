"""Replay stored service requests through the current code: one HTML page, stored output vs now.

    python3 scripts/replay.py <history_dir> <out_dir> [--last N] [--rated] [--set ack.BUSY_W=3 ...]

--rated keeps only entries with a review.json (rating/comment shown next to each row). The person
mask comes from ComfyUI at BP_COMFY (e.g. http://127.0.0.1:8188 from the Mac).

<history_dir> is a copy of the service host's ~/bubble-placer-svc/history. Requests with the same image and
script are replayed once (the newest). --set overrides placer weights for tuning.
"""
import argparse, html, base64, glob, hashlib, io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BP_DEVICE", "cpu")
from PIL import Image
from bubble_placer.panel import letter_panel
from bubble_placer import ack

ap = argparse.ArgumentParser()
ap.add_argument("hist"); ap.add_argument("out")
ap.add_argument("--last", type=int, default=0)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--rated", action="store_true")
a = ap.parse_args()
for kv in a.set:
    k, v = kv.split("="); setattr(ack, k.split(".")[1], float(v))

seen, todo = set(), []
for d in sorted(glob.glob(os.path.join(a.hist, "*", "*")), reverse=True):
    inp = (glob.glob(d + "/input.*") or [None])[0]
    if not inp or not os.path.exists(d + "/output.png"):
        continue
    if a.rated and not os.path.exists(d + "/review.json"):
        continue
    key = hashlib.md5(open(inp, "rb").read() + open(d + "/script.json", "rb").read()).hexdigest()
    if key not in seen:
        seen.add(key); todo.append((d, inp))
todo = todo[: a.last] if a.last else todo

def b64(im, w=420):
    im = im.convert("RGB"); im.thumbnail((w, w * 2)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()

os.makedirs(a.out, exist_ok=True)
rows = []
for d, inp in todo:
    sc = json.load(open(d + "/script.json"))
    try:
        out, lay = letter_panel(Image.open(inp), sc.get("lines", []), sc.get("placer", "ack"), sc.get("font"),
                              float(sc.get("size", 40)), sc.get("avoid"))
    except Exception as e:
        print(d, "error", e); continue
    rev = json.load(open(d + "/meta.json")).get("revision", "?")
    rv = json.load(open(d + "/review.json")) if os.path.exists(d + "/review.json") else {}
    tag = {"good": "👍", "bad": "👎"}.get(rv.get("rating"), "")
    note = html.escape(rv.get("comment") or "")
    rows.append(f'<tr><td>{os.path.relpath(d, a.hist)}<br><small>{rev}</small><br>{tag} {note}'
                f'<br><small>mask: {lay.get("person_mask")}</small></td>'
                f'<td><img src="data:image/jpeg;base64,{b64(Image.open(d + "/output.png"))}"></td>'
                f'<td><img src="data:image/jpeg;base64,{b64(out)}"></td></tr>')
html = ('<!doctype html><meta charset=utf-8><title>bubble replay</title><style>body{background:#16181c;color:#ddd;'
        'font:14px system-ui}td{vertical-align:top;padding:6px}img{max-width:420px;border-radius:6px}</style>'
        f'<h2>replay: stored output vs now ({" ".join(a.set) or "defaults"})</h2>'
        '<table><tr><th></th><th>було</th><th>зараз</th></tr>' + "".join(rows) + '</table>')
open(os.path.join(a.out, "index.html"), "w").write(html)
print(len(rows), "panels ->", os.path.join(a.out, "index.html"))
