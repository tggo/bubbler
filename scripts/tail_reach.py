"""How far aimed tails stop from the speaker's mouth, over stored service requests.

    python3 scripts/tail_reach.py <history_dir> [--last N] > out.json

Per aimed balloon (placer ack): distance tail end -> speaker point in face widths, whether the
end lies inside ANY detected (unpadded) face box, and the balloon centre (to see placement moved).
Run the same history through two code trees to compare before/after.
"""
import argparse, glob, hashlib, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BP_DEVICE", "cpu")
import cv2, numpy as np
from PIL import Image
from bubble_placer import panel

ap = argparse.ArgumentParser(); ap.add_argument("hist"); ap.add_argument("--last", type=int, default=0)
a = ap.parse_args()
seen, rows = set(), []
dirs = sorted(glob.glob(os.path.join(a.hist, "*", "*")), reverse=True)
for d in dirs:
    inp = (glob.glob(d + "/input.*") or [None])[0]
    if not inp or not os.path.exists(d + "/script.json"):
        continue
    key = hashlib.md5(open(inp, "rb").read() + open(d + "/script.json", "rb").read()).hexdigest()
    if key in seen:
        continue
    seen.add(key)
    sc = json.load(open(d + "/script.json"))
    if sc.get("placer", "ack") != "ack" or not sc.get("lines"):
        continue
    im = Image.open(inp).convert("RGB")
    pm = d + "/person_mask.png"
    people = np.array(Image.open(pm).convert("L")) if os.path.exists(pm) else False
    try:
        _, lay = panel.letter_panel(im, sc["lines"], font=sc.get("font"), size=sc.get("size", 40.0),
                                    avoid=sc.get("avoid"), people=people)
    except Exception as e:
        print(d, "ERR", e, file=sys.stderr); continue
    raw = [r for _, r in panel.detect(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))]
    pad = panel.FACE_PAD
    faces = [(r[0] + (r[2] - r[0]) * pad / (1 + 2 * pad), r[1] + (r[3] - r[1]) * pad / (1 + 2 * pad),
              r[2] - (r[2] - r[0]) * pad / (1 + 2 * pad), r[3] - (r[3] - r[1]) * pad / (1 + 2 * pad)) for r in raw]
    for ln, b, sp in zip(sc["lines"], lay["balloons"], lay["speakers"]):
        if not sp or not b.get("tail") or ln.get("object") or b["kind"] in ("free", "narration"):
            continue
        own = min(faces, key=lambda f: math.dist(((f[0] + f[2]) / 2, (f[1] + f[3]) / 2), sp), default=None)
        fw = (own[2] - own[0]) if own else 1.0
        t = b.get("tail_drawn") or b["tail"]   # the end actually drawn, when the layout says
        inside = any(f[0] <= t[0] <= f[2] and f[1] <= t[1] <= f[3] for f in faces)
        rows.append({"req": d, "at": b["at"], "fw": fw, "dist": math.dist(t, sp), "dist_fw": math.dist(t, sp) / fw,
                     "near": math.dist(b["at"], sp) / fw, "inside_face": inside})
    if a.last and len(seen) >= a.last:
        break
print(json.dumps(rows))
