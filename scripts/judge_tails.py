#!/usr/bin/env python3
"""Ask a vision model whether the tail points at whoever is speaking.

    python3 scripts/judge_tails.py [--n 40] [--model Qwen3-VL-8B-Instruct-Abliterated]

Why this exists. `tail_err` is measured against Magi's detected tail, which only exists on
34-81% of samples depending on the corpus, and even where it exists it is a *detection*, not a
judgement. Worse, all placers share one geometric tail rule, so tail_err only ever reports how
close the balloon landed to the right speaker — it cannot see a tail aimed at the wrong person,
which is the failure that actually matters.

So: render one tile per placer, hand it to a VLM, and ask the question a reader would ask. The
model never sees which placer produced which tile, and the tiles are shuffled per sample, so it
cannot learn an order.

This is a judge, not an oracle. It is reported with its own control: the ground truth is judged
alongside the placers, so if the judge scores the real letterer poorly, the judge is what needs
fixing.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from bubble_placer.placers.base import tail_for            # noqa: E402
from bubble_placer.placers.heuristic import REGISTRY       # noqa: E402
from bubble_placer.render import draw_bubble               # noqa: E402
from bubble_placer.schema import Placement, load_samples   # noqa: E402
from bubble_placer.sources import source_of                # noqa: E402
from train_heatmap import split                            # noqa: E402

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
# The Qwen3-VL ComfyUI graph (AILab_QwenVL_Advanced); override with BP_QWENVL_DIR.
SKILL = os.environ.get("BP_QWENVL_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workflows")
OUT = os.path.join(ROOT, "variants", "judge")

# A red circle is drawn at the tail tip and the tile is upscaled 2x. Without the marker the tail
# is a few pixels of white triangle and the model answers "unclear" every time; with it, the
# model refers to the circle unprompted, so it is genuinely attending to the right place.
PROMPT = (
    "A speech balloon has been placed on this comic panel. The RED CIRCLE marks the point its "
    "tail aims at.\n"
    "Answer in exactly this format and add nothing else:\n"
    "SPEAKER_VISIBLE: yes|no   (is any character visible who could be speaking?)\n"
    "AT_TIP: head|body|background|other   (what is at the red circle?)\n"
    "BALLOON_BLOCKS: yes|no   (does the balloon cover a face?)\n"
)


def upload(path: str, name: str) -> str:
    import mimetypes
    with open(path, "rb") as f:
        data = f.read()
    b = "----bp" + os.urandom(8).hex()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: {mimetypes.guess_type(name)[0] or 'image/png'}\r\n\r\n").encode()
    body += data + f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(COMFY + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["name"]


def ask(image_name: str, model: str, prompt: str, timeout: int = 600) -> str:
    with open(os.path.join(SKILL, "qwenvl-image-workflow.json")) as f:
        wf = json.load(f)
    wf["11"]["inputs"]["image"] = image_name
    n15 = wf["15"]["inputs"]
    n15["model_name"] = model
    n15["custom_prompt"] = prompt
    # Two traps, both of which silently return the *previous* answer instead of judging this
    # image — the failure looks like "the model can't see the tail" rather than like a bug:
    #   keep_last_prompt=True makes the node reuse the last prompt and ignore custom_prompt;
    #   an unchanged seed lets ComfyUI serve the cached node output.
    # Verified by asking for the literal word BANANA: ignored with either, obeyed with both fixed.
    n15["keep_last_prompt"] = False
    n15["seed"] = random.randrange(1 << 30)
    n15["temperature"] = 0.1        # a judge should not be creative
    n15["max_tokens"] = 96
    req = urllib.request.Request(COMFY + "/prompt", data=json.dumps({"prompt": wf}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        pid = json.loads(r.read())["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=30) as r:
            hist = json.loads(r.read())
        if pid in hist:
            for node in hist[pid].get("outputs", {}).values():
                for key in ("text", "string", "STRING"):
                    if key in node:
                        v = node[key]
                        return v[0] if isinstance(v, list) else str(v)
            return ""
        time.sleep(1.0)
    raise TimeoutError(pid)


def parse(ans: str) -> dict:
    out = {}
    for key, alts in (("SPEAKER_VISIBLE", "yes|no"), ("AT_TIP", "head|body|background|other"),
                      ("BALLOON_BLOCKS", "yes|no")):
        m = re.search(rf"{key}\s*:\s*({alts})", ans, re.I)
        out[key] = m.group(1).lower() if m else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--model", default="Qwen3-VL-8B-Instruct-Abliterated")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    _, va = split(load_samples("data/samples.json"))
    # Only panels where a speaker was associated at all — elsewhere there is no tail to judge,
    # and asking would measure Magi's recall rather than the placement.
    cand = [s for s in va if s.speaker]
    rng = random.Random(0)
    rng.shuffle(cand)
    picks = cand[:a.n]

    placers = {n: REGISTRY[n]() for n in ("heuristic", "hybrid", "heatmap") if n in REGISTRY}
    tally = collections.defaultdict(collections.Counter)
    rows = []

    for i, s in enumerate(picks, 1):
        art = cv2.imread(s.art_path)
        if art is None:
            continue
        preds = {"GROUND TRUTH": Placement(
            box=list(s.gt_box),
            tail=tuple(s.gt_tail) if s.gt_tail else tail_for(s.gt_box, s.speaker))}
        preds.update({n: p.place(s, art) for n, p in placers.items()})

        names = list(preds)
        rng.shuffle(names)          # judge must not learn a fixed order
        rec = {"id": s.id, "src": source_of(s.id).key, "verdicts": {}}
        for n in names:
            tile = draw_bubble(art, preds[n].box, "SO THIS IS WHERE THE BUBBLE GOES.",
                               preds[n].tail)
            if preds[n].tail:
                r = max(6, int(0.03 * min(tile.shape[:2])))
                cv2.circle(tile, (int(preds[n].tail[0]), int(preds[n].tail[1])), r, (0, 0, 255), 3)
            tile = cv2.resize(tile, (tile.shape[1] * 2, tile.shape[0] * 2),
                              interpolation=cv2.INTER_CUBIC)
            f = os.path.join(OUT, f"{s.id}__{n.replace(' ', '_')}.jpg")
            cv2.imwrite(f, tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            try:
                v = parse(ask(upload(f, os.path.basename(f)), a.model, PROMPT))
            except Exception as e:
                print(f"  ! {s.id} {n}: {type(e).__name__}", flush=True)
                continue
            rec["verdicts"][n] = v
            if v["SPEAKER_VISIBLE"] == "yes" and v["AT_TIP"]:
                tally[n]["judged"] += 1
                tally[n]["tail_ok"] += v["AT_TIP"] == "head"
                tally[n]["on_person"] += v["AT_TIP"] in ("head", "body")
                tally[n]["blocks"] += v["BALLOON_BLOCKS"] == "yes"
        rows.append(rec)
        print(f"  {i}/{len(picks)}", flush=True)

    json.dump({"model": a.model, "rows": rows}, open(os.path.join(OUT, "verdicts.json"), "w"),
              indent=1)
    print(f"\nVLM judge ({a.model}), panels where it saw a possible speaker:")
    print(f"{'placer':<14}{'judged':>8}{'tip on head':>13}{'tip on person':>15}{'covers face':>13}")
    for n, c in sorted(tally.items()):
        j = max(1, c["judged"])
        print(f"{n:<14}{c['judged']:>8}{c['tail_ok']/j:>13.2f}"
              f"{c['on_person']/j:>15.2f}{c['blocks']/j:>13.2f}")


if __name__ == "__main__":
    main()
