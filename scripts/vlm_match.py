"""Which of the figures in this panel is the one the script names.

Used only when a panel holds more than one character. Locating figures is a detector's job —
Magi does it on unlettered art, and a vision model is both slower and vaguer about coordinates.
What a detector cannot do is read "VERA, short black hair, black turtleneck" and point at her,
and that is the whole job here.

Each candidate is cropped and scored on its own rather than shown together with a "which one?"
prompt: asking about a composite invites the model to answer about the composite, and a per-crop
score can be compared and thresholded.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
# The Qwen3-VL ComfyUI graph (AILab_QwenVL_Advanced); override with BP_QWENVL_DIR.
SKILL = os.environ.get("BP_QWENVL_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workflows")
_MODEL_CACHE: list = []


def _vl_candidates() -> list[str]:
    names: list[str] = []
    try:
        with urllib.request.urlopen(COMFY + "/object_info/AILab_QwenVL_Advanced", timeout=30) as r:
            info = json.loads(r.read())["AILab_QwenVL_Advanced"]["input"]
        for grp in ("required", "optional"):
            v = (info.get(grp) or {}).get("model_name")
            if v:
                names = list(v[0])
                break
    except Exception:
        return []
    vl = [n for n in names if "-VL-" in n]
    want = os.environ.get("BP_VLM", "")
    if want in vl:
        vl.remove(want)
        vl.insert(0, want)
    return sorted(vl, key=lambda n: (0 if "8B" in n else 1))


def model_name() -> str:
    """Pick a vision model that this ComfyUI actually has, once per process.

    The name used to be a constant. It stopped existing when the GPU host's model set was rebuilt, every
    graph 400'd, and the matcher fell through to choosing speakers by position — which the golden
    set caught as fourteen wrong speakers across five strips. A name pinned to another machine's
    filesystem is a dependency that breaks without touching this repo, so it is resolved against
    /object_info instead and only falls back to a literal if that cannot be reached.
    """
    if _MODEL_CACHE:
        return _MODEL_CACHE[0]
    want = os.environ.get("BP_VLM", "")
    names: list[str] = []
    try:
        with urllib.request.urlopen(COMFY + "/object_info/AILab_QwenVL_Advanced", timeout=30) as r:
            info = json.loads(r.read())["AILab_QwenVL_Advanced"]["input"]
        for grp in ("required", "optional"):
            v = (info.get(grp) or {}).get("model_name")
            if v:
                names = list(v[0])
                break
    except Exception:
        pass
    pick = ""
    if want and want in names:
        pick = want
    else:
        vl = [n for n in names if "-VL-" in n]
        # Prefer the larger vision model; 4B is measurably vaguer on which figure is which.
        pick = next((n for n in vl if "8B" in n), vl[0] if vl else (want or names[0] if names else ""))
        if want and want not in names:
            print(f"  ! BP_VLM {want!r} is not on this ComfyUI; using {pick!r}", flush=True)
    _MODEL_CACHE.append(pick)
    return pick

PROMPT = ("A character description follows, then a picture of one comic character.\n"
          "DESCRIPTION: {desc}\n"
          "Reply with exactly one line:\n"
          "MATCH: <0-10>   how well the picture fits the description, 10 = certainly this one\n")


def _upload(img: np.ndarray, name: str) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = buf.tobytes()
    b = "----bp" + os.urandom(8).hex()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data
    body += (f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue"
             f"\r\n--{b}--\r\n").encode()
    req = urllib.request.Request(COMFY + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["name"]


def _fill_required(wf: dict, node_id: str) -> None:
    """Add any required input the saved workflow predates, using the node's own default.

    A workflow file is a snapshot of a node's schema, and the node keeps moving: this one grew a
    required `quantization` input, every graph 400'd on validation, and the matcher fell through
    to picking speakers by position. Nothing in this repo changed. Reading the current schema and
    filling what is missing costs one request and removes a whole class of silent outage.
    """
    cls = wf[node_id]["class_type"]
    try:
        with urllib.request.urlopen(COMFY + f"/object_info/{cls}", timeout=30) as r:
            spec = json.loads(r.read())[cls]["input"].get("required") or {}
    except Exception:
        return
    ins = wf[node_id]["inputs"]
    for name, decl in spec.items():
        if name in ins:
            continue
        opts = decl[1] if len(decl) > 1 and isinstance(decl[1], dict) else {}
        if "default" in opts:
            ins[name] = opts["default"]
        elif isinstance(decl[0], list) and decl[0]:
            ins[name] = decl[0][0]
        else:
            print(f"  ! {cls}.{name} is required and has no default", flush=True)


def working_model(image_name: str) -> str:
    """The first vision model on this ComfyUI that actually answers, remembered for the process.

    Presence in the node's dropdown is not availability. On this box one listed model crashes
    inside transformers building its rotary embedding, and another is listed but only partly
    downloaded, so the node tries to fetch the rest from a gated repo and gets a 401. Both fail
    *after* the graph validates, which is why a name check is not enough — the only proof a model
    works is a reply. Candidates are tried in order and the working one is cached; if none reply,
    the caller falls back to position and says so once.
    """
    if _MODEL_CACHE:
        return _MODEL_CACHE[0]
    for cand in _vl_candidates():
        try:
            if _ask(image_name, "Reply with exactly the word BANANA.", model=cand, timeout=180):
                _MODEL_CACHE.append(cand)
                return cand
        except Exception:
            pass
        print(f"  ! {cand} does not run on this ComfyUI", flush=True)
    _MODEL_CACHE.append("")
    return ""


def _ask(image_name: str, prompt: str, timeout: int = 300, model: str = "") -> str:
    with open(os.path.join(SKILL, "qwenvl-image-workflow.json")) as f:
        wf = json.load(f)
    wf["11"]["inputs"]["image"] = image_name
    n = wf["15"]["inputs"]
    n["model_name"] = model or model_name()
    n["custom_prompt"] = prompt
    # Both of these are required or the node replays its previous answer: keep_last_prompt makes
    # it reuse the last prompt, and an unchanged seed lets ComfyUI serve a cached output. Either
    # one produces confident, identical answers for different images.
    _fill_required(wf, "15")
    n["keep_last_prompt"] = False
    n["seed"] = random.randrange(1 << 30)
    n["temperature"] = 0.1
    n["max_tokens"] = 64          # the node rejects anything below 64
    req = urllib.request.Request(COMFY + "/prompt", data=json.dumps({"prompt": wf}).encode(),
                                 headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=30) as r:
            hist = json.loads(r.read())
        if pid in hist:
            for node in hist[pid].get("outputs", {}).values():
                for k in ("text", "string", "STRING"):
                    if k in node:
                        v = node[k]
                        return v[0] if isinstance(v, list) else str(v)
            return ""
        time.sleep(0.4)
    raise TimeoutError(pid)


_WARNED = set()


def score(page: np.ndarray, box, desc: str) -> float | None:
    h, w = page.shape[:2]
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    crop = page[y0:y1, x0:x1]
    if max(crop.shape[:2]) < 320:
        s = 320 / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)),
                          interpolation=cv2.INTER_CUBIC)
    try:
        up = _upload(crop, f"bpm_{os.urandom(4).hex()}.jpg")
        mdl = working_model(up)
        if not mdl:
            raise RuntimeError("no vision model on this ComfyUI answers")
        ans = _ask(up, PROMPT.format(desc=desc), model=mdl)
    except Exception as e:
        # Say so once. Swallowing this silently is how a broken matcher hides behind the
        # positional fallback and looks like a modest accuracy problem instead of an outage.
        key = type(e).__name__
        if key not in _WARNED:
            _WARNED.add(key)
            print(f"  ! speaker matching unavailable ({key}: {str(e)[:120]})", flush=True)
        return None
    m = re.search(r"MATCH\s*:\s*(\d+(?:\.\d+)?)", ans, re.I)
    return float(m.group(1)) if m else None


def best_match(page: np.ndarray, boxes: list, desc: str, min_score: float = 5.0,
               min_margin: float = 1.0) -> int | None:
    """Index of the best-fitting figure, or None when the model cannot separate them.

    Returning None on a tie is deliberate: a confident wrong speaker puts the tail on the wrong
    face, which is worse than falling back to position, so an ambiguous answer should decline.
    """
    scores = [score(page, b, desc) for b in boxes]
    got = [(s, i) for i, s in enumerate(scores) if s is not None]
    if not got:
        return None
    got.sort(reverse=True)
    if got[0][0] < min_score:
        return None
    if len(got) > 1 and got[0][0] - got[1][0] < min_margin:
        return None
    return got[0][1]


HEAD_PROMPT = ("Locate the head of {desc}. Reply only with its bounding box as "
               "[x1, y1, x2, y2] in 0-1000 normalized coordinates.")


def locate_head(page: np.ndarray, desc: str, tries: int = 3) -> list[float] | None:
    """Page-pixel box of the described character's head, or None.

    The face detector is trained on human faces; an octopus in glasses is invisible to it, so a
    speaker like that falls back to the top 45% of its figure rectangle — and a figure whose arms
    span the frame makes that band the top half of the page. Qwen3-VL grounds a described head
    directly. The node sometimes answers a grounding prompt with a caption instead of a box, so
    the reply is parsed, not trusted, and re-asked when no box is in it.
    """
    h, w = page.shape[:2]
    try:
        up = _upload(page, f"bph_{os.urandom(4).hex()}.jpg")
        mdl = working_model(up)
        if not mdl:
            return None
        for _ in range(tries):
            ans = _ask(up, HEAD_PROMPT.format(desc=desc), model=mdl)
            m = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", ans or "")
            if not m:
                continue
            x0, y0, x1, y1 = (float(g) / 1000.0 for g in m.groups())
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                continue
            return [x0 * w, y0 * h, x1 * w, y1 * h]
    except Exception as e:
        key = "head:" + type(e).__name__
        if key not in _WARNED:
            _WARNED.add(key)
            print(f"  ! head grounding unavailable ({key}: {str(e)[:120]})", flush=True)
    return None
