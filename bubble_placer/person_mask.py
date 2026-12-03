"""Person silhouettes from SAM3 ("person" text grounding) on the local ComfyUI.

Bodies used to be guessed from the face box (a strip under the head, a bit wider). That misses a
standing figure's legs and covers floor under a lying one (Paris panel, 2026-11-23). SAM3 runs in
ComfyUI on the same box; when ComfyUI is down or busy we return None and the caller falls back to
the old guess.

    mask = person_mask(pil_image)   # uint8 HxW, 255 = person, or None
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request
import uuid

import numpy as np
from PIL import Image

COMFY = os.environ.get("BP_COMFY", "http://127.0.0.1:8188")
# "person" alone missed a standing woman on the Paris panel (2026-11-23); "woman" found her
PROMPTS = ("person", "woman")
CKPT = "sam3.1_multiplex_fp16.safetensors"   # ComfyUI core SAM3 nodes (comfy_extras.nodes_sam3)
TIMEOUT = float(os.environ.get("BP_MASK_TIMEOUT", "20"))


def _post(path: str, data: bytes, ctype: str):
    req = urllib.request.Request(COMFY + path, data, {"Content-Type": ctype})
    return json.load(urllib.request.urlopen(req, timeout=10))


def _get(path: str) -> bytes:
    return urllib.request.urlopen(COMFY + path, timeout=10).read()


def person_mask(im: Image.Image, threshold: float = 0.4) -> np.ndarray | None:
    try:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "PNG")
        name = f"bp_{uuid.uuid4().hex[:12]}.png"
        bnd = uuid.uuid4().hex
        body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                f'Content-Type: image/png\r\n\r\n').encode() + buf.getvalue() + \
               f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n'.encode()
        _post("/upload/image", body, "multipart/form-data; boundary=" + bnd)
        wf = {"1": {"class_type": "LoadImage", "inputs": {"image": name}},
              "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}}}
        for n, text in enumerate(PROMPTS):   # one text per pass; masks are merged below
            wf[f"t{n}"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": text}}
            wf[f"d{n}"] = {"class_type": "SAM3_Detect", "inputs": {"model": ["2", 0], "image": ["1", 0],
                                                                  "conditioning": [f"t{n}", 0], "threshold": threshold,
                                                                  "refine_iterations": 2, "individual_masks": False}}
            wf[f"i{n}"] = {"class_type": "MaskToImage", "inputs": {"mask": [f"d{n}", 0]}}
            wf[f"p{n}"] = {"class_type": "PreviewImage", "inputs": {"images": [f"i{n}", 0]}}  # temp/, not output/
        pid = _post("/prompt", json.dumps({"prompt": wf}).encode(), "application/json")["prompt_id"]
        end = time.time() + TIMEOUT
        while time.time() < end:
            h = json.loads(_get("/history/" + pid))
            if pid in h:
                break
            time.sleep(0.25)
        else:
            return None
        imgs = [o for v in h[pid].get("outputs", {}).values() for o in v.get("images", [])]
        w, ht = im.size
        out = np.zeros((ht, w), np.uint8)
        for o in imgs:   # one union mask per prompt; merged here
            raw = _get(f"/view?filename={o['filename']}&subfolder={o['subfolder']}&type={o['type']}")
            m = Image.open(io.BytesIO(raw)).convert("L").resize((w, ht))
            out = np.maximum(out, (np.array(m) > 127).astype(np.uint8) * 255)
        return out if h[pid].get("status", {}).get("status_str") == "success" else None
    except Exception:
        return None
