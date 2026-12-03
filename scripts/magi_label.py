#!/usr/bin/env python3
"""Auto-label comic pages with Magiv2. RUNS ON THE GPU HOST, standalone (no bubble_placer import).

Magi gives us, per page, exactly the four things this project needs:
  panels, text boxes (= where a real letterer put a bubble), character boxes,
  and text->character association (= who is speaking).

That association is the expensive part of comic annotation, and it is why we auto-label
instead of applying for Manga109: the labels are free and the corpus can be any comic.

Usage (on the GPU host):
    /path/to/comfy/venv/bin/python magi_label.py <pages_dir> <out_dir> [batch]

Writes <out_dir>/<page_stem>.json and a _status.json so the Mac side can poll one short ssh.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

# The GPU host may be shared: ComfyUI idles with a model cache and ai-toolkit training jobs can hold 26 GB.
# Fragmented allocation is what actually kills this job, so ask torch for expandable segments
# before torch is imported anywhere.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MAXSIDE = int(os.environ.get("MAGI_MAXSIDE", 1400))  # detection resolution; 4k pages blow VRAM
COMFY = os.environ.get("COMFY", "http://127.0.0.1:8188")


def free_comfy():
    """Drop ComfyUI's model cache (~2 GB). Best-effort; it reloads on its next generation."""
    try:
        req = urllib.request.Request(
            COMFY + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20)
        print("freed ComfyUI VRAM cache", flush=True)
    except Exception as e:
        print(f"(could not free ComfyUI: {e})", flush=True)


TALL = float(os.environ.get("MAGI_TALL_ASPECT", 2.0))  # h/w beyond which we window instead of shrink


def shrink(arr, maxside=MAXSIDE):
    """Downscale for detection; return the scale factors back to full-res page space."""
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= maxside:
        return arr, 1.0, 1.0
    nw, nh = int(round(w * maxside / m)), int(round(h * maxside / m))
    return np.array(Image.fromarray(arr).resize((nw, nh))), w / nw, h / nh


def windows(h: int, w: int, overlap: float = 0.25):
    """Vertical sliding windows for a webtoon strip.

    A 720x2500 scroll chunk shrunk to fit maxside=1400 becomes 403x1400 — lettering drops to a
    few pixels tall and detection collapses. Windows of roughly square aspect keep the strip at
    native resolution; the overlap exists so a balloon straddling a cut is still seen whole in
    one of the two windows.
    """
    wh = int(w * 1.3)
    if h <= wh:
        return [(0, h)]
    step = max(1, int(wh * (1 - overlap)))
    ys = list(range(0, max(1, h - wh + 1), step))
    if ys[-1] + wh < h:
        ys.append(h - wh)
    return [(y, min(h, y + wh)) for y in ys]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_boxes(boxes, thr=0.35):
    """Greedy NMS over window seams. Returns kept boxes and the index map old->new."""
    order = sorted(range(len(boxes)), key=lambda i: -( (boxes[i][2]-boxes[i][0]) * (boxes[i][3]-boxes[i][1]) ))
    kept, remap = [], {}
    for i in order:
        hit = next((k for k, kb in enumerate(kept) if _iou(boxes[i], kb) > thr), None)
        if hit is None:
            remap[i] = len(kept)
            kept.append(boxes[i])
        else:
            remap[i] = hit
    return kept, remap


def predict_tall(model, torch, full):
    """Run Magi down a tall strip window by window and stitch the result into strip coordinates.

    Associations are index pairs into the per-window box lists, so they must be remapped through
    the NMS index map — otherwise a merged duplicate silently reassigns a line to the wrong
    speaker, which is worse than having no speaker at all.
    """
    H, W = full.shape[:2]
    acc = {"panels": [], "texts": [], "characters": [], "tails": [],
           "associations": [], "text_tail": [], "essential": []}
    for (y0, y1) in windows(H, W):
        win = full[y0:y1]
        try:
            with torch.no_grad():
                r = model.predict_detections_and_associations([win])[0]
        except Exception as e:
            print(f"  ! window {y0}-{y1}: {type(e).__name__}", flush=True)
            torch.cuda.empty_cache()
            continue

        def lift(bs):
            return [[float(b[0]), float(b[1]) + y0, float(b[2]), float(b[3]) + y0] for b in bs]

        t0, c0, tl0 = len(acc["texts"]), len(acc["characters"]), len(acc["tails"])
        texts, chars, tails = lift(r.get("texts") or []), lift(r.get("characters") or []), lift(r.get("tails") or [])
        acc["panels"] += lift(r.get("panels") or [])
        acc["texts"] += texts
        acc["characters"] += chars
        acc["tails"] += tails
        ess = list(r.get("is_essential_text") or [True] * len(texts))
        acc["essential"] += ess + [True] * (len(texts) - len(ess))
        acc["associations"] += [[int(a[0]) + t0, int(a[1]) + c0]
                                for a in (r.get("text_character_associations") or [])]
        acc["text_tail"] += [[int(a[0]) + t0, int(a[1]) + tl0]
                             for a in (r.get("text_tail_associations") or [])]

    texts, tmap = merge_boxes(acc["texts"])
    chars, cmap = merge_boxes(acc["characters"])
    tails, lmap = merge_boxes(acc["tails"])
    panels, _ = merge_boxes(acc["panels"], thr=0.5)

    ess = [True] * len(texts)
    for i, e in enumerate(acc["essential"][:len(acc["texts"])]):
        j = tmap.get(i)
        if j is not None and not e:
            ess[j] = False   # any window calling it non-dialogue wins; SFX is what we must exclude

    assoc = sorted({(tmap[a], cmap[b]) for a, b in acc["associations"]
                    if a in tmap and b in cmap})
    t2t = sorted({(tmap[a], lmap[b]) for a, b in acc["text_tail"]
                  if a in tmap and b in lmap})
    return {"panels": panels, "texts": texts, "characters": chars, "tails": tails,
            "text_character_associations": [list(x) for x in assoc],
            "text_tail_associations": [list(x) for x in t2t],
            "is_essential_text": ess}


def main():
    pages_dir, out_dir = sys.argv[1], sys.argv[2]
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(out_dir, exist_ok=True)

    names = sorted(f for f in os.listdir(pages_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    todo = [n for n in names if not os.path.exists(os.path.join(out_dir, os.path.splitext(n)[0] + ".json"))]
    status = os.path.join(out_dir, "_status.json")

    def write_status(**kw):
        with open(status, "w") as f:
            json.dump({"total": len(names), "todo": len(todo), **kw}, f)

    write_status(stage="loading", done=0)
    if not todo:
        write_status(stage="done", done=0)
        return

    free_comfy()
    import torch
    from transformers import AutoModel

    t0 = time.time()
    model = AutoModel.from_pretrained("ragavsachdeva/magiv2", trust_remote_code=True).eval()
    # the GPU host's GPU is shared with LoRA training; if there is no room, label on CPU rather than fail.
    # Magi is a small DETR — CPU is ~20x slower but this is a one-off labelling pass.
    device = os.environ.get("MAGI_DEVICE", "").strip()
    if not device:
        free = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0
        device = "cuda" if free > 4.5 else "cpu"
        print(f"{free:.1f} GB free on GPU -> {device}", flush=True)
    try:
        model = model.to(device)
    except Exception as e:
        print(f"! {device} failed ({e}); falling back to cpu", flush=True)
        device = "cpu"
        model = model.to("cpu")
    print(f"loaded magiv2 on {device} in {time.time()-t0:.0f}s", flush=True)

    done = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        fulls, smalls, scales = [], [], []
        for n in chunk:
            arr = np.array(Image.open(os.path.join(pages_dir, n)).convert("L").convert("RGB"))
            s, sx, sy = shrink(arr)
            fulls.append(arr)
            smalls.append(s)
            scales.append((sx, sy))
        # Per-page prediction (not chapter-wide): these pages come from many different books, so
        # cross-page character matching would be meaningless — and it is the slow part.
        # On OOM (the GPU is shared) fall back to one page at a time before giving up on the batch.
        def predict(imgs):
            with torch.no_grad():
                return model.predict_detections_and_associations(imgs)

        try:
            res = predict(smalls)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  batch {i}: OOM — retrying page-by-page", flush=True)
            res = []
            for s in smalls:
                try:
                    res += predict([s])
                except Exception as e:
                    torch.cuda.empty_cache()
                    print(f"  ! page dropped: {type(e).__name__}", flush=True)
                    res.append({})  # keep alignment with `chunk`
        except Exception as e:
            print(f"! batch {i}: {e}", flush=True)
            continue

        for n, r, full, (sx, sy) in zip(chunk, res, fulls, scales):
            H, W = full.shape[:2]
            if H > W * TALL:
                r = predict_tall(model, torch, full)
                sx = sy = 1.0

            def up(b):  # detection space -> full-res page space
                return [round(b[0] * sx, 1), round(b[1] * sy, 1), round(b[2] * sx, 1), round(b[3] * sy, 1)]

            rec = {
                "page": n,
                "width": W,
                "height": H,
                "panels": [up([float(v) for v in b]) for b in (r.get("panels") or [])],
                "texts": [up([float(v) for v in b]) for b in (r.get("texts") or [])],
                "characters": [up([float(v) for v in b]) for b in (r.get("characters") or [])],
                # bubble tails, detected as their own class — GT for where the tail points
                "tails": [up([float(v) for v in b]) for b in (r.get("tails") or [])],
                # [text_index, character_index] pairs — the speaker labels
                "associations": [[int(a[0]), int(a[1])] for a in (r.get("text_character_associations") or [])],
                "text_tail": [[int(a[0]), int(a[1])] for a in (r.get("text_tail_associations") or [])],
                # False for SFX / signage / narration boxes — we only place real dialogue bubbles
                "is_essential_text": [bool(v) for v in (r.get("is_essential_text") or [])],
            }
            with open(os.path.join(out_dir, os.path.splitext(n)[0] + ".json"), "w") as f:
                json.dump(rec, f)
            done += 1
        write_status(stage="labeling", done=done, elapsed=round(time.time() - t0))
        print(f"{done}/{len(todo)}", flush=True)

    write_status(stage="done", done=done, elapsed=round(time.time() - t0))


if __name__ == "__main__":
    main()
