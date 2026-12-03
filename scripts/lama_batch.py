#!/usr/bin/env python3
"""Erase a whole directory of pages in one model load. RUNS ON THE GPU HOST.

    python3 lama_batch.py <image_dir> <mask_dir> <out_dir> [model]

Driving the ComfyUI `LayerUtility: LaMa` node one page at a time costs ~15-20s each, almost all
of it setup: the node writes temp directories and starts iopaint as a fresh process, reloading
the model every call. That is fine for a handful of pages and hopeless for thousands.

This drives iopaint's ModelManager directly rather than calling its `batch_inpaint`, for three
reasons that all come from the GPU being shared with training jobs:

  * **resumable** — outputs that already exist are skipped, so an interrupted run continues
    instead of restarting;
  * **survives OOM** — a page that will not fit is retried on CPU rather than killing the run.
    `batch_inpaint` aborts the whole directory on the first failure, which lost 2800 pages to one
    allocation;
  * **waits for room** — if the card is full at startup it waits rather than dying immediately.

Images and masks are paired by filename stem: `<stem>.png` in both directories.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

COMFY = os.environ.get("COMFY_ROOT", os.path.expanduser("~/ComfyUI"))
# The LaMa wrapper from comfyui_layerstyle's py/ folder (the node pack need not be enabled).
LAYERSTYLE = os.environ.get(
    "LAYERSTYLE_PY", os.path.join(COMFY, "custom_nodes", "comfyui_layerstyle", "py"))
NEED_GB = float(os.environ.get("LAMA_NEED_GB", 3.0))
WAIT_MAX = int(os.environ.get("LAMA_WAIT_MAX", 3600))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def free_comfy():
    """Ask ComfyUI to drop its model cache. It is the usual occupant of this card and reloads on
    its next generation, so this costs a stranger nothing but a warm start."""
    try:
        req = urllib.request.Request(
            os.environ.get("COMFY_URL", "http://127.0.0.1:8188") + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20)
        print("  freed ComfyUI VRAM cache", flush=True)
    except Exception as e:
        print(f"  (could not free ComfyUI: {e})", flush=True)


def free_gb(torch) -> float:
    try:
        return torch.cuda.mem_get_info()[0] / 1e9
    except Exception:
        return 0.0


def main():
    img_dir, mask_dir, out_dir = (Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    model_name = sys.argv[4] if len(sys.argv) > 4 else "lama"
    out_dir.mkdir(parents=True, exist_ok=True)
    status = out_dir.parent / "_batch_status.json"

    stems = sorted(p.stem for p in img_dir.glob("*.png"))
    todo = [s for s in stems if not (out_dir / f"{s}.png").exists()]
    total, already = len(stems), len(stems) - len(todo)

    def write(stage, done=0, **kw):
        status.write_text(json.dumps({"stage": stage, "total": total,
                                      "done": already + done, **kw}))

    write("loading")
    print(f"{total} pages, {already} already done, {len(todo)} to do", flush=True)
    if not todo:
        write("done")
        return

    sys.path.insert(0, COMFY)        # iopaint's const.py imports ComfyUI's folder_paths
    sys.path.insert(0, LAYERSTYLE)
    import cv2
    import numpy as np
    import torch
    from iopaint.model_manager import ModelManager
    from iopaint.schema import InpaintRequest

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if free_gb(torch) < NEED_GB:
            free_comfy()
            time.sleep(5)
        t0 = time.time()
        while free_gb(torch) < NEED_GB and time.time() - t0 < WAIT_MAX:
            free_comfy()
            write("waiting-vram", free_gb=round(free_gb(torch), 1))
            print(f"  only {free_gb(torch):.1f} GB free, waiting…", flush=True)
            time.sleep(60)
        if free_gb(torch) < NEED_GB:
            device = "cpu"
            print("  GPU still full — running on CPU", flush=True)

    mm = ModelManager(name=model_name, device=torch.device(device))
    req = InpaintRequest()
    cpu_mm = None
    print(f"model {model_name} on {device}", flush=True)

    t0, done, oom = time.time(), 0, 0
    for i, stem in enumerate(todo, 1):
        try:
            img = cv2.imread(str(img_dir / f"{stem}.png"))
            m = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None or m is None:
                continue
            if m.shape[:2] != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = np.where(m >= 127, 255, 0).astype(np.uint8)
            try:
                res = mm(img, m, req)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                oom += 1
                torch.cuda.empty_cache()
                if cpu_mm is None:
                    print("  OOM — loading a CPU fallback model", flush=True)
                    cpu_mm = ModelManager(name=model_name, device=torch.device("cpu"))
                res = cpu_mm(img, m, req)
            cv2.imwrite(str(out_dir / f"{stem}.png"), res)
            done += 1
        except Exception as e:
            print(f"  ! {stem}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            write("running", done=done, elapsed=round(el), oom=oom)
            print(f"  {i}/{len(todo)}  {el/max(1,i):.2f}s/page  oom={oom}", flush=True)

    write("done", done=done, elapsed=round(time.time() - t0), oom=oom)
    print(f"done: {done}/{len(todo)} in {time.time()-t0:.0f}s, {oom} OOM fallbacks", flush=True)


if __name__ == "__main__":
    main()
