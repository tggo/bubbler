"""Batch erase: build every mask locally, inpaint them all in one remote pass.

Same output as `clean.py` — `<out>/<stem>.jpg`, `<stem>_mask.png`, `<stem>.json` — so everything
downstream is unchanged. The difference is only where the time goes: one model load for the
whole corpus instead of one per page.

Masks are built on this machine because that is where the YOLO segmentation and the labels live,
and they are cheap. The GPU host only does the inpainting.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import zlib

import cv2
import numpy as np

from .clean import _components, _place_decoys, balloon_masks_for
from .inpaint import mask_for
from .schema import Box

REMOTE = "~/bubble-placer/batch"


def build_masks(labels_dir: str, pages_dir: str, stage_dir: str, decoy: int = 2,
                seed: int = 0, limit: int = 0) -> int:
    """Write image/ + mask/ pairs and a per-page sidecar. Returns how many pages were staged."""
    img_d = os.path.join(stage_dir, "image")
    msk_d = os.path.join(stage_dir, "mask")
    meta_d = os.path.join(stage_dir, "meta")
    for d in (img_d, msk_d, meta_d):
        os.makedirs(d, exist_ok=True)

    names = sorted(n for n in os.listdir(labels_dir)
                   if n.endswith(".json") and not n.startswith("_"))
    if limit:
        names = names[:limit]
    staged = 0
    for i, name in enumerate(names, 1):
        stem = name[:-5]
        meta_p = os.path.join(meta_d, f"{stem}.json")
        if os.path.exists(meta_p) and os.path.exists(os.path.join(msk_d, f"{stem}.png")):
            staged += 1
            continue
        try:
            with open(os.path.join(labels_dir, name)) as f:
                lab = json.load(f)
            texts: list[Box] = lab.get("texts") or []
            if not texts:
                continue
            img = cv2.imread(os.path.join(pages_dir, lab["page"]))
            if img is None:
                continue
            chars = lab.get("characters") or []
            panels = lab.get("panels") or [[0, 0, lab["width"], lab["height"]]]

            real, matched = balloon_masks_for(img, texts, chars, lab.get("is_essential_text"))
            tails = lab.get("tails") or []
            if tails:
                real = np.maximum(real, mask_for(img.shape, tails, pad=2, dilate=15))

            rng = random.Random(zlib.crc32(f"{seed}:{stem}".encode()))
            decoy_mask, decoy_boxes = _place_decoys(
                img.shape, _components(real), [list(t) for t in texts], panels,
                decoy * max(1, len(panels)), rng)
            mask = np.maximum(real, decoy_mask)
            if not mask.any():
                continue

            cv2.imwrite(os.path.join(img_d, f"{stem}.png"), img)
            cv2.imwrite(os.path.join(msk_d, f"{stem}.png"), mask)
            with open(meta_p, "w") as f:
                json.dump({"page": lab["page"],
                           "decoys": [[round(v, 1) for v in b] for b in decoy_boxes],
                           "seg_matched": matched, "n_texts": len(texts)}, f)
            staged += 1
        except Exception as e:
            print(f"  ! {name}: {type(e).__name__}: {e}", flush=True)
        if i % 100 == 0:
            print(f"  masks {i}/{len(names)} ({staged} staged)", flush=True)
    return staged


def _sh(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"$ {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def run_remote(stage_dir: str, host: str, python: str, model: str = "lama") -> None:
    # Clear the status file too, not just the outputs: a stale "done" from a previous run is
    # indistinguishable from this run having finished, and a waiting caller walks straight past
    # a job that has not started.
    _sh(["ssh", host, f"rm -rf {REMOTE}/out {REMOTE}/_batch_status.json && "
                      f"mkdir -p {REMOTE}/image {REMOTE}/mask {REMOTE}/out"])
    print("→ syncing masks")
    _sh(["rsync", "-a", os.path.join(stage_dir, "image") + "/", f"{host}:{REMOTE}/image/"])
    _sh(["rsync", "-a", os.path.join(stage_dir, "mask") + "/", f"{host}:{REMOTE}/mask/"])
    _sh(["scp", "-q", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "scripts", "lama_batch.py"), f"{host}:{REMOTE}/"])
    print("→ launching batch inpaint (detached)")
    _sh(["ssh", host,
         # setsid + closed stdin, not a bare `nohup ... &`: without its own session the job is
         # swept up when the ssh connection that started it goes away. That killed a 2813-page
         # run at 1608 with the log cut mid-line and no error to explain it.
         f"cd {REMOTE} && setsid nohup {python} lama_batch.py image mask out {model} "
         f"< /dev/null > batch.log 2>&1 & disown; echo started"])
    print(f"  poll:  ssh {host} 'cat {REMOTE}/_batch_status.json; tail -2 {REMOTE}/batch.log'")


def collect(stage_dir: str, out_dir: str, host: str, model: str = "lama") -> int:
    """Pull the inpainted pages back and assemble the same manifests clean.py writes."""
    got = os.path.join(stage_dir, "out")
    os.makedirs(got, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    _sh(["rsync", "-a", f"{host}:{REMOTE}/out/", got + "/"])

    meta_d = os.path.join(stage_dir, "meta")
    msk_d = os.path.join(stage_dir, "mask")
    n = 0
    for f in sorted(os.listdir(got)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        meta_p = os.path.join(meta_d, f"{stem}.json")
        if not os.path.exists(meta_p):
            continue
        img = cv2.imread(os.path.join(got, f))
        if img is None:
            continue
        with open(meta_p) as f2:
            meta = json.load(f2)

        # Keep every unmasked pixel bit-identical to the original. iopaint re-encodes the whole
        # page, and a global re-encode is itself a signature a leak probe can find — the erase
        # would then be detectable everywhere rather than only where it happened.
        src = cv2.imread(os.path.join(stage_dir, "image", f"{stem}.png"))
        msk = cv2.imread(os.path.join(msk_d, f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if src is not None and msk is not None and src.shape[:2] == img.shape[:2]:
            keep = msk == 0
            img[keep] = src[keep]
        clean_p = os.path.join(out_dir, f"{stem}.jpg")
        mask_p = os.path.join(out_dir, f"{stem}_mask.png")
        cv2.imwrite(clean_p, img, [cv2.IMWRITE_JPEG_QUALITY, 94])
        shutil.copy(os.path.join(msk_d, f"{stem}.png"), mask_p)
        with open(os.path.join(out_dir, f"{stem}.json"), "w") as f2:
            json.dump({"page": meta["page"], "clean": clean_p, "mask": mask_p,
                       "decoys": meta["decoys"], "backend": model, "requested": model,
                       "seg_matched": meta.get("seg_matched"), "n_texts": meta.get("n_texts")}, f2)
        n += 1
    return n
