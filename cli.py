#!/usr/bin/env python3
"""bubble-placer CLI.

    python3 cli.py ingest  --books 6 --per-book 20
    python3 cli.py label   --host GPUHOST           # ships magi_label.py, runs it, pulls JSON back
    python3 cli.py build
    python3 cli.py eval    --placers heuristic,top-center,random
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
PAGES = os.path.join(DATA, "pages")
LABELS = os.path.join(DATA, "labels")
SAMPLES_DIR = os.path.join(DATA, "samples")
CLEAN = os.path.join(DATA, "clean")
SAMPLES_JSON = os.path.join(DATA, "samples.json")
REPORTS = os.path.join(ROOT, "reports")

REMOTE_DIR = "~/bubble-placer"


def cmd_ingest(a):
    from bubble_placer import ingest
    if a.images:
        pages = ingest.ingest_images(a.images, PAGES, prefix=a.prefix, n=a.limit, seed=a.seed)
    elif a.zip_dir:
        pages = ingest.ingest_zipdir(a.zip_dir, PAGES, books=a.books, per_book=a.per_book, seed=a.seed)
    else:
        pages = ingest.ingest_archive(PAGES, books=a.books, per_book=a.per_book, seed=a.seed)
    print(f"{len(pages)} pages -> {PAGES}")


def _sh(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"$ {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def cmd_label(a):
    """Push pages + script to the GPU host, run detached, poll one status file, pull labels."""
    host, py = a.host, a.python
    os.makedirs(LABELS, exist_ok=True)
    _sh(["ssh", host, f"mkdir -p {REMOTE_DIR}/pages {REMOTE_DIR}/labels"])
    print("→ syncing pages")
    _sh(["rsync", "-a", PAGES + "/", f"{host}:{REMOTE_DIR}/pages/"])  # macOS openrsync: keep flags minimal
    _sh(["scp", "-q", os.path.join(ROOT, "scripts", "magi_label.py"), f"{host}:{REMOTE_DIR}/"])
    print("→ launching magi (detached)")
    _sh(["ssh", host,
         f"cd {REMOTE_DIR} && MAGI_MAXSIDE={a.maxside} MAGI_DEVICE={a.device} "
         f"nohup {py} magi_label.py pages labels {a.batch} > label.log 2>&1 & echo started"])
    print(f"  poll:  ssh {host} 'cat {REMOTE_DIR}/labels/_status.json; tail -3 {REMOTE_DIR}/label.log'")
    print(f"  fetch: python3 cli.py fetch-labels --host {host}")


def cmd_fetch_labels(a):
    os.makedirs(LABELS, exist_ok=True)
    _sh(["rsync", "-a", f"{a.host}:{REMOTE_DIR}/labels/", LABELS + "/"])
    n = len([f for f in os.listdir(LABELS) if f.endswith(".json") and not f.startswith("_")])
    print(f"{n} page labels -> {LABELS}")


def cmd_clean(a):
    from bubble_placer.clean import clean_all
    out = os.path.join(CLEAN, a.backend)
    n = clean_all(LABELS, PAGES, out, backend=a.backend, decoy=a.decoy)
    print(f"{n} pages erased with {a.backend} -> {out}")


def cmd_clean_batch(a):
    """Masks here, one model load there. The per-page ComfyUI route costs ~15-20s of setup each;
    this is the same weights with the overhead paid once."""
    from bubble_placer import clean_batch as cb
    stage = os.path.join(CLEAN, "_stage")
    out = os.path.join(CLEAN, a.model)
    if a.step in ("all", "masks"):
        n = cb.build_masks(LABELS, PAGES, stage, decoy=a.decoy, limit=a.limit)
        print(f"{n} pages staged -> {stage}")
    if a.step in ("all", "run"):
        cb.run_remote(stage, a.host, a.python, a.model)
    if a.step in ("all", "collect"):
        print(f"{cb.collect(stage, out, a.host, a.model)} pages collected -> {out}")


def cmd_build(a):
    from bubble_placer.dataset import build_all
    from bubble_placer.schema import dump_samples
    clean_dir = os.path.join(CLEAN, a.backend) if a.backend != "legacy" else None
    samples = build_all(LABELS, PAGES, SAMPLES_DIR, decoy=a.decoy, clean_dir=clean_dir)
    dump_samples(samples, SAMPLES_JSON)
    pages = len({s.page_id for s in samples})
    print(f"{len(samples)} bubbles from {pages} pages -> {SAMPLES_JSON}")


def cmd_eval(a):
    from bubble_placer.evaluate import run
    from bubble_placer.report import build as build_html
    from bubble_placer.schema import load_samples
    samples = load_samples(SAMPLES_JSON)
    if a.limit:
        samples = samples[: a.limit]
    names = [n.strip() for n in a.placers.split(",") if n.strip()]
    res = run(samples, names, REPORTS, n_visual=a.visual)
    for n, s in res["summary"].items():
        print(f"  {n:<12} craft={s['craft']} clean={s['clean_rate']} IoU={s['iou']} "
              f"face={s['face_occl']} decoy={s['decoy_hit']}")
    out = os.path.join(REPORTS, "eval.html")
    with open(out, "w") as f:
        f.write(build_html(res, REPORTS, out))
    print(f"→ {out}")


def main():
    ap = argparse.ArgumentParser(prog="bubble-placer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest");  p.set_defaults(fn=cmd_ingest)
    p.add_argument("--books", type=int, default=6)
    p.add_argument("--per-book", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--zip-dir", help="use a local dir of .zip/.cbz instead of archive.org")
    p.add_argument("--images", help="a directory tree of loose page images")
    p.add_argument("--prefix", default="gz-", help="source prefix for --images (see sources.py)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--source", default="archive", choices=["archive"],
                   help="archive = public-domain golden-age comics from archive.org")

    p = sub.add_parser("label"); p.set_defaults(fn=cmd_label)
    p.add_argument("--host", required=True, help="ssh host with a GPU")
    p.add_argument("--python", default="python3")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--maxside", type=int, default=1400)
    p.add_argument("--device", default="", help="cuda|cpu; empty = auto by free VRAM")

    p = sub.add_parser("fetch-labels"); p.set_defaults(fn=cmd_fetch_labels)
    p.add_argument("--host", required=True, help="ssh host with a GPU")

    p = sub.add_parser("clean"); p.set_defaults(fn=cmd_clean)
    p.add_argument("--backend", default="lama", choices=["cv2", "lama", "manga"])
    p.add_argument("--decoy", type=int, default=2)

    p = sub.add_parser("clean-batch"); p.set_defaults(fn=cmd_clean_batch)
    p.add_argument("--host", required=True, help="ssh host with a GPU")
    p.add_argument("--python", default="python3")
    p.add_argument("--model", default="lama")
    p.add_argument("--decoy", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--step", default="all", choices=["all", "masks", "run", "collect"])

    p = sub.add_parser("build"); p.set_defaults(fn=cmd_build)
    p.add_argument("--decoy", type=int, default=2)
    p.add_argument("--backend", default="lama",
                   help="which cleaned page set to crop from; 'legacy' = per-panel cv2")

    p = sub.add_parser("eval"); p.set_defaults(fn=cmd_eval)
    p.add_argument("--placers", default="heuristic,top-center,random")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--visual", type=int, default=24)

    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    a.fn(a)


if __name__ == "__main__":
    main()
