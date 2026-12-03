#!/usr/bin/env python3
"""Prepare a Manga109-s subset in bubble-placer's label format. RUNS ON THE GPU HOST (holds the HF token).

Why bother when Magi already labels anything: Manga109-s is *human* ground truth, and it covers
the other lettering tradition (right-to-left manga vs left-to-right Western), so it is both a
quality check on the auto-labels and a second domain. Its annotations also give real **face**
boxes, where Magi only gives whole characters — face occlusion is the single most important
metric here, so measuring it against real faces matters.

What it does NOT give: text->speaker association. Manga109's XML links faces/bodies to character
ids but leaves dialogue unattributed (that lives in the separate Manga109Dialog release). So
manga samples come out with speaker=None; the placer's speaker term simply does not fire.

Output mirrors magi_label.py so dataset.py needs no special case:
    <out>/pages/<book>_<page>.jpg   and   <out>/labels/<book>_<page>.json

Usage (on the GPU host):
    python3 manga109_prepare.py <out_dir> [books] [pages_per_book]
"""
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
import zipfile

REPO = "hal-utokyo/Manga109-s"


def box(el):
    return [float(el.get("xmin")), float(el.get("ymin")), float(el.get("xmax")), float(el.get("ymax"))]


def main():
    out = sys.argv[1]
    n_books = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    per_book = int(sys.argv[3]) if len(sys.argv) > 3 else 12

    pages_dir, labels_dir = os.path.join(out, "pages"), os.path.join(out, "labels")
    os.makedirs(pages_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    from huggingface_hub import hf_hub_download
    print("downloading Manga109-s (3.3 GB, cached after the first run)…", flush=True)
    zp = hf_hub_download(REPO, "Manga109s_released_2026_05_21.zip", repo_type="dataset")
    print(f"zip: {zp}", flush=True)

    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        # The zip ships five annotation revisions; take the newest dated one (they are otherwise
        # identical in structure, and plain `annotations/` is an older snapshot).
        rev = max({n.split("/")[1] for n in names
                   if n.count("/") > 1 and n.split("/")[1].startswith("annotations.v")})
        annos = sorted(n for n in names if n.endswith(".xml") and f"/{rev}/" in n)
        print(f"annotation revision: {rev}", flush=True)
        print(f"{len(annos)} annotated books", flush=True)
        rng = random.Random(0)
        rng.shuffle(annos)

        # Images live at .../images/<Book>/<page>.jpg. Page files are zero-padded to 3 digits while
        # the XML's page index is a plain int, so key the map by int — matching on a formatted
        # string silently yields zero pages.
        by_book: dict[str, dict[int, str]] = {}
        for n in names:
            if "/images/" in n and n.lower().endswith(".jpg"):
                parts = n.split("/images/")[1].split("/")
                if len(parts) == 2 and parts[1][:-4].isdigit():
                    by_book.setdefault(parts[0], {})[int(parts[1][:-4])] = n

        done_books = 0
        for ap in annos:
            if done_books >= n_books:
                break
            root = ET.fromstring(zf.read(ap))
            book = root.get("title") or os.path.splitext(os.path.basename(ap))[0]
            imgs = by_book.get(os.path.splitext(os.path.basename(ap))[0]) or by_book.get(book)
            if not imgs:
                continue

            pages = [p for p in root.find("pages") if p.findall("text") and p.findall("frame")]
            if not pages:
                continue
            step = max(1, len(pages) // per_book)
            picked = pages[::step][:per_book]
            wrote = 0
            for p in picked:
                idx = int(p.get("index"))
                src = imgs.get(idx)
                if not src:
                    continue
                key = f"{idx:03d}"
                slug = "".join(c if c.isalnum() else "-" for c in book).strip("-").lower()[:40]
                stem = f"m109-{slug}__{key}"
                with open(os.path.join(pages_dir, stem + ".jpg"), "wb") as f:
                    f.write(zf.read(src))

                texts = [box(t) for t in p.findall("text")]
                faces = [box(t) for t in p.findall("face")]
                rec = {
                    "page": stem + ".jpg",
                    "width": int(p.get("width")),
                    "height": int(p.get("height")),
                    "panels": [box(t) for t in p.findall("frame")],
                    "texts": texts,
                    "characters": [box(t) for t in p.findall("body")],
                    "faces": faces,          # real face boxes — Magi labels do not have these
                    "tails": [],
                    "associations": [],      # not in Manga109-s; see Manga109Dialog
                    "text_tail": [],
                    "is_essential_text": [True] * len(texts),
                    "source": "manga109-s",
                }
                with open(os.path.join(labels_dir, stem + ".json"), "w") as f:
                    json.dump(rec, f)
                wrote += 1
            if wrote:
                done_books += 1
                print(f"  {book}: {wrote} pages", flush=True)

    n = len([f for f in os.listdir(labels_dir) if f.endswith(".json")])
    with open(os.path.join(out, "_status.json"), "w") as f:
        json.dump({"stage": "done", "pages": n, "books": done_books}, f)
    print(f"done: {n} pages from {done_books} books -> {out}", flush=True)


if __name__ == "__main__":
    main()
