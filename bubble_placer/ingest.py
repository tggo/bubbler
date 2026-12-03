"""Get comic pages onto disk.

Two sources:

* ``archive`` — public-domain golden-age comics from archive.org (`comics_inbox`, 1938-1956).
  This is the same pool DCM772 was built from, it needs no registration, and it is safe to put
  in a shareable eval report. Default.
* ``zipdir`` — any local/remote directory of ``.zip``/``.cbz`` archives (e.g. a personal library).

Both end up as ``data/pages/<page_id>.jpg``, long side capped, so everything downstream is
source-agnostic.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import urllib.parse
import urllib.request
import zipfile

from PIL import Image

SEARCH = "https://archive.org/advancedsearch.php"
QUERY = "collection:comics_inbox AND date:[1938-01-01 TO 1956-12-31]"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
MAX_SIDE = 2600  # webtoon chunks are ~720x2500; downscaling them would cost real text detail


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "bubble-placer/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search_items(n: int, seed: int = 0) -> list[str]:
    """Return `n` archive.org identifiers, sampled deterministically from the golden-age pool."""
    qs = urllib.parse.urlencode(
        [("q", QUERY), ("fl[]", "identifier"), ("rows", 400), ("page", 1), ("output", "json")]
    )
    docs = json.loads(_get(f"{SEARCH}?{qs}"))["response"]["docs"]
    ids = sorted(d["identifier"] for d in docs)
    random.Random(seed).shuffle(ids)
    return ids[:n]


def cbz_url(identifier: str) -> str | None:
    """Pick the smallest .cbz/.zip of page scans for an item (skip the _jp2 derivative)."""
    meta = json.loads(_get(f"https://archive.org/metadata/{identifier}"))
    cands = [
        f for f in meta.get("files", [])
        if f["name"].lower().endswith((".cbz", ".zip")) and "_jp2" not in f["name"]
    ]
    if not cands:
        return None
    best = min(cands, key=lambda f: int(f.get("size") or 1 << 60))
    return f"https://archive.org/download/{identifier}/{urllib.parse.quote(best['name'])}"


def _page_names(zf: zipfile.ZipFile) -> list[str]:
    names = [n for n in zf.namelist() if n.lower().endswith(IMG_EXT) and not n.startswith("__MACOSX")]
    return sorted(names)


def _save(data: bytes, out: str) -> bool:
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return False
    if min(im.size) < 400:  # covers, ads, scan-artifact pages
        return False
    m = max(im.size)
    if m > MAX_SIDE:
        im = im.resize((round(im.width * MAX_SIDE / m), round(im.height * MAX_SIDE / m)), Image.LANCZOS)
    im.save(out, quality=92)
    return True


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def pages_from_zip_bytes(raw: bytes, book_id: str, out_dir: str, per_book: int, skip: int = 3) -> list[str]:
    """Extract up to `per_book` evenly-spaced interior pages. `skip` drops covers/front matter."""
    out: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = _page_names(zf)[skip:]
        if not names:
            return out
        step = max(1, len(names) // per_book)
        for i, name in enumerate(names[::step][:per_book]):
            dest = os.path.join(out_dir, f"{book_id}__p{i:03d}.jpg")
            if os.path.exists(dest) or _save(zf.read(name), dest):
                out.append(dest)
    return out


def ingest_archive(out_dir: str, books: int = 6, per_book: int = 20, seed: int = 0) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    pages: list[str] = []
    tried = 0
    for ident in search_items(books * 3, seed=seed):
        if len({p.split("__")[0] for p in pages}) >= books:
            break
        tried += 1
        try:
            url = cbz_url(ident)
            if not url:
                continue
            print(f"  ↓ {ident}", flush=True)
            got = pages_from_zip_bytes(_get(url, timeout=600), _slug(ident), out_dir, per_book)
            print(f"    {len(got)} pages", flush=True)
            pages += got
        except Exception as e:  # a dead item must not kill the run
            print(f"    ! {ident}: {e}", flush=True)
    return pages


def ingest_images(src_dir: str, out_dir: str, prefix: str, n: int = 0, seed: int = 0) -> list[str]:
    """Ingest a directory tree of loose page images (a scraped artist archive, our own renders).

    These arrive at print resolution — 5400x7200 is normal — so downscaling is not optional:
    Magi runs at ~1400px anyway and full-res pages would cost tens of GB for nothing.
    """
    os.makedirs(out_dir, exist_ok=True)
    files: list[str] = []
    for root, _, names in os.walk(src_dir):
        files += [os.path.join(root, f) for f in names if f.lower().endswith(IMG_EXT)]
    files.sort()
    rng = random.Random(seed)
    rng.shuffle(files)
    if n:
        files = files[:n]

    pages: list[str] = []
    for i, path in enumerate(files):
        # Keep the parent folder in the id: for an archive of posts that is the post, which is the
        # closest thing to a "book" and lets the eval spread its visual subset across stories.
        book = _slug(os.path.basename(os.path.dirname(path)))[:32]
        dest = os.path.join(out_dir, f"{prefix}{book}__{_slug(os.path.splitext(os.path.basename(path))[0])[:24]}.jpg")
        if os.path.exists(dest):
            pages.append(dest)
            continue
        try:
            with open(path, "rb") as f:
                if _save(f.read(), dest):
                    pages.append(dest)
        except Exception as e:
            print(f"    ! {os.path.basename(path)}: {e}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)
    return pages


def ingest_zipdir(zip_dir: str, out_dir: str, books: int = 6, per_book: int = 20, seed: int = 0) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    archives = []
    for root, _, files in os.walk(zip_dir):
        archives += [os.path.join(root, f) for f in files if f.lower().endswith((".zip", ".cbz"))]
    random.Random(seed).shuffle(archives)
    pages: list[str] = []
    for path in archives[:books]:
        try:
            with open(path, "rb") as f:
                raw = f.read()
            pages += pages_from_zip_bytes(raw, _slug(os.path.basename(path)), out_dir, per_book)
        except Exception as e:
            print(f"    ! {path}: {e}", flush=True)
    return pages
