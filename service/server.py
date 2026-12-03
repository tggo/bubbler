"""bubble-placer as an HTTP service: lettering split off from image generation.

An HTTP front end for bubble_placer.panel.letter_panel (default port 8021).

    GET  /                      try-it page (service/index.html)
    GET  /health                -> {"ok": true, "fonts": [...]}
    POST /letter                multipart/form-data:
           image   the panel (png/jpg)
           script  JSON {"lines": [{"speaker", "text", "kind"?, "at"?: [x, y]}],
                         "placer"?: "ack" | "bp", "font"?: "ComicNeue", "size"?: 40,
                         "keep_meta"?: false}  (true: carry input metadata into the PNG)
         -> image/png, with the layout in the X-Layout header (JSON)
         ?format=json -> {"image": "<base64 png>", "layout": {...}}

No GPU: the face detector runs on CPU (~0.5 s a panel) so the service never competes with
ComfyUI for VRAM. One request at a time: the detector and both placers are not thread-safe.

    python3 service/server.py [--port 8021]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time

from aiohttp import web
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("BP_DEVICE", "cpu")
from bubble_placer.panel import FONT_DIR, letter_panel  # noqa: E402

LOCK = asyncio.Lock()
MAX_SIDE = 4096
# every request is kept forever, so it can be replayed and used as an eval set:
# history/YYYY-MM-DD/HHMMSS-<ms>/{input.<ext>, script.json, output.png, meta.json}
# meta.json has the layout, the client and the code revision that produced the output.
HISTORY = os.environ.get("BP_HISTORY", os.path.join(ROOT, "history"))
try:                                       # written by deploy.sh: git commit (+ "-dirty")
    REVISION = open(os.path.join(ROOT, "REVISION")).read().strip()
except OSError:
    REVISION = "unknown"


def save_history(req, raw_image: bytes, script_raw: str, png: bytes | None, meta: dict,
                 people=None) -> str:
    now = time.time()
    d = os.path.join(HISTORY, time.strftime("%Y-%m-%d", time.localtime(now)),
                     time.strftime("%H%M%S", time.localtime(now)) + f"-{int(now * 1000) % 1000:03d}")
    os.makedirs(d, exist_ok=True)
    ext = "jpg" if raw_image[:3] == b"\xff\xd8\xff" else "png"
    with open(os.path.join(d, "input." + ext), "wb") as f:
        f.write(raw_image)
    with open(os.path.join(d, "script.json"), "w") as f:
        f.write(script_raw)
    if png:
        with open(os.path.join(d, "output.png"), "wb") as f:
            f.write(png)
    if people is not None:   # the person mask the placer used, for eval
        Image.fromarray(people).save(os.path.join(d, "person_mask.png"))
    meta["revision"] = REVISION
    meta["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))
    meta["client"] = req.headers.get("X-Forwarded-For", req.remote)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return d


def bad(msg: str, status: int = 400):
    return web.json_response({"error": msg}, status=status)


async def health(_req):
    fonts = sorted(f[:-4] for f in os.listdir(FONT_DIR) if f.endswith(".ttf"))
    return web.json_response({"ok": True, "fonts": fonts})


def carried_meta(im: Image.Image) -> dict:
    """PNG save kwargs that carry the input's metadata over (script "keep_meta": true).

    Output is always PNG, input PNG or JPEG. Carried: EXIF (as an eXIf chunk), every PNG text
    chunk (tEXt/zTXt/iTXt — ComfyUI keeps its whole workflow in "prompt"/"workflow"), XMP, the
    JPEG comment, ICC profile, DPI. Without the option none of these are written.
    """
    from PIL import PngImagePlugin
    kw, info = {}, PngImagePlugin.PngInfo()
    exif = im.getexif()
    if len(exif):
        kw["exif"] = exif.tobytes()
    for k, v in (getattr(im, "text", None) or {}).items():      # PNG text chunks
        info.add_itxt(k, str(v))
    xmp = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
    if xmp and "XML:com.adobe.xmp" not in (getattr(im, "text", None) or {}):
        info.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else str(xmp))
    com = im.info.get("comment")
    if com:
        info.add_itxt("Comment", com.decode("utf-8", "replace") if isinstance(com, bytes) else str(com))
    if info.chunks:
        kw["pnginfo"] = info
    if im.info.get("icc_profile"):
        kw["icc_profile"] = im.info["icc_profile"]
    if im.info.get("dpi"):
        kw["dpi"] = tuple(round(float(x)) for x in im.info["dpi"])
    return kw


async def letter(req: web.Request):
    if not req.content_type.startswith("multipart/"):
        return bad("send multipart/form-data with fields image and script")
    form = await req.post()
    if "image" not in form or "script" not in form:
        return bad("fields image and script are required")
    try:
        raw = form["image"].file.read()
        script_raw = form["script"] if isinstance(form["script"], str) else form["script"].file.read().decode()
        script = json.loads(script_raw)
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:
        return bad(f"cannot read input: {e}")
    if max(im.size) > MAX_SIDE:
        return bad(f"image is {im.size[0]}x{im.size[1]}, max side {MAX_SIDE}")
    lines = script.get("lines")
    if not isinstance(lines, list):
        return bad("script.lines must be a list")
    t0 = time.time()
    async with LOCK:
        try:
            out, layout = await asyncio.to_thread(
                letter_panel, im, lines, script.get("placer", "ack"), script.get("font"),
                float(script.get("size", 40)), script.get("avoid"))
        except ValueError as e:
            save_history(req, raw, script_raw, None, {"error": str(e)})
            return bad(str(e))
    people = layout.pop("_people", None)
    layout["ms"] = round((time.time() - t0) * 1000)
    keep = script.get("keep_meta", False)
    if not isinstance(keep, bool):
        return bad(f"keep_meta must be true or false, got {keep!r}")
    buf = io.BytesIO()
    meta = carried_meta(im) if keep else {}
    if im.info.get("icc_profile"):   # always: colour, not identity — without it a P3 photo goes dull
        meta["icc_profile"] = im.info["icc_profile"]
    out.save(buf, "PNG", **meta)     # default: no other metadata
    try:
        save_history(req, raw, script_raw, buf.getvalue(), layout, people)
    except OSError as e:                      # history must never break lettering
        print(f"history: {e}", flush=True)
    print(f"letter {im.size[0]}x{im.size[1]} {len(lines)} lines {layout['placer']} "
          f"{len(layout['faces'])} faces {layout['ms']} ms", flush=True)
    if req.query.get("format") == "json":
        return web.json_response({"image": base64.b64encode(buf.getvalue()).decode(), "layout": layout})
    return web.Response(body=buf.getvalue(), content_type="image/png",
                        headers={"X-Layout": json.dumps(layout, separators=(",", ":"))})


# ---- history page: look through stored requests, rate them, say what is wrong --------------------
import re  # noqa: E402
ENTRY = re.compile(r"^\d{4}-\d{2}-\d{2}/\d{6}-\d{3}$")


def entry_dir(eid: str) -> str | None:
    """The folder of one stored request, or None for anything that is not a well-formed id."""
    if not ENTRY.match(eid):
        return None
    d = os.path.join(HISTORY, eid)
    return d if os.path.isdir(d) else None


def entry_summary(eid: str) -> dict:
    d = os.path.join(HISTORY, eid)
    out = {"id": eid}
    for name in ("script", "meta", "review"):
        try:
            out[name] = json.load(open(os.path.join(d, name + ".json")))
        except (OSError, ValueError):
            out[name] = None
    meta = out.pop("meta") or {}
    out.update(revision=meta.get("revision"), error=meta.get("error"), faces=len(meta.get("faces") or []),
               has_output=os.path.exists(os.path.join(d, "output.png")),
               input="input.jpg" if os.path.exists(os.path.join(d, "input.jpg")) else "input.png")
    return out


async def api_history(req: web.Request):
    """Newest first. ?before=<id> pages back, ?limit=N (default 30)."""
    limit = min(int(req.query.get("limit", 30)), 200)
    before = req.query.get("before", "")
    ids = []
    if os.path.isdir(HISTORY):
        for day in sorted(os.listdir(HISTORY), reverse=True):
            if not os.path.isdir(os.path.join(HISTORY, day)):
                continue
            for t in sorted(os.listdir(os.path.join(HISTORY, day)), reverse=True):
                eid = f"{day}/{t}"
                if ENTRY.match(eid) and (not before or eid < before):
                    ids.append(eid)
                if len(ids) >= limit:
                    break
            if len(ids) >= limit:
                break
    return web.json_response([entry_summary(i) for i in ids])


async def history_file(req: web.Request):
    d = entry_dir(f"{req.match_info['day']}/{req.match_info['t']}")
    name = req.match_info["name"]
    if not d or name not in ("output.png", "input.png", "input.jpg"):
        return bad("not found", 404)
    p = os.path.join(d, name)
    return web.FileResponse(p) if os.path.exists(p) else bad("not found", 404)


async def api_review(req: web.Request):
    """{"rating": "good" | "bad" | null, "comment": "..."} -> history/<id>/review.json"""
    d = entry_dir(f"{req.match_info['day']}/{req.match_info['t']}")
    if not d:
        return bad("not found", 404)
    body = await req.json()
    rating = body.get("rating")
    if rating not in ("good", "bad", None):
        return bad("rating must be good, bad or null")
    review = {"rating": rating, "comment": str(body.get("comment", ""))[:4000],
              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "revision": REVISION}
    with open(os.path.join(d, "review.json"), "w") as f:
        json.dump(review, f, ensure_ascii=False, indent=1)
    return web.json_response(review)


def main():
    # without the face model detect_faces() quietly returns [] and every tail aims at the click
    # point instead of a mouth; that went unnoticed for hours on 2026-11-22. Refuse to start.
    model = os.path.join(ROOT, "models", "face_yolov8m.pt")
    if not os.path.exists(model):
        sys.exit(f"face model missing: {model} (symlink it from ComfyUI models/ultralytics/bbox)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8021)
    a = ap.parse_args()
    app = web.Application(client_max_size=40 * 1024 * 1024)
    llms = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llms.md")

    async def llms_md(_req):
        return web.FileResponse(llms, headers={"Content-Type": "text/markdown; charset=utf-8"})
    index = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

    async def index_html(_req):          # try-it page for people: upload a panel, type lines, see the result
        return web.FileResponse(index, headers={"Content-Type": "text/html; charset=utf-8"})
    hist_page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.html")

    async def history_html(_req):
        return web.FileResponse(hist_page, headers={"Content-Type": "text/html; charset=utf-8"})
    app.add_routes([web.get("/history", history_html), web.get("/api/history", api_history),
                    web.get("/history/{day}/{t}/{name}", history_file),
                    web.post("/api/history/{day}/{t}/review", api_review)])
    app.add_routes([web.get("/", index_html), web.get("/health", health), web.post("/letter", letter),
                    web.get("/llms.md", llms_md), web.get("/llms.txt", llms_md)])
    web.run_app(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
