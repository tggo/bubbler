"""Balloon masks from an off-the-shelf segmentation model.

This replaces a hand-rolled flood-fill that grew a Magi *text* box into a balloon. That approach
worked but needed a pile of special cases — adaptive ROI, glow detection, outline capture — and
each one was a place to be subtly wrong. `huyvux3005/manga109-segmentation-bubble` (YOLO11n-seg,
Apache-2.0, mAP@50 99.1) returns the balloon as an instance mask directly.

Magi is still needed and not replaced: it gives panels, characters, tails and — the expensive
part — text→speaker association, which no balloon model provides. The division is:

    Magi        what is a bubble, who says it, where the panels and figures are
    YOLO-seg    the exact pixels of the balloon

`ogkalu/comic-speech-bubble-detector-yolov8m` is kept as a second opinion because it has a class
the others lack: `text_free`, i.e. lettering with no balloon around it. Borderless captions must
not be "erased down to the outline" — there is no outline — and knowing that changes what a
correct mask even looks like.

Tall webtoon strips are inferred in overlapping windows for the same reason Magi is: a
720x2500 chunk letterboxed into 1024 loses the lettering.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

MODELS = {
    "m109seg": "models/m109seg.pt",          # YOLO11n-seg, 'balloon'      — the mask source
    "kitsumed": "models/kitsumed-seg.pt",    # yolov8m-seg, 'speech bubble'
    "ogkalu": "models/ogkalu-det.pt",        # yolov8m det, text_bubble / text_free
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOADED: dict[str, object] = {}

TALL = 2.0      # h/w past which we window instead of squashing
IMGSZ = 1024


def load(name: str = "m109seg"):
    if name not in _LOADED:
        import warnings
        warnings.filterwarnings("ignore")
        from ultralytics import YOLO
        path = os.path.join(ROOT, MODELS[name])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} — run scripts/fetch_models.py")
        _LOADED[name] = YOLO(path)
    return _LOADED[name]


def _windows(h: int, w: int, overlap: float = 0.25) -> list[tuple[int, int]]:
    wh = int(w * 1.3)
    if h <= wh:
        return [(0, h)]
    step = max(1, int(wh * (1 - overlap)))
    ys = list(range(0, max(1, h - wh + 1), step))
    if ys[-1] + wh < h:
        ys.append(h - wh)
    return [(y, min(h, y + wh)) for y in ys]


def balloon_instances(img: np.ndarray, name: str = "m109seg", conf: float = 0.25,
                      device: str | None = None) -> list[np.ndarray]:
    """Every balloon as its own full-page uint8 mask.

    Per-instance rather than a union because each dialogue line has to be matched to *its*
    balloon: the erase is page-wide, but the ground-truth box, the tail and the speaker all
    belong to one balloon, and a union throws that away.
    """
    model = load(name)
    h, w = img.shape[:2]
    dev = device or os.environ.get("BP_DEVICE", "mps")
    out: list[np.ndarray] = []

    for (y0, y1) in (_windows(h, w) if h > w * TALL else [(0, h)]):
        win = img[y0:y1]
        try:
            r = model.predict(win, imgsz=IMGSZ, conf=conf, verbose=False, device=dev)[0]
        except Exception:
            r = model.predict(win, imgsz=IMGSZ, conf=conf, verbose=False, device="cpu")[0]
        if r.masks is None or not len(r.masks.data):
            continue
        for inst in r.masks.data.cpu().numpy():
            m = (inst > 0.5).astype(np.uint8) * 255
            if m.shape != win.shape[:2]:
                m = cv2.resize(m, (win.shape[1], win.shape[0]), interpolation=cv2.INTER_NEAREST)
            full = np.zeros((h, w), np.uint8)
            full[y0:y1] = m
            out.append(full)

    # Overlapping windows see the same balloon twice; merge by IoU.
    merged: list[np.ndarray] = []
    for m in sorted(out, key=lambda a: -int(a.sum())):
        hit = False
        for i, k in enumerate(merged):
            inter = int(np.count_nonzero(m & k))
            if inter and inter / min(int(np.count_nonzero(m)), int(np.count_nonzero(k))) > 0.5:
                merged[i] = np.maximum(k, m)
                hit = True
                break
        if not hit:
            merged.append(m)
    return merged


def balloon_mask(img: np.ndarray, name: str = "m109seg", conf: float = 0.25,
                 device: str | None = None) -> np.ndarray:
    """Union of every balloon instance mask on the page, as uint8 0/255."""
    inst = balloon_instances(img, name=name, conf=conf, device=device)
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.uint8)
    for m in inst:
        out = np.maximum(out, m)
    return out


def free_text_boxes(img: np.ndarray, conf: float = 0.3,
                    device: str | None = None) -> tuple[list, list]:
    """(bubble_boxes, free_text_boxes) from the ogkalu detector.

    Free text is lettering with no balloon: captions, SFX, narration burned into the art. It
    needs a different erase — there is no outline or fill to find — and it is usually not a
    placement target at all, so telling the two apart matters upstream of the mask.
    """
    model = load("ogkalu")
    dev = device or os.environ.get("BP_DEVICE", "mps")
    h, w = img.shape[:2]
    bub, free = [], []
    for (y0, y1) in (_windows(h, w) if h > w * TALL else [(0, h)]):
        try:
            r = model.predict(img[y0:y1], imgsz=IMGSZ, conf=conf, verbose=False, device=dev)[0]
        except Exception:
            r = model.predict(img[y0:y1], imgsz=IMGSZ, conf=conf, verbose=False, device="cpu")[0]
        if r.boxes is None:
            continue
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            box = [float(b[0]), float(b[1]) + y0, float(b[2]), float(b[3]) + y0]
            (bub if c == 0 else free).append(box)
    return bub, free
