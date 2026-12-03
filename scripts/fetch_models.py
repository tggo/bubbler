#!/usr/bin/env python3
"""Download the balloon models. Weights are gitignored; this is how you get them.

    python3 scripts/fetch_models.py
"""
import os
import shutil

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WANT = [
    # YOLO11n-seg, class 'balloon', mAP@50 99.1 — the mask source. Apache-2.0.
    ("huyvux3005/manga109-segmentation-bubble", "best.pt", "m109seg.pt"),
    # yolov8m-seg, 'speech bubble'. GPL-3.0 — kept for comparison, not used by default.
    ("kitsumed/yolov8m_seg-speech-bubble", "model.pt", "kitsumed-seg.pt"),
    # yolov8m det, classes text_bubble / text_free. 8k manga+webtoon+manhua+western. Apache-2.0.
    # The only one that says whether lettering has a balloon at all.
    ("ogkalu/comic-speech-bubble-detector-yolov8m", "comic-speech-bubble-detector.pt",
     "ogkalu-det.pt"),
]

os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
for repo, fn, out in WANT:
    dst = os.path.join(ROOT, "models", out)
    if os.path.exists(dst):
        print(f"{out}: present")
        continue
    shutil.copy(hf_hub_download(repo, fn), dst)
    print(f"{out}: {os.path.getsize(dst)/1e6:.1f} MB from {repo}")
