# bubble-placer HTTP service (service/server.py), CPU only.
#
#   docker build -t bubbler .
#   docker run -p 8021:8021 -v /path/to/face_yolov8m.pt:/app/models/face_yolov8m.pt:ro bubbler
#
# The face model is not bundled: bring any ultralytics YOLOv8 face model (see README -> Install).
# Person silhouettes need SAM3 on a ComfyUI server: add -e BP_COMFY=http://host:8188, otherwise
# bodies are guessed from the face boxes.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU torch and torchvision together, from the same index: ultralytics pulls torchvision from
# PyPI otherwise, built against another torch, and every detection fails ("torchvision::nms
# does not exist") while detect_faces quietly returns no faces.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "numpy>=1.24" "opencv-python-headless>=4.8" "Pillow>=10.0" \
    "fonttools>=4.40" "ultralytics>=8.1" "aiohttp>=3.9"

COPY bubble_placer bubble_placer
COPY scripts scripts
COPY service service
COPY assets assets
RUN python3 scripts/fetch_fonts.py && mkdir -p models history

ENV BP_DEVICE=cpu BP_HISTORY=/app/history PYTHONUNBUFFERED=1
EXPOSE 8021
HEALTHCHECK --interval=30s --timeout=5s CMD python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8021/health')"
CMD ["python3", "service/server.py", "--host", "0.0.0.0", "--port", "8021"]
