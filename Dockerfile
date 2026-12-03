# bubble-placer HTTP service (service/server.py). One file, two images (see Makefile):
#
#   make cpu   ->  bubbler:cpu   (default build args)
#   make gpu   ->  bubbler:gpu   (--build-arg TORCH=cu128 --build-arg DEVICE=cuda)
#
#   docker run -p 8021:8021 -v /path/to/face_yolov8m.pt:/app/models/face_yolov8m.pt:ro bubbler:cpu
#   docker run --gpus all -p 8021:8021 -v ...:ro bubbler:gpu      (needs nvidia-container-toolkit)
#
# The face model is not bundled: bring any ultralytics YOLOv8 face model (see README -> Install).
# Person silhouettes need SAM3 on a ComfyUI server: add -e BP_COMFY=http://host:8188, otherwise
# bodies are guessed from the face boxes.
FROM python:3.11-slim
ARG TORCH=cpu
ARG DEVICE=cpu

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# torch and torchvision together (CPU or CUDA wheels; the CUDA ones bring their own runtime), from the same index: ultralytics pulls torchvision from
# PyPI otherwise, built against another torch, and every detection fails ("torchvision::nms
# does not exist") while detect_faces quietly returns no faces.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/${TORCH}
RUN pip install --no-cache-dir "numpy>=1.24" "opencv-python-headless>=4.8" "Pillow>=10.0" \
    "fonttools>=4.40" "ultralytics>=8.1" "aiohttp>=3.9"

COPY bubble_placer bubble_placer
COPY scripts scripts
COPY service service
COPY assets assets
RUN python3 scripts/fetch_fonts.py && mkdir -p models history

ENV BP_DEVICE=${DEVICE} BP_HISTORY=/app/history PYTHONUNBUFFERED=1
EXPOSE 8021
HEALTHCHECK --interval=30s --timeout=5s CMD python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8021/health')"
CMD ["python3", "service/server.py", "--host", "0.0.0.0", "--port", "8021"]
