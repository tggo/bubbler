# Docker images for the HTTP service. FACE = path to a YOLOv8 face model (not bundled).
FACE ?= $(CURDIR)/models/face_yolov8m.pt
PORT ?= 8021
COMFY ?=
CUDA ?= cu128   # cu128 covers Blackwell (RTX 50xx, sm_120); cu124 does not
RUN = docker run --rm -p $(PORT):8021 -v $(FACE):/app/models/face_yolov8m.pt:ro \
      $(if $(COMFY),-e BP_COMFY=$(COMFY))

.PHONY: cpu gpu run-cpu run-gpu
cpu:
	docker build -t bubbler:cpu .
gpu:
	docker build -t bubbler:gpu --build-arg TORCH=$(CUDA) --build-arg DEVICE=cuda .
run-cpu: cpu
	$(RUN) bubbler:cpu
run-gpu: gpu
	$(RUN) --gpus all bubbler:gpu
