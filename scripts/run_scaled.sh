#!/bin/bash
# Wait for the Magi pass, then take the scaled corpus all the way to a trained, measured model.
# Every stage is cached, so a re-run after a failure only redoes what is missing.
set -u
cd "$(dirname "$0")/.."
HOST=${HOST:?set HOST to the ssh host with a GPU}
PY=${PY:-python3}
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "waiting for labelling"
until ssh "$HOST" 'grep -q "\"stage\": \"done\"" ~/bubble-placer/labels/_status.json' 2>/dev/null; do
  sleep 60
done
python3 cli.py fetch-labels --host "$HOST" 2>&1 | tail -1

log "building masks (YOLO segmentation, local)"
python3 cli.py clean-batch --step masks 2>&1 | tail -2

log "batch inpaint on $HOST"
python3 cli.py clean-batch --step run --host "$HOST" --python "$PY" 2>&1 | tail -1
until ssh "$HOST" 'grep -q "\"stage\": \"done\"" ~/bubble-placer/batch/_batch_status.json' 2>/dev/null; do
  sleep 60
done
ssh "$HOST" 'cat ~/bubble-placer/batch/_batch_status.json'; echo
python3 cli.py clean-batch --step collect --host "$HOST" --model lama 2>&1 | tail -1

log "building samples"
python3 cli.py build --backend lama 2>&1 | tail -1

log "training"
python3 scripts/train_heatmap.py --epochs 45 2>&1 | grep -E "^[0-9]+ samples|^  val|^ep +(5|10|15|20|25|30|35|40|45) |^best"

log "evaluating on held-out pages"
python3 scripts/eval_holdout.py 2>&1 | tail -20

log "done"
