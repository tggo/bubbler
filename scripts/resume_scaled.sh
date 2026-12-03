#!/bin/bash
# Continue the scaled run from an already-launched batch inpaint.
set -u
cd "$(dirname "$0")/.."
HOST=${HOST:?set HOST to the ssh host with a GPU}
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "waiting for batch inpaint"
until ssh "$HOST" 'grep -q "\"stage\": \"done\"" ~/bubble-placer/batch/_batch_status.json' 2>/dev/null; do
  sleep 60
done
ssh "$HOST" 'cat ~/bubble-placer/batch/_batch_status.json'; echo
python3 cli.py clean-batch --step collect --host "$HOST" --model lama 2>&1 | tail -1

log "building samples"
python3 cli.py build --backend lama 2>&1 | tail -1

log "training"
python3 scripts/train_heatmap.py --epochs 45 2>&1 | grep -E "samples \||^ep +([0-9]*[05]) |^best"

log "evaluating on held-out pages"
python3 scripts/eval_holdout.py 2>&1 | tail -20
log "done"
