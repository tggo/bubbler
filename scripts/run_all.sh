#!/bin/bash
# Wait for the LaMa erase pass, then take the corpus all the way to a report.
# Everything here is cached/resumable, so a re-run after a failure costs only the missing work.
set -u
cd "$(dirname "$0")/.."
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "waiting for the lama pass"
while pgrep -f "cli.py clean --backend lama" > /dev/null; do sleep 30; done
log "lama pages: $(ls data/clean/lama/*.jpg 2>/dev/null | wc -l | tr -d ' ')"

# cv2 is the baseline the leak numbers are measured against, and it is CPU-only — run it after
# lama rather than beside it so the two do not fight over cores and skew nothing but wall-clock.
log "cv2 baseline erase"
python3 cli.py clean --backend cv2 2>&1 | tail -2

log "building samples from the lama pages"
python3 cli.py build --backend lama 2>&1 | tail -2

log "eval"
python3 cli.py eval --placers heuristic,top-center,random --visual 24 2>&1 | tail -6

log "leak: erased vs real art"
python3 scripts/leak_probe.py data/clean/cv2 data/clean/lama 2>&1 | tail -4

log "leak: real balloon vs decoy, and per source"
python3 - <<'PY'
import os, sys, json, collections
sys.path.insert(0, "scripts")
import leak_probe as lp
from bubble_placer.sources import source_of

both = {f for f in os.listdir("data/clean/lama") if f.endswith(".json")} & \
       {f for f in os.listdir("data/clean/cv2") if f.endswith(".json")}
print(f"matched pages: {len(both)}\n")
print(f"{'backend':<6} {'source':<8} {'probe':<14} {'pages':>6} {'patches':>8} {'AUC':>7}")
by_src = collections.defaultdict(set)
for f in both:
    by_src[source_of(f[:-5]).key].add(f)
for d in ("data/clean/cv2", "data/clean/lama"):
    b = os.path.basename(d)
    for probe, fn in (("erased-vs-art", lp.probe), ("real-vs-decoy", lp.probe_discriminative)):
        for src in ["ALL"] + sorted(by_src):
            sel = both if src == "ALL" else by_src[src]
            r = fn(d, only=sel)
            if "error" in r:
                print(f"{b:<6} {src:<8} {probe:<14} {'-':>6} {r['n']:>8} {'n/a':>7}")
            else:
                print(f"{b:<6} {src:<8} {probe:<14} {r['pages']:>6} {r['patches']:>8} {r['auc']:>7.3f}")
PY

log "done -> reports/eval.html"
