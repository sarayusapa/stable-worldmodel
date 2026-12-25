#!/bin/bash
# Stop the 8-wide reacher layer probes in pod_par.sh (GPU OOM); pod_layerfix.sh re-runs them 2-wide.
cd /workspace/swm
until grep -q "layers reacher rc" runs/logs/pod2/queue.log; do sleep 10; done
for i in $(seq 1 30); do pkill -f "xargs -P 8" ; pkill -f "controls.py --feats feats/layers/vjepa2_l_L.._reacher"; sleep 2; done
rm -f runs/realwm/pod2/layer_*reacher*.tmp
echo "$(date "+%F %T") guard: stopped 8-wide reacher layer probes" >> runs/logs/pod2/queue.log
