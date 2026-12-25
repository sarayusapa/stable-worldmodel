#!/bin/bash
# After everything else: re-run missing layer-wise probes one at a time (each ~25 GB GPU).
cd /workspace/swm
source <(sed -n "1,/^log \"POD R START/p" runs/pod_r.sh | sed "\$d")
until grep -q "POD R ALL DONE" $L/queue.log; do sleep 60; done
for pass in 1 2; do
  for t in pendulum cartpole reacher; do for f in feats/layers/vjepa2_l_L*_$t.npz; do [ -f $f ] || continue
    for s in 0 1 2; do run layer_$(basename $f .npz)_s$s $P scripts/realwm/controls.py --feats $f --seed $s; done; done; done; done
log "LAYER FINAL DONE (all pod work finished)"
