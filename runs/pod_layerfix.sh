#!/bin/bash
# Re-runs layer-wise probes that failed (GPU OOM: each probe ~25 GB), 2 at a time, up to 4 passes,
# per task after its own lane finished.
cd /workspace/swm
source <(sed -n '1,/^log "POD R START/p' runs/pod_r.sh | sed '$d')
export -f run log; export P L R
for t in cartpole pendulum reacher; do
  until grep -q "LANE LAYERS $t DONE" $L/queue.log; do sleep 60; done
  for pass in 1 2 3 4; do
    todo=$(for f in feats/layers/vjepa2_l_L*_$t.npz; do for s in 0 1 2; do
      n=layer_$(basename $f .npz)_s$s; [ -f $R/$n.json ] || echo "$n $f $s"; done; done)
    [ -z "$todo" ] && break
    echo "$todo" | xargs -P 2 -L 1 bash -c 'run $0 $P scripts/realwm/controls.py --feats $1 --seed $2'
  done
  log "LAYERFIX $t DONE"
done
