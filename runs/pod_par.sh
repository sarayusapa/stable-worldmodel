#!/bin/bash
# Max-parallel version of pod_r.sh (same functions, same outputs in runs/realwm/pod2).
# Every task / model gets its own lane; V-JEPA lanes start as soon as their checkpoint has uploaded.
# At the end: one sequential pass of pod_r.sh re-runs anything that failed (it skips finished items).
cd /workspace/swm
source <(sed -n '1,/^log "POD R START/p' runs/pod_r.sh | sed '$d')
log "POD PAR START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
ok_ck(){ [ -f ckpt/realwm/$1/UPLOADED ]; }  # the Mac touches UPLOADED after a complete rsync
# layer-wise: extract per task, then its probes 8 at a time
layers_par(){ local t=$1
  ls $R/layer_vjepa2_l_L*_${t}_s2.json >/dev/null 2>&1 && return
  ls feats/layers/vjepa2_l_L*_$t.npz >/dev/null 2>&1 || { $P scripts/realwm/vjepa_layers.py --kind vjepa2_l --data data/realwm/$t.h5 --out-dir feats/layers > $L/layers_$t.log 2>&1; log "layers $t rc=$?"; }
  export -f run gpu_run log; export P L R SLOTS
  for f in feats/layers/vjepa2_l_L*_$t.npz; do for s in 0 1 2; do echo "layer_$(basename $f .npz)_s$s $f $s"; done; done |
    xargs -P 8 -L 1 bash -c 'run $0 $P scripts/realwm/controls.py --feats $1 --seed $2'
  log "LANE LAYERS $t DONE"; }
for t in $TASKS; do layers_par $t & done
for t in $TASKS; do laneSup $t & done
for k in vjepa2_l vjepa2_h vjepa2_g; do for t in $TASKS; do
  [ -d ckpt/realwm/${k}_$t ] || continue
  { until ok_ck ${k}_$t; do sleep 60; done; laneV $k $t; } &
done; done
for t in $TASKS; do laneTC $t & done
wait
log "PAR DONE, sequential retry pass"
MODE=all bash runs/pod_r.sh
