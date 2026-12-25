#!/bin/bash
# PhysVid (their Table 1 protocol): frozen encoder features -> attentive readout
# trained on synthetic train -> Pearson (abs test1/test2), pair AUC (rel test1/test3 real).
cd /workspace/swm; export HF_HOME=/workspace/hf OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/pod; mkdir -p $L runs/bench/physvid feats/physvid
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
lane(){ local prop=$1 m f
  for m in vjepa2_l dinov2_s vjepa2_h vjepa2_g; do f=feats/physvid/${prop}_$m.pt
    [ -f $f ] || { $P scripts/bench/physvid.py feats --root /workspace/bench/physvid --prop $prop --model $m --out $f > $L/pv_feats_${prop}_$m.log 2>&1; log "physvid feats ${prop}_$m rc=$?"; }
    for s in 0 1 2; do o=runs/bench/physvid/${prop}_${m}_s$s.json; [ -f $o ] && continue
      $P scripts/bench/physvid.py eval --feats $f --out $o --seed $s > $L/pv_eval_${prop}_${m}_s$s.log 2>&1; log "physvid eval ${prop}_${m}_s$s rc=$?"; done
  done; log "PHYSVID $prop DONE"; }
lane friction & lane elasticity & lane viscosity & wait; log "PHYSVID ALL DONE"
