#!/bin/bash
# Physion++: frozen encoder features of the pre-cut clip -> logistic readout -> accuracy.
cd /workspace/swm; export HF_HOME=/workspace/hf OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/pod; mkdir -p $L runs/bench/physionpp feats/physionpp
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
for m in vjepa2_l dinov2_s vjepa2_h vjepa2_g; do f=feats/physionpp/$m.pt
  [ -f $f ] || { $P scripts/bench/physionpp.py feats --root /workspace/bench/physionpp --model $m --out $f > $L/ppp_feats_$m.log 2>&1; log "physion++ feats $m rc=$?"; }
  $P scripts/bench/physionpp.py eval --feats $f --out runs/bench/physionpp/$m.json > $L/ppp_eval_$m.log 2>&1; log "physion++ eval $m rc=$?"
done; log "PHYSION++ DONE"
