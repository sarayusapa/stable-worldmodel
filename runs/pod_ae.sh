#!/bin/bash
# No-dynamics control: LeWM encoder trained as a frame autoencoder -> probe.
cd /workspace/swm; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod; mkdir -p $L runs/realwm/pod feats
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
for t in pendulum cartpole reacher; do
  f=feats/ae_$t.npz
  [ -f $f ] || { $P scripts/realwm/ae_feats.py --data data/realwm/$t.h5 --out $f --epochs 10 > $L/ae_$t.log 2>&1; log "train ae_$t rc=$?"; }
  for seed in 0 1 2; do n=ae_${t}_s$seed; [ -f runs/realwm/pod/$n.json ] && continue
    $P scripts/realwm/controls.py --feats $f --seed $seed --dummy --out runs/realwm/pod/$n.json.tmp > $L/$n.log 2>&1; rc=$?
    [ $rc -eq 0 ] && mv runs/realwm/pod/$n.json.tmp runs/realwm/pod/$n.json; log "$n rc=$rc"; done
done; log "AE DONE"
