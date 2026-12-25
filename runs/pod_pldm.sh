#!/bin/bash
# PLDM: LeWM architecture + VCReg/temporal-alignment objective (instead of SIGReg).
cd /workspace/swm; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod; mkdir -p $L runs/realwm/pod feats ckpt/realwm
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
lane(){ local t=$1 w=pldm_$1 f=feats/pldm_$1.npz
  grep -q '"epochs_done": 30' ckpt/realwm/$w/meta.json 2>/dev/null || { $P scripts/realwm/train_wm.py --kind pldm --data data/realwm/$t.h5 --out ckpt/realwm/$w --epochs 30 > $L/train_$w.log 2>&1; log "train $w rc=$?"; }
  [ -f $f ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f > $L/extract_$w.log 2>&1; log "extract $w rc=$?"; }
  for seed in 0 1 2; do n=${w}_s$seed; [ -f runs/realwm/pod/$n.json ] && continue
    $P scripts/realwm/controls.py --feats $f --seed $seed --dummy --out runs/realwm/pod/$n.json.tmp > $L/$n.log 2>&1; rc=$?
    [ $rc -eq 0 ] && mv runs/realwm/pod/$n.json.tmp runs/realwm/pod/$n.json; log "$n rc=$rc"; done
  log "PLDM $t DONE"; }
lane pendulum & lane cartpole & lane reacher & wait; log "PLDM ALL DONE"
