#!/bin/bash
# Real world models x real dm_control tasks (notes/plan-real-wms.md).
# Phase 1: data (CPU + EGL render). Phase 2: two GPU lanes (DINO-WM, LeWM),
# each: train -> extract -> principle. Max 2 GPU jobs at once.
cd ~/sarayu/stable-worldmodel
export OMP_NUM_THREADS=4 MUJOCO_GL=egl
P=.venv/bin/python; D=data/realwm; L=runs/logs/realwm; mkdir -p $L runs/realwm feats ckpt/realwm
log(){ echo "$(date '+%F %T') $*" | tee -a $L/queue.log; }
wait_mem(){ while [ $(free -g | awk '/Mem:/{print $7}') -lt $1 ]; do sleep 60; done; }

eval_wm(){ # name ckpt task
  $P scripts/realwm/extract.py --wm $2 --data $D/$3.h5 --out feats/$1.npz > $L/extract_$1.log 2>&1 \
  && $P scripts/realwm/principle.py --feats feats/$1.npz --out runs/realwm/$1.json > $L/principle_$1.log 2>&1
  log "eval $1 exit $?"
}

log "phase 1: data"
for t in pendulum cartpole reacher; do
  [ -f $D/$t.h5 ] || $P scripts/realwm/gen_dmc.py --task $t --episodes 1000 --steps 50 --out $D/$t.h5 > $L/gen_$t.log 2>&1
  log "gen $t exit $? $(du -h $D/$t.h5 | cut -f1)"
done

lane_dino(){
  for t in pendulum cartpole reacher; do
    wait_mem 16
    $P scripts/realwm/train_wm.py --kind dinowm --data $D/$t.h5 --out ckpt/realwm/dinowm_$t --epochs 10 > $L/train_dinowm_$t.log 2>&1
    log "train dinowm_$t exit $?"
    eval_wm dinowm_$t ckpt/realwm/dinowm_$t $t
  done
}
lane_lewm(){
  eval_wm lewmpre_reacher ckpt/realwm/lewm_reacher_pretrained reacher   # off-the-shelf
  for t in reacher pendulum cartpole; do
    wait_mem 16
    $P scripts/realwm/train_wm.py --kind lewm --data $D/$t.h5 --out ckpt/realwm/lewm_$t --epochs 30 > $L/train_lewm_$t.log 2>&1
    log "train lewm_$t exit $?"
    eval_wm lewm_$t ckpt/realwm/lewm_$t $t
  done
  wait_mem 16
  $P scripts/realwm/train_wm.py --kind lewm --init ckpt/realwm/lewm_reacher_pretrained --data $D/reacher.h5 --out ckpt/realwm/lewmft_reacher --epochs 10 --lr 3e-5 > $L/train_lewmft_reacher.log 2>&1
  log "train lewmft_reacher exit $?"
  eval_wm lewmft_reacher ckpt/realwm/lewmft_reacher reacher
}
log "phase 2: models"
lane_dino & lane_lewm & wait
$P scripts/realwm/summarize.py runs/realwm/*.json > runs/realwm/SUMMARY.txt 2>&1
log "ALL DONE"
