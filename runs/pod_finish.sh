#!/bin/bash
# Fast finish: only the missing V-JEPA 2 runs, in parallel, 1 seed first.
cd /workspace/swm; export HF_HOME=/workspace/hf MUJOCO_GL=egl OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod; R=runs/realwm/pod
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
probe(){ local w=$1 seed=$2; [ -f $R/${w}_s$seed.json ] && return 0
  $P scripts/realwm/controls.py --feats feats/$w.npz --seed $seed --dummy --out $R/${w}_s$seed.json.tmp > $L/${w}_s$seed.log 2>&1 && mv $R/${w}_s$seed.json.tmp $R/${w}_s$seed.json; log "${w}_s$seed rc=$? (finish)"; }
job(){ local k=$1 t=$2 w=$1_$2
  grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { $P scripts/realwm/train_wm.py --kind $k --data data/realwm/$t.h5 --out ckpt/realwm/$w --epochs 10 > $L/train_$w.log 2>&1; log "train $w rc=$? (finish)"; }
  [ -f feats/$w.npz ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out feats/tmp_$w.npz > $L/extract_$w.log 2>&1 && mv feats/tmp_$w.npz feats/$w.npz; log "extract $w rc=$? (finish)"; }
  probe $w 0; }
job vjepa2_h pendulum & job vjepa2_g cartpole & job vjepa2_g pendulum & wait
log "FINISH seed0 DONE"
for w in vjepa2_h_pendulum vjepa2_g_cartpole vjepa2_g_pendulum; do probe $w 1 & done; wait
for w in vjepa2_h_pendulum vjepa2_g_cartpole vjepa2_g_pendulum; do probe $w 2 & done; wait
log "FINISH ALL DONE"
