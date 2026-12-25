#!/bin/bash
# Second worker: V-JEPA 2-G for all tasks, with its own probe slot (the main
# queue does L/H first and reaches G last, so they don't overlap).
cd /workspace/swm
export HF_HOME=/workspace/hf MUJOCO_GL=egl OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
ENC="flock /tmp/vj_enc.lock"; PRB="flock /tmp/vj_probe2.lock"
run(){ local name=$1; shift; [ -f runs/realwm/pod/$name.json ] && return 0
  $PRB "$@" --out runs/realwm/pod/$name.json.tmp2 > $L/$name.log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv runs/realwm/pod/$name.json.tmp2 runs/realwm/pod/$name.json; log "$name rc=$rc (g-worker)"; }
for t in reacher cartpole pendulum; do w=vjepa2_g_$t
  grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { $ENC $P scripts/realwm/train_wm.py --kind vjepa2_g --data data/realwm/$t.h5 --out ckpt/realwm/$w --epochs 10 > $L/train_$w.log 2>&1; log "train $w rc=$? (g-worker)"; }
  grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { log "SKIP $w (g-worker)"; continue; }
  f=feats/$w.npz
  [ -f $f ] || { $ENC $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out feats/tmp_$w.npz > $L/extract_$w.log 2>&1 && mv feats/tmp_$w.npz $f; log "extract $w rc=$? (g-worker)"; }
  for seed in 0 1 2; do run ${w}_s$seed $P scripts/realwm/controls.py --feats $f --seed $seed --dummy; done
  run sf_${w}_s0 $P scripts/realwm/statefree.py --feats $f --seed 0
  f=feats/${w}_shuf.npz
  [ -f runs/realwm/pod/shuf_${w}_s0.json ] || [ -f $f ] || { $ENC $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out feats/tmp_${w}_shuf.npz --shuffle-frames > $L/extract_${w}_shuf.log 2>&1 && mv feats/tmp_${w}_shuf.npz $f; log "extract ${w}_shuf rc=$? (g-worker)"; }
  run shuf_${w}_s0 $P scripts/realwm/controls.py --feats $f --seed 0
done; log "G-WORKER DONE"
