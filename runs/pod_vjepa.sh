#!/bin/bash
# V-JEPA 2 (L/H/G frozen encoder + trained action-conditioned predictor) on
# dm_control: train -> extract -> controls (3 seeds, dummy) -> state-free +
# direct fit (1 seed) -> scrambled-time control. One lane per task.
# GPU memory: one encode step (train/extract) and one probe step at a time.
cd /workspace/swm
export HF_HOME=/workspace/hf MUJOCO_GL=egl OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod; mkdir -p $L runs/realwm/pod ckpt/realwm feats
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
ENC="flock /tmp/vj_enc.lock"; PRB="flock /tmp/vj_probe.lock"
run(){ local name=$1; shift; [ -f runs/realwm/pod/$name.json ] && return 0
  $PRB "$@" --out runs/realwm/pod/$name.json.tmp > $L/$name.log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv runs/realwm/pod/$name.json.tmp runs/realwm/pod/$name.json; log "$name rc=$rc"; }
lane(){ local t=$1 s k w f
  for s in l h g; do k=vjepa2_$s; w=${k}_$t
    grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { $ENC $P scripts/realwm/train_wm.py --kind $k --data data/realwm/$t.h5 --out ckpt/realwm/$w --epochs 10 > $L/train_$w.log 2>&1; log "train $w rc=$?"; }
    grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { log "SKIP $w (not trained)"; continue; }
    f=feats/$w.npz
    [ -f $f ] || { $ENC $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f > $L/extract_$w.log 2>&1; log "extract $w rc=$?"; }
    for seed in 0 1 2; do run ${w}_s$seed $P scripts/realwm/controls.py --feats $f --seed $seed --dummy; done
    run sf_${w}_s0 $P scripts/realwm/statefree.py --feats $f --seed 0
    f=feats/${w}_shuf.npz
    [ -f runs/realwm/pod/shuf_${w}_s0.json ] || [ -f $f ] || { $ENC $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f --shuffle-frames > $L/extract_${w}_shuf.log 2>&1; log "extract ${w}_shuf rc=$?"; }
    run shuf_${w}_s0 $P scripts/realwm/controls.py --feats $f --seed 0
    # free disk once this model's results exist (features are reproducible)
    [ -f runs/realwm/pod/shuf_${w}_s0.json ] && [ -f runs/realwm/pod/${w}_s2.json ] && [ -f runs/realwm/pod/sf_${w}_s0.json ] && rm -f feats/$w.npz feats/${w}_shuf.npz
  done; log "LANE $t DONE"; }
log "POD VJEPA START (locked)"
lane reacher & lane cartpole & lane pendulum & wait
log "POD VJEPA ALL DONE"
