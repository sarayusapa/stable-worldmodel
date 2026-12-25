#!/bin/bash
# R6a Dreamer on omen (moved off the pod; not JEPA). one task at a time (two OOM next to the Ora server on the GPU).
# full-res pixel load (peak RAM) does not overlap. tmux new -s sarayu-dreamer 'bash runs/omen_dreamer.sh'
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/realwm/dreamer; mkdir -p $L $R ckpt/realwm
log(){ echo "$(date "+%F %T") [dreamer] $*" >> $L/queue.log; }
run(){ local o=$R/$1.json; shift; [ -f $o ] && return 0
  "$@" --out $o.tmp > $L/dreamer_$(basename $o .json).log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $o) rc=$rc"; }
probes(){ local n=$1 f=$2; shift 2; for s in 0 1 2; do run ${n}_s$s $P scripts/realwm/controls.py --feats $f --seed $s "$@"; done; }
uses(){ local n=$1 f=$2; for s in 0 1 2; do run use_${n}_s$s $P scripts/realwm/use_test.py --feats $f --seed $s; done; }
one(){ local t=$1 w=dreamer_$1
  grep -q '"steps_done": 30000' ckpt/realwm/$w/meta.json 2>/dev/null || { $P scripts/realwm/dreamer_wm.py train --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --steps 30000 > $L/train_$w.log 2>&1; log "train $w rc=$?"; }
  [ -f feats/$w.npz ] || { $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --out feats/$w.npz >> $L/extract_$w.log 2>&1; log "extract $w rc=$?"; }
  [ -f feats/${w}rand.npz ] || { $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --untrained --out feats/${w}rand.npz >> $L/extract_$w.log 2>&1; log "extract ${w}rand rc=$?"; }
  [ -f feats/${w}shuf.npz ] || { $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --shuffle-frames --out feats/${w}shuf.npz >> $L/extract_$w.log 2>&1; log "extract ${w}shuf rc=$?"; }
  probes $w feats/$w.npz --dummy; probes ${w}rand feats/${w}rand.npz; probes ${w}shuf feats/${w}shuf.npz
  uses $w feats/$w.npz; log "$w DONE"; }
log "DREAMER START"
for t in ${@:-pendulum reacher cartpole}; do one $t; done
$P scripts/realwm/summarize_r.py $R > $R/summary.txt 2>&1; log "DREAMER ALL DONE ($R/summary.txt)"
