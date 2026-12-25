#!/bin/bash
# Jan-6 runs on omen (notes/run-plan-jan.md): R1 use tests, R8 PLDM fix,
# R4 fan, R7 probe width, LeWM no-predictor reference. No JEPA here.
# Two lanes at a time (13 GB RAM each, see memory notes). Skips finished work.
#
# Before starting (from the Mac):
#   rsync -a ckpt_pod/pldm_{pendulum,cartpole,reacher} sra@10.140.40.101:~/sarayu/stable-worldmodel/ckpt/realwm/
#   rsync -a scripts/realwm/ runs/omen_r.sh sra@10.140.40.101:~/sarayu/stable-worldmodel/... (or git pull)
# Then on omen:  free -g; nvidia-smi;  tmux new -s sarayu-r 'bash runs/omen_r.sh'
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HOME=~/sarayu/hf
P=.venv/bin/python; L=runs/logs/realwm; mkdir -p $L runs/realwm/{use,tc_pldm,tc_save,width,fan,layers}
log(){ echo "$(date "+%F %T") [r] $*" >> $L/queue.log; }
TASKS="pendulum cartpole reacher"
# run <out.json> <cmd...>: skip if done, write via .tmp so a crash leaves no half file
run(){ local o=$1; shift; [ -f $o ] && return 0
  "$@" --out $o.tmp > $L/$(basename $o .json).log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $o) rc=$rc"; }

# ---- preflight: say what's missing, then go on with what exists
for t in $TASKS; do for f in feats/lewm_$t.npz feats/dinowm_$t.npz feats/lewmrand_$t.npz ckpt/realwm/lewm_$t ckpt/realwm/pldm_$t; do
  [ -e $f ] || log "MISSING $f"; done; done
df -h ~ | tail -1 | while read l; do log "disk: $l"; done

# ---- lane 1: R1 use tests (LeWM with erasure/steering, DINO-WM attribution only), then R4
lane1(){
  for s in 0 1 2; do for t in $TASKS; do
    [ -f feats/lewm_$t.npz ] && run runs/realwm/use/lewm_${t}_s$s.json $P scripts/realwm/use_test.py --feats feats/lewm_$t.npz --wm ckpt/realwm/lewm_$t --seed $s
    [ -f feats/dinowm_$t.npz ] && run runs/realwm/use/dinowm_${t}_s$s.json $P scripts/realwm/use_test.py --feats feats/dinowm_$t.npz --seed $s
  done; done
  # R4: save θ-conditioned predictors (seed 0), then the fan
  for t in pendulum cartpole; do
    [ -f ckpt/realwm/tc_lewm_$t/oracle.pt ] || run runs/realwm/tc_save/lewm_${t}_s0.json $P scripts/realwm/theta_cond.py --wm ckpt/realwm/lewm_$t --feats feats/lewm_$t.npz --seed 0 --save-dir ckpt/realwm/tc_lewm_$t
    [ -f runs/realwm/fan/lewm_$t.npz ] || { $P scripts/realwm/fan.py --task $t --data data/realwm/$t.h5 --wm ckpt/realwm/lewm_$t --feats feats/lewm_$t.npz --tc-dir ckpt/realwm/tc_lewm_$t --out runs/realwm/fan/lewm_$t.npz > $L/fan_$t.log 2>&1; log "fan $t rc=$?"; }
  done
  log "LANE1 DONE"; }

# ---- lane 2: R8 PLDM (extract -> θ-conditioning x3 seeds -> use tests), then R7 widths, then reference
lane2(){
  for t in $TASKS; do
    [ -d ckpt/realwm/pldm_$t ] || { log "SKIP pldm_$t (no checkpoint)"; continue; }
    [ -f feats/pldm_$t.npz ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/pldm_$t --data data/realwm/$t.h5 --out feats/pldm_$t.npz > $L/extract_pldm_$t.log 2>&1; log "extract pldm_$t rc=$?"; }
    for s in 0 1 2; do
      run runs/realwm/tc_pldm/pldm_${t}_s$s.json $P scripts/realwm/theta_cond.py --wm ckpt/realwm/pldm_$t --feats feats/pldm_$t.npz --seed $s
      run runs/realwm/use/pldm_${t}_s$s.json $P scripts/realwm/use_test.py --feats feats/pldm_$t.npz --wm ckpt/realwm/pldm_$t --seed $s
    done
  done
  for w in 16 64 1024 4096; do for m in lewm lewmrand; do for t in $TASKS; do for s in 0 1 2; do
    [ -f feats/${m}_$t.npz ] && run runs/realwm/width/${m}_${t}_w${w}_s$s.json $P scripts/realwm/controls.py --feats feats/${m}_$t.npz --seed $s --width $w
  done; done; done; done
  # no-predictor reference for the V-JEPA layer-wise probes (pod P-B)
  for t in $TASKS; do
    [ -f feats/layers/lewm_${t}_copy.npz ] || $P scripts/realwm/vjepa_layers.py --from-feats feats/lewm_$t.npz --out feats/layers/lewm_${t}_copy.npz >> $L/layers_ref.log 2>&1
    for s in 0 1 2; do run runs/realwm/layers/lewm_copy_${t}_s$s.json $P scripts/realwm/controls.py --feats feats/layers/lewm_${t}_copy.npz --seed $s; done
  done
  log "LANE2 DONE"; }

log "OMEN R START"
lane1 & lane2 & wait
$P scripts/realwm/summarize_r.py runs/realwm/use runs/realwm/tc_pldm runs/realwm/width runs/realwm/layers > runs/realwm/summary_r.txt 2>&1
log "OMEN R ALL DONE (summary: runs/realwm/summary_r.txt)"
