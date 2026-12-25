#!/bin/bash
# Planning follow-ups (wm_plan.py), one job at a time:
#  A PLDM (second world model)   B LeWM θ-conditioned seeds 1,2   C θ out of range   D probe context length
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; mkdir -p $L runs/realwm/{wmplan_pldm,wmplan_tcseeds,wmplan_ood,wmplan_ctx,tc_save}
log(){ echo "$(date "+%F %T") [wmplan2] $*" >> $L/queue.log; }
T="pendulum cartpole reacher"
run(){ local o=$1; shift; [ -f $o ] && return 0
  "$@" --out $o.tmp > $L/$(basename $(dirname $o))_$(basename $o .json).log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $(dirname $o))/$(basename $o) rc=$rc"; }
tcsave(){ local wm=$1 t=$2 s=$3 d=$4   # θ-conditioned predictors, saved
  [ -f $d/oracle.pt ] || run runs/realwm/tc_save/${wm}_${t}_s$s.json $P scripts/realwm/theta_cond.py --wm ckpt/realwm/${wm}_$t --feats feats/${wm}_$t.npz --seed $s --save-dir $d; }
# A: PLDM
for t in $T; do tcsave pldm $t 0 ckpt/realwm/tc_pldm_$t; done
for s in 0 1 2; do for t in $T; do
  run runs/realwm/wmplan_pldm/${t}_s$s.json $P scripts/realwm/wm_plan.py --task $t --wm ckpt/realwm/pldm_$t --feats feats/pldm_$t.npz --tc-dir ckpt/realwm/tc_pldm_$t --seed $s
done; done
# B: LeWM θ-conditioned models trained with seeds 1, 2 (planning seed = training seed)
for s in 1 2; do for t in $T; do
  tcsave lewm $t $s ckpt/realwm/tc_lewm_${t}_s$s
  run runs/realwm/wmplan_tcseeds/${t}_tc${s}_s$s.json $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_${t}_s$s --seed $s
done; done
# C: θ outside the training range (x0.25-4, one parameter per episode outside x0.5-2)
for s in 0 1 2; do for t in $T; do
  run runs/realwm/wmplan_ood/${t}_s$s.json $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_$t --seed $s --theta-range 0.25,4 --ood
done; done
# D: how many context steps the probe needs (8 = main run); probe variant only
for k in 2 4; do for s in 0 1 2; do for t in $T; do
  run runs/realwm/wmplan_ctx/${t}_ctx${k}_s$s.json $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_$t --seed $s --ctx $k --variants probe
done; done; done
log "WMPLAN2 DONE"
