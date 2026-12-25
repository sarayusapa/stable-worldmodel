#!/bin/bash
# PLDM planning robustness, matching LeWM (wmplan_ood / wmplan_tcseeds / wmplan_ctx). Waits for the
# real-video lane, then one job at a time:  C θ out of range   B θ-models seeds 1,2   D probe context 2/4
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; mkdir -p $L runs/realwm/{wmplan_pldm_ood,wmplan_pldm_tcseeds,wmplan_pldm_ctx,tc_save}
log(){ echo "$(date "+%F %T") [pldm2] $*" >> $L/queue.log; }
T="pendulum cartpole reacher"
run(){ local o=$1; shift; [ -f $o ] && return 0
  "$@" --out $o.tmp > $L/$(basename $(dirname $o))_$(basename $o .json).log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $(dirname $o))/$(basename $o) rc=$rc"; }
tcsave(){ local wm=$1 t=$2 s=$3 d=$4
  [ -f $d/oracle.pt ] || run runs/realwm/tc_save/${wm}_${t}_s$s.json $P scripts/realwm/theta_cond.py --wm ckpt/realwm/${wm}_$t --feats feats/${wm}_$t.npz --seed $s --save-dir $d; }
pl(){ local t=$1; shift; echo $P scripts/realwm/wm_plan.py --task $t --wm ckpt/realwm/pldm_$t --feats feats/pldm_$t.npz "$@"; }
while tmux has-session -t =sarayu-pvtc 2>/dev/null; do sleep 30; done
for s in 0 1 2; do for t in $T; do
  run runs/realwm/wmplan_pldm_ood/${t}_s$s.json $(pl $t --tc-dir ckpt/realwm/tc_pldm_$t --seed $s --theta-range 0.25,4 --ood); done; done
for s in 1 2; do for t in $T; do
  tcsave pldm $t $s ckpt/realwm/tc_pldm_${t}_s$s
  run runs/realwm/wmplan_pldm_tcseeds/${t}_tc${s}_s$s.json $(pl $t --tc-dir ckpt/realwm/tc_pldm_${t}_s$s --seed $s); done; done
for k in 2 4; do for s in 0 1 2; do for t in $T; do
  run runs/realwm/wmplan_pldm_ctx/${t}_ctx${k}_s$s.json $(pl $t --tc-dir ckpt/realwm/tc_pldm_$t --seed $s --ctx $k --variants probe); done; done; done
log "PLDM2 DONE"
