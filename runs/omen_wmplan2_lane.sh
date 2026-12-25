#!/bin/bash
# Extra lanes for omen_wmplan2.sh: bash runs/omen_wmplan2_lane.sh ood|ctx
# Each item is claimed with mkdir (lock) so lanes never run the same job twice.
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm
log(){ echo "$(date "+%F %T") [wmplan2-$1] $2" >> $L/queue.log; }
T="pendulum cartpole reacher"
run(){ local lane=$1 o=$2; shift 2; [ -f $o ] && return 0; mkdir $o.lock 2>/dev/null || return 0
  "$@" --out $o.tmp > $L/$(basename $(dirname $o))_$(basename $o .json).log 2>&1; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; rmdir $o.lock; log $lane "$(basename $(dirname $o))/$(basename $o) rc=$rc"; }
if [ "$1" = ood ]; then
  for s in 0 1 2; do for t in $T; do
    run ood runs/realwm/wmplan_ood/${t}_s$s.json $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_$t --seed $s --theta-range 0.25,4 --ood
  done; done
else
  for k in 2 4; do for s in 0 1 2; do for t in $T; do
    run ctx runs/realwm/wmplan_ctx/${t}_ctx${k}_s$s.json $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_$t --seed $s --ctx $k --variants probe
  done; done; done
fi
log $1 "LANE DONE"
