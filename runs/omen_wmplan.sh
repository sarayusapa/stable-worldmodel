#!/bin/bash
# θ-conditioned planning through the world model (scripts/realwm/wm_plan.py). One job at a time.
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/realwm/wmplan; mkdir -p $L $R
log(){ echo "$(date "+%F %T") [wmplan] $*" >> $L/queue.log; }
[ -f runs/realwm/wmplan_try/pendulum_s0.json ] && mv runs/realwm/wmplan_try/pendulum_s0.json $R/
[ -f ckpt/realwm/tc_lewm_reacher/oracle.pt ] || { $P scripts/realwm/theta_cond.py --wm ckpt/realwm/lewm_reacher --feats feats/lewm_reacher.npz --seed 0 --save-dir ckpt/realwm/tc_lewm_reacher --out runs/realwm/tc_save/lewm_reacher_s0.json > $L/tc_save_reacher.log 2>&1; log "tc_save reacher rc=$?"; }
for s in 0 1 2; do for t in pendulum cartpole reacher; do o=$R/${t}_s$s.json; [ -f $o ] && continue
  $P scripts/realwm/wm_plan.py --task $t --tc-dir ckpt/realwm/tc_lewm_$t --seed $s --out $o.tmp > $L/wmplan_${t}_s$s.log 2>&1; rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "${t}_s$s rc=$rc"; done; done
log "WMPLAN DONE"
