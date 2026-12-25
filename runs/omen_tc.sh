#!/bin/bash
# Fix 3: θ-conditioned LeWM predictor (control / probe θ / true θ), 3 tasks x 3 seeds, 2 at a time.
cd ~/sarayu/stable-worldmodel; P=.venv/bin/python; L=runs/logs/realwm; mkdir -p $L runs/realwm/tc
log(){ echo "$(date "+%F %T") [tc] $*" >> $L/queue.log; }
one(){ local t=$1 s=$2 o=runs/realwm/tc/lewm_${1}_s$2.json; [ -f $o ] && return
  $P scripts/realwm/theta_cond.py --wm ckpt/realwm/lewm_$t --feats feats/lewm_$t.npz --out $o --seed $s > $L/tc_${t}_s$s.log 2>&1; log "lewm_${t}_s$s rc=$?"; }
for s in 0 1 2; do one pendulum $s & one cartpole $s & wait; one reacher $s; done
log "TC DONE"
