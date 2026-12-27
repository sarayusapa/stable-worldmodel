#!/bin/bash
# Waits until 00:00 (omen is left free until then), re-checks the three smoke tests that were fixed
# (R11, R12, planning with an aux-loss model), then runs laneA and laneB side by side (2 GPU slots).
cd ~/sarayu/stable-worldmodel
L=runs/logs/realwm/r3; mkdir -p $L
log(){ echo "$(date "+%F %T") [r3 midnight] $*" >> $L/queue.log; }
now=$(date +%s); start=$(date -d 'tomorrow 00:00' +%s)
[ $(date +%H) = 00 ] && start=$now
log "waiting $(( (start - now) / 60 )) min until $(date -d @$start '+%F %T')"
sleep $(( start - now > 0 ? start - now : 0 ))
export MUJOCO_GL=egl
P=.venv/bin/python; S=runs/realwm/r3_smoke; t=cartpole; W="--wm ckpt/realwm/lewm_$t --feats feats/lewm_$t.npz"
$P scripts/realwm/r11_switch.py --task $t --data data/realwm/$t.h5 $W --tc-dir ckpt/realwm/tc_lewm_$t --n-eps 4 --pre 12 --post 14 --probe-steps 50 --out $S/r11.json > $L/smoke_r11.log 2>&1; log "smoke r11 rc=$?"
$P scripts/realwm/r12_hier.py --task $t $W --episodes 3 --segments 2 --seg-len 4 --iters 5 --restarts 2 --samples 16 --cem-iters 2 --probe-steps 50 --dec-steps 50 --out $S/r12.json > $L/smoke_r12.log 2>&1; log "smoke r12 rc=$?"
$P scripts/realwm/wm_plan.py --task $t $W --tc-dir $S/aux_persistence --episodes 3 --horizon 4 --variants frozen,control --probe-steps 50 --dec-steps 50 --samples 16 --iters 2 --out $S/plan_aux.json > $L/smoke_plan_aux.log 2>&1; log "smoke plan_aux rc=$?"
log "starting laneA + laneB"
bash runs/omen_round3.sh laneA &
bash runs/omen_round3.sh laneB &
wait
log "laneA + laneB finished"
