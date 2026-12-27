#!/bin/bash
# Round 3 (R9-R16, notes/run-plan-jan.md). Usage, from the repo root on omen (or a pod):
#   bash runs/omen_round3.sh smoke        every new script, tiny settings, CartPole LeWM (~10 min)
#   bash runs/omen_round3.sh laneA        R9 where θ is lost, R10 counterfactuals, R16 flag
#   bash runs/omen_round3.sh laneB        R11 switch (prediction + planning), re-plan interval sweep
#   bash runs/omen_round3.sh laneC        R12 hierarchy, R13/R14 aux losses (+ planning with them), R15 active id
#   bash runs/omen_round3.sh laneD        R17 PushT-Slide (check, data, train LeWM + PLDM, probe, θ fix, use, R9)
# Env: REPO (repo root), SLOTS (parallel GPU jobs), OMP (threads per job), BG=1 (jobs inside a lane run in
# parallel up to SLOTS; without it each lane runs one job at a time, as on omen). Handoff: notes/HANDOFF-POD-R3.md
# GPU jobs share SLOTS lock files (default 2: omen is shared with the Ora server); a job that hits
# CUDA OOM is retried up to 6 times. Finished outputs are skipped, so lanes can be re-launched.
cd "${REPO:-$HOME/sarayu/stable-worldmodel}"
export MUJOCO_GL=egl OMP_NUM_THREADS=${OMP:-4}
P=.venv/bin/python; L=runs/logs/realwm/r3; mkdir -p $L
SLOTS=${SLOTS:-2}
T="pendulum cartpole reacher"
log(){ echo "$(date "+%F %T") [r3 $MODE] $*" >> $L/queue.log; }

gpu_run(){  # gpu_run <logfile> cmd...  (waits for a free slot, retries on CUDA OOM)
  local lf=$1; shift
  for try in 1 2 3 4 5 6; do
    while true; do
      for i in $(seq 1 $SLOTS); do
        exec {fd}>/tmp/sarayu_r3_slot$i.lock
        if flock -n $fd; then "$@" > $lf 2>&1; local rc=$?; flock -u $fd; exec {fd}>&-
          if [ $rc -ne 0 ] && grep -q "CUDA out of memory\|OutOfMemoryError" $lf; then log "OOM retry $try: $lf"; sleep 60; continue 3; fi
          return $rc; fi
        exec {fd}>&-
      done
      sleep 20
    done
  done
  return 1
}
run(){  # run <out.json> cmd...   (cmd gets --out <tmp>)
  local o=$1; shift; [ -f $o ] && return 0; mkdir -p $(dirname $o)
  local lf=$L/$(basename $(dirname $o))_$(basename $o .json).log
  gpu_run $lf "$@" --out $o.tmp; local rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $(dirname $o))/$(basename $o) rc=$rc"; return $rc
}
bg(){ if [ "${BG:-0}" = 1 ]; then "$@" & else "$@"; fi; }  # BG=1: launch jobs in the background, the SLOTS locks throttle them
tcdir(){ local m=$1 t=$2 s=$3; [ $s -eq 0 ] && echo ckpt/realwm/tc_${m}_$t || echo ckpt/realwm/tc_${m}_${t}_s$s; }
tcsave(){ local m=$1 t=$2 s=$3 d=$(tcdir $1 $2 $3)
  [ -f $d/oracle.pt ] || run runs/realwm/tc_save/${m}_${t}_s$s.json $P scripts/realwm/theta_cond.py \
    --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --seed $s --save-dir $d; }
ood_feats(){ local m=$1 t=$2 f=feats/${m}_${t}_ood.npz
  [ -f $f ] && return 0
  [ -f data/realwm/${t}_ood.h5 ] || { $P scripts/realwm/gen_dmc.py --task $t --episodes 200 --theta-ood \
      --seed 77 --out data/realwm/${t}_ood.h5 > $L/gen_${t}_ood.log 2>&1; log "gen ${t}_ood rc=$?"; }
  gpu_run $L/extract_${m}_${t}_ood.log $P scripts/realwm/extract.py --wm ckpt/realwm/${m}_$t \
    --data data/realwm/${t}_ood.h5 --out $f; log "extract ${m}_${t}_ood rc=$?"; }

MODE=$1
case $MODE in
smoke)
  S=runs/realwm/r3_smoke; rm -rf $S; mkdir -p $S; t=cartpole; m=lewm; W="--wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz"
  ok(){ log "smoke $1 rc=$2"; echo "smoke $1 rc=$2"; }
  $P scripts/realwm/r9_where.py $W --probe-steps 50 --ks 0,1,2 --out $S/r9.json > $L/smoke_r9.log 2>&1; ok r9 $?
  $P scripts/realwm/r10_cf.py --task $t --data data/realwm/$t.h5 $W --tc-dir $(tcdir $m $t 0) --n-eps 2 --horizon 5 --out $S/r10.json > $L/smoke_r10.log 2>&1; ok r10 $?
  $P scripts/realwm/r11_switch.py --task $t --data data/realwm/$t.h5 $W --tc-dir $(tcdir $m $t 0) --n-eps 4 --pre 12 --post 14 --probe-steps 50 --out $S/r11.json > $L/smoke_r11.log 2>&1; ok r11 $?
  $P scripts/realwm/wm_plan.py --task $t $W --tc-dir $(tcdir $m $t 0) --episodes 4 --horizon 6 --replan-every 3 --switch --variants frozen,probe_stale,probe,oracle --probe-steps 50 --dec-steps 50 --samples 32 --iters 2 --out $S/plan_switch.json > $L/smoke_plan.log 2>&1; ok plan_switch $?
  $P scripts/realwm/r12_hier.py --task $t $W --episodes 3 --segments 2 --seg-len 4 --iters 5 --restarts 2 --samples 16 --cem-iters 2 --probe-steps 50 --dec-steps 50 --out $S/r12.json > $L/smoke_r12.log 2>&1; ok r12 $?
  for loss in none persistence utilisation; do
    $P scripts/realwm/r13_aux.py $W --loss $loss --steps 20 --probe-steps 50 --save-dir $S/aux_$loss --out $S/r13_$loss.json > $L/smoke_r13_$loss.log 2>&1; ok r13_$loss $?; done
  $P scripts/realwm/wm_plan.py --task $t $W --tc-dir $S/aux_persistence --episodes 3 --horizon 4 --variants frozen,control --probe-steps 50 --dec-steps 50 --samples 16 --iters 2 --out $S/plan_aux.json > $L/smoke_plan_aux.log 2>&1; ok plan_aux $?
  $P scripts/realwm/r15_active.py --task $t --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --episodes 3 --horizon 3 --iters 5 --restarts 2 --probe-steps 50 --out $S/r15.json > $L/smoke_r15.log 2>&1; ok r15 $?
  $P scripts/realwm/r16_flag.py --feats feats/${m}_$t.npz --ood feats/${m}_$t.npz --probe-steps 50 --out $S/r16.json > $L/smoke_r16.log 2>&1; ok r16 $?
  ;;
laneA)
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    bg run runs/realwm/r9_where/${m}_${t}_s$s.json $P scripts/realwm/r9_where.py --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --seed $s
  done; done; done
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    tcsave $m $t $s
    bg run runs/realwm/r10_cf/${m}_${t}_s$s.json $P scripts/realwm/r10_cf.py --task $t --data data/realwm/$t.h5 \
      --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --tc-dir $(tcdir $m $t $s) --seed $s
  done; done; done
  for m in lewm pldm; do for t in $T; do ood_feats $m $t; for s in 0 1 2; do
    bg run runs/realwm/r16_flag/${m}_${t}_s$s.json $P scripts/realwm/r16_flag.py --feats feats/${m}_$t.npz --ood feats/${m}_${t}_ood.npz --seed $s
  done; done; done
  wait; log "laneA done" ;;
laneB)
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    tcsave $m $t $s
    bg run runs/realwm/r11_switch/${m}_${t}_s$s.json $P scripts/realwm/r11_switch.py --task $t --data data/realwm/$t.h5 \
      --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --tc-dir $(tcdir $m $t $s) --seed $s
  done; done; done
  pl(){ local m=$1 t=$2; shift 2; echo $P scripts/realwm/wm_plan.py --task $t --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --tc-dir $(tcdir $m $t 0) "$@"; }
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    bg run runs/realwm/r11_plan/${m}_${t}_s$s.json $(pl $m $t --seed $s --switch --variants frozen,probe_stale,probe,oracle)
  done; done; done
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    for r in 5 10; do run runs/realwm/replan/${m}_${t}_h10_r${r}_s$s.json $(pl $m $t --seed $s --horizon 10 --replan-every $r); done
    for r in 1 5 10 20; do run runs/realwm/replan/${m}_${t}_h20_r${r}_s$s.json $(pl $m $t --seed $s --horizon 20 --replan-every $r); done
  done; done; done
  wait; log "laneB done" ;;
laneC)
  for s in 0 1 2; do for t in $T; do
    bg run runs/realwm/r12_hier/lewm_${t}_s$s.json $P scripts/realwm/r12_hier.py --task $t --seed $s
  done; done
  for s in 0 1 2; do for t in $T; do
    bg run runs/realwm/r12_hier/lewm_${t}_ood_s$s.json $P scripts/realwm/r12_hier.py --task $t --seed $s --ood --theta-range 0.25,4
    bg run runs/realwm/r12_hier/lewm_${t}_fric_s$s.json $P scripts/realwm/r12_hier.py --task $t --seed $s --unmodelled friction
    bg run runs/realwm/r12_hier/pldm_${t}_s$s.json $P scripts/realwm/r12_hier.py --task $t --seed $s --wm ckpt/realwm/pldm_$t --feats feats/pldm_$t.npz
  done; done
  for s in 0 1 2; do for m in lewm pldm; do for t in $T; do
    bg run runs/realwm/r13_aux/${m}_${t}_none_s$s.json $P scripts/realwm/r13_aux.py --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --loss none --seed $s --save-dir ckpt/realwm/aux_${m}_${t}_none_s$s
    for loss in persistence utilisation; do for w in 0.1 1 10; do
      bg run runs/realwm/r13_aux/${m}_${t}_${loss}_w${w}_s$s.json $P scripts/realwm/r13_aux.py --wm ckpt/realwm/${m}_$t --feats feats/${m}_$t.npz --loss $loss --weight $w --seed $s --save-dir ckpt/realwm/aux_${m}_${t}_${loss}_w${w}_s$s
    done; done
  done; done; done
  wait  # r13 save-dirs must exist before planning with them
  for m in lewm pldm; do for t in $T; do  # planning with the aux-loss models (seed 0, weight 1, vs none)
    for c in none persistence_w1 utilisation_w1; do
      bg run runs/realwm/r13_plan/${m}_${t}_${c}_s0.json $P scripts/realwm/wm_plan.py --task $t --wm ckpt/realwm/${m}_$t \
        --feats feats/${m}_$t.npz --tc-dir ckpt/realwm/aux_${m}_${t}_${c}_s0 --variants frozen,control
    done
  done; done
  for s in 0 1 2; do for t in $T; do
    bg run runs/realwm/r15_active/lewm_${t}_s$s.json $P scripts/realwm/r15_active.py --task $t --seed $s
  done; done
  wait; log "laneC done" ;;
laneD)  # R17 PushT-Slide: exactness check, data, LeWM + PLDM, features, probe, θ fix, use tests
  $P scripts/realwm/pusht_slide.py check > $L/pusht_check.log 2>&1; log "pusht check rc=$?"
  [ -f data/realwm/pusht_slide.h5 ] || { $P scripts/realwm/pusht_slide.py gen --episodes 1000 --out data/realwm/pusht_slide.h5 > $L/pusht_gen.log 2>&1; log "pusht gen rc=$?"; }
  [ -f data/realwm/pusht_slide_ood.h5 ] || { $P scripts/realwm/pusht_slide.py gen --episodes 200 --theta-ood --seed 77 --out data/realwm/pusht_slide_ood.h5 > $L/pusht_gen_ood.log 2>&1; log "pusht gen ood rc=$?"; }
  for m in lewm pldm; do
    [ -f ckpt/realwm/${m}_pusht_slide/weights.pt ] || { gpu_run $L/train_${m}_pusht.log $P scripts/realwm/train_wm.py --kind $m --data data/realwm/pusht_slide.h5 --out ckpt/realwm/${m}_pusht_slide; log "train $m pusht rc=$?"; }
    [ -f feats/${m}_pusht_slide.npz ] || { gpu_run $L/extract_${m}_pusht.log $P scripts/realwm/extract.py --wm ckpt/realwm/${m}_pusht_slide --data data/realwm/pusht_slide.h5 --out feats/${m}_pusht_slide.npz; log "extract $m pusht rc=$?"; }
    for s in 0 1 2; do
      bg run runs/realwm/pusht/${m}_probe_s$s.json $P scripts/realwm/controls.py --feats feats/${m}_pusht_slide.npz --seed $s
      bg run runs/realwm/pusht/${m}_tc_s$s.json $P scripts/realwm/theta_cond.py --wm ckpt/realwm/${m}_pusht_slide --feats feats/${m}_pusht_slide.npz --seed $s --save-dir ckpt/realwm/tc_${m}_pusht_slide_s$s
      bg run runs/realwm/pusht/${m}_use_s$s.json $P scripts/realwm/use_test.py --feats feats/${m}_pusht_slide.npz --wm ckpt/realwm/${m}_pusht_slide --seed $s
      bg run runs/realwm/pusht/${m}_r9_s$s.json $P scripts/realwm/r9_where.py --wm ckpt/realwm/${m}_pusht_slide --feats feats/${m}_pusht_slide.npz --seed $s
    done
  done
  wait; log "laneD done" ;;
*) echo "usage: $0 smoke|laneA|laneB|laneC|laneD"; exit 1 ;;
esac
