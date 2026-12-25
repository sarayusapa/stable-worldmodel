#!/bin/bash
# Redo the R1 use tests with use_test.py v2 (early stopping by episode, state-confound check).
# v1 results (heads overfit) are moved to runs/realwm/use_v1. One job at a time, next to omen_r.sh.
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; U=runs/realwm/use; mkdir -p runs/realwm/use_v1
log(){ echo "$(date "+%F %T") [use2] $*" >> $L/queue.log; }
# wait until omen_r.sh lane 1 has left its use-test loop (it starts the tc_save runs next)
until [ -d ckpt/realwm/tc_lewm_pendulum ] || pgrep -f "save-dir ckpt/realwm/tc_lewm" >/dev/null || grep -q "LANE1 DONE" $L/queue.log; do sleep 30; done
sleep 60   # let lane 2's current use test (if any) finish
mv_v1(){ for f in $U/*.json; do grep -q '"version": 2' $f || mv $f runs/realwm/use_v1/; done; }
mv_v1; log "moved v1 results: $(ls runs/realwm/use_v1 | wc -l)"
for s in 0 1 2; do for t in pendulum cartpole reacher; do
  # pldm is written by omen_r.sh lane 2 (v2 after the sync)
  for m in lewm dinowm; do o=$U/${m}_${t}_s$s.json; [ -f $o ] && continue
    [ -f feats/${m}_$t.npz ] || continue
    W=""; [ $m != dinowm ] && W="--wm ckpt/realwm/${m}_$t"
    $P scripts/realwm/use_test.py --feats feats/${m}_$t.npz $W --seed $s --out $o.tmp > $L/use2_${m}_${t}_s$s.log 2>&1; rc=$?
    [ $rc -eq 0 ] && mv $o.tmp $o; log "${m}_${t}_s$s rc=$rc"
  done; done; done
# pldm: wait until lane 2 has moved on to the width sweep, then redo any v1 pldm results
until ls runs/realwm/width/*.json >/dev/null 2>&1 || grep -q "LANE2 DONE" $L/queue.log; do sleep 60; done
mv_v1
for s in 0 1 2; do for t in pendulum cartpole reacher; do o=$U/pldm_${t}_s$s.json; [ -f $o ] && continue
  $P scripts/realwm/use_test.py --feats feats/pldm_$t.npz --wm ckpt/realwm/pldm_$t --seed $s --out $o.tmp > $L/use2_pldm_${t}_s$s.log 2>&1 && mv $o.tmp $o; log "pldm_${t}_s$s rc=$?"; done; done
$P scripts/realwm/summarize_r.py $U > runs/realwm/summary_use2.txt 2>&1
log "USE2 DONE (runs/realwm/summary_use2.txt)"
