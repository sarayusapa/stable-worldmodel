#!/bin/bash
# θ-conditioning fix on DINO-WM (patch-token predictor), 3 tasks × 3 seeds, seed 0 first.
# Run in N tmux lanes: each lane takes the next free job (mkdir lock). bf16, batch 64.
# Full patch latents cached per task (ckpt/realwm/dinowm_*/zcache.pt, 10 GB); delete by hand at the end.
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/realwm/tc_dinowm; mkdir -p $R $R/locks
STEPS=${STEPS:-3000}; BATCH=${BATCH:-64}; ACCUM=${ACCUM:-1}; EC=${EC:-100000}; LANE=${1:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do for t in cartpole pendulum reacher; do
  o=$R/dinowm_${t}_s$s.json; [ -f $o ] && continue
  mkdir $R/locks/${t}_$s 2>/dev/null || continue
  $P scripts/realwm/theta_cond.py --wm ckpt/realwm/dinowm_$t --feats feats/dinowm_$t.npz --seed $s \
    --steps $STEPS --batch $BATCH --accum $ACCUM --eval-chunk $EC --out $o.tmp > $L/tc_dinowm_${t}_$s.log 2>&1 && mv $o.tmp $o
  rc=$?; echo "$(date "+%F %T") [tc_dinowm lane$LANE] $(basename $o) rc=$rc" >> $L/queue.log
  [ $rc -ne 0 ] && rmdir $R/locks/${t}_$s
done; done
echo "$(date "+%F %T") [tc_dinowm lane$LANE] DONE" >> $L/queue.log
