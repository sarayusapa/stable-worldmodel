#!/bin/bash
# Dreamer context-length sweep (matches ctrl2 ctx1/2/4 for LeWM / DINO-WM)
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/realwm/dreamer
for t in pendulum cartpole reacher; do for k in 1 2 4; do for s in 0 1 2; do o=$R/dreamer_${t}_ctx${k}_s$s.json; [ -f $o ] && continue
  $P scripts/realwm/controls.py --feats feats/dreamer_$t.npz --seed $s --ctx $k --out $o.tmp > $L/dreamer_ctx_${t}_$k_$s.log 2>&1 && mv $o.tmp $o
  echo "$(date "+%F %T") [dreamer] $(basename $o) rc=$?" >> $L/queue.log; done; done; done
echo "$(date "+%F %T") [dreamer] CTX DONE" >> $L/queue.log
