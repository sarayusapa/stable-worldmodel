#!/bin/bash
# PLDM context-length probes (k = 1, 2, 4; matches LeWM / DINO-WM / Dreamer). Runs after omen_after.sh.
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/realwm/pldm_ctx; mkdir -p $R
while tmux has-session -t sarayu-after 2>/dev/null; do sleep 60; done
for t in pendulum cartpole reacher; do for k in 1 2 4; do for s in 0 1 2; do o=$R/pldm_${t}_ctx${k}_s$s.json; [ -f $o ] && continue
  $P scripts/realwm/controls.py --feats feats/pldm_$t.npz --seed $s --ctx $k --out $o.tmp > $L/pldm_ctx_${t}_${k}_$s.log 2>&1 && mv $o.tmp $o
  echo "$(date "+%F %T") [after2] $(basename $o) rc=$?" >> $L/queue.log; done; done; done
echo "$(date "+%F %T") [after2] PLDM CTX DONE" >> $L/queue.log
