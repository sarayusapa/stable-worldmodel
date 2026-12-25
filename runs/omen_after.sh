#!/bin/bash
# After the planning lanes: (1) rerun omen_wmplan2.sh once, one job at a time, to redo the
# runs that hit GPU out-of-memory with 3 lanes; (2) use tests v3 (random-direction steering
# control) for LeWM and PLDM.
cd ~/sarayu/stable-worldmodel
export MUJOCO_GL=egl OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; mkdir -p runs/realwm/use_v3
log(){ echo "$(date "+%F %T") [after] $*" >> $L/queue.log; }
while tmux has-session -t sarayu-wmplan2 2>/dev/null || tmux has-session -t sarayu-ood 2>/dev/null || tmux has-session -t sarayu-ctx 2>/dev/null; do sleep 60; done
rmdir runs/realwm/wmplan_*/*.lock 2>/dev/null
log "retry pass"; bash runs/omen_wmplan2.sh
for s in 0 1 2; do for m in lewm pldm; do for t in pendulum cartpole reacher; do o=runs/realwm/use_v3/${m}_${t}_s$s.json; [ -f $o ] && continue
  $P scripts/realwm/use_test.py --feats feats/${m}_$t.npz --wm ckpt/realwm/${m}_$t --seed $s --out $o.tmp > $L/use_v3_${m}_${t}_s$s.log 2>&1; rc=$?
  [ $rc -eq 0 ] && mv $o.tmp $o; log "use_v3 ${m}_${t}_s$s rc=$rc"; done; done; done
log "AFTER DONE"
