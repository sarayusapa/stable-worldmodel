#!/bin/bash
# Lane C: as each world model's main result appears, repeat the probe
# experiments (principle.py) with seeds 1 and 2. Light GPU; waits until
# >= 12 GB of GPU memory is free so it never pushes the main lanes OOM.
cd ~/sarayu/stable-worldmodel
export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; mkdir -p runs/realwm/seeds
log(){ echo "$(date '+%F %T') [extra] $*" | tee -a $L/queue.log; }
gpu_free(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
NAMES="lewmpre_reacher dinowm_pendulum lewm_reacher dinowm_cartpole lewm_pendulum dinowm_reacher lewm_cartpole lewmft_reacher"
for n in $NAMES; do
  for i in $(seq 1 720); do [ -f runs/realwm/$n.json ] && break; sleep 60; done   # up to 12 h
  [ -f runs/realwm/$n.json ] || { log "$n never appeared, skipping"; continue; }
  for s in 1 2; do
    while [ $(gpu_free) -lt 12000 ]; do sleep 60; done
    $P scripts/realwm/principle.py --feats feats/$n.npz --seed $s --out runs/realwm/seeds/${n}_s$s.json > $L/principle_${n}_s$s.log 2>&1
    log "$n seed $s exit $?"
  done
done
for i in $(seq 1 720); do grep -q "ALL DONE" $L/queue.log && break; sleep 60; done
$P scripts/realwm/summarize.py runs/realwm/seeds/*.json > runs/realwm/SUMMARY_seeds.txt 2>&1
log "EXTRA DONE"
