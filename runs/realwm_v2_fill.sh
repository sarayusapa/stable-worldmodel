#!/bin/bash
# After all v2 lanes: rerun any result that predates the decoded-state probe
# (or failed), then rebuild the summaries.
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=runs/logs/realwm/queue.log
until grep -q "V2 DINO DONE" $L; do sleep 30; done
for n in lewm_pendulum lewm_cartpole lewm_reacher lewmft_reacher lewmpre_reacher dinowm_pendulum dinowm_cartpole dinowm_reacher; do for s in 0 1 2; do
  out=runs/realwm/v2/${n}_s$s.json
  if [ -f $out ] && grep -q decoded_states_target_data $out; then continue; fi
  .venv/bin/python scripts/realwm/principle.py --feats feats/$n.npz --cf feats_cf/$n.npz --seed $s --out $out > runs/logs/realwm/v2_${n}_s$s.log 2>&1
  rc=$?; echo "$(date '+%F %T') [v2-fill] $n seed $s exit $rc" >> $L
done; done
.venv/bin/python scripts/realwm/summarize.py runs/realwm/v2/*_s0.json > runs/realwm/SUMMARY_v2.txt 2>&1
.venv/bin/python scripts/realwm/summarize.py runs/realwm/v2/*.json > runs/realwm/SUMMARY_v2_allseeds.txt 2>&1
echo "$(date '+%F %T') [v2-fill] ALL V2 COMPLETE" >> $L
