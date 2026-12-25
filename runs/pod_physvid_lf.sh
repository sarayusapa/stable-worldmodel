#!/bin/bash
# Label-free PhysVid probe (equation consistency on logged states; no labels).
# Waits for each feature file from pod_physvid.sh.
cd /workspace/swm; P=.venv/bin/python; L=runs/logs/pod; mkdir -p runs/bench/physvid_lf
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
for m in vjepa2_l dinov2_s vjepa2_h vjepa2_g; do for prop in friction elasticity; do
  f=feats/physvid/${prop}_$m.pt
  while [ ! -f $f ]; do sleep 60; done; sleep 30
  for s in 0 1 2; do o=runs/bench/physvid_lf/${prop}_${m}_s$s.json; [ -f $o ] && continue
    $P scripts/bench/physvid_labelfree.py --feats $f --root /workspace/bench/physvid --out $o --seed $s > $L/pvlf_${prop}_${m}_s$s.log 2>&1; log "physvid-lf ${prop}_${m}_s$s rc=$?"; done
done; done; log "PHYSVID-LF DONE"
