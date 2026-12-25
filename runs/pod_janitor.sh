#!/bin/bash
# delete layer-wise feature files once all 3 seeds of their probe are done (disk: ~3 GB each)
cd /workspace/swm
while true; do
  for f in feats/layers/vjepa2_l_L*_*.npz; do [ -f "$f" ] || continue; n=$(basename $f .npz)
    [ -f runs/realwm/pod2/layer_${n}_s0.json ] && [ -f runs/realwm/pod2/layer_${n}_s1.json ] && [ -f runs/realwm/pod2/layer_${n}_s2.json ] && rm -f "$f" && echo "$(date "+%F %T") janitor rm $f" >> runs/logs/pod2/queue.log
  done; sleep 120; done
