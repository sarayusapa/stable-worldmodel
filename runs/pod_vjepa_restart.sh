#!/bin/bash
# Wait for the old queue's orphaned jobs, keep their finished output, then relaunch.
cd /workspace/swm
while kill -0 1095878 1144281 2>/dev/null; do sleep 30; done
f=runs/realwm/pod/vjepa2_l_reacher_s2.json.tmp; python3 -c "import json;json.load(open('$f'))" 2>/dev/null && mv $f ${f%.tmp}
rm -f runs/realwm/pod/*.tmp
rm -rf ckpt/realwm/vjepa2_l_pendulum feats/vjepa2_l_pendulum*.npz runs/realwm/pod/*vjepa2_l_pendulum*  # was trained 4/10 epochs
./runs/pod_vjepa.sh
