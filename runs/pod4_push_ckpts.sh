#!/bin/bash
# Run on the Mac (where the checkpoints live): copy the world models a fresh pod needs.
#   bash runs/pod4_push_ckpts.sh "ssh -p <port> -i ~/.ssh/id_ed25519" root@<ip>
# ~1.1 GB. Several streams in parallel (one stream from the Mac was ~200 KB/s). Verifies sizes and
# marks each model .complete / .uploaded so the queue does not retrain it.
E=$1; H=$2; [ -z "$H" ] && { echo "usage: $0 \"ssh -p PORT -i KEY\" root@IP"; exit 1; }
cd "$(dirname "$0")/.."
$E $H 'mkdir -p /workspace/swm/ckpt/realwm'
SRC="ckpt_pod/pldm_pendulum ckpt_pod/pldm_cartpole ckpt_pod/pldm_reacher
     ckpt_pod3/lewm_pendulum ckpt_pod3/lewm_cartpole ckpt_pod3/lewm_reacher
     ckpt_pod3/lewm_pusht_slide ckpt_pod3/pldm_pusht_slide
     ckpt_pod/vjepa2_l_pendulum ckpt_pod/vjepa2_l_cartpole ckpt_pod/vjepa2_l_reacher"
for d in $SRC; do
  ( for try in 1 2 3 4 5; do rsync -a --partial --exclude zcache.pt -e "$E" $d $H:/workspace/swm/ckpt/realwm/ && break; sleep 10; done
    n=$(basename $d); l=$(stat -f %z $d/weights.pt 2>/dev/null || stat -c %s $d/weights.pt)
    r=$($E $H "stat -c %s /workspace/swm/ckpt/realwm/$n/weights.pt")
    if [ "$l" = "$r" ]; then $E $H "touch /workspace/swm/ckpt/realwm/$n/.complete /workspace/swm/ckpt/realwm/$n/.uploaded"; echo "$n ok"
    else echo "$n SIZE MISMATCH ($l vs $r)"; fi ) &
done
wait
