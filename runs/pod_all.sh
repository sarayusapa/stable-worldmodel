#!/bin/bash
# Setup, then all queues in parallel.
cd /workspace/swm; ./runs/pod_setup.sh
tmux new -d -s vj ./runs/pod_vjepa.sh; tmux new -d -s ae ./runs/pod_ae.sh; tmux new -d -s pldm ./runs/pod_pldm.sh
