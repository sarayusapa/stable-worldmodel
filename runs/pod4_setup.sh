#!/bin/bash
# Fresh pod: environment, GPU sharing, results already in git, scheduler. Run on the pod from the
# repo root (cloned or rsynced to /workspace/swm), after runs/pod4_push_ckpts.sh from the Mac.
#   cd /workspace/swm && bash runs/pod4_setup.sh
set -e
cd /workspace/swm; L=runs/logs/pod3; mkdir -p $L data/realwm feats ckpt/realwm
echo "real CPUs (cgroup quota): $(awk '{print $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null || echo $(( $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) / $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us) )))"
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libegl1 libgl1 libopengl0 libglvnd0 libosmesa6 rsync tmux >/dev/null 2>&1
[ -x .venv/bin/python ] || { uv venv -q .venv --python 3.12 && uv pip install -q -p .venv/bin/python -e ".[train]" \
  dm_control==1.0.50 mujoco==3.17.0 h5py huggingface_hub timm pymunk pygame shapely opencv-python-headless > $L/pip.log 2>&1; }
MUJOCO_GL=egl .venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('cuda ok')"
# NVIDIA MPS: without it the GPU runs one process at a time and parallel jobs crawl (Dec 28 lesson)
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; pgrep -x nvidia-cuda-mps >/dev/null || nvidia-cuda-mps-control -d
# results so far (committed in runs/pod3/realwm): the queue skips any job whose output exists
rsync -a --ignore-existing runs/pod3/realwm/ runs/realwm/
echo ALL > $L/pod
[ -f $L/slots ] || echo 14 > $L/slots   # ~1 job per real CPU; edit live
tmux new -d -s sched ".venv/bin/python runs/pod3_sched.py 2>&1 | tee -a $L/sched.out"
sleep 20; head -5 $L/status.txt
