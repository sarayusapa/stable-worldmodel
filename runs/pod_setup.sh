#!/bin/bash
# Pod setup: system libs, venv, dm_control data, V-JEPA 2 weights. Idempotent.
cd /workspace/swm; L=runs/logs/pod; mkdir -p $L data/realwm
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq tmux libegl1 libgl1 libopengl0 libglvnd0 libosmesa6 >/dev/null 2>&1
[ -x .venv/bin/python ] || { uv venv -q .venv --python 3.12 && uv pip install -q -p .venv/bin/python -e ".[train]" dm_control==1.0.50 mujoco==3.17.0 h5py huggingface_hub timm > $L/pip.log 2>&1; uv cache clean -q; }
log "env rc=$?"
export MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HOME=/workspace/hf
for t in pendulum cartpole reacher; do [ -f data/realwm/$t.h5 ] || .venv/bin/python scripts/realwm/gen_dmc.py --task $t --episodes 1000 --steps 50 --out data/realwm/$t.h5 > $L/gen_$t.log 2>&1 & done
for m in vitl-fpc64-256 vith-fpc64-256 vitg-fpc64-256; do .venv/bin/hf download facebook/vjepa2-$m --exclude "original/*" >> $L/wdl.log 2>&1; done
wait; log "SETUP DONE $(ls data/realwm)"
