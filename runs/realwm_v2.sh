#!/bin/bash
# v2 evaluation: frame-pair+action decoder (E1/E3/E4 Path A target) and the
# decoder-free latent check (E3b). No retraining. 3 probe seeds per model.
cd ~/sarayu/stable-worldmodel
export OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python; D=data/realwm; L=runs/logs/realwm; O=runs/realwm/v2; mkdir -p $O feats_cf
log(){ echo "$(date '+%F %T') [v2] $*" | tee -a $L/queue.log; }
C=ckpt/realwm
log "counterfactuals"
$P scripts/realwm/counterfactual.py --task pendulum --data $D/pendulum.h5 --wm dinowm_pendulum=$C/dinowm_pendulum --wm lewm_pendulum=$C/lewm_pendulum > $L/cf_pendulum.log 2>&1 &
$P scripts/realwm/counterfactual.py --task cartpole --data $D/cartpole.h5 --wm dinowm_cartpole=$C/dinowm_cartpole --wm lewm_cartpole=$C/lewm_cartpole > $L/cf_cartpole.log 2>&1 &
$P scripts/realwm/counterfactual.py --task reacher --data $D/reacher.h5 --wm dinowm_reacher=$C/dinowm_reacher --wm lewm_reacher=$C/lewm_reacher --wm lewmft_reacher=$C/lewmft_reacher --wm lewmpre_reacher=$C/lewm_reacher_pretrained > $L/cf_reacher.log 2>&1 &
wait
log "counterfactuals done: $(ls feats_cf | tr '\n' ' ')"
run(){ for s in 0 1 2; do $P scripts/realwm/principle.py --feats feats/$1.npz --cf feats_cf/$1.npz --seed $s --out $O/${1}_s$s.json > $L/v2_${1}_s$s.log 2>&1; log "$1 seed $s exit $?"; done; }
( for n in dinowm_pendulum dinowm_cartpole dinowm_reacher; do run $n; done ) &
( for n in lewm_pendulum lewm_cartpole lewm_reacher lewmft_reacher lewmpre_reacher; do run $n; done ) &
wait
$P scripts/realwm/summarize.py $O/*_s0.json > runs/realwm/SUMMARY_v2.txt 2>&1
$P scripts/realwm/summarize.py $O/*.json > runs/realwm/SUMMARY_v2_allseeds.txt 2>&1
log "V2 DONE"
