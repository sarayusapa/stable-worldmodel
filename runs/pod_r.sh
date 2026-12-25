#!/bin/bash
# Jan-6 pod runs (notes/checklist-jan.md): V-JEPA use tests + context-2 probes (P-A),
# V-JEPA 2-L θ-conditioning fix (patch-token ThetaWM), V-JEPA 2-L layer-wise
# probes (P-B), supervised ViT (R6b). Dreamer is done (omen).
# Two streams, one encode each at a time (~7 h on an A100 80 GB).
# Spec: 1x A100/H100 80 GB (L40S 48 GB ok), 16-32 vCPU, 128 GB RAM, 250 GB volume.
#
# 1) Upload from the Mac (repo root), then setup:
#    rsync -a --exclude zcache.pt ckpt_pod/vjepa2_* <pod>:/workspace/swm/ckpt/realwm/
#    rsync -a scripts/realwm/ <pod>:/workspace/swm/scripts/realwm/   (uncommitted changes: theta_cond.py etc.)
#    on the pod: cd /workspace/swm && bash runs/pod_setup.sh   (venv, data, V-JEPA weights)
#    smoke (patch-token θ fix): theta_cond.py --cache-only on vjepa2_l_pendulum, then
#      theta_cond.py --wm ckpt/realwm/vjepa2_l_pendulum --feats <L feats> --steps 200 --probe-steps 200 --batch 64 --eval-chunk 50
# 2) tmux new -s r 'bash runs/pod_r.sh'
# 3) BEFORE STOPPING THE POD, copy everything off and check counts:
#    rsync -a <pod>:/workspace/swm/runs/realwm/pod2 runs/realwm/
#    rsync -a <pod>:/workspace/swm/runs/logs/pod2 runs/logs_pod/
#    rsync -a --exclude zcache.pt <pod>:/workspace/swm/ckpt/realwm/supvit_* ckpt_pod/
#    (vjepa2_g_pendulum is skipped on purpose: its checkpoint was lost; results exist)
cd /workspace/swm
export HF_HOME=/workspace/hf MUJOCO_GL=egl OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python; L=runs/logs/pod2; R=runs/realwm/pod2
mkdir -p $L $R ckpt/realwm feats/layers
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
TASKS="pendulum cartpole reacher"
# GPU slots: at most SLOTS jobs started through run() at once (flock on slot files)
gpu_run(){ local i fd; while true; do for i in $(seq 1 ${SLOTS:-4}); do
    exec {fd}>$L/.slot$i
    if flock -n $fd; then "$@"; local rc=$?; flock -u $fd; exec {fd}>&-; return $rc; fi
    exec {fd}>&-; done; sleep 5; done; }
# one probe / test / fix; retried (up to 6x) when it dies of CUDA OOM
run(){ local o=$R/$1.json; shift; [ -f $o ] && return 0
  local lg=$L/$(basename $o .json).log rc try
  for try in 1 2 3 4 5 6; do
    gpu_run "$@" --out $o.tmp > $lg 2>&1; rc=$?
    [ $rc -eq 0 ] && break
    grep -q OutOfMemoryError $lg || break
    sleep 30; done
  [ $rc -eq 0 ] && mv $o.tmp $o; log "$(basename $o) rc=$rc try=$try"; }
probes(){ local name=$1 f=$2; shift 2   # 3 seeds of controls.py on one feature file
  for s in 0 1 2; do run ${name}_s$s $P scripts/realwm/controls.py --feats $f --seed $s "$@"; done; }
uses(){ local name=$1 f=$2; shift 2
  for s in 0 1 2; do run use_${name}_s$s $P scripts/realwm/use_test.py --feats $f --seed $s "$@"; done; }

# ---- P-A: V-JEPA 2 L/H/G attribution tests + context-2 probes, one model on one task
done_v(){ [ -f $R/use_$1_s2.json ] && [ -f $R/ctx2_$1_s2.json ]; }
laneV(){ local k=$1 t=$2 w=$1_$2 f=feats/$1_$2.npz
  [ -d ckpt/realwm/$w ] || { log "SKIP $w (no checkpoint)"; return; }
  done_v $w && { [ $k != vjepa2_l ] || [ -f $f ]; } && return
  # V-JEPA 2-L: the θ fix (laneTC) needs per-patch latents; cache once, extract reuses the cache
  [ $k = vjepa2_l ] && { [ -f ckpt/realwm/$w/zcache.pt ] || { $P scripts/realwm/theta_cond.py --cache-only --wm ckpt/realwm/$w --data data/realwm/$t.h5 > $L/cache_$w.log 2>&1; log "cache $w rc=$?"; }; }
  [ -f $f ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f > $L/extract_$w.log 2>&1; log "extract $w rc=$?"; }
  uses $w $f
  for s in 0 1 2; do run ctx2_${w}_s$s $P scripts/realwm/controls.py --feats $f --seed $s --ctx 2; done
  [ $k != vjepa2_l ] && done_v $w && rm -f $f   # L feats + cache stay for laneTC
  log "V $w DONE"; }

# ---- θ-conditioning fix on V-JEPA 2-L (patch-token ThetaWM), 3 seeds; needs laneV's L feats + cache
laneTC(){ local t=$1 w=vjepa2_l_$1 f=feats/vjepa2_l_$1.npz
  [ -f $R/tc_${w}_s2.json ] && return
  # wait until laneV has finished writing both (extract logs its rc after the file is complete)
  until [ -f $f ] && [ -f ckpt/realwm/$w/zcache.pt ] && grep -q "extract $w rc=0" $L/queue.log 2>/dev/null; do [ -d ckpt/realwm/$w ] || return; sleep 60; done
  # same settings as the DINO-WM fix on omen (bf16, 3000 steps per variant, batch 64)
  for s in 0 1 2; do run tc_${w}_s$s $P scripts/realwm/theta_cond.py --wm ckpt/realwm/$w --feats $f --data data/realwm/$t.h5 --seed $s --steps 3000 --batch 64 --eval-chunk 50; done
  [ -f $R/tc_${w}_s2.json ] && done_v $w && rm -f $f ckpt/realwm/$w/zcache.pt
  log "TC $w DONE"; }

# ---- P-B: layer-wise V-JEPA 2-L (no predictor; zh = copy)
laneLayers(){ local t=$1 f
  ls $R/layer_vjepa2_l_L*_${t}_s2.json >/dev/null 2>&1 && return
  $P scripts/realwm/vjepa_layers.py --kind vjepa2_l --data data/realwm/$t.h5 --out-dir feats/layers > $L/layers_$t.log 2>&1; log "layers $t rc=$?"
  for f in feats/layers/vjepa2_l_L*_$t.npz; do
    probes layer_$(basename $f .npz) $f
    [ -f $R/layer_$(basename $f .npz)_s2.json ] && rm -f $f
  done; log "LANE LAYERS $t DONE"; }

# ---- R6b: supervised ViT-B/16 (frozen) + trained action-conditioned predictor
laneSup(){ local t=$1 w=supvit_$1 f=feats/supvit_$1.npz
  grep -q '"epochs_done": 10' ckpt/realwm/$w/meta.json 2>/dev/null || { $P scripts/realwm/train_wm.py --kind supvit --data data/realwm/$t.h5 --out ckpt/realwm/$w --epochs 10 > $L/train_$w.log 2>&1; log "train $w rc=$?"; }
  [ -f $f ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f > $L/extract_$w.log 2>&1; log "extract $w rc=$?"; }
  probes $w $f --dummy
  uses $w $f
  [ -f feats/${w}_shuf.npz ] || [ -f $R/shuf_${w}_s0.json ] || { $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out feats/${w}_shuf.npz --shuffle-frames > $L/extract_${w}_shuf.log 2>&1; log "extract ${w}_shuf rc=$?"; }
  run shuf_${w}_s0 $P scripts/realwm/controls.py --feats feats/${w}_shuf.npz --seed 0
  rm -f ckpt/realwm/$w/zcache.pt   # 10+ GB; features are reproducible
  log "LANE SUP $t DONE"; }

# ---- R6a: Dreamer RSSM (train -> features: trained / untrained / scrambled time)
laneDreamer(){ local t=$1 w=dreamer_$1
  grep -q '"steps_done": 30000' ckpt/realwm/$w/meta.json 2>/dev/null || { $P scripts/realwm/dreamer_wm.py train --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --steps 30000 > $L/train_$w.log 2>&1; log "train $w rc=$?"; }
  [ -f feats/$w.npz ] || $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --out feats/$w.npz >> $L/extract_$w.log 2>&1
  [ -f feats/${w}rand.npz ] || $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --untrained --out feats/${w}rand.npz >> $L/extract_$w.log 2>&1
  [ -f feats/${w}shuf.npz ] || $P scripts/realwm/dreamer_wm.py extract --data data/realwm/$t.h5 --ckpt ckpt/realwm/$w --shuffle-frames --out feats/${w}shuf.npz >> $L/extract_$w.log 2>&1
  probes $w feats/$w.npz --dummy
  probes ${w}rand feats/${w}rand.npz
  probes ${w}shuf feats/${w}shuf.npz
  uses $w feats/$w.npz
  log "LANE DREAMER $t DONE"; }

log "POD R START $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
# MODE=nockpt: only the lanes that need no uploaded checkpoint (layer-wise, supervised ViT);
# MODE=ckpt: V-JEPA use tests + θ fix (need ckpt/realwm/vjepa2_*); default: everything.
ok_ck(){ [ -f ckpt/realwm/$1/UPLOADED ]; }  # the Mac touches UPLOADED after a complete rsync
if [ "${MODE:-all}" != nockpt ]; then
# stream 1: V-JEPA, all L first (so laneTC can start), then H, G
{ for k in vjepa2_l vjepa2_h vjepa2_g; do for t in $TASKS; do
    until ok_ck ${k}_$t || [ ! -d ckpt/realwm/${k}_$t ]; do sleep 120; done; laneV $k $t; done; done; } &
{ for t in $TASKS; do laneTC $t; done; } &
fi
if [ "${MODE:-all}" != ckpt ]; then
# stream 2: layer-wise, supervised ViT
{ for t in $TASKS; do laneLayers $t; laneSup $t; done; } &
fi
wait
$P scripts/realwm/summarize_r.py $R > $R/summary.txt 2>&1
log "POD R ALL DONE: copy off now (see header), then stop the pod"
