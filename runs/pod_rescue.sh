#!/bin/bash
# Per V-JEPA model: after pod_par.sh laneV finished, redo a failed cache / extract through the GPU
# slots (with OOM retry), then the missing use tests + ctx2 probes. Unblocks laneTC (waits for extract rc=0).
cd /workspace/swm
source <(sed -n "1,/^log \"POD R START/p" runs/pod_r.sh | sed "\$d")
slot_try(){ local lg=$1; shift; local rc try; for try in 1 2 3 4 5 6 7 8; do gpu_run "$@" > $lg 2>&1; rc=$?; [ $rc -eq 0 ] && return 0; grep -q "OutOfMemoryError\|CUDA_ERROR_OUT_OF_MEMORY" $lg || return $rc; sleep 45; done; return $rc; }
rescue(){ local k=$1 t=$2 w=$1_$2 f=feats/$1_$2.npz
  [ -d ckpt/realwm/$w ] || return
  until [ -f ckpt/realwm/$w/UPLOADED ] && grep -q "V $w DONE" $L/queue.log; do sleep 60; done
  grep -q "extract $w rc=0" $L/queue.log && done_v $w && return
  if [ $k = vjepa2_l ] && ! grep -q "cache $w rc=0" $L/queue.log; then rm -f ckpt/realwm/$w/zcache.pt
    slot_try $L/cache_$w.log $P scripts/realwm/theta_cond.py --cache-only --wm ckpt/realwm/$w --data data/realwm/$t.h5; log "cache $w rc=$?"; fi
  if ! grep -q "extract $w rc=0" $L/queue.log; then rm -f $f
    slot_try $L/extract_$w.log $P scripts/realwm/extract.py --wm ckpt/realwm/$w --data data/realwm/$t.h5 --out $f; log "extract $w rc=$?"; fi
  uses $w $f
  for s in 0 1 2; do run ctx2_${w}_s$s $P scripts/realwm/controls.py --feats $f --seed $s --ctx 2; done
  [ $k != vjepa2_l ] && done_v $w && rm -f $f
  log "RESCUE $w DONE"; }
for k in vjepa2_l vjepa2_h; do for t in $TASKS; do rescue $k $t & done; done
wait
