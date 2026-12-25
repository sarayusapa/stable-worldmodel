#!/bin/bash
# Real-video θ-fix (PhysVid friction test3): features per encoder, then 3 seeds of the predictor test.
cd /workspace/swm; export HF_HOME=/workspace/hf OMP_NUM_THREADS=8
P=.venv/bin/python; L=runs/logs/pod2; R=runs/bench/physvid_tc; mkdir -p $R feats/physvid_real
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
T=feats/physvid_real/friction_tracks.json
until grep -q "rc=0" $L/pv_track.log 2>/dev/null; do sleep 30; done
for m in vjepa2_l dinov2_s supvit_b pixels vjepa2_h vjepa2_g; do f=feats/physvid_real/tc_$m.pt
  [ -f $f ] || { (cd scripts/bench && ../../$P physvid_tc.py feats --root /workspace/bench/physvid --model $m --out ../../$f) > $L/pvtc_feats_$m.log 2>&1; log "pvtc feats $m rc=$?"; }
  for s in 0 1 2; do o=$R/${m}_s$s.json; [ -f $o ] && continue
    (cd scripts/bench && ../../$P physvid_tc.py eval --feats ../../$f --tracks ../../$T --seed $s --out ../../$o.tmp) > $L/pvtc_${m}_s$s.log 2>&1 && mv $o.tmp $o; log "pvtc ${m}_s$s rc=$?"; done
done
log "PVTC ALL DONE"
