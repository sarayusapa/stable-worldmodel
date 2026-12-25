#!/bin/bash
# Fix 1: real friction video, label-free (tracking -> equation -> probe on V-JEPA 2-L).
cd ~/sarayu/stable-worldmodel; export HF_HOME=~/sarayu/hf; P=.venv/bin/python; L=runs/logs/realwm
log(){ echo "$(date "+%F %T") [real] $*" >> $L/queue.log; }
until grep -q "\[bench\] vjepa2-L weights" $L/queue.log; do sleep 60; done
mkdir -p feats/physvid_real runs/bench/physvid_real
[ -f feats/physvid_real/friction_tracks.json ] || { $P scripts/bench/track_friction.py --root ~/sarayu/bench/physvid --out feats/physvid_real/friction_tracks.json > $L/real_track.log 2>&1; log "track rc=$?"; }
[ -f feats/physvid_real/vjepa2_l.pt ] || { $P scripts/bench/physvid_real.py feats --root ~/sarayu/bench/physvid --model vjepa2_l --out feats/physvid_real/vjepa2_l.pt > $L/real_feats.log 2>&1; log "feats rc=$?"; }
for s in 0 1 2; do $P scripts/bench/physvid_real.py eval --feats feats/physvid_real/vjepa2_l.pt --tracks feats/physvid_real/friction_tracks.json --out runs/bench/physvid_real/vjepa2_l_s$s.json --seed $s > $L/real_eval_s$s.log 2>&1; log "eval s$s rc=$?"; done
log "REAL DONE"
