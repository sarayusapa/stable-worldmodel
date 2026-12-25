#!/bin/bash
# Fix 2: elasticity through a spring-damper contact equation (label-free).
cd ~/sarayu/stable-worldmodel; export HF_HOME=~/sarayu/hf; P=.venv/bin/python; L=runs/logs/realwm
log(){ echo "$(date "+%F %T") [elastic] $*" >> $L/queue.log; }
until grep -q "\[bench\] elasticity unzipped" $L/queue.log && grep -q "\[real\] REAL DONE" $L/queue.log; do sleep 60; done
mkdir -p feats/physvid_el runs/bench/physvid_el
[ -f feats/physvid_el/vjepa2_l.pt ] || { $P scripts/bench/physvid_elastic.py feats --root ~/sarayu/bench/physvid --model vjepa2_l --out feats/physvid_el/vjepa2_l.pt > $L/el_feats.log 2>&1; log "feats rc=$?"; }
for s in 0 1 2; do $P scripts/bench/physvid_elastic.py eval --feats feats/physvid_el/vjepa2_l.pt --out runs/bench/physvid_el/vjepa2_l_s$s.json --seed $s > $L/el_eval_s$s.log 2>&1; log "eval s$s rc=$?"; done
log "ELASTIC DONE"
