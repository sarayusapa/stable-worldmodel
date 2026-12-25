#!/bin/bash
# Real-video θ-fix, random 50/50 clip split (held-out clips of seen objects). Usage: bash runs/pvtc_rand.sh <root> <logdir> name1 name2 ...
cd $1; P=.venv/bin/python; L=$2; shift 2; R=runs/bench/physvid_tc_rand; mkdir -p $R
T=feats/physvid_real/friction_tracks.json
for n in "$@"; do f=feats/physvid_real/tc_$n.pt
  until [ -f $f ] && ! fuser $f >/dev/null 2>&1; do sleep 30; done
  for s in 0 1 2; do o=$R/${n}_s$s.json; [ -f $o ] && continue
    (cd scripts/bench && ../../$P physvid_tc.py eval --feats ../../$f --tracks ../../$T --seed $s --split random --out ../../$o.tmp) > $L/pvtcr_${n}_s$s.log 2>&1 && mv $o.tmp $o
    echo "$(date "+%F %T") pvtc-rand ${n}_s$s rc=$?" >> $L/queue.log; done
done
echo "$(date "+%F %T") pvtc-rand DONE $*" >> $L/queue.log
