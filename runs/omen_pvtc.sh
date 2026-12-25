#!/bin/bash
# Real-video θ-fix on our sim-trained world models' encoders (LeWM, PLDM, Dreamer), one job at a time.
cd ~/sarayu/stable-worldmodel; export OMP_NUM_THREADS=4
P=.venv/bin/python; L=runs/logs/realwm; R=runs/bench/physvid_tc; mkdir -p $R feats/physvid_real
T=feats/physvid_real/friction_tracks.json
for spec in lewm:wm:ckpt/realwm/lewm_cartpole pldm:wm:ckpt/realwm/pldm_cartpole dreamer:dreamer:ckpt/realwm/dreamer_cartpole; do
  n=${spec%%:*}; m=${spec#*:}; f=feats/physvid_real/tc_$n.pt
  [ -f $f ] || { (cd scripts/bench && ../../$P physvid_tc.py feats --root ~/sarayu/bench/physvid --model ${m%%:*}:../../${m#*:} --out ../../$f) > $L/pvtc_feats_$n.log 2>&1; echo "$(date "+%F %T") [pvtc] feats $n rc=$?" >> $L/queue.log; }
  for s in 0 1 2; do o=$R/${n}_s$s.json; [ -f $o ] && continue
    (cd scripts/bench && ../../$P physvid_tc.py eval --feats ../../$f --tracks ../../$T --seed $s --out ../../$o.tmp) > $L/pvtc_${n}_s$s.log 2>&1 && mv $o.tmp $o
    echo "$(date "+%F %T") [pvtc] ${n}_s$s rc=$?" >> $L/queue.log; done
done
echo "$(date "+%F %T") [pvtc] DONE" >> $L/queue.log
