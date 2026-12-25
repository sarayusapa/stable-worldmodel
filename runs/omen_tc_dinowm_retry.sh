#!/bin/bash
# Waits for the DINO-WM lane (tmux sarayu-tcd0), then re-runs any missing job, single lane, up to 2 passes.
cd ~/sarayu/stable-worldmodel
while tmux has-session -t =sarayu-tcd0 2>/dev/null; do sleep 60; done
for pass in 1 2; do
  n=$(ls runs/realwm/tc_dinowm/dinowm_*_s[012].json 2>/dev/null | wc -l); [ "$n" -ge 9 ] && break
  echo "$(date "+%F %T") [tc_dinowm retry] pass $pass ($n/9 done)" >> runs/logs/realwm/queue.log
  rm -f runs/realwm/tc_dinowm/*.tmp
  ACCUM=2 EC=50 bash runs/omen_tc_dinowm.sh retry$pass
done
echo "$(date "+%F %T") [tc_dinowm retry] ALL DONE ($(ls runs/realwm/tc_dinowm/dinowm_*_s[012].json | wc -l)/9)" >> runs/logs/realwm/queue.log
