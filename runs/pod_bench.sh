#!/bin/bash
# Benchmark data onto the pod (lessons from notes/bench-data.md applied).
B=/workspace/bench; mkdir -p $B; cd $B; L=/workspace/swm/runs/logs/pod; HF=/workspace/swm/.venv/bin/hf
log(){ echo "$(date "+%F %T") $*" >> $L/queue.log; }
get(){ [ -f $2.done ] && return 0; mkdir -p $(dirname $2); curl -sSL --retry 8 --speed-limit 20000 --speed-time 120 -C - -o $2 $1 && touch $2.done; }
( $HF download Oliver-Ma/IDPP-Data --repo-type dataset --local-dir physvid --include README.md --include "*test1*" --include "*test3*" --include "*merged*" > $L/bench_physvid.log 2>&1; log "bench physvid rc=$?"
  for z in $(find physvid -path physvid/.cache -prune -o -name "*.zip" -print); do [ -d ${z%.zip} ] || unzip -q $z -d ${z%.zip}; done; log "bench physvid unzipped" ) &
( for f in readout_data test_data; do get https://physion-v2.s3.amazonaws.com/$f.zip physionpp/$f.zip && { [ -d physionpp/$f ] || unzip -q physionpp/$f.zip -d physionpp/$f; }; done; log "bench physionpp rc=$?" ) &
( get http://phys101.csail.mit.edu/data/phys101_v1.0.tar phys101/phys101_v1.0.tar && tar -xf phys101/phys101_v1.0.tar -C phys101; log "bench phys101 rc=$?"
  $HF download facebook/IntPhys2 --repo-type dataset --local-dir intphys2 > $L/bench_intphys2.log 2>&1; log "bench intphys2 rc=$?" ) &
wait; log "BENCH DONE $(du -sh $B | cut -f1)"
