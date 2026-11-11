#!/bin/bash
# t2cal (2026-11-10, user: tune the tier-2 phase). Waits for the cycle to stop (STOP touched after gen 8), then measures the
# tier-2 phase on the newest net with the cycle's settings (n1 200, 8 games x 8 in flight): 3000 rooted searches per run
# (--target-t1 1000 --rooted-per-t1 3). Grid: --rooted-tasks 16/32/64/128 at --rooted-inflight 8 (concurrency only: quality-
# neutral), and rooted-inflight 4/16 at tasks 32 (changes each search). Metric: tier-2 phase searches/s (same net, same records),
# plus expansions/s and peak RSS. Two interleaved rounds. Results: cal/t2cal.txt. Then restarts nothing (the agent picks).
cd /home/matir/playground
D=data/models/minions/board10; C=$D/cal; R=$C/t2cal.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 30; done
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
BIN=$D/bin/minions-engine
NET=$D/nets/$(ls $D/nets | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n | tail -1 | sed 's/^/gen/')
echo "$(date +%H:%M) t2cal on $NET" >> $R
[ -f $C/pool_t2.bin ] || cp $D/openings.bin $C/pool_t2.bin
run() {  # run <tag> <extra flags>
  local tag=$1 xf=$2
  rm -rf $C/out; cp $C/pool_t2.bin $C/pool_run.bin
  echo 0 > $C/peak
  ( peak=0; while true; do r=$(ps -C minions-engine -o rss= | awk '{s+=$1} END {print int(s/1024)}'); [ "$r" -gt "$peak" ] && peak=$r && echo $peak > $C/peak; sleep 5; done ) & W=$!
  timeout 2400 $BIN lattice-gen --out $C/out --onnx $NET --secs 0 --seed $RANDOM --pool $C/pool_run.bin --n1 $N1 --n2 20 \
    --target-t1 1000 --rooted-per-t1 3 --rooted-frac 1.0 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 --lview --value-prior-tau 100 \
    $GEN_FLAGS $xf $SEARCH_FLAGS > $C/$tag.log 2>&1
  local st=$?; kill $W
  local l=$(grep -E 'tier-2 phase [0-9]+s:' $C/$tag.log | tail -1)
  local n=$(echo "$l" | sed -E 's/.*searched \(([0-9.]+)\/s\).*/\1/'); local ex=$(echo "$l" | sed -E 's/.*expansions ([0-9]+)\/s.*/\1/')
  local gpu=$(grep -E 'tier-2 phase runner' $C/$tag.log | grep -oE '[0-9]+ calls/s, [0-9]+ rows/call' | head -1)
  echo "$(date +%H:%M) $tag: tier-2 $n searches/s, $ex expansions/s ($gpu), peak RSS $(cat $C/peak) MB, status $st" >> $R
}
for rep in 1 2; do
  run t16i8_r$rep "--rooted-tasks 16 --rooted-inflight 8"
  run t32i8_r$rep "--rooted-tasks 32 --rooted-inflight 8"
  run t64i8_r$rep "--rooted-tasks 64 --rooted-inflight 8"
  run t128i8_r$rep "--rooted-tasks 128 --rooted-inflight 8"
  run t32i4_r$rep "--rooted-tasks 32 --rooted-inflight 4"
  run t32i16_r$rep "--rooted-tasks 32 --rooted-inflight 16"
done
echo "$(date +%H:%M) t2cal done" >> $R
