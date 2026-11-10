#!/bin/bash
# cal1 (2026-11-10, user: calibrate self-play for throughput with the small 64x6 / 32x4 net before the 12k-record cycle).
# Net: gen 7 (bootstrapped on the 96x8 gens 1-7 data). Openings: endgame-heavy pool (from-end median 5) from gen 7.
# Self-play phase configs (SP_*): --target-t1 2000, 0.25 tier-2 nodes per record; rate = tier-1 records/s after the 60 s ramp.
# Tier-2 phase configs (T2_*): --target-t1 1000, 3 nodes per record; rate = the phase's final nodes/s.
# Each config: peak RSS (sampled). Results: cal1.txt; each config twice, interleaved (run-level noise ~15%).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null
D=data/models/minions/board10; C=$D/cal; mkdir -p $C; R=$C/cal1.txt
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
BIN=$D/bin/minions-engine; NET=$D/nets/gen7
if [ ! -f $C/pool.bin ]; then
  $BIN lattice-gen --out $C/refill --onnx $NET --seed 77 --pool $C/pool.bin --refill-to 4096 $OPEN_FLAGS > $C/refill.log 2>&1
  rm -rf $C/refill; echo "$(date +%H:%M) pool: $(grep 'openings:' $C/refill.log | head -1)" >> $R
fi
run() {  # run <tag> <records args> <gen flags>
  local tag=$1 rec=$2 gf=$3
  rm -rf $C/out; cp $C/pool.bin $C/pool_run.bin
  ( peak=0; while true; do r=$(ps -C minions-engine -o rss= | awk '{s+=$1} END {print int(s/1024)}'); [ "$r" -gt "$peak" ] && peak=$r && echo $peak > $C/peak; sleep 5; done ) & W=$!
  echo 0 > $C/peak
  timeout 1800 $BIN lattice-gen --out $C/out --onnx $NET --secs 0 --seed $((RANDOM)) --pool $C/pool_run.bin --n1 800 --n2 20 \
    $rec --rooted-frac 1.0 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 --lview --value-prior-tau 100 $gf $SEARCH_FLAGS > $C/$tag.log 2>&1
  local st=$?; kill $W
  local sp=$(grep -E '^  [0-9]+s: games' $C/$tag.log | sed -E 's/^  ([0-9]+)s:.* t1 ([0-9]+) .*/\1 \2/' | awk '$1 >= 60 && !a {a=$1; b=$2} {c=$1; d=$2} END {if (c > a) printf "%.1f", (d - b) / (c - a); else print "na"}')
  local t2=$(grep -E 'tier-2 phase [0-9]+s:' $C/$tag.log | tail -1 | sed -E 's/.*searched \(([0-9.]+)\/s\).*/\1/')
  echo "$(date +%H:%M) $tag: self-play t1 $sp/s, tier-2 $t2 nodes/s, peak RSS $(cat $C/peak) MB, status $st" >> $R
}
base="--workers 16 --games 12 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
SPREC="--target-t1 2000 --rooted-per-t1 0.25"
T2REC="--target-t1 1000 --rooted-per-t1 3"
for rep in 1 2; do
  run SP_base_r$rep "$SPREC" "$base"
  run SP_g8_r$rep "$SPREC" "${base/--games 12/--games 8}"
  run SP_g16_r$rep "$SPREC" "${base/--games 12/--games 16}"
  run SP_if32_r$rep "$SPREC" "${base/--inflight 16/--inflight 32}"
  run SP_if8_r$rep "$SPREC" "${base/--inflight 16/--inflight 8}"
  run SP_s2_r$rep "$SPREC" "${base/--lattice-sessions 3/--lattice-sessions 2}"
  run SP_s4_r$rep "$SPREC" "${base/--lattice-sessions 3/--lattice-sessions 4}"
  run SP_w20_r$rep "$SPREC" "${base/--workers 16/--workers 20}"
  run T2_t16i8_r$rep "$T2REC" "$base --rooted-tasks 16 --rooted-inflight 8"
  run T2_t32i8_r$rep "$T2REC" "$base --rooted-tasks 32 --rooted-inflight 8"
  run T2_t64i8_r$rep "$T2REC" "$base --rooted-tasks 64 --rooted-inflight 8"
  run T2_t16i16_r$rep "$T2REC" "$base --rooted-tasks 16 --rooted-inflight 16"
  run T2_t32i16_r$rep "$T2REC" "$base --rooted-tasks 32 --rooted-inflight 16"
  run T2_t16i32_r$rep "$T2REC" "$base --rooted-tasks 16 --rooted-inflight 32"
done
echo "$(date +%H:%M) cal1 done" >> $R
