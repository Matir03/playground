#!/bin/bash
# sp128: the per-search in-flight ramp in SELF-PLAY at the cycle's budget (800, max backup): LATTICE_IFR=R, --inflight max. 24 games,
# 180 s, order A B C A: A prod (16); B R12 max 64; C R25 max 64. Reports turns, expansions, rows/call, busy. (Strength at 800 under
# max: R12 max64 0.484 vs fixed 16.)
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.adv
COMMON="--onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 \
  --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24"
i=0
for c in A B C A; do
  i=$((i + 1)); rm -rf $SP/lg_s128; log=$O/sp128_${i}_$c.log
  case $c in
    A) E=""; X="--inflight 16" ;;
    B) E="LATTICE_IFR=12"; X="--inflight 64" ;;
    C) E="LATTICE_IFR=25"; X="--inflight 64" ;;
  esac
  env $E LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP/lg_s128 $COMMON $X > $log 2>&1 &
  pid=$!; sleep 170; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null); wait $pid
  echo "$(date +%H:%M) sp128 run $i $c ($E $X): $(grep -a 'self-play totals' $log | tail -1 | sed 's/^ *//') | rss $(( ${rss:-0} / 1024 )) MB | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_s128; sleep 30
done
echo "$(date +%H:%M) sp128 done" >> $R
