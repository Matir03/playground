#!/bin/bash
# sp111 (user: deeper self-play searches -> more in-flight on average; games at different stages): self-play throughput with the
# per-search in-flight ramp (LATTICE_IFR). 180 s each, 24 games: A prod (800, max, 16); B 1600 p16 R12 max 128; C 3200 p16 R12 max 256;
# D 3200 p16 R12 max 256 with 1536-row waves (LATTICE_PIPE=0 MIN_ROWS 1536, graph buckets to 2048). Reports turns, t1 visits, rows/call, busy.
cd /home/matir/playground
while pgrep -x night110.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.wx
COMMON="--onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 \
  --t2-cache-mb 2048 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24"
WAVE="LATTICE_CG2=16,32,64,128,256,512,1024,1536,2048 LATTICE_CG1=16,32,64,128,256,512 LATTICE_PIPE=0 LATTICE_MIN_ROWS=1536 LATTICE_WAIT_US=25000"
i=0
for c in A B C D; do
  i=$((i + 1)); rm -rf $SP/lg_s111; log=$O/sp111_$c.log
  case $c in
    A) X="--n1 800 --backup-p inf --inflight 16"; E="" ;;
    B) X="--n1 1600 --backup-p 16 --inflight 128"; E="LATTICE_IFR=12" ;;
    C) X="--n1 3200 --backup-p 16 --inflight 256"; E="LATTICE_IFR=12" ;;
    D) X="--n1 3200 --backup-p 16 --inflight 256"; E="LATTICE_IFR=12 $WAVE" ;;
  esac
  env $E LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP/lg_s111 $COMMON $X > $log 2>&1 &
  pid=$!; sleep 170; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null); wait $pid
  echo "$(date +%H:%M) sp111 $c ($X $E): $(grep -a 'self-play totals' $log | tail -1 | sed 's/^ *//') | t1 visits $(grep -a ' t1 [0-9]* (' $log | tail -1 | grep -o ' t1 [0-9]*') | rss $(( ${rss:-0} / 1024 )) MB | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_s111; sleep 30
done
echo "$(date +%H:%M) sp111 done" >> $R
