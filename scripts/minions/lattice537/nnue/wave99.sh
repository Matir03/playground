#!/bin/bash
# wave99: wave95 redone with CUDA-graph buckets that fit the waves (tier 2 to 2048 rows, tier 1 to 512; wave95's 1200-row
# calls ran plain in 72% of calls). A = production; B = 32 games x 48 in flight, wait-for-1536, tier-1 (all values) 15 ms epochs;
# C = 36 games x 16 in flight with the same wave policy (supply from games, not in-flight). 180 s, order A B C C B A.
cd /home/matir/playground
while pgrep -x t1all98.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.t1all
COMMON="--onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 \
  --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
WAVE="LATTICE_CG2=16,32,64,128,256,512,1024,1536,2048 LATTICE_CG1=16,32,64,128,256,512 LATTICE_PIPE=0 LATTICE_MIN_ROWS=1536 LATTICE_WAIT_US=25000 \
  LATTICE_T1_MIN=100000 LATTICE_T1_EPOCH_US=15000 LATTICE_T1_WAIT_US=45000 LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1"
i=0
for c in A B C C B A; do
  i=$((i + 1)); rm -rf $SP/lg_w99; log=$O/wave99_${i}_$c.log
  case $c in
    A) env LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP/lg_w99 $COMMON --games 24 --inflight 16 > $log 2>&1 & ;;
    B) env $WAVE LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP/lg_w99 $COMMON --games 32 --inflight 48 > $log 2>&1 & ;;
    C) env $WAVE LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP/lg_w99 $COMMON --games 36 --inflight 16 > $log 2>&1 & ;;
  esac
  pid=$!; sleep 170; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null); wait $pid
  echo "$(date +%H:%M) wave99 run $i $c: $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | rss $(( ${rss:-0} / 1024 )) MB | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a '^runner:' $log | tail -1 | grep -o 'CUDA graphs: tier 1 [0-9]* replays + [0-9]* plain, tier 2 [0-9]* + [0-9]*') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_w99; sleep 30
done
echo "$(date +%H:%M) wave99 done" >> $R
