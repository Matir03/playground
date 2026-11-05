#!/bin/bash
# wave95 (user: 1536-row tier-2 / 512-row tier-1 waves, with the parallelism to fill them): B = wait-for-wave policy
# (LATTICE_PIPE=0, LATTICE_MIN_ROWS 1536, wait cap 25 ms) fed by 32 games x 48 in flight (1536 descents) and tier-1 rows
# released in 15 ms epochs, vs A = production (24 x 16, adaptive pipeline). si on both; 180 s runs, mirrored A B B A A B.
cd /home/matir/playground
while pgrep -x t1src96.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
COMMON="--onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 \
  --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
i=0
for c in A B B A A B; do
  i=$((i + 1)); rm -rf $SP/lg_w95; log=$O/wave95_${i}_$c.log
  if [ $c = B ]; then
    env LATTICE_PIPE=0 LATTICE_MIN_ROWS=1536 LATTICE_WAIT_US=25000 LATTICE_T1_MIN=100000 LATTICE_T1_EPOCH_US=15000 LATTICE_T1_WAIT_US=45000 LATTICE_T1_HOLD_IDLE=1 \
      LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $D/bin/minions-engine.cycle lattice-gen --out $SP/lg_w95 $COMMON --games 32 --inflight 48 > $log 2>&1 &
  else
    env LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $D/bin/minions-engine.cycle lattice-gen --out $SP/lg_w95 $COMMON --games 24 --inflight 16 > $log 2>&1 &
  fi
  pid=$!; sleep 150; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1) 2>/dev/null); wait $pid
  echo "$(date +%H:%M) wave95 run $i $c: $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | rss $(( ${rss:-0} / 1024 )) MB | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call, busy [0-9]*% of wall (tier 1 [0-9]*%)') | $(grep -a '^runner:' $log | tail -1 | grep -o 'calls tier-1 rows [^;]*' | cut -c1-120) | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_w95; sleep 30
done
echo "$(date +%H:%M) wave95 done" >> $R
