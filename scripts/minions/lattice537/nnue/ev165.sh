#!/bin/bash
# ev165 (2026-11-09): eviction level 3 (every unused inner node, once): (a) identity at 1 in flight vs ev163's evict-0 game;
# (b) ABBA level 1 vs 3 at 3200 x 8 (mem164's config): RSS, census, rebuilds and their cost.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.evict3
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
LATTICE_EVICT=3 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 800 \
  --n1-b 800 --pairs 1 --threads 1 --seed 4801 --lattice-inflight 1 --lattice-inflight-b 1 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/ev165_3.jsonl > $O/ev165_3.log 2>&1
echo "$(date +%H:%M) ev165 identity level 3 (1 in flight): exit $? $(grep -a -c -i panick $O/ev165_3.log) panics | $(python3 scripts/minions/lattice537/nnue/samegame.py $O/ev163_0.jsonl $O/ev165_3.jsonl | cut -d'|' -f2)" >> $R
i=0
for ev in 1 3 3 1; do
  i=$((i+1)); SP=$O/tmp_m165; rm -rf $SP; log=$O/ev165_$i.log
  LATTICE_EVICT=$ev LATTICE_SINK_TRUNKS=0 LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP --onnx $G --secs 240 \
    --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 3200 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 \
    --games 8 --inflight 64 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 \
    --backup-p 16 --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 200; rss=$(ps -o rss= -p $(pgrep -P $pid | head -1)); wait $pid
  echo "$(date +%H:%M) ev165 run $i evict $ev: rss at 200 s $(( ${rss:-0} / 1024 )) MB | $(grep -a -c -i panick $log) panics | $(grep -a 'state eviction' $log | tail -1 | sed 's/^ *//') | $(grep -a 'new-turn descents' $log | tail -1 | grep -o 'new-turn descents: [0-9]*') | $(grep -a 'runner:' $log | tail -1 | grep -o '[0-9.]* ms/call') | $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//' | grep -oE '^memory \(GB\): nodes [0-9.]+|kids [0-9.]+|node count [0-9.]+M|state: [a-z ]+ [0-9.]+|= [0-9.]+ accounted' | tr '\n' ',')" >> $R
  rm -rf $SP
done
