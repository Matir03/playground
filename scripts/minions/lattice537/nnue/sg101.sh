#!/bin/bash
# sg101: single-game in-flight scaling with speculative widening (t1x wc=N: a node short of turns starts up to N
# widenings instead of making visits wait). 8 pairs (16 games; a pair's 2 games run together), --threads 1, 800 visits,
# same seed per arm. Arms: if16 (prod), if64, if64 wc8, if128 wc16, if256 wc32. Then a liveness census (LATGEN_MEM).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.wc
for cfg in "16 0" "64 0" "64 8" "128 16" "256 32"; do
  set -- $cfg; inf=$1; wc=$2; tag=g101_if${inf}_wc$wc
  P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+wc=$wc:vprior=100:$G"
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 3600 $BIN steps-match --a "$P" --b "$P" --n1 800 --pairs 8 --threads 1 --seed 777 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 &
  pid=$!; sleep 45; gpu=$(nvidia-smi.exe --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader 2>/dev/null | tr -d '\r'); wait $pid
  echo "$(date +%H:%M) sg101 in flight $inf wc $wc, 800 visits: s/visit, s/turn, turns: $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ') | GPU at 45 s: $gpu | $(grep -a -c -i panick $O/$tag.log) panics | $(grep '^A score' $O/$tag.log | cut -c1-60)" >> $R
done
rm -rf $SP/lg_c101; log=$O/census101.log
LATGEN_MEM=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP/lg_c101 --onnx $G --secs 150 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
  --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 30 \
  --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
  --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
echo "$(date +%H:%M) census101: $(grep -a 'memory (GB)' $log | tail -1 | sed 's/^ *//')" >> $R
rm -rf $SP/lg_c101
echo "$(date +%H:%M) sg101 done" >> $R
