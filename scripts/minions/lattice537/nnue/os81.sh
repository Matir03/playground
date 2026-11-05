#!/bin/bash
# os81: LATTICE_ONE_STREAM=1 (graph sessions on the runner's copy stream; no host sync between copy-in and replay).
# 1. identical play: si68 seed-9601 match with it, compare final positions; 2. self-play throughput, mirrored N O O N N O (180 s, 24 games, si on).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.os
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=0:vprior=100:$G"
tag=g81_os_9601
LATTICE_ONE_STREAM=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed 9601 \
  --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
same=$(python3 - "$O/$tag.jsonl" "$O/g68_si_9601.jsonl" <<'PY'
import sys, json
def finals(p): return sorted(json.loads(l).get("final","") for l in open(p))
a, b = finals(sys.argv[1]), finals(sys.argv[2])
print(f"{sum(x == y for x, y in zip(a, b))}/{len(a)} final positions equal")
PY
)
echo "$(date +%H:%M) os81 one-stream rerun of si68 seed 9601: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | $same | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
i=0
for c in N O O N N O; do
  i=$((i + 1)); rm -rf $SP/lg_o81; log=$O/os81_${i}_$c.log
  if [ $c = O ]; then export LATTICE_ONE_STREAM=1; else unset LATTICE_ONE_STREAM; fi
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP/lg_o81 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) os81 run $i $c (one stream ${LATTICE_ONE_STREAM:-0}): $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | $(grep -a '^runner:' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call') | $(grep -a '^runner:' $log | tail -1 | grep -o 'graph ms/replay: [^;]*') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_o81; sleep 30
done
unset LATTICE_ONE_STREAM
echo "$(date +%H:%M) os81 done" >> $R
