#!/bin/bash
# slim80: the slim build (StepState.base shared) must play identically: rerun si68's seed-9601 match with it and compare game logs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=0:vprior=100:$G"
tag=g80_slim_9601
python3 $S/chunked_match.py $O/minions-engine.slim steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed 9601 \
  --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
same=$(python3 - "$O/$tag.jsonl" "$O/g68_si_9601.jsonl" <<'PY'
import sys, json
def finals(p): return sorted(json.loads(l).get("final","") for l in open(p))
a, b = finals(sys.argv[1]), finals(sys.argv[2])
print(f"{sum(x == y for x, y in zip(a, b))}/{len(a)} final positions equal")
PY
)
echo "$(date +%H:%M) slim80 slim build rerun of si68 seed 9601: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | vs si68 (0.516): $same" >> $R
