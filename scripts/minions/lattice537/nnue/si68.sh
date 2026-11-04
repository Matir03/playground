#!/bin/bash
# si68: spawn-prior inheritance (chained spawn nodes take their creating spawn parent's priors/values; no GPU row).
# 1. throughput: in-process flip (LATTICE_FLIP_WHAT=si, 60 s arms, 600 s; changes priors only, not legality);
# 2. strength: t1x si=1 vs si=0 at 800 visits each, 3 seeds x 64 (dp on both).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.si
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
rm -rf $SP/lg_s68; log=$O/si68_flip.log
LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=si STEPS_DP_REALIZE=1 timeout 1200 $BIN lattice-gen --out $SP/lg_s68 --secs 600 $GEN > $log 2>&1
echo "$(date +%H:%M) si68 flip (inheritance = arm 1): $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'spawn-prior inheritance' $log | tail -1 | sed 's/^ *//') | $(grep -a 'lattice runner' $log | tail -1 | sed 's/^ *//' | cut -c1-160) | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_s68
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=0:vprior=100:$G"
for sd in 9601 10011 10021; do
  tag=g68_si_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) si68 spawn inheritance vs off, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) si68 done" >> $R
