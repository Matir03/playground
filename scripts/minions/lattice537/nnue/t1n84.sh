#!/bin/bash
# t1n84 (after t1d83): tier-1 NNUE hybrid with the better distilled leaf net (holdout corr): 1. in-process flip t1n (60 s arms, 600 s);
# 2. strength t1x t1n=1 vs 0 at 800 visits each, 3 seeds x 64 (si on both).
cd /home/matir/playground
while pgrep -x t1d83.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.t1n
best=""; bc=0
for l1 in 512 1024; do
  c=$(grep -a 'holdout' $O/t1d83_train_l$l1.log | tail -1 | grep -o 'corr [0-9.]*' | cut -d' ' -f2)
  [ -n "$c" ] && [ -f $O/t1leaf_l$l1/n8.bin ] && python3 -c "import sys; sys.exit(0 if float('$c') > float('$bc') else 1)" && { best=$O/t1leaf_l$l1/n8.bin; bc=$c; }
done
[ -n "$best" ] || { echo "$(date +%H:%M) t1n84: no distilled net" >> $R; exit 1; }
export LATTICE_T1_NNUE=$best
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
rm -rf $SP/lg_t84; log=$O/t1n84_flip.log
LATTICE_SPAWN_INHERIT=1 LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=t1n STEPS_DP_REALIZE=1 timeout 1200 $BIN lattice-gen --out $SP/lg_t84 --secs 600 $GEN > $log 2>&1
echo "$(date +%H:%M) t1n84 flip (hybrid = arm 1; net $best corr $bc): $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'tier-1 NNUE hybrid' $log | tail -1 | sed 's/^ *//') | $(grep -a '^runner:' $log | tail -1 | cut -c1-200) | $(grep -a -c -i panick $log) panics $(grep -a -c '^Error' $log) errors" >> $R
rm -rf $SP/lg_t84
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+t1n=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+t1n=0:vprior=100:$G"
for sd in 9601 10011 10021; do
  tag=g84_t1n_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) t1n84 tier-1 NNUE hybrid vs off, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) t1n84 done" >> $R
