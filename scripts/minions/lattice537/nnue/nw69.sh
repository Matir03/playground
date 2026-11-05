#!/bin/bash
# nw69 (after si68): 1. t2curve to 4096 rows (tier-2 cost per row by batch size: the knee and the ceiling);
# 2. the user's NNUE walk (quick chains that run out of certainty finish by an NNUE max-value walk in fixed
# variable order, rejecting visited nodes, instead of tier-2 expansions): in-process flip nw (60 s arms, 600 s);
# 3. strength t1x nw=1 vs nw=0 at 800 visits each, 3 seeds x 64 (dp on both).
cd /home/matir/playground
while pgrep -x si68.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
BIN=$O/minions-engine.nw; NN=$O/m6e/n8.bin
LATTICE_DIR=$G timeout 1200 $O/t2curve.test lattice_ort::tests::t2_cost_curve --ignored --nocapture > $O/t2curve2.log 2>&1
echo "$(date +%H:%M) t2curve2: $(grep 'tier2 rows' $O/t2curve2.log | grep 'kids/row  25' | sed 's/  */ /g' | tr '\n' ';')" >> $R
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
rm -rf $SP/lg_n69; log=$O/nw69_flip.log
LATTICE_NNUE=$NN LATTICE_NNUE_STAGES=x LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=nw STEPS_DP_REALIZE=1 timeout 1200 $BIN lattice-gen --out $SP/lg_n69 --secs 600 $GEN > $log 2>&1
echo "$(date +%H:%M) nw69 flip (NNUE walk = arm 1): $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'NNUE walks' $log | tail -1 | sed 's/^ *//') | $(grep -a 'lattice runner' $log | tail -1 | sed 's/^ *//' | cut -c1-170) | $(grep -a -c -i panick $log) panics $(grep -a -c '^Error' $log) errors" >> $R
rm -rf $SP/lg_n69
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+nw=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+nw=0:vprior=100:$G"
for sd in 9601 10011 10021; do
  tag=g69_nw_$sd
  [ -f $O/$tag.done ] || { LATTICE_NNUE=$NN LATTICE_NNUE_STAGES=x python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) nw69 NNUE walk vs off, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) nw69 done" >> $R
