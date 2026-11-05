#!/bin/bash
# nw70: NNUE walk at EQUAL TIME: walk at 2400 visits vs off at 800 (nw69 s/turn 0.65 vs 1.87 at 800 each; equal-visit seed 9601 was 0.078).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.nw; NN=$O/m6e/n8.bin
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+nw=1:vprior=100:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+nw=0:vprior=100:$G"
for sd in 9601 10011; do
  tag=g70_nw3x_$sd
  [ -f $O/$tag.done ] || { LATTICE_NNUE=$NN LATTICE_NNUE_STAGES=x python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 2400 --n1-b 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) nw70 NNUE walk 2400 vs off 800 (equal time), seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) nw70 done" >> $R
