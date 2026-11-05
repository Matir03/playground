#!/bin/bash
# m103: Q-level virtual loss (t1x vlq=w) at 64 in flight vs production 16/800, seed 9601, 32 pairs: a) vlq 1 800 v, b) vlq 3 800 v, c) vlq 1 1400 v (equal time)
cd /home/matir/playground
while pgrep -x m102.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.vlq
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 1 800" "b 3 800" "c 1 1400"; do
  set -- $cfg; arm=$1; wc=$2; n1=$3; tag=m103$arm
  A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+vlq=$wc:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $n1 --n1-b 800 \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight 64 --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m103$arm (A in flight 64 vlq $wc $n1 visits vs B prod 16 / 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
done
echo "$(date +%H:%M) m103 done" >> $R
