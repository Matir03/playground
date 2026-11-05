#!/bin/bash
# m106: adaptive in-flight (t1x ifr=R: cap = max(16, visits_done / R), up to --lattice-inflight) vs fixed 16, equal visits, seed 9601,
# 32 pairs: a) 3200 v, max 256, R 25; b) 3200 v, max 256, R 12; c) 800 v, max 64, R 12. Then single-game s/turn for a and b (sg).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.ifr
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1:vprior=100:$G"
for cfg in "a 3200 256 25" "b 3200 256 12" "c 800 64 12"; do
  set -- $cfg; arm=$1; nv=$2; inf=$3; r=$4; tag=m106$arm
  A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+ifr=$r:vprior=100:$G"
  [ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 $nv --n1-b $nv \
    --pairs 32 --threads 16 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) m106$arm (A adaptive in flight max $inf ifr $r vs B 16, both $nv visits): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn (16 games at once) $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
for cfg in "16 0 3200" "256 25 3200" "256 12 3200"; do
  set -- $cfg; inf=$1; r=$2; nv=$3; tag=g106_if${inf}_r$r
  P="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1+si=1+ifr=$r:vprior=100:$G"
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 3600 $BIN steps-match --a "$P" --b "$P" --n1 $nv --pairs 2 --threads 1 --seed 777 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) sg106 single game in flight $inf ifr $r, $nv visits: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*')" >> $R
done
echo "$(date +%H:%M) m106 done" >> $R
