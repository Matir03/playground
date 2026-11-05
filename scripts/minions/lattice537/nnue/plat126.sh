#!/bin/bash
# plat126: lattice steps on worker threads (t1x plat=W) for single-game speed; graphs on, p16, tail .95, 3200 visits.
#  speed (1 pair, 1 thread, seed 777): plat 0 / 4 / 8 at in flight 16 and 64, plat 8 at 128
#  strength, equal visits (seed 9601, 32 pairs): plat 8 vs plat 0, both in flight 64 (interleaving only; expect ~0.5)
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.plat
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
for cfg in "0 16" "4 16" "8 16" "0 64" "4 64" "8 64" "8 128"; do
  set -- $cfg; w=$1; inf=$2; tag=p126_w${w}_if$inf
  P="$base+plat=$w:vprior=100:$G"
  LATTICE_CUDA_GRAPH=1 STEPS_SLOW_DUMP=$O/hang112/slow126:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 3200 \
    --pairs 2 --threads 1 --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) plat126 single game graphs 3200 plat $w in flight $inf: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*') | $(python3 $S/nnue/t1diag.py 4 $O/$tag.jsonl | head -1 | awk '{printf "eval_secs %s calls %s", $21, $19}') | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
tag=m126; A="$base+plat=8:vprior=100:$G"; B="$base:vprior=100:$G"
[ -f $O/$tag.done ] || { LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 3200 --n1-b 3200 \
  --pairs 32 --threads 16 --seed 9601 --lattice-inflight 64 --lattice-inflight-b 64 --openings $D/openings_even256.bin --even-bid \
  --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
echo "$(date +%H:%M) m126 plat 8 vs plat 0 (p16 3200 equal visits, both in flight 64): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log)" >> $R
echo "$(date +%H:%M) plat126 done" >> $R
