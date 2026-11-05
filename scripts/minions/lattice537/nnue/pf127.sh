#!/bin/bash
# pf127: where single-game time goes (phase timers: advance / request prep / eval / feed) and whether parallel lattice steps + parallel
# feeding (t1x plat=W) help. Graphs on, p16, tail .95, 3200 visits, 1 pair 1 thread seed 777. plat 0 / 8 at in flight 64 and 128.
cd /home/matir/playground
while pgrep -x plat126.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.pfeed
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
for cfg in "0 64" "8 64" "0 128" "8 128"; do
  set -- $cfg; w=$1; inf=$2; tag=f127_w${w}_if$inf
  P="$base+plat=$w:vprior=100:$G"
  LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 3200 \
    --pairs 2 --threads 1 --seed 777 --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) pf127 single game graphs 3200 plat $w in flight $inf: first-4-turn $(python3 $S/nnue/early_spt.py 4 $O/$tag.jsonl | grep -o '[0-9.]* s/turn over [0-9]*') | per search: $(python3 $S/nnue/t1diag.py 4 $O/$tag.jsonl | head -1 | awk '{printf "secs %s eval %s advance %s prep %s feed %s calls %s", $31, $21, $23, $25, $27, $19}') | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
echo "$(date +%H:%M) pf127 done" >> $R
