#!/bin/bash
# evs121: single-game GPU share. run_until is single-threaded and synchronous (CPU advance, then one blocking eval call): per search,
# eval_secs vs secs at 3200 p16 tail .95, in flight 16 / 64 / 128 (1 pair, 1 thread, seed 777).
cd /home/matir/playground
while pgrep -x m120.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
P="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95:vprior=100:$G"
for inf in 16 64 128; do
  tag=e121_if$inf
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 1800 $O/minions-engine.evs steps-match --a "$P" --b "$P" --n1 3200 --pairs 1 --threads 1 --seed 777 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  echo "$(date +%H:%M) evs121 single game 3200 in flight $inf: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s secs %s eval_secs %s calls %s exp_rows %s val_rows %s | ", $1, $25, $21, $19, $15, $17}')" >> $R
done
echo "$(date +%H:%M) evs121 done" >> $R
