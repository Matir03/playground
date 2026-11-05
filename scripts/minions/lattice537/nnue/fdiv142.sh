#!/bin/bash
# fdiv142: concurrent descents at an unreturned base take variant quick plans (t1x fdiv=K: the j-th concurrent descent switches the
# plan's j-th most contested variable to its second choice) instead of a plain, expansion-heavy descent. p16 3200 vs fixed 16 default,
# seed 7301 (256+tail default: 0.406, rows 22.4k; 64: 0.453, rows 17.2k), 16 pairs, diag. Stop rule: abandon if 256 scores < 0.35.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
BIN=$O/minions-engine.fdiv
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1"
B="$base:vprior=100:$G"
for cfg in "256 +tail=0.95+fdiv=8" "64 +tail=0.95+fdiv=8" "16 +fdiv=8"; do
  set -- $cfg; inf=$1; x=$2; tag=fd142_if$inf
  A="$base$x:vprior=100:$G"
  [ -f $O/$tag.done ] || { STEPS_SLOW_DUMP=$O/hang112/slow142:300 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" \
    --n1 3200 --n1-b 3200 --pairs 16 --threads 16 --seed 7301 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  sc=$(grep '^A score' $O/$tag.log | awk '{print $3}')
  echo "$(date +%H:%M) fdiv142 A $inf$x vs B 16 (p16 3200, seed 7301): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | diag: $(python3 $S/nnue/t1diag.py 6 $O/$tag.jsonl | awk '{printf "%s expand_rows %s root_rows %s secs %s | ", $1, $15, $35, $39}') div_chains $(grep -o '"div_chains_total":[0-9]*' $O/$tag.jsonl | tail -1)" >> $R
  [ "$inf" = 256 ] && python3 -c "import sys; sys.exit(0 if float('${sc:-0}') >= 0.35 else 1)" || { [ "$inf" = 256 ] && { echo "$(date +%H:%M) fdiv142 stop rule: 256 < 0.35" >> $R; break; }; }
done
echo "$(date +%H:%M) fdiv142 done" >> $R
