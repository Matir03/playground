#!/bin/bash
# 2026-11-21: Entropy-matched & high-N (256-game) confirmation of clean Tier-2 prior gains:
# t2clean_mix at T=1.15 matches gen1356 Moves entropy (H=1.145 vs 1.150) while cutting Fates/Spawns
# excess (-0.025/-0.069); T=1.25 strictly beats gen1356 excess in all 3 stages (F 0.264, M 0.326, S 0.191).
# Runs 4 x 256-game (128 pairs, fresh seed 20261122) 800v matches vs gen1356 (dv=0).
# Queued cleanly behind fmut3_champ_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.fmut2; BASE=$D/nets/gen1356
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:"
M=$P/t2pol_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== 4 x 256-game 800v matches of entropy-matched & stage-selective t2clean vs gen1356 ($(date +%T))"
for tag in t2clean_mix_T115 t2clean_mix_T125 t2clean_spawns t2clean_moves; do
  out="${tag}_256g"
  [ -f $M/$out.done ] && continue
  echo "--- match $out vs gen1356 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "${SPEC}$P/nets/gen1356_$tag" --b "${SPEC}$BASE" \
    --n1 800 --pairs 128 --threads 24 --seed 20261122 --opening-turns 2 --even-bid \
    --game-log $M/$out.jsonl 2>&1 | tee $M/$out.log | grep -E '^A score|rror' | sed "s/^/  $out: /" && touch $M/$out.done
done
echo "done ($(date +%T))"
