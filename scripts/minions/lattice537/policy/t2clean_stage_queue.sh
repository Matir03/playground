#!/bin/bash
# 2026-11-21: Stage-selective hybrid Tier-2 prior ablation (128g 800v vs gen1356, dv=0):
# Tests whether deep-tree policy sharpening improves Tier-2 play when restricted to
# Spawns (where nt2_spawn_exc dropped 24%: 0.262 -> 0.198) and Fates (0.285 -> 0.271),
# while keeping gen1356's Moves logits untouched (control: moves-only).
# Queued cleanly behind fmut3_sweetspot_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.fmut2; BASE=$D/nets/gen1356
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:"
M=$P/t2pol_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fmut3_sweetspot_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== Stage-selective Tier-2 prior 128g 800v matches vs gen1356 ($(date +%T))"
for tag in t2clean_spawns t2clean_fs t2clean_moves; do
  [ -f $M/$tag.done ] && continue
  echo "--- match $tag vs gen1356 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "${SPEC}$P/nets/gen1356_$tag" --b "${SPEC}$BASE" \
    --n1 800 --pairs 64 --threads 24 --seed 20261121 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
done
echo "done ($(date +%T))"
