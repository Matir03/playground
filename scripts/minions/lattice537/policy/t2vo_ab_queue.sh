#!/bin/bash
# 2026-11-21: Isolated Item 4a test (--t2-var-order / t1x t2vo=M):
# Variable ordering ONLY (t2pt=1.0, t2pc=0.0):
#   1 = highest-entropy live variable first
#   2 = lowest-entropy (trivial) live variable first
#   3 = fixed random live variable per node
#   4 = re-randomized live variable per visit
# 128g 800v matches vs baseline gen1356 @ t2vo=0 (all variables compete in PUCT).
# Queued cleanly behind t2pc_ab_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.sel1; BASE=$D/nets/gen1356
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/t2vo_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh" || $2=="scripts/minions/lattice537/policy/t2clean_entropy_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pt_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pc_ab_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== Item 4a isolated A/B: variable ordering t2vo (128g 800v vs gen1356) ($(date +%T))"
for spec in \
  "base_t2vo1_maxH:$BASE:1" \
  "base_t2vo2_minH:$BASE:2" \
  "base_t2vo3_randN:$BASE:3" \
  "base_t2vo4_randV:$BASE:4" \
  "mix_t2vo1_maxH:$P/nets/gen1356_t2clean_mix:1" \
  "mix_t2vo2_minH:$P/nets/gen1356_t2clean_mix:2"; do
  IFS=: read -r tag net t2vo <<< "$spec"
  [ -f $M/$tag.done ] && continue
  echo "--- match $tag (t2vo=$t2vo) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+t2vo=${t2vo}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 64 --threads 24 --seed 20261125 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
done
echo "done ($(date +%T))"
