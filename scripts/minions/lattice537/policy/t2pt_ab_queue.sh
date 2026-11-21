#!/bin/bash
# 2026-11-21: Isolated Item 1 test (--t2-puct-temp / t1x t2pt=T):
# Softens PUCT priors ONLY in Lattice::select / select_quick while keeping quick_plan
# 100% deterministic on raw sharp k.logp.
# Tests t2pt in isolation (128g 800v matches vs baseline gen1356 @ t2pt=1.0):
#   - On base gen1356: t2pt = 1.25, 1.5, 2.0
#   - On sharpened t2clean_mix (dv=0): t2pt = 1.25, 1.5, 2.0
#   - On sharper t2clean_deep (dv=0): t2pt = 1.5
# Queued cleanly behind t2clean_entropy_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.t2pt; BASE=$D/nets/gen1356
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/t2pt_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh" || $2=="scripts/minions/lattice537/policy/t2clean_entropy_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== Item 1 isolated A/B: decoupled t2pt (128g 800v vs gen1356 @ t2pt=1.0) ($(date +%T))"
for spec in \
  "base_t2pt125:$BASE:1.25" \
  "base_t2pt150:$BASE:1.5" \
  "base_t2pt200:$BASE:2.0" \
  "mix_t2pt125:$P/nets/gen1356_t2clean_mix:1.25" \
  "mix_t2pt150:$P/nets/gen1356_t2clean_mix:1.5" \
  "mix_t2pt200:$P/nets/gen1356_t2clean_mix:2.0" \
  "deep_t2pt150:$P/nets/gen1356_t2clean_deep:1.5"; do
  IFS=: read -r tag net t2pt <<< "$spec"
  [ -f $M/$tag.done ] && continue
  echo "--- match $tag (t2pt=$t2pt) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+t2pt=${t2pt}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 64 --threads 24 --seed 20261123 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
done
echo "done ($(date +%T))"
