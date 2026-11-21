#!/bin/bash
# 2026-11-21: Isolated Item 2 test (--t2-puct-cool / t1x t2pc=A):
# Visit-adaptive temperature cooling ONLY (t2pt=1.0, t2vo=0):
#   T_eff(N_vis) = 1.0 + t2pc * ln(1 + N_vis) in select() / select_quick(), quick_plan untouched.
# 128g 800v matches vs baseline gen1356 @ t2pc=0.0 on BOTH gen1356 and sharpened t2clean_mix.
# Queued cleanly behind t2pt_ab_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.sel1; BASE=$D/nets/gen1356
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/t2pc_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh" || $2=="scripts/minions/lattice537/policy/t2clean_entropy_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pt_ab_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== Item 2 isolated A/B: visit-adaptive cooling t2pc (128g 800v vs gen1356) ($(date +%T))"
for spec in \
  "base_t2pc025:$BASE:0.25" \
  "base_t2pc050:$BASE:0.5" \
  "base_t2pc100:$BASE:1.0" \
  "mix_t2pc025:$P/nets/gen1356_t2clean_mix:0.25" \
  "mix_t2pc050:$P/nets/gen1356_t2clean_mix:0.5" \
  "mix_t2pc100:$P/nets/gen1356_t2clean_mix:1.0"; do
  IFS=: read -r tag net t2pc <<< "$spec"
  [ -f $M/$tag.done ] && continue
  echo "--- match $tag (t2pc=$t2pc) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+t2pc=${t2pc}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 64 --threads 24 --seed 20261124 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
done
echo "done ($(date +%T))"
