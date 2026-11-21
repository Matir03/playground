#!/bin/bash
# 2026-11-21: Isolated Item 3 test (--combat-split / t1x csplit=1):
# Lean-verified (CombatSplit.lean) split of Stage::Moves into Phase 2a (CombatMoves)
# then Phase 2b (check-free NonCombatMoves).
# Tests csplit=1 strictly in isolation:
#   1. 128g 800v match: base gen1356 csplit=1 vs gen1356 csplit=0
#   2. 128g 800v match: t2clean_mix csplit=1 vs gen1356 csplit=0
#   3. 128g 800v match: t2clean_mix csplit=1 vs t2clean_mix csplit=0 (direct A/B on sharpened net)
#   4. Paired throughput timing (csplit=0 vs csplit=1 on 32 openings @ 8000v)
# Queued cleanly behind t2vo_ab_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.csplit; BASE=$D/nets/gen1356; MIX=$P/nets/gen1356_t2clean_mix
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
MSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$MIX"
M=$P/csplit_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh" || $2=="scripts/minions/lattice537/policy/t2clean_entropy_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pt_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pc_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/t2vo_ab_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== Item 3 isolated A/B: combat_split (csplit=1) ($(date +%T))"
for spec in \
  "base_csplit_vs_base:$BASE:base" \
  "mix_csplit_vs_base:$MIX:base" \
  "mix_csplit_vs_mix:$MIX:mix"; do
  IFS=: read -r tag net bkind <<< "$spec"
  case "$bkind" in
    base) B_USE="$BSPEC" ;;
    mix)  B_USE="$MSPEC" ;;
  esac
  [ -f $M/$tag.done ] && continue
  t0=$(date +%s)
  echo "--- match $tag (csplit=1) ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+csplit=1:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$B_USE" \
    --n1 800 --pairs 64 --threads 24 --seed 20261126 --opening-turns 2 --even-bid \
    --game-log $M/$tag.jsonl 2>&1 | tee $M/$tag.log | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch $M/$tag.done
  echo "  $tag elapsed: $(($(date +%s) - t0))s"
done

# Paired throughput timing on 32 fixed positions @ 8000v (csplit=0 vs csplit=1)
POS=$P/verdict_fmut3_champ/posts.bin
if [ -f "$POS" ] && [ ! -f "$M/bench_tput.done" ]; then
  echo "--- throughput benchmark on 32 positions @ 8000v ($(date +%T))"
  for mode in "off:0" "on:1"; do
    IFS=: read -r lbl flag <<< "$mode"
    t0=$(date +%s.%N)
    $BIN lattice-pick \
      --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1,csplit=${flag}:vprior=100:$BASE" \
      --positions "$POS" --first 0 --count 32 --threads 6 --inflight 32 --checkpoints 8000 \
      --out "$M/bench_${lbl}.jsonl" > "$M/bench_${lbl}.log" 2>&1
    t1=$(date +%s.%N)
    python3 -c "print(f'  csplit=${lbl}: {$t1 - $t0:.2f}s (32 pos @ 8000v)')"
  done
  touch "$M/bench_tput.done"
fi
echo "done ($(date +%T))"
