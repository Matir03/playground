#!/bin/bash
# 2026-11-21: Clean 1-feature-at-a-time validation of the 3-model audit's #1 and #2 ROI items:
#   Part 1: Re-judge verdict_sel_deep/posts.bin with clean bp=16, pw_c_deep=4 judge
#           (3.5x lower 4k->32k MAE than bp=inf!).
#   Part 2: Strictly isolated 256g 800v A/B matches (seed 20261130) vs baseline gen1356:
#     - t2ec1:  t2ec=1 ONLY (1-count prior-weighted expansion credit, lattice.rs:4629)
#     - t2ec2:  t2ec=2 ONLY (1-count per-var max expansion credit)
#     - pd:     pd=1 ONLY (ply-agnostic dedup, game.rs:356)
#     - kws:    kws=1 ONLY (clear exhausted vis.wstart prefixes, tier1.rs:3870)
#     - cool_base: t2pt=1.5+t2pc=-0.1 ONLY (fixed extra_n + true cooling on gen1356)
#     - cool_mix:  t2pt=1.5+t2pc=-0.1 ONLY (fixed extra_n + true cooling on t2clean_mix)
# Queued cleanly behind sel_next_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537; A=$S/policy/analysis
BIN=$P/minions-engine.audit1; BASE=$D/nets/gen1356; MIX=$P/nets/gen1356_t2clean_mix
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/audit_fixes; mkdir -p $M

while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/sel_next_queue.sh"{f=1} END{exit !f}'; do sleep 20; done

echo "=== Part 1: Clean bp=16, pw_c_deep=4 re-judge of verdict_sel_deep ($(date +%T))"
O=$P/verdict_sel_deep
O16=$P/verdict_sel_deep_p16
if [ -f "$O/posts.bin" ] && [ ! -f "$O16/posts.done" ]; then
  mkdir -p "$O16"
  cp -f "$O/posts.bin" "$O/pool.json" "$O/arms.json" "$O/meta.json" "$O16/" 2>/dev/null || true
  for f in "$O"/*.json "$O"/*.tsv "$O"/*.txt; do
    [ -f "$f" ] && cp -n "$f" "$O16/" 2>/dev/null || true
  done
  $BIN lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=16,dc=4,rp=0.25,rl=2,take=1:vprior=100:$BASE" \
    --positions "$O16/posts.bin" --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out "$O16/posts.jsonl" --refs "$O16/posts.refs.bin" \
    > "$O16/posts.log" 2>&1 && touch "$O16/posts.done"
  python3 $A/verdict_an.py "$O16"
fi

echo "=== Part 2: Isolated 256g 800v A/B matches of audit fixes (seed 20261130) ($(date +%T))"
for spec in \
  "t2ec1_256g:$BASE:+t2ec=1" \
  "t2ec2_256g:$BASE:+t2ec=2" \
  "pd_256g:$BASE:+pd=1" \
  "kws_256g:$BASE:+kws=1" \
  "cool_base_256g:$BASE:+t2pt=1.5+t2pc=-0.1" \
  "cool_mix_256g:$MIX:+t2pt=1.5+t2pc=-0.1"; do
  IFS=: read -r tag net extra <<< "$spec"
  [ -f "$M/$tag.done" ] && continue
  t0=$(date +%s)
  echo "--- match $tag ($extra) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1${extra}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 128 --threads 24 --seed 20261130 --opening-turns 2 --even-bid \
    --game-log "$M/$tag.jsonl" 2>&1 | tee "$M/$tag.log" | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch "$M/$tag.done"
  echo "  $tag elapsed: $(($(date +%s) - t0))s"
done
echo "done ($(date +%T))"
