#!/bin/bash
# 2026-11-21: High-N (256g fresh-seed) confirmation of isolated winners (Item 1 t2pt=1.25,
# Item 3 csplit=1), proper 32-pos @ 8000v csplit throughput bench, and 2-winner combo test.
# Queued cleanly behind rhead_ab_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.rsyn; BASE=$D/nets/gen1356; MIX=$P/nets/gen1356_t2clean_mix
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/sel_confirm; mkdir -p $M

while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/rhead_ab_queue.sh"{f=1} END{exit !f}'; do sleep 20; done

echo "=== Part 1: Paired throughput benchmark (32 positions @ 8000v, csplit=0 vs csplit=1) ($(date +%T))"
POS=$P/verdict_fmut3_champ/posts.bin
if [ -f "$POS" ] && [ ! -f "$M/bench_tput.done" ]; then
  for mode in "off:0" "on:1"; do
    IFS=: read -r lbl flag <<< "$mode"
    t0=$(date +%s.%N)
    $BIN lattice-pick \
      --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1,csplit=${flag}:vprior=100:$BASE" \
      --positions "$POS" --first 0 --count 32 --threads 6 --inflight 32 --checkpoints 8000 \
      --out "$M/bench_${lbl}.jsonl" --refs "$M/bench_${lbl}.refs.bin" > "$M/bench_${lbl}.log" 2>&1
    t1=$(date +%s.%N)
    python3 -c "print(f'  csplit=${lbl}: {${t1} - ${t0}:.2f}s (32 pos @ 8000v)')"
  done
  touch "$M/bench_tput.done"
fi

echo "=== Part 2: Isolated 256g fresh-seed confirmations (seed 20261128, 800v vs gen1356) ($(date +%T))"
for spec in \
  "base_csplit_256g:$BASE:+csplit=1" \
  "base_t2pt125_256g:$BASE:+t2pt=1.25" \
  "mix_t2pt125_256g:$MIX:+t2pt=1.25" \
  "combo_base_csplit_t2pt125_256g:$BASE:+csplit=1+t2pt=1.25" \
  "combo_mix_csplit_t2pt125_256g:$MIX:+csplit=1+t2pt=1.25"; do
  IFS=: read -r tag net extra <<< "$spec"
  [ -f "$M/$tag.done" ] && continue
  t0=$(date +%s)
  echo "--- match $tag ($extra) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1${extra}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 128 --threads 24 --seed 20261128 --opening-turns 2 --even-bid \
    --game-log "$M/$tag.jsonl" 2>&1 | tee "$M/$tag.log" | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch "$M/$tag.done"
  echo "  $tag elapsed: $(($(date +%s) - t0))s"
done
echo "done ($(date +%T))"
