#!/bin/bash
# 2026-11-21: Isolated Item 4b test (--t2-r-synergy / t1x t2rs=W):
# 1. Trains ONLY t2.ehead on deep t2b inner nodes (stage-balanced F/M/S) to predict
#    R(u) = log(node_visits / root_visits), with trunk and all other t2 weights
#    (inp, blocks, kid, vconv, vfc) 100% FROZEN; exports single-tower tier2.onnx.
# 2. Runs isolated 128g 800v A/B matches testing t2rs = 0.25, 0.50, 1.00 vs baseline gen1356 (t2rs=0).
# Queued cleanly behind csplit_ab_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
PY=python/.venv/bin/python
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537
BIN=$P/minions-engine.rsyn; BASE=$D/nets/gen1356; RNET=$P/nets/gen1356_rhead
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/rhead_match; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/fmut3_champ_queue.sh" || $2=="scripts/minions/lattice537/policy/t2clean_entropy_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pt_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pc_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/t2vo_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/csplit_ab_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== Part 1: Train frozen-trunk R-head (t2.ehead only) on t2b inner nodes ($(date +%T))"
if [ ! -f "$RNET/tier2.onnx" ]; then
  $PY python/minions_train_rhead.py \
    --base "$BASE" \
    --train "$P/deept2/train/deep" "$P/deept2_fvmut50/train/deep" \
    --hold "$P/deept2/hold/deep" \
    --out "$RNET" \
    --steps 1500 --batch 1024 --lr 2e-3 --eval-every 250 \
    2>&1 | tee "$M/train_rhead.log" || exit 1
fi
[ -f "$RNET/tier2.onnx" ] || { echo "ERROR: missing $RNET/tier2.onnx"; exit 1; }

echo "=== Part 2: Isolated Item 4b A/B: R-synergy t2rs (128g 800v vs gen1356 @ t2rs=0) ($(date +%T))"
for w in 0.25 0.5 1.0; do
  tag="rhead_t2rs${w//./}"
  [ -f "$M/$tag.done" ] && continue
  echo "--- match $tag (t2rs=$w) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+t2rs=${w}:vprior=100:${RNET}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 64 --threads 24 --seed 20261127 --opening-turns 2 --even-bid \
    --game-log "$M/$tag.jsonl" 2>&1 | tee "$M/$tag.log" | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch "$M/$tag.done"
done
echo "done ($(date +%T))"
