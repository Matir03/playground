#!/bin/bash
# 2026-11-21: Next research queue behind sel_confirm_queue.sh:
#   Part 1: 3 x 256g fresh-seed (20261129) 800v confirmations:
#     - mix_t2pt125_s3_256g (brings t2clean_mix + t2pt=1.25 to 640g total, SE=0.020)
#     - mix_t2pt135_256g (fine grid near t2pt=1.25 peak on t2clean_mix)
#     - base_csplit_s3_256g (brings base gen1356 + csplit=1 to 640g total, SE=0.020)
#   Part 2: Deep 64k verdict (verdict_sel_deep) on champion fmut3_g15_50_64k:
#     - v_fmut3_g15_csplit_64k (isolated --combat-split at 64k)
#     - v_fmut3_g15_mix_t2pt125_64k (t2clean_mix + --t2-puct-temp 1.25 at 64k)
#     - v_fmut3_g20_50_64k (mgt=2.0 scaling check at 64k)
#     judged at 4k/16k/32k vs p16, p16fvmut50, and fmut3_g15_50_64k.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7 PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537; A=$S/policy/analysis
BIN=$P/minions-engine.rsyn; BASE=$D/nets/gen1356; MIX=$P/nets/gen1356_t2clean_mix
BSPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$BASE"
M=$P/sel_confirm; mkdir -p $M

while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/rhead_ab_queue.sh" || $2=="scripts/minions/lattice537/policy/sel_confirm_queue.sh"){f=1} END{exit !f}'; do sleep 20; done

echo "=== Part 1: 3 x 256g fresh-seed (20261129) 800v confirmations ($(date +%T))"
for spec in \
  "mix_t2pt125_s3_256g:$MIX:+t2pt=1.25" \
  "mix_t2pt135_256g:$MIX:+t2pt=1.35" \
  "base_csplit_s3_256g:$BASE:+csplit=1"; do
  IFS=: read -r tag net extra <<< "$spec"
  [ -f "$M/$tag.done" ] && continue
  t0=$(date +%s)
  echo "--- match $tag ($extra) vs gen1356 ($(date +%T))"
  ASPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1${extra}:vprior=100:${net}"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$ASPEC" --b "$BSPEC" \
    --n1 800 --pairs 128 --threads 24 --seed 20261129 --opening-turns 2 --even-bid \
    --game-log "$M/$tag.jsonl" 2>&1 | tee "$M/$tag.log" | grep -E '^A score|rror' | sed "s/^/  $tag: /" && touch "$M/$tag.done"
  echo "  $tag elapsed: $(($(date +%s) - t0))s"
done

echo "=== Part 2: Deep 64k arms (csplit, mix+t2pt125, mgt=2.0) ($(date +%T))"
for spec in \
  "v_fmut3_g15_csplit_64k:$BASE:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.5 --combat-split" \
  "v_fmut3_g15_mix_t2pt125_64k:$MIX:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.5 --t2-puct-temp 1.25" \
  "v_fmut3_g20_50_64k:$BASE:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 2.0"; do
  IFS=: read -r tag net extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 (n1=64000 secs=1500, $(date +%T))"
  RUNS=2 TAG=$tag N1=64000 INFL=64 SECS=1500 NET=$net BP=16 EXTRA="$extra" PWC=16 RBIN=$BIN \
    bash $S/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done

O=$P/verdict_sel_deep; mkdir -p $O
python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut3_g15_50_64k,fmut3_g15_csplit_64k,fmut3_g15_mix_t2pt125_64k,fmut3_g20_50_64k}/run2 || exit 1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$BASE" \
    --positions $O/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $O/posts.jsonl --refs $O/posts.refs.bin \
    > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O
echo "done ($(date +%T))"
