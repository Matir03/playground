#!/bin/bash
# 2026-11-21: Prior-guided fast-mutant sweet spot (after verdict_fmut3_guided):
# verdict_fmut3_guided showed:
#   - fmut3_g05_50 (mut=0.5, mgt=0.5, 32k) hit 0.672 vs p16fvmut50 0.677 (-0.005 +- 0.008, 51% win rate!) at 1.91x speed.
#   - mut=0.8 + mc=32 + mgt=0.5 (4.1x speed) was too narrow/greedy (64k gave +0.000), while mgt=1.0 gained +0.007 (0.665).
# Tests the sweet spot: keeping >=35-50% global tier-2 descents + mgt=0.5/1.0 + i64 at 32k and equal-time 64k!
# Queued cleanly behind t2clean_eval_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut3; A=scripts/minions/lattice537/policy/analysis
O=$P/verdict_fmut3_sweetspot; mkdir -p $O
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/t2clean_eval_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== fmut3 sweet-spot seed-702 runs ($(date +%T))"
for spec in \
  "v_fmut3_g10_50:32000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.0" \
  "v_fmut3_g05_50_64k:64000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 0.5" \
  "v_fmut3_g10_50_64k:64000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.0" \
  "v_fmut3_g10_65mc16_64k:64000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.65 --mutant-fast --mutant-cap 16 --mutant-guide-temp 1.0"; do
  IFS=: read -r tag n1 infl extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 (n1=$n1 infl=$infl, $(date +%T))"
  RUNS=2 TAG=$tag N1=$n1 INFL=$infl NET=$D/nets/gen1356 BP=16 EXTRA="$extra" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done

python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut3_g05_50,fmut3_g10_50,fmut3_g05_50_64k,fmut3_g10_50_64k,fmut3_g10_65mc16_64k}/run2 || exit 1
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$D/nets/gen1356" \
    --positions $O/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $O/posts.jsonl --refs $O/posts.refs.bin \
    > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O
echo "done ($(date +%T))"
