#!/bin/bash
# 2026-11-21: Equal-wall-time deep verdict of CPU-optimized fast mutants (minions-engine.fmut2):
# fmut2_80_mc32_i64 runs 2.55x faster than p16fvmut50 (286 vs 112/10m) and fmut2_90_mc64_i64 2.80x
# (314/10m). Test 64k and 96k budgets (equal/near-equal wall time to 32k p16fvmut50) on seed 702
# against 32k p16 and 32k p16fvmut50 at 4k/16k/32k judge.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut2; A=scripts/minions/lattice537/policy/analysis
O=$P/verdict_fmut2_eqtime; mkdir -p $O

for spec in \
  "v_fmut2_80_mc32_64k:64000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32" \
  "v_fmut2_90_mc64_96k:96000:64:--frac-visits 2 --frac-temp 1 --mutant-p 0.9 --mutant-fast --mutant-cap 64"; do
  IFS=: read -r tag n1 infl extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 (n1=$n1 infl=$infl, $(date +%T))"
  RUNS=2 TAG=$tag BP=16 N1=$n1 INFL=$infl EXTRA="$extra" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done

python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut2_80_mc32_64k,fmut2_90_mc64_96k}/run2 || exit 1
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
