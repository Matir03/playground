#!/bin/bash
# 2026-11-21: Prior-guided fast mutants (minions-engine.fmut3, --mutant-guide-temp):
# Tests whether guiding fast_mutant_sink with cached tier-2 logp (zero extra tier-2 calls)
# closes the -0.015 equal-visit gap vs old p16fvmut50 while keeping fmut2's 2.5-2.8x speed.
# Arms (seed 702, judged at 4k/16k/32k vs 32k p16 and 32k p16fvmut50):
#   - v_fmut3_g05_50: 32k, fv2 + mut50 + mf + mgt=0.5 (equal-visit vs p16fvmut50)
#   - v_fmut3_g05_80mc: 32k, fv2 + mut80 + mf + mc32 + mgt=0.5 (fast equal-visit)
#   - v_fmut3_g10_80mc: 32k, fv2 + mut80 + mf + mc32 + mgt=1.0 (broader Plackett-Luce)
#   - v_fmut3_g05_80mc_64k: 64k, fv2 + mut80 + mf + mc32 + mgt=0.5, i64 (equal-time vs 32k p16fvmut50)
#   - v_fmut3_t2clean_g05_80mc: 32k, same with clean BN-intact gen1356_t2clean_mix priors!
# Queued cleanly behind t2pol_queue.sh and t2pol_clean_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut3; A=scripts/minions/lattice537/policy/analysis
O=$P/verdict_fmut3_guided; mkdir -p $O
while ps -eo args | awk '$1=="bash" && ($2=="scripts/minions/lattice537/policy/t2pol_queue.sh" || $2=="scripts/minions/lattice537/policy/t2pol_clean_queue.sh"){f=1} END{exit !f}'; do sleep 30; done

echo "=== fmut3 prior-guided fast-mutant seed-702 runs ($(date +%T))"
for spec in \
  "v_fmut3_g05_50:32000:16:$D/nets/gen1356:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 0.5" \
  "v_fmut3_g05_80mc:32000:64:$D/nets/gen1356:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32 --mutant-guide-temp 0.5" \
  "v_fmut3_g10_80mc:32000:64:$D/nets/gen1356:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32 --mutant-guide-temp 1.0" \
  "v_fmut3_g05_80mc_64k:64000:64:$D/nets/gen1356:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32 --mutant-guide-temp 0.5" \
  "v_fmut3_t2clean_g05_80mc:32000:64:$P/nets/gen1356_t2clean_mix:--frac-visits 2 --frac-temp 1 --mutant-p 0.8 --mutant-fast --mutant-cap 32 --mutant-guide-temp 0.5"; do
  IFS=: read -r tag n1 infl net extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 (n1=$n1 infl=$infl, $(date +%T))"
  RUNS=2 TAG=$tag N1=$n1 INFL=$infl NET=$net BP=16 EXTRA="$extra" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done

python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut3_g05_50,fmut3_g05_80mc,fmut3_g10_80mc,fmut3_g05_80mc_64k,fmut3_t2clean_g05_80mc}/run2 || exit 1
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
