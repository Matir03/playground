#!/bin/bash
# 2026-11-21: Follow-up on new champion deep searcher fmut3_g10_50_64k (0.678 @ 32k, 0.659 @ 16k, 1.13x faster than 32k p16fvmut50):
#   Part 1: Run1 of v_fmut3_g10_50_64k -> exact repeat_groups.py repeatability vs 32k p16 (31.3%/0.132) & p16fvmut50 (26.3%/0.142)
#   Part 2: Test mgt=1.5 at 64k (v_fmut3_g15_50_64k) + 96k scaling (v_fmut3_g10_50_96k, SECS=1900) + 4k/16k/32k judge vs p16fvmut50 & fmut3_g10_50_64k
#   Part 3: Clean BN-intact pure t1e energy distillation (pdistill/clean_t1e_only, --no-t2, 4 epochs on 11.6k groups)
# Queued cleanly behind t2clean_stage_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export MINIONS_N=7
D=data/models/minions/lattice537; P=$D/policy; B=$P/minions-engine.fmut3; A=scripts/minions/lattice537/policy/analysis
PY=python/.venv/bin/python
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/t2clean_stage_queue.sh"{f=1} END{exit !f}'; do sleep 20; done

echo "=== Part 1: Repeatability run1 of champion v_fmut3_g10_50_64k ($(date +%T))"
if [ ! -f $P/repeat_deep_v_fmut3_g10_50_64k/run1/DONE ]; then
  RUNS=1 TAG=v_fmut3_g10_50_64k N1=64000 INFL=64 NET=$D/nets/gen1356 BP=16 \
    EXTRA="--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.0" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_v_fmut3_g10_50_64k_run1.log 2>&1
fi
tail -n 10 $P/repeat_deep_v_fmut3_g10_50_64k_run1.log

echo "=== Part 2: mgt=1.5 @ 64k and mgt=1.0 @ 96k scaling ($(date +%T))"
for spec in \
  "v_fmut3_g15_50_64k:64000:1500:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.5" \
  "v_fmut3_g10_50_96k:96000:1900:--frac-visits 2 --frac-temp 1 --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.0"; do
  IFS=: read -r tag n1 secs extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 (n1=$n1 secs=$secs, $(date +%T))"
  RUNS=2 TAG=$tag N1=$n1 INFL=64 SECS=$secs NET=$D/nets/gen1356 BP=16 EXTRA="$extra" PWC=16 RBIN=$B \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done

O=$P/verdict_fmut3_champ; mkdir -p $O
python3 $A/verdict_pool.py $O \
  $P/repeat_deep_v_{p16,p16fvmut50,fmut3_g10_50_64k,fmut3_g15_50_64k,fmut3_g10_50_96k}/run2 || exit 1
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$D/nets/gen1356" \
    --positions $O/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $O/posts.jsonl --refs $O/posts.refs.bin \
    > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O

echo "=== Part 3: Clean BN-intact pure t1e energy distillation ($(date +%T))"
if [ ! -f $P/pdistill/clean_t1e_only/t2.pt ]; then
  $PY python/minions_policy_distill.py \
    --base $D/nets/gen1356 \
    --train $P/deept2/train/deep $P/deept2_fvmut50/train/deep \
    --hold $P/deept2/hold/deep $P/deept2_fvmut50/hold/deep \
    --no-t2 --min-group-visits 1000 --epochs 6 --evals 6 \
    --out $P/pdistill/clean_t1e_only > $P/pdistill/clean_t1e_only.log 2>&1
  grep "^eval " $P/pdistill/clean_t1e_only.log
fi
echo "done ($(date +%T))"
