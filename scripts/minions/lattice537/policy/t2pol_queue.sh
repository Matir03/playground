#!/bin/bash
# 2026-11-21: Does deep-tree policy sharpening improve Tier 2 in real play and deep search?
# Part 1: 128-game 800-visit matches (gen1356 values 100% frozen, ONLY t2 logit swapped) vs gen1356:
#   - t2pol_t10 (pdistill/visits logit, T=1.0)
#   - t2pol_t15 (pdistill/visits logit, softened T=1.5)
#   - t2pol_fvmut50_t10 (pdistill/fvmut50_visits logit, T=1.0)
# Part 2: Seed-702 32k deep verdicts testing:
#   - gen1356_epol_fvmut50 (distilled E as fv2 pi', values & t2 priors frozen)
#   - gen1356_t2pol_t10 (distilled t2 priors in 32k fv2+mut50 search)
#   judged at 4k/16k/32k against v_p16 and v_p16fvmut50.
# Queued cleanly behind fmut2_eqtime_queue.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; P=$D/policy; S=scripts/minions/lattice537; A=$S/policy/analysis
BIN=$P/minions-engine.fmut2; BASE=$D/nets/gen1356
while ps -eo args | awk '$1=="bash" && $2=="scripts/minions/lattice537/policy/fmut2_eqtime_queue.sh"{f=1} END{exit !f}'; do sleep 30; done

echo "=== Part 1: 128-game 800v matches of sharpened t2 priors vs gen1356 ($(date +%T))"
MO=$P/t2pol_match; mkdir -p $MO
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:"
run_match() { # name net_dir
  echo "--- match $1 vs gen1356 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "${SPEC}$2" --b "${SPEC}$BASE" \
    --n1 800 --pairs 64 --threads 24 --seed 20261121 --opening-turns 2 --even-bid \
    --game-log $MO/$1.jsonl 2>&1 | tee $MO/$1.log | grep -E '^A score|rror' | sed "s/^/  $1: /"
}
run_match t2pol_t10 $P/nets/gen1356_t2pol_t10
run_match t2pol_t15 $P/nets/gen1356_t2pol_t15
run_match t2pol_fvmut50_t10 $P/nets/gen1356_t2pol_fvmut50_t10

echo "=== Part 2: seed-702 32k deep verdicts for epol & t2pol ($(date +%T))"
VO=$P/verdict_t2pol; mkdir -p $VO
for spec in \
  "v_epol_fvmut50:$P/nets/gen1356_epol_fvmut50:--frac-visits 2 --frac-temp 1 --mutant-p 0.5" \
  "v_t2pol_fvmut50:$P/nets/gen1356_t2pol_t10:--frac-visits 2 --frac-temp 1 --mutant-p 0.5"; do
  IFS=: read -r tag net extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 ($(date +%T))"
  RUNS=2 TAG=$tag NET=$net BP=16 EXTRA="$extra" PWC=16 RBIN=$BIN \
    bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done
python3 $A/verdict_pool.py $VO \
  $P/repeat_deep_v_{p16,p16fvmut50,epol_fvmut50,t2pol_fvmut50}/run2 || exit 1
if [ ! -f $VO/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick \
    --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$BASE" \
    --positions $VO/posts.bin --first 0 --count 99999 --threads 6 --inflight 32 \
    --checkpoints 4000,16000,32000 --out $VO/posts.jsonl --refs $VO/posts.refs.bin \
    > $VO/posts.log 2>&1 && touch $VO/posts.done
fi
python3 $A/verdict_an.py $VO
echo "done ($(date +%T))"
