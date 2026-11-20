#!/bin/bash
# 2026-11-19 17:40: replication of the deep verdicts for the leading arms (first round, 16k judge: fv+mut50 0.653 >
# mut50 0.644 ~ wopt 0.643 > fv 0.638 > p16 0.634; wopt pw1 0.584): a second 32k run per arm (seed 702, run2) from the
# same pool, judged at 4k / 16k / 32k.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; O=$P/verdict_rep; mkdir -p $O; A=scripts/minions/lattice537/policy/analysis
for spec in "v_p16:16:" "v_p16wopt:16:--widen-option" "v_p16fv:16:--frac-visits 2 --frac-temp 1" "v_p16mut50:16:--mutant-p 0.5" \
            "v_p16fvmut50:16:--frac-visits 2 --frac-temp 1 --mutant-p 0.5"; do
  IFS=: read -r tag bp extra <<< "$spec"
  [ -f $P/repeat_deep_$tag/run2/DONE ] && continue
  echo "=== $tag run2 ($(date +%T))"
  RUNS=2 TAG=$tag BP=$bp EXTRA="$extra" PWC=16 RBIN=$P/minions-engine.mut bash scripts/minions/lattice537/policy/repeat_deep.sh > $P/repeat_deep_${tag}_run2.log 2>&1
done
python3 $A/verdict_pool.py $O $P/repeat_deep_v_{p16,p16wopt,p16fv,p16mut50,p16fvmut50}/run2 || exit 1
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh); export LATTICE_CUDA_GRAPH=1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$D/nets/gen1356" --positions $O/posts.bin \
    --first 0 --count 99999 --threads 6 --inflight 32 --checkpoints 4000,16000,32000 --out $O/posts.jsonl --refs $O/posts.refs.bin > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O
echo "done ($(date +%T))"
