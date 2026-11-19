#!/bin/bash
# Deep verdicts on the verdict_queue arms' own choices (2026-11-19): common positions, distinct differing picks judged
# by the production search (bp=inf, quickp, vprior 100, gen 1356) at 4k and 16k visits.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; P=$D/policy; O=$P/verdict; mkdir -p $O; A=scripts/minions/lattice537/policy/analysis
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
export LATTICE_CUDA_GRAPH=1
python3 $A/verdict_pool.py $O $P/repeat_deep_v_*/run1 || exit 1
if [ ! -f $O/posts.done ]; then
  $D/bin/minions-engine.cycle lattice-pick --spec "pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:$D/nets/gen1356" --positions $O/posts.bin --first 0 --count 99999 \
    --threads 6 --inflight 32 --checkpoints 4000,16000 --out $O/posts.jsonl --refs $O/posts.refs.bin > $O/posts.log 2>&1 && touch $O/posts.done
fi
python3 $A/verdict_an.py $O
