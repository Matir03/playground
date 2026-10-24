#!/bin/bash
# Quick tier-2 descents vs plain on gen 660 (user, 2026-10-15): $1 = name,
# $2 = quick's visits (plain: 800), $3 = lock slot. 64 pairs, both seats.
cd /home/matir/playground
source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537
NET=$D/nets/gen660
export CHUNK_PAIRS=4 YIELD_TO_EVALS=0 YIELD_TO_LEARNER=1 MATCH_LOCKS="gpu_match.lock.$3"
echo "== $1: quick n1 $2 vs plain n1 800 ($(date '+%m-%d %T'))"
python3 $D/chunked_match.py $D/quick_test/minions-engine steps-match \
  --a "pw=16/0.5:quick:vprior=100:$NET" --b "pw=16/0.5:vprior=100:$NET" \
  --pairs 64 --n1 $2 --n1-b 800 --threads 16 --seed 15015 2>&1 | grep -E "A score|^Error"
echo "== $1 done ($(date '+%m-%d %T'))"
