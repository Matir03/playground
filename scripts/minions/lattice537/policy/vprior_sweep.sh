#!/bin/bash
# Does ANY sharp tier-1 prior help at 800 visits? (2026-11-14) Gen 1356 with the value prior (softmax of the
# children's static values / tau) at tau 0.02 / 0.05 / 0.15 vs the cycle's uniform prior (tau 100); 128 games each.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/vprior; mkdir -p $O; S=scripts/minions/lattice537
SP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:"
for tau in ${TAUS:-0.05 0.02 0.15}; do
  echo "=== vprior $tau vs uniform ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $D/bin/minions-engine.cycle steps-match --a "${SP}vprior=$tau:$D/nets/gen1356" --b "${SP}vprior=100:$D/nets/gen1356" \
    --pairs 64 --n1 800 --threads 24 --seed 141117 --opening-turns 2 --even-bid --game-log $O/m_$tau.jsonl 2>&1 | grep -E '^A score|rror' | sed "s/^/  tau $tau: /"
done
echo "done ($(date +%T))"
