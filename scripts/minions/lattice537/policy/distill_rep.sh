#!/bin/bash
# Replicate the visits-distilled energy prior vs gen 1356 uniform (2026-11-15: 0.531 +- 0.044 over 128 at seed 141119)
# at two more seeds (256 games), same settings as deep_distill.sh.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/distill; S=scripts/minions/lattice537; BASE=$D/nets/gen1356
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' $S/start_cycle.sh)
SP="pw=16/0.5:quickp:"; T1X="t1x=bp=inf+rp=0.25+rl=2+take=1:"
for seed in 241119 341119; do
  echo "=== match visits energy prior vs gen 1356 uniform, seed $seed ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $D/bin/minions-engine.cycle steps-match --a "${SP}energy:${T1X}$O/e_visits" --b "${SP}${T1X}vprior=100:$BASE" \
    --pairs 64 --n1 800 --threads 24 --seed $seed --opening-turns 2 --even-bid --game-log $O/m_visits_s$seed.jsonl 2>&1 | grep -E '^A score|rror' | sed "s/^/  visits s$seed: /"
done
echo "done ($(date +%T))"
