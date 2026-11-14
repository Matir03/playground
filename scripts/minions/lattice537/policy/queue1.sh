#!/bin/bash
# Queue (2026-11-14): joint-training arms, then a cq replication (energy-only cq arm, 64 pairs, new seed).
cd /home/matir/playground; D=data/models/minions/lattice537; O=$D/policy; S=scripts/minions/lattice537
bash $S/policy/energy_joint.sh > $O/energy_joint.log 2>&1
source scripts/ort-env.sh > /dev/null
echo "=== cq replication: energy prior vs gen 1356 uniform, 128 games, seed 141115 ($(date +%T))" >> $O/energy_ab.log
timeout 7200 python3 $S/chunked_match.py $D/bin/minions-engine.cycle steps-match \
  --a "pw=16/0.5:quickp:energy:t1x=bp=inf+rp=0.25+rl=2+take=1:$O/e_cq" --b "pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$D/nets/gen1356" \
  --pairs 64 --n1 800 --threads 24 --seed 141115 --opening-turns 2 --even-bid --game-log $O/m_cq2.jsonl 2>&1 | grep -E '^A score|rror' | sed "s/^/  cq rep: /" >> $O/energy_ab.log
echo "queue1 done ($(date +%T))" >> $O/energy_ab.log
