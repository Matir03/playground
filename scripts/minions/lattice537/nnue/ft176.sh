#!/bin/bash
# ft176 (2026-11-09): UI fixed time (10 s a move), clocks locked, current build: visits per move at 32 / 64 / 128 in flight and the
# ramp (512 + ifr=50). Serial single games (1 pair each, same seed); t1diag.py reports nodes (visits) per search.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.blk2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for arm in 64 32 128 ramp; do
  if [ $arm = ramp ]; then P="secs=10:${base}+ifr=50:vprior=100:$G"; inf=512; else P="secs=10:$base:vprior=100:$G"; inf=$arm; fi
  tag=ft176_$arm
  timeout 3600 $BIN steps-match --a "$P" --b "$P" --n1 100000 --n1-b 100000 --pairs 1 --threads 1 --seed 4801 --lattice-inflight $inf --lattice-inflight-b $inf \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  v=$(python3 - $O/$tag.jsonl <<'PY'
import json,sys
vs=[]
for l in open(sys.argv[1]):
    for x in json.loads(l)['turns']:
        s=x.get('search',{})
        v=s.get('visits') or s.get('t1',{}).get('visits')
        if v: vs.append(v)
vs.sort()
print(f"{len(vs)} moves, visits/move mean {sum(vs)/max(len(vs),1):.0f} median {vs[len(vs)//2] if vs else 0}")
PY
)
  echo "$(date +%H:%M) ft176 10 s/move in flight $arm: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $v | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
