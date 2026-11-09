#!/bin/bash
# pp170 (2026-11-09): where a single game's time goes now that clocks are locked, and does async ping-pong (two half-batches, CPU
# advances one while the GPU runs the other) cut s/search? Serial single game, 3200 visits, 64 in flight, sync vs t1x async=1.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.pp
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_EVICT=1
for arm in sync async sync2 async2; do
  case $arm in sync*) P="$base:vprior=100:$G";; *) P="${base}+async=1:vprior=100:$G";; esac
  tag=pp170_$arm
  timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 --lattice-inflight 64 --lattice-inflight-b 64 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  sum=$(python3 - $O/$tag.jsonl <<'PY'
import json,sys
tot={}; n=0
for l in open(sys.argv[1]):
    for t in json.loads(l)['turns']:
        s=t.get('search',{}).get('t1',{})
        if not s: continue
        n+=1
        for k,v in s.items():
            if isinstance(v,(int,float)): tot[k]=tot.get(k,0)+v
        pt=s.get('prof_totals')
ks=['eval_secs','advance_secs','lat_secs','lat_root_secs','feed_secs','prep_secs','eval_calls','expand_rows','adv_calls']
print(f"{n} searches |", ' '.join(f"{k} {tot.get(k,0)/n:.3f}" for k in ks), '| prof/search', [round(x/n,3) for x in pt])
PY
)
  echo "$(date +%H:%M) pp170 $arm: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $(grep -a -c -i panick $O/$tag.log) panics | $sum" >> $R
done
