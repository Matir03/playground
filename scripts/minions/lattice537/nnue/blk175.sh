#!/bin/bash
# blk175 (2026-11-09): how many in-flight visits are blocked behind ANOTHER visit's request at each batch (crowding, which a
# barrier-free pipeline cannot remove) vs requesting themselves? Serial single game 3200, in flight 16 / 64 / 128, and 64 + fdiv=4.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.blk2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for arm in 64 128; do
  inf=${arm%fdiv}; P="$base:vprior=100:$G"; [ $arm = 64fdiv ] && P="${base}+fdiv=4:vprior=100:$G"
  tag=blk175_$arm
  timeout 1200 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 --lattice-inflight $inf --lattice-inflight-b $inf \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  r=$(python3 - $O/$tag.jsonl <<'PY'
import json,sys
t={}; n=0
for l in open(sys.argv[1]):
    for x in json.loads(l)['turns']:
        s=x.get('search',{}).get('t1',{})
        if not s: continue
        n+=1
        for k in ('batch_vis','batch_reqs','eval_calls','eval_secs','advance_secs','lat_secs','adv_calls'):
            t[k]=t.get(k,0)+s.get(k,0)
        for i,w in enumerate(s.get('wait_by',[])): t[f'w{i}']=t.get(f'w{i}',0)+w
        for k in ():
            t[k]=t.get(k,0)+s.get(k,0)
c=t['eval_calls']
print(f"{n} searches | per batch: in flight {t['batch_vis']/c:.1f}, requesting {t['batch_reqs']/c:.1f}, blocked by others {(t['batch_vis']-t['batch_reqs'])/c:.1f} ({100*(1-t['batch_reqs']/t['batch_vis']):.0f}%) | per search: batches {c/n:.0f}, eval {t['eval_secs']/n:.3f} s, advance {t['advance_secs']/n:.3f} s, polls {t['adv_calls']/n:.0f} | waits/search: root-value {t.get('w0',0)/n:.0f} lattice-busy {t.get('w1',0)/n:.0f} option-value {t.get('w2',0)/n:.0f} short-of-turns {t.get('w3',0)/n:.0f} sel-full {t.get('w4',0)/n:.0f} first-turns {t.get('w5',0)/n:.0f}")
PY
)
  echo "$(date +%H:%M) blk175 in flight $arm: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $r" >> $R
done
