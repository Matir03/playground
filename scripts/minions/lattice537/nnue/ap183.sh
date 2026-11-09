#!/bin/bash
# ap183 (2026-11-09): continuous batching PAIRED within one game (LATTICE_CB_ALT=1: searches on,on,off,off,... so each
# player alternates; cb177's arms played different games and per-position cost swamped the effect). Single serial game
# 3200, clocks locked, 3 pairs; in flight 64 and 128, chunks of 16 and 8.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.ap2
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 LATTICE_CB_ALT=1
for arm in 64cb16ap8 128cb16ap8 128cb32ap16; do
  inf=${arm%%cb*}; x=${arm#*cb}; P="${base}+cb=${x%%ap*}+ap=${x#*ap}:vprior=100:$G"
  tag=ap183_$arm
  timeout 2400 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 3 --threads 1 --seed 4811 --lattice-inflight $inf --lattice-inflight-b $inf \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  r=$(python3 - $O/$tag.jsonl <<'PY'
import json,sys
A={0:{},1:{}}; pairs=[]
for l in open(sys.argv[1]):
    seq=[]
    for x in json.loads(l)['turns']:
        s=x.get('search',{}); s1=s.get('t1',{})
        if not s1: continue
        a=1 if s1.get('cb_used',0) else 0
        t=A[a]; t['n']=t.get('n',0)+1; t['secs']=t.get('secs',0)+s.get('secs',0)
        for k in ('eval_secs','advance_secs','eval_calls','expand_rows','value_rows'):
            t[k]=t.get(k,0)+s1.get(k,0)
        seq.append((a,s.get('secs',0)))
    # pair each search with the same arm-flipped search two plies away (same player, neighbouring position)
    for i in range(len(seq)-2):
        if seq[i][0]!=seq[i+2][0] and seq[i][1]>0 and seq[i+2][1]>0:
            on,off=(seq[i][1],seq[i+2][1]) if seq[i][0]==1 else (seq[i+2][1],seq[i][1])
            pairs.append(on/off)
import math
out=[]
for a,name in ((0,'plain'),(1,'cb')):
    t=A[a]; n=max(t.get('n',0),1); c=max(t.get('eval_calls',0),1)
    out.append(f"{name} {t.get('n',0)} searches {t.get('secs',0)/n:.2f} s (blocked {t.get('eval_secs',0)/n:.3f}, advance {t.get('advance_secs',0)/n:.3f}, rows/call {(t.get('expand_rows',0)+t.get('value_rows',0))/c:.1f})")
lg=[math.log(r) for r in pairs]; m=sum(lg)/max(len(lg),1); sd=(sum((x-m)**2 for x in lg)/max(len(lg)-1,1))**.5
print(' | '.join(out)+f" | paired cb/plain time {math.exp(m):.3f} (x/÷ {math.exp(sd/max(len(lg),1)**.5):.3f}, {len(lg)} pairs)")
PY
)
  echo "$(date +%H:%M) ap183 $arm: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $r | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
