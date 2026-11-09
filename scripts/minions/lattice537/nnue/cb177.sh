#!/bin/bash
# cb177 (2026-11-09): continuous batching (t1x cb=R: chunks of R requests submitted as a pass makes them, several batches queued,
# fed when back, block only when nothing can move) vs one batch per round. Single serial game 3200, clocks locked, 2 pairs.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.cb
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1 LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1
for arm in 64 64cb16 64cb32 128cb32; do
  inf=${arm%%cb*}; P="$base:vprior=100:$G"
  case $arm in *cb*) P="${base}+cb=${arm##*cb}:vprior=100:$G";; esac
  tag=cb177_$arm
  nvidia-smi.exe --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits -lms 500 > $O/$tag.gpu 2>/dev/null & GP=$!
  timeout 1800 $BIN steps-match --a "$P" --b "$P" --n1 3200 --n1-b 3200 --pairs 2 --threads 1 --seed 4801 --lattice-inflight $inf --lattice-inflight-b $inf \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1
  kill $GP 2>/dev/null; wait $GP 2>/dev/null
  r=$(python3 - $O/$tag.jsonl $O/$tag.gpu <<'PY'
import json,sys
t={}; n=0; secs=0
for l in open(sys.argv[1]):
    for x in json.loads(l)['turns']:
        s=x.get('search',{}); s1=s.get('t1',{})
        if not s1: continue
        n+=1; secs+=x.get('secs',0) or s.get('secs',0)
        for k in ('batch_vis','batch_reqs','eval_calls','eval_secs','advance_secs','expand_rows','value_rows'):
            t[k]=t.get(k,0)+s1.get(k,0)
g=[float(l.split(',')[0]) for l in open(sys.argv[2]) if l.strip() and l.split(',')[0].strip().replace('.','').isdigit()]
c=t['eval_calls']
print(f"{n} searches, {secs/max(n,1):.2f} s/search | blocked on GPU {t['eval_secs']/n:.3f} s, advance {t['advance_secs']/n:.3f} s | calls {c/n:.0f}, rows/call {(t['expand_rows']+t['value_rows'])/c:.1f}, requesting/batch {t['batch_reqs']/c:.1f} | GPU util {sum(g)/max(len(g),1):.0f}%")
PY
)
  echo "$(date +%H:%M) cb177 $arm: $(grep '^A score' $O/$tag.log | grep -o 'in [0-9]*s') | $r | $(grep -a -c -i panick $O/$tag.log) panics" >> $R
done
