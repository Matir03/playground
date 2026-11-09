#!/bin/bash
# pr173 (2026-11-09): how much prepare time goes to nodes never visited again (quick-chain intermediates)? (a) single game 3200/64
# (UI), (b) production self-play 800 x 24 games, 300 s; PREP_BY = prepare ns and counts by fate at lattice drop.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt; BIN=$O/minions-engine.prep
base="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95"
export LATTICE_EVICT=1
LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 STEPS_PAIR_SERIAL=1 timeout 1200 $BIN steps-match --a "$base:vprior=100:$G" \
  --b "$base:vprior=100:$G" --n1 3200 --n1-b 3200 --pairs 1 --threads 1 --seed 4801 --lattice-inflight 64 --lattice-inflight-b 64 \
  --openings $D/openings_even256.bin --even-bid --game-log $O/pr173_ui.jsonl > $O/pr173_ui.log 2>&1
by=$(python3 -c "
import json,sys
pb=None
for l in open(sys.argv[1]):
    for t in json.loads(l)['turns']:
        s=t.get('search',{}).get('t1',{})
        if s.get('prep_by'): pb=s['prep_by']
ns=pb[:4]; c=pb[4:]; tot=sum(ns)
names=['never visited','visited unexpanded','expanded','dead']
print(' | '.join(f'{n}: {x/1e9:.2f} s ({100*x/tot:.0f}%), {int(k)} nodes, {x/max(k,1)/1e3:.0f} us each' for n,x,k in zip(names,ns,c)))
" $O/pr173_ui.jsonl)
echo "$(date +%H:%M) pr173 UI single game 3200/64 prepare by fate: $by" >> $R
SP=$O/tmp_p173; rm -rf $SP
LATGEN_MEM=1 LATTICE_SINK_TRUNKS=0 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 \
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $BIN lattice-gen --out $SP --onnx $G --secs 300 --start-turn-mean 10 --seed 4242 \
  --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap \
  --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain \
  --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16 > $O/pr173_sp.log 2>&1
rm -rf $SP
echo "$(date +%H:%M) pr173 self-play: $(grep -a 'prepare by fate' $O/pr173_sp.log | tail -1 | sed 's/^ *//') | $(grep -a 'thread time' $O/pr173_sp.log | tail -1 | sed 's/^ *//')" >> $R
