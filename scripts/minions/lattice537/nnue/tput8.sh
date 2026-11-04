#!/bin/bash
# Production throughput, morning binary (minions-engine.ceil) vs current (minions-engine.memo: attack-realizer stack
# buffers, greedy counting, Stats buffer pool, fast-realizer memo), qprp2 lattice-gen 180 s, ABBA x2 with 60 s gaps.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
for b in ceil memo memo ceil ceil memo memo ceil; do
  i=$((i + 1)); rm -rf $SP/lg_t8; log=$O/tput8_${i}_$b.log
  timeout 600 $O/minions-engine.$b lattice-gen --out $SP/lg_t8 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 --workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap \
    --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.5 --reuse-level 2 > $log 2>&1
  echo "$(date +%H:%M) tput8 run $i $b: $(grep 'self-play totals' $log | cut -c1-110)" >> $R
  rm -rf $SP/lg_t8
  sleep 60
done
python3 - $O <<'PY' >> $R
import sys,glob,re,collections
O=sys.argv[1]; v=collections.defaultdict(list)
for f in glob.glob(O+'/tput8_*_*.log'):
    b=f.rsplit('_',1)[1][:-4]
    m=re.search(r'self-play totals: \d+ expansions, (\d+) values',open(f).read())
    if m: v[b].append(int(m.group(1)))
a,c=v['ceil'],v['memo']
print(f"tput8 summary: ceil {a} mean {sum(a)/len(a):.0f}, memo {c} mean {sum(c)/len(c):.0f}, ratio {sum(c)/len(c)/(sum(a)/len(a)):.3f}")
PY
echo "$(date +%H:%M) tput8 done" >> $R
