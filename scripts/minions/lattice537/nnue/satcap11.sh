#!/bin/bash
# Widen on demand + slot-head walk (2026-11-02): wod cut widens/visit 2.5 -> ~1.0 and CPU per t1 visit ~2.9 -> ~1.1 ms
# (rows/s 3.6k -> ~9k, still CPU-bound). Next factor: NNUE evals per widening -- the slot walk (s5 delta head, slot
# values) needs ~21 evals/turn vs ~127. Throughput at in-flight 64 (11 games), then strength paired on seed 9601 vs
# m5e per-child without wod (rc_slot 0.328) and with wod (wod_s16).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.wod; R=$O/results.txt
PY=python/.venv/bin/python
while pgrep -x satcap10.sh > /dev/null; do sleep 30; done
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,wod=1,slot=$O/s5/slot.bin,slv=1"
cpu() { awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
name=wodslot64; log=$O/satcap11_$name.log
( while true; do $SMI --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $log.smi &
sp=$!
read b0 t0 <<< "$(cpu)"
LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=512 timeout 1500 $BIN steps-match --a "pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G" --b "pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G" \
  --n1 800 --pairs 32 --threads 11 --seed 9601 --lattice-inflight 64 --openings $D/openings_even256.bin --even-bid --game-log $log.jsonl > $log 2>&1
read b1 t1 <<< "$(cpu)"
kill $sp 2>/dev/null
util=$(awk -F', ' '{u+=$1; p+=$2; n++} END {if (n) printf "GPU %.0f%%, %.0f W", u/n, p/n}' $log.smi)
wpv=$(python3 -c "
import json
r=[t['search'] for l in open('$log.jsonl') for t in json.loads(l)['turns'] if 'widens' in (t.get('search') or {})]
S=lambda k: sum(x[k] for x in r)
print(f'widens/visit {S(\"widens\")/S(\"visits\"):.2f}, nnue evals/widen {S(\"nnue_evals\")/max(1,S(\"widens\")):.0f}, walk s/search {S(\"t_walk\")/len(r):.2f}, gpu s/search {S(\"t_gpu\")/len(r):.2f}, check s/search {S(\"t_check\")/len(r):.2f}, secs/search {S(\"secs\")/len(r):.2f}')")
echo "$(date +%H:%M) satcap11 $name (wod + slot s5 slv, in-flight 64, 11 games, 800 visits): $(grep '^runner:' $log | cut -c9-60) | $wpv | $util | CPU $(( 100 * (b1 - b0) / (t1 - t0 + 1) ))% | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
[ -f $O/wodslot_s16.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G" --b "$Q" --n1 2000 --n1-b 800 \
  --pairs 32 --threads 32 --seed 9601 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/wodslot_s16.jsonl > $O/wodslot_s16.log 2>&1 && touch $O/wodslot_s16.done; }
echo "$(date +%H:%M) satcap11 strength wod+slot (2000 vs prod 800, seed 9601): $(grep '^A score' $O/wodslot_s16.log || tail -1 $O/wodslot_s16.log) | paired vs per-child no-wod: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/wodslot_s16.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | vs per-child wod: $(python3 $S/nnue/paired.py $O/wod_s16.jsonl $O/wodslot_s16.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/wodslot_s16.jsonl | tr '\n' ' ')" >> $R
echo "$(date +%H:%M) satcap11 done" >> $R
