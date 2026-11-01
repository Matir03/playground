#!/bin/bash
# Overnight queue part 3 (2026-11-01 00:20), after night4.sh: slot data part 3 (positions 9500-13500), then 12 matches. All vs gen1365 production 800, 32 pairs, m5e, seed-rule
# walk (wq, lz) unless noted: visit scaling 4000/6000 (does the old tier 1 + seed rule gain with visits?), widening
# along the tree (pw 8/1.0 linear, 16/0.75, 48/0.5), m6e in the same config, et sh50k4 at 3000, pool k2 at 4000.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
while pgrep -x night4.sh > /dev/null; do sleep 60; done
[ -f $O/slot3_rows.done ] || { RW_GUIDE_PRIOR=1 RW_EXP_DUMP=$O/rows_slot3.exp $BIN rw-value --positions $O/game_pool2.bin --net $D/nets/gen1356 \
  --first 9500 --count 4000 --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 131 --dump $O/rows_slot3.bin \
  > /dev/null 2> $O/rows_slot3.err && touch $O/slot3_rows.done; }
echo "$(date +%H:%M) night5 slot3 rows: $(( $(stat -c %s $O/rows_slot3.bin) / 262 )) rows" >> $R
for v in "eq2600a|16/0.5|$W@$O/m5e|2600" "eq2600b|16/0.5|$W@$O/m5e|2600" "pw8|8/0.5|$W@$O/m5e|2000" "pw24|24/0.5|$W@$O/m5e|2000" \
         "pw32|32/0.5|$W@$O/m5e|2000" "rp75|16/0.5|$W,rp=0.75@$O/m5e|2000" "tau05|16/0.5|0.5,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e|2000" \
         "tau2|16/0.5|2.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$O/m5e|2000" "nofpu|16/0.5|1.0,lite=2,ws=1,wq=1,lz=1@$O/m5e|2000" \
         "fb2walk|16/0.5|1.0,lite=2,fpu=0,ws=1,fb=2@$O/m5e|2600" "lin4|4/1.0|$W@$O/m5e|2000" "lin16|16/1.0|$W@$O/m5e|2000"; do
  IFS='|' read -r name pw opts n1 <<< "$v"
  [ -f $O/g14_$name.done ] && continue
  python3 $S/chunked_match.py $BIN steps-match --a "pw=$pw:cheap=${opts}/n8.bin:$G" --b "$Q" --n1 $n1 --n1-b 800 --pairs 32 --threads 32 \
    --seed $((11000 + ${#name} * 97 + n1)) --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g14_$name.jsonl \
    > $O/g14_$name.log 2>&1 && touch $O/g14_$name.done
  echo "$(date +%H:%M) night5 $name (pw $pw, $opts, A $n1 vs B 800): $(grep '^A score' $O/g14_$name.log || tail -1 $O/g14_$name.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g14_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night5 done" >> $R
