#!/bin/bash
# Overnight queue (2026-11-01 00:00): (1) more slot-head data: rw-value with RW_EXP_DUMP on game_pool2 positions
# 5500-9500 (prior-guided, gen1356); (2) games: seed-rule walk + deep starts (wq, lz, rp=0.5) at 2000 visits vs
# gen1365 production 800 (seed-rule walk alone 0.328); (3) the same at equal time (A 2600).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
[ -f $O/slot2_rows.done ] || { RW_GUIDE_PRIOR=1 RW_EXP_DUMP=$O/rows_slot2.exp $BIN rw-value --positions $O/game_pool2.bin --net $D/nets/gen1356 \
  --first 5500 --count 4000 --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 121 --dump $O/rows_slot2.bin \
  > /dev/null 2> $O/rows_slot2.err && touch $O/slot2_rows.done; }
echo "$(date +%H:%M) night3 slot2 rows: $(( $(stat -c %s $O/rows_slot2.bin) / 262 )) rows" >> $R
for v in "rp2000|2000|9911" "rp2600|2600|9921"; do
  IFS='|' read -r name n1 seed <<< "$v"
  [ -f $O/g12_$name.done ] && continue
  python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,rp=0.5@$O/m5e/n8.bin:$G" --b "$Q" \
    --n1 $n1 --n1-b 800 --pairs 32 --threads 32 --seed $seed --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/g12_$name.jsonl > $O/g12_$name.log 2>&1 && touch $O/g12_$name.done
  echo "$(date +%H:%M) night3 games $name (wq lz rp0.5, A $n1 vs B 800): $(grep '^A score' $O/g12_$name.log || tail -1 $O/g12_$name.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g12_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night3 done" >> $R
