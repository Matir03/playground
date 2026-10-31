#!/bin/bash
# nnue8 rows from self-play game positions (2026-10-31: m1 generalizes to unseen positions at corr 0.80 only; more
# distinct positions, fewer rows each): game_pool.bin (20k positions from vchain/chainexp games), 16 turns each, GPU.
# Then m2 (all rows, 3 epochs), parity, the 60-position turn comparison (pw 16 free, pw 128 GPU-valued).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; BIN=$O/minions-engine.tc; G=$D/nets/gen1365
[ -f $O/game_rows.done ] || { $BIN rw-value --positions $O/game_pool.bin --net $D/nets/gen1356 --first 0 --count 6000 --k 16 --secs 30 --threads 16 --ep trt \
  --guide-tau 0.03 --guide-c 1.0 --seed 51 --dump $O/rows_gpu_game.bin > /dev/null 2> $O/rows_gpu_game.err && touch $O/game_rows.done; }
n=$(( $(stat -c %s $O/rows_gpu_game.bin) / 262 * 262 )); truncate -s $n $O/rows_gpu_game.bin
python/.venv/bin/python scripts/minions/lattice537/nnue/n8train.py --rows $O/rows_cpu_deep.bin $O/rows_cpu_open.bin $O/rows_gpu_open.bin $O/rows_gpu_game.bin \
  --out $O/m2 --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 > $O/m2.log 2>&1
$BIN n8-check --net $O/m2/n8.bin --cases $O/m2/parity.jsonl >> $O/m2.log 2>&1
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "c16:pw=16/0.5:cheap" "g128:pw=128/0.5:cheapg"; do
  n=${v%%:*}; r=${v#*:}; pre=${r%:*}; ck=${r##*:}
  $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "$pre:$ck=0.05@$O/m2/n8.bin:$G" --b "$Q" --reference "$Q" \
    --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 > $O/tc_m2$n.jsonl 2> $O/tc_m2$n.err
  echo "$(date +%H:%M) m2 $n: $(python3 scripts/minions/lattice537/nnue/tc.py $O/tc_m2$n.jsonl)" >> $O/results.txt
done
echo "$(date +%H:%M) n8game done" >> $O/results.txt
