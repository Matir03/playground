#!/bin/bash
# Overnight 2026-11-02: data keeps improving the NNUE fit (m7e on 4 files: holdout corr 0.940 vs m6e 0.931) though
# play was level with m6e (-0.008 +- 0.077). (1) rows_energy5: prior-guided walk on 6000 positions of game_pool3
# (39k distinct positions from this session's match logs, disjoint from game_pool2 and lost_pos), same settings as
# energy4. (2) m8e: m7e's recipe on all 5 files. (3) Evals at TWO seeds to beat the 64-game noise: m8e at 9601
# (paired vs m5e/m6e/m7e) and 10011 (paired vs m5e sc_10011), m7e at 10011.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
[ -f $O/energy5_rows.done ] || { RW_GUIDE_PRIOR=1 $O/minions-engine.energy rw-value --positions $O/game_pool3.bin --net $D/nets/gen1356 --first 0 --count 6000 \
  --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 151 --dump $O/rows_energy5.bin > /dev/null 2> $O/rows_energy5.err && touch $O/energy5_rows.done; }
n=$(( $(stat -c %s $O/rows_energy5.bin) / 262 * 262 )); truncate -s $n $O/rows_energy5.bin
echo "$(date +%H:%M) night15 energy5 rows: $((n / 262)) rows, $(grep -c 'turns in' $O/rows_energy5.err) positions" >> $R
E="$O/rows_energy.bin $O/rows_energy2.bin $O/rows_energy3.bin $O/rows_energy4.bin $O/rows_energy5.bin"
[ -f $O/m8e/n8.bin ] || $PY $S/nnue/n8train.py --rows $E --out $O/m8e --l1 1024 --epochs 3 --batch 8192 --lr 2e-3 --threads 8 --split-pos --energy 1.0 --window 16 --window-mix 4 > $O/m8e.log 2>&1
echo "$(date +%H:%M) night15 train m8e (5 energy files): $(grep '^step' $O/m8e.log | tail -1 | cut -d'|' -f2-6)" >> $R
game() { # tag net seed
  [ -f $O/$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$2:$G" \
    --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $3 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done; }
}
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*'; }
if [ -f $O/m8e/n8.bin ]; then
  game g21_m8e $O/m8e/n8.bin 9601
  echo "$(date +%H:%M) night15 games m8e (seed 9601): $(grep '^A score' $O/g21_m8e.log || tail -1 $O/g21_m8e.log) | paired vs m5e $(pd rc_slot g21_m8e) | vs m6e $(pd g13_m6e g21_m8e) | vs m7e $(pd g20_m7e g21_m8e)" >> $R
  game g21_m8e_s2 $O/m8e/n8.bin 10011
  echo "$(date +%H:%M) night15 games m8e (seed 10011): $(grep '^A score' $O/g21_m8e_s2.log || tail -1 $O/g21_m8e_s2.log) | paired vs m5e $(pd sc_10011 g21_m8e_s2)" >> $R
fi
game g20_m7e_s2 $O/m7e/n8.bin 10011
echo "$(date +%H:%M) night15 games m7e (seed 10011): $(grep '^A score' $O/g20_m7e_s2.log || tail -1 $O/g20_m7e_s2.log) | paired vs m5e $(pd sc_10011 g20_m7e_s2)$( [ -f $O/g21_m8e_s2.jsonl ] && echo " | m8e vs m7e $(pd g20_m7e_s2 g21_m8e_s2)")" >> $R
echo "$(date +%H:%M) night15 done" >> $R
