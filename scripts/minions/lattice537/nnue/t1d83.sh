#!/bin/bash
# t1d83: distill an NNUE leaf value (complete turns, bucket 3) from gen1365's tier-1 value on real self-play sinks.
# 1. dump ~300 s of tier-1 sink values (24 games, si on; ~4-5M rows, ~1.2 GB); 2. n8train (l1 512 and 1024), holdout corr/MAE.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
rows=$O/rows_t1leaf.bin
if [ ! -s $rows ]; then
  rm -rf $SP/lg_d83
  T1_DUMP=$rows LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 900 $O/minions-engine.t1dump lattice-gen --out $SP/lg_d83 --onnx $G --secs 300 --start-turn-mean 10 --seed 777 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $O/t1d83_dump.log 2>&1
  rm -rf $SP/lg_d83
fi
echo "$(date +%H:%M) t1d83 dump: $(( $(stat -c %s $rows) / 262 )) rows" >> $R
for l1 in 512 1024; do
  out=$O/t1leaf_l$l1
  python/.venv/bin/python $S/nnue/n8train.py --rows $rows --out $out --l1 $l1 --epochs 8 > $O/t1d83_train_l$l1.log 2>&1
  echo "$(date +%H:%M) t1d83 train l1 $l1: $(grep -a 'holdout' $O/t1d83_train_l$l1.log | tail -1 | cut -c1-200)" >> $R
done
echo "$(date +%H:%M) t1d83 done" >> $R
