#!/bin/bash
# Trunk-conditioned NNUE in play (2026-11-01): tier-1 dirs whose call returns gen1365's value but the trunk image the
# NNUE was trained with (export_joint.py): jx_g1356 (frozen gen1356 trunk, for m6te) and jx_m6tj3 / jx_m6tj1 (joint
# trunks). Turn-compare on lost_pos (seed-rule walk, 800 visits, as night5) for m6e (baseline; night5's file), m6te,
# m6tj3, m6tj1; then 32 pairs vs production 800 at 2000 visits for m6tj3 and m6te.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
while pgrep -x night6b.sh > /dev/null || pgrep -x night6.sh > /dev/null; do sleep 60; done
[ -f $O/m6tj1/trunk.pt ] && [ ! -f $O/jx_m6tj1/tier1.onnx ] && { CUDA_VISIBLE_DEVICES= $PY $S/nnue/export_joint.py $G $O/m6tj1/trunk.pt $O/jx_m6tj1 > /dev/null 2>&1;
  for f in $(ls $G); do [ -e $O/jx_m6tj1/$f ] || case $f in *.trt_cache) ;; *) cp -r $G/$f $O/jx_m6tj1/;; esac; done; }
for v in "m6e|$G|tc_n5_m6e" "m6te|$O/jx_g1356|tc_n6c_m6te" "m6tj3|$O/jx_m6tj3|tc_n6c_m6tj3" "m6tj1|$O/jx_m6tj1|tc_n6c_m6tj1"; do
  IFS='|' read -r name dir out <<< "$v"
  [ -f $O/$name/n8.bin ] && [ -f $dir/tier1.onnx ] || { echo "$(date +%H:%M) night6c tc $name: skipped (missing net or dir)" >> $R; continue; }
  f=$O/$out.jsonl
  [ -s $f ] || $BIN turn-compare --positions $O/lost_pos.bin --count 120 --a "pw=16/0.5:cheap=$W@$O/$name/n8.bin:$dir" --b "$Q" --reference "$Q" \
    --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_lost_m5e2000.jsonl > $f.tmp 2> $f.err && mv $f.tmp $f
  echo "$(date +%H:%M) night6c tc $name (tier-1 dir ${dir##*/}): $(python3 $S/nnue/tc.py $f 2>&1 | cut -c1-200)" >> $R
done
for v in "m6tj3|$O/jx_m6tj3|9961" "m6te|$O/jx_g1356|9971"; do
  IFS='|' read -r name dir seed <<< "$v"
  [ -f $O/g16_$name.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$W@$O/$name/n8.bin:$dir" --b "$Q" --n1 2000 --n1-b 800 \
    --pairs 32 --threads 32 --seed $seed --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g16_$name.jsonl \
    > $O/g16_$name.log 2>&1 && touch $O/g16_$name.done; }
  echo "$(date +%H:%M) night6c games $name (seed-rule walk, A 2000 vs B 800; m5e 0.328): $(grep '^A score' $O/g16_$name.log || tail -1 $O/g16_$name.log) | s/turn: $($PY $S/nnue/secs_per_visit.py $O/g16_$name.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) night6c done" >> $R
