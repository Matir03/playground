#!/bin/bash
# size3 (2026-11-10): trunk grows while throughput holds (size1/2: 128x10 = 64x6 on expansions/s; tier 2 64x4+ costs ~15% -> 32x4):
# trunks 160x12 and 192x12 (tier 2 32x4, learner batch 512) vs the 128x10 control. Judge by expansions/s + values/s, not t1 records/s (records per turn vary by net). Results: cal/size3.txt.
# Each size: random init, bootstrapped 2 epochs on the 96x8 gens 1-7 data (same as gen 7), then measured at the baseline
# self-play config on both phases (cal1.sh's run(): self-play tier-1 records/s after the ramp, tier-2 nodes/s, peak RSS).
# Trunk sweep (tier 2 32x4): pos:64x6, pos:96x8, pos:128x10. Tier-2 sweep (trunk 64x6): 32x4, 64x4, 96x6.
# Two interleaved rounds. Results: cal/size1.txt.
cd /home/matir/playground
while pgrep -x size2.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null
D=data/models/minions/board10; C=$D/cal; mkdir -p $C $C/nets; R=$C/size3.txt
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
PY=python/.venv/bin/python; BIN=$D/bin/minions-engine
LF="${LEARN_FLAGS/--batch 1024/--batch 512}"
data=$(for g in 1 2 3 4 5 6 7; do echo -n " $D/data/gen$g"; done)
boot() {  # boot <tag> <t1 arch> <t2 arch>
  local o=$C/nets/$1
  [ -f $o/meta.json ] && return 0
  $PY python/minions_lattice_learner.py --export-only --t1-arch $2 --arch $3 $LF --out $o.0 > $o.0.log 2>&1 || { tail -3 $o.0.log; return 1; }
  $PY python/minions_lattice_learner.py --data $data --t1 $o.0/net.pt --t1-arch $2 --init $o.0/t2.pt --arch $3 --out $o.tmp --epochs 2 --lr 1e-3 --seed 7 \
    --t1-batch 512 $LF > $o.log 2>&1 || { tail -3 $o.log; return 1; }
  mv $o.tmp $o; rm -rf $o.0
  echo "$(date +%H:%M) boot $1 ($2 / $3): $(grep -E '^holdout after' $o.log | grep -oE '"(value|prior)": [0-9.]+' | tr '\n' ' ')" >> $R
}
if [ ! -f $C/pool.bin ]; then
  $BIN lattice-gen --out $C/refill --onnx $D/nets/gen7 --seed 77 --pool $C/pool.bin --refill-to 4096 $OPEN_FLAGS > $C/refill.log 2>&1
  rm -rf $C/refill; echo "$(date +%H:%M) pool: $(grep 'openings:' $C/refill.log | head -1)" >> $R
fi
run() {  # run <tag> <net> <records args> <gen flags>
  local tag=$1 net=$2 rec=$3 gf=$4
  rm -rf $C/out; cp $C/pool.bin $C/pool_run.bin
  echo 0 > $C/peak
  ( peak=0; while true; do r=$(ps -C minions-engine -o rss= | awk '{s+=$1} END {print int(s/1024)}'); [ "$r" -gt "$peak" ] && peak=$r && echo $peak > $C/peak; sleep 5; done ) & W=$!
  timeout 1800 $BIN lattice-gen --out $C/out --onnx $net --secs 0 --seed $RANDOM --pool $C/pool_run.bin --n1 800 --n2 20 \
    $rec --rooted-frac 1.0 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 --lview --value-prior-tau 100 $gf $SEARCH_FLAGS > $C/$tag.log 2>&1
  local st=$?; kill $W
  local sp=$(grep -E '^  [0-9]+s: games' $C/$tag.log | sed -E 's/^  ([0-9]+)s:.* t1 ([0-9]+) .*/\1 \2/' | awk '$1 >= 60 && !a {a=$1; b=$2} {c=$1; d=$2} END {if (c > a) printf "%.1f", (d - b) / (c - a); else print "na"}')
  local t2=$(grep -E 'tier-2 phase [0-9]+s:' $C/$tag.log | tail -1 | sed -E 's/.*searched \(([0-9.]+)\/s\).*/\1/')
  echo "$(date +%H:%M) $tag: self-play t1 $sp/s, tier-2 $t2 nodes/s, peak RSS $(cat $C/peak) MB, status $st" >> $R
}
base="--workers 16 --games 12 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
REC="--target-t1 2000 --rooted-per-t1 1"
SIZES="t160x12_s32x4:pos:160x12:32x4 t192x12_s32x4:pos:192x12:32x4 t128x10_s32x4:pos:128x10:32x4"
for s in $SIZES; do IFS=: read tag p a t2 <<< "$s"; boot $tag $p:$a $t2 || echo "$(date +%H:%M) boot $tag FAILED" >> $R; done
for rep in 1 2; do
  for s in $SIZES; do IFS=: read tag p a t2 <<< "$s"; [ -f $C/nets/$tag/meta.json ] && run s3_${tag}_r$rep $C/nets/$tag "$REC" "$base"; done
done
echo "$(date +%H:%M) size3 done" >> $R
