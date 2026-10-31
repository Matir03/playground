#!/bin/bash
# Cheap-player design grid on the 60 deep positions (2026-10-31): each config's chosen turns vs production (gen1365 Q 800),
# valued by Q 3200. B's turns come from the first (baseline) run. Pauses the nnue8 data generator while it runs.
# Configs: name|cheap options|pw[|n1]; binary minions-engine.energy; <n8 file> "best" = the night best model
# Usage: tgrid.sh <tag> <n8 file> name|opts|pw ...
cd /home/matir/playground
TAG=$1; NN=$2; shift 2
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537/nnue; G=$D/nets/gen1365
BIN=$O/minions-engine.energy; R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
BASE=$O/tc_base.jsonl
while pgrep -x n8night2.sh > /dev/null || pgrep -x n8energy.sh > /dev/null; do sleep 30; done
[ "$NN" = best ] && NN=$O/$(grep "night best model" $R | tail -1 | awk "{print \$NF}")/n8.bin
echo "$(date +%H:%M) grid $TAG model $NN" >> $R
trap '$S/gen_pause.sh cont' EXIT
$S/gen_pause.sh stop
for cfg in "$@"; do
  IFS="|" read -r name opts pw n1 <<< "$cfg"; n1=${n1:-800}
  out=$O/tc_${TAG}_$name.jsonl
  [ -s $out ] && continue
  bf=""; [ -s $BASE ] && bf="--b-from $BASE"
  $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "pw=$pw:cheap=$opts@$NN:$G" --b "$Q" --reference "$Q" \
    --n1-a $n1 --n1-b 800 --n1-ref 3200 --threads 8 $bf > $out.tmp 2> $out.err && mv $out.tmp $out
  [ -s $BASE ] || cp $out $BASE
  echo "$(date +%H:%M) grid $TAG $name (pw=$pw cheap=$opts n1=$n1): $(python3 $S/tc.py $out)" >> $R
done
echo "$(date +%H:%M) grid $TAG done" >> $R
