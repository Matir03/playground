#!/bin/bash
# tput72 (after tput71: B sessions 2 ~+4%, C inflight 24 ~+7%; calls ~2.4-3 ms at 94-160 rows = 17-26 us/row vs 4-10 on the curve):
# combine and go further: C = s3/if24, D = s2/if24, E = s1/if24, F = s2/if32. Mirrored C D E F F E D C, 180 s each.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
i=0
while pgrep -x tput71.sh > /dev/null; do sleep 20; done
for c in C D E F F E D C; do
  case $c in C) ses=3; inf=24;; D) ses=2; inf=24;; E) ses=1; inf=24;; F) ses=2; inf=32;; esac
  i=$((i + 1)); rm -rf $SP/lg_t71; log=$O/tput72_${i}_$c.log
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 600 $O/minions-engine.si lattice-gen --out $SP/lg_t71 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games 24 --inflight $inf --ramp-secs 60 \
    --random-handicap --lattice-sessions $ses --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 150; mem=$(free -g | awk '/Mem/ {print $3"G used "$7"G avail"}'); wait $pid
  echo "$(date +%H:%M) tput72 run $i $c (sessions $ses inflight $inf, si on): $(grep -a 'new-turn descents' $log | grep -o 'new-turn descents: [0-9]*') | mem at 150 s $mem | $(grep -a 'lattice runner' $log | tail -1 | grep -o '[0-9]* calls/s, [0-9]* rows/call, [0-9.]* ms/call') | $(grep -a -c -i panick $log) panics" >> $R
  rm -rf $SP/lg_t71
  sleep 30
done
echo "$(date +%H:%M) tput72 done" >> $R
