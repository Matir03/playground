#!/bin/bash
# --t2-take in a production-shaped self-play generation (cycle.sh's lattice-gen: GEN_FLAGS + qprp2 search flags,
# rooted frac 0.15, rooted phase 120 s; gen1365): turns, tier-2 records, unreached rooted nodes, anchors -- plain vs
# take (path_to now walks through taken nodes, 2026-10-30). 300 s self-play each.
cd /home/matir/playground
WATCH=vtakegen.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/take; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
GF="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48 --quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
gen() {  # gen <tag> <extra>
  rm -rf "${O:?}/gen_$1"; cp $D/openings.bin $O/gen_$1.pool.bin
  $BIN lattice-gen --out $O/gen_$1 --onnx $G --secs 300 --start-turn-mean 10 --seed 1371 --pool $O/gen_$1.pool.bin --n1 800 --n2 20 \
    --rooted-frac 0.15 --rooted-secs 120 --lview --value-prior-tau 100 $GF $2 > $O/gen_$1.log 2>&1
  echo "$(date +%H:%M) gen $1 exit $?: $(grep -E '^ *[0-9]+s: games' $O/gen_$1.log | tail -1 | grep -oE 'turns [0-9]+ |widening descents [0-9]+ \([0-9.]+% repeats\)' | tr '\n' ' ') | $(grep 'tier-2 phase' $O/gen_$1.log | grep searched | tail -1 | cut -c1-140) $(grep -iE 'panic' $O/gen_$1.log | head -1 | cut -c1-120)" >> $R
}
# 14:29 run 1: take panicked (path_to walked into the taken target sink and prepared it) -- fixed: rerun take only.
[ -n "$TAKE_ONLY" ] || gen plain ""; gen take "--t2-take"
echo "$(date +%H:%M) vtakegen done" >> $R
