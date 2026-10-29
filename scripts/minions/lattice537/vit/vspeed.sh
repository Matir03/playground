#!/bin/bash
# T vs R self-play throughput, done right (2026-10-29: the first test gave T 0 turns in 150 s -- TensorRT building
# T's CUDA-graph engines inside the window). Caches are warm now; a 60 s warm-up of each first, then ABBA 180 s
# windows (benchmarking is thermally confounded: ABBA, never sequential).
cd /home/matir/playground
while pgrep -x vkthb.sh > /dev/null; do sleep 30; done
WATCH=vspeed.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/vit; BIN=$O/minions-engine; R=$O/results.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf"
speed() {  # speed <tag> <net> <secs>
  rm -rf "${O:?}/speed_$1"; cp $D/openings.bin $O/speed_$1.pool.bin
  $BIN lattice-gen --out $O/speed_$1 --onnx $2 --secs $3 --start-turn-mean 10 --seed 4711 --pool $O/speed_$1.pool.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS > $O/speed_$1.log 2>&1
  log "speed $1 ($3 s): $(grep -E '^ *[0-9]+s: games' $O/speed_$1.log | tail -1 | cut -c1-200)"
  rm -rf "${O:?}/speed_$1"
}
# Tc: T re-exported with constant shapes and RoPE as a matmul (tier-1 graph 2090 -> 1224 nodes, outputs identical);
# its engines are new, so a long warm-up builds them first. Order T R Tc Tc R T.
speed Twarm $O/T 60; speed Rwarm $O/R 60; speed Tcwarm $O/Tc 300
speed T1c $O/T 180; speed R1c $O/R 180; speed Tc1 $O/Tc 180; speed Tc2 $O/Tc 180; speed R2c $O/R 180; speed T2c $O/T 180
log "vspeed done"
