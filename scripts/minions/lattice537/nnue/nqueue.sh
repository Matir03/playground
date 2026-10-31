#!/bin/bash
# GPU queue (2026-10-30, replaces vnight.sh after its take chain): CPU-NNUE tier-2 play tests, then the qptake/qp chains.
# NNUE matches at equal visits (n1 800, qprp2 search), 32 pairs each (prior from values, tau 0.03):
#   nn_<m>_vs_vp  vs gen1365 with value-derived priors at the same tau (isolates the NNUE's value quality)
#   nn_<m>_vs_q   vs gen1365 with its learned prior head (the production setting)
# Models: u256e16 (unit-aware, 16 epochs) and du256e16 (+ distilled from gen1365) when trained.
cd /home/matir/playground
WATCH=nqueue.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/nnue/m; R=$D/nnue/results.txt; G=$D/nets/gen1365
log() { echo "$(date +%H:%M) $*" >> $R; }
while pgrep -x vchain.sh > /dev/null; do sleep 60; done
source scripts/ort-env.sh > /dev/null 2>&1
BIN=$D/nnue/minions-engine
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
m() {  # m <name> <a> <b> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs 32 --n1 800 --threads 32 --seed $4 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)"
}
for n in u256e16 du256e16; do
  F=$D/nnue/$n/nnue.t2nn
  if [ ! -f $F ]; then
    while [ ! -f $D/nnue/$n/result.json ] && [ ! -f $D/nnue/nnq2.done ]; do sleep 60; done
    [ -f $D/nnue/$n/result.json ] || { log "$n never trained"; continue; }
    python/.venv/bin/python $S/nnue/t2nnue_export.py $D/nnue/$n $D/chainexp/data/bn8 300 > $D/nnue/$n/export.log 2>&1
    log "$n parity: $($BIN t2nnue-check --nnue $F --cases $D/nnue/$n/parity.jsonl)"
  fi
  m nn_${n}_vs_vp "$Q:vprior=100:t2nnue=0.03@$F:$G" "$Q+t2vp=0.03:vprior=100:$G" 7101
  m nn_${n}_vs_q "$Q:vprior=100:t2nnue=0.03@$F:$G" "$Q:vprior=100:$G" 7102
done
log "nnue matches done"
QP="--quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
NR=$D/vchain/night.txt
NAME=qptake GENX="$QP --t2-take" $S/vchain/vchain.sh; echo "$(date +%H:%M) qptake exit $?: $(tail -1 $D/vchain/qptake/results.txt)" >> $NR
NAME=qp GENX="$QP" $S/vchain/vchain.sh; echo "$(date +%H:%M) qp exit $?: $(tail -1 $D/vchain/qp/results.txt)" >> $NR
log "nqueue done"
