#!/bin/bash
# xchain regressed (2026-10-26: K8 0.156 vs its start gen1365, K4 0.141 vs c8, N8 beat K8 0.672): when does the
# decline start, and does N (no kid targets) regress too? 32 pairs each at 800 visits, plain max (as xchain's matches).
cd /home/matir/playground
while pgrep -x bsn.sh > /dev/null; do sleep 30; done
WATCH=xdiag.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain; R=$O/results.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  log "$1: $(grep '^A score' $O/$1.log)"; touch $O/$1.done
}
G=$D/nets/gen1365
m K1_vs_1365 $O/nets/K1 $G 4211 32
m N1_vs_1365 $O/nets/N1 $G 4212 32
m N8_vs_1365 $O/nets/N8 $G 4213 32
log "xdiag done"
