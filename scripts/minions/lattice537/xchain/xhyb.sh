#!/bin/bash
# Why one large-tree round broke the net (2026-10-26: K1 0.078, N1 0.094 vs gen1365, while K1's tier-1 value fit on
# unseen data fell only 0.889 -> 0.867). Large-tree tier-2 prior targets are near-deterministic (prior loss 0.08-0.10
# vs 0.62 on control data): suspect an overconfident tier-2 prior. Hybrids vs gen1365, 32 pairs at 800, plain max:
#   t1K1  gen1365 with K1's tier1.onnx      t2K1  gen1365 with K1's tier2.onnx      t1K8  with K8's tier1.onnx
cd /home/matir/playground
WATCH=xhyb.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain/hyb; R=$D/xchain/results.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)"
}
G=$D/nets/gen1365
m t1K1_vs_1365 $O/t1K1 $G 4221 32
m t2K1_vs_1365 $O/t2K1 $G 4222 32
m t1K8_vs_1365 $O/t1K8 $G 4223 32  # 8 rounds of large-tree tier-1 data, tier 2 untouched
log "xhyb done"
