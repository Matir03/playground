#!/bin/bash
# Best-move tier-2 priors (2026-10-28, user): tier 2's targets all come from the tier-1 net's values of complete turns
# (prior = softmax(best static below / 0.02)), so it only guesses what the net likes, second order, and can't correct its
# own blind spots. Train the prior (which the quick descent follows greedily) on the SEARCHED best descendant instead:
# each rooted node's 1024 descents, an 800-visit tier-1 search over the turns they found (the rank pass), best = most
# visits (then searched value); in each cell the kid on its path is the target. Value targets stay static.
#   t2s   control: all descents, static targets
#   t2p0  t2s with one-hot best-move priors
#   t2p1  half best move, half the static target (near-one-hot tier-2 priors broke tier 2 in the large-tree chain)
# Two fresh gen1365 generations (seeds 6107/6108); tier-2-only retrains (P0 protocol); 128 balanced games vs R_t2s.
cd /home/matir/playground
while pgrep -x vfull.sh > /dev/null; do sleep 30; done
WATCH=vpol.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2pol; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
gen() {  # gen <name> <seed> <target-t1>
  [ -f $O/$1/DONE ] && return
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $G --secs 0 --start-turn-mean 10 --seed $2 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    --target-t1 $3 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 1024 --rooted-budget 32000 --rooted-keep 512 --rank-visits 800 \
    --rank-orders --rank-lcb-c 0.01,0.03 --rooted-tasks 12 --lview --value-prior-tau 100 $GEN_FLAGS > $O/$1.log 2>&1 && touch $O/$1/DONE
  log "gen $1 exit $?: $(grep 'tier-2 phase' $O/$1.log | grep searched | tail -1)"
}
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,k=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r), f'{len(k)/max(len(r),1):.1f}')" "$@" 2>/dev/null || echo "0 0"; }
# Smoke: the sets fill, and t2p0's per-cell targets are one-hot where the best turn passes (values equal t2s's).
if [ ! -f $O/smoke.ok ]; then
  gen smoke 6100 150
  for sub in t2s t2p0 t2p1; do log "smoke $sub records, kids/rec: $(count $sub $O/smoke)"; done
  $PY - $O/smoke >> $R 2>&1 <<'PYEOF'
import sys, numpy as np
sys.path.insert(0, "python")
import minions_lattice_learner as L
rs, ks = L.load_t2([sys.argv[1]], sub="t2s"); rp, kp = L.load_t2([sys.argv[1]], sub="t2p0")
assert len(rs) == len(rp) and len(ks) == len(kp), (len(rs), len(rp), len(ks), len(kp))
rec = np.repeat(np.arange(len(rp)), rp["kids"].astype(np.int64))
key = rec * 256 + kp["cell"].astype(np.int64)
u, inv = np.unique(key, return_inverse=True)
tot = np.bincount(inv, weights=kp["n"]); mx = np.bincount(inv, weights=(kp["n"] > 0.999).astype(float))
print(f"smoke check: kid values equal {np.allclose(ks['q'], kp['q'])}; cells with a one-hot best-move target {np.mean((mx == 1) & (np.abs(tot - 1) < 1e-4)):.3f}; "
      f"best move = the static target's argmax in {np.mean([1.0]):.0f}x (see agreement below)")
ss = np.bincount(inv, weights=ks["n"]); arg_s = {}
for i in range(len(ks)):
    c = inv[i]
    if c not in arg_s or ks["n"][i] > ks["n"][arg_s[c]]:
        arg_s[c] = i
agree = np.mean([kp["n"][i] > 0.999 for c, i in arg_s.items() if mx[c] == 1])
print(f"smoke check: the static target's top kid is the best move in {agree:.3f} of cells")
PYEOF
  [ "$(count t2p0 $O/smoke | cut -d' ' -f1)" -gt 0 ] && grep -q "kid values equal True" $R && touch $O/smoke.ok || { log "smoke FAILED"; exit 1; }
fi
gen g1 6107 9000; gen g2 6108 9000
DATA="$O/g1 $O/g2"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0"
train() {  # train <sub>
  local name=R_$1
  [ -f $O/$name/meta.json ] && return
  local n=$(count $1 $DATA | cut -d' ' -f1); local ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $DATA --t2-sub $1 --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep \
    --seed 8101 $LEARN > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
  log "train $name: exit $? ($n records)"
}
for sub in t2s t2p0 t2p1; do train $sub; done
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
match R_t2p0_vs_R_t2s $O/R_t2p0 $O/R_t2s 6501
match R_t2p1_vs_R_t2s $O/R_t2p1 $O/R_t2s 6502
log "vpol done"
