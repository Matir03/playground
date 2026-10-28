#!/bin/bash
# Large-tree chain, 20-minute rounds (2026-10-26, user: rounds as long as a control generation, data generation scaled
# to match; priors should not be trained from large trees). From gen1365, 16 rounds; per round a 600 s stepwise
# large-tree generation (xchain2's flags) whose searches use the value-based tier-2 prior (--t2-value-prior-tau TAU),
# then ONE net trained 134 steps (the control's) on the last 6 rounds (= xchain's 3600 s of searching), with the prior
# head untrained (--prior-weight 0) and BatchNorm statistics fixed (--freeze-bn --bn-recal 0: re-estimating them on
# large-tree positions alone cost +0.04 unseen prior excess). ARM=N drops harvested kid targets (N8 beat K8 0.672).
# Checks: every round a CPU held-out pass on bn8; rounds 1,2,4,8,16 32 pairs vs gen1365 (both sides on the value
# prior); stop if < 0.35. Final: X16 vs c16 (about equal compute) and vs gen1365.
# Variants (2026-10-27): NAME (output $D/xchain3/NAME), TAU (> 0: value prior, prior head untrained; 0: trained prior with
# learner flags PRIORF, e.g. "--t2h-prior-temp 3"), HMIN (--harvest-min, 400), ROUNDS (8; checks at 1,2,4,8 and the last).
# N1 (tier-1 visits per base move, 4000; 800 = a regular-size tree with the big-tree logic kept, ~5x the games: user
# 2026-10-27, is diversity the issue?) and EMIN (energy-group minimum visits, 800).
# GENH overrides the harvest flags (default: xchain2's per-child harvest with --harvest-min $HMIN); FREEZEBN=0 keeps
# the control's BatchNorm handling. t2like (2026-10-27, user): GENH="--harvest-min 400 --harvest-t2like" -- tier-2
# records built as tier 2's own (min widenings, max initial values, one count per turn), control recipe, ARM=K.
# Training window: as the control chain's -- 8 slots seeded with gen1358..1365's data, large-tree rounds replacing the
# oldest (2026-10-27). Usage: NAME=vp400 TAU=0.02 HMIN=400 xchain3.sh
cd /home/matir/playground
: "${TAU:?set TAU}" "${NAME:?set NAME}"; ARM=${ARM:-N}; HMIN=${HMIN:-400}; ROUNDS=${ROUNDS:-8}; N1=${N1:-4000}; EMIN=${EMIN:-800}; FREEZEBN=${FREEZEBN:-1}; PRIORF=${PRIORF:-}
WATCH=xchain3.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain3/$NAME; A=$D/chainexp; PY=python/.venv/bin/python
BIN=$D/xchain3/minions-engine; G=$D/nets/gen1365
R=$O/results.txt; mkdir -p $O/nets $O/data
log() { echo "$(date +%H:%M) $*" >> $R; }
log "start: NAME $NAME GENH $GENH FREEZEBN $FREEZEBN N1 $N1 EMIN $EMIN TAU $TAU HMIN $HMIN ROUNDS $ROUNDS ARM $ARM PRIORF $PRIORF"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits $EMIN --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8"
[ $FREEZEBN = 1 ] && LEARN="$LEARN --freeze-bn --bn-recal 0"
GENH=${GENH:-"--harvest-min $HMIN --harvest-kid-turns 1 --harvest-prior --harvest-implicit"}
if python3 -c "import sys; sys.exit(0 if float('$TAU') > 0 else 1)"; then
  LEARN="$LEARN --prior-weight 0 --min-prior-share 0"; GENVP="--t2-value-prior-tau $TAU"; MVP="+t2vp=$TAU"
else
  LEARN="$LEARN $PRIORF"; GENVP=""; MVP=""
fi
[ $ARM = N ] && LEARN="$LEARN --t2h-drop-kids"
gen() {  # gen <out> <net> <seed>
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  /usr/bin/time -v $BIN lattice-gen --out $1 --onnx $2 --secs 600 --start-turn-mean 10 --seed $3 --pool $1.pool.bin \
    --n1 $N1 --n2 20 --stepwise --step-search --step-n1 $N1 --rooted-frac 0 --value-prior-tau 100 --lview --workers 8 --games 2 \
    --inflight 16 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --backup-p inf $GENH --random-handicap \
    --keep-tree --harvest-t1 --energy-min-visits $EMIN --step-uniform-frac 0.25 \
    $GENVP > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | cut -c1-200) RSS $(grep Maximum $1.log | awk '{print $NF}')"
}
train() {  # train <out> <prev> <seed> <data dirs...>
  local out=$1 prev=$2 seed=$3; shift 3
  [ -f $out/meta.json ] && return 0
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" "$@"); local ep=$(python3 -c "print(134*512/($n*0.95))")
  LEARNER_MEM=1 $PY python/minions_lattice_learner.py --data "$@" --t1 $prev/net.pt --init $prev/t2.pt --out $out.tmp --epochs $ep --seed $seed \
    --t2-sub t2,t2h $LEARN > $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  local st=$?; log "train $(basename $out) on $#: $n records, exit $st"; return $st
}
holdout() {
  local n=$1 o=$1.holdout
  ( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1 $n/net.pt --init $n/t2.pt \
      --out $o --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 \
      --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $o.log 2>&1
    log "holdout $(basename $n) on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','energy_excess','t1_root_bce_excess')))" $o/meta.json 2>&1 | tail -1) (gen1365: prior_excess 0.2402 value 0.5404 node 0.5746 energy_excess 0.8830 t1_root_bce_excess 0.0274)" ) < /dev/null > /dev/null 2>&1 &
}
cm() {  # cm <name> <a net> <b net> <seed> <pairs>: echoes the score
  [ -f $O/$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:t1x=bp=inf$MVP:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf$MVP:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done; log "match $1: $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)"; }
  grep -oP '^A score \K[0-9.]+' $O/$1.log
}
# Checks start from balanced openings when available (2026-10-27: random ones were mostly seat-decided).
OPEN="--opening-turns 2 --even-bid"; [ -f $D/openings_even256.bin ] && OPEN="--openings $D/openings_even256.bin --even-bid"
[ -d $O/nets/X0 ] || cp -r $G $O/nets/X0
for r in $(seq 1 $ROUNDS); do
  gen $O/data/x$r $O/nets/X$((r - 1)) $((9000 + r))
  [ -f $O/data/x$r/DONE ] || { log "gen x$r failed"; exit 1; }
  [ -f $O/data/x$r.t2stats ] || { $PY $S/xchain/t2stats.py $O/data/x$r > $O/data/x$r.t2stats 2>/dev/null; log "t2stats x$r: $(grep -v Warn $O/data/x$r.t2stats | grep -E ' t2h? ' | cut -c1-200 | tr '\n' '|')"; }
  # The control's window (2026-10-27 fix): 8 slots seeded with the cycle data before gen1365 (gen1358..1365, as the
  # control chain's CWIN); each large-tree round replaces the oldest seed generation. Without the seed, round 1 trained
  # ~9 epochs on 7k t2like records and broke (0.156).
  nx=$((r < 8 ? r : 8)); ns=$((8 - nx))
  W="$(for g in $(seq $((1366 - ns)) 1365); do [ $ns -gt 0 ] && echo -n "$D/data/gen$g "; done)$(for g in $(seq $((r - nx + 1)) $r); do echo -n "$O/data/x$g "; done)"
  train $O/nets/X$r $O/nets/X$((r - 1)) $((9000 + r)) $W || { log "train X$r failed"; exit 1; }
  [ -f $O/nets/X$r.holdout/meta.json ] || holdout $O/nets/X$r
  case $r in 1|2|4|8|16|$ROUNDS)
    sc=$(cm chk_X${r}_vs_1365 $O/nets/X$r $G $((4600 + r)) 32)
    if python3 -c "import sys; sys.exit(0 if float('${sc:-0}') < 0.35 else 1)"; then log "STOP at round $r: X$r $sc vs gen1365"; exit 1; fi
    # Does the best value-prior tau drift as tier-2 values train on large trees (user 2026-10-27)? X_r at tau/2 and 2 tau
    # vs X_r at tau, at rounds 4 and the last.
    if [ -n "$MVP" ] && { [ $r = 4 ] || [ $r = $ROUNDS ]; }; then
      for f in 0.5 2; do
        t=$(python3 -c "print($TAU * $f)"); tn=tau${f}_X$r
        [ -f $O/$tn.done ] || { python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:t1x=bp=inf+t2vp=$t:vprior=100:$O/nets/X$r \
          --b pw=16/0.5:t1x=bp=inf$MVP:vprior=100:$O/nets/X$r --pairs 32 --n1 800 --threads 32 --seed $((4650 + r)) $OPEN \
          --game-log $O/$tn.jsonl > $O/$tn.log 2>&1 && touch $O/$tn.done
          log "tau check X$r: tau $t vs $TAU: $(grep '^A score' $O/$tn.log || tail -1 $O/$tn.log)"; }
      done
    fi;;
  esac
done
cm X${ROUNDS}_vs_c$ROUNDS $O/nets/X$ROUNDS $A/nets/c$ROUNDS 4701 32 > /dev/null
log "xchain3 done"
