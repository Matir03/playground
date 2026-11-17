#!/bin/bash
# Deep policy games WITH tier-2 back-fill (2026-11-17, user: distil deep tree policies into tier 1 AND tier 2, longer, and
# check whether the heads sharpen): 7 deep workers x 32k visits, p=16, keep-tree, production engine env (gen 1356), each
# turn's energy group in deep/t1e and up to 64 root-lattice records in deep/t2b (kid visits below = child priors, record n =
# share of the root's visits = prior from the root). Two runs with different seeds and opening pools: hold (held-out games,
# HOLD_SECS) first, then train (TRAIN_SECS). Binary: HEAD's 7x7 build with --deep-t2-backfill (policy/minions-engine.dtb).
# Env: B (binary), OUT (output dir, default deept2), EXTRA (extra lattice-gen flags, e.g. --widen-option).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/${OUT:-deept2}; mkdir -p $O
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
B=${B:-$D/policy/minions-engine.dtb}; BN=$(basename $B); NET=$D/nets/gen1356
SEARCH="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
run() {  # name seed secs
  local name=$1 seed=$2 secs=$3
  echo "=== $name ($(date +%T), $secs s)"
  cp $D/openings_std1.bin $O/pool_$name.bin; rm -rf $O/$name
  ( while :; do A=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); P=$(ps -eo pid,args | awk -v bn="$BN" '$2 ~ ("/" bn "$") {print $1}' | head -1)
    [ -z "$P" ] && { sleep 30; P=$(ps -eo pid,args | awk -v bn="$BN" '$2 ~ ("/" bn "$") {print $1}' | head -1); [ -z "$P" ] && exit 0; }
    if [ "$A" -lt 3000 ]; then echo "$(date +%T) memguard: avail ${A} MB, killing $P"; kill $P; exit 0; fi; sleep 5; done ) &
  $B lattice-gen --out $O/$name --onnx $NET --secs $secs --start-turn-mean 10 --seed $seed --pool $O/pool_$name.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 ${GEN_FLAGS/--workers 16/--workers 0} $SEARCH \
    --deep-workers ${DW:-7} --deep-games 1 --deep-n1 32000 --deep-backup-p 16 --deep-t2-backfill 64 $EXTRA > $O/$name.log 2>&1
  echo "$name exit $? ($(date +%T)): $(grep 'deep policy games' $O/$name.log | tail -1 | sed 's/^ *//') | t2b chunks $(ls $O/$name/deep/t2b 2>/dev/null | grep -c bin)"
  wait
}
run hold 1117 ${HOLD_SECS:-5400}
run train 2117 ${TRAIN_SECS:-18000}
echo "done ($(date +%T))"
