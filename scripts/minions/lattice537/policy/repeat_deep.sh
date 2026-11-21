#!/bin/bash
# Winner's-curse check of the deep policy targets (2026-11-17, user: can the 32k visit distribution be trusted as a
# policy target?): two independent self-play runs of gen 1356 at the deep games' search (32k visits, p=16), different
# seeds, same pool positions, no inherited trees; first-turn root groups matched across runs (repeat_groups.py).
# 8 workers x 1 game (32k trees take ~1.4 GB each with their lattices: 64 at once hit memguard in 2-5 min), every game
# one searched turn (LATGEN_FIRST_TURN_ONLY: each search from a pool position), memguard, SECS per run. Env: BP (backup exponent, 16; 0 = plain mean),
# EXTRA (e.g. --widen-option: widenings are not visits), RBIN (binary), TAG (output dir suffix), PWC (widening c, 16), RUNS (seeds, "1 2"), WORKERS (8), INFL (tier-1 visits in flight per search, 16).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/repeat_deep${TAG:+_$TAG}; mkdir -p $O
export PW_C=${PWC:-16} PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
GF=${GEN_FLAGS/--backup-p inf/--backup-p ${BP:-16}}; GF=${GF/--games 24/--games 1}; GF=${GF/--workers 16/--workers ${WORKERS:-8}}; GF=${GF/--inflight 16/--inflight ${INFL:-16}}; export LATGEN_FIRST_TURN_ONLY=1
# the production env holds tier-1 requests for batching (150 ms); with 8 searches every request waited it out (11
# searches in 250 s). Deep games are exempt; so are these.
unset LATTICE_T1_ALL LATTICE_T1_MIN LATTICE_T1_WAIT_US LATTICE_T1_EPOCH_US LATTICE_T1_HOLD_IDLE
SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
B=${RBIN:-$D/policy/minions-engine.wopt}; BN=$(basename $B)
for s in ${RUNS:-1 2}; do
  [ -f $O/run$s/DONE ] && continue
  cp $D/openings_std1.bin $O/pool$s.bin; rm -rf $O/run$s
  ( while :; do A=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); P=$(ps -eo pid,args | awk -v o="$O/run$s" -v bn="$BN" '$2 ~ ("/" bn "$") && index($0, o) {print $1}' | head -1)
    [ -z "$P" ] && { sleep 30; P=$(ps -eo pid,args | awk -v o="$O/run$s" -v bn="$BN" '$2 ~ ("/" bn "$") && index($0, o) {print $1}' | head -1); [ -z "$P" ] && exit 0; }
    if [ "$A" -lt 3000 ]; then echo "$(date +%T) memguard: avail ${A} MB, killing $P"; kill $P; exit 0; fi; sleep 5; done ) &
  $B lattice-gen --out $O/run$s --onnx ${NET:-$D/nets/gen1356} --secs ${SECS:-1500} --start-turn-mean 10 --seed $((700 + s)) \
    --pool $O/pool$s.bin --n1 ${N1:-32000} --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GF $SEARCH_FLAGS $EXTRA > $O/run$s.log 2>&1
  echo "run$s exit $? ($(date +%T))"
  touch $O/run$s/DONE
  wait
done
[ -d $O/run2 ] && python3 scripts/minions/lattice537/policy/analysis/repeat_groups.py $O/run1 $O/run2
echo done
