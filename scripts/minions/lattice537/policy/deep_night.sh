#!/bin/bash
# Overnight 2026-11-15: (1) STEPS_INC on 7x7: 240 s of production self-play with STEPS_INC_VERIFY=1 (every
# incremental accept replayed); (2) deep policy games only (user: deep games for policy, reusing the parent's
# visits): 7 games x 32k visits, p=16, keep-tree, production engine env, 6 h, into policy/deepnight/deep/t1e.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/deepnight; mkdir -p $O
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
B=$D/policy/minions-engine.mix2; NET=$D/nets/gen1356
SEARCH="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
echo "=== STEPS_INC verify ($(date +%T))"
cp $D/openings_std1.bin $O/pool_v.bin; rm -rf $O/verify
STEPS_INC=1 STEPS_INC_VERIFY=1 $B lattice-gen --out $O/verify --onnx $NET --secs 240 --start-turn-mean 10 --seed 77 --pool $O/pool_v.bin \
  --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS $SEARCH > $O/verify.log 2>&1
echo "verify exit $?: $(grep -E 'STEPS_INC_VERIFY|INC_VERIFY:' $O/verify.log | tail -3)"
echo "=== deep games ($(date +%T))"
cp $D/openings_std1.bin $O/pool_d.bin; rm -rf $O/run
( while :; do A=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); P=$(ps -eo pid,args | awk '$2 ~ /minions-engine.mix2$/ {print $1}' | head -1)
  [ -z "$P" ] && { sleep 30; P=$(ps -eo pid,args | awk '$2 ~ /minions-engine.mix2$/ {print $1}' | head -1); [ -z "$P" ] && exit 0; }
  if [ "$A" -lt 3000 ]; then echo "$(date +%T) memguard: avail ${A} MB, killing $P"; kill $P; exit 0; fi; sleep 5; done ) &
$B lattice-gen --out $O/run --onnx $NET --secs ${SECS:-21600} --start-turn-mean 10 --seed 1115 --pool $O/pool_d.bin --n1 800 --n2 20 \
  --rooted-frac 0 --lview --value-prior-tau 100 ${GEN_FLAGS/--workers 16/--workers 0} $SEARCH \
  --deep-workers ${DW:-7} --deep-games 1 --deep-n1 32000 --deep-backup-p 16 > $O/run.log 2>&1
echo "deep exit $? ($(date +%T))"
