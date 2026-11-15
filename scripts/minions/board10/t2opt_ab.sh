#!/bin/bash
# Production A/B of the 2026-11-15 tier-2 CPU work (bit-identical search; legal_lattice_bench quickp+take -28%
# instructions): board10 self-play (tier-1 phase, the cycle's flags and env, gen109 net) with the cycle binary vs
# bin/minions-engine.t2opt-${NEW:-662f662}, ABBA x2, SECS each; reports turns and expansions per second. GPU job: run it only
# when the GPU is free and the user is not using the machine.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/board10; O=$D/t2opt_ab; mkdir -p $O
source <(grep '^export' scripts/minions/board10/start_cycle.sh)
cp $D/openings.bin $O/pool.bin
for arm in old new new old old new new old; do
  case $arm in old) B=$D/bin/minions-engine ;; new) B=$D/bin/minions-engine.t2opt-${NEW:-662f662} ;; esac
  rm -rf $O/gen
  $B lattice-gen --out $O/gen --onnx $D/nets/gen109 --secs ${SECS:-300} --start-turn-mean 0 --seed 4242 --pool $O/pool.bin \
    --n1 200 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS --open-turns-median 10 --open-turns-spread 3 \
    $SEARCH_FLAGS > $O/$arm.log 2>&1
  l=$(grep -E '^  [0-9]+s:' $O/$arm.log | tail -1)
  s=$(echo "$l" | grep -oE '^  [0-9]+' | tr -d ' '); t=$(echo "$l" | grep -oE 'turns [0-9]+' | grep -oE '[0-9]+')
  echo "$arm $(date +%T): ${s}s turns $t ($(echo "scale=2; $t / $s" | bc)/s) $(echo "$l" | grep -oE 'expansions [0-9]+/s')"
done
rm -rf $O/gen
