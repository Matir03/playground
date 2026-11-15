#!/bin/bash
# Deep policy games + cheap value games in parallel (user 2026-11-15): deep games search 32k visits per turn with
# p=16 backup and keep the played turn's subtree (--keep-tree: its visits count toward the next budget) -- policy
# targets only; cheap games are production self-play (800 visits) for value. Deep searches are GPU-heavy
# (~3.5 cores, ~50% GPU for 5 trees), cheap games CPU-heavy. Phases of 600 s: deep alone, both, cheap alone.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/deepgame; mkdir -p $O
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
B=$D/policy/minions-engine.frwm2; NET=$D/nets/gen1356
SEARCH="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
CHEAP="$GEN_FLAGS"
DEEP="${GEN_FLAGS/--workers 16 --games 24 --inflight 16/--workers 5 --games 1 --inflight 16}"; DEEP="${DEEP/--backup-p inf/--backup-p 16} --keep-tree"
deep() { cp $D/openings_std1.bin $O/pool_d$1.bin; rm -rf $O/d$1
  $B lattice-gen --out $O/d$1 --onnx $NET --secs ${SECS:-600} --start-turn-mean 10 --seed $((70 + $1)) --pool $O/pool_d$1.bin --n1 32000 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $DEEP $SEARCH > $O/d$1.log 2>&1; }
cheap() { cp $D/openings_std1.bin $O/pool_c$1.bin; rm -rf $O/c$1
  $B lattice-gen --out $O/c$1 --onnx $NET --secs ${SECS:-600} --start-turn-mean 10 --seed $((80 + $1)) --pool $O/pool_c$1.bin --n1 800 --n2 20 \
    --rooted-frac 0 --lview --value-prior-tau 100 $CHEAP $SEARCH > $O/c$1.log 2>&1; }
echo "deep flags: $DEEP"
echo "=== A: deep alone ($(date +%T))"; deep 1
echo "=== B: both ($(date +%T))"; deep 2 & cheap 2; wait
echo "=== C: cheap alone ($(date +%T))"; cheap 3
echo "done ($(date +%T))"
