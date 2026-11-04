#!/bin/bash
# relax59: build the lib tests and run relaxed_on_corpus (cheap partial-declaration check vs exact at 20k nodes on
# xcorpus45) beside night77 (a visit-count match: CPU contention does not change its result).
cd /home/matir/playground
while pgrep -x tput58.sh > /dev/null; do sleep 20; done
sleep 60
source scripts/ort-env.sh > /dev/null 2>&1
O=data/models/minions/lattice537/nnue8; R=$O/results.txt
CARGO_TARGET_DIR=target-ts2 nice -n 5 cargo build --release -p minions-engine --tests > $O/relax59.build 2>&1
T=$(ls -t target-ts2/release/deps/minions_engine-* | grep -v '\.d$' | head -1)
RELAXED_CORPUS=$O/xcorpus45/q.bin RELAXED_BUDGET=20000 timeout 3000 nice -n 5 $T --ignored --nocapture relaxed_on_corpus > $O/relax59.log 2>&1
echo "$(date +%H:%M) relax59: $(grep -a 'relaxed_feasible on\|impossible ones let\|panicked' $O/relax59.log | tr '\n' ' ' | cut -c1-600)" >> $R
