#!/bin/bash
# How exhaustive are legal.rs's disproofs on real tier-2 nodes? (user 2026-11-15: "no disproof = possible")
# legal_census on recent self-play positions vs SAT, 7x7 (policy/deepgame c3) and board10 (gen109).
cd /home/matir/playground; O=data/models/minions/board10/census
LEGAL_GAMES=/home/matir/playground/data/models/minions/lattice537/policy/deepgame/c3/games LEGAL_POS=${POS:-300} LEGAL_WALKS=3 CARGO_TARGET_DIR=target-mi \
  nice -n 15 cargo test --offline --release -j 4 -p minions-engine --lib legal_census -- --ignored --nocapture > $O/c7.log 2>&1
MINIONS_N=10 LEGAL_GAMES=/home/matir/playground/data/models/minions/board10/data/gen109/games LEGAL_POS=${POS:-300} LEGAL_WALKS=3 CARGO_TARGET_DIR=target-b10 \
  nice -n 15 cargo test --offline --release -j 4 -p minions-engine --features board10 --lib legal_census -- --ignored --nocapture > $O/c10.log 2>&1
echo "done $(date +%T)"
