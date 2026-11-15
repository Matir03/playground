#!/bin/bash
# Fixed root width + a prior (user 2026-11-14: "fixed widening, like Go"): 400 root turns found for free (t1x frw=1,
# pw=400/0, interior dc=16 da=0.5), then n1 PUCT visits over them, vs production (pw16/0.5, uniform), 128 games.
# Arms: uniform / value prior tau 0.05 / visits1 energy head, at n1 800 (1.5x the evaluations of production) and the
# value prior at n1 400 (equal evaluations).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
# Production engine env (STEPS_DP_REALIZE etc.; without it one fixed-width game spent 10+ min in the exact search).
export PW_C=16 PW_ALPHA=0.5; source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
D=data/models/minions/lattice537; O=$D/policy/frw_match; mkdir -p $O; S=scripts/minions/lattice537
BIN=$D/policy/minions-engine.frwm2; NET=$D/nets/gen1356
FRW="pw=400/0:quickp:"; X="t1x=bp=inf+rp=0.25+rl=2+take=1+frw=1+dc=16+da=0.5:"
PROD="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$NET"
run() { # name spec n1
  echo "=== $1 ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$PROD" --n1 $3 --n1-b 800 \
    --pairs 64 --threads 24 --seed 141118 --opening-turns 2 --even-bid --game-log $O/m2_$1.jsonl 2>&1 | grep -E '^A score|rror' | sed "s/^/  $1: /"
}
run vp05_800 "${FRW}${X}vprior=0.05:$NET" 800
run uni_800 "${FRW}${X}vprior=100:$NET" 800
run vp05_400 "${FRW}${X}vprior=0.05:$NET" 400
run en_800 "${FRW}energy:${X}$D/policy/smooth/e_visits1" 800
echo "done ($(date +%T))"
