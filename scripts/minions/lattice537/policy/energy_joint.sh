#!/bin/bash
# Policy experiment, step 2 (user 2026-11-14): energy-only fine-tunes sharpened the energy (visits1: top-turn mass
# 1.0% -> 3.2%) but the frozen trunk caps it (argmax = most visited in ~14% of groups). Here the whole net trains
# from gen 1356 on gens 1357-1365 as a cycle generation would, with the energy's target and weight changed:
# J0 = production recipe (visits, weight 0.2), J1 = visits1 at weight 1.0, J2 = cq at weight 1.0 (ARMS). Read-outs,
# then the clean test: each net with its energy as the tier-1 prior vs the SAME net with the uniform prior.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy; mkdir -p $O
PY=python/.venv/bin/python; BIN=$D/bin/minions-engine.cycle; S=scripts/minions/lattice537
BASE=$D/nets/gen1356
SP="pw=16/0.5:quickp:"; T1X="t1x=bp=inf+rp=0.25+rl=2+take=1:"
data=""; for g in $(seq 1357 1365); do data="$data $D/data/gen$g"; done
arm() { case $1 in J0) echo "visits 0.2";; J1) echo "visits1 1.0";; J2) echo "cq 1.0";; J3) echo "visits1 3.0";; esac; }
for a in ${ARMS:-J1 J0 J2}; do
  read tgt w < <(arm $a)
  if [ ! -f $O/$a/meta.json ]; then
    echo "=== train $a ($tgt, weight $w) ($(date +%T))"
    $PY python/minions_lattice_learner.py --data $data --t1 $BASE/net.pt --t1-arch pos:96x8 --init $BASE/t2.pt --arch 96x6 \
      --out $O/$a.tmp --epochs ${EPOCHS:-0.5} --lr 3e-4 --seed 77 --t1-batch 256 --lview --t1-node --cdf --cdf2 --value-loss mse \
      --energy-min-group-visits 800 --energy-target $tgt --energy-weight $w > $O/$a.train.log 2>&1 \
      || { echo "$a: training failed"; tail -5 $O/$a.train.log; continue; }
    rm -rf $O/$a; mv $O/$a.tmp $O/$a
  fi
  echo "$a after: $(grep '^holdout after' $O/$a.train.log | grep -o '"\(e_[a-z0-9_]*\|value\|prior\|t1_bce_excess\)": [-0-9.e]*' | tr '\n' ' ')"
done
for a in ${MATCH_ARMS:-J1 J0 J2}; do
  [ -f $O/$a/tier2.onnx ] || continue
  echo "=== match $a: energy prior vs uniform prior, same net ($(date +%T))"
  timeout 7200 python3 $S/chunked_match.py $BIN steps-match --a "$SP${T1X/t1x=/energy:t1x=}$O/$a" --b "$SP${T1X}vprior=100:$O/$a" \
    --pairs ${PAIRS:-32} --n1 800 --threads 24 --seed 141114 --opening-turns 2 --even-bid --game-log $O/j_$a.jsonl 2>&1 \
    | grep -E '^A score|rror' | sed "s/^/  $a: /"
done
echo "done ($(date +%T))"
