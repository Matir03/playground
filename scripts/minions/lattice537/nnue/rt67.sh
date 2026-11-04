#!/bin/bash
# rt67: NNUE/GPU tier-2 hybrid (t2route.rs; the user, 2026-11-04: GPU is the limit now -> NNUE + GPU hybrids).
# 1. build; 2. expansion census by stage (router off, 240 s); 3. throughput: spawn-stage expansions on the NNUE
# (m6e) vs all on the GPU, in-process flip (60 s arms, 600 s; routing changes priors only, not legality);
# 4. strength: t2r=s (spawns on the NNUE) vs production at 800 visits each, 3 seeds x 64, paired-ready game logs.
cd /home/matir/playground
while pgrep -x tput65.sh > /dev/null; do sleep 20; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
NN=$O/m6e/n8.bin
CARGO_TARGET_DIR=target-ts2 nice -n 5 cargo build --release -p minions-engine > $O/rt67.build 2>&1 || { echo "$(date +%H:%M) rt67 BUILD FAILED" >> $R; exit 1; }
BIN=$O/minions-engine.rt; cp target-ts2/release/minions-engine $BIN
GEN="--onnx $G --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview \
  --value-prior-tau 100 --workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 \
  --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2"
rm -rf $SP/lg_r67; log=$O/rt67_census.log
STEPS_DP_REALIZE=1 timeout 600 $BIN lattice-gen --out $SP/lg_r67 --secs 240 $GEN > $log 2>&1
echo "$(date +%H:%M) rt67 census: $(grep -a 'expansion census' $log | tail -1 | sed 's/^ *//') | descents $(grep -a -o 'new-turn descents: [0-9]*' $log | tail -1)" >> $R
rm -rf $SP/lg_r67; log=$O/rt67_flip.log
LATTICE_NNUE=$NN LATTICE_NNUE_STAGES=s LATTICE_FLIP_SECS=60 LATTICE_FLIP_WHAT=nnue STEPS_DP_REALIZE=1 timeout 1200 $BIN lattice-gen --out $SP/lg_r67 --secs 600 $GEN > $log 2>&1
echo "$(date +%H:%M) rt67 flip (spawns on the NNUE = arm 1): $(grep -a 'flip arms' $log | tail -1 | sed 's/^ *//') | $(grep -a 'NNUE tier-2 router' $log | tail -1 | sed 's/^ *//') | $(grep -a -c -i panick $log) panics" >> $R
rm -rf $SP/lg_r67
A="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1:vprior=100:t2r=s@$NN:$G"
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1+dp=1:vprior=100:$G"
for sd in 9601 10011 10021; do
  tag=g67_t2rs_$sd
  [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$B" --n1 800 --pairs 32 --threads 32 --seed $sd \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
  echo "$(date +%H:%M) rt67 spawns-on-NNUE vs all-GPU, 800 each, seed $sd: $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | s/turn $(python/.venv/bin/python $S/nnue/secs_per_visit.py $O/$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) rt67 done" >> $R
