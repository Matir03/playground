#!/bin/bash
# Virtual loss in the cheap tier 1 (2026-11-01): satcap showed in-flight 16/64/256 all give 8 rows/call (descents in a
# wave collided on the same leaf: only n was bumped, values untouched; CPU 31-43%, GPU 25%). minions-engine.vl counts
# pending visits as losses for the parent (production's semantics). Same saturation arms on it; then strength, paired
# with m5e 2000 at seed 9601 (0.328 on the old binary, in-flight 16): vl at in-flight 16 and 64.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.vl; R=$O/results.txt
PY=python/.venv/bin/python
while pgrep -x night5b.sh > /dev/null; do sleep 60; done
SMI=/mnt/c/WINDOWS/system32/nvidia-smi.exe
W="1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"
cpu() { awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
for v in "vc16|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|16" "vc64|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|64" "vc256|pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G|256" \
         "vcgw64|pw=16/0.5:cheap=$W,gw=1@$O/m5e/n8.bin:$G|64" "vcgw256|pw=16/0.5:cheap=$W,gw=1@$O/m5e/n8.bin:$G|256"; do
  IFS='|' read -r name spec inf <<< "$v"
  log=$O/satcap_$name.log; [ -s $log ] && grep -q "^runner:" $log && continue
  ( while true; do $SMI --query-gpu=utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > $O/satcap_$name.smi &
  sp=$!
  read b0 t0 <<< "$(cpu)"
  LATTICE_CUDA_GRAPH=1 LATTICE_MIN_ROWS=512 timeout 1500 $BIN steps-match --a "$spec" --b "$spec" --n1 800 --pairs 11 --threads 11 --seed 9601 \
    --lattice-inflight $inf --openings $D/openings_even256.bin --even-bid > $log 2>&1
  read b1 t1 <<< "$(cpu)"
  kill $sp 2>/dev/null
  util=$(awk -F', ' '{u+=$1; p+=$2; c+=$3; n++} END {if (n) printf "GPU %.0f%%, %.0f W, %.0f MHz", u/n, p/n, c/n}' $O/satcap_$name.smi)
  echo "$(date +%H:%M) satcap2 $name (virtual loss, in-flight $inf, 11 games at a time, 800 visits): $(grep '^runner:' $log | cut -c1-120) | $util | CPU $(( 100 * (b1 - b0) / (t1 - t0 + 1) ))% | $(grep 'A score' $log | grep -o 'in [0-9]*s')" >> $R
done
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for inf in 16 64; do
  [ -f $O/vl_s$inf.done ] || { LATTICE_CUDA_GRAPH=1 python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=$W@$O/m5e/n8.bin:$G" --b "$Q" --n1 2000 --n1-b 800 \
    --pairs 32 --threads 32 --seed 9601 --lattice-inflight $inf --lattice-inflight-b 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/vl_s$inf.jsonl > $O/vl_s$inf.log 2>&1 && touch $O/vl_s$inf.done; }
  echo "$(date +%H:%M) satcap2 strength: virtual loss, A in-flight $inf (m5e 2000 vs prod 800, seed 9601): $(grep '^A score' $O/vl_s$inf.log || tail -1 $O/vl_s$inf.log) | paired vs no-vl in-flight 16: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/vl_s$inf.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/vl_s$inf.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) satcap2 done" >> $R
