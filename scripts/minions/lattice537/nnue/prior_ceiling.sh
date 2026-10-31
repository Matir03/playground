#!/bin/bash
# Ceiling test (2026-10-31): the fixed-order walk guided by gen1356's tier-2 values (PUCT P = softmax(v/0.03)) vs the
# same with the tier-2 net's own prior logits as P (RW_GUIDE_PRIOR); best-of-k on 20 deep positions vs the 32k trees.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; BIN=$O/minions-engine.prior; PY=python/.venv/bin/python
trap '$S/nnue/gen_pause.sh cont' EXIT
$S/nnue/gen_pause.sh stop
for v in "val:" "pri:RW_GUIDE_PRIOR=1" "pri3:RW_GUIDE_PRIOR=1 C=3"; do
  n=${v%%:*}; e=${v#*:}; c=1.0; [[ "$e" == *C=3* ]] && c=3.0; e=${e% C=3}
  out=$O/ceil_$n.jsonl
  [ -s $out ] || env $e $BIN rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --count 20 --k 256 --secs 120 --threads 4 \
    --guide-tau 0.03 --guide-c $c > $out.tmp 2> $out.err && mv $out.tmp $out
  echo "$(date +%H:%M) ceiling $n (c=$c): $($PY $S/rw_quality.py $out $D/deep/run32k/trees | sed -n 3,7p | awk '{printf "k%s %s/%s  ", $1, $2, $3}')" >> $O/results.txt
done
