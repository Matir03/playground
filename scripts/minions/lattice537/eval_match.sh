#!/bin/bash
# eval_match.sh <gen>: lightweight periodic 4-gen gate match against the champion
# (CHECK_PAIRS=16 pairs = 32 games by default, 1 full 32-thread wave, ~5 min
# at EVAL_N1=4000). Logs to explorer/eval<g>.jsonl; promotes $D/champion at
# >= CHECK_GATE_MIN (default 0.58 -> 19/32 = +1.06 SE, matching 64g 0.55's ~+1.0 SE).
D=data/models/minions/lattice537
S=scripts/minions/lattice537
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.53}
g=$1
c=$(cat $D/champion 2>/dev/null || echo 200)
[ -f $D/nets/gen$g/COPY ] && exit 0
T=${GATE_TIMEOUT:-21600}
CP=${CHECK_PAIRS:-16}
rl=$(LATTICE_SESSIONS=${GATE_SESSIONS:-2} timeout $T python3 $S/chunked_match.py $BIN steps-match \
  --a $VP$D/nets/gen$g --b $VP$D/nets/gen$c \
  --pairs $CP --n1 ${EVAL_N1:-800} --threads ${GATE_THREADS:-32} \
  --seed $((g * 1000 + 17)) --opening-turns 2 --even-bid \
  --game-log $D/explorer/eval$g.jsonl 2>&1 | grep '^A score')
read n a d < <(printf '%s\n' "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "${n:-0}" -gt 0 ] && sc=$(awk -v n=$n -v a=$a -v d=$d 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="${n:-0} of $((2 * CP)) games, 4-gen gate"
if [ -n "$sc" ] && awk -v s="$sc" -v m="${CHECK_GATE_MIN:-0.58}" 'BEGIN { exit !(s >= m) }'; then
  echo "$g" > "$D/champion"
  echo "  eval-gate: gen $g vs champion gen $c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  eval-gate: gen $g vs champion gen $c scored ${sc:-FAILED} ($what): champion stays ($(date +%T))"
fi
