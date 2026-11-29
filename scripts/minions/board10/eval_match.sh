#!/bin/bash
# eval_match.sh <gen>: lightweight periodic 4-gen gate match against the board10 champion
# (CHECK_PAIRS=16 pairs = 32 games by default, 1 full 32-thread wave).
# Logs games to explorer/eval<g>.jsonl and raw output to explorer/eval<g>.log;
# promotes $D/champion at >= CHECK_GATE_MIN (default 0.58 -> 19/32 = +1.06 SE,
# matching the 64-game 0.55 gate's ~+1.0 SE bar). Needs BIN and VP (cycle.sh passes them).
D=data/models/minions/board10
S7=scripts/minions/lattice537
export MINIONS_N=10
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
g=$1
c=$(cat "$D/champion" 2>/dev/null || echo 110)
[ -f "$D/nets/gen$g/COPY" ] && exit 0
if [ ! -f "$D/nets/gen$c/meta.json" ]; then
  echo "  eval: gen $g skipped (missing champion gen $c)"
  exit 0
fi
T=${GATE_TIMEOUT:-21600}
CP=${CHECK_PAIRS:-16}
mkdir -p "$D/explorer"
LATTICE_SESSIONS=${GATE_SESSIONS:-2} MATCH_LOCKS=${MATCH_LOCKS:-gpu_match.lock} \
  timeout "$T" python3 "$S7/chunked_match.py" "$BIN" steps-match \
  --a "${VP}$D/nets/gen$g" --b "${VP}$D/nets/gen$c" \
  --pairs "$CP" --n1 "${EVAL_N1:-800}" --threads "${GATE_THREADS:-32}" \
  --seed $((g * 1000 + 17)) --opening-turns 2 --even-bid \
  --game-log "$D/explorer/eval$g.jsonl" > "$D/explorer/eval$g.log" 2>&1
rl=$(grep '^A score' "$D/explorer/eval$g.log")
read -r n a d < <(printf '%s\n' "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "${n:-0}" -gt 0 ] && sc=$(awk -v n="$n" -v a="$a" -v d="$d" 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="${n:-0} of $((2 * CP)) games, 4-gen gate"
if [ -n "$sc" ] && awk -v s="$sc" -v m="${CHECK_GATE_MIN:-0.58}" 'BEGIN { exit !(s >= m) }'; then
  echo "$g" > "$D/champion"
  echo "  eval-gate: gen $g vs champion gen $c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  eval-gate: gen $g vs champion gen $c scored ${sc:-FAILED} ($what): champion stays ($(date +%T))"
fi
