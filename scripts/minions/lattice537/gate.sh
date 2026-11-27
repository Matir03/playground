#!/bin/bash
# gate.sh <gen>: the only eval (user, 2026-10-19: "we don't need this many
# evals"): GATE_PAIRS (32) pairs = 64 games vs the champion, of which the
# first FEATURED_PAIRS (4) pairs = 8 games are the featured games
# (steps-match --shadow: both nets search every turn, only the mover's search
# is played, so they count toward the gate like any other game) logged to
# explorer/featured<g>.jsonl; the rest go to explorer/gate<g>.jsonl. The
# separate featured matches (every 4 gens) and the ladder are retired.
# Needs BIN and VP (cycle.sh passes them); promotes at GATE_MIN (0.55) and
# resets the chain at RESET_MIN (0.40; 0 = off) as gate_gen did.
D=data/models/minions/lattice537
# The lineage's scripts (tracked; data stays in $D, which links back to them).
S=scripts/minions/lattice537
# 2026-11-24: calibrated on champ 1452 @ 4000v (0.50 = 53.1% Blue, 30Y-34B).
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.53}
g=$1
c=$(cat $D/champion 2>/dev/null || echo 200)
[ -f $D/nets/gen$g/COPY ] && exit 0
T=${GATE_TIMEOUT:-21600}
FP=${FEATURED_PAIRS:-2}
GP=${GATE_PAIRS:-32}
t0=$(date +%s)
match() {  # match <pairs> <seed> <secs> <extra args...>: the "A score" line
  local n=$1 s=$2 secs=$3
  shift 3
  [ $secs -gt 0 ] || return 0
  LATTICE_SESSIONS=${GATE_SESSIONS:-2} timeout $secs python3 $S/chunked_match.py $BIN steps-match --a $VP$D/nets/gen$g --b $VP$D/nets/gen$c \
    --pairs $n --n1 ${EVAL_N1:-800} --threads ${GATE_THREADS:-32} --seed $s --opening-turns 2 --even-bid "$@" 2>&1 \
    | grep '^A score'
}
fl=$(match $FP $((g * 1000 + 3)) $T --game-log $D/explorer/featured$g.jsonl --shadow)
fs=$(echo "$fl" | sed -n 's/^A score \([0-9.]*\).*/\1/p')
[ -n "$fs" ] && echo "  featured: gen $g vs champion gen $c scored $fs ($(echo "$fl" | sed -n 's/.* over \([0-9]*\) games.*/\1/p') games, both nets searching every turn)"
rl=$(match $((GP - FP)) $((g * 1000 + 7)) $((T - $(date +%s) + t0)) --game-log $D/explorer/gate$g.jsonl)
# Combine both parts: "A score m +- se over N games (A wins a, B wins b, draws d) ...".
read n a d < <(printf '%s\n%s\n' "$fl" "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "$n" -gt 0 ] && sc=$(awk -v n=$n -v a=$a -v d=$d 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="$n of $((2 * GP)) games incl. $((2 * FP)) featured"
if [ -n "$sc" ] && awk -v s=$sc -v m=${GATE_MIN:-0.55} 'BEGIN { exit !(s >= m) }'; then
  echo $g > $D/champion
  echo "  gate: gen $g vs champion gen $c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  gate: gen $g vs champion gen $c scored $sc ($what): champion stays ($(date +%T))"
  if [ -n "$sc" ] && awk -v s=$sc -v m=${RESET_MIN:-0.40} 'BEGIN { exit !(s <= m) }'; then
    echo $c > $D/chain
    echo "  chain reset to champion gen $c"
  fi
fi
