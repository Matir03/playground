#!/bin/bash
# gate.sh <gen>: board10 championship gate vs the current champion.
# GATE_PAIRS (32) pairs = 64 games, of which FEATURED_PAIRS (2) pairs = 4 games
# are featured games (steps-match --shadow: both nets search every turn, only the
# mover's search is played, so they count toward the gate like any other game)
# logged to explorer/featured<g>.jsonl; the rest go to explorer/gate<g>.jsonl.
# Needs BIN and VP (cycle.sh passes them); promotes at GATE_MIN (0.50) and
# resets the chain at RESET_MIN (0 = off).
# Optional: set WATER_MAPS=1 to evaluate on fresh seeded paired random maps with water (--water-maps),
#           plus 50/50 standard 10x10 maps by default (EVAL_STD_MAP_FRAC=0.5 when WATER_MAPS=1; 0 otherwise),
#           or RANDOM_MAPS=1 for water-free random maps (--random-maps).
D=data/models/minions/board10
S7=scripts/minions/lattice537
export MINIONS_N=10
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
export STEPS_HANDOFF_BUDGET=${STEPS_HANDOFF_BUDGET:-64}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export STEPS_INC=${STEPS_INC:-1}
export STEPS_DP_REALIZE=${STEPS_DP_REALIZE:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SPAWN_INHERIT=${LATTICE_SPAWN_INHERIT:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export LATTICE_T1_GATHER_US=${LATTICE_T1_GATHER_US:-0}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-2147483648}
export LATTICE_EVICT=${LATTICE_EVICT:-1}
g=$1
c=$(cat "$D/champion" 2>/dev/null || echo 110)
[ -f "$D/nets/gen$g/COPY" ] && exit 0
if [ ! -f "$D/nets/gen$c/meta.json" ]; then
  echo "  gate: gen $g skipped (missing champion gen $c)"
  exit 0
fi
is_arb_net() {  # returns 0 iff net dir $1 is an arb24 net (t0.onnx or "arb_roster": true in meta.json/lattice.json)
  local d=$1 f
  [ -f "$d/t0.onnx" ] && return 0
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -q '"arb_roster"[[:space:]]*:[[:space:]]*true' "$f" && return 0
  done
  return 1
}
is_necro_net() {  # returns 0 iff net dir $1 supports per-side Necromancers ("per_side_necro": true in meta.json/lattice.json)
  local d=$1 f
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -q '"per_side_necro"[[:space:]]*:[[:space:]]*true' "$f" && return 0
  done
  return 1
}
T=${GATE_TIMEOUT:-21600}
FP=${FEATURED_PAIRS:-2}
GP=${GATE_PAIRS:-30}
ARB_ROSTER=${ARB_ROSTER:-0}
ROSTER_ARGS=()
if [ "$ARB_ROSTER" = 1 ] && is_arb_net "$D/nets/gen$g" && is_arb_net "$D/nets/gen$c"; then
  ROSTER_ARGS=(--eval-rosters "${EVAL_ROSTERS:-techline_var:2,random:2,classic:1}")
fi
NECRO_ARGS=()
if is_necro_net "$D/nets/gen$g" && is_necro_net "$D/nets/gen$c"; then
  if [ "${EVAL_NECROS:-}" != "none" ] && [ "${EVAL_NECROS:-}" != "0" ]; then
    NECRO_ARGS=(--eval-necros "${EVAL_NECROS:-basic:2,arcane:1,sym_specialist:2,asym:3}")
  fi
fi
RANDOM_MAPS="${RANDOM_MAPS:-0}"
WATER_MAPS="${WATER_MAPS:-0}"
if [ "$WATER_MAPS" = 1 ]; then
  EVAL_STD_MAP_FRAC="${EVAL_STD_MAP_FRAC:-0.5}"
else
  EVAL_STD_MAP_FRAC="${EVAL_STD_MAP_FRAC:-0}"
fi
EVAL_BID_MAX=${EVAL_BID_MAX:-4}
EVAL_BID_TOL=${EVAL_BID_TOL:-0.08}
EVAL_SCREEN_N1=${EVAL_SCREEN_N1:-64}
EVAL_SCREEN_TOL=${EVAL_SCREEN_TOL:-0.15}
EVAL_SCREEN_TRIES=${EVAL_SCREEN_TRIES:-6}
OPEN_ARGS=(--opening-turns 2 --even-bid --eval-bid-max "$EVAL_BID_MAX" --eval-bid-tol "$EVAL_BID_TOL" --eval-screen-n1 "$EVAL_SCREEN_N1" --eval-screen-tol "$EVAL_SCREEN_TOL" --eval-screen-tries "$EVAL_SCREEN_TRIES")
if [ "$WATER_MAPS" = 1 ]; then
  OPEN_ARGS+=(--water-maps)
elif [ "$RANDOM_MAPS" = 1 ]; then
  OPEN_ARGS+=(--random-maps)
fi
if awk -v f="$EVAL_STD_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  OPEN_ARGS+=(--std-map-frac "$EVAL_STD_MAP_FRAC")
fi
TURN_CAP="${TURN_CAP:-30}"
TURN_CAP_ARGS=()
if [ "$TURN_CAP" != 30 ]; then
  TURN_CAP_ARGS=(--turn-cap "$TURN_CAP")
fi
mkdir -p "$D/explorer"
t0=$(date +%s)
match() {  # match <pairs> <seed> <secs> <log_path> <extra args...>: prints "A score" line
  local n=$1 s=$2 secs=$3 logf=$4
  shift 4
  [ "$n" -gt 0 ] && [ "$secs" -gt 0 ] || return 0
  LATTICE_SESSIONS=${GATE_SESSIONS:-2} MATCH_LOCKS=${MATCH_LOCKS:-gpu_match.lock} \
    timeout "$secs" python3 "$S7/chunked_match.py" "$BIN" steps-match \
    --a "${VP}$D/nets/gen$g" --b "${VP}$D/nets/gen$c" \
    --pairs "$n" --n1 "${EVAL_N1:-800}" --threads "${GATE_THREADS:-32}" \
    --seed "$s" "${OPEN_ARGS[@]}" "${ROSTER_ARGS[@]}" "${NECRO_ARGS[@]}" "${TURN_CAP_ARGS[@]}" "$@" > "$logf" 2>&1
  grep '^A score' "$logf"
}
fl=""
if [ "$FP" -gt 0 ]; then
  fl=$(match "$FP" $((g * 1000 + 3)) "$T" "$D/explorer/featured$g.log" --game-log "$D/explorer/featured$g.jsonl" --shadow)
  fs=$(echo "$fl" | sed -n 's/^A score \([0-9.]*\).*/\1/p')
  [ -n "$fs" ] && echo "  featured: gen $g vs champion gen $c scored $fs ($(echo "$fl" | sed -n 's/.* over \([0-9]*\) games.*/\1/p') games, both nets searching every turn)"
fi
rl=""
if [ $((GP - FP)) -gt 0 ]; then
  rl=$(match $((GP - FP)) $((g * 1000 + 7)) $((T - $(date +%s) + t0)) "$D/explorer/gate$g.log" --game-log "$D/explorer/gate$g.jsonl")
fi
# Combine both parts: "A score m +- se over N games (A wins a, B wins b, draws d) ...".
read -r n a d < <(printf '%s\n%s\n' "$fl" "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "${n:-0}" -gt 0 ] && sc=$(awk -v n="$n" -v a="$a" -v d="$d" 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="${n:-0} of $((2 * GP)) games incl. $((2 * FP)) featured"
if [ -n "$sc" ] && awk -v s="$sc" -v m="${GATE_MIN:-0.50}" 'BEGIN { exit !(s >= m) }'; then
  echo "$g" > "$D/champion"
  echo "  gate: gen $g vs champion gen $c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  gate: gen $g vs champion gen $c scored ${sc:-FAILED} ($what): champion stays ($(date +%T))"
  if [ -n "$sc" ] && awk -v s="$sc" -v m="${RESET_MIN:-0}" 'BEGIN { exit !(m > 0 && s <= m) }'; then
    echo "$c" > "$D/chain"
    echo "  chain reset to champion gen $c"
  fi
fi
