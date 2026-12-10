#!/bin/bash
# eval_match.sh <gen>: lightweight periodic 4-gen gate match against the board10 champion
# (CHECK_PAIRS=16 pairs = 32 games by default, 1 full 32-thread wave).
# Logs games to explorer/eval<g>.jsonl and raw output to explorer/eval<g>.log;
# promotes $D/champion at > CHECK_GATE_MIN (default 0.50). Needs BIN and VP (cycle.sh passes them).
# Optional: set WATER_MAPS=1 to evaluate on fresh seeded paired random maps with water (--water-maps),
#           plus 50/50 standard 10x10 maps by default (EVAL_STD_MAP_FRAC=0.5 when WATER_MAPS=1; 0 otherwise),
#           or RANDOM_MAPS=1 for water-free random maps (--random-maps).
# Optional: set EVAL_BOOK=<path.bin> (built via build_eval_book.sh) to play fixed pre-screened openings
# (leave EVAL_BOOK unset in live random-map cycles so 16-pair gates don't repeat book indices 0..15).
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
  echo "  eval: gen $g skipped (missing champion gen $c)"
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
is_necro_sel_net() {  # returns 0 iff net dir $1 supports Board-Reset Advanced Necro Selection ("adv_necro_sel": true or "lv_slots": 73)
  local d=$1 f
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -qE '"adv_necro_sel"[[:space:]]*:[[:space:]]*true|"lv_slots"[[:space:]]*:[[:space:]]*73([^0-9]|$)' "$f" && return 0
  done
  return 1
}
T=${GATE_TIMEOUT:-21600}
ARB_ROSTER=${ARB_ROSTER:-0}
EVAL_ROSTERS_EFF=""
ROSTER_ARGS=()
if [ "$ARB_ROSTER" = 1 ]; then
  if is_arb_net "$D/nets/gen$g" && is_arb_net "$D/nets/gen$c"; then
    CP=${CHECK_PAIRS:-20}
    EVAL_ROSTERS_EFF="${EVAL_ROSTERS:-techline_var:2,random:2,classic:1}"
    CHUNK_PAIRS_DEFAULT=20
  else
    echo "  eval-rosters: legacy net in pair (gen $g vs champion gen $c); omitting --eval-rosters (classic-only)"
    CP=${CHECK_PAIRS:-16}
    CHUNK_PAIRS_DEFAULT=16
  fi
else
  CP=${CHECK_PAIRS:-16}
  CHUNK_PAIRS_DEFAULT=16
fi
if [ -n "$EVAL_ROSTERS_EFF" ]; then
  ROSTER_ARGS=(--eval-rosters "$EVAL_ROSTERS_EFF")
fi
EVAL_NECROS_EFF=""
NECRO_ARGS=()
if is_necro_net "$D/nets/gen$g" && is_necro_net "$D/nets/gen$c"; then
  if [ "${EVAL_NECROS:-}" != "none" ] && [ "${EVAL_NECROS:-}" != "0" ]; then
    EVAL_NECROS_EFF="${EVAL_NECROS:-sym_any:1,asym_any:6}"
    NECRO_ARGS=(--eval-necros "$EVAL_NECROS_EFF")
  fi
elif is_necro_net "$D/nets/gen$g" || is_necro_net "$D/nets/gen$c"; then
  echo "  eval-necros: legacy s18 net in pair (gen $g vs champion gen $c); omitting --eval-necros (basic-only)"
fi
EVAL_ADV_NECRO_SEL="${EVAL_ADV_NECRO_SEL:-0}"
EVAL_POINTS_TO_WIN="${EVAL_POINTS_TO_WIN:-1}"
NECRO_SEL_ARGS=()
if is_necro_sel_net "$D/nets/gen$g" && is_necro_sel_net "$D/nets/gen$c"; then
  if [ "$EVAL_ADV_NECRO_SEL" = 1 ]; then
    NECRO_SEL_ARGS=(--adv-necro-sel)
    if [ "$EVAL_POINTS_TO_WIN" -gt 1 ] 2>/dev/null; then
      NECRO_SEL_ARGS+=(--points-to-win "$EVAL_POINTS_TO_WIN")
    fi
  elif [ "$EVAL_POINTS_TO_WIN" -gt 1 ] 2>/dev/null; then
    NECRO_SEL_ARGS=(--points-to-win "$EVAL_POINTS_TO_WIN")
  fi
elif [ "$EVAL_ADV_NECRO_SEL" = 1 ]; then
  echo "  eval-necro-sel: legacy s18/s22 net in pair (gen $g vs champion gen $c); omitting --adv-necro-sel (1-point fallback)"
elif [ "$EVAL_POINTS_TO_WIN" -gt 1 ] 2>/dev/null; then
  NECRO_SEL_ARGS=(--points-to-win "$EVAL_POINTS_TO_WIN")
fi
mkdir -p "$D/explorer"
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
CHUNK_PAIRS_EFF=${CHUNK_PAIRS:-$CHUNK_PAIRS_DEFAULT}
if [ -n "${EVAL_BOOK:-}" ] && [ -f "$EVAL_BOOK" ]; then
  # Omit --opening-turns / --even-bid / --random-maps / --water-maps / --std-map-frac so steps-match uses the pre-screened book verbatim.
  OPEN_ARGS=(--openings "$EVAL_BOOK")
  if [ "$CP" -gt "$CHUNK_PAIRS_EFF" ]; then CHUNK_PAIRS_EFF=$CP; fi
fi
LATTICE_SESSIONS=${GATE_SESSIONS:-2} CHUNK_PAIRS="$CHUNK_PAIRS_EFF" MATCH_LOCKS=${MATCH_LOCKS:-gpu_match.lock} \
  timeout "$T" python3 "$S7/chunked_match.py" "$BIN" steps-match \
  --a "${VP}$D/nets/gen$g" --b "${VP}$D/nets/gen$c" \
  --pairs "$CP" --n1 "${EVAL_N1:-800}" --threads "${GATE_THREADS:-32}" \
  --seed $((g * 1000 + 17)) "${OPEN_ARGS[@]}" "${ROSTER_ARGS[@]}" "${NECRO_ARGS[@]}" "${NECRO_SEL_ARGS[@]}" "${TURN_CAP_ARGS[@]}" \
  --game-log "$D/explorer/eval$g.jsonl" > "$D/explorer/eval$g.log" 2>&1
rl=$(grep '^A score' "$D/explorer/eval$g.log")
read -r n a d < <(printf '%s\n' "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "${n:-0}" -gt 0 ] && sc=$(awk -v n="$n" -v a="$a" -v d="$d" 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="${n:-0} of $((2 * CP)) games, 4-gen gate"
if [ -n "$sc" ] && awk -v n="$n" -v a="$a" -v d="$d" -v m="${CHECK_GATE_MIN:-0.50}" 'BEGIN { s = (n > 0) ? (a + 0.5 * d) / n : 0; exit !(s > m) }'; then
  echo "$g" > "$D/champion"
  echo "  eval-gate: gen $g vs champion gen $c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  eval-gate: gen $g vs champion gen $c scored ${sc:-FAILED} ($what): champion stays ($(date +%T))"
fi
if [ -n "$EVAL_ROSTERS_EFF" ] && [ -f "$D/explorer/eval$g.jsonl" ]; then
  python3 -c '
import json, sys
by = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    r = g.get("roster", "classic")
    w = g.get("winner", 0)
    af = g.get("a_first", True)
    st = by.setdefault(r, [0, 0, 0])
    if w in (1, 2):
        if (w == 1) == af:
            st[0] += 1
        else:
            st[1] += 1
    else:
        st[2] += 1
parts = []
for k in ("techline_var", "random", "classic", "asym4", "catalog"):
    if k in by:
        a, b, d = by[k]
        n = a + b + d
        if n > 0:
            parts.append(f"{k} {(a + 0.5 * d) / n:.3f} ({n}g: {a}-{b}-{d})")
if parts:
    print("  eval-rosters:", " | ".join(parts))
' "$D/explorer/eval$g.jsonl" || true
fi
if [ -n "$EVAL_NECROS_EFF" ] && [ -f "$D/explorer/eval$g.jsonl" ]; then
  python3 -c '
import json, sys
by = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    necros = g.get("necros", ["basic", "basic"])
    af = g.get("a_first", True)
    a_necro = necros[0] if af else necros[1]
    w = g.get("winner", 0)
    adj = bool(g.get("adjudicated", False))
    st = by.setdefault(a_necro, [0, 0, 0, 0])
    if w in (1, 2):
        if (w == 1) == af:
            st[0] += 1
        else:
            st[1] += 1
    else:
        st[2] += 1
    if adj:
        st[3] += 1
parts = []
for k in ("basic", "arcane", "zombie", "deadly", "ranged", "flurry", "mounted"):
    if k in by:
        a, b, d, adj = by[k]
        n = a + b + d
        if n > 0:
            parts.append(f"{k} {(a + 0.5 * d) / n:.3f} ({n}g: {a}-{b}-{d}, adj {100.0 * adj / n:.0f}%)")
if parts:
    print("  eval-necros:", " | ".join(parts))
' "$D/explorer/eval$g.jsonl" || true
fi
