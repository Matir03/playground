#!/bin/bash
# eval_match.sh <gen>: 4-gen promoting champion gate for board10_spells (`gens<g>` vs champion `gens<c>`).
# Runs CHECK_PAIRS (default 20 pairs = 40 games) via chunked_match.py + steps-match with
# `--spells-wave "$SPELLS_WAVE"` and `--spells-det-k "$SPELLS_DET_K"`.
# Logs games to $D/explorer/evals<g>.jsonl and raw output to $D/explorer/evals<g>.log;
# promotes $D/champion at > CHECK_GATE_MIN (default 0.50).
# Needs BIN and VP (cycle.sh passes them; standalone defaults provided).
# NEVER touches data/models/minions/board10/ or scripts/minions/board10/!
set -uo pipefail
cd /home/matir/playground

D=${D:-data/models/minions/board10_spells}
S7=${S7:-scripts/minions/lattice537}
BIN=${BIN:-$D/bin/minions-engine.spells}
SPELLS_WAVE=${SPELLS_WAVE:-6}
SPELLS_RULES_TAG=${SPELLS_RULES_TAG:-w43}
SPELLS_DET_K=${SPELLS_DET_K:-${SPELL_DETS_EVAL:-4}}
SPELLS_C_CH1=${SPELLS_C_CH1:-2.5}
SPELLS_ALPHA_CH1=${SPELLS_ALPHA_CH1:-0.5}
SPELLS_C_CH=${SPELLS_C_CH:-1.0}
SPELLS_ALPHA_CH=${SPELLS_ALPHA_CH:-0.5}
SPELLS_CHANCE_MERGE=${SPELLS_CHANCE_MERGE:-1}
SPELL_SETTLE_MUTANT=${SPELL_SETTLE_MUTANT:-1}
if [ -z "${VP:-}" ]; then
  if [ "$SPELLS_C_CH1" != 0 ] && [ "$SPELLS_C_CH1" != "0.0" ]; then
    VP="pw=16/0.5:t1x=cch1=${SPELLS_C_CH1}+ach1=${SPELLS_ALPHA_CH1}+cch=${SPELLS_C_CH}+ach2=${SPELLS_ALPHA_CH}+chm=${SPELLS_CHANCE_MERGE}+smut=${SPELL_SETTLE_MUTANT}:vprior=100:"
  else
    VP="pw=16/0.5:vprior=100:"
  fi
fi
OOM_ADJ=${OOM_ADJ:-300}
export TMPDIR="${TMPDIR:-$D/tmp}"

for _kv in "D:$D" "TMPDIR:$TMPDIR"; do
  _k=${_kv%%:*} _v=${_kv#*:}
  _rp=$(realpath -m -- "$_v" 2>/dev/null || echo "$_v")
  case "$_rp" in
    /home/matir/playground/data/models/minions/board10|/home/matir/playground/data/models/minions/board10/*)
      echo "ERROR: $_k ($_v -> $_rp) must not target live data/models/minions/board10" >&2
      exit 1
      ;;
  esac
done

if [ -f scripts/ort-env.sh ] && [ -z "${ORT_DYLIB_PATH:-}" ]; then
  # shellcheck disable=SC1091
  source scripts/ort-env.sh > /dev/null
fi

export MINIONS_N=10
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
export STEPS_HANDOFF_BUDGET=${STEPS_HANDOFF_BUDGET:-64}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export STEPS_INC=${STEPS_INC:-1}
export STEPS_DP_REALIZE=${STEPS_DP_REALIZE:-1}
export LATTICE_STATIC_TRT=${LATTICE_STATIC_TRT:-1}
export LATTICE_CG1_BOARD="${LATTICE_CG1_BOARD:-16,32,64,128}"
export LATTICE_CG1_WORLD="${LATTICE_CG1_WORLD:-32,64,128,256}"
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SPAWN_INHERIT=${LATTICE_SPAWN_INHERIT:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export LATTICE_T1_GATHER_US=${LATTICE_T1_GATHER_US:-0}
export LATTICE_CUDA_SYNC=${LATTICE_CUDA_SYNC:-yield}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-2147483648}
export LATTICE_EVICT=${LATTICE_EVICT:-3}

g=${1:?usage: eval_match.sh <gen_num>}
c=$(cat "$D/champion" 2>/dev/null || echo 0)
[ -f "$D/nets/gens$g/COPY" ] && exit 0
if [ ! -f "$D/nets/gens$g/meta.json" ]; then
  echo "  eval: gens$g skipped (missing candidate gens$g)"
  exit 0
fi
if [ ! -f "$D/nets/gens$c/meta.json" ]; then
  echo "  eval: gens$g skipped (missing champion gens$c)"
  exit 0
fi
if [ "$g" = "$c" ]; then
  echo "  eval: gens$g skipped (already champion)"
  exit 0
fi

is_spells_net() {
  local d=$1 wave=${2:-$SPELLS_WAVE}
  python3 - "$d" "$wave" <<'EOF'
import json, os, sys
d, wave = sys.argv[1], int(sys.argv[2])
files = [os.path.join(d, fn) for fn in ("meta.json", "lattice.json") if os.path.isfile(os.path.join(d, fn))]
if not files:
    sys.exit(1)
req_full = wave >= 3
for fp in files:
    with open(fp) as f:
        j = json.load(f)
    if not (j.get("arb_roster") and j.get("spells_enabled") and j.get("n_global_scalars") == 50):
        sys.exit(1)
    ls, du, dur, fl = j.get("lv_slots"), j.get("d_unit"), j.get("dur_feat_dim"), j.get("flags_dim")
    if req_full and not (ls == 104 and du == 20 and dur == 21 and fl == 8):
        sys.exit(1)
    if not req_full and not (ls in (98, 104) and du in (16, 20) and dur in (10, 21) and fl in (6, 8)):
        sys.exit(1)
EOF
}

if ! is_spells_net "$D/nets/gens$g" "$SPELLS_WAVE" || ! is_spells_net "$D/nets/gens$c" "$SPELLS_WAVE"; then
  echo "  eval: gens$g vs gens$c skipped (schema incompatible with SPELLS_WAVE=$SPELLS_WAVE)" >&2
  exit 1
fi

run_oom() {
  if [ "${OOM_ADJ:-300}" != 0 ] && command -v choom > /dev/null 2>&1; then
    choom -n "+${OOM_ADJ#\+}" -- "$@"
  else
    "$@"
  fi
}

T=${GATE_TIMEOUT:-21600}
CP=${CHECK_PAIRS:-20}
CHUNK_PAIRS_EFF=${CHUNK_PAIRS:-20}
EVAL_ROSTERS_EFF="${EVAL_ROSTERS:-techline_var:2,random:2,classic:1}"
ROSTER_ARGS=()
if [ -n "$EVAL_ROSTERS_EFF" ] && [ "$EVAL_ROSTERS_EFF" != "none" ]; then
  ROSTER_ARGS=(--eval-rosters "$EVAL_ROSTERS_EFF")
fi

if [ "$SPELLS_WAVE" -ge 3 ]; then
  EVAL_NECROS_DEFAULT="sym_any:1,asym_any:8"
else
  EVAL_NECROS_DEFAULT="sym_any:1,asym_any:6"
fi
EVAL_NECROS_EFF=""
NECRO_ARGS=()
if [ "${EVAL_NECROS:-$EVAL_NECROS_DEFAULT}" != "none" ] && [ "${EVAL_NECROS:-$EVAL_NECROS_DEFAULT}" != "0" ]; then
  EVAL_NECROS_EFF="${EVAL_NECROS:-$EVAL_NECROS_DEFAULT}"
  NECRO_ARGS=(--eval-necros "$EVAL_NECROS_EFF")
fi

EVAL_ADV_NECRO_SEL="${EVAL_ADV_NECRO_SEL:-0}"
EVAL_POINTS_TO_WIN="${EVAL_POINTS_TO_WIN:-1}"
NECRO_SEL_ARGS=()
if [ "$EVAL_ADV_NECRO_SEL" = 1 ]; then
  NECRO_SEL_ARGS+=(--adv-necro-sel)
fi
if [ "$EVAL_POINTS_TO_WIN" -gt 1 ] 2>/dev/null; then
  NECRO_SEL_ARGS+=(--points-to-win "$EVAL_POINTS_TO_WIN")
fi

mkdir -p "$D/explorer" "$TMPDIR"
RANDOM_MAPS="${RANDOM_MAPS:-1}"
WATER_MAPS="${WATER_MAPS:-1}"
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
TURN_CAP="${TURN_CAP:-50}"
TURN_CAP_ARGS=()
if [ "$TURN_CAP" != 30 ]; then
  TURN_CAP_ARGS=(--turn-cap "$TURN_CAP")
fi
# Note: if EVAL_BOOK is explicitly set, ensure it was generated under SPELLS_RULES_TAG (default w43).
if [ -n "${EVAL_BOOK:-}" ] && [ -f "$EVAL_BOOK" ]; then
  OPEN_ARGS=(--openings "$EVAL_BOOK")
  if [ "$CP" -gt "$CHUNK_PAIRS_EFF" ]; then CHUNK_PAIRS_EFF=$CP; fi
fi

run_oom env LATTICE_SESSIONS="${GATE_SESSIONS:-2}" CHUNK_PAIRS="$CHUNK_PAIRS_EFF" MATCH_LOCKS="${MATCH_LOCKS:-gpu_match.lock}" \
  timeout "$T" python3 "$S7/chunked_match.py" "$BIN" steps-match \
  --a "${VP}$D/nets/gens$g" --b "${VP}$D/nets/gens$c" \
  --pairs "$CP" --n1 "${EVAL_N1:-400}" --threads "${GATE_THREADS:-32}" \
  --seed $((g * 1000 + 317)) \
  --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
  "${OPEN_ARGS[@]}" "${ROSTER_ARGS[@]}" "${NECRO_ARGS[@]}" "${NECRO_SEL_ARGS[@]}" "${TURN_CAP_ARGS[@]}" \
  --game-log "$D/explorer/evals$g.jsonl" > "$D/explorer/evals$g.log" 2>&1 || true

rl=$(grep '^A score' "$D/explorer/evals$g.log" || true)
read -r n a d < <(printf '%s\n' "$rl" | sed -n 's/.* over \([0-9]*\) games (A wins \([0-9]*\), B wins [0-9]*, draws \([0-9]*\)).*/\1 \2 \3/p' \
  | awk '{n += $1; a += $2; d += $3} END {print n + 0, a + 0, d + 0}')
sc=""
[ "${n:-0}" -gt 0 ] && sc=$(awk -v n="$n" -v a="$a" -v d="$d" 'BEGIN {printf "%.3f", (a + 0.5 * d) / n}')
what="${n:-0} of $((2 * CP)) games, 4-gen gate (w${SPELLS_WAVE}/${SPELLS_RULES_TAG}/k${SPELLS_DET_K})"
if [ -n "$sc" ] && awk -v n="$n" -v a="$a" -v d="$d" -v m="${CHECK_GATE_MIN:-0.50}" 'BEGIN { s = (n > 0) ? (a + 0.5 * d) / n : 0; exit !(s > m) }'; then
  echo "$g" > "$D/champion"
  echo "  eval-gate: gens$g vs champion gens$c scored $sc ($what): NEW CHAMPION ($(date +%T))"
else
  echo "  eval-gate: gens$g vs champion gens$c scored ${sc:-FAILED} ($what): champion stays ($(date +%T))"
fi

if [ -n "$EVAL_ROSTERS_EFF" ] && [ -f "$D/explorer/evals$g.jsonl" ]; then
  python3 - "$D/explorer/evals$g.jsonl" <<'EOF' || true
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
EOF
fi

if [ -n "$EVAL_NECROS_EFF" ] && [ -f "$D/explorer/evals$g.jsonl" ]; then
  python3 - "$D/explorer/evals$g.jsonl" <<'EOF' || true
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
for k in ("basic", "arcane", "zombie", "deadly", "ranged", "flurry", "mounted", "mana", "terrain"):
    if k in by:
        a, b, d, adj = by[k]
        n = a + b + d
        if n > 0:
            parts.append(f"{k} {(a + 0.5 * d) / n:.3f} ({n}g: {a}-{b}-{d}, adj {100.0 * adj / n:.0f}%)")
if parts:
    print("  eval-necros:", " | ".join(parts))
EOF
fi
