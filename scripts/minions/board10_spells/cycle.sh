#!/bin/bash
# board10_spells (Spell Era gen s1 cycle script):
# Isolated 10x10 Spell-Era training loop generating `gens1, gens2, ...` from seed net `nets/gens0`
# (warm-started from a frozen board10 s36/k73/d15 champion via `python/upgrade_to_spells.py`).
# NEVER touches live `scripts/minions/board10` or `data/models/minions/board10`!
# Stop gracefully between generations: `touch $D/STOP`.
set -uo pipefail
cd /home/matir/playground
if [ -f scripts/ort-env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/ort-env.sh > /dev/null
fi
export MINIONS_N=10
D=${D:-data/models/minions/board10_spells}
S=${S:-scripts/minions/board10_spells}
PY=${PY:-python/.venv/bin/python}
BIN=${BIN:-$D/bin/minions-engine.spells}
SPELLS_WAVE=${SPELLS_WAVE:-1}
SPELL_DETS_EVAL=${SPELL_DETS_EVAL:-4}
LR=${LR:-1.5e-4}
EPOCHS=${EPOCHS:-0.5}
WINDOW=${WINDOW:-8}
MIN_WINDOW=${MIN_WINDOW:-2}
DATA_MIN_GEN=${DATA_MIN_GEN:-1}
T1_ARCH=${T1_ARCH:-pos:128x10}
T2_ARCH=${T2_ARCH:-48x6}
CHAIN=${CHAIN:-1}
SP_CHAMP=${SP_CHAMP:-0}
KEEP_DATA=${KEEP_DATA:-12}
KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
OPT_PERSIST=${OPT_PERSIST:-1}
START_MEAN=${START_MEAN:-0}
VPRIOR=${VPRIOR:-100}
ROSTER_MIX=${ROSTER_MIX:-techline_var:0.45,random:0.40,classic:0.10,asym4:0.05}
NECRO_MIX=${NECRO_MIX:-sym_any:1,asym_any:6}
NECRO_PICK_START_PROB=${NECRO_PICK_START_PROB:-0.25}
OPENINGS_FILE="${OPENINGS_FILE:-$D/openings_spells.bin}"
CARRYOVER_FILE="${CARRYOVER_FILE:-$D/carryover_spells.bin}"
GEN_FLAGS=${GEN_FLAGS:-}
OPEN_FLAGS=${OPEN_FLAGS:-}
SEARCH_FLAGS=${SEARCH_FLAGS:-}
T2_RECORDS=${T2_RECORDS:-}
LEARN_FLAGS=${LEARN_FLAGS:---norm bn --gpool --gpool-se --vhead-res --kid-move-gather --energy-arch conv3x3_pool --energy-target pairwise_ver --energy-tau 0.05 --energy-detach --energy-pair-rel --energy-within-fate-weight 0.3 --energy-within-fate-dq 0.006 --energy-strat-top 32 --energy-max-gens ${ENERGY_MAX_GENS} --t2-per-record-norm --hash-holdout --holdout-energy-max 512 --skip-holdout-before --swa-start 0.5 --adam-no-decay-1d --outcome-discount --t1-node --amp bf16}

export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-2147483648}

mkdir -p "$D/data" "$D/nets" "$D/explorer"
rm -f "$D/gate.lock" "$D/evals.lock" "$D/training.busy" "$D/gate.busy"

if [ ! -x "$BIN" ]; then
  echo "missing executable binary: $BIN (stage spell-era minions-engine binary to $BIN)" >&2
  exit 1
fi

is_spells_net() {  # returns 0 iff net dir $1 is an s50/k98 spells net
  local d=$1 f
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -qE '"spells_enabled"[[:space:]]*:[[:space:]]*true|"lv_slots"[[:space:]]*:[[:space:]]*98([^0-9]|$)' "$f" && return 0
  done
  return 1
}

if [ ! -f "$D/nets/gens0/meta.json" ]; then
  echo "missing seed net: $D/nets/gens0/meta.json" >&2
  echo "Warm-start gens0 from a frozen board10 s36/k73 champion first:" >&2
  echo "  CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_to_spells.py --src data/models/minions/board10/nets/gen<CHAMP> --dst $D/nets/gens0 --verify" >&2
  exit 1
fi
if ! is_spells_net "$D/nets/gens0"; then
  echo "ERROR: $D/nets/gens0 is not an s50/k98 spells checkpoint (missing spells_enabled=true / lv_slots=98)" >&2
  exit 1
fi

champ() { cat "$D/champion" 2>/dev/null || echo 0; }
base() {
  if [ "${CHAIN:-1}" = 1 ] && [ -f "$D/chain" ]; then
    cat "$D/chain"
  else
    champ
  fi
}

[ -f "$D/champion" ] || echo 0 > "$D/champion"
if [ "${CHAIN:-1}" = 1 ] && [ ! -f "$D/chain" ]; then
  champ > "$D/chain"
fi

if [ -z "${START:-}" ]; then
  START=1
  for g in $(ls "$D/data" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    [ -f "$D/data/gens$g/DONE" ] && START=$((g + 1))
  done
  b_init=$(base)
  if [[ "$b_init" =~ ^[0-9]+$ ]] && [ -f "$D/nets/gens$b_init/meta.json" ] && [ $((b_init + 1)) -gt "$START" ]; then
    START=$((b_init + 1))
  fi
fi
gen=$START
POOL="$OPENINGS_FILE"

pool_size() {
  [ -f "$POOL" ] || { echo 0; return; }
  python3 -c '
import os, struct, sys
p = sys.argv[1]
sz = os.path.getsize(p)
if sz < 8:
    print(0)
    sys.exit(0)
with open(p, "rb") as f:
    h = f.read(12)
rec = struct.unpack("<I", h[4:8])[0]
if h[:4] != b"MOPN":
    print(0)
elif rec == 0 and sz >= 12:
    print(struct.unpack("<I", h[8:12])[0])
else:
    print((sz - 8) // rec if rec > 0 else 0)
' "$POOL"
}

CURR=$D/curriculum
[ -f "$CURR" ] || echo "${OPEN_MEDIAN:-6} ${LEFT_MEDIAN:-6} 0" > "$CURR"
curr_flags() {
  local o l s
  read -r o l s < "$CURR"
  if [ "${FULL_GAMES:-1}" = 1 ]; then
    echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --open-turns-zero-frac ${OPEN_ZERO:-0.1} --open-money-jitter ${OPEN_MONEY:-1}"
    return
  fi
  echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --turns-left-median $l"
}

refill() {  # refill <net_num> <cap>
  local t
  t=$(date +%s)
  # shellcheck disable=SC2086
  $BIN lattice-gen --out "$D/data/refill" --onnx "$D/nets/gens$1" --start-turn-mean "$START_MEAN" --seed "$RANDOM" \
    --pool "$POOL" --refill-to "$2" \
    --arb-roster --roster-mix "$ROSTER_MIX" --necro-mix "$NECRO_MIX" --adv-necro-sel \
    --spells-wave "$SPELLS_WAVE" $OPEN_FLAGS $(curr_flags) > "$D/data/refill.log" 2>&1 \
    || { echo "  pool refill failed"; tail -3 "$D/data/refill.log"; }
  rm -rf "$D/data/refill"
  echo "  pool refilled to $(pool_size) (cap $2) in $(($(date +%s) - t))s with gens$1"
}

train_gen() {  # train_gen <g>: train gens<g> from gens<base> on last WINDOW compatible spell gens
  local g=$1 data="" w try prev="$D/nets/gens$(base)"
  local wave_marker="SPELLS_W${SPELLS_WAVE}"
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt "${DATA_MIN_GEN:-1}" ] && continue
    [ -f "$D/data/gens$w/DONE" ] || continue
    [ -f "$D/data/gens$w/$wave_marker" ] || continue
    data="$data $D/data/gens$w"
  done
  local have
  have=$(echo "$data" | wc -w)
  if [ "$have" -lt "${MIN_WINDOW:-2}" ]; then
    echo "=== gens$g: $have of ${MIN_WINDOW} generations of $wave_marker data: no training, copying gens$(base) ($(date +%T))"
    if [ "$prev" != "$D/nets/gens$g" ]; then
      rm -rf "$D/nets/gens$g"
      cp -r "$prev" "$D/nets/gens$g"
      touch "$D/nets/gens$g/COPY"
    fi
    return 0
  fi
  echo "=== gens$g: train on$data ($(date +%T))"
  touch "$D/training.busy"
  local ok=0
  local opt_args=()
  if [ "${OPT_PERSIST:-1}" = 1 ] && [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  for try in 1 2; do
    # shellcheck disable=SC2086
    if $PY python/minions_lattice_learner.py --data $data \
      --arb-roster --spells-enabled \
      --t0 "$prev/t0.pt" --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${opt_args[@]}" --out "$D/nets/gens$g.tmp" --epochs "$EPOCHS" --lr "$LR" --seed "$g" \
      --t1-batch "${T1_BATCH:-256}" $LEARN_FLAGS > "$D/nets/gens$g.train.log" 2>&1; then
      ok=1
      break
    fi
    echo "train failed (try $try)"; tail -5 "$D/nets/gens$g.train.log"
    [ "$try" = 2 ] && break
    sleep 30
  done
  rm -f "$D/training.busy"
  [ "$ok" = 1 ] || return 1
  rm -rf "$D/nets/gens$g"
  mv "$D/nets/gens$g.tmp" "$D/nets/gens$g"
  [ "${CHAIN:-1}" = 1 ] && echo "$g" > "$D/chain"
  grep -E '^(t2:|holdout|fixed_holdout|grad_norm:|\[opt-init\])' "$D/nets/gens$g.train.log" | sed 's/^/  /'
}

prune_trt_caches() {
  local cur=$1 keep=${KEEP_TRT_CACHES:-4}
  local c_champ c_chain c_eval old
  c_champ=$(champ)
  c_chain=$(cat "$D/chain" 2>/dev/null || true)
  c_eval=$(cat "$D/evals.lock" 2>/dev/null || true)
  for old in $(ls "$D/nets" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    [ "$old" -le $((cur - keep)) ] || continue
    [ "$old" = "$c_champ" ] && continue
    [ -n "$c_chain" ] && [ "$old" = "$c_chain" ] && continue
    [ -n "$c_eval" ] && [ "$old" = "$c_eval" ] && continue
    rm -rf "$D/nets/gens$old/"*.trt_cache
  done
}

while [ ! -f "$D/STOP" ]; do
  sp=$(base)
  [ "${SP_CHAMP:-0}" = 1 ] && sp=$(champ)
  if [ ! -f "$D/nets/gens$sp/meta.json" ]; then
    echo "missing $D/nets/gens$sp/meta.json" >&2
    exit 1
  fi
  if ! is_spells_net "$D/nets/gens$sp"; then
    echo "ERROR: $D/nets/gens$sp is not an s50/k98 spells net" >&2
    exit 1
  fi
  echo "=== gens$gen: generate with gens$sp (champion gens$(champ), spells_wave=$SPELLS_WAVE) ($(date +%T))"
  POOL_ARGS=()
  if [ "${FROM_START:-0}" != 1 ]; then
    if [ ! -f "$POOL" ] || [ "$(cat "$POOL.curr" 2>/dev/null || true)" != "$(curr_flags)" ]; then
      rm -f "$POOL"
      refill "$sp" "${POOL_MIN:-6144}"
      curr_flags > "$POOL.curr"
    fi
    POOL_ARGS=(--pool "$POOL")
  fi
  CO_FILE="$CARRYOVER_FILE"
  CO_NEXT="$D/data/gens$gen/carryover.next"
  CARRYOVER_ARGS=()
  if [ "${CARRYOVER:-0}" = 1 ]; then
    if [ "$gen" -gt 1 ] && [ -f "$D/data/gens$((gen - 1))/DONE" ] && [ -f "$D/data/gens$((gen - 1))/carryover.next" ]; then
      mv -f "$D/data/gens$((gen - 1))/carryover.next" "$CO_FILE"
    fi
    CARRYOVER_ARGS=(--carryover-in "$CO_FILE" --carryover-out "$CO_NEXT")
  fi
  for try in 1 2; do
    rm -rf "$D/data/gens$gen"
    # shellcheck disable=SC2086
    $BIN lattice-gen --out "$D/data/gens$gen" --onnx "$D/nets/gens$sp" --secs "${GEN_SECS:-0}" --start-turn-mean "$START_MEAN" \
      --seed $((20000 + gen)) "${POOL_ARGS[@]}" "${CARRYOVER_ARGS[@]}" \
      --n1 "${N1:-800}" --n2 "${N2:-20}" $T2_RECORDS --lview --value-prior-tau "$VPRIOR" \
      --arb-roster --roster-mix "$ROSTER_MIX" --necro-mix "$NECRO_MIX" \
      --adv-necro-sel --necro-pick-start-prob "$NECRO_PICK_START_PROB" \
      --spells-wave "$SPELLS_WAVE" $GEN_FLAGS $(curr_flags) $SEARCH_FLAGS > "$D/data/gens$gen.log" 2>&1
    st=$?
    ls "$D/data/gens$gen/t2/chunk_"*.bin > /dev/null 2>&1 && [ "$st" = 0 ] && break
    echo "generation failed (status $st, try $try)"; tail -5 "$D/data/gens$gen.log"
    [ "$try" = 2 ] && exit 1
    sleep 60
  done
  touch "$D/data/gens$gen/LVIEW_V2" "$D/data/gens$gen/ARB24" "$D/data/gens$gen/SPELLS_W${SPELLS_WAVE}" "$D/data/gens$gen/DONE"
  if [ "${CARRYOVER:-0}" = 1 ] && [ -f "$CO_NEXT" ]; then
    mv -f "$CO_NEXT" "$CO_FILE"
  fi
  grep -E '^  [0-9]+s:' "$D/data/gens$gen.log" | tail -1 || true
  grep -E '^  carryover(:| saved:)' "$D/data/gens$gen.log" || true
  grep -E '^  tier-2 phase [0-9]+s:' "$D/data/gens$gen.log" | tail -1 || true
  echo "  data: $(du -sh "$D/data/gens$gen" | cut -f1)"
  if [ "${FROM_START:-0}" != 1 ]; then
    games=$(grep -E '^  [0-9]+s: games' "$D/data/gens$gen.log" | tail -1 | sed 's/.*games \([0-9]*\).*/\1/' || true)
    cap=$((${POOL_GENS:-20} * ${games:-0}))
    [ "$cap" -lt "${POOL_MIN:-6144}" ] && cap=${POOL_MIN:-6144}
    left=$(pool_size)
    echo "  pool: $left left of cap $cap"
    if [ "$left" -lt $((cap / 2)) ]; then
      refill "$sp" "$cap"
      curr_flags > "$POOL.curr"
    fi
  fi
  train_gen "$gen" || exit 1
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/gens$old"
    elif [ "${ENERGY_MAX_GENS:-4}" -gt 0 ] && [ "$old" -le $((gen - ENERGY_MAX_GENS)) ] && [ -d "$D/data/gens$old/t1e" ]; then
      rm -rf "$D/data/gens$old/t1e"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done
echo "=== stopped ($(date '+%m-%d %T'))"
