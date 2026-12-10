#!/bin/bash
# board10 (2026-11-10, upgraded 2026-11-28 to V2 + Section 5 + 4-gen evals + 12-gen championship gates):
# Minions on the full game's 10x10 board (cargo feature board10: ten graveyards, eight to win, necromancers c2/h7).
# Loop: generate with newest chain net (or champion if SP_CHAMP=1) -> train on last WINDOW compatible gens
# (clean V1/V2 isolation via LVIEW_V2 marker, DATA_MIN_GEN, MIN_WINDOW) -> periodic eval every CHECK_EVERY (4) gens
# (eval_match.sh: 32g vs champion, promotes at > CHECK_GATE_MIN=0.50; separate 12-gen gate disabled by default: GATE_EVERY=0).
# Self-play, training, and synchronous evals/gates (GATE_SYNC=1)
# never share the GPU.
# Stop: touch $D/STOP (checked between generations). Launch via start_cycle.sh.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null
export MINIONS_N=10
D=data/models/minions/board10
S=scripts/minions/board10
S7=scripts/minions/lattice537
PY=python/.venv/bin/python
BIN=${BIN:-$D/bin/minions-engine.cycle}
LR=${LR:-1.5e-4}
EPOCHS=${EPOCHS:-0.5}
WINDOW=${WINDOW:-8}
MIN_WINDOW=${MIN_WINDOW:-2}
DATA_MIN_GEN=${DATA_MIN_GEN:-0}
T1_ARCH=${T1_ARCH:-pos:128x10}
T2_ARCH=${T2_ARCH:-32x4}
GATE_EVERY=${GATE_EVERY:-0}
CHECK_EVERY=${CHECK_EVERY:-4}
GATE_SYNC=${GATE_SYNC:-1}
CHAIN=${CHAIN:-1}
SP_CHAMP=${SP_CHAMP:-0}
KEEP_DATA=${KEEP_DATA:-12}
KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
OPT_PERSIST=${OPT_PERSIST:-1}
START_MEAN=${START_MEAN:-0}
VPRIOR=${VPRIOR:-100}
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
  echo "missing executable binary: $BIN (stage target-b10/prod/minions-engine to $D/bin/minions-engine.cycle)"
  exit 1
fi
if [ ! -f "$D/nets/gen0/meta.json" ]; then
  echo "=== gen 0: random init ($T1_ARCH, tier 2 $T2_ARCH) ($(date +%T))"
  $PY python/minions_lattice_learner.py --export-only --t1-arch "$T1_ARCH" --arch "$T2_ARCH" $LEARN_FLAGS --out "$D/nets/gen0" > "$D/nets/gen0.train.log" 2>&1 \
    || { tail "$D/nets/gen0.train.log"; exit 1; }
fi
is_lview_v2_net() {  # returns 0 iff net dir $1 has "lview_v2": true in meta.json or lattice.json
  local d=$1 f
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -q '"lview_v2"[[:space:]]*:[[:space:]]*true' "$f" && return 0
  done
  return 1
}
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
export ARB_ROSTER=${ARB_ROSTER:-0}
ROSTER_MIX=${ROSTER_MIX:-techline_var:0.45,random:0.40,classic:0.10,asym4:0.05}
NECRO_MIX_DEFAULT="sym_any:1,asym_any:6"
NECRO_MIX="${NECRO_MIX:-}"
NECRO_PICK_START_PROB_DEFAULT="0.25"
ADV_NECRO_SEL="${ADV_NECRO_SEL:-}"
NECRO_PICK_START_PROB="${NECRO_PICK_START_PROB:-}"
champ() { cat "$D/champion" 2>/dev/null || echo 110; }
base() {
  if [ "${CHAIN:-1}" = 1 ] && [ -f "$D/chain" ]; then
    cat "$D/chain"
  else
    champ
  fi
}
if [ "${CHAIN:-1}" = 1 ] && [ ! -f "$D/chain" ]; then
  b_seed=$(champ)
  if [[ "$b_seed" =~ ^[0-9]+$ ]] && [ -f "$D/nets/gen$b_seed/meta.json" ]; then
    echo "$b_seed" > "$D/chain"
    [ -f "$D/champion" ] || echo "$b_seed" > "$D/champion"
  fi
fi
if [ -z "$START" ]; then
  START=1
  for g in $(ls "$D/data" | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    [ -f "$D/data/gen$g/DONE" ] && START=$((g + 1))
  done
  # Resuming from a freshly prepared seed net (e.g. nets/gen110 via chain or champion while last DONE data is gen109):
  # advance START to base + 1 so new data/COPY never collides with or overwrites the seed net generation.
  b_init=$(base)
  if [[ "$b_init" =~ ^[0-9]+$ ]] && [ -f "$D/nets/gen$b_init/meta.json" ] && [ $((b_init + 1)) -gt "$START" ]; then
    START=$((b_init + 1))
  fi
fi
gen=$START
if [ "$ARB_ROSTER" = 1 ]; then
  OPENINGS_FILE="${OPENINGS_FILE:-$D/openings_arb24.bin}"
  CARRYOVER_FILE="${CARRYOVER_FILE:-$D/carryover_arb24.bin}"
  VARS_DIR="${VARS_DIR:-$D/vars_arb24}"
else
  OPENINGS_FILE="${OPENINGS_FILE:-$D/openings.bin}"
  CARRYOVER_FILE="${CARRYOVER_FILE:-$D/carryover.bin}"
  VARS_DIR="${VARS_DIR:-$D/vars}"
fi
POOL="$OPENINGS_FILE"
pool_size() {  # Exact opening count using the u32 record size in MOPN header bytes 4..8 (267B/235B on 10x10, 165B/133B on 7x7).
  [ -f "$POOL" ] || { echo 0; return; }
  python3 -c '
import os, struct, sys
p = sys.argv[1]
sz = os.path.getsize(p)
if sz < 8:
    print(0)
    sys.exit(0)
with open(p, "rb") as f:
    h = f.read(8)
rec = struct.unpack("<I", h[4:8])[0]
print((sz - 8) // rec if h[:4] == b"MOPN" and rec > 0 else 0)
' "$POOL"
}
# Curriculum ($D/curriculum holds "<opening depth median> <turns-left median> <gen of last step>"):
# board10 reached its final distribution at gen 64 (median 6, FULL_GAMES=1, 10% depth-0, money jitter +-4).
CURR=$D/curriculum
[ -f "$CURR" ] || echo "${OPEN_MEDIAN:-6} ${LEFT_MEDIAN:-6} 0" > "$CURR"
curr_flags() {
  local o l s; read -r o l s < "$CURR"
  if [ "${FULL_GAMES:-1}" = 1 ]; then
    echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --open-turns-zero-frac ${OPEN_ZERO:-0.1} --open-money-jitter ${OPEN_MONEY:-1}"
    return
  fi
  echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --turns-left-median $l"
}
curr_desc() {
  local o l s; read -r o l s < "$CURR"
  if [ "${FULL_GAMES:-1}" = 1 ]; then
    echo "opening depth median $o, real 30-turn games"
  else
    echo "opening depth median $o, turns left median $l"
  fi
}
curr_step() {  # curr_step <g>: after gen g trained
  local g=$1 o l s ex
  [ -f "$D/nets/gen$g.train.log" ] || return 0
  read -r o l s < "$CURR"
  ex=$(grep '^holdout after' "$D/nets/gen$g.train.log" | sed 's/^holdout after: //' | python3 -c "import sys,json; h=json.load(sys.stdin); print(h.get('t1_excess', h.get('t1_bce_excess', 1)))" 2>/dev/null)
  [ -z "$ex" ] && return 0
  if [ $((g - s)) -ge ${CURR_EVERY:-2} ] && python3 -c "import sys; sys.exit(0 if $ex < ${CURR_MAX_EXCESS:-0.01} else 1)" \
     && { [ "$o" -gt ${OPEN_MIN:-6} ] || { [ "${FULL_GAMES:-1}" != 1 ] && [ "$l" -lt ${LEFT_MAX:-18} ]; }; }; then
    [ "$o" -gt ${OPEN_MIN:-6} ] && o=$((o - 1))
    [ "${FULL_GAMES:-1}" != 1 ] && [ "$l" -lt ${LEFT_MAX:-18} ] && l=$((l + 1))
    echo "$o $l $g" > "$CURR"
    echo "  curriculum: t1_excess $ex -> $(curr_desc) (from gen $((g + 1)))"
  else
    echo "  curriculum: t1_excess $ex, holding $(curr_desc) (last step at gen $s)"
  fi
  if [ ! -f "$CURR.done" ] && [ "$o" -le ${OPEN_MIN:-6} ] && { [ "${FULL_GAMES:-1}" = 1 ] || [ "$l" -ge ${LEFT_MAX:-18} ]; }; then
    echo $((g + 1)) > "$CURR.done"
    echo "  curriculum: final medians from gen $((g + 1))"
  fi
}
VP=$([ "$VPRIOR" != 0 ] && echo "vprior=$VPRIOR:")
VP="${PW_SPEC-pw=16/0.5:}$VP"
gate_gen() { BIN=$BIN VP=$VP bash "$S/gate.sh" "$1"; }
check_gen() { BIN=$BIN VP=$VP bash "$S/eval_match.sh" "$1"; }
refill() {  # refill <net> <cap>
  local t=$(date +%s)
  local arb_open_args=()
  if { [ "$ARB_ROSTER" = 1 ] || is_arb_net "$D/nets/gen$1"; } && [[ " $OPEN_FLAGS " != *" --arb-roster "* ]]; then
    arb_open_args=(--arb-roster --roster-mix "$ROSTER_MIX")
  fi
  local necro_open_args=()
  if [[ " $OPEN_FLAGS " != *" --necro-mix "* ]]; then
    if is_necro_net "$D/nets/gen$1"; then
      local nmix="${NECRO_MIX:-$NECRO_MIX_DEFAULT}"
      if [ -n "$nmix" ] && [ "$nmix" != "none" ]; then
        necro_open_args=(--necro-mix "$nmix")
      fi
    elif [ -n "$NECRO_MIX" ] && [ "$NECRO_MIX" != "basic:1" ] && [ "$NECRO_MIX" != "none" ]; then
      echo "ERROR: non-basic NECRO_MIX=$NECRO_MIX requires an s22 net (per_side_necro=true), but gen$1 is s18." >&2
      return 1
    fi
  fi
  local necro_sel_open_args=()
  if [[ " $OPEN_FLAGS " != *" --adv-necro-sel "* ]]; then
    if is_necro_sel_net "$D/nets/gen$1"; then
      if [ "$ADV_NECRO_SEL" != "0" ] && [ "$ADV_NECRO_SEL" != "none" ]; then
        necro_sel_open_args=(--adv-necro-sel)
      fi
    elif [ "$ADV_NECRO_SEL" = "1" ]; then
      echo "ERROR: ADV_NECRO_SEL=1 requires an s36/k73 net (adv_necro_sel=true or lv_slots=73), but gen$1 is s18/s22." >&2
      return 1
    fi
  fi
  $BIN lattice-gen --out "$D/data/refill" --onnx "$D/nets/gen$1" --start-turn-mean "$START_MEAN" --seed "$RANDOM" \
    --pool "$POOL" --refill-to "$2" $OPEN_FLAGS "${arb_open_args[@]}" "${necro_open_args[@]}" "${necro_sel_open_args[@]}" $(curr_flags) > "$D/data/refill.log" 2>&1 \
    || { echo "  pool refill failed"; tail -3 "$D/data/refill.log"; }
  rm -rf "$D/data/refill"
  echo "  pool refilled to $(pool_size) (cap $2) in $(($(date +%s) - t))s with gen$1"
}
train_gen() {  # train_gen <g>: train gen g from $(base) on the last WINDOW compatible gens
  local g=$1 data="" w try prev=$D/nets/gen$(base)
  local want_v2=0 want_arb=0
  if is_lview_v2_net "$prev" || [[ " $LEARN_FLAGS " == *" --lview-v2 "* ]]; then
    want_v2=1
  fi
  if [ "$ARB_ROSTER" = 1 ] || is_arb_net "$prev" || [[ " $LEARN_FLAGS " == *" --arb-roster "* ]]; then
    want_arb=1
    want_v2=1
  fi
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt "${DATA_MIN_GEN:-0}" ] && continue
    [ -f "$D/data/gen$w/DONE" ] || continue
    if [ "$want_arb" = 1 ]; then
      [ -f "$D/data/gen$w/ARB24" ] || continue
    else
      [ ! -f "$D/data/gen$w/ARB24" ] || continue
      if [ "$want_v2" = 1 ]; then
        [ -f "$D/data/gen$w/LVIEW_V2" ] || continue
      else
        [ ! -f "$D/data/gen$w/LVIEW_V2" ] || continue
      fi
    fi
    data="$data $D/data/gen$w"
  done
  local have=$(echo "$data" | wc -w)
  if [ "$have" -lt "${MIN_WINDOW:-2}" ]; then
    local mode_lbl=$([ "$want_arb" = 1 ] && echo arb24 || { [ "$want_v2" = 1 ] && echo v2 || echo v1; })
    echo "=== gen $g: $have of ${MIN_WINDOW} generations of $mode_lbl data: no training, a copy of gen $(base) ($(date +%T))"
    if [ "$prev" != "$D/nets/gen$g" ]; then
      rm -rf "$D/nets/gen$g"
      cp -r "$prev" "$D/nets/gen$g"
      touch "$D/nets/gen$g/COPY"
    else
      echo "  note: prev == $D/nets/gen$g; keeping existing seed net intact"
    fi
    return 0
  fi
  echo "=== gen $g: train on$data ($(date +%T))"
  touch "$D/training.busy"
  local ok=0
  local opt_args=() arb_args=()
  if [ "${OPT_PERSIST:-1}" = 1 ] && [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  if [ "$want_arb" = 1 ]; then
    if [[ " $LEARN_FLAGS " != *" --arb-roster "* ]]; then
      arb_args+=(--arb-roster)
    fi
    if [ -f "$prev/t0.pt" ]; then
      arb_args+=(--t0 "$prev/t0.pt")
    fi
  fi
  for try in 1 2; do
    if $PY python/minions_lattice_learner.py --data $data --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${arb_args[@]}" "${opt_args[@]}" --out "$D/nets/gen$g.tmp" --epochs "$EPOCHS" --lr "$LR" --seed "$g" --t1-batch "${T1_BATCH:-256}" $LEARN_FLAGS > "$D/nets/gen$g.train.log" 2>&1; then
      ok=1
      break
    fi
    echo "train failed (try $try)"; tail -5 "$D/nets/gen$g.train.log"
    [ "$try" = 2 ] && break
    sleep 30
  done
  rm -f "$D/training.busy"
  [ "$ok" = 1 ] || return 1
  rm -rf "$D/nets/gen$g"; mv "$D/nets/gen$g.tmp" "$D/nets/gen$g"
  [ "${CHAIN:-1}" = 1 ] && echo "$g" > "$D/chain"
  grep -E '^(t2:|holdout|fixed_holdout|grad_norm:|\[opt-init\])' "$D/nets/gen$g.train.log" | sed 's/^/  /'
}
prune_trt_caches() {  # prune_trt_caches <cur_gen>: remove rebuildable *.trt_cache from old nets/gen* dirs
  local cur=$1 keep=${KEEP_TRT_CACHES:-4}
  local c_champ c_chain c_eval old
  c_champ=$(champ)
  c_chain=$(cat "$D/chain" 2>/dev/null || true)
  c_eval=$(cat "$D/evals.lock" 2>/dev/null || true)
  for old in $(ls "$D/nets" 2>/dev/null | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    [ "$old" -le $((cur - keep)) ] || continue
    [ "$old" = "$c_champ" ] && continue
    [ -n "$c_chain" ] && [ "$old" = "$c_chain" ] && continue
    [ -n "$c_eval" ] && [ "$old" = "$c_eval" ] && continue
    rm -rf "$D/nets/gen$old/"*.trt_cache
  done
}
while [ ! -f "$D/STOP" ]; do
  sp=$(base)
  [ "${SP_CHAMP:-0}" = 1 ] && sp=$(champ)
  if [ ! -f "$D/nets/gen$sp/meta.json" ]; then
    echo "missing $D/nets/gen$sp/meta.json"; exit 1
  fi
  if [ "$ARB_ROSTER" = 1 ]; then
    for chk_net in "$sp" "$(base)"; do
      if ! is_arb_net "$D/nets/gen$chk_net"; then
        echo "ERROR: ARB_ROSTER=1 requires an arb24 net, but $D/nets/gen$chk_net is a legacy net (missing t0.onnx / arb_roster=true)." >&2
        echo "Upgrade it first via:" >&2
        echo "  CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_to_arb24.py --src $D/nets/gen$chk_net --dst $D/nets/gen$((chk_net + 1)) --verify" >&2
        echo "then update $D/chain (and optionally $D/champion) to $((chk_net + 1)) before restarting with ARB_ROSTER=1." >&2
        exit 1
      fi
    done
  fi
  echo "=== gen $gen: generate with gen$sp (champion $(champ)) ($(date +%T))"
  POOL_ARGS=()
  if [ "${FROM_START:-0}" != 1 ]; then
    if [ ! -f "$POOL" ] || [ "$(cat "$POOL.curr" 2>/dev/null)" != "$(curr_flags)" ]; then
      rm -f "$POOL"; refill "$sp" "${POOL_MIN:-6144}"; curr_flags > "$POOL.curr"
    fi
    POOL_ARGS=(--pool "$POOL")
  fi
  CO_FILE="$CARRYOVER_FILE"
  CO_NEXT="$D/data/gen$gen/carryover.next"
  CARRYOVER_ARGS=()
  if [ "${CARRYOVER:-0}" = 1 ]; then
    # Crash recovery: if a prior run exited after `touch DONE` and before `mv`, finalize carryover now (same roster mode only).
    if [ "$gen" -gt 1 ] && [ -f "$D/data/gen$((gen - 1))/DONE" ] && [ -f "$D/data/gen$((gen - 1))/carryover.next" ]; then
      if { [ "$ARB_ROSTER" = 1 ] && [ -f "$D/data/gen$((gen - 1))/ARB24" ]; } \
         || { [ "$ARB_ROSTER" != 1 ] && [ ! -f "$D/data/gen$((gen - 1))/ARB24" ]; }; then
        mv -f "$D/data/gen$((gen - 1))/carryover.next" "$CO_FILE"
      fi
    fi
    CARRYOVER_ARGS=(--carryover-in "$CO_FILE" --carryover-out "$CO_NEXT")
  fi
  ARB_GEN_ARGS=()
  if { [ "$ARB_ROSTER" = 1 ] || is_arb_net "$D/nets/gen$sp"; } && [[ " $GEN_FLAGS " != *" --arb-roster "* ]]; then
    ARB_GEN_ARGS=(--arb-roster --roster-mix "$ROSTER_MIX")
  fi
  NECRO_GEN_ARGS=()
  if [[ " $GEN_FLAGS " != *" --necro-mix "* ]]; then
    if is_necro_net "$D/nets/gen$sp"; then
      nmix="${NECRO_MIX:-$NECRO_MIX_DEFAULT}"
      if [ -n "$nmix" ] && [ "$nmix" != "none" ]; then
        NECRO_GEN_ARGS=(--necro-mix "$nmix")
      fi
    elif [ -n "$NECRO_MIX" ] && [ "$NECRO_MIX" != "basic:1" ] && [ "$NECRO_MIX" != "none" ]; then
      echo "ERROR: non-basic NECRO_MIX=$NECRO_MIX requires an s22 net (per_side_necro=true), but $D/nets/gen$sp is s18." >&2
      echo "Upgrade it first via:" >&2
      echo "  CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_necro_scalars.py --src $D/nets/gen$sp --dst $D/nets/gen$((sp + 1)) --verify" >&2
      exit 1
    fi
  fi
  NECRO_SEL_GEN_ARGS=()
  if [[ " $GEN_FLAGS " != *" --adv-necro-sel "* ]]; then
    if is_necro_sel_net "$D/nets/gen$sp"; then
      if [ "$ADV_NECRO_SEL" != "0" ] && [ "$ADV_NECRO_SEL" != "none" ]; then
        NECRO_SEL_GEN_ARGS=(--adv-necro-sel)
        if [[ " $GEN_FLAGS " != *" --necro-pick-start-prob "* ]]; then
          npsp="${NECRO_PICK_START_PROB:-$NECRO_PICK_START_PROB_DEFAULT}"
          if [ -n "$npsp" ] && [ "$npsp" != "0" ] && [ "$npsp" != "0.0" ] && [ "$npsp" != "none" ]; then
            NECRO_SEL_GEN_ARGS+=(--necro-pick-start-prob "$npsp")
          fi
        fi
      fi
    elif [ "$ADV_NECRO_SEL" = "1" ] || { [ -n "$NECRO_PICK_START_PROB" ] && [ "$NECRO_PICK_START_PROB" != "0" ] && [ "$NECRO_PICK_START_PROB" != "0.0" ] && [ "$NECRO_PICK_START_PROB" != "none" ]; }; then
      echo "ERROR: ADV_NECRO_SEL / NECRO_PICK_START_PROB requires an s36/k73 net (adv_necro_sel=true or lv_slots=73), but $D/nets/gen$sp is s18/s22." >&2
      echo "Upgrade it first via:" >&2
      echo "  CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_necro_sel.py --src $D/nets/gen$sp --dst $D/nets/gen$((sp + 1)) --verify" >&2
      exit 1
    fi
  fi
  for try in 1 2; do
    rm -rf "$D/data/gen$gen"
    $BIN lattice-gen --out "$D/data/gen$gen" --onnx "$D/nets/gen$sp" --secs "${GEN_SECS:-0}" --start-turn-mean "$START_MEAN" \
      --seed $((1000 + gen)) "${POOL_ARGS[@]}" "${CARRYOVER_ARGS[@]}" --n1 "${N1:-800}" --n2 "${N2:-20}" $T2_RECORDS --lview --value-prior-tau "$VPRIOR" $GEN_FLAGS "${ARB_GEN_ARGS[@]}" "${NECRO_GEN_ARGS[@]}" "${NECRO_SEL_GEN_ARGS[@]}" $(curr_flags) $SEARCH_FLAGS > "$D/data/gen$gen.log" 2>&1
    st=$?
    ls "$D/data/gen$gen/t2/chunk_"*.bin > /dev/null 2>&1 && [ "$st" = 0 ] && break
    echo "generation failed (status $st, try $try)"; tail -5 "$D/data/gen$gen.log"
    [ "$try" = 2 ] && exit 1
    sleep 60
  done
  if is_lview_v2_net "$D/nets/gen$sp"; then touch "$D/data/gen$gen/LVIEW_V2"; fi
  if [ "$ARB_ROSTER" = 1 ] || is_arb_net "$D/nets/gen$sp"; then touch "$D/data/gen$gen/ARB24"; fi
  touch "$D/data/gen$gen/DONE"
  if [ "${CARRYOVER:-0}" = 1 ] && [ -f "$CO_NEXT" ]; then
    mv -f "$CO_NEXT" "$CO_FILE"
  fi
  grep -E '^  [0-9]+s:' "$D/data/gen$gen.log" | tail -1
  grep -E '^  carryover(:| saved:)' "$D/data/gen$gen.log" || true
  grep -E '^  tier-2 phase [0-9]+s:' "$D/data/gen$gen.log" | tail -1
  echo "  data: $(du -sh "$D/data/gen$gen" | cut -f1)"
  if [ "${FROM_START:-0}" != 1 ]; then
    games=$(grep -E '^  [0-9]+s: games' "$D/data/gen$gen.log" | tail -1 | sed 's/.*games \([0-9]*\).*/\1/')
    cap=$((${POOL_GENS:-20} * ${games:-0})); [ "$cap" -lt "${POOL_MIN:-6144}" ] && cap=${POOL_MIN:-6144}
    left=$(pool_size)
    echo "  pool: $left left of cap $cap"
    if [ "$left" -lt $((cap / 2)) ]; then refill "$sp" "$cap"; curr_flags > "$POOL.curr"; fi
  fi
  train_gen "$gen" || exit 1
  if [ "${BOOTSTRAP_MP_UNTIL:-0}" -gt 0 ] && [ "$gen" -lt "$BOOTSTRAP_MP_UNTIL" ] && [ -f "$D/nets/gen$gen/lattice.json" ]; then
    python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["bootstrap_match_equity"]=True; json.dump(d,open(p,"w"))' "$D/nets/gen$gen/lattice.json"
    echo "  mp-bootstrap: set bootstrap_match_equity=true on gen$gen (until gen$BOOTSTRAP_MP_UNTIL)"
  fi
  [ ! -f "$D/nets/gen$gen/COPY" ] && curr_step "$gen"
  if [ ! -f "$D/nets/gen$gen/COPY" ]; then
    do_gate=0
    do_check=0
    if [ "${GATE_EVERY:-0}" -gt 0 ] && [ $((gen % GATE_EVERY)) = 0 ]; then
      do_gate=1
    elif [ "${CHECK_EVERY:-4}" -gt 0 ] && [ $((gen % CHECK_EVERY)) = 0 ]; then
      do_check=1
    fi
    if [ "$do_gate" = 1 ] || [ "$do_check" = 1 ]; then
      if [ "$do_gate" = 1 ]; then eval_kind=gate; eval_fn=gate_gen; else eval_kind=eval; eval_fn=check_gen; fi
      if [ "${GATE_SYNC:-1}" = 1 ]; then
        if [ ! -f "$D/evals.lock" ]; then
          touch "$D/gate.busy"
          echo "$gen" > "$D/evals.lock"
          echo "  evals: gen $gen $eval_kind synchronous ($(date +%T))"
          $eval_fn "$gen"
          rm -f "$D/evals.lock" "$D/gate.busy"
        else
          echo "  evals: gen $gen $eval_kind skipped (gen $(cat "$D/evals.lock") still evaluating)"
        fi
      elif [ ! -f "$D/evals.lock" ]; then
        echo "$gen" > "$D/evals.lock"
        ( $eval_fn "$gen"; rm -f "$D/evals.lock" ) >> "$D/cycle.log" 2>&1 &
        echo "  evals: gen $gen $eval_kind in the background ($(date +%T))"
      else
        echo "  evals: gen $gen $eval_kind skipped (gen $(cat "$D/evals.lock") still evaluating)"
      fi
    fi
  fi
  for old in $(ls "$D/data" | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/gen$old"
    elif [ "${ENERGY_MAX_GENS:-4}" -gt 0 ] && [ "$old" -le $((gen - ENERGY_MAX_GENS)) ] && [ -d "$D/data/gen$old/t1e" ]; then
      rm -rf "$D/data/gen$old/t1e"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done
echo "=== stopped ($(date '+%m-%d %T'))"
