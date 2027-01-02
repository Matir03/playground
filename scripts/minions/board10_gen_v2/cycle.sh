#!/bin/bash
# board10_gen_v2 (Stage 2 PostCat3 + k_pack_v2 k108 + Stage 3 5-ch world_rspell + CS-aware Generaling):
# Isolated 10x10 Generaling training loop generating `g1, g2, ...` from warm-started
# `nets/g0` (READ-ONLY `board10/nets/gen760` board trunk + T2 Moves/Spawns +
# `board10_gen_v1/nets/g256_stitch` GenCore + spell heads; k108, k_pack_v2, 5-ch world_rspell).
#
# Production invariants:
# - `choom -n 0` OOM guard, isolated `TMPDIR`, `flock`
# - ALL canonical `s*`-era search defaults (`pw_c=8.0`, `c_ch1=0.8`, `pw_c_deep=4.0`,
#   rooted-T2, rules `mp_probs`, `adv_necro_sel`, `even_bid`, `decided_n1=3*N1/10`),
#   static TRT buckets (`_kp2`, `_rw5`), and self-play GPU micro-batching defaults are
#   baked directly into the Rust binary (`minions-engine.gen`), and canonical training
#   defaults live in Python (`--preset s-era`).
# - Zero-drain Generaling cross-gen carryover (`CARRYOVER=1`, atomic `--carryover-in/--carryover-out`)
# - Optional fast lower-N1 Generaling-Only Auxiliary harvest (`GEN_AUX=1`, `--gen-only-data`)
#   with its own dedicated carryover file (`$GEN_AUX_CARRYOVER_FILE`)
# - Permanent `game_id: u64`-disjoint `fixed_holdout`
# - Every `CHECK_EVERY=4` gens (`g4, g8, g12, ...`):
#     1. Two-track symmetrized Board-Only + Generaling-Only self-gate with cross-stitch + rescue
# - Every `ANCHOR_EVERY=8` gens (`g8, g16, ...`):
#     1. Read-only fixed-anchor gate vs frozen `g0` (`ANCHOR_GEN=0`)
# - Every `NOSPELLS_EVERY=8` gens (`g8, g16, ...`):
#     1. Read-only external parity gate vs `nospells:board10/nets/gen760` (Wave-6 spells vs pure board)
# - Clean graceful stop between generations: `touch $D/STOP`
#
# NEVER modifies `board10`, `board10_spells`, or `board10_gen_v1`!
set -uo pipefail
cd /home/matir/playground

D=${D:-/home/matir/playground/data/models/minions/board10_gen_v2}
S=${S:-/home/matir/playground/scripts/minions/board10_gen_v2}
PY=${PY:-python/.venv/bin/python}
BIN=${BIN:-$D/bin/minions-engine.gen}
NOSPELLS_REF=${NOSPELLS_REF:-/home/matir/playground/data/models/minions/board10/nets/gen760}

if [ ! -f scripts/ort-env.sh ]; then
  echo "ERROR: missing scripts/ort-env.sh" >&2
  exit 1
fi
# shellcheck disable=SC1091
source scripts/ort-env.sh > /dev/null
if [ -z "${ORT_DYLIB_PATH:-}" ] || [ ! -f "$ORT_DYLIB_PATH" ]; then
  echo "ERROR: ORT_DYLIB_PATH not resolved (${ORT_DYLIB_PATH:-unset})" >&2
  exit 1
fi

mkdir -p "$D/nets" "$D/data" "$D/bin" "$D/tmp"

# Single-instance guard
exec 9> "$D/cycle.lock"
if ! flock -n 9; then
  echo "ERROR: another board10_gen_v2 cycle.sh is already running ($D/cycle.lock)" >&2
  exit 1
fi

export MINIONS_N=10
export OOM_ADJ=${OOM_ADJ:-0}
export TMPDIR="${TMPDIR:-$D/tmp}"
# Allocator startup knobs (read by glibc/mimalloc before Rust main() runs)
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-10}
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-16}"

# Generaling + Multi-Board rules & scale knobs (Rust s*-era defaults bake pw_c=8.0, c_ch1=0.8, search/batching/TRT)
export SPELLS_WAVE=${SPELLS_WAVE:-6}
export SPELLS_DET_K=${SPELLS_DET_K:-4}
export SPELLS_SP_DET_K=${SPELLS_SP_DET_K:-4}
export NUM_BOARDS=${NUM_BOARDS:-1}
export EV_MODE=${EV_MODE:-comonotone}
export PLY3_EBM=${PLY3_EBM:-0}
export MP_PROBS="${MP_PROBS:-1:0.75,2:0.20,3:0.05}"
export ADV_NECRO_SEL=${ADV_NECRO_SEL:-1}
export TURN_CAP=${TURN_CAP:-70}
export RANDOM_MAP_FRAC=${RANDOM_MAP_FRAC:-1.0}
export WATER_FRAC=${WATER_FRAC:-1.0}

# Self-play concurrency (16x12 tuned for PostCat3 LNode=464B RSS + GPU throughput:
# 16 workers, 2 TRT sessions, 4-game/worker pipelining = 64 concurrent games,
# inflight=24 [4.0% of N1=600], 16x12 = 192 rooted T2 lattices, rooted_per_t1=2.5)
export WORKERS=${WORKERS:-16}
export GEN_CONCURRENT=${GEN_CONCURRENT:-4}
export LATTICE_SESSIONS=${LATTICE_SESSIONS:-2}
export ROOTED_TASKS=${ROOTED_TASKS:-12}
export ROOTED_PER_T1=${ROOTED_PER_T1:-2.5}
export N1=${N1:-600}
export T1_EARLY_N1=${T1_EARLY_N1:-0}
export INFLIGHT=${INFLIGHT:-24}
export TARGET_T1=${TARGET_T1:-6000}
export GEN_SECS=${GEN_SECS:-0}
export T1_MIN_VISITS=${T1_MIN_VISITS:-16}
export CARRYOVER=${CARRYOVER:-1}
export CARRYOVER_FILE=${CARRYOVER_FILE:-$D/carryover_gen_v2_b${NUM_BOARDS}_w${SPELLS_WAVE}.bin}

# Optional fast lower-N1 Generaling-Only Auxiliary harvest (emits ONLY MLG1/MLG2/MLBD + GEN_ONLY_DATA)
export GEN_AUX=${GEN_AUX:-0}
export GEN_AUX_N1=${GEN_AUX_N1:-80}
export GEN_AUX_MENU_VISITS=${GEN_AUX_MENU_VISITS:-32}
export GEN_AUX_TARGET_MLG1=${GEN_AUX_TARGET_MLG1:-12000}
export GEN_AUX_SECS=${GEN_AUX_SECS:-180}
export GEN_AUX_CARRYOVER_FILE=${GEN_AUX_CARRYOVER_FILE:-$D/carryover_genaux.bin}

# Stage 2 + Stage 3 architecture & training hyperparameters (`--preset s-era` supplies canonical recipe)
export LEARN_PRESET=${LEARN_PRESET:-s-era}
export LV_SLOTS=${LV_SLOTS:-108}
export K_PACK_V2=${K_PACK_V2:-1}
export WORLD_RSPELL_CHANNELS=${WORLD_RSPELL_CHANNELS:-5}
export ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-300}
export ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-6}
export LR=${LR:-3e-5}
export OPT_WARM_SCHEDULE=${OPT_WARM_SCHEDULE:-cosine}
export TRUNK_LR_SCALE=${TRUNK_LR_SCALE:-0.5}
if [ -z "${MLBD_WEIGHT:-}" ]; then
  if [ "$PLY3_EBM" = 1 ]; then
    MLBD_WEIGHT=1.0
  else
    MLBD_WEIGHT=0.0
  fi
fi
export MLBD_WEIGHT
export EPOCHS=${EPOCHS:-0.5}
export T1_BATCH=${T1_BATCH:-512}
export T2_BATCH=${T2_BATCH:-512}
export T1_ARCH=${T1_ARCH:-pos:128x10}
export T2_ARCH=${T2_ARCH:-48x6}
export WINDOW=${WINDOW:-16}
export MIN_WINDOW=${MIN_WINDOW:-1}
export KEEP_DATA=${KEEP_DATA:-20}
export KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
export CHAIN=${CHAIN:-1}

# Promotion & diagnostic gates:
# - Every CHECK_EVERY=4 gens: two-track Board-Only + Gen-Only cross-stitch self-gate
# - Every ANCHOR_EVERY=8 gens: read-only fixed-anchor gate vs frozen g0
# - Every NOSPELLS_EVERY=8 gens: read-only parity gate vs nospells:board10/nets/gen760
export TWO_TRACK_GATES=${TWO_TRACK_GATES:-1}
export CHECK_EVERY=${CHECK_EVERY:-4}
export CHECK_PAIRS=${CHECK_PAIRS:-20}
export GEN_ONLY_EVERY=${GEN_ONLY_EVERY:-4}
export GEN_ONLY_PAIRS=${GEN_ONLY_PAIRS:-20}
export EVAL_N1=${EVAL_N1:-400}
export PROMOTE_SCORE=${PROMOTE_SCORE:-0.53}
export REGRESS_SNAP_SCORE=${REGRESS_SNAP_SCORE:-0.45}
export GATE_THREADS=${GATE_THREADS:-16}
export GATE_SESSIONS=${GATE_SESSIONS:-1}
export GATE_INFLIGHT=${GATE_INFLIGHT:-16}

# Fixed-anchor self-Elo gate (read-only diagnostic vs frozen anchor gen; never modifies champion/chain)
export ANCHOR_GEN=${ANCHOR_GEN:-0}
export ANCHOR_EVERY=${ANCHOR_EVERY:-8}
export ANCHOR_PAIRS=${ANCHOR_PAIRS:-24}

# External pure-board parity diagnostic vs nospells:board10/nets/gen760 (read-only; never modifies champion/chain)
export NOSPELLS_EVERY=${NOSPELLS_EVERY:-8}
export NOSPELLS_PAIRS=${NOSPELLS_PAIRS:-20}
export NOSPELLS_N1=${NOSPELLS_N1:-$EVAL_N1}

# Permanent game_id-disjoint fixed_holdout
export FIXED_HOLDOUT_DIR=${FIXED_HOLDOUT_DIR:-$D/fixed_holdout}
export HOLDOUT_WORKERS=${HOLDOUT_WORKERS:-4}
export HOLDOUT_GAMES_PER_WORKER=${HOLDOUT_GAMES_PER_WORKER:-4}
export HOLDOUT_SEED=${HOLDOUT_SEED:-1999999}

# Optional override hooks (empty by default: Rust & Python own all s*-era defaults)
export SEARCH_FLAGS="${SEARCH_FLAGS:-}"
export VP="${VP:-}"
export LEARN_FLAGS="${LEARN_FLAGS:-}"

if ! [[ "$NUM_BOARDS" =~ ^[1-5]$ ]]; then
  echo "ERROR: NUM_BOARDS must be in 1..5 (got '$NUM_BOARDS')" >&2
  exit 1
fi
if [ "$T1_MIN_VISITS" -lt 16 ]; then
  echo "ERROR: T1_MIN_VISITS must be >= 16 (got '$T1_MIN_VISITS')" >&2
  exit 1
fi

run_oom() {
  choom -n "$OOM_ADJ" -- "$@"
}

# Build/install isolated binary snapshot if missing
if [ ! -x "$BIN" ]; then
  if [ -x /home/matir/playground/target-gen/release/minions-engine ]; then
    cp -f /home/matir/playground/target-gen/release/minions-engine "$BIN"
  elif [ -x /home/matir/playground/target/release/minions-engine ]; then
    cp -f /home/matir/playground/target/release/minions-engine "$BIN"
  else
    echo "=== building release minions-engine binary for board10_gen_v2..."
    CARGO_TARGET_DIR=/home/matir/playground/target-gen CARGO_BUILD_JOBS=2 choom -n +500 -- \
      cargo build --release -p minions-engine --features board10 --bin minions-engine || exit 1
    cp -f /home/matir/playground/target-gen/release/minions-engine "$BIN"
  fi
fi
if ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--legacy-defaults"; then
  echo "ERROR: $BIN lacks s*-era defaults (--legacy-defaults missing); rebuild minions-engine.gen" >&2
  exit 1
fi
if [ "$CARRYOVER" = 1 ] && ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--carryover-in"; then
  echo "ERROR: $BIN lacks --carryover-in support required for CARRYOVER=1; rebuild minions-engine.gen" >&2
  exit 1
fi
if [ "$GEN_AUX" = 1 ] && ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--gen-only-data"; then
  echo "ERROR: $BIN lacks --gen-only-data support required for GEN_AUX=1; rebuild minions-engine.gen" >&2
  exit 1
fi

if [ ! -f "$D/nets/g0/meta.json" ]; then
  echo "ERROR: missing warm-started v2 seed net under $D/nets/g0 (run warm_start_k108_v3_seed first)" >&2
  exit 1
fi

is_gen_net() {
  local d=$1
  "$PY" - "$d" "$LV_SLOTS" "$K_PACK_V2" "$WORLD_RSPELL_CHANNELS" <<'EOF'
import json, os, sys
d, exp_lv, exp_kp2, exp_wch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) != 0, int(sys.argv[4])
for req in ("t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "board_ebm.onnx", "lattice.json"):
    fp = os.path.join(d, req)
    if not os.path.isfile(fp):
        print(f"ERROR: {d} missing required file {req}", file=sys.stderr)
        sys.exit(1)
with open(os.path.join(d, "lattice.json")) as f:
    j = json.load(f)
ok = (
    bool(j.get("t1_split_world"))
    and bool(j.get("t1_split_global"))
    and bool(j.get("generaling_enabled"))
    and bool(j.get("arb_roster"))
    and bool(j.get("spells_enabled"))
    and bool(j.get("k_pack_v2", False)) == exp_kp2
    and int(j.get("lv_slots", -1)) == exp_lv
    and int(j.get("world_rspell_channels", -1)) == exp_wch
)
if not ok:
    print(f"ERROR: {d}/lattice.json failed v2 schema check (exp lv={exp_lv}, kp2={exp_kp2}, rw={exp_wch}): {j}", file=sys.stderr)
    sys.exit(1)
EOF
}

if ! is_gen_net "$D/nets/g0"; then
  exit 1
fi

# Normalize checkpoint ref: bare integer "16" -> "g16"; named ref "g16_stitch" -> "g16_stitch".
net_name() {
  local raw="${1:-0}"
  if [[ "$raw" =~ ^[0-9]+$ ]]; then
    echo "g$raw"
  else
    echo "$raw"
  fi
}

champ() { net_name "$(cat "$D/champion" 2>/dev/null || echo 0)"; }
champ_board() { net_name "$(cat "$D/champion_board" 2>/dev/null || champ)"; }
champ_gen() { net_name "$(cat "$D/champion_gen" 2>/dev/null || champ)"; }
base() {
  if [ "$CHAIN" = 1 ] && [ -f "$D/chain" ]; then
    net_name "$(cat "$D/chain")"
  else
    champ
  fi
}

[ -f "$D/champion" ] || echo g0 > "$D/champion"
[ -f "$D/champion_board" ] || champ > "$D/champion_board"
[ -f "$D/champion_gen" ] || champ > "$D/champion_gen"
if [ "$CHAIN" = 1 ] && [ ! -f "$D/chain" ]; then
  champ > "$D/chain"
fi

if [ -z "${START:-}" ]; then
  START=1
  for g in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    if [ -f "$D/data/g$g/DONE" ]; then
      if [ -f "$D/nets/g$g/meta.json" ]; then
        START=$((g + 1))
      else
        START=$g
      fi
    fi
  done
  b_init=$(base)
  if [[ "$b_init" =~ ^g([0-9]+)$ ]]; then
    b_num="${BASH_REMATCH[1]}"
    if [ -f "$D/nets/$b_init/meta.json" ] && [ $((b_num + 1)) -gt "$START" ]; then
      START=$((b_num + 1))
    fi
  fi
fi
gen=$START

PLY3_FLAG=""
if [ "$PLY3_EBM" = 1 ]; then
  PLY3_FLAG="--ply3-ebm"
fi
ADV_NECRO_FLAG="--adv-necro-sel true"
if [ "$ADV_NECRO_SEL" = 0 ]; then
  ADV_NECRO_FLAG="--adv-necro-sel false"
fi
T1_EARLY_ARGS=()
if [ "${T1_EARLY_N1:-0}" != 0 ]; then
  T1_EARLY_ARGS=(--t1-early-n1 "$T1_EARLY_N1")
fi
K_PACK_ARGS=(--no-k-pack-v2)
if [ "$K_PACK_V2" = 1 ]; then
  K_PACK_ARGS=(--k-pack-v2)
fi

prune_trt_caches() {
  local cur=$1 keep=${KEEP_TRT_CACHES:-4}
  local c_champ c_board c_gen c_chain c_anchor item old_num
  c_champ=$(champ)
  c_board=$(champ_board)
  c_gen=$(champ_gen)
  c_chain=$(base)
  c_anchor=""
  [ -n "${ANCHOR_GEN:-}" ] && c_anchor=$(net_name "$ANCHOR_GEN")
  for item in $(ls "$D/nets" 2>/dev/null | sed -n 's/^\(g[0-9]*\(_stitch\)\{0,1\}\)$/\1/p'); do
    old_num=$(echo "$item" | sed -n 's/^g\([0-9]*\).*/\1/p')
    [ -n "$old_num" ] && [ "$old_num" -le $((cur - keep)) ] || continue
    [ "$item" = "$c_champ" ] && continue
    [ "$item" = "$c_board" ] && continue
    [ "$item" = "$c_gen" ] && continue
    [ "$item" = "$c_chain" ] && continue
    [ -n "$c_anchor" ] && [ "$item" = "$c_anchor" ] && continue
    rm -rf "$D/nets/$item/"*.trt_cache
  done
}

train_gen() {
  local g=$1 data="" have=0 w try prev_name prev
  prev_name=$(base)
  prev="$D/nets/$prev_name"
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt 1 ] && continue
    [ -f "$D/data/g$w/DONE" ] || continue
    data="$data $D/data/g$w"
    have=$((have + 1))
    if [ "${GEN_AUX_TRAIN:-$GEN_AUX}" = 1 ] && [ -f "$D/data/g${w}_genaux/DONE" ] && [ -f "$D/data/g${w}_genaux/GEN_ONLY_DATA" ]; then
      data="$data $D/data/g${w}_genaux"
    fi
  done
  if [ "$have" -lt "$MIN_WINDOW" ]; then
    echo "=== g$g: $have of $MIN_WINDOW generations available; copying $prev_name"
    rm -rf "$D/nets/g$g"
    mkdir -p "$D/nets/g$g"
    for item in "$prev"/*; do
      [ -e "$item" ] || continue
      case "$(basename "$item")" in
        *.trt_cache) continue ;;
      esac
      cp -r "$item" "$D/nets/g$g/"
    done
    touch "$D/nets/g$g/COPY"
    return 0
  fi

  local ho_args=()
  if [ -d "$FIXED_HOLDOUT_DIR" ]; then
    ho_args=(--fixed-holdout-dir "$FIXED_HOLDOUT_DIR" --skip-fixed-holdout-before)
  fi
  local opt_args=()
  if [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  local gen_init_args=()
  if [ -f "$prev/gen.pt" ]; then
    gen_init_args=(--gen-init "$prev/gen.pt")
  fi

  echo "=== g$g: train on$data (epochs=$EPOCHS, lv=$LV_SLOTS, kp2=$K_PACK_V2, rw=$WORLD_RSPELL_CHANNELS) ($(date +%T))"
  touch "$D/training.busy"
  local ok=0
  for try in 1 2; do
    rm -rf "$D/nets/g$g.tmp"
    # shellcheck disable=SC2086
    if run_oom "$PY" python/minions_lattice_learner.py \
      --preset "$LEARN_PRESET" \
      --data $data \
      --arb-roster --spells-enabled \
      --t1-split-world --t1-split-global --generaling \
      --lv-slots "$LV_SLOTS" "${K_PACK_ARGS[@]}" \
      --world-rspell-channels "$WORLD_RSPELL_CHANNELS" \
      --t0 "$prev/t0.pt" --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" \
      --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${gen_init_args[@]}" "${opt_args[@]}" "${ho_args[@]}" \
      --out "$D/nets/g$g.tmp" \
      --epochs "$EPOCHS" --lr "$LR" --seed "$g" \
      --opt-warm-schedule "$OPT_WARM_SCHEDULE" \
      --trunk-lr-scale "$TRUNK_LR_SCALE" \
      --mlbd-weight "$MLBD_WEIGHT" \
      --t1-batch "$T1_BATCH" --batch "$T2_BATCH" \
      --energy-max-gens "$ENERGY_MAX_GENS" \
      --energy-min-group-visits "$ENERGY_MIN_GROUP_VISITS" \
      $LEARN_FLAGS \
      > "$D/nets/g$g.train.log" 2>&1; then
      ok=1
      break
    fi
    echo "  train failed (try $try)"
    tail -10 "$D/nets/g$g.train.log"
    [ "$try" = 2 ] && break
    sleep 30
  done
  rm -f "$D/training.busy"
  [ "$ok" = 1 ] || return 1
  if ! is_gen_net "$D/nets/g$g.tmp"; then
    echo "ERROR: trained output $D/nets/g$g.tmp failed v2 split-global generaling schema check" >&2
    return 1
  fi
  rm -rf "$D/nets/g$g"
  mv "$D/nets/g$g.tmp" "$D/nets/g$g"
  [ "$CHAIN" = 1 ] && echo "g$g" > "$D/chain"
  (grep -E '^(learner preset:|split-global RL config:|\[opt-init\]|\[fixed_holdout\]|gen_batches|energy_batch:|swa |t2:|holdout|fixed_holdout|gen_|grad_norm:)' "$D/nets/g$g.train.log" || true) | sed 's/^/  /'
  return 0
}

score_ge() {
  [ -n "${1:-}" ] && awk -v s="$1" -v thr="$2" 'BEGIN { exit !(s + 0 >= thr + 0) }'
}

score_lt() {
  [ -n "${1:-}" ] && awk -v s="$1" -v thr="$2" 'BEGIN { exit !(s + 0 < thr + 0) }'
}

symmetrize_two_logs() {
  local label=$1 log1=$2 log2=$3 out_log=$4
  "$PY" - "$label" "$log1" "$log2" "$out_log" <<'EOF'
import math, re, sys

label, log1, log2, out_log = sys.argv[1:5]
pat = re.compile(
    r"^A score ([0-9.]+) \+- ([0-9.]+) over (\d+) games "
    r"\(A wins (\d+), B wins (\d+), draws (\d+), cap_hits (\d+), boards (\d+), turns (\d+)\) in ([0-9.]+)s"
)

def parse(path):
    hit = None
    with open(path, errors="replace") as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                hit = m
    if hit is None:
        raise SystemExit(f"ERROR: no A score line in {path}")
    return {
        "score": float(hit.group(1)),
        "games": int(hit.group(3)),
        "aw": int(hit.group(4)),
        "bw": int(hit.group(5)),
        "dr": int(hit.group(6)),
        "cap": int(hit.group(7)),
        "boards": int(hit.group(8)),
        "turns": int(hit.group(9)),
        "secs": float(hit.group(10)),
    }

r1, r2 = parse(log1), parse(log2)
n = r1["games"] + r2["games"]
aw = r1["aw"] + r2["aw"]
bw = r1["bw"] + r2["bw"]
dr = r1["dr"] + r2["dr"]
cap = r1["cap"] + r2["cap"]
turns = r1["turns"] + r2["turns"]
secs = r1["secs"] + r2["secs"]
p = (aw + 0.5 * dr) / max(1, n)
se = math.sqrt(max(0.0, p * (1.0 - p)) / max(1, n))
delta = r2["score"] - r1["score"]
line = (
    f"SYMMETRIZED A score {p:.3f} +- {se:.3f} over {n} games "
    f"(A wins {aw}, B wins {bw}, draws {dr}, cap_hits {cap}, boards {r1['boards']}, turns {turns}; "
    f"half1={r1['score']:.3f}, half2={r2['score']:.3f}, coupling_delta={delta:+.3f}) "
    f"[{label}] in {secs:.1f}s\n"
)
with open(out_log, "w") as f:
    f.write(line)
sys.stdout.write("  " + line)
EOF
}

gate_gen() {
  local cand=$1 cur_champ cur_board cur_gen
  cur_champ=$(champ)
  cur_board=$(champ_board)
  cur_gen=$(champ_gen)

  if [ "$TWO_TRACK_GATES" = 1 ]; then
    # Track 1: Symmetrized Board-Only Gate (half on cur_champ gen + half on cand gen)
    local blog="$D/nets/g$cand.board_gate.log"
    local blog1="$D/nets/g$cand.board_gate.h1.log"
    local blog2="$D/nets/g$cand.board_gate.h2.log"
    local p1 p2
    p1=$((CHECK_PAIRS / 2))
    p2=$((CHECK_PAIRS - p1))
    local ebm_champ=() ebm_cand=()
    if [ -f "$D/nets/$cur_champ/board_ebm.onnx" ]; then
      ebm_champ=(--ebm-net "$D/nets/$cur_champ/board_ebm.onnx" --ebm-net-b "$D/nets/$cur_champ/board_ebm.onnx")
    fi
    if [ -f "$D/nets/g$cand/board_ebm.onnx" ]; then
      ebm_cand=(--ebm-net "$D/nets/g$cand/board_ebm.onnx" --ebm-net-b "$D/nets/g$cand/board_ebm.onnx")
    fi
    local b_score b_prom=0 new_board="$cur_board"
    if [ "$p1" -gt 0 ] && [ "$p2" -gt 0 ]; then
      echo "=== g$cand: [Track 1/Board] symmetrized gate vs $cur_champ (board=$cur_board; $p1 pairs on $cur_gen gen + $p2 pairs on g$cand gen, N1=$EVAL_N1) ($(date +%T))"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-match \
        --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/$cur_champ" \
        --gen-net "$D/nets/$cur_champ/gen_core.onnx" --gen-net-b "$D/nets/$cur_champ/gen_core.onnx" \
        "${ebm_champ[@]}" \
        --pairs "$p1" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-maps --water-maps \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
        --seed $((40000 + cand)) > "$blog1" 2>&1 || return 1
      sed 's/^/  [h1:'"$cur_gen"'_gen] /' "$blog1" | grep -E '\[h1:.*\] (A |B |A score |trt_timing_cache: cold static build done)' || sed 's/^/  /' "$blog1"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-match \
        --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/$cur_champ" \
        --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/g$cand/gen_core.onnx" \
        "${ebm_cand[@]}" \
        --pairs "$p2" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-maps --water-maps \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
        --seed $((42000 + cand)) > "$blog2" 2>&1 || return 1
      sed 's/^/  [h2:g'"$cand"'_gen] /' "$blog2" | grep -E '\[h2:.*\] (A |B |A score |trt_timing_cache: cold static build done)' || sed 's/^/  /' "$blog2"
      symmetrize_two_logs "Track 1/Board" "$blog1" "$blog2" "$blog" || return 1
      b_score=$(grep -E '^SYMMETRIZED A score ' "$blog" | tail -1 | awk '{print $4}')
    else
      echo "=== g$cand: [Track 1/Board] gate vs $cur_champ (board=$cur_board, shared gen=$cur_gen, $CHECK_PAIRS pairs, N1=$EVAL_N1) ($(date +%T))"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-match \
        --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/$cur_champ" \
        --gen-net "$D/nets/$cur_champ/gen_core.onnx" --gen-net-b "$D/nets/$cur_champ/gen_core.onnx" \
        "${ebm_champ[@]}" \
        --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-maps --water-maps \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
        --seed $((40000 + cand)) > "$blog" 2>&1 || return 1
      sed 's/^/  /' "$blog"
      b_score=$(grep -E '^A score ' "$blog" | tail -1 | awk '{print $3}')
    fi
    if score_ge "$b_score" "$PROMOTE_SCORE"; then
      b_prom=1
      new_board="g$cand"
      echo "  [Track 1/Board] PROMOTED g$cand board (score=$b_score >= $PROMOTE_SCORE)"
    else
      echo "  [Track 1/Board] held $cur_board board (g$cand score=${b_score:-n/a} < $PROMOTE_SCORE)"
    fi

    # Track 2: Symmetrized Generaling-Only Gate (half on cur_champ board + half on cand board)
    local golog="$D/nets/g$cand.gen_only_gate.log"
    local golog1="$D/nets/g$cand.gen_only_gate.h1.log"
    local golog2="$D/nets/g$cand.gen_only_gate.h2.log"
    local ebm_diff=()
    if [ -f "$D/nets/g$cand/board_ebm.onnx" ] && [ -f "$D/nets/$cur_champ/board_ebm.onnx" ]; then
      ebm_diff=(--ebm-net "$D/nets/g$cand/board_ebm.onnx" --ebm-net-b "$D/nets/$cur_champ/board_ebm.onnx")
    fi
    local g_score="" g_prom=0 new_gen="$cur_gen"
    if [ "$GEN_ONLY_PAIRS" -gt 0 ]; then
      local gp1 gp2
      gp1=$((GEN_ONLY_PAIRS / 2))
      gp2=$((GEN_ONLY_PAIRS - gp1))
      if [ "$gp1" -gt 0 ] && [ "$gp2" -gt 0 ]; then
        echo "=== g$cand: [Track 2/Gen] symmetrized gate vs $cur_gen ($gp1 pairs on $cur_champ board + $gp2 pairs on g$cand board, N1=$EVAL_N1) ($(date +%T))"
        # shellcheck disable=SC2086
        run_oom "$BIN" lattice-match \
          --a "${VP}$D/nets/$cur_champ" --b "${VP}$D/nets/$cur_champ" \
          --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/$cur_champ/gen_core.onnx" \
          "${ebm_diff[@]}" \
          --pairs "$gp1" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
          --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
          --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
          --random-maps --water-maps \
          --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
          --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
          --seed $((45000 + cand)) > "$golog1" 2>&1 || return 1
        sed 's/^/  [h1:'"$cur_board"'_board] /' "$golog1" | grep -E '\[h1:.*\] (A |B |A score |trt_timing_cache: cold static build done)' || sed 's/^/  /' "$golog1"
        # shellcheck disable=SC2086
        run_oom "$BIN" lattice-match \
          --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$cand" \
          --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/$cur_champ/gen_core.onnx" \
          "${ebm_diff[@]}" \
          --pairs "$gp2" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
          --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
          --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
          --random-maps --water-maps \
          --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
          --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
          --seed $((47000 + cand)) > "$golog2" 2>&1 || return 1
        sed 's/^/  [h2:g'"$cand"'_board] /' "$golog2" | grep -E '\[h2:.*\] (A |B |A score |trt_timing_cache: cold static build done)' || sed 's/^/  /' "$golog2"
        symmetrize_two_logs "Track 2/Gen" "$golog1" "$golog2" "$golog" || return 1
        g_score=$(grep -E '^SYMMETRIZED A score ' "$golog" | tail -1 | awk '{print $4}')
      else
        echo "=== g$cand: [Track 2/Gen] gate vs $cur_gen on board=$cur_champ ($GEN_ONLY_PAIRS pairs, N1=$EVAL_N1) ($(date +%T))"
        # shellcheck disable=SC2086
        run_oom "$BIN" lattice-match \
          --a "${VP}$D/nets/$cur_champ" --b "${VP}$D/nets/$cur_champ" \
          --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/$cur_champ/gen_core.onnx" \
          "${ebm_diff[@]}" \
          --pairs "$GEN_ONLY_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
          --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
          --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
          --random-maps --water-maps \
          --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
          --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
          --seed $((45000 + cand)) > "$golog" 2>&1 || return 1
        sed 's/^/  /' "$golog"
        g_score=$(grep -E '^A score ' "$golog" | tail -1 | awk '{print $3}')
      fi
      if score_ge "$g_score" "$PROMOTE_SCORE"; then
        g_prom=1
        new_gen="g$cand"
        echo "  [Track 2/Gen] PROMOTED g$cand gen (score=$g_score >= $PROMOTE_SCORE)"
      else
        echo "  [Track 2/Gen] held $cur_gen gen (g$cand score=${g_score:-n/a} < $PROMOTE_SCORE)"
      fi
    fi

    # Apply independent track promotions & cross-stitch whenever exactly one track wins
    if [ "$b_prom" = 1 ] && [ "$g_prom" = 1 ]; then
      echo "g$cand" > "$D/champion_board"
      echo "g$cand" > "$D/champion_gen"
      echo "g$cand" > "$D/champion"
      [ "$CHAIN" = 1 ] && echo "g$cand" > "$D/chain"
      echo 0 > "$D/stale_gates"
      echo "  [Two-Track] BOTH tracks promoted -> champion=g$cand (board=g$cand, gen=g$cand)"
    elif [ "$b_prom" = 1 ] || [ "$g_prom" = 1 ]; then
      local stitch_name="g${cand}_stitch"
      echo "  [Two-Track] CROSS-STITCHING $stitch_name <= board=$new_board + gen=$new_gen"
      if "$PY" python/stitch_generaling_ckpt.py \
           --board "$D/nets/$new_board" \
           --gen "$D/nets/$new_gen" \
           --out "$D/nets/$stitch_name" && is_gen_net "$D/nets/$stitch_name"; then
        echo "$new_board" > "$D/champion_board"
        echo "$new_gen" > "$D/champion_gen"
        echo "$stitch_name" > "$D/champion"
        [ "$CHAIN" = 1 ] && echo "$stitch_name" > "$D/chain"
        echo 0 > "$D/stale_gates"
        echo "  [Two-Track] PROMOTED $stitch_name & re-chained -> chain=$stitch_name (board=$new_board, gen=$new_gen)"
      else
        echo "  ERROR: cross-stitch failed for $stitch_name; holding champion=$cur_champ" >&2
        return 1
      fi
    else
      # Co-Adapted Combined Rescue
      local want_rescue=0 comb_score=""
      if ! score_lt "$b_score" "$REGRESS_SNAP_SCORE" && ! score_lt "$g_score" "$REGRESS_SNAP_SCORE"; then
        if [[ "$cur_champ" == *_stitch ]] || awk -v b="${b_score:-0}" -v g="${g_score:-0}" 'BEGIN { exit !((b + g) >= 0.98) }'; then
          want_rescue=1
        fi
      fi
      if [ "$want_rescue" = 1 ]; then
        local clog="$D/nets/g$cand.combined_rescue.log"
        echo "=== g$cand: [Two-Track/Combined Rescue] unstitched g$cand vs $cur_champ (b=${b_score:-n/a}, g=${g_score:-n/a}; $CHECK_PAIRS pairs, N1=$EVAL_N1) ($(date +%T))"
        # shellcheck disable=SC2086
        run_oom "$BIN" lattice-match \
          --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/$cur_champ" \
          --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
          --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
          --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
          --random-maps --water-maps \
          --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
          --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
          --seed $((49000 + cand)) > "$clog" 2>&1 || return 1
        sed 's/^/  [rescue] /' "$clog" | grep -E '\[rescue\] (A |B |A score |trt_timing_cache: cold static build done)' || sed 's/^/  /' "$clog"
        comb_score=$(grep -E '^A score ' "$clog" | tail -1 | awk '{print $3}')
        if score_ge "$comb_score" "$PROMOTE_SCORE"; then
          echo "g$cand" > "$D/champion_board"
          echo "g$cand" > "$D/champion_gen"
          echo "g$cand" > "$D/champion"
          [ "$CHAIN" = 1 ] && echo "g$cand" > "$D/chain"
          echo 0 > "$D/stale_gates"
          echo "  [Two-Track] COMBINED RESCUE PROMOTED unstitched g$cand (comb=$comb_score >= $PROMOTE_SCORE; b=${b_score:-n/a}, g=${g_score:-n/a})"
          return 0
        fi
        echo "  [Two-Track] Combined Rescue held $cur_champ (comb=${comb_score:-n/a} < $PROMOTE_SCORE)"
      fi
      local stale
      stale=$(( $(cat "$D/stale_gates" 2>/dev/null || echo 0) + 1 ))
      if [ "$CHAIN" = 1 ] && { [ "$stale" -ge 2 ] || score_lt "$b_score" "$REGRESS_SNAP_SCORE" || score_lt "$g_score" "$REGRESS_SNAP_SCORE"; }; then
        echo "$cur_champ" > "$D/chain"
        echo 0 > "$D/stale_gates"
        echo "  [Two-Track] neither track promoted (b=${b_score:-n/a}, g=${g_score:-n/a}, comb=${comb_score:-n/a}, stale=$stale) -> snapped chain back to $cur_champ"
      else
        echo "$stale" > "$D/stale_gates"
        echo "  [Two-Track] held champion=$cur_champ (board=$cur_board, gen=$cur_gen; b=${b_score:-n/a}, g=${g_score:-n/a}, comb=${comb_score:-n/a}, stale=$stale)"
      fi
    fi
    return 0
  fi

  # Legacy monolithic combined gate (TWO_TRACK_GATES=0)
  echo "=== g$cand: combined promotion gate vs champion $cur_champ ($CHECK_PAIRS pairs, N1=$EVAL_N1, threads=$GATE_THREADS, sessions=$GATE_SESSIONS, boards=$NUM_BOARDS) ($(date +%T))"
  local log="$D/nets/g$cand.gate.log"
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/$cur_champ" \
    --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
    --random-maps --water-maps \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
    --seed $((40000 + cand)) > "$log" 2>&1 || return 1
  sed 's/^/  /' "$log"
  local score
  score=$(grep -E '^A score ' "$log" | tail -1 | awk '{print $3}')
  if score_ge "$score" "$PROMOTE_SCORE"; then
    echo "g$cand" > "$D/champion"
    echo "g$cand" > "$D/champion_board"
    echo "g$cand" > "$D/champion_gen"
    echo "  PROMOTED g$cand as new champion (score=$score >= $PROMOTE_SCORE)"
  else
    echo "  held champion $cur_champ (g$cand score=${score:-n/a} < $PROMOTE_SCORE)"
  fi
}

anchor_gate_gen() {
  local cand=$1
  local target_name="g$cand" anchor_name
  anchor_name=$(net_name "${ANCHOR_GEN:-}")
  if [ -z "${ANCHOR_GEN:-}" ] || [ ! -f "$D/nets/$anchor_name/lattice.json" ]; then
    echo "=== g$cand: skipping fixed-anchor gate (anchor ${anchor_name:-unset} not found)"
    return 0
  fi
  if [ -f "$D/nets/g${cand}_stitch/lattice.json" ] && [ "$(champ)" = "g${cand}_stitch" ]; then
    target_name="g${cand}_stitch"
  fi
  echo "=== $target_name: read-only fixed-anchor gate vs $anchor_name ($ANCHOR_PAIRS pairs, N1=$EVAL_N1, threads=$GATE_THREADS, sessions=$GATE_SESSIONS, boards=$NUM_BOARDS) ($(date +%T))"
  local alog="$D/nets/${target_name}.anchor_${anchor_name}.log"
  # Read-only anchor diagnostic: NEVER modifies $D/champion or $D/chain!
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/$target_name" --b "${VP}$D/nets/$anchor_name" \
    --pairs "$ANCHOR_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
    --random-maps --water-maps \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
    --seed $((50000 + cand)) > "$alog" 2>&1 || return 1
  sed 's/^/  /' "$alog"
}

nospells_parity_gate_gen() {
  local cand=$1
  local target_name="g$cand"
  if [ ! -f "$NOSPELLS_REF/lattice.json" ]; then
    echo "=== g$cand: skipping nospells parity gate (missing $NOSPELLS_REF/lattice.json)"
    return 0
  fi
  if [ -f "$D/nets/g${cand}_stitch/lattice.json" ] && [ "$(champ)" = "g${cand}_stitch" ]; then
    target_name="g${cand}_stitch"
  fi
  echo "=== $target_name: read-only parity gate vs nospells:gen760 ($NOSPELLS_PAIRS pairs, N1=$NOSPELLS_N1, threads=$GATE_THREADS, sessions=$GATE_SESSIONS) ($(date +%T))"
  local nlog="$D/nets/${target_name}.vs_nospells_gen760.log"
  # Read-only pure-board parity diagnostic (non-generaling steps-match with nospells: spec)
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/$target_name" --b "nospells:$NOSPELLS_REF" \
    --pairs "$NOSPELLS_PAIRS" --n1 "$NOSPELLS_N1" --lattice-inflight "$GATE_INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --even-bid $ADV_NECRO_FLAG \
    --random-maps --water-maps \
    --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
    --seed $((60000 + cand)) > "$nlog" 2>&1 || return 1
  sed 's/^/  /' "$nlog"
}

echo "=== board10_gen_v2 cycle start: start=g$gen champ=$(champ)(board=$(champ_board),gen=$(champ_gen)) chain=$(base) two_track=$TWO_TRACK_GATES boards=$NUM_BOARDS wave=$SPELLS_WAVE det_k=$SPELLS_SP_DET_K ev_mode=$EV_MODE ply3_ebm=$PLY3_EBM lv_slots=$LV_SLOTS kp2=$K_PACK_V2 rw=$WORLD_RSPELL_CHANNELS workers=$WORKERS concurrent=$GEN_CONCURRENT rooted_tasks=$ROOTED_TASKS sessions=$LATTICE_SESSIONS N1=$N1 TARGET_T1=$TARGET_T1 turn_cap=$TURN_CAP carryover=$CARRYOVER gen_aux=$GEN_AUX mp_probs=$MP_PROBS adv_necro=$ADV_NECRO_SEL check_every=$CHECK_EVERY(board_pairs=$CHECK_PAIRS,gen_pairs=$GEN_ONLY_PAIRS) anchor=g${ANCHOR_GEN}/every=${ANCHOR_EVERY}/pairs=${ANCHOR_PAIRS} nospells_ref=every=${NOSPELLS_EVERY}/pairs=${NOSPELLS_PAIRS} oom_adj=$OOM_ADJ ($(date '+%m-%d %T'))"
echo "===   s*-era defaults baked in Rust (pw_c=8.0, c_ch1=0.8, PostCat3, TRT _kp2/_rw5, batching, even-bid, decided_n1) & Python (preset=$LEARN_PRESET, epochs=$EPOCHS, lr=$LR, opt_warm_schedule=$OPT_WARM_SCHEDULE, trunk_lr_scale=$TRUNK_LR_SCALE, mlbd_weight=$MLBD_WEIGHT, window=$WINDOW, keep_data=$KEEP_DATA, t1_batch=$T1_BATCH, t2_batch=$T2_BATCH, energy_min_group_visits=$ENERGY_MIN_GROUP_VISITS)"
echo "===   overrides: SEARCH_FLAGS='${SEARCH_FLAGS}' VP='${VP}' LEARN_FLAGS='${LEARN_FLAGS}' T1_EARLY_N1=$T1_EARLY_N1"

# Generate permanent game_id-disjoint fixed_holdout once BEFORE the g1+ training loop
if [ ! -f "$FIXED_HOLDOUT_DIR/GAME_ID_DISJOINT_LOCKED" ]; then
  echo "=== generating dedicated game_id-disjoint fixed_holdout -> $FIXED_HOLDOUT_DIR (seed=$HOLDOUT_SEED, ${HOLDOUT_WORKERS}x${HOLDOUT_GAMES_PER_WORKER} games)"
  rm -rf "$FIXED_HOLDOUT_DIR.tmp"
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-gen \
    --out "$FIXED_HOLDOUT_DIR.tmp" \
    --onnx "$D/nets/g0" \
    --workers "$HOLDOUT_WORKERS" --games "$HOLDOUT_GAMES_PER_WORKER" \
    --gen-concurrent "$GEN_CONCURRENT" --rooted-tasks "$ROOTED_TASKS" \
    --lattice-sessions "$LATTICE_SESSIONS" \
    --secs 0 \
    --n1 "$N1" --inflight "$INFLIGHT" \
    --t1-min-visits "$T1_MIN_VISITS" \
    --lview --arb-roster \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
    --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    $SEARCH_FLAGS \
    --seed "$HOLDOUT_SEED" \
    > "$D/fixed_holdout.gen.log" 2>&1 || {
      echo "ERROR: dedicated fixed_holdout generation failed" >&2
      tail -10 "$D/fixed_holdout.gen.log" >&2
      exit 1
    }
  if [ ! -f "$FIXED_HOLDOUT_DIR.tmp/gen_t1/chunk_000000.bin" ]; then
    echo "ERROR: fixed_holdout missing gen_t1/chunk_000000.bin" >&2
    exit 1
  fi
  touch "$FIXED_HOLDOUT_DIR.tmp/SPLIT_GLOBAL" "$FIXED_HOLDOUT_DIR.tmp/GENERALING" "$FIXED_HOLDOUT_DIR.tmp/GAME_ID_DISJOINT_LOCKED"
  rm -rf "$FIXED_HOLDOUT_DIR"
  mv "$FIXED_HOLDOUT_DIR.tmp" "$FIXED_HOLDOUT_DIR"
  tail -5 "$D/fixed_holdout.gen.log" | sed 's/^/  /'
fi

while [ ! -f "$D/STOP" ]; do
  sp=$(base)
  if ! is_gen_net "$D/nets/$sp"; then
    exit 1
  fi
  CO_FILE="$CARRYOVER_FILE"
  CO_NEXT="$D/data/g$gen/carryover.next"
  CARRYOVER_ARGS=()
  if [ "$CARRYOVER" = 1 ]; then
    if [ "$gen" -gt 1 ] \
       && [ -f "$D/data/g$((gen - 1))/DONE" ] \
       && [ -f "$D/data/g$((gen - 1))/carryover.next" ]; then
      mv -f "$D/data/g$((gen - 1))/carryover.next" "$CO_FILE"
    fi
    CARRYOVER_ARGS=(--carryover-in "$CO_FILE" --carryover-out "$CO_NEXT")
  fi

  if [ -f "$D/data/g$gen/DONE" ] && [ ! -f "$D/nets/g$gen/meta.json" ]; then
    echo "=== g$gen: reusing completed data/g$gen (nets/g$gen missing; skipping regenerate) ($(date +%T))"
  else
    echo "=== g$gen: generate with $sp (champion $(champ)[b=$(champ_board),g=$(champ_gen)], boards=$NUM_BOARDS, workers=$WORKERS, concurrent=$GEN_CONCURRENT, rooted_tasks=$ROOTED_TASKS, N1=$N1, TARGET_T1=$TARGET_T1, turn_cap=$TURN_CAP, carryover=$CARRYOVER) ($(date +%T))"
    for try in 1 2; do
      rm -rf "$D/data/g$gen"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-gen \
        --out "$D/data/g$gen" \
        --onnx "$D/nets/$sp" \
        --workers "$WORKERS" \
        --gen-concurrent "$GEN_CONCURRENT" --rooted-tasks "$ROOTED_TASKS" \
        --rooted-per-t1 "$ROOTED_PER_T1" \
        --lattice-sessions "$LATTICE_SESSIONS" \
        --n1 "$N1" --inflight "$INFLIGHT" \
        --target-t1 "$TARGET_T1" --secs "$GEN_SECS" \
        --t1-min-visits "$T1_MIN_VISITS" \
        --lview --arb-roster \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        "${T1_EARLY_ARGS[@]}" "${CARRYOVER_ARGS[@]}" \
        $SEARCH_FLAGS \
        --seed $((30000 + gen)) \
        > "$D/data/g$gen.log" 2>&1
      st=$?
      if [ "$st" = 0 ] \
         && [ -f "$D/data/g$gen/gen_t1/chunk_000000.bin" ] \
         && [ -d "$D/data/g$gen/t1" ] \
         && [ -d "$D/data/g$gen/t2" ] \
         && [ -d "$D/data/g$gen/t1e" ]; then
        break
      fi
      echo "  generation failed (status $st, try $try)"
      tail -10 "$D/data/g$gen.log"
      [ "$try" = 2 ] && exit 1
      sleep 30
    done

    sync "$D/data/g$gen" 2>/dev/null || sync
    touch "$D/data/g$gen/SPLIT_GLOBAL" "$D/data/g$gen/GENERALING" "$D/data/g$gen/DONE"
    if [ "$CARRYOVER" = 1 ] && [ -f "$CO_NEXT" ]; then
      mv -f "$CO_NEXT" "$CO_FILE"
    fi
    tail -5 "$D/data/g$gen.log" | sed 's/^/  /'
  fi

  # Optional fast lower-N1 Generaling-Only Auxiliary harvest (emits ONLY gen_t1/gen_t2/board_ebm + GEN_ONLY_DATA)
  if [ "$GEN_AUX" = 1 ]; then
    AUX_CO_FILE="$GEN_AUX_CARRYOVER_FILE"
    AUX_CO_NEXT="$D/data/g${gen}_genaux/carryover.next"
    AUX_CARRYOVER_ARGS=()
    if [ "$CARRYOVER" = 1 ]; then
      if [ "$gen" -gt 1 ] \
         && [ -f "$D/data/g$((gen - 1))_genaux/DONE" ] \
         && [ -f "$D/data/g$((gen - 1))_genaux/carryover.next" ]; then
        mv -f "$D/data/g$((gen - 1))_genaux/carryover.next" "$AUX_CO_FILE"
      fi
      AUX_CARRYOVER_ARGS=(--carryover-in "$AUX_CO_FILE" --carryover-out "$AUX_CO_NEXT")
    fi

    echo "=== g${gen}_genaux: fast Generaling-Only aux harvest with $sp (N1=$GEN_AUX_N1, menu_visits=$GEN_AUX_MENU_VISITS, target_mlg1=$GEN_AUX_TARGET_MLG1, secs=$GEN_AUX_SECS, carryover=$CARRYOVER) ($(date +%T))"
    aux_ok=0
    for try in 1 2; do
      rm -rf "$D/data/g${gen}_genaux"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-gen \
        --out "$D/data/g${gen}_genaux" \
        --onnx "$D/nets/$sp" \
        --workers "$WORKERS" \
        --gen-concurrent "$GEN_CONCURRENT" \
        --lattice-sessions "$LATTICE_SESSIONS" \
        --n1 "$GEN_AUX_N1" --menu-visits "$GEN_AUX_MENU_VISITS" --inflight "$INFLIGHT" \
        --target-t1 "$GEN_AUX_TARGET_MLG1" --secs "$GEN_AUX_SECS" \
        --t1-min-visits "$T1_MIN_VISITS" \
        --lview --arb-roster \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
        --generaling --gen-only-data --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        "${AUX_CARRYOVER_ARGS[@]}" \
        $SEARCH_FLAGS \
        --seed $((130000 + gen)) \
        > "$D/data/g${gen}_genaux.log" 2>&1
      st=$?
      if [ "$st" = 0 ] \
         && [ -f "$D/data/g${gen}_genaux/gen_t1/chunk_000000.bin" ] \
         && [ -f "$D/data/g${gen}_genaux/GEN_ONLY_DATA" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t1" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t2" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t1e" ]; then
        aux_ok=1
        break
      fi
      echo "  genaux harvest failed (status $st, try $try)"
      tail -10 "$D/data/g${gen}_genaux.log"
      [ "$try" = 2 ] && break
      sleep 15
    done
    if [ "$aux_ok" = 1 ]; then
      touch "$D/data/g${gen}_genaux/SPLIT_GLOBAL" "$D/data/g${gen}_genaux/GENERALING" "$D/data/g${gen}_genaux/DONE"
      if [ "$CARRYOVER" = 1 ] && [ -f "$AUX_CO_NEXT" ]; then
        mv -f "$AUX_CO_NEXT" "$AUX_CO_FILE"
      fi
      tail -5 "$D/data/g${gen}_genaux.log" | sed 's/^/  /'
    else
      echo "  warning: skipping g${gen}_genaux after 2 failed attempts (removing partial dir)"
      rm -rf "$D/data/g${gen}_genaux"
    fi
  fi

  train_gen "$gen" || exit 1

  if [ ! -f "$D/nets/g$gen/COPY" ] && [ "$CHECK_EVERY" -gt 0 ] && [ $((gen % CHECK_EVERY)) = 0 ]; then
    gate_gen "$gen" || echo "  warning: gate_gen g$gen exited non-zero"
  fi
  if [ ! -f "$D/nets/g$gen/COPY" ] && [ "$ANCHOR_EVERY" -gt 0 ] && [ "$ANCHOR_PAIRS" -gt 0 ] && [ $((gen % ANCHOR_EVERY)) = 0 ]; then
    anchor_gate_gen "$gen" || echo "  warning: anchor_gate_gen g$gen exited non-zero"
  fi
  if [ ! -f "$D/nets/g$gen/COPY" ] && [ "$NOSPELLS_EVERY" -gt 0 ] && [ "$NOSPELLS_PAIRS" -gt 0 ] && [ $((gen % NOSPELLS_EVERY)) = 0 ]; then
    nospells_parity_gate_gen "$gen" || echo "  warning: nospells_parity_gate_gen g$gen exited non-zero"
  fi

  # Prune old data dirs (main g* and g*_genaux) beyond KEEP_DATA and stale TRT caches
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/g$old" "$D/data/g${old}_genaux"
    fi
  done
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)_genaux$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/g${old}_genaux"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done

echo "=== board10_gen_v2 cycle stopped cleanly via $D/STOP ($(date '+%m-%d %T'))"
