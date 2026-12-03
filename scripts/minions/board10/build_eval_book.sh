#!/bin/bash
# build_eval_book.sh [net_dir] [out_path]:
# Build a balanced Turn-2 board10 opening book (MOPN format) for offline fixed-suite A/Bs
# (or eval_match.sh via EVAL_BOOK=<out_path>).
# Step 1: sample CANDIDATES (default 512; 1024 when RANDOM_MAPS=1 or WATER_MAPS=1) Turn-2 even-bid positions via
#         `lattice-gen --refill-to` (adding `--random-map-frac 1.0` when RANDOM_MAPS=1, and `--water-frac 1.0` when WATER_MAPS=1).
# Step 2: screen them via `filter-openings` at n1=200, |q_200 - 0.50| <= 0.03, keeping COUNT
#         (default 64 -> eval_book_64.bin; 128 -> eval_book_rmap_128.bin when RANDOM_MAPS=1;
#         128 -> eval_book_water_128.bin when WATER_MAPS=1).
# Run in a clean maintenance window (when cycle.sh is stopped) so GPU memory is not shared.
set -euo pipefail

cd /home/matir/playground
if [ "${DRY_RUN:-0}" != 1 ]; then
  source scripts/ort-env.sh > /dev/null
fi

D=data/models/minions/board10
BIN=${BIN:-$D/bin/minions-engine.cycle}
CHAMP=$(cat "$D/champion" 2>/dev/null || echo 416)
NET=${1:-${NET:-$D/nets/gen$CHAMP}}

RANDOM_MAPS="${RANDOM_MAPS:-0}"
WATER_MAPS="${WATER_MAPS:-0}"
if [ "$WATER_MAPS" = 1 ]; then
  RANDOM_MAP_FRAC="${RANDOM_MAP_FRAC:-1.0}"
  WATER_FRAC="${WATER_FRAC:-1.0}"
elif [ "$RANDOM_MAPS" = 1 ]; then
  RANDOM_MAP_FRAC="${RANDOM_MAP_FRAC:-1.0}"
  WATER_FRAC="${WATER_FRAC:-0}"
else
  RANDOM_MAP_FRAC="${RANDOM_MAP_FRAC:-0}"
  WATER_FRAC="${WATER_FRAC:-0}"
fi
IS_RMAP=0
if awk -v f="$RANDOM_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  IS_RMAP=1
fi
IS_WATER=0
if awk -v f="$WATER_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  IS_WATER=1
fi
if [ "$IS_WATER" = 1 ] && [ "$IS_RMAP" != 1 ]; then
  echo "build_eval_book: WATER_FRAC=$WATER_FRAC requires RANDOM_MAP_FRAC > 0 (got $RANDOM_MAP_FRAC)" >&2
  exit 1
fi

if [ "$IS_WATER" = 1 ]; then
  COUNT=${COUNT:-128}
  CANDIDATES=${CANDIDATES:-1024}
  DEFAULT_OUT="$D/eval_book_water_${COUNT}.bin"
elif [ "$IS_RMAP" = 1 ]; then
  COUNT=${COUNT:-128}
  CANDIDATES=${CANDIDATES:-1024}
  DEFAULT_OUT="$D/eval_book_rmap_${COUNT}.bin"
else
  COUNT=${COUNT:-64}
  CANDIDATES=${CANDIDATES:-512}
  DEFAULT_OUT="$D/eval_book_${COUNT}.bin"
fi
OUT=${2:-${OUT:-$DEFAULT_OUT}}
N1=${N1:-200}
TOL=${TOL:-0.03}
INFLIGHT=${INFLIGHT:-16}
THREADS=${THREADS:-8}
SEED=${SEED:-4242}
OPEN_TURNS=${OPEN_TURNS:-2}
HANDICAP=${HANDICAP:-3}
LATTICE_SESSIONS=${LATTICE_SESSIONS:-2}

export MINIONS_N=10
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.46}
export STEPS_HANDOFF_BUDGET=${STEPS_HANDOFF_BUDGET:-64}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export STEPS_INC=${STEPS_INC:-1}
export STEPS_DP_REALIZE=${STEPS_DP_REALIZE:-1}
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-500}
export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-64}
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SPAWN_INHERIT=${LATTICE_SPAWN_INHERIT:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-0}
export LATTICE_EVICT=${LATTICE_EVICT:-1}
export LATTICE_CUDA_GRAPH=${LATTICE_CUDA_GRAPH:-1}

DEFAULT_VP="pw=12/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dc=4+cth=1+tsa=0.0008+tsb=0.0001+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=0.75+ews=1:vprior=100:"
VP=${VP:-$DEFAULT_VP}

if [ "${DRY_RUN:-0}" != 1 ]; then
  if [ "${ALLOW_CONCURRENT:-0}" != 1 ]; then
    if ps -eo args | grep -qE "^bash $D/cycle\.sh|minions_lattice_learner\.py"; then
      echo "build_eval_book: board10 cycle/learner is running; stop it first or pass ALLOW_CONCURRENT=1" >&2
      exit 1
    fi
  fi
  if [ ! -x "$BIN" ]; then
    echo "build_eval_book: missing executable binary: $BIN" >&2
    exit 1
  fi
  if [ ! -f "$NET/meta.json" ]; then
    echo "build_eval_book: missing net dir (no meta.json): $NET" >&2
    exit 1
  fi
  TMP=$(mktemp -d "${TMPDIR:-/tmp}/b10_eval_book.XXXXXX")
  trap 'rm -rf "$TMP"' EXIT
else
  TMP="${TMPDIR:-/tmp}/b10_eval_book.DRY_RUN"
fi

GEN_CMD=(
  "$BIN" lattice-gen
  --out "$TMP/gen"
  --onnx "$NET"
  --seed "$SEED"
  --pool "$TMP/raw.bin"
  --refill-to "$CANDIDATES"
  --open-even-bid-frac 1.0
  --open-even-bid-turns "$OPEN_TURNS"
  --handicap "$HANDICAP"
  --workers "$THREADS"
  --lattice-sessions "$LATTICE_SESSIONS"
  --cuda-graph
)
if [ "$IS_RMAP" = 1 ]; then
  GEN_CMD+=(--random-map-frac "$RANDOM_MAP_FRAC")
fi
if [ "$IS_WATER" = 1 ]; then
  GEN_CMD+=(--water-frac "$WATER_FRAC")
fi

FILTER_CMD=(
  "$BIN" filter-openings
  --net "${VP}${NET}"
  --pool "$TMP/raw.bin"
  --out "${OUT}.tmp"
  --n1 "$N1"
  --inflight "$INFLIGHT"
  --tol "$TOL"
  --count "$COUNT"
  --threads "$THREADS"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN: GEN_CMD=${GEN_CMD[*]}"
  echo "DRY_RUN: FILTER_CMD=${FILTER_CMD[*]}"
  echo "DRY_RUN: OUT=$OUT RANDOM_MAPS=$RANDOM_MAPS RANDOM_MAP_FRAC=$RANDOM_MAP_FRAC WATER_MAPS=$WATER_MAPS WATER_FRAC=$WATER_FRAC EVEN_BID_TARGET=$EVEN_BID_TARGET LATTICE_SPAWN_INHERIT=$LATTICE_SPAWN_INHERIT LATTICE_FOLLOW_SPAWN_MRV=$LATTICE_FOLLOW_SPAWN_MRV STEPS_DP_REALIZE=$STEPS_DP_REALIZE STEPS_INC=$STEPS_INC STEPS_LEGAL=$STEPS_LEGAL STEPS_FATE_DISPROVE=$STEPS_FATE_DISPROVE STEPS_EXACT_MEMO=$STEPS_EXACT_MEMO STEPS_HANDOFF_BUDGET=$STEPS_HANDOFF_BUDGET LATTICE_SINK_TRUNKS=$LATTICE_SINK_TRUNKS LATTICE_EVICT=$LATTICE_EVICT LATTICE_ONE_STREAM=$LATTICE_ONE_STREAM"
  exit 0
fi

echo "=== build_eval_book: generating $CANDIDATES Turn-$OPEN_TURNS even-bid candidates with $NET (seed=$SEED, random_map_frac=$RANDOM_MAP_FRAC, water_frac=$WATER_FRAC)"
"${GEN_CMD[@]}"

echo "=== build_eval_book: filtering to $COUNT openings at n1=$N1 tol=$TOL (|q - 0.50| <= $TOL)"
"${FILTER_CMD[@]}"

kept=$(python3 -c '
import os, struct, sys
p = sys.argv[1]
sz = os.path.getsize(p) if os.path.exists(p) else 0
if sz < 8:
    print(0)
    sys.exit(0)
with open(p, "rb") as f:
    h = f.read(8)
rec = struct.unpack("<I", h[4:8])[0]
print((sz - 8) // rec if h[:4] == b"MOPN" and rec > 0 else 0)
' "${OUT}.tmp")

if [ "$kept" -lt "$COUNT" ] && [ "${ALLOW_SHORT:-0}" != 1 ]; then
  echo "build_eval_book: only kept $kept of $COUNT openings (raise CANDIDATES or pass ALLOW_SHORT=1)" >&2
  rm -f "${OUT}.tmp"
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
mv -f "${OUT}.tmp" "$OUT"
echo "=== build_eval_book: wrote $kept balanced Turn-$OPEN_TURNS openings to $OUT"
