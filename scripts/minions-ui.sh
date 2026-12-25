#!/usr/bin/env bash
# Unified local launcher for Minions of Darkness UI + Playground minions-engine (+ optional Playground web inspector).
# All services bind strictly to 127.0.0.1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOARD=7
BOARD_SET=0
GENERALING=0
NET_SPEC=""
ENGINE_BIN=""
N1=400
N1_SET=0
INFLIGHT=16
UI_PORT=8000
ENGINE_PORT=7105
LATTICE_PORT=7107
WEB_PORT=5173
START_WEB=0
START_ENGINE=1
CPU_ONLY=0

BOARD10_PHASE4_SPEC_PREFIX="pw=12/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dc=4+cth=1+tsa=0.0008+tsb=0.0001+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=0.75+ews=1:vprior=100"

usage() {
  cat <<'EOF'
Usage: scripts/minions-ui.sh [OPTIONS]

Launch the Minions of Darkness web UI integrated with Playground's minions-engine.
All servers bind strictly to 127.0.0.1.

Options:
  --board 7|10           Board variant (default: 7, or 10 with --generaling)
  --generaling           Enable 10x10 Generaling + Wave-6 Spells mode (auto-detects board10_gen_v1)
  --net <dir|spec>       Lattice net dir or player spec (auto-detected if omitted)
  --bin <path>           Path to minions-engine binary (auto-detected if omitted)
  --n1 <visits>          Default Tier-1 visits per turn (default: 400 on 7x7, 800 on 10x10)
  --inflight <n>         Tier-1 visits in flight (default: 16)
  --port <port>          Minions UI HTTP port (default: 8000)
  --engine-port <port>   minions-engine gRPC-Web port (default: 7105)
  --lattice-port <port>  minions-engine lattice JSON port (default: 7107)
  --web-port <port>      Playground web inspector Vite port (default: 5173)
  --web                  Also launch Playground web inspector (`npm --prefix web run dev`)
  --cpu                  Force CPU-only inference (CUDA_VISIBLE_DEVICES="")
  --no-engine            Connect to an already-running engine on --lattice-port
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --board) BOARD="$2"; BOARD_SET=1; shift 2 ;;
    --generaling) GENERALING=1; shift ;;
    --net) NET_SPEC="$2"; shift 2 ;;
    --bin) ENGINE_BIN="$2"; shift 2 ;;
    --n1) N1="$2"; N1_SET=1; shift 2 ;;
    --inflight) INFLIGHT="$2"; shift 2 ;;
    --port) UI_PORT="$2"; shift 2 ;;
    --engine-port) ENGINE_PORT="$2"; shift 2 ;;
    --lattice-port) LATTICE_PORT="$2"; shift 2 ;;
    --web-port) WEB_PORT="$2"; shift 2 ;;
    --web) START_WEB=1; shift ;;
    --cpu) CPU_ONLY=1; shift ;;
    --no-engine) START_ENGINE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$GENERALING" == "1" && "$BOARD_SET" == "0" ]]; then
  BOARD=10
fi

if [[ "$BOARD" != "7" && "$BOARD" != "10" ]]; then
  echo "Error: --board must be 7 or 10 (got '$BOARD')" >&2
  exit 2
fi

if [[ "$BOARD" == "10" ]]; then
  if [[ "$N1_SET" == "0" ]]; then
    N1=800
  fi
  if [[ "$CPU_ONLY" != "1" ]]; then
    export LATTICE_CUDA_GRAPH=1
  fi
  export LATTICE_SPAWN_INHERIT=1 \
    STEPS_DP_REALIZE=1 \
    LATTICE_EVICT=1 \
    STEPS_INC=1 \
    LATTICE_ONE_STREAM=1 \
    LATTICE_HS_CACHE=1 \
    LATTICE_SINK_TRUNKS=0 \
    STEPS_HANDOFF_BUDGET=64 \
    STEPS_FATE_DISPROVE=1 \
    STEPS_LEGAL=1 \
    STEPS_EXACT_MEMO=1 \
    MIMALLOC_PURGE_DELAY=500
fi

if [[ "$CPU_ONLY" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
fi

if [[ -f "$ROOT/scripts/ort-env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/scripts/ort-env.sh"
fi

detect_binary() {
  if [[ -n "$ENGINE_BIN" ]]; then
    echo "$ENGINE_BIN"
    return
  fi
  if [[ "$GENERALING" == "1" ]]; then
    local cands=(
      "$ROOT/target-gen/release/minions-engine"
      "$ROOT/target-gen/debug/minions-engine"
      "$ROOT/target-board10/release/minions-engine"
      "$ROOT/target-board10/debug/minions-engine"
      "$ROOT/data/models/minions/board10_gen_v1/bin/minions-engine.gen"
    )
    for cand in "${cands[@]}"; do
      if [[ -x "$cand" ]] && grep -q "gen_board_apply" "$cand" 2>/dev/null; then
        echo "$cand"
        return
      fi
    done
    # No binary with the new Generaling UI routes found; return any existing candidate so caller can report clearly.
    for cand in "${cands[@]}"; do
      if [[ -x "$cand" ]]; then
        echo "$cand"
        return
      fi
    done
    echo ""
    return
  fi
  if [[ "$BOARD" == "10" ]]; then
    for cand in \
      "$ROOT/data/models/minions/board10/bin/minions-engine.cycle" \
      "$ROOT/target-board10/release/minions-engine" \
      "$ROOT/target-board10/debug/minions-engine" \
      "$ROOT/data/models/minions/board10/bin/minions-engine"; do
      if [[ -x "$cand" ]]; then
        echo "$cand"
        return
      fi
    done
  else
    for cand in \
      "$ROOT/target/release/minions-engine" \
      "$ROOT/target/debug/minions-engine"; do
      if [[ -x "$cand" ]]; then
        echo "$cand"
        return
      fi
    done
  fi
  echo ""
}

detect_net() {
  if [[ -n "$NET_SPEC" ]]; then
    echo "$NET_SPEC"
    return
  fi
  if [[ "$GENERALING" == "1" ]]; then
    if [[ -f "$ROOT/data/models/minions/board10_gen_v1/champion" ]]; then
      local champ champ_dir
      champ="$(tr -d '[:space:]' < "$ROOT/data/models/minions/board10_gen_v1/champion")"
      champ="${champ#gen}"
      champ="${champ#g}"
      champ_dir="$ROOT/data/models/minions/board10_gen_v1/nets/g${champ}"
      if [[ -f "$champ_dir/tier1_board.onnx" || -f "$champ_dir/tier1.onnx" ]]; then
        echo "$champ_dir"
        return
      fi
    fi
    local latest
    latest="$(find "$ROOT/data/models/minions/board10_gen_v1/nets" -maxdepth 1 -type d -name 'g*' 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$latest" && ( -f "$latest/tier1_board.onnx" || -f "$latest/tier1.onnx" ) ]]; then
      echo "$latest"
      return
    fi
  fi
  if [[ "$BOARD" == "10" ]]; then
    if [[ -f "$ROOT/data/models/minions/board10/champion" ]]; then
      local champ champ_dir
      champ="$(tr -d '[:space:]' < "$ROOT/data/models/minions/board10/champion")"
      champ="${champ#gen}"
      champ_dir="$ROOT/data/models/minions/board10/nets/gen${champ}"
      if [[ -f "$champ_dir/tier1.onnx" ]]; then
        echo "${BOARD10_PHASE4_SPEC_PREFIX}:${champ_dir}"
        return
      fi
    fi
    local latest
    latest="$(find "$ROOT/data/models/minions/board10/nets" -maxdepth 1 -type d -name 'gen*' 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$latest" && -f "$latest/tier1.onnx" ]]; then
      echo "${BOARD10_PHASE4_SPEC_PREFIX}:${latest}"
      return
    fi
  else
    if [[ -f "$ROOT/data/models/minions/lattice537/champion" ]]; then
      local champ
      champ="$(tr -d '[:space:]' < "$ROOT/data/models/minions/lattice537/champion")"
      if [[ -f "$ROOT/data/models/minions/lattice537/nets/gen${champ}/tier1.onnx" ]]; then
        echo "$ROOT/data/models/minions/lattice537/nets/gen${champ}"
        return
      fi
    fi
    local latest
    latest="$(find "$ROOT/data/models/minions/lattice537/nets" -maxdepth 1 -type d -name 'gen*' 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$latest" && -f "$latest/tier1.onnx" ]]; then
      echo "$latest"
      return
    fi
  fi
  echo ""
}

PIDS=()
cleanup() {
  local code=$?
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "$code"
}
trap cleanup EXIT INT TERM

if [[ "$START_ENGINE" == "1" ]]; then
  NET_SPEC="$(detect_net)"
  if [[ -z "$NET_SPEC" ]]; then
    echo "Error: could not locate a trained lattice net for ${BOARD}x${BOARD}. Pass --net <dir|spec>." >&2
    exit 1
  fi
  ENGINE_BIN="$(detect_binary)"
  BIN_HAS_GEN_UI=1
  if [[ "$GENERALING" == "1" && -n "$ENGINE_BIN" ]] && ! grep -q "gen_board_apply" "$ENGINE_BIN" 2>/dev/null; then
    BIN_HAS_GEN_UI=0
  fi
  SERVE_ARGS=(
    serve
    --addr "127.0.0.1:${ENGINE_PORT}"
    --lattice-http "127.0.0.1:${LATTICE_PORT}"
    --lattice-net "$NET_SPEC"
    --lattice-n1 "$N1"
    --lattice-inflight "$INFLIGHT"
  )
  if [[ "$GENERALING" == "1" ]]; then
    SERVE_ARGS+=(--generaling --split-global --spells-wave 6)
  fi
  if [[ "$CPU_ONLY" == "1" && -n "$ENGINE_BIN" && "$BIN_HAS_GEN_UI" == "1" ]]; then
    SERVE_ARGS+=(--ep cpu)
    echo "[minions-ui] Starting ${BOARD}x${BOARD} CPU-only minions-engine: $ENGINE_BIN"
    echo "[minions-ui] Lattice net: $NET_SPEC (n1=$N1, inflight=$INFLIGHT, generaling=$GENERALING)"
    "$ENGINE_BIN" "${SERVE_ARGS[@]}" &
    ENGINE_PID=$!
    PIDS+=("$ENGINE_PID")
  elif [[ "$CPU_ONLY" == "1" ]]; then
    if [[ "$GENERALING" == "1" && -n "$ENGINE_BIN" && "$BIN_HAS_GEN_UI" == "0" ]]; then
      echo "[minions-ui] Warning: $ENGINE_BIN predates the Generaling UI routes (/gen_board_apply); falling back to cargo CPU server (build a fresh binary with: CARGO_TARGET_DIR=target-gen cargo build --release -p minions-engine --features board10)." >&2
    fi
    echo "[minions-ui] Starting ${BOARD}x${BOARD} CPU-only lattice HTTP server (net: $NET_SPEC, n1=$N1, inflight=$INFLIGHT, generaling=$GENERALING)"
    CARGO_ARGS=(test --release --manifest-path "$ROOT/Cargo.toml" -p minions-engine --lib lattice_ui::tests::serve_cpu_for_test)
    if [[ "$GENERALING" == "1" ]]; then
      CARGO_ARGS+=(--features board10 --target-dir "$ROOT/target-gen")
    elif [[ "$BOARD" == "10" ]]; then
      CARGO_ARGS+=(--features board10 --target-dir "$ROOT/target-board10")
    fi
    MINIONS_CPU_SERVE_ADDR="127.0.0.1:${LATTICE_PORT}" \
    MINIONS_CPU_SERVE_NET="$NET_SPEC" \
    MINIONS_CPU_SERVE_N1="$N1" \
    MINIONS_CPU_SERVE_INFLIGHT="$INFLIGHT" \
    MINIONS_CPU_SERVE_GENERALING="$GENERALING" \
    MINIONS_CPU_SERVE_SPELLS_WAVE="$([[ "$GENERALING" == "1" ]] && echo 6 || echo 0)" \
    cargo "${CARGO_ARGS[@]}" -- --ignored --exact --nocapture &
    ENGINE_PID=$!
    PIDS+=("$ENGINE_PID")
  else
    if [[ -z "$ENGINE_BIN" ]]; then
      echo "Error: could not locate minions-engine binary for ${BOARD}x${BOARD}. Build it or pass --bin <path>." >&2
      exit 1
    fi
    if [[ "$GENERALING" == "1" && "$BIN_HAS_GEN_UI" == "0" ]]; then
      echo "Error: selected binary ($ENGINE_BIN) does not include the Generaling UI HTTP routes (/gen_board_apply)." >&2
      echo "Build a fresh binary with: CARGO_TARGET_DIR=target-gen cargo build --release -p minions-engine --features board10" >&2
      exit 1
    fi
    echo "[minions-ui] Starting ${BOARD}x${BOARD} minions-engine: $ENGINE_BIN"
    echo "[minions-ui] Lattice net: $NET_SPEC (n1=$N1, inflight=$INFLIGHT, generaling=$GENERALING)"
    "$ENGINE_BIN" "${SERVE_ARGS[@]}" &
    ENGINE_PID=$!
    PIDS+=("$ENGINE_PID")
  fi

  echo -n "[minions-ui] Waiting for lattice HTTP at http://127.0.0.1:${LATTICE_PORT}/last "
  READY=0
  for _ in $(seq 1 120); do
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "FAILED (engine exited early)" >&2
      exit 1
    fi
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${LATTICE_PORT}/last', timeout=1).read()" >/dev/null 2>&1; then
      READY=1
      break
    fi
    echo -n "."
    sleep 0.5
  done
  if [[ "$READY" != "1" ]]; then
    echo " TIMEOUT" >&2
    exit 1
  fi
  echo " ready!"
fi

if [[ "$START_WEB" == "1" ]]; then
  echo "[minions-ui] Starting Playground web inspector on http://127.0.0.1:${WEB_PORT}"
  (
    cd "$ROOT/web"
    VITE_MINIONS_N="$BOARD" \
    VITE_ENGINE_PORT="$ENGINE_PORT" \
    VITE_LATTICE_PORT="$LATTICE_PORT" \
    VITE_MINIONS_UI_URL="http://127.0.0.1:${UI_PORT}" \
    npm run dev -- --host 127.0.0.1 --port "$WEB_PORT"
  ) &
  PIDS+=("$!")
fi

export MINIONS_DATA_DIR="${MINIONS_DATA_DIR:-${ROOT}/data/minions-ui}"
mkdir -p "$MINIONS_DATA_DIR"
export MINIONS_PLAYGROUND_ENGINE_URL="http://127.0.0.1:${LATTICE_PORT}"
export MINIONS_PLAYGROUND_WEB_URL="http://127.0.0.1:${WEB_PORT}"
export PYTHONPATH="${ROOT}/minions-python${PYTHONPATH:+:${PYTHONPATH}}"

echo ""
echo "================================================================"
echo "  Minions of Darkness UI (Playground AI): http://127.0.0.1:${UI_PORT}/playground"
echo "  Playground Lattice Engine JSON:         http://127.0.0.1:${LATTICE_PORT}/last"
if [[ "$START_WEB" == "1" ]]; then
echo "  Playground Lattice Inspector (web):     http://127.0.0.1:${WEB_PORT}/?view=play&game=minions"
fi
echo "================================================================"
echo ""

python3 -m minions.app --host 127.0.0.1 --port "$UI_PORT" &
UI_PID=$!
PIDS+=("$UI_PID")

if [[ -n "${ENGINE_PID:-}" ]]; then
  wait -n "$ENGINE_PID" "$UI_PID"
else
  wait "$UI_PID"
fi
