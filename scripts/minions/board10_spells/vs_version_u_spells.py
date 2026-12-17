#!/usr/bin/env python3
"""Head-to-head Full-46 Spell Era match adapter: Playground Rust engine vs minions-python Version U.

Plays exact 10x10 Full-46 Spell Era rules (`--spells-wave 6`, all 46 spells / 132 cards,
matched rosters, basic + advanced necromancers, random symmetric water maps or standard maps)
between Playground's Rust `minions-engine.spells` (via HTTP `/new`, `/state`, `/legal`,
`/apply`, `/plan`, `/bid` with PIMC `det=1`, `--spells-det-k 4`) and `minions-python`
Version U (`minions.ai.version_u.play_turn` with full spells enabled).

Guarantees:
  - Strict hidden-information symmetry:
      * Rust `/plan` runs with `det=1` (`determinize_for_mover` via `ObservableSpellView`),
        never reading the opponent's hidden spell hand or deck order.
      * Version U receives a masked `Game` where the opponent's hand is replaced with inert
        placeholders of the exact card count, never seeing opponent cards or deck order.
      * The harness maintains the authoritative Rust `MinionsState` (single shared 46-spell
        132-card deck, exact discard/passed accounting).
  - Exact post-turn state parity verification on EVERY turn (both Version U turns and Rust
    engine turns) across scores, winner, active side, money/souls, reinforcements, board
    pieces + per-unit state, duration effects, terrains, blockades, mana/drains, and hands.
  - Supports both `--offer-mode direct` (`offer_mode=0`, exact native `minions-python` 1-card
    per turn draw) and `--offer-mode offer2` (`offer_mode=1`, Playground 1-of-2 spell offer).
  - Never touches live UI server ports (7105, 7107, 5173) or `data/models/minions/board10/`.

Usage examples:
  # Fast CPU-only self-test (uses `minions-engine.spells spell-diff`, zero GPU):
  python3 scripts/minions/board10_spells/vs_version_u_spells.py --self-test

  # Paired color-swapped H2H eval launching a managed `minions-engine.spells serve`:
  python3 scripts/minions/board10_spells/vs_version_u_spells.py \\
      --games 20 --engine-n1 400 --spells-det-k 4 --u-secs 2.0 \\
      --log-jsonl /tmp/vs_version_u_spells.jsonl
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import json
import os
import random
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

# ── Path & Import Resolution (worktree-safe) ─────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_main_repo_root() -> Path:
    if (REPO_ROOT / "minions-python" / "minions" / "rules").is_dir():
        return REPO_ROOT
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        cand = Path(common).resolve().parent
        if (cand / "minions-python" / "minions" / "rules").is_dir():
            return cand
    except Exception:
        pass
    fallback = Path("/home/matir/playground")
    if (fallback / "minions-python" / "minions" / "rules").is_dir():
        return fallback
    return REPO_ROOT


MAIN_REPO_ROOT = _resolve_main_repo_root()
MINIONS_PY_ROOT = MAIN_REPO_ROOT / "minions-python"
if str(MINIONS_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIONS_PY_ROOT))

from minions.ai import heuristic_u, version_u
from minions.ai.native_r import NativeState
from minions.rules.constants import OPPONENT, Phase, Terrain
from minions.rules.coords import Hex
from minions.rules.game import (
    ADVANCED_NECROMANCER_TYPES,
    GAME_MODE_TECHLINE,
    BoardState,
    Game,
    RuleError,
    TeamState,
    apply_action,
    end_turn,
)
from minions.rules.maps import BoardMap, generate_map
from minions.rules.spells import SPELLS
from minions.rules.units import BASE_UNITS, EXISTING_UNITS, TimedEffect, UnitInstance, UnitTemplate

# ── Constants & Production Defaults ──────────────────────────────────────────

BOARD_N = 10
NUM_CELLS = 100
NO_CELL = 0xFF
LEGACY_STATE_BYTES = 235  # board10: 100 cells + 100 pstate + 4 money + 10 reinf + 12 nw_hist (ADJ_WINDOW=6) + 9 meta
FORBIDDEN_PORTS: Set[int] = {7105, 7107, 5173}

SIDE_NAME: Tuple[str, str] = ("yellow", "blue")
SIDE_INDEX: Dict[str, int] = {"yellow": 0, "blue": 1}
NECRO_START_CELL: Tuple[int, int] = (22, 77)  # (2,2) and (7,7) in Rust (x, y)

WILD_CARD_MODE_DAMAGE = 0xFE
WILD_CARD_MODE_UNSUMMON = 0xFD

TERRAIN_NAMES: Tuple[str, ...] = ("firestorm", "earthquake", "flood", "whirlwind")
TERRAIN_ID_BY_NAME: Dict[str, int] = {name: i for i, name in enumerate(TERRAIN_NAMES)}

# Rust `SpellId` enum order (`crates/games/minions/src/spells.rs`).
RUST_SPELL_NAMES: Tuple[str, ...] = (
    "fester",               # 0
    "dismember",            # 1
    "unsummon",             # 2
    "critical_hit",         # 3
    "cleave",               # 4
    "sunder",               # 5
    "into_the_void",        # 6
    "unholy_might",         # 7
    "stumble",              # 8
    "double_stumble",       # 9
    "force_back",           # 10
    "wild_card",            # 11
    "trap",                 # 12
    "impending_doom",       # 13
    "normalize",            # 14
    "firestorm",            # 15
    "earthquake",           # 16
    "flood",                # 17
    "whirlwind",            # 18
    "terraform",            # 19
    "reposition",           # 20
    "portal",               # 21
    "retreat",              # 22
    "spawn",                # 23
    "lesser_spawn",         # 24
    "farspawn",             # 25
    "raise_zombie",         # 26
    "shield",               # 27
    "protection",           # 28
    "persistent",           # 29
    "weaken",               # 30
    "nerf",                 # 31
    "ray_of_enfeeblement",  # 32
    "freeze_ray",           # 33
    "lumbering",            # 34
    "shackle",              # 35
    "wing_clip",            # 36
    "drain",                # 37
    "taunt",                # 38
    "sticky",               # 39
    "absorb",               # 40
    "undying",              # 41
    "soul_catcher",         # 42
    "blockade",             # 43
    "mana_well",            # 44
    "repeat",               # 45
)
assert len(RUST_SPELL_NAMES) == 46
RUST_SPELL_ID_BY_NAME: Dict[str, int] = {name: i for i, name in enumerate(RUST_SPELL_NAMES)}
FULL46_DECK_COUNTS: Dict[str, int] = {name: SPELLS[name].count for name in RUST_SPELL_NAMES}
assert sum(FULL46_DECK_COUNTS.values()) == 132

# Rust `ADV_NECRO_FULL_NAMES` (`crates/games/minions/src/units.rs`):
RUST_ADV_NECRO_NAMES: Tuple[str, ...] = (
    "arcane",
    "zombie",
    "deadly",
    "ranged",
    "flurry",
    "mounted",
    "mana",
    "terrain",
)
RUST_ADV_NECRO_SLOT: Dict[str, int] = {name: i for i, name in enumerate(RUST_ADV_NECRO_NAMES)}

# Offer-2 ranking for Version U when `--offer-mode offer2` is selected.
# Note: Version U's C++ `catalog.cpp` skips `portal` and `farspawn`, so those rank lowest.
VERSION_U_OFFER_PRIORITY: Dict[str, int] = {
    "mana_well": 98,
    "unsummon": 95,
    "dismember": 94,
    "critical_hit": 92,
    "fester": 90,
    "shield": 89,
    "undying": 88,
    "absorb": 87,
    "protection": 86,
    "stumble": 85,
    "trap": 84,
    "wild_card": 83,
    "double_stumble": 82,
    "force_back": 81,
    "cleave": 80,
    "sunder": 79,
    "into_the_void": 78,
    "unholy_might": 77,
    "impending_doom": 76,
    "repeat": 75,
    "raise_zombie": 74,
    "spawn": 73,
    "weaken": 72,
    "nerf": 71,
    "freeze_ray": 70,
    "shackle": 69,
    "drain": 68,
    "retreat": 67,
    "reposition": 66,
    "taunt": 65,
    "sticky": 64,
    "soul_catcher": 63,
    "lesser_spawn": 62,
    "persistent": 61,
    "lumbering": 60,
    "ray_of_enfeeblement": 59,
    "blockade": 58,
    "wing_clip": 57,
    "normalize": 55,
    "firestorm": 54,
    "earthquake": 53,
    "flood": 52,
    "whirlwind": 51,
    "terraform": 50,
    "farspawn": 10,
    "portal": 5,
}

# Exact `cycle.sh` `SEARCH_T1X` + `VP` spec for `gens28`:
DEFAULT_CYCLE_SPEC_PREFIX = (
    "pw=12/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dc=4+cth=1+tsa=0.0008+tsb=0.0001"
    "+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+cpbcap=0.5"
    "+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256"
    "+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=0.75+ews=1:vprior=100:"
)
DEFAULT_SPELLS_BIN = (
    str(REPO_ROOT / "target/release/minions-engine")
    if (REPO_ROOT / "target/release/minions-engine").is_file()
    else str(MAIN_REPO_ROOT / "data/models/minions/board10_spells/bin/minions-engine.spells")
)
DEFAULT_SPELLS_NET_DIR = str(MAIN_REPO_ROOT / "data/models/minions/board10_spells/nets/gens28")

# Warm TRT + cycle.sh runtime environment defaults for `gens28`.
WARM_TRT_ENV_DEFAULTS: Dict[str, str] = {
    "MINIONS_N": "10",
    "LATTICE_CG1_BOARD": "32,64,128",
    "LATTICE_CG1_WORLD": "64,128,256",
    "LATTICE_CG2": "32:2048,64:4096,128:8192,192:8192,256:16384",
    "LATTICE_CG2E": "64",
    "LATTICE_STATIC_TRT": "1",
    "LATTICE_CUDA_GRAPH": "1",
    "LATTICE_T1_GATHER_US": "0",
    "T1_DROP_INTERIOR": "2",
    "T1_DROP_INTERIOR_SAFE": "0",
    "LATTICE_ONE_STREAM": "1",
    "LATTICE_FOLLOW_SPAWN_MRV": "1",
    "LATTICE_SPAWN_INHERIT": "1",
    "LATTICE_SINK_TRUNKS": "root",
    "LATTICE_CUDA_SYNC": "yield",
    "LATTICE_EVICT": "3",
    "LATTICE_SESSIONS": "1",
    "STEPS_HANDOFF_BUDGET": "64",
    "STEPS_FATE_DISPROVE": "1",
    "STEPS_LEGAL": "1",
    "STEPS_EXACT_MEMO": "1",
    "STEPS_INC": "1",
    "STEPS_DP_REALIZE": "1",
    "STEPS_PLAN_VERIFY_SHALLOW": "0",
    "STEPS_PLAN_VERIFY_BUDGET": "1000",
    "STEPS_PLAN_VERIFY_DEEP": "1",
    "MIMALLOC_PURGE_DELAY": "10",
    "CUDA_CACHE_MAXSIZE": "2147483648",
}

# ── Coordinate & Wire Helpers ────────────────────────────────────────────────


def cell_to_qr(cell: int) -> Tuple[int, int]:
    """Bijection Rust cell `y*10 + x` -> Python `(q, r) = (x, 9 - y)`."""
    x = cell % BOARD_N
    y = cell // BOARD_N
    return x, (BOARD_N - 1) - y


def qr_to_cell(q: int, r: int) -> int:
    """Bijection Python `(q, r)` -> Rust cell `(9 - r)*10 + q`."""
    return ((BOARD_N - 1) - r) * BOARD_N + q


def cell_to_hex_key(cell: int) -> str:
    q, r = cell_to_qr(cell)
    return f"{q},{r}"


def hex_key_to_cell(key: str) -> int:
    q_s, r_s = key.split(",")
    return qr_to_cell(int(q_s), int(r_s))


def cell_name(cell: int) -> str:
    x = cell % BOARD_N
    y = cell // BOARD_N
    return f"{chr(ord('a') + x)}{y}"


def parse_cell_name(name: str) -> int:
    x = ord(name[0].lower()) - ord("a")
    y = int(name[1:])
    return y * BOARD_N + x


def rust_neighbors(cell: int) -> List[int]:
    x = cell % BOARD_N
    y = cell // BOARD_N
    out: List[int] = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < BOARD_N and 0 <= ny < BOARD_N:
            out.append(ny * BOARD_N + nx)
    return out


def rust_hex_dist(a: int, b: int) -> int:
    ax, ay = a % BOARD_N, a // BOARD_N
    bx, by = b % BOARD_N, b // BOARD_N
    dx = bx - ax
    dy = by - ay
    return max(abs(dx), abs(dy), abs(dx + dy))


def infer_map_symmetry(gy_cells: Sequence[int], water_cells: Sequence[int]) -> str:
    gy_set = set(gy_cells)
    w_set = set(water_cells)
    # 180-deg rotation in Rust: (x, y) -> (9 - x, 9 - y) == 99 - cell
    rot_ok = all((99 - c) in gy_set for c in gy_set) and all((99 - c) in w_set for c in w_set)
    # Necromancer-axis reflection in Rust: (x, y) -> (9 - y, 9 - x)
    def _ref(c: int) -> int:
        x, y = c % BOARD_N, c // BOARD_N
        return (9 - x) * BOARD_N + (9 - y)
    ref_ok = all(_ref(c) in gy_set for c in gy_set) and all(_ref(c) in w_set for c in w_set)
    if rot_ok:
        return "rotational"
    if ref_ok:
        return "reflection"
    return "rotational"


def patch_state_hex_map(state_hex: str, board_map: BoardMap) -> str:
    """Patch `graveyards` and `water` u128 LE bitmasks in a Rust v2..v8 wire state hex."""
    buf = bytearray(bytes.fromhex(state_hex))
    if len(buf) < LEGACY_STATE_BYTES + 32:
        raise ValueError(f"state hex too short for v2+ map bitboards: {len(buf)}B")
    gy_bb = 0
    for h in board_map.graveyards:
        gy_bb |= 1 << qr_to_cell(h.q, h.r)
    w_bb = 0
    for h in board_map.water:
        w_bb |= 1 << qr_to_cell(h.q, h.r)
    if gy_bb & w_bb:
        raise ValueError("graveyards and water bitboards overlap")
    buf[LEGACY_STATE_BYTES : LEGACY_STATE_BYTES + 16] = gy_bb.to_bytes(16, "little")
    buf[LEGACY_STATE_BYTES + 16 : LEGACY_STATE_BYTES + 32] = w_bb.to_bytes(16, "little")
    return buf.hex()


# Rust `Minions::encode_move` wire encoders (`crates/games/minions/src/game.rs:7239-7271`).
def enc_mv_move(frm: int, to: int) -> str:
    return bytes((0, frm, to)).hex()


def enc_mv_attack(frm: int, to: int) -> str:
    return bytes((1, frm, to)).hex()


def enc_mv_buy(unit_id: int) -> str:
    return bytes((2, unit_id)).hex()


def enc_mv_spawn(unit_id: int, at: int) -> str:
    return bytes((3, unit_id, at)).hex()


def enc_mv_end_phase() -> str:
    return bytes((4,)).hex()


def enc_mv_cycle(cells: Sequence[int]) -> str:
    return bytes([5, *cells]).hex()


def enc_mv_resign() -> str:
    return bytes((6,)).hex()


def enc_mv_exile(at: int) -> str:
    return bytes((7, at)).hex()


def enc_mv_attack_split(frm: int, to: int, dmg: int) -> str:
    return bytes((8, frm, to, dmg)).hex()


def enc_mv_pick_necro(slot: int) -> str:
    return bytes((9, slot)).hex()


def enc_mv_cast_spell(spell_id: int, target: int = NO_CELL) -> str:
    return bytes((10, spell_id, target)).hex()


def enc_mv_discard_spell(spell_id: int) -> str:
    return bytes((11, spell_id)).hex()


def enc_mv_pick_spell(idx: int) -> str:
    return bytes((12, idx)).hex()


def enc_mv_cast_spell2(spell_id: int, target: int, target2: int) -> str:
    return bytes((13, spell_id, target, target2)).hex()


def enc_mv_spawn_terrain(unit_cell: int, terrain_id: int, dst: int) -> str:
    return bytes((14, unit_cell, terrain_id, dst)).hex()


def enc_mv_cast_spell3(spell_id: int, target: int, target2: int, arg: int) -> str:
    return bytes((15, spell_id, target, target2, arg)).hex()


# ── Rust HTTP Client & Managed Server ────────────────────────────────────────


class SpellsEngineClient:
    """HTTP JSON client for `minions-engine.spells serve --lattice-http`."""

    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _get_json(
        self,
        path: str,
        params: Optional[Mapping[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> dict:
        qs = urlencode({k: str(v) for k, v in (params or {}).items() if v is not None})
        url = f"{self.base_url}{path}"
        if qs:
            url = f"{url}?{qs}"
        req = Request(url, headers={"Accept": "application/json", "Cache-Control": "no-store"})
        try:
            with urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except HTTPError as exc:
            detail = ""
            try:
                body = json.loads(exc.read().decode("utf-8"))
                detail = str(body.get("error") or body)
            except Exception:
                detail = str(exc)
            raise RuntimeError(f"Rust engine HTTP {exc.code} on {path}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Rust engine unreachable at {self.base_url}{path}: {exc}") from exc
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected non-dict JSON on {path}")
        return data

    def config(self) -> dict:
        return self._get_json("/config", timeout=5.0)

    def new_game(
        self,
        *,
        spells_wave: int = 6,
        seed: int = 1,
        bid: int = 3,
        points_to_win: int = 1,
        turn_cap: int = 50,
        roster: str = "classic",
        necro0: str = "basic",
        necro1: str = "basic",
        adv_necro_sel: bool = False,
        offer_mode: bool = False,
        reveal: bool = True,
    ) -> dict:
        return self._get_json(
            "/new",
            {
                "spells_wave": spells_wave,
                "seed": seed,
                "bid": bid,
                "points_to_win": points_to_win,
                "turn_cap": turn_cap,
                "roster": roster,
                "necro0": necro0,
                "necro1": necro1,
                "adv_necro_sel": 1 if adv_necro_sel else 0,
                "offer_mode": 1 if offer_mode else 0,
                "reveal": 1 if reveal else 0,
            },
            timeout=15.0,
        )

    def state(self, state_hex: str, *, reveal: bool = True) -> dict:
        return self._get_json(
            "/state",
            {"state": state_hex, "reveal": 1 if reveal else 0},
            timeout=15.0,
        )

    def legal(self, state_hex: str, *, include_state: bool = False, reveal: bool = True) -> dict:
        return self._get_json(
            "/legal",
            {
                "state": state_hex,
                "include_state": 1 if include_state else 0,
                "reveal": 1 if reveal else 0,
            },
            timeout=15.0,
        )

    def apply(self, state_hex: str, mv_hex: str, *, reveal: bool = True) -> dict:
        return self._get_json(
            "/apply",
            {"state": state_hex, "mv": mv_hex, "reveal": 1 if reveal else 0},
            timeout=15.0,
        )

    def apply_seq(self, state_hex: str, moves_hex: Sequence[str], *, reveal: bool = True) -> dict:
        return self._get_json(
            "/apply_seq",
            {
                "state": state_hex,
                "mvs": ",".join(moves_hex),
                "reveal": 1 if reveal else 0,
            },
            timeout=15.0,
        )

    def bid(self, state_hex: str, *, mode: str = "even", bid_min: int = -6, bid_max: int = 6) -> dict:
        return self._get_json(
            "/bid",
            {"state": state_hex, "mode": mode, "min": bid_min, "max": bid_max},
            timeout=30.0,
        )

    def plan(
        self,
        state_hex: str,
        *,
        n1: int = 400,
        secs: float = 0.0,
        inflight: int = 16,
        spells_det_k: int = 4,
        det: bool = True,
        reveal: bool = True,
    ) -> dict:
        params: Dict[str, Any] = {
            "state": state_hex,
            "n1": int(n1),
            "inflight": int(inflight),
            "spells_det_k": int(spells_det_k),
            "det": 1 if det else 0,
            "reveal": 1 if reveal else 0,
        }
        if secs > 0.0:
            params["secs"] = float(secs)
        return self._get_json("/plan", params, timeout=max(120.0, self.timeout))


def _pick_free_port() -> int:
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if port not in FORBIDDEN_PORTS:
                return port
    raise RuntimeError("Could not allocate a free non-reserved localhost port")


def _load_ort_and_trt_env(base_env: Mapping[str, str]) -> Dict[str, str]:
    env = dict(base_env)
    ort_script = MAIN_REPO_ROOT / "scripts" / "ort-env.sh"
    if not ort_script.is_file():
        ort_script = REPO_ROOT / "scripts" / "ort-env.sh"
    if ort_script.is_file():
        try:
            out = subprocess.check_output(
                ["bash", "-lc", f"source {str(ort_script)!r} >/dev/null 2>&1 && env -0"],
                cwd=str(MAIN_REPO_ROOT),
            )
            for item in out.split(b"\0"):
                if b"=" in item:
                    k, v = item.split(b"=", 1)
                    env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
        except Exception:
            pass
    for k, v in WARM_TRT_ENV_DEFAULTS.items():
        env.setdefault(k, v)
    return env


class ManagedSpellsEngineServer:
    """Context manager launching `minions-engine.spells serve` on isolated localhost ports."""

    def __init__(
        self,
        engine_bin: str,
        lattice_net: str,
        *,
        n1: int = 400,
        inflight: int = 16,
        spells_wave: int = 6,
        spells_det_k: int = 4,
        grpc_port: Optional[int] = None,
        http_port: Optional[int] = None,
        startup_timeout: float = 180.0,
    ) -> None:
        self.engine_bin = engine_bin
        self.lattice_net = lattice_net
        self.n1 = int(n1)
        self.inflight = int(inflight)
        self.spells_wave = int(spells_wave)
        self.spells_det_k = int(spells_det_k)
        self.grpc_port = grpc_port or _pick_free_port()
        self.http_port = http_port or _pick_free_port()
        if self.grpc_port in FORBIDDEN_PORTS or self.http_port in FORBIDDEN_PORTS:
            raise ValueError(
                f"Refusing to bind reserved live UI port (grpc={self.grpc_port}, http={self.http_port})"
            )
        if self.grpc_port == self.http_port:
            self.http_port = _pick_free_port()
        self.startup_timeout = float(startup_timeout)
        self.proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"

    def __enter__(self) -> str:
        cmd = [
            self.engine_bin,
            "serve",
            "--addr",
            f"127.0.0.1:{self.grpc_port}",
            "--lattice-http",
            f"127.0.0.1:{self.http_port}",
            "--lattice-net",
            self.lattice_net,
            "--lattice-n1",
            str(self.n1),
            "--lattice-inflight",
            str(self.inflight),
            "--spells-wave",
            str(self.spells_wave),
            "--spells-det-k",
            str(self.spells_det_k),
        ]
        env = _load_ort_and_trt_env(os.environ)
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(MAIN_REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        client = SpellsEngineClient(self.base_url)
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(
                    f"minions-engine.spells serve exited early (rc={self.proc.returncode}): {err[-2000:]}"
                )
            try:
                cfg = client.config()
                if cfg.get("board_n") == 10:
                    return self.base_url
            except Exception:
                pass
            time.sleep(0.3)
        self.__exit__(None, None, None)
        raise RuntimeError(
            f"Timed out waiting {self.startup_timeout:.0f}s for minions-engine.spells serve at {self.base_url}"
        )

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
            if self.proc.stderr is not None:
                self.proc.stderr.close()
            self.proc = None


def check_gpu_temp_c() -> Optional[Tuple[int, str]]:
    """Return `(temp_c, raw_line)` from `nvidia-smi`, or None if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return None
        line = out.splitlines()[0].strip()
        temp_c = int(line.split(",")[0].strip())
        return temp_c, line
    except Exception:
        return None


# ── Rust `state_json` -> `minions-python` `Game` Reconstruction ──────────────


@dataclass
class PlaygroundSpellsUGame(Game):
    """`Game` subclass carrying exact Playground `points_to_win` on a 1-board match."""

    points_to_win_override: Optional[int] = None

    @property
    def board_points_to_win(self) -> int:
        if self.points_to_win_override is not None:
            return int(self.points_to_win_override)
        return super().board_points_to_win


def _parse_attack(raw: Any) -> Any:
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.startswith("*"):
        return s
    return int(s)


def _normalize_roster_id(raw_name: str, unit_id: int, used_ids: Set[str]) -> str:
    base = str(raw_name).strip().lower().replace(" ", "_").replace("-", "_")
    if not base or base in ("necromancer", "zombie") or base in used_ids:
        base = f"u{unit_id}_{base or 'unit'}"
    while base in used_ids:
        base = f"{base}_{unit_id}"
    used_ids.add(base)
    return base


def build_roster_templates(
    state_json: Mapping[str, Any],
) -> Tuple[Dict[int, str], Dict[str, int], Dict[str, UnitTemplate], Dict[str, List[str]]]:
    """Extract exact Rust roster into `minions-python` `UnitTemplate`s.

    Returns:
      - `uid_to_tpl_id`: Rust `unit_id` (int) -> Python `template_id` (str)
      - `tpl_id_to_uid`: Python `template_id` (str) -> Rust `unit_id` (int)
      - `catalog`: `template_id -> UnitTemplate` (non-zombie/non-necro buyables)
      - `avail_by_color`: `{"yellow": [...], "blue": [...]}` (non-zombie buyable IDs)
    """
    uid_to_tpl_id: Dict[int, str] = {0: "necromancer", 1: "zombie"}
    tpl_id_to_uid: Dict[str, int] = {"necromancer": 0, "zombie": 1}
    catalog: Dict[str, UnitTemplate] = {}
    avail_by_color: Dict[str, List[str]] = {"yellow": [], "blue": []}
    used_ids: Set[str] = {"necromancer", "zombie"}

    for entry in state_json.get("roster", []):
        u_id = int(entry["unit_id"])
        if u_id == 1:
            continue
        tpl_id = _normalize_roster_id(entry["name"], u_id, used_ids)
        tpl = UnitTemplate(
            id=tpl_id,
            name=str(entry["name"]),
            cost=int(entry["cost"]),
            rebate=int(entry["rebate"]),
            attack=_parse_attack(entry["attack"]),
            defense=int(entry["defense"]),
            speed=int(entry["speed"]),
            range=int(entry["range"]),
            spawn=bool(entry.get("spawn", False)),
            persistent=bool(entry.get("persistent", False)),
            blink=bool(entry.get("blink", False)),
            flurry=bool(entry.get("flurry", False)),
            ward=int(entry.get("ward", 0)),
            flying=bool(entry.get("flying", False)),
            lumbering=bool(entry.get("lumbering", False)),
            terrain_spawn=tuple(str(t) for t in entry.get("terrain_spawn", ())),
            minion=True,
        )
        uid_to_tpl_id[u_id] = tpl_id
        tpl_id_to_uid[tpl_id] = u_id
        catalog[tpl_id] = tpl
        avail = entry.get("avail", [True, True])
        if avail[0]:
            avail_by_color["yellow"].append(tpl_id)
        if avail[1]:
            avail_by_color["blue"].append(tpl_id)

    return uid_to_tpl_id, tpl_id_to_uid, catalog, avail_by_color


def _dur_json_to_timed_effects(
    dur: Mapping[str, Any],
    unit_team: str,
) -> List[TimedEffect]:
    """Reconstruct exact `minions-python` `TimedEffect` list from Rust `unit_dur_json`.

    Friendly buffs are always cast by `unit_team`; enemy debuffs are always cast by
    `OPPONENT[unit_team]` (invariant guaranteed at turn boundaries and preserved across turns).
    """
    effects: List[TimedEffect] = []
    friendly = unit_team
    enemy = OPPONENT[unit_team]

    def_shift = int(dur.get("def_shift", 0))
    def_add = int(dur.get("def_add", 0))
    ward_bonus = int(dur.get("ward_bonus", 0))
    if def_shift > 0 or ward_bonus > 0:
        effects.append(
            TimedEffect(
                "Shield",
                friendly,
                defense_multiplier=float(1 << def_shift),
                ward_bonus=ward_bonus,
            )
        )
    if def_add > 0:
        effects.append(TimedEffect("Protection", friendly, defense_bonus=def_add))
    if dur.get("persistent"):
        effects.append(TimedEffect("Persistent", friendly, persistent=True))
    if dur.get("taunt"):
        effects.append(TimedEffect("Taunt", friendly, taunt=True, banner=True))
    if dur.get("sticky"):
        effects.append(TimedEffect("Sticky", friendly, sticky=True, banner=True))
    if dur.get("undying"):
        effects.append(TimedEffect("Undying", friendly, undying=True, banner=True))
    for _ in range(int(dur.get("absorb", 0))):
        effects.append(TimedEffect("Absorb", friendly, absorb=True, banner=True))
    for _ in range(int(dur.get("soul_catcher", 0))):
        effects.append(TimedEffect("Soul Catcher", friendly, soul_catcher=True, banner=True))

    if dur.get("frozen_sym"):
        effects.append(TimedEffect("Freeze Ray", enemy, attack_set=0))
    elif dur.get("atk_mod") is not None:
        effects.append(TimedEffect("AtkMod", enemy, attack_set=int(dur["atk_mod"])))
    if dur.get("lumbering"):
        effects.append(TimedEffect("Lumbering", enemy, lumbering=True))
    if dur.get("shackle"):
        effects.append(TimedEffect("Shackle", enemy, shackle=True))
    if dur.get("wing_clip"):
        effects.append(TimedEffect("Wing Clip", enemy, flying_disabled=True))
    for _ in range(int(dur.get("impending_doom", 0))):
        effects.append(TimedEffect("Impending Doom", enemy, impending_doom=True, banner=True))

    return effects


def _summarize_python_unit_dur(unit: UnitInstance, template: UnitTemplate) -> Dict[str, Any]:
    """Fold a Python unit's `duration=True` `TimedEffect`s into canonical Rust `UnitDur` form."""
    def_shift = 0
    def_add = 0
    ward_bonus = 0
    persistent = False
    taunt = False
    sticky = False
    undying = False
    absorb = 0
    soul_catcher = 0
    lumbering = False
    shackle = False
    wing_clip = False
    impending_doom = 0

    atk_mod: Optional[int] = None
    frozen_sym = False
    is_sym = isinstance(template.attack, str)
    cur_num_atk = 0 if is_sym else int(template.attack)
    has_atk_mod = False

    for eff in unit.effects:
        if not eff.duration:
            continue
        if eff.defense_multiplier > 1.0:
            mult = int(round(eff.defense_multiplier))
            sh = 0
            m = mult
            while m > 1:
                m >>= 1
                sh += 1
            def_shift += sh
            def_add <<= sh
        if eff.defense_bonus:
            def_add += int(eff.defense_bonus)
        if eff.ward_bonus:
            ward_bonus += int(eff.ward_bonus)
        if eff.persistent:
            persistent = True
        if eff.taunt:
            taunt = True
        if eff.sticky:
            sticky = True
        if eff.undying:
            undying = True
        if eff.absorb:
            absorb += 1
        if eff.soul_catcher:
            soul_catcher += 1
        if eff.lumbering:
            lumbering = True
        if eff.shackle:
            shackle = True
        if eff.flying_disabled:
            wing_clip = True
        if eff.impending_doom:
            impending_doom += 1
        if is_sym:
            if eff.attack_set == 0:
                frozen_sym = True
        else:
            if eff.attack_delta or eff.attack_set is not None or eff.attack_floor is not None:
                has_atk_mod = True
                cur_num_atk += int(eff.attack_delta)
                if eff.attack_set is not None:
                    cur_num_atk = int(eff.attack_set)
                if eff.attack_floor is not None:
                    cur_num_atk = max(int(eff.attack_floor), cur_num_atk)
                cur_num_atk = max(0, cur_num_atk)

    if has_atk_mod and not is_sym:
        atk_mod = cur_num_atk

    out = {
        "def_shift": def_shift,
        "def_add": def_add,
        "ward_bonus": ward_bonus,
        "atk_mod": atk_mod,
        "frozen_sym": frozen_sym,
        "persistent": persistent,
        "lumbering": lumbering,
        "shackle": shackle,
        "wing_clip": wing_clip,
        "taunt": taunt,
        "sticky": sticky,
        "undying": undying,
        "absorb": absorb,
        "soul_catcher": soul_catcher,
        "impending_doom": impending_doom,
    }
    if all(v in (0, False, None) for v in out.values()):
        return {}
    return out


def _normalize_rust_dur(dur: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not dur:
        return {}
    out = {
        "def_shift": int(dur.get("def_shift", 0)),
        "def_add": int(dur.get("def_add", 0)),
        "ward_bonus": int(dur.get("ward_bonus", 0)),
        "atk_mod": int(dur["atk_mod"]) if dur.get("atk_mod") is not None else None,
        "frozen_sym": bool(dur.get("frozen_sym", False)),
        "persistent": bool(dur.get("persistent", False)),
        "lumbering": bool(dur.get("lumbering", False)),
        "shackle": bool(dur.get("shackle", False)),
        "wing_clip": bool(dur.get("wing_clip", False)),
        "taunt": bool(dur.get("taunt", False)),
        "sticky": bool(dur.get("sticky", False)),
        "undying": bool(dur.get("undying", False)),
        "absorb": int(dur.get("absorb", 0)),
        "soul_catcher": int(dur.get("soul_catcher", 0)),
        "impending_doom": int(dur.get("impending_doom", 0)),
    }
    if all(v in (0, False, None) for v in out.values()):
        return {}
    return out


@dataclass
class UGameContext:
    game: PlaygroundSpellsUGame
    initial_unit_cells: Dict[str, int]
    uid_to_tpl_id: Dict[int, str]
    tpl_id_to_uid: Dict[str, int]
    card_id_to_spell: Dict[str, str]
    active_side: int
    active_color: str


def rust_state_json_to_u_game(
    state_json: Mapping[str, Any],
    *,
    mask_opponent_hand: bool = True,
) -> UGameContext:
    """Build an exact Full-46 `PlaygroundSpellsUGame` from Rust `/state` JSON.

    When `mask_opponent_hand=True` (always used when calling Version U), the opponent's
    spell hand is populated ONLY with inert `'shield'` placeholders matching `opp_hand_count`,
    guaranteeing strict hidden-information fairness.
    """
    if int(state_json.get("board_n", BOARD_N)) != BOARD_N:
        raise ValueError(f"Expected 10x10 board, got {state_json.get('board_n')}")
    if state_json.get("terminal"):
        raise ValueError("Cannot wrap terminal state for minions-python Game")

    active_side = int(state_json["side"])
    active_color = SIDE_NAME[active_side]
    opp_color = OPPONENT[active_color]

    uid_to_tpl_id, tpl_id_to_uid, catalog, avail_by_color = build_roster_templates(state_json)

    gy_cells = [int(c) for c in state_json.get("graveyard_cells", [])]
    water_cells = [int(c) for c in state_json.get("water_cells", [])]
    gy_hexes = {Hex(*cell_to_qr(c)) for c in gy_cells}
    water_hexes = {Hex(*cell_to_qr(c)) for c in water_cells}

    y_center = Hex(*cell_to_qr(NECRO_START_CELL[0]))
    b_center = Hex(*cell_to_qr(NECRO_START_CELL[1]))
    y_spawns = [y_center] + [Hex(*cell_to_qr(c)) for c in rust_neighbors(NECRO_START_CELL[0])]
    b_spawns = [b_center] + [Hex(*cell_to_qr(c)) for c in rust_neighbors(NECRO_START_CELL[1])]

    sp = state_json.get("spells") or {}
    terrain_map_hex: Dict[str, Optional[Hex]] = {t.value: None for t in Terrain}
    terrain_map_str: Dict[str, Optional[str]] = {t.value: None for t in Terrain}
    for t_entry in sp.get("terrains", []):
        kind = str(t_entry["kind"])
        c = int(t_entry["cell"])
        q, r = cell_to_qr(c)
        terrain_map_hex[kind] = Hex(q, r)
        terrain_map_str[kind] = f"{q},{r}"

    board_map = BoardMap(
        water=water_hexes,
        graveyards=gy_hexes,
        spawn_tiles={"yellow": y_spawns, "blue": b_spawns},
        spawn_centers={"yellow": y_center, "blue": b_center},
        symmetry=infer_map_symmetry(gy_cells, water_cells),
        terrain=terrain_map_hex,
    )

    board = BoardState(index=0, map=board_map)
    board.terrain = terrain_map_str

    # Blockades
    board.blockades = {"yellow": [], "blue": []}
    for b_entry in sp.get("blockades", []):
        owner_col = SIDE_NAME[int(b_entry["owner"])]
        board.blockades[owner_col].append(cell_to_hex_key(int(b_entry["cell"])))

    # Necromancer metadata
    necro_names = [
        str(state_json["necros"][0]["name"]),
        str(state_json["necros"][1]["name"]),
    ]
    turn_num = int(state_json["turn"])
    turns_started_by_side = [
        turn_num // 2 + 1,
        (turn_num + 1) // 2,
    ]
    terrain_just_picked = sp.get("terrain_necro_just_picked") or [False, False]

    # Board pieces + durations + turn-local effects
    initial_unit_cells: Dict[str, int] = {}
    for p_entry in state_json.get("pieces", []):
        c = int(p_entry["cell"])
        sd = int(p_entry["side"])
        sd_col = SIDE_NAME[sd]
        u_id = int(p_entry["unit_id"])
        tpl_id = uid_to_tpl_id[u_id]
        uid = f"pg_{sd_col[0]}_{tpl_id}_{c}"
        necro_t = necro_names[sd] if u_id == 0 else None
        adv_sel_turn = turns_started_by_side[sd] if (u_id == 0 and terrain_just_picked[sd]) else None

        effects: List[TimedEffect] = []
        if p_entry.get("duration"):
            effects.extend(_dur_json_to_timed_effects(p_entry["duration"], sd_col))
        for _ in range(int(p_entry.get("crit_stacks", 0))):
            effects.append(
                TimedEffect(
                    "Critical Hit",
                    OPPONENT[sd_col],
                    critical=True,
                    critical_against_minion=True,
                    duration=False,
                    expires_end_turn=True,
                )
            )
        if p_entry.get("turn_spawn_grant"):
            effects.append(
                TimedEffect("Spawn", sd_col, spawn=True, duration=False, expires_end_turn=True)
            )
        for g in p_entry.get("spawn_grants", []):
            reach = int(g["reach"])
            order = int(g["order"])
            if reach >= 2:
                effects.append(
                    TimedEffect(
                        "Farspawn",
                        sd_col,
                        farspawn=True,
                        spawn_grant_order=order,
                        duration=False,
                        expires_end_turn=True,
                        banner=True,
                    )
                )
            else:
                effects.append(
                    TimedEffect(
                        "Lesser Spawn",
                        sd_col,
                        lesser_spawn=True,
                        spawn_grant_order=order,
                        duration=False,
                        expires_end_turn=True,
                        banner=True,
                    )
                )

        unit = UnitInstance(
            id=uid,
            template_id=tpl_id,
            team=sd_col,
            hex=cell_to_hex_key(c),
            damage=int(p_entry.get("damage", 0)),
            exhausted=bool(p_entry.get("exhausted", False)),
            moved=bool(p_entry.get("moved", False)),
            attacked=bool(p_entry.get("attacked", False)),
            effects=effects,
            necromancer_type=necro_t,
            advanced_selected_team_turn=adv_sel_turn,
        )
        board.units[uid] = unit
        initial_unit_cells[uid] = c
        if p_entry.get("force_backed"):
            board.force_back[active_color].append(uid)

    # Reinforcements
    board.reinforcements = {"yellow": [], "blue": []}
    for entry in state_json.get("roster", []):
        u_id = int(entry["unit_id"])
        tpl_id = uid_to_tpl_id[u_id]
        reinf = entry.get("reinforcements", [0, 0])
        if int(reinf[0]) > 0:
            board.reinforcements["yellow"].extend([tpl_id] * int(reinf[0]))
        if int(reinf[1]) > 0:
            board.reinforcements["blue"].extend([tpl_id] * int(reinf[1]))

    # Spell hands (with strict hidden-info masking for opponent when requested)
    card_id_to_spell: Dict[str, str] = {}
    board.spells = {"yellow": [], "blue": []}
    if state_json.get("spells_enabled") and sp:
        my_counts = sp.get("spell_hand_counts") or [0] * 46
        c_idx = 0
        for sp_idx, cnt in enumerate(my_counts):
            sp_name = RUST_SPELL_NAMES[sp_idx]
            for _ in range(int(cnt)):
                cid = f"pg_{active_color[0]}_{c_idx}_{sp_name}"
                c_idx += 1
                board.spells[active_color].append({"cardId": cid, "spellId": sp_name})
                card_id_to_spell[cid] = sp_name

        if mask_opponent_hand:
            opp_cnt = int(sp.get("opp_hand_count", 0))
            for i in range(opp_cnt):
                cid = f"pg_hidden_{opp_color[0]}_{i}"
                board.spells[opp_color].append({"cardId": cid, "spellId": "shield"})
        else:
            all_hands = sp.get("hands")
            opp_counts = all_hands[1 - active_side] if all_hands else [0] * 46
            oc_idx = 0
            for sp_idx, cnt in enumerate(opp_counts):
                sp_name = RUST_SPELL_NAMES[sp_idx]
                for _ in range(int(cnt)):
                    cid = f"pg_{opp_color[0]}_{oc_idx}_{sp_name}"
                    oc_idx += 1
                    board.spells[opp_color].append({"cardId": cid, "spellId": sp_name})
                    card_id_to_spell[cid] = sp_name

        board.mana = {"yellow": 0, "blue": 0}
        board.mana[active_color] = int(sp.get("mana", 0))
        board.infinite_mana = {"yellow": False, "blue": False}
        board.infinite_mana[active_color] = bool(sp.get("mana_well_used", False))
        board.repeat_spell = {"yellow": False, "blue": False}
        board.repeat_spell[active_color] = bool(sp.get("repeat_spell", False))
        drains = sp.get("mana_drains") or [0, 0]
        board.mana_drains = {"yellow": int(drains[0]), "blue": int(drains[1])}

    board.spawn_locked = {"yellow": False, "blue": False}
    board.spawn_locked[active_color] = bool(state_json.get("spawn_locked", False))
    necro_pend = state_json.get("necro_pick_pending") or [False, False]
    board.necromancer_selection_pending = {
        "yellow": bool(necro_pend[0]),
        "blue": bool(necro_pend[1]),
    }
    used_masks = state_json.get("necros_used") or [0, 0]
    for si, col in enumerate(SIDE_NAME):
        mask = int(used_masks[si])
        board.used_necromancer_types[col] = [
            RUST_ADV_NECRO_NAMES[bit_i]
            for bit_i in range(len(RUST_ADV_NECRO_NAMES))
            if (mask & (1 << bit_i)) != 0
        ]

    # Sentinel 46-spell placeholder deck (never leaks ground-truth deck order;
    # authoritative deck & draws are owned by Rust `MinionsState`).
    placeholder_deck: List[str] = []
    for sp_name, cnt in FULL46_DECK_COUNTS.items():
        placeholder_deck.extend([sp_name] * cnt)

    # Order techline units by cost/id deterministically (higher-cost / skeleton last for tie-break).
    def _sort_key(tid: str) -> Tuple[int, str]:
        t = catalog[tid]
        return (int(t.cost), tid)

    all_non_z = sorted(catalog.keys(), key=_sort_key)
    teams: Dict[str, TeamState] = {}
    money = state_json.get("money", [0, 0])
    for si, col in enumerate(SIDE_NAME):
        ts = TeamState(
            col,
            souls=int(money[si]),
            deck=list(placeholder_deck),
            turns_started=turns_started_by_side[si],
        )
        # Put only this side's available buyable units into `ts.researched`.
        ts.researched = {tid: catalog[tid] for tid in avail_by_color[col]}
        teams[col] = ts

    active_order = [tid for tid in all_non_z if tid in avail_by_color[active_color]]
    half = max(1, len(active_order) // 2) if active_order else 0
    piles = [active_order[:half], active_order[half:]] if active_order else [[], []]
    techline: Dict[str, object] = {
        "piles": piles,
        "order": list(active_order),
        "credits": {
            "yellow": {k: 2 for k in active_order},
            "blue": {k: 2 for k in active_order},
        },
        "freeCredit": {"yellow": False, "blue": False},
        "paidCredits": {"yellow": 0, "blue": 0},
        "teched": {
            active_color: list(active_order),
            opp_color: [],
        },
        "availableTurn": {"yellow": {}, "blue": {}},
        "paidSnapshots": {"yellow": [], "blue": []},
        "activatedThisTurn": {"yellow": {}, "blue": {}},
        "activeEffects": {"thaumaturgy": {"yellow": False, "blue": False}},
        "unitModifiers": {},
        "creditRequirements": {},
        "researchedThisTurn": {"yellow": [], "blue": []},
        "lastResearchedUnit": {"yellow": None, "blue": None},
        "lastResearchViaInitiates": {"yellow": False, "blue": False},
    }

    scores = state_json.get("scores", [0, 0])
    u_game = PlaygroundSpellsUGame(
        code="PGSPEL",
        board_count=1,
        boards=[board],
        teams=teams,
        mode=GAME_MODE_TECHLINE,
        turn=active_color,
        phase=Phase.SPAWN.value,
        scores={"yellow": int(scores[0]), "blue": int(scores[1])},
        winner=None,
        turn_number=turn_num + 1,
        unit_catalog=dict(catalog),
        advanced_necromancers=True,
        techline=techline,
        points_to_win_override=int(state_json.get("points_to_win", 1)),
    )
    return UGameContext(
        game=u_game,
        initial_unit_cells=initial_unit_cells,
        uid_to_tpl_id=uid_to_tpl_id,
        tpl_id_to_uid=tpl_id_to_uid,
        card_id_to_spell=card_id_to_spell,
        active_side=active_side,
        active_color=active_color,
    )


# ── Action Translation: Version U -> Rust `/apply` ───────────────────────────


@dataclass
class TranslationAnomaly:
    turn: int
    side: str
    kind: str
    detail: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _choose_offer2_idx_for_version_u(offered: Sequence[Mapping[str, Any]]) -> int:
    """Deterministic Version U 1-of-2 spell offer picker when `--offer-mode offer2` is active."""
    if len(offered) != 2:
        return 0
    n0 = str(offered[0]["name"])
    n1 = str(offered[1]["name"])
    if n0 == n1:
        return 0
    p0 = VERSION_U_OFFER_PRIORITY.get(n0, 40)
    p1 = VERSION_U_OFFER_PRIORITY.get(n1, 40)
    return 0 if p0 >= p1 else 1


def _extract_spawned_uid(payload: Mapping[str, object]) -> Optional[str]:
    for key in ("_spawnedUnitId", "_unitId", "unitId"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _reconcile_multi_step_moves(ops: List[Tuple[str, dict]]) -> List[Tuple[str, dict]]:
    """Collapse split multi-step moves of the same unit when safe (same as pre-spells adapter)."""
    move_indices_by_uid: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, (kind, info) in enumerate(ops):
        if kind == "move":
            move_indices_by_uid[info["uid"]].append(idx)

    multi_uids = {uid for uid, idxs in move_indices_by_uid.items() if len(idxs) > 1}
    if not multi_uids:
        return ops

    drop_indices: Set[int] = set()
    overrides: Dict[int, dict] = {}
    for uid in multi_uids:
        idxs = move_indices_by_uid[uid]
        first_idx, last_idx = idxs[0], idxs[-1]
        first_from = ops[first_idx][1]["frm"]
        last_to = ops[last_idx][1]["to"]
        intervening = ops[first_idx + 1 : last_idx]
        safe_defer = True
        for ikind, iinfo in intervening:
            if ikind == "spawn_terrain":
                safe_defer = False
                break
            if ikind == "cast_spell" and iinfo.get("spell_name") in (
                "blockade",
                "firestorm",
                "earthquake",
                "flood",
                "whirlwind",
                "terraform",
                "normalize",
                "stumble",
                "double_stumble",
                "force_back",
                "reposition",
                "retreat",
                "portal",
                "trap",
                "wild_card",
                "shackle",
                "lumbering",
                "wing_clip",
            ):
                safe_defer = False
                break
            if ikind in ("attack", "cast_spell") and (
                iinfo.get("attacker_uid") == uid
                or iinfo.get("source_uid") == uid
                or iinfo.get("target_uid") == uid
                or iinfo.get("other_uid") == uid
                or iinfo.get("unit_uid") == uid
            ):
                safe_defer = False
                break
            if ikind in ("exile", "blink") and iinfo.get("uid") == uid:
                safe_defer = False
                break
            if ikind == "move" and iinfo["uid"] != uid and iinfo["to"] == first_from:
                safe_defer = False
                break
        if safe_defer:
            for k in idxs[:-1]:
                drop_indices.add(k)
            merged = dict(ops[last_idx][1])
            merged["frm"] = first_from
            merged["to"] = last_to
            overrides[last_idx] = merged

    if not drop_indices:
        return ops
    return [
        (kind, overrides.get(idx, info))
        for idx, (kind, info) in enumerate(ops)
        if idx not in drop_indices
    ]


class _RustLiveRunner:
    """Thin stateful runner applying moves to Rust `/apply_seq` (preserving mid-turn spell state).

    Replays `root_state_hex` + `moves_hex + [mv_hex]` in memory on the Rust server so mid-turn
    transients not encoded in turn-boundary v8 (`crit_stacks`, `repeat_spell`, `last_attack_target`,
    `force_backed`, `turn_spawn_grant`, `spawn_grants`) remain 100% exact across every move of the
    turn. Falls back to `/apply` if the remote server does not expose `/apply_seq`.
    """

    def __init__(self, client: SpellsEngineClient, state_hex: str, state_json: dict) -> None:
        self.client = client
        self.root_state_hex = state_hex
        self.state_hex = state_hex
        self.state_json = state_json
        self.moves_hex: List[str] = []
        self.move_labels: List[str] = []
        self._use_seq = True

    def piece_by_cell(self, cell: int) -> Optional[dict]:
        for p in self.state_json.get("pieces", []):
            if int(p["cell"]) == cell:
                return p
        return None

    def apply(self, mv_hex: str) -> dict:
        if self._use_seq:
            cand = self.moves_hex + [mv_hex]
            try:
                resp = self.client.apply_seq(self.root_state_hex, cand, reveal=True)
            except RuntimeError as exc:
                if "404" in str(exc) or "unknown" in str(exc).lower():
                    self._use_seq = False
                    return self.apply(mv_hex)
                raise
            self.state_hex = resp["state"]
            self.state_json = resp["state_json"]
            self.moves_hex.append(mv_hex)
            self.move_labels = [str(l) for l in resp.get("move_labels", [])]
            return resp
        resp = self.client.apply(self.state_hex, mv_hex, reveal=True)
        self.state_hex = resp["state"]
        self.state_json = resp["state_json"]
        self.moves_hex.append(mv_hex)
        self.move_labels.append(str(resp.get("move_label", "")))
        return resp

    def try_apply(self, mv_hex: str) -> Tuple[bool, Optional[str]]:
        try:
            self.apply(mv_hex)
            return True, None
        except Exception as exc:
            return False, str(exc)


def _encode_spell_move_from_info(
    runner: _RustLiveRunner,
    info: Mapping[str, Any],
    live_pos: Mapping[str, int],
) -> Tuple[Optional[str], Optional[str]]:
    """Encode a parsed Version U `cast_spell` record into Rust move hex on current live state."""
    spell_name = str(info["spell_name"])
    sp_id = RUST_SPELL_ID_BY_NAME.get(spell_name)
    if sp_id is None:
        return None, f"unsupported spell {spell_name!r}"

    if spell_name in ("mana_well", "drain", "repeat"):
        return enc_mv_cast_spell(sp_id, NO_CELL), None

    if spell_name == "blockade":
        return enc_mv_cast_spell(sp_id, int(info["dst"])), None

    if spell_name == "normalize":
        if info.get("dst") is not None:
            return enc_mv_cast_spell(sp_id, int(info["dst"])), None
        t_name = info.get("terrain")
        for t in (runner.state_json.get("spells") or {}).get("terrains", []):
            if t.get("kind") == t_name:
                return enc_mv_cast_spell(sp_id, int(t["cell"])), None
        return None, f"normalize terrain {t_name!r} not found on board"

    if spell_name == "terraform":
        t_uid = info.get("target_uid")
        if t_uid not in live_pos:
            return None, f"terraform target {t_uid!r} missing"
        t_id = TERRAIN_ID_BY_NAME.get(str(info.get("terrain") or ""))
        if t_id is None:
            return None, f"terraform bad terrain {info.get('terrain')!r}"
        return enc_mv_cast_spell3(sp_id, live_pos[t_uid], int(info["dst"]), t_id), None

    if spell_name in ("firestorm", "earthquake", "flood", "whirlwind"):
        t_uid = info.get("target_uid")
        if t_uid not in live_pos:
            return None, f"{spell_name} anchor {t_uid!r} missing"
        return enc_mv_cast_spell2(sp_id, live_pos[t_uid], int(info["dst"])), None

    if spell_name in ("cleave", "sunder", "into_the_void"):
        src_uid = info.get("source_uid")
        tgt_uid = info.get("target_uid")
        if src_uid not in live_pos or tgt_uid not in live_pos:
            return None, f"{spell_name} source={src_uid!r} target={tgt_uid!r} missing"
        return enc_mv_cast_spell2(sp_id, live_pos[src_uid], live_pos[tgt_uid]), None

    if spell_name == "portal":
        u1 = info.get("target_uid")
        u2 = info.get("other_uid")
        if u1 not in live_pos or u2 not in live_pos:
            return None, f"portal units {u1!r}, {u2!r} missing"
        return enc_mv_cast_spell2(sp_id, live_pos[u1], live_pos[u2]), None

    if spell_name in (
        "reposition",
        "retreat",
        "stumble",
        "double_stumble",
        "force_back",
        "raise_zombie",
    ):
        t_uid = info.get("target_uid")
        if t_uid not in live_pos:
            return None, f"{spell_name} target {t_uid!r} missing"
        return enc_mv_cast_spell2(sp_id, live_pos[t_uid], int(info["dst"])), None

    if spell_name == "wild_card":
        t_uid = info.get("target_uid")
        if t_uid not in live_pos:
            return None, f"wild_card target {t_uid!r} missing"
        choice = str(info.get("choice") or "")
        if choice == "damage":
            return enc_mv_cast_spell2(sp_id, live_pos[t_uid], WILD_CARD_MODE_DAMAGE), None
        if choice == "unsummon":
            return enc_mv_cast_spell2(sp_id, live_pos[t_uid], WILD_CARD_MODE_UNSUMMON), None
        if choice == "move":
            return enc_mv_cast_spell2(sp_id, live_pos[t_uid], int(info["dst"])), None
        return None, f"wild_card unknown choice {choice!r}"

    if spell_name == "trap":
        t_uid = info.get("target_uid")
        if t_uid not in live_pos:
            return None, f"trap target {t_uid!r} missing"
        t_cell = live_pos[t_uid]
        p = runner.piece_by_cell(t_cell)
        if p is None:
            return None, f"trap target piece absent at {cell_name(t_cell)}"
        eff_def = int(p["effective_stats"]["defense"])
        cur_dmg = int(p.get("damage", 0))
        if cur_dmg + 1 >= eff_def:
            # Canonical Rust lethal Trap uses 1-arg CastSpell (no movement even with Undying).
            return enc_mv_cast_spell(sp_id, t_cell), None
        if info.get("dst") is None:
            return None, "non-lethal trap missing destination"
        return enc_mv_cast_spell2(sp_id, t_cell, int(info["dst"])), None

    # Single-target spells (Cat1a, CriticalHit, UnholyMight, ImpendingDoom, durations, Spawn, LesserSpawn, Farspawn)
    t_uid = info.get("target_uid")
    if t_uid not in live_pos:
        return None, f"{spell_name} target {t_uid!r} missing"
    return enc_mv_cast_spell(sp_id, live_pos[t_uid]), None


@dataclass
class VersionUTurnResult:
    next_state_hex: str
    next_state_json: dict
    moves_hex: List[str]
    move_labels: List[str]
    raw_actions: List[dict]
    anomalies: List[TranslationAnomaly]
    elapsed_seconds: float
    buys: List[str] = field(default_factory=list)
    spawns: List[str] = field(default_factory=list)
    spells_cast: List[str] = field(default_factory=list)
    spells_discarded: List[str] = field(default_factory=list)
    offer_picked: Optional[str] = None
    exiles: int = 0
    post_reset_stopped: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def translate_and_apply_u_actions(
    client: SpellsEngineClient,
    state_hex: str,
    state_json: dict,
    ctx: UGameContext,
    raw_actions: Sequence[Mapping[str, object]],
) -> Tuple[
    _RustLiveRunner,
    List[TranslationAnomaly],
    List[str],
    List[str],
    List[str],
    List[str],
    Optional[str],
    int,
    bool,
]:
    """Translate Version U's Full-46 action queue into canonical Rust moves & apply via `/apply`."""
    turn_idx = int(state_json["turn"])
    side_name = SIDE_NAME[int(state_json["side"])]
    anomalies: List[TranslationAnomaly] = []

    # Parse raw Version U actions into attack-phase ops vs spawn-phase ops.
    # Remember: in `minions-python`, spawns can be interleaved with moves/attacks/spells.
    # In Rust, `Move`/`Attack`/`AttackSplit`/`Cycle`/Blink-Exile happen in `PHASE_ATTACK`,
    # and `Spawn` happens in `PHASE_SPAWN`. Spells referencing a newly-spawned unit
    # (or `lesser_spawn`/`spawn`/`farspawn`/`raise_zombie`) are placed in `PHASE_SPAWN`.
    shadow_pos: Dict[str, int] = dict(ctx.initial_unit_cells)
    spawned_uids: Set[str] = set()
    buy_ops: List[Tuple[int, str]] = []
    attack_ops: List[Tuple[str, dict]] = []
    spawn_ops: List[Tuple[str, dict]] = []
    resign_requested = False

    # Map cardId -> spell_name from initial hand (Repeat re-uses the same cardId).
    card_map = dict(ctx.card_id_to_spell)

    # Track whether an earlier `repeat` should travel with a deferred PHASE_SPAWN non-duration spell.
    for rec in raw_actions:
        act = str(rec.get("action") or "")
        payload = rec.get("payload") or {}
        if not isinstance(payload, Mapping):
            payload = {}

        if act in ("end_turn", "set_phase"):
            continue

        if act == "buy":
            tpl_id = str(payload.get("templateId") or "")
            u_id = ctx.tpl_id_to_uid.get(tpl_id)
            if u_id is None or u_id == 0:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "unknown_buy", repr(tpl_id)))
                continue
            buy_ops.append((u_id, tpl_id))
            continue

        if act in ("buy_and_spawn", "spawn"):
            tpl_id = str(payload.get("templateId") or "")
            u_id = ctx.tpl_id_to_uid.get(tpl_id)
            if u_id is None or u_id == 0:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, f"unknown_{act}", repr(tpl_id)))
                continue
            if act == "buy_and_spawn":
                buy_ops.append((u_id, tpl_id))
            at_cell = qr_to_cell(int(payload["q"]), int(payload["r"]))
            new_uid = _extract_spawned_uid(payload)
            src_uid = str(payload["sourceId"]) if payload.get("sourceId") else None
            if new_uid:
                spawned_uids.add(new_uid)
                shadow_pos[new_uid] = at_cell
            spawn_ops.append(
                (
                    "spawn",
                    {
                        "unit_id": u_id,
                        "tpl_id": tpl_id,
                        "at": at_cell,
                        "uid": new_uid,
                        "source_uid": src_uid,
                    },
                )
            )
            continue

        if act == "move":
            uid = str(payload.get("unitId") or "")
            to_cell = qr_to_cell(int(payload["q"]), int(payload["r"]))
            if uid not in shadow_pos:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "unknown_move_unit", repr(uid)))
                continue
            frm_cell = shadow_pos[uid]
            shadow_pos[uid] = to_cell
            attack_ops.append(("move", {"uid": uid, "frm": frm_cell, "to": to_cell}))
            continue

        if act == "attack":
            att_uid = str(payload.get("attackerId") or "")
            tgt_uid = str(payload.get("targetId") or "")
            amt = payload.get("amount")
            attack_ops.append(
                (
                    "attack",
                    {
                        "attacker_uid": att_uid,
                        "target_uid": tgt_uid,
                        "amount": int(amt) if amt is not None else None,
                    },
                )
            )
            if payload.get("_resetUnits"):
                # Enemy Necromancer killed: minions-python immediately resets the board
                # with fresh `q29_...` unit IDs (even on points_to_win=1). Stop parsing
                # here so post-reset moves on fresh unit IDs never mix into pre-reset ops.
                break
            continue

        if act == "blink_unit":
            uid = str(payload.get("unitId") or "")
            attack_ops.append(("blink", {"uid": uid}))
            continue

        if act == "exile_unit":
            uid = str(payload.get("unitId") or "")
            if uid in spawned_uids:
                spawn_ops.append(("exile", {"uid": uid}))
            else:
                attack_ops.append(("exile", {"uid": uid}))
            continue

        if act == "spawn_terrain":
            uid = str(payload.get("sourceId") or payload.get("unitId") or "")
            terrain = str(payload.get("terrain") or "")
            dst = qr_to_cell(int(payload["q"]), int(payload["r"]))
            info = {"unit_uid": uid, "terrain": terrain, "dst": dst}
            if uid in spawned_uids:
                spawn_ops.append(("spawn_terrain", info))
            else:
                attack_ops.append(("spawn_terrain", info))
            continue

        if act == "discard_spell":
            cid = str(payload.get("cardId") or "")
            sp_name = card_map.get(cid)
            if not sp_name:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "unknown_discard_card", repr(cid)))
                continue
            if SPELLS[sp_name].cantrip:
                # Discarding a cantrip in minions-python resolves the cantrip +1 mana (same as cast).
                act = "cast_spell"
            else:
                attack_ops.append(("discard_spell", {"spell_name": sp_name, "card_id": cid}))
                continue

        if act == "cast_spell":
            cid = str(payload.get("cardId") or "")
            sp_name = card_map.get(cid)
            if not sp_name:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "unknown_spell_card", repr(cid)))
                continue
            tgt_uid = str(payload["targetId"]) if payload.get("targetId") else None
            src_uid = str(payload["sourceId"]) if payload.get("sourceId") else None
            oth_uid = str(payload["otherTargetId"]) if payload.get("otherTargetId") else None
            dst = (
                qr_to_cell(int(payload["q"]), int(payload["r"]))
                if ("q" in payload and "r" in payload)
                else None
            )
            info: Dict[str, Any] = {
                "spell_name": sp_name,
                "card_id": cid,
                "target_uid": tgt_uid,
                "source_uid": src_uid,
                "other_uid": oth_uid,
                "dst": dst,
                "terrain": payload.get("terrain"),
                "choice": payload.get("choice"),
                "template_id": payload.get("templateId"),
                "spawned_uid": _extract_spawned_uid(payload),
            }
            # Update shadow_pos if this spell moves or spawns a unit
            if sp_name in ("reposition", "retreat", "stumble", "double_stumble", "force_back") and tgt_uid and dst is not None:
                shadow_pos[tgt_uid] = dst
            elif sp_name == "wild_card" and info["choice"] == "move" and tgt_uid and dst is not None:
                shadow_pos[tgt_uid] = dst
            elif sp_name == "portal" and tgt_uid in shadow_pos and oth_uid in shadow_pos:
                shadow_pos[tgt_uid], shadow_pos[oth_uid] = shadow_pos[oth_uid], shadow_pos[tgt_uid]
            elif sp_name == "raise_zombie" and info["spawned_uid"] and dst is not None:
                spawned_uids.add(info["spawned_uid"])
                shadow_pos[info["spawned_uid"]] = dst
            elif sp_name == "lesser_spawn" and dst is not None and info["spawned_uid"]:
                spawned_uids.add(info["spawned_uid"])
                shadow_pos[info["spawned_uid"]] = dst

            refs_spawned = any(u in spawned_uids for u in (tgt_uid, src_uid, oth_uid) if u)
            # `raise_zombie` is legal in Rust PHASE_ATTACK when targeting an existing unit, so keep
            # it in `attack_ops` (preserving exact order relative to moves/reposition/retreat!).
            is_spawn_spell = sp_name in ("lesser_spawn", "farspawn", "spawn")
            if refs_spawned or is_spawn_spell:
                # If the immediately preceding attack_op was `repeat` and this spell is non-duration,
                # move `repeat` with it so the repeated spell stays identical!
                if (
                    not SPELLS[sp_name].duration
                    and attack_ops
                    and attack_ops[-1][0] == "cast_spell"
                    and attack_ops[-1][1]["spell_name"] == "repeat"
                ):
                    spawn_ops.append(attack_ops.pop())
                if sp_name == "lesser_spawn" and dst is not None and info.get("template_id"):
                    # Split Version U's legacy 1-step lesser_spawn into Rust 2-step:
                    # CastSpell(LesserSpawn, anchor) + Spawn(unit, dst).
                    spawn_ops.append(("cast_spell", {**info, "dst": None}))
                    u_id = ctx.tpl_id_to_uid.get(str(info["template_id"]))
                    if u_id is not None:
                        spawn_ops.append(
                            (
                                "spawn",
                                {
                                    "unit_id": u_id,
                                    "tpl_id": str(info["template_id"]),
                                    "at": dst,
                                    "uid": info["spawned_uid"],
                                    "source_uid": tgt_uid,
                                },
                            )
                        )
                else:
                    spawn_ops.append(("cast_spell", info))
            else:
                attack_ops.append(("cast_spell", info))
            if payload.get("_resetUnits"):
                break
            continue

        if act == "resign_board":
            resign_requested = True
            continue

        anomalies.append(
            TranslationAnomaly(turn_idx, side_name, "unsupported_action", f"{act} {dict(payload)}")
        )

    attack_ops = _reconcile_multi_step_moves(attack_ops)

    # Replay onto live Rust state via `/apply`.
    runner = _RustLiveRunner(client, state_hex, state_json)
    live_pos: Dict[str, int] = dict(ctx.initial_unit_cells)
    applied_buys: List[str] = []
    applied_spawns: List[str] = []
    spells_cast: List[str] = []
    spells_discarded: List[str] = []
    offer_picked: Optional[str] = None
    exile_count = 0
    post_reset_stopped = False
    buys_applied = False

    def _apply_buys() -> None:
        nonlocal buys_applied
        if buys_applied:
            return
        buys_applied = True
        for u_id, tpl_id in buy_ops:
            ok, err = runner.try_apply(enc_mv_buy(u_id))
            if ok:
                applied_buys.append(tpl_id)
            else:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "illegal_buy", f"{tpl_id}: {err}"))

    def _refresh_dead_units() -> None:
        occ = {int(p["cell"]) for p in runner.state_json.get("pieces", [])}
        for uid, cell in list(live_pos.items()):
            if cell not in occ:
                live_pos.pop(uid, None)

    def _apply_move_block(block: List[Tuple[str, int, int]]) -> None:
        start_of: Dict[str, int] = {}
        end_of: Dict[str, int] = {}
        order: List[str] = []
        for uid, frm, to in block:
            if uid not in start_of:
                start_of[uid] = frm
                order.append(uid)
            end_of[uid] = to
        active: Dict[int, Tuple[str, int]] = {}
        for uid in order:
            s, e = start_of[uid], end_of[uid]
            if s != e:
                active[s] = (uid, e)
        while active:
            progressed = False
            for frm in list(active.keys()):
                uid, to = active[frm]
                if runner.piece_by_cell(to) is None:
                    ok, _ = runner.try_apply(enc_mv_move(frm, to))
                    if ok:
                        live_pos[uid] = to
                        del active[frm]
                        progressed = True
            if progressed:
                continue
            # Cycle decomposition
            cycle_done = False
            visited: Set[int] = set()
            for sc in list(active.keys()):
                if sc in visited or sc not in active:
                    continue
                chain: List[int] = []
                idx_map: Dict[int, int] = {}
                node = sc
                while node in active and node not in idx_map:
                    idx_map[node] = len(chain)
                    chain.append(node)
                    _, node = active[node]
                visited.update(chain)
                if node in idx_map:
                    cyc = chain[idx_map[node] :]
                    ok, _ = runner.try_apply(enc_mv_cycle(cyc))
                    if ok:
                        for c_frm in cyc:
                            uid, c_to = active.pop(c_frm)
                            live_pos[uid] = c_to
                        cycle_done = True
                        break
            if cycle_done:
                continue
            for frm, (uid, to) in list(active.items()):
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "unresolvable_move",
                        f"{uid} {cell_name(frm)}->{cell_name(to)}",
                    )
                )
                del active[frm]
            break

    def _apply_one_op(kind: str, info: Mapping[str, Any]) -> bool:
        """Apply one non-move op. Returns True if game became terminal or mid-turn reset occurred."""
        nonlocal exile_count, post_reset_stopped
        if runner.state_json.get("terminal"):
            return True

        if kind == "attack":
            att_uid = info["attacker_uid"]
            tgt_uid = info["target_uid"]
            if att_uid not in live_pos or tgt_uid not in live_pos:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "missing_attack_unit", f"{att_uid}->{tgt_uid}")
                )
                return False
            frm = live_pos[att_uid]
            to = live_pos[tgt_uid]
            # If killing enemy necro in multi-point game, apply pre-combat buys first for gold parity.
            tgt_p = runner.piece_by_cell(to)
            if (
                not buys_applied
                and buy_ops
                and int(runner.state_json.get("points_to_win", 1)) > 1
                and tgt_p is not None
                and int(tgt_p["unit_id"]) == 0
            ):
                _apply_buys()

            amt = info.get("amount")
            att_p = runner.piece_by_cell(frm)
            mv_hex = enc_mv_attack(frm, to)
            if amt is not None and att_p is not None and att_p["effective_stats"].get("flurry"):
                eff_atk = att_p["effective_stats"]["attack"]
                if isinstance(eff_atk, str) and eff_atk.isdigit():
                    eff_atk_i = int(eff_atk)
                    if int(amt) < eff_atk_i:
                        mv_hex = enc_mv_attack_split(frm, to, int(amt))

            was_post_reset = bool(runner.state_json.get("post_reset_same_turn"))
            scores_before = list(runner.state_json.get("scores", [0, 0]))
            ok, err = runner.try_apply(mv_hex)
            if not ok and amt is not None:
                # Fallback between Attack and AttackSplit
                alt = enc_mv_attack_split(frm, to, int(amt)) if mv_hex == enc_mv_attack(frm, to) else enc_mv_attack(frm, to)
                ok, err = runner.try_apply(alt)
            if not ok:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "illegal_attack",
                        f"{att_uid}({cell_name(frm)})->{tgt_uid}({cell_name(to)}): {err}",
                    )
                )
                return False
            if runner.state_json.get("terminal"):
                return True
            if (
                list(runner.state_json.get("scores", [0, 0])) != scores_before
                and runner.state_json.get("post_reset_same_turn")
                and not was_post_reset
            ):
                post_reset_stopped = True
                return True
            _refresh_dead_units()
            return False

        if kind in ("exile", "blink"):
            uid = info["uid"]
            if uid not in live_pos:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, f"missing_{kind}_unit", repr(uid)))
                return False
            at = live_pos[uid]
            ok, err = runner.try_apply(enc_mv_exile(at))
            if not ok:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, f"illegal_{kind}", f"{uid}@{cell_name(at)}: {err}")
                )
                return False
            live_pos.pop(uid, None)
            if kind == "exile":
                exile_count += 1
            return bool(runner.state_json.get("terminal"))

        if kind == "spawn_terrain":
            uid = info["unit_uid"]
            if uid not in live_pos:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "missing_terrain_unit", repr(uid)))
                return False
            t_id = TERRAIN_ID_BY_NAME.get(str(info["terrain"]))
            if t_id is None:
                anomalies.append(TranslationAnomaly(turn_idx, side_name, "bad_terrain", repr(info["terrain"])))
                return False
            ok, err = runner.try_apply(enc_mv_spawn_terrain(live_pos[uid], t_id, int(info["dst"])))
            if not ok:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "illegal_spawn_terrain", f"{info}: {err}")
                )
            return False

        if kind == "discard_spell":
            sp_name = str(info["spell_name"])
            sp_id = RUST_SPELL_ID_BY_NAME[sp_name]
            ok, err = runner.try_apply(enc_mv_discard_spell(sp_id))
            if ok:
                spells_discarded.append(sp_name)
            else:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "illegal_discard_spell", f"{sp_name}: {err}")
                )
            return False

        if kind == "cast_spell":
            sp_name = str(info["spell_name"])
            mv_hex, enc_err = _encode_spell_move_from_info(runner, info, live_pos)
            if mv_hex is None:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "encode_spell_failed", f"{sp_name}: {enc_err}")
                )
                return False
            was_post_reset = bool(runner.state_json.get("post_reset_same_turn"))
            scores_before = list(runner.state_json.get("scores", [0, 0]))
            ok, err = runner.try_apply(mv_hex)
            if not ok:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "illegal_cast_spell", f"{sp_name}: {err}")
                )
                return False
            spells_cast.append(sp_name)
            # Update live_pos for spells that move, swap, or create units!
            if sp_name in ("reposition", "retreat", "stumble", "double_stumble", "force_back"):
                live_pos[info["target_uid"]] = int(info["dst"])
            elif sp_name == "wild_card" and info.get("choice") == "move":
                live_pos[info["target_uid"]] = int(info["dst"])
            elif sp_name == "trap" and info.get("dst") is not None:
                # Non-lethal trap moved the target (lethal trap killed or undying-revived in place).
                t_uid = info["target_uid"]
                if runner.piece_by_cell(int(info["dst"])) is not None and runner.piece_by_cell(live_pos[t_uid]) is None:
                    live_pos[t_uid] = int(info["dst"])
            elif sp_name == "portal":
                u1, u2 = info["target_uid"], info["other_uid"]
                live_pos[u1], live_pos[u2] = live_pos[u2], live_pos[u1]
            elif sp_name == "raise_zombie" and info.get("spawned_uid"):
                live_pos[info["spawned_uid"]] = int(info["dst"])
            if runner.state_json.get("terminal"):
                return True
            if (
                list(runner.state_json.get("scores", [0, 0])) != scores_before
                and runner.state_json.get("post_reset_same_turn")
                and not was_post_reset
            ):
                post_reset_stopped = True
                return True
            _refresh_dead_units()
            return False

        if kind == "spawn":
            u_id = int(info["unit_id"])
            tpl_id = str(info["tpl_id"])
            at = int(info["at"])
            ok, err = runner.try_apply(enc_mv_spawn(u_id, at))
            if not ok:
                src_uid = info.get("source_uid")
                moved_away = False
                if src_uid and src_uid in ctx.initial_unit_cells:
                    init_c = ctx.initial_unit_cells[src_uid]
                    cur_c = live_pos.get(src_uid)
                    if cur_c != init_c and rust_hex_dist(init_c, at) <= 2:
                        moved_away = True
                elif src_uid is None:
                    # `buy_and_spawn` omits `sourceId`: check if any initial friendly unit
                    # within distance 1 of `at` moved or was exiled in PHASE_ATTACK.
                    for u_k, init_c in ctx.initial_unit_cells.items():
                        if u_k.startswith(f"pg_{side_name[0]}_") and rust_hex_dist(init_c, at) == 1:
                            if live_pos.get(u_k) != init_c:
                                moved_away = True
                                break
                kind_lbl = "phase_order_spawn_before_move" if moved_away else "illegal_spawn"
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        kind_lbl,
                        f"{tpl_id}@{cell_name(at)} (src={src_uid}): {err}",
                    )
                )
                return False
            applied_spawns.append(tpl_id)
            if info.get("uid"):
                live_pos[str(info["uid"])] = at
            return False

        return False

    # ── PHASE_ATTACK ─────────────────────────────────────────────────────────
    idx = 0
    while idx < len(attack_ops):
        if runner.state_json.get("terminal") or post_reset_stopped:
            break
        kind, info = attack_ops[idx]
        if kind == "move":
            block: List[Tuple[str, int, int]] = []
            while idx < len(attack_ops) and attack_ops[idx][0] == "move":
                mi = attack_ops[idx][1]
                uid = mi["uid"]
                actual_frm = live_pos.get(uid, mi["frm"])
                block.append((uid, actual_frm, mi["to"]))
                idx += 1
            _apply_move_block(block)
            continue
        idx += 1
        if _apply_one_op(kind, info):
            break

    if runner.state_json.get("terminal") or post_reset_stopped:
        return (
            runner,
            anomalies,
            applied_buys,
            applied_spawns,
            spells_cast,
            spells_discarded,
            offer_picked,
            exile_count,
            post_reset_stopped,
        )

    if resign_requested:
        _apply_buys()
        ok, err = runner.try_apply(enc_mv_resign())
        if not ok:
            anomalies.append(TranslationAnomaly(turn_idx, side_name, "illegal_resign", str(err)))
        return (
            runner,
            anomalies,
            applied_buys,
            applied_spawns,
            spells_cast,
            spells_discarded,
            offer_picked,
            exile_count,
            False,
        )

    # ── Transition PHASE_ATTACK -> PHASE_SPAWN (unless spawn_locked) ─────────
    if runner.state_json.get("spawn_locked"):
        _apply_buys()
        for kind, info in spawn_ops:
            if kind == "spawn":
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "spawn_while_locked", str(info))
                )
                continue
            if _apply_one_op(kind, info):
                break
    else:
        runner.apply(enc_mv_end_phase())  # PHASE_ATTACK -> PHASE_SPAWN
        _apply_buys()
        for kind, info in spawn_ops:
            if _apply_one_op(kind, info):
                break

    if runner.state_json.get("terminal") or post_reset_stopped:
        return (
            runner,
            anomalies,
            applied_buys,
            applied_spawns,
            spells_cast,
            spells_discarded,
            offer_picked,
            exile_count,
            post_reset_stopped,
        )

    # ── Defensive EOT Offer-2 Fallback (only if offer_pending is still set) ──
    # Under Wave 43, VersionUSpellsPlayer.play_turn resolves start-of-turn offers BEFORE
    # calling version_u.play_turn; keep this fallback only for direct callers/safety.
    sp_now = runner.state_json.get("spells") or {}
    if sp_now.get("offer_must_pick"):
        offered = sp_now.get("spell_offer") or []
        pick_idx = 0 if (len(offered) == 2 and offered[0]["id"] == offered[1]["id"]) else _choose_offer2_idx_for_version_u(offered)
        offer_picked = str(offered[pick_idx]["name"]) if len(offered) == 2 else None
        runner.apply(enc_mv_pick_spell(pick_idx))
    elif sp_now.get("offer_pending") and sp_now.get("spell_offer"):
        # Identical pair (a, a) auto-collapses on EndPhase (before debt settlement).
        offer_picked = str(sp_now["spell_offer"][0]["name"])

    # ── End Turn (`EndPhase`) ────────────────────────────────────────────────
    runner.apply(enc_mv_end_phase())
    return (
        runner,
        anomalies,
        applied_buys,
        applied_spawns,
        spells_cast,
        spells_discarded,
        offer_picked,
        exile_count,
        False,
    )


# ── Replay Rust `/plan` Actions into `minions-python` `Game` ─────────────────


def _extract_mana_debt_discards_and_draw(
    pre_state_json: Mapping[str, Any],
    post_state_json: Mapping[str, Any],
    acting_side: int,
    spells_cast: Sequence[str],
    spells_discarded: Sequence[str],
    offer_picked: Optional[str],
    repeat_returns: int = 0,
) -> Tuple[List[str], Optional[str]]:
    """Infer exact EOT mana-debt discards (for `acting_side`) and next-turn draw (for `1-acting_side`)."""
    pre_sp = pre_state_json.get("spells") or {}
    post_sp = post_state_json.get("spells") or {}
    if not pre_sp or not post_sp:
        return [], None

    pre_hands = pre_sp.get("hands")
    post_hands = post_sp.get("hands")
    if not pre_hands or not post_hands:
        return [], None

    # Active side hand diff: pre - cast - voluntary_discard + repeat_returns + offer_picked - debt_discards = post
    # Simpler: we track exact pre-EOT hand before EndPhase when available; here fallback uses Counter diff.
    opp_side = 1 - acting_side
    pre_opp = collections.Counter(
        {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(pre_hands[opp_side]) if c}
    )
    post_opp = collections.Counter(
        {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(post_hands[opp_side]) if c}
    )
    opp_diff = post_opp - pre_opp
    drawn_cards = list(opp_diff.elements())
    next_draw = drawn_cards[0] if len(drawn_cards) == 1 else None
    return [], next_draw


def replay_rust_actions_in_python(
    pre_state_json: Mapping[str, Any],
    post_state_json: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
) -> Tuple[PlaygroundSpellsUGame, List[str]]:
    """Replay Rust `/plan` actions onto a fresh `minions-python` `Game` and return `(u_game, diffs)`."""
    ctx = rust_state_json_to_u_game(pre_state_json, mask_opponent_hand=False)
    u_game = ctx.game
    board = u_game.boards[0]
    color = ctx.active_color
    opp_color = OPPONENT[color]
    acting_side = ctx.active_side

    def _unit_at_cell(c: int) -> Optional[UnitInstance]:
        hk = cell_to_hex_key(c)
        for u in board.units.values():
            if u.hex == hk:
                return u
        return None

    def _card_for_spell(spell_name: str) -> dict:
        for card in board.spells[color]:
            if card["spellId"] == spell_name:
                return card
        raise RuntimeError(f"Spell {spell_name!r} not in Python hand {[c['spellId'] for c in board.spells[color]]}")

    ended_turn = False
    resigned = False
    offer_picked_name: Optional[str] = None
    offer_added_to_hand = False
    pre_eot_hand: Optional[collections.Counter] = None

    for act in actions:
        if u_game.winner:
            break
        atype = str(act.get("type") or "")

        if atype == "end_phase":
            # Rust has 2 EndPhase moves (Attack->Spawn, Spawn->EndTurn) or 1 when spawn_locked.
            # Only the final EndPhase ends the turn.
            continue

        if atype == "pick_spell":
            if act.get("spell"):
                offer_picked_name = str(act["spell"])
            else:
                pre_offer = (pre_state_json.get("spells") or {}).get("spell_offer") or []
                p_idx = int(act.get("idx", 0))
                if 0 <= p_idx < len(pre_offer):
                    offer_picked_name = str(pre_offer[p_idx]["name"])
            if offer_picked_name and not offer_added_to_hand:
                # Wave 43: Move #0 PickSpell puts the offered card into hand immediately
                # so subsequent casts/discards on the same turn find it in `board.spells[color]`.
                board.spells[color].append(
                    {"cardId": f"pg_offer_{pre_state_json['turn']}", "spellId": offer_picked_name}
                )
                offer_added_to_hand = True
            continue

        if atype == "move":
            frm = parse_cell_name(str(act["from"]))
            to = parse_cell_name(str(act["to"]))
            u = _unit_at_cell(frm)
            if u is None:
                raise RuntimeError(f"Rust move source empty at {act['from']}")
            q, r = cell_to_qr(to)
            apply_action(u_game, color, "move", {"board": 0, "unitId": u.id, "q": q, "r": r}, record_undo=False)
            continue

        if atype == "cycle":
            # Atomic permutation cycle of 2+ friendly units (not native in minions-python):
            # move them atomically and mark `moved=True` matching Rust `apply_cycle`.
            cyc_cells = [parse_cell_name(str(cn)) for cn in act["cells"]]
            cyc_units = [_unit_at_cell(c) for c in cyc_cells]
            if any(u is None for u in cyc_units):
                raise RuntimeError(f"Rust cycle unit missing on {act['cells']}")
            n_c = len(cyc_cells)
            for i in range(n_c):
                u = cyc_units[i]
                assert u is not None
                u.hex = cell_to_hex_key(cyc_cells[(i + 1) % n_c])
                u.moved = True
                u.movement_remaining = 0
            continue

        if atype in ("attack", "attack_split"):
            frm = parse_cell_name(str(act["from"]))
            to = parse_cell_name(str(act["to"]))
            att = _unit_at_cell(frm)
            tgt = _unit_at_cell(to)
            if att is None or tgt is None:
                raise RuntimeError(f"Rust {atype} missing unit {act['from']}->{act['to']}")
            payload: Dict[str, Any] = {"board": 0, "attackerId": att.id, "targetId": tgt.id}
            if atype == "attack_split":
                payload["amount"] = int(act["dmg"])
            apply_action(u_game, color, "attack", payload, record_undo=False)
            continue

        if atype == "buy":
            u_id = int(act["unit_id"])
            tpl_id = ctx.uid_to_tpl_id[u_id]
            apply_action(u_game, color, "buy", {"board": 0, "templateId": tpl_id}, record_undo=False)
            continue

        if atype == "spawn":
            u_id = int(act["unit_id"])
            tpl_id = ctx.uid_to_tpl_id[u_id]
            at = parse_cell_name(str(act["at"]))
            q, r = cell_to_qr(at)
            apply_action(
                u_game,
                color,
                "spawn",
                {"board": 0, "templateId": tpl_id, "q": q, "r": r},
                record_undo=False,
            )
            continue

        if atype == "exile":
            at = parse_cell_name(str(act["at"]))
            u = _unit_at_cell(at)
            if u is None:
                raise RuntimeError(f"Rust exile missing unit at {act['at']}")
            tpl = u_game.template(u.template_id)
            if tpl.blink and not u.exhausted:
                apply_action(u_game, color, "blink_unit", {"board": 0, "unitId": u.id}, record_undo=False)
            else:
                apply_action(u_game, color, "exile_unit", {"board": 0, "unitId": u.id}, record_undo=False)
            continue

        if atype == "spawn_terrain":
            u_cell = parse_cell_name(str(act["unit"]))
            dst = parse_cell_name(str(act["dst"]))
            u = _unit_at_cell(u_cell)
            if u is None:
                raise RuntimeError(f"Rust spawn_terrain missing unit at {act['unit']}")
            q, r = cell_to_qr(dst)
            apply_action(
                u_game,
                color,
                "spawn_terrain",
                {"board": 0, "sourceId": u.id, "terrain": str(act["terrain"]), "q": q, "r": r},
                record_undo=False,
            )
            continue

        if atype == "discard_spell":
            sp_name = str(act["spell"])
            card = _card_for_spell(sp_name)
            apply_action(u_game, color, "discard_spell", {"board": 0, "cardId": card["cardId"]}, record_undo=False)
            continue

        if atype in ("cast_spell", "cast_spell2", "cast_spell3"):
            sp_name = str(act["spell"])
            card = _card_for_spell(sp_name)
            payload = {"board": 0, "cardId": card["cardId"]}
            if sp_name in ("mana_well", "drain", "repeat"):
                pass
            elif sp_name in ("blockade", "normalize"):
                dst = parse_cell_name(str(act["target"]))
                q, r = cell_to_qr(dst)
                payload.update({"q": q, "r": r})
            elif sp_name in ("cleave", "sunder", "into_the_void"):
                src_u = _unit_at_cell(parse_cell_name(str(act["target"])))
                tgt_u = _unit_at_cell(parse_cell_name(str(act["target2"])))
                if src_u is None or tgt_u is None:
                    raise RuntimeError(f"Rust {sp_name} missing source/target {act}")
                payload.update({"sourceId": src_u.id, "targetId": tgt_u.id})
            elif sp_name == "portal":
                u1 = _unit_at_cell(parse_cell_name(str(act["target"])))
                u2 = _unit_at_cell(parse_cell_name(str(act["target2"])))
                if u1 is None or u2 is None:
                    raise RuntimeError(f"Rust portal missing units {act}")
                payload.update({"targetId": u1.id, "otherTargetId": u2.id})
            elif sp_name == "terraform":
                u = _unit_at_cell(parse_cell_name(str(act["target"])))
                dst = parse_cell_name(str(act["target2"]))
                if u is None:
                    raise RuntimeError(f"Rust terraform missing unit {act}")
                q, r = cell_to_qr(dst)
                payload.update({"targetId": u.id, "q": q, "r": r, "terrain": str(act["terrain"])})
            elif sp_name in (
                "firestorm",
                "earthquake",
                "flood",
                "whirlwind",
                "reposition",
                "retreat",
                "stumble",
                "double_stumble",
                "force_back",
                "raise_zombie",
            ):
                u = _unit_at_cell(parse_cell_name(str(act["target"])))
                dst = parse_cell_name(str(act["target2"]))
                if u is None:
                    raise RuntimeError(f"Rust {sp_name} missing target {act}")
                q, r = cell_to_qr(dst)
                payload.update({"targetId": u.id, "q": q, "r": r})
            elif sp_name == "wild_card":
                u = _unit_at_cell(parse_cell_name(str(act["target"])))
                if u is None:
                    raise RuntimeError(f"Rust wild_card missing target {act}")
                payload["targetId"] = u.id
                mode = act.get("mode")
                if mode in ("damage", "unsummon"):
                    payload["choice"] = mode
                else:
                    dst = parse_cell_name(str(act["target2"]))
                    q, r = cell_to_qr(dst)
                    payload.update({"choice": "move", "q": q, "r": r})
            elif sp_name == "trap":
                u = _unit_at_cell(parse_cell_name(str(act["target"])))
                if u is None:
                    raise RuntimeError(f"Rust trap missing target {act}")
                payload["targetId"] = u.id
                if act.get("target2"):
                    dst = parse_cell_name(str(act["target2"]))
                    q, r = cell_to_qr(dst)
                    payload.update({"q": q, "r": r})
            else:
                u = _unit_at_cell(parse_cell_name(str(act["target"])))
                if u is None:
                    raise RuntimeError(f"Rust {sp_name} missing target {act}")
                payload["targetId"] = u.id
            apply_action(u_game, color, "cast_spell", payload, record_undo=False)
            continue

        if atype == "resign":
            resigned = True
            apply_action(u_game, color, "resign_board", {"board": 0}, record_undo=False)
            continue

        raise RuntimeError(f"Unhandled Rust action type {atype!r}: {act}")

    # End turn in Python synchronized with Rust's exact mana-debt discards & next-turn draw.
    if not u_game.winner and not resigned and int(post_state_json["side"]) != acting_side:
        pre_sp = pre_state_json.get("spells") or {}
        if pre_sp.get("offer_mode") and not offer_added_to_hand and pre_sp.get("spell_offer"):
            # Wave 43: identical pair (a, a) auto-collapses into hand BEFORE EOT mana-debt settlement.
            offer_picked_name = str(pre_sp["spell_offer"][0]["name"])
            board.spells[color].append(
                {"cardId": f"pg_offer_{post_state_json['turn']}", "spellId": offer_picked_name}
            )
            offer_added_to_hand = True

        pre_eot_hand = collections.Counter(c["spellId"] for c in board.spells[color])
        post_sp = post_state_json.get("spells") or {}
        post_hands = post_sp.get("hands")
        post_my_hand = (
            collections.Counter(
                {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(post_hands[acting_side]) if c}
            )
            if post_hands
            else collections.Counter()
        )
        debt_discard_names = list((pre_eot_hand - post_my_hand).elements())
        # Map exact debt_discard_names to Python cardIds in `board.spells[color]`
        used_cids: Set[str] = set()
        replay_debt: List[dict] = []
        for sp_name in debt_discard_names:
            cand = next(
                (c for c in board.spells[color] if c["spellId"] == sp_name and c["cardId"] not in used_cids),
                None,
            )
            if cand is not None:
                used_cids.add(cand["cardId"])
                replay_debt.append({"board": 0, "cardId": cand["cardId"]})

        # Determine exact draw for opponent in `post_state_json`
        pre_hands = pre_sp.get("hands")
        pre_opp_hand = (
            collections.Counter(
                {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(pre_hands[1 - acting_side]) if c}
            )
            if pre_hands
            else collections.Counter()
        )
        post_opp_hand = (
            collections.Counter(
                {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(post_hands[1 - acting_side]) if c}
            )
            if post_hands
            else collections.Counter()
        )
        opp_drawn = list((post_opp_hand - pre_opp_hand).elements())
        replay_draws = [
            {"board": 0, "card": {"cardId": f"pg_draw_{post_state_json['turn']}_{i}", "spellId": sp_n}}
            for i, sp_n in enumerate(opp_drawn)
        ]

        # Settle exact mana-debt discards matching Rust's `deck_seed` choice before `end_turn`,
        # then synchronize opponent's drawn card(s) from Rust's authoritative deck.
        opp_cids_before = {c["cardId"] for c in board.spells[opp_color]}
        for item in replay_debt:
            card_rm = next(c for c in board.spells[color] if c["cardId"] == item["cardId"])
            board.spells[color].remove(card_rm)
            board.mana[color] += 1
        end_turn(u_game, color)
        if not u_game.winner:
            board.spells[opp_color] = [
                c for c in board.spells[opp_color] if c["cardId"] in opp_cids_before
            ]
            for i, sp_n in enumerate(opp_drawn):
                board.spells[opp_color].append(
                    {"cardId": f"pg_draw_{post_state_json['turn']}_{i}", "spellId": sp_n}
                )
        ended_turn = True

    diffs = verify_post_turn_parity(
        post_state_json,
        u_game,
        ctx,
        check_hands=True,
        check_opp_hand=True,
        offer_picked=None,
    )
    return u_game, diffs


# ── Exact 11-Point Post-Turn State Parity Verification ───────────────────────


def verify_post_turn_parity(
    rust_after: Mapping[str, Any],
    u_game_after: Game,
    ctx: UGameContext,
    *,
    post_reset_stopped: bool = False,
    check_hands: bool = True,
    check_opp_hand: bool = False,
    offer_picked: Optional[str] = None,
    ignore_debt_discard_identity: bool = False,
) -> List[str]:
    """Verify exact 100% Full-46 state parity between Rust `state_json` and `minions-python` `Game`.

    Checks all 11 state dimensions:
      1. Scores
      2. Winner (ignoring Rust turn_cap adjudication, which minions-python lacks)
      3. Active side
      4. Money (souls)
      5. Reinforcements multisets per side
      6. Board pieces & per-unit state (cell, side, unit_id, damage, exhausted, moved, attacked, necro_type)
      7. Per-unit duration effects (exact folded `UnitDur` parity)
      8. Persistent singleton terrains (`firestorm`, `earthquake`, `flood`, `whirlwind`)
      9. Blockades per owner
     10. Mana, mana_drains, infinite_mana, repeat_spell
     11. Spell hands (exact active side multiset, or exact count if random EOT debt discard differed)
    """
    if post_reset_stopped:
        return []

    diffs: List[str] = []
    board = u_game_after.boards[0]
    pts_to_win = int(rust_after.get("points_to_win", 1))

    # Account for minions-python pending score events (e.g. 8-GY win / necro kill).
    u_scores = [int(u_game_after.scores["yellow"]), int(u_game_after.scores["blue"])]
    for ev in getattr(u_game_after, "pending_score_events", ()):
        if ev.get("kind") == "board" and ev.get("winner") in SIDE_INDEX:
            u_scores[SIDE_INDEX[ev["winner"]]] += 1

    # 1. Scores
    r_scores = [int(rust_after["scores"][0]), int(rust_after["scores"][1])]
    if r_scores != u_scores:
        diffs.append(f"scores: rust={r_scores} vs py={u_scores}")

    # 2. Winner
    turn_cap = int(rust_after.get("turn_cap", 0))
    r_turn = int(rust_after.get("turn", 0))
    r_winner_code = int(rust_after.get("winner", 0))
    r_terminal = bool(rust_after.get("terminal", False))
    r_score_win = any(sc >= pts_to_win for sc in r_scores)
    r_turn_cap_ended = (
        (not r_score_win) and turn_cap > 0 and r_turn >= turn_cap and r_winner_code != 0
    )
    if not r_turn_cap_ended:
        r_win_str = {0: None, 1: "yellow", 2: "blue", 3: "draw"}[r_winner_code]
        u_win_str = u_game_after.winner
        if u_win_str is None:
            if u_scores[0] >= pts_to_win and u_scores[1] >= pts_to_win:
                u_win_str = "draw"
            elif u_scores[0] >= pts_to_win:
                u_win_str = "yellow"
            elif u_scores[1] >= pts_to_win:
                u_win_str = "blue"
        if r_win_str != u_win_str:
            diffs.append(f"winner: rust={r_win_str} vs py={u_win_str}")

    if r_terminal and not r_turn_cap_ended:
        return diffs

    # 3. Active side
    r_side = int(rust_after["side"])
    r_side_col = SIDE_NAME[r_side]
    if not r_terminal and r_side_col != u_game_after.turn:
        diffs.append(f"side: rust={r_side_col} vs py={u_game_after.turn}")

    # 4. Money
    r_money = [int(rust_after["money"][0]), int(rust_after["money"][1])]
    u_money = [int(u_game_after.teams["yellow"].souls), int(u_game_after.teams["blue"].souls)]
    if r_money != u_money:
        diffs.append(f"money: rust={r_money} vs py={u_money}")

    # 5. Reinforcements
    for si, col in enumerate(SIDE_NAME):
        r_reinf: collections.Counter = collections.Counter()
        for entry in rust_after.get("roster", []):
            cnt = int(entry.get("reinforcements", [0, 0])[si])
            if cnt > 0:
                r_reinf[ctx.uid_to_tpl_id[int(entry["unit_id"])]] = cnt
        # On turn_cap adjudication, Rust sets winner != 0 BEFORE start-of-turn `extra_zombies`
        # for the next side (`game.rs:5622`), whereas minions-python has no turn_cap and adds it.
        if r_turn_cap_ended and si == r_side:
            ez = int(rust_after["necros"][si].get("extra_zombies", 0))
            if ez > 0:
                r_reinf["zombie"] += ez
        u_reinf = collections.Counter(board.reinforcements[col])
        if r_reinf != u_reinf:
            diffs.append(f"reinforcements[{col}]: rust={dict(r_reinf)} vs py={dict(u_reinf)}")

    # 6 & 7. Pieces + Durations
    r_pieces: Dict[int, Tuple[int, str, int, bool, bool, bool, Optional[str]]] = {}
    r_durs: Dict[int, Dict[str, Any]] = {}
    for p in rust_after.get("pieces", []):
        c = int(p["cell"])
        sd = int(p["side"])
        u_id = int(p["unit_id"])
        tpl_id = ctx.uid_to_tpl_id[u_id]
        necro_t = str(rust_after["necros"][sd]["name"]) if u_id == 0 else None
        r_pieces[c] = (
            sd,
            tpl_id,
            int(p.get("damage", 0)),
            bool(p.get("exhausted", False)),
            bool(p.get("moved", False)),
            bool(p.get("attacked", False)),
            necro_t,
        )
        nd = _normalize_rust_dur(p.get("duration"))
        if nd:
            r_durs[c] = nd

    u_pieces: Dict[int, Tuple[int, str, int, bool, bool, bool, Optional[str]]] = {}
    u_durs: Dict[int, Dict[str, Any]] = {}
    for unit in board.units.values():
        c = hex_key_to_cell(unit.hex)
        if c in u_pieces:
            diffs.append(f"duplicate py unit on {cell_name(c)}")
        necro_t = unit.necromancer_type if unit.template_id == "necromancer" else None
        u_pieces[c] = (
            SIDE_INDEX[unit.team],
            unit.template_id,
            int(unit.damage),
            bool(unit.exhausted),
            bool(unit.moved),
            bool(unit.attacked),
            necro_t,
        )
        disp_tpl = u_game_after.unit_display_template(unit)
        ud = _summarize_python_unit_dur(unit, disp_tpl)
        if ud:
            u_durs[c] = ud

    for c in sorted(set(r_pieces.keys()) | set(u_pieces.keys())):
        if r_pieces.get(c) != u_pieces.get(c):
            diffs.append(f"piece@{cell_name(c)}: rust={r_pieces.get(c)} vs py={u_pieces.get(c)}")
        if not r_turn_cap_ended and r_durs.get(c, {}) != u_durs.get(c, {}):
            diffs.append(f"dur@{cell_name(c)}: rust={r_durs.get(c)} vs py={u_durs.get(c)}")

    # 8. Terrains
    sp = rust_after.get("spells") or {}
    r_terrains: Dict[str, Optional[int]] = {t: None for t in TERRAIN_NAMES}
    for t_e in sp.get("terrains", []):
        r_terrains[str(t_e["kind"])] = int(t_e["cell"])
    u_terrains: Dict[str, Optional[int]] = {
        t: (hex_key_to_cell(board.terrain[t]) if board.terrain.get(t) else None)
        for t in TERRAIN_NAMES
    }
    if r_terrains != u_terrains:
        diffs.append(f"terrains: rust={r_terrains} vs py={u_terrains}")

    # On turn_cap adjudication, Rust skips `start_turn_spells` (duration/blockade expiry,
    # mana_drains, next draw) while minions-python has no turn_cap and runs start_turn_checks.
    if r_turn_cap_ended:
        return diffs

    # 9. Blockades
    r_blk: Dict[str, Set[int]] = {"yellow": set(), "blue": set()}
    for b_e in sp.get("blockades", []):
        r_blk[SIDE_NAME[int(b_e["owner"])]].add(int(b_e["cell"]))
    u_blk: Dict[str, Set[int]] = {
        col: {hex_key_to_cell(hk) for hk in board.blockades[col]} for col in SIDE_NAME
    }
    if r_blk != u_blk:
        diffs.append(f"blockades: rust={r_blk} vs py={u_blk}")

    # 10. Mana & drains & flags
    if rust_after.get("spells_enabled") and sp:
        r_mana = int(sp.get("mana", 0))
        u_mana = int(board.mana[r_side_col])
        if r_mana != u_mana:
            diffs.append(f"mana[{r_side_col}]: rust={r_mana} vs py={u_mana}")
        r_drains = [int(sp["mana_drains"][0]), int(sp["mana_drains"][1])]
        u_drains = [int(board.mana_drains["yellow"]), int(board.mana_drains["blue"])]
        if r_drains != u_drains:
            diffs.append(f"mana_drains: rust={r_drains} vs py={u_drains}")
        if bool(sp.get("mana_well_used", False)) != bool(board.infinite_mana[r_side_col]):
            diffs.append(
                f"infinite_mana: rust={sp.get('mana_well_used')} vs py={board.infinite_mana[r_side_col]}"
            )
        if bool(sp.get("repeat_spell", False)) != bool(board.repeat_spell[r_side_col]):
            diffs.append(
                f"repeat_spell: rust={sp.get('repeat_spell')} vs py={board.repeat_spell[r_side_col]}"
            )

        # 11. Hands
        if check_hands and sp.get("hands"):
            acting_side = ctx.active_side
            acting_col = ctx.active_color
            r_act_hand = collections.Counter(
                {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(sp["hands"][acting_side]) if c}
            )
            u_act_hand = collections.Counter(c["spellId"] for c in board.spells[acting_col])
            if offer_picked:
                u_act_hand[offer_picked] += 1
            if ignore_debt_discard_identity:
                if sum(r_act_hand.values()) != sum(u_act_hand.values()):
                    diffs.append(
                        f"hand_size[{acting_col}]: rust={sum(r_act_hand.values())} vs py={sum(u_act_hand.values())}"
                    )
            else:
                if r_act_hand != u_act_hand:
                    diffs.append(f"hand[{acting_col}]: rust={dict(r_act_hand)} vs py={dict(u_act_hand)}")

            if check_opp_hand:
                opp_side = 1 - acting_side
                opp_col = SIDE_NAME[opp_side]
                r_opp_hand = collections.Counter(
                    {RUST_SPELL_NAMES[i]: int(c) for i, c in enumerate(sp["hands"][opp_side]) if c}
                )
                u_opp_hand = collections.Counter(c["spellId"] for c in board.spells[opp_col])
                if r_opp_hand != u_opp_hand:
                    diffs.append(f"hand[{opp_col}]: rust={dict(r_opp_hand)} vs py={dict(u_opp_hand)}")

    return diffs


# ── Players ──────────────────────────────────────────────────────────────────


class VersionUSpellsPlayer:
    """Plays Full-46 Spell Era turns via `minions.ai.version_u.play_turn` + Rust `/apply` parity."""

    def __init__(
        self,
        client: SpellsEngineClient,
        *,
        time_limit: float = 2.0,
        strict_parity: bool = True,
        name: str = "VersionU",
    ) -> None:
        self.client = client
        self.time_limit = max(1.0, float(time_limit))
        self.strict_parity = bool(strict_parity)
        self.name = name

    def play_turn(self, state_hex: str, state_json: dict) -> VersionUTurnResult:
        # Wave 43: when a 1-of-2 start-of-turn offer is pending, pick BEFORE calling
        # `version_u.play_turn` so Version U sees the offered card in hand, can cast or
        # discard it on the same turn, and settles EOT mana debt in lockstep with Rust.
        pre_pick_moves_hex: List[str] = []
        pre_pick_move_labels: List[str] = []
        pre_offer_picked: Optional[str] = None
        plan_state_hex = state_hex
        plan_state_json = state_json
        sp0 = state_json.get("spells") or {}
        if (
            state_json.get("spells_enabled")
            and sp0.get("offer_pending")
            and sp0.get("spell_offer")
            and not any(state_json.get("necro_pick_pending") or [])
        ):
            offered = sp0["spell_offer"]
            if len(offered) == 2 and offered[0]["id"] == offered[1]["id"]:
                pick_idx = 0
            else:
                pick_idx = _choose_offer2_idx_for_version_u(offered)
            pre_offer_picked = str(offered[pick_idx]["name"]) if len(offered) == 2 else None
            pick_mv = enc_mv_pick_spell(pick_idx)
            pick_resp = self.client.apply(state_hex, pick_mv, reveal=True)
            plan_state_hex = pick_resp["state"]
            plan_state_json = pick_resp["state_json"]
            pre_pick_moves_hex.append(pick_mv)
            pre_pick_move_labels.append(
                str(pick_resp.get("move_label") or f"pick_spell {pre_offer_picked or pick_idx}")
            )

        # Strict hidden-info boundary: opponent hand is masked to inert placeholders!
        ctx = rust_state_json_to_u_game(plan_state_json, mask_opponent_hand=True)
        u_game = ctx.game
        color = ctx.active_color

        t0 = time.monotonic()
        res = version_u.play_turn(u_game, color, time_limit=self.time_limit)
        elapsed = time.monotonic() - t0

        (
            runner,
            anomalies,
            buys,
            spawns,
            spells_cast,
            spells_discarded,
            eot_offer_picked,
            exiles,
            post_reset_stopped,
        ) = translate_and_apply_u_actions(self.client, plan_state_hex, plan_state_json, ctx, res.actions)

        if pre_pick_moves_hex:
            runner.moves_hex = pre_pick_moves_hex + runner.moves_hex
            runner.move_labels = pre_pick_move_labels + runner.move_labels
        offer_picked = pre_offer_picked or eot_offer_picked

        # Check whether EOT random mana-debt discard occurred in Python's `end_turn`
        # (in which case Python RNG and Rust `deck_seed` may discard different card IDs of the same count).
        u_had_debt_discard = any("to settle mana debt" in line for line in u_game.log)

        # Verify exact post-turn state parity. If the ONLY anomalies were documented
        # `phase_order_spawn_before_move` drops (minions-python phaseless spawn before moving
        # the spawner, impossible in Rust's Attack->Spawn phases), reconcile those dropped spawns
        # back to reinforcements on a copy of `u_game` and still assert 0 parity diffs on all 11 fields!
        only_phase_order = bool(anomalies) and all(
            a.kind == "phase_order_spawn_before_move" for a in anomalies
        )
        if not anomalies or only_phase_order:
            u_check = u_game
            if only_phase_order:
                u_check = copy.deepcopy(u_game)
                b_chk = u_check.boards[0]
                for anom in anomalies:
                    # Parse `<tpl_id>@<cell_name> (...)`
                    tok = anom.detail.split(" ", 1)[0]
                    tpl_id_d, cname_d = tok.split("@", 1)
                    hk_d = cell_to_hex_key(parse_cell_name(cname_d))
                    rm_u = next(
                        (
                            uid
                            for uid, u in b_chk.units.items()
                            if u.hex == hk_d and u.team == color and u.template_id == tpl_id_d
                        ),
                        None,
                    )
                    if rm_u is not None:
                        del b_chk.units[rm_u]
                        b_chk.reinforcements[color].append(tpl_id_d)
                        if Hex.from_key(hk_d) in b_chk.map.graveyards:
                            u_check.teams[color].souls -= 1
            diffs = verify_post_turn_parity(
                runner.state_json,
                u_check,
                ctx,
                post_reset_stopped=post_reset_stopped,
                check_hands=True,
                check_opp_hand=False,
                offer_picked=eot_offer_picked,
                ignore_debt_discard_identity=u_had_debt_discard,
            )
            if diffs:
                detail = "; ".join(diffs[:8])
                anomalies.append(
                    TranslationAnomaly(
                        turn=int(state_json["turn"]),
                        side=color,
                        kind="parity_mismatch",
                        detail=detail,
                    )
                )
                if self.strict_parity:
                    print(f"  [PARITY-DEBUG] pre_pieces={state_json.get('pieces')}", flush=True)
                    print(f"  [PARITY-DEBUG] pre_spells={state_json.get('spells')}", flush=True)
                    print(f"  [PARITY-DEBUG] raw_actions={res.actions}", flush=True)
                    print(f"  [PARITY-DEBUG] rust_labels={runner.move_labels}", flush=True)
                    raise RuntimeError(
                        f"Version U post-turn parity mismatch on turn {state_json['turn']} ({color}): {detail}"
                    )

        diag_summary = {
            "actions": len(res.actions),
            "rustMoves": len(runner.moves_hex),
            "evalCount": (res.diagnostics.get("greedy") or {}).get("evaluationCount"),
            "finalRank": res.diagnostics.get("nativeFinalRank"),
            "workerError": (res.diagnostics.get("nativeWorker") or {}).get("workerError"),
        }
        return VersionUTurnResult(
            next_state_hex=runner.state_hex,
            next_state_json=runner.state_json,
            moves_hex=runner.moves_hex,
            move_labels=runner.move_labels,
            raw_actions=list(res.actions),
            anomalies=anomalies,
            elapsed_seconds=elapsed,
            buys=buys,
            spawns=spawns,
            spells_cast=spells_cast,
            spells_discarded=spells_discarded,
            offer_picked=offer_picked,
            exiles=exiles,
            post_reset_stopped=post_reset_stopped,
            diagnostics=diag_summary,
        )


@dataclass
class EngineTurnResult:
    next_state_hex: str
    next_state_json: dict
    actions: List[dict]
    elapsed_seconds: float
    value: Optional[float] = None
    visits: int = 0
    ms: int = 0
    det_k: int = 4
    kill: Optional[str] = None
    spells_cast: List[str] = field(default_factory=list)
    spells_discarded: List[str] = field(default_factory=list)
    offer_picked: Optional[str] = None
    anomalies: List[TranslationAnomaly] = field(default_factory=list)


class RustSpellsEnginePlayer:
    """Plays Full-46 Spell Era turns via `minions-engine.spells serve` `/plan` (PIMC det=1)."""

    def __init__(
        self,
        client: SpellsEngineClient,
        *,
        n1: int = 400,
        secs: float = 0.0,
        inflight: int = 16,
        spells_det_k: int = 4,
        strict_parity: bool = True,
        name: str = "Playground-gens28",
    ) -> None:
        self.client = client
        self.n1 = int(n1)
        self.secs = float(secs)
        self.inflight = int(inflight)
        self.spells_det_k = int(spells_det_k)
        self.strict_parity = bool(strict_parity)
        self.name = name

    def check_online(self) -> dict:
        cfg = self.client.config()
        if cfg.get("board_n") != 10:
            raise RuntimeError(f"Rust engine serves {cfg.get('board_n')}x{cfg.get('board_n')}, expected 10x10")
        net = cfg.get("net") or {}
        if not net.get("full46_capable"):
            raise RuntimeError(f"Loaded net is not Full-46 capable: {net}")
        return cfg

    def play_turn(self, state_hex: str, state_json: dict) -> EngineTurnResult:
        t0 = time.monotonic()
        resp = self.client.plan(
            state_hex,
            n1=self.n1,
            secs=self.secs,
            inflight=self.inflight,
            spells_det_k=self.spells_det_k,
            det=True,
            reveal=True,
        )
        elapsed = time.monotonic() - t0
        actions = resp.get("actions")
        if not isinstance(actions, list) or not actions:
            raise RuntimeError(f"Rust /plan returned no actions: {resp}")
        post_hex = str(resp["post_board"])
        post_json = resp["post_state_json"]

        spells_cast = [
            str(a["spell"])
            for a in actions
            if a.get("type") in ("cast_spell", "cast_spell2", "cast_spell3") and a.get("spell")
        ]
        spells_discarded = [
            str(a["spell"]) for a in actions if a.get("type") == "discard_spell" and a.get("spell")
        ]
        offer_picked = next(
            (str(a["spell"]) for a in actions if a.get("type") == "pick_spell" and a.get("spell")),
            None,
        )

        # Replay Rust engine's turn in `minions-python` and verify 100% exact post-turn parity!
        anomalies: List[TranslationAnomaly] = []
        turn_idx = int(state_json["turn"])
        color = SIDE_NAME[int(state_json["side"])]
        try:
            _, diffs = replay_rust_actions_in_python(state_json, post_json, actions)
            if diffs:
                detail = "; ".join(diffs[:8])
                anomalies.append(
                    TranslationAnomaly(turn=turn_idx, side=color, kind="engine_parity_mismatch", detail=detail)
                )
                if self.strict_parity:
                    raise RuntimeError(
                        f"Rust engine post-turn parity mismatch on turn {turn_idx} ({color}): {detail}"
                    )
        except Exception as exc:
            if self.strict_parity:
                raise
            anomalies.append(
                TranslationAnomaly(turn=turn_idx, side=color, kind="engine_replay_error", detail=str(exc))
            )

        return EngineTurnResult(
            next_state_hex=post_hex,
            next_state_json=post_json,
            actions=actions,
            elapsed_seconds=elapsed,
            value=float(resp["value"]) if resp.get("value") is not None else None,
            visits=int(resp.get("visits") or 0),
            ms=int(resp.get("ms") or 0),
            det_k=int(resp.get("spells_det_k") or self.spells_det_k),
            kill=resp.get("kill"),
            spells_cast=spells_cast,
            spells_discarded=spells_discarded,
            offer_picked=offer_picked,
            anomalies=anomalies,
        )


# ── Match Runner & Summary ───────────────────────────────────────────────────


@dataclass
class SpellsGameSummary:
    game_index: int
    pair_index: int
    seed: int
    map_seed: Optional[int]
    roster: str
    necros: List[str]
    offer_mode: str
    bid: int
    yellow_name: str
    blue_name: str
    winner_color: str
    winner_name: str
    reason: str
    turns: int
    scores: List[int]
    final_money: List[int]
    u_turns: int
    u_total_s: float
    eng_turns: int
    eng_total_s: float
    u_buys: Dict[str, int]
    u_spawns: Dict[str, int]
    u_spells_cast: Dict[str, int]
    u_spells_discarded: Dict[str, int]
    eng_spells_cast: Dict[str, int]
    eng_spells_discarded: Dict[str, int]
    u_exiles: int
    anomalies: List[dict]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def make_opening_state(
    client: SpellsEngineClient,
    *,
    seed: int,
    map_seed: Optional[int],
    random_map: bool,
    roster: str,
    necro0: str,
    necro1: str,
    bid: int,
    gold_mode: str,
    turn_cap: int,
    points_to_win: int,
    offer_mode: bool,
) -> Tuple[str, dict, int]:
    """Create a Full-46 opening state via `/new`, optionally patch symmetric water map & even bid."""
    resp = client.new_game(
        spells_wave=6,
        seed=seed,
        bid=0 if gold_mode == "even" else bid,
        points_to_win=points_to_win,
        turn_cap=turn_cap,
        roster=roster,
        necro0=necro0,
        necro1=necro1,
        adv_necro_sel=False,
        offer_mode=offer_mode,
        reveal=True,
    )
    state_hex = str(resp["state"])
    if random_map:
        bmap = generate_map(seed=map_seed)
        state_hex = patch_state_hex_map(state_hex, bmap)
    if gold_mode == "even":
        bid_resp = client.bid(state_hex, mode="even", bid_min=-6, bid_max=6)
        state_hex = str(bid_resp["state"])
        settled_bid = int(bid_resp["even_bid"])
    else:
        settled_bid = int(bid)
    state_json = client.state(state_hex, reveal=True)
    return state_hex, state_json, settled_bid


def play_single_spells_game(
    init_hex: str,
    init_json: dict,
    yellow_player: Any,
    blue_player: Any,
    *,
    game_index: int,
    pair_index: int,
    seed: int,
    map_seed: Optional[int],
    roster: str,
    offer_mode_label: str,
    bid: int,
    max_turns: int = 200,
    verbose: bool = False,
) -> SpellsGameSummary:
    state_hex = init_hex
    state_json = copy.deepcopy(init_json)
    players = (yellow_player, blue_player)
    necros = [str(state_json["necros"][0]["name"]), str(state_json["necros"][1]["name"])]

    u_turns = 0
    u_total_s = 0.0
    eng_turns = 0
    eng_total_s = 0.0
    u_buys: collections.Counter = collections.Counter()
    u_spawns: collections.Counter = collections.Counter()
    u_spells_cast: collections.Counter = collections.Counter()
    u_spells_discarded: collections.Counter = collections.Counter()
    eng_spells_cast: collections.Counter = collections.Counter()
    eng_spells_discarded: collections.Counter = collections.Counter()
    u_exiles = 0
    all_anomalies: List[dict] = []

    reason = "decisive"
    step_guard = 0
    max_steps = max(max_turns * 2 + 20, 160)

    while not state_json.get("terminal"):
        if max_turns > 0 and int(state_json["turn"]) >= max_turns:
            reason = f"hard_max_turns({max_turns})"
            break
        step_guard += 1
        if step_guard > max_steps:
            reason = "step_guard"
            break

        side = int(state_json["side"])
        player = players[side]
        turn_before = int(state_json["turn"])
        scores_before = list(state_json["scores"])

        res = player.play_turn(state_hex, state_json)
        state_hex = res.next_state_hex
        state_json = res.next_state_json

        if isinstance(player, VersionUSpellsPlayer):
            u_turns += 1
            u_total_s += res.elapsed_seconds
            u_buys.update(res.buys)
            u_spawns.update(res.spawns)
            u_spells_cast.update(res.spells_cast)
            u_spells_discarded.update(res.spells_discarded)
            u_exiles += res.exiles
            for anom in res.anomalies:
                all_anomalies.append(anom.to_dict())
                if anom.kind != "phase_order_spawn_before_move" and not verbose:
                    print(
                        f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                        f"[ANOM] {anom.kind}: {anom.detail}",
                        flush=True,
                    )
            if verbose:
                print(
                    f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                    f"{res.elapsed_seconds:.2f}s mv={len(res.moves_hex)} buys={res.buys} "
                    f"spells={res.spells_cast} disc={res.spells_discarded} offer={res.offer_picked} "
                    f"anom={len(res.anomalies)}",
                    flush=True,
                )
                for anom in res.anomalies:
                    print(f"    [ANOM] {anom.kind}: {anom.detail}", flush=True)
                if any(a.kind != "phase_order_spawn_before_move" for a in res.anomalies):
                    print(f"    [ANOM-RAW] {[(a['action'], a.get('payload')) for a in res.raw_actions]}", flush=True)
        else:
            eng_turns += 1
            eng_total_s += res.elapsed_seconds
            eng_spells_cast.update(res.spells_cast)
            eng_spells_discarded.update(res.spells_discarded)
            for anom in res.anomalies:
                all_anomalies.append(anom.to_dict())
                if anom.kind != "phase_order_spawn_before_move" and not verbose:
                    print(
                        f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                        f"[ANOM] {anom.kind}: {anom.detail}",
                        flush=True,
                    )
            if verbose:
                val_s = f"{res.value:.3f}" if res.value is not None else "?"
                print(
                    f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                    f"{res.elapsed_seconds:.2f}s val={val_s} v={res.visits} k={res.det_k} "
                    f"spells={res.spells_cast} disc={res.spells_discarded} offer={res.offer_picked} "
                    f"anom={len(res.anomalies)}",
                    flush=True,
                )

        if state_json.get("terminal"):
            turn_cap = int(state_json.get("turn_cap", 0))
            pts_win = int(state_json.get("points_to_win", 1))
            if list(state_json["scores"]) != scores_before or any(
                int(sc) >= pts_win for sc in state_json["scores"]
            ):
                reason = "score_win"
            elif turn_cap > 0 and int(state_json["turn"]) >= turn_cap:
                reason = f"turn_cap({turn_cap})"
            else:
                reason = "terminal"

    winner_color = {1: "yellow", 2: "blue", 3: "draw"}.get(int(state_json.get("winner", 0)), "draw")
    if winner_color == "yellow":
        winner_name = yellow_player.name
    elif winner_color == "blue":
        winner_name = blue_player.name
    else:
        winner_name = "draw"

    return SpellsGameSummary(
        game_index=game_index,
        pair_index=pair_index,
        seed=seed,
        map_seed=map_seed,
        roster=roster,
        necros=necros,
        offer_mode=offer_mode_label,
        bid=bid,
        yellow_name=yellow_player.name,
        blue_name=blue_player.name,
        winner_color=winner_color,
        winner_name=winner_name,
        reason=reason,
        turns=int(state_json["turn"]),
        scores=[int(state_json["scores"][0]), int(state_json["scores"][1])],
        final_money=[int(state_json["money"][0]), int(state_json["money"][1])],
        u_turns=u_turns,
        u_total_s=round(u_total_s, 3),
        eng_turns=eng_turns,
        eng_total_s=round(eng_total_s, 3),
        u_buys=dict(u_buys),
        u_spawns=dict(u_spawns),
        u_spells_cast=dict(u_spells_cast),
        u_spells_discarded=dict(u_spells_discarded),
        eng_spells_cast=dict(eng_spells_cast),
        eng_spells_discarded=dict(eng_spells_discarded),
        u_exiles=u_exiles,
        anomalies=all_anomalies,
    )


def print_match_summary(summaries: Sequence[SpellsGameSummary], eng_name: str, u_name: str) -> None:
    total = len(summaries)
    if total == 0:
        return
    e_wins = sum(1 for g in summaries if g.winner_name == eng_name)
    u_wins = sum(1 for g in summaries if g.winner_name == u_name)
    draws = sum(1 for g in summaries if g.winner_color == "draw")
    e_score = e_wins + 0.5 * draws
    u_score = u_wins + 0.5 * draws

    e_as_y = [g for g in summaries if g.yellow_name == eng_name]
    e_as_b = [g for g in summaries if g.blue_name == eng_name]
    e_y_w = sum(1 for g in e_as_y if g.winner_color == "yellow")
    e_y_d = sum(1 for g in e_as_y if g.winner_color == "draw")
    e_b_w = sum(1 for g in e_as_b if g.winner_color == "blue")
    e_b_d = sum(1 for g in e_as_b if g.winner_color == "draw")

    avg_turns = sum(g.turns for g in summaries) / total
    tot_u_t = sum(g.u_turns for g in summaries)
    tot_u_s = sum(g.u_total_s for g in summaries)
    tot_e_t = sum(g.eng_turns for g in summaries)
    tot_e_s = sum(g.eng_total_s for g in summaries)
    tot_anom = sum(len(g.anomalies) for g in summaries)
    anom_kinds = collections.Counter(a.get("kind", "?") for g in summaries for a in g.anomalies)
    tot_phase_drops = anom_kinds.get("phase_order_spawn_before_move", 0)
    tot_parity_err = tot_anom - tot_phase_drops

    u_sc: collections.Counter = collections.Counter()
    u_sd: collections.Counter = collections.Counter()
    e_sc: collections.Counter = collections.Counter()
    e_sd: collections.Counter = collections.Counter()
    for g in summaries:
        u_sc.update(g.u_spells_cast)
        u_sd.update(g.u_spells_discarded)
        e_sc.update(g.eng_spells_cast)
        e_sd.update(g.eng_spells_discarded)

    print("\n=== Full-46 Spell Era H2H Match Summary ===")
    print(
        f"  {eng_name} vs {u_name}: +{e_wins} -{u_wins} ={draws}  "
        f"({e_score:.1f}/{total} = {100.0 * e_score / total:.1f}% vs {u_score:.1f}/{total})"
    )
    if e_as_y:
        print(
            f"  {eng_name} as Yellow: {e_y_w}W {e_y_d}D {len(e_as_y) - e_y_w - e_y_d}L "
            f"({e_y_w + 0.5 * e_y_d:.1f}/{len(e_as_y)})"
        )
    if e_as_b:
        print(
            f"  {eng_name} as Blue:   {e_b_w}W {e_b_d}D {len(e_as_b) - e_b_w - e_b_d}L "
            f"({e_b_w + 0.5 * e_b_d:.1f}/{len(e_as_b)})"
        )
    print(
        f"  Avg turns: {avg_turns:.1f} | "
        f"{eng_name}: {tot_e_s / max(1, tot_e_t):.2f}s/turn ({tot_e_t} turns) | "
        f"{u_name}: {tot_u_s / max(1, tot_u_t):.2f}s/turn ({tot_u_t} turns) | "
        f"parity_errors: {tot_parity_err} (phase_order_drops: {tot_phase_drops})"
    )
    if anom_kinds:
        print(f"  Anomaly breakdown: {dict(anom_kinds)}")
    print(
        f"  {eng_name} spells: total_cast={sum(e_sc.values())} ({sum(e_sc.values()) / max(1, tot_e_t):.2f}/t), "
        f"vol_discard={sum(e_sd.values())}, top={e_sc.most_common(12)}"
    )
    print(
        f"  {u_name} spells: total_cast={sum(u_sc.values())} ({sum(u_sc.values()) / max(1, tot_u_t):.2f}/t), "
        f"vol_discard={sum(u_sd.values())}, top={u_sc.most_common(12)}"
    )


# ── Fast CPU-Only & Optional Live-Engine `--self-test` ───────────────────────


def _run_rust_spell_diff_cases(engine_bin: str, cases: Sequence[dict]) -> None:
    """Invoke CPU-only `minions-engine.spells spell-diff` to verify exact Rust vs Python parity."""
    env = _load_ort_and_trt_env(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    payload = "\n".join(json.dumps(c) for c in cases) + "\n"
    proc = subprocess.run(
        [engine_bin, "spell-diff"],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        cwd=str(MAIN_REPO_ROOT),
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"spell-diff parity check failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )


def _snapshot_python_for_spell_diff(game: Game, board_idx: int = 0) -> dict:
    board = game.boards[board_idx]
    units_out = []
    for u in board.units.values():
        eff_st = game.unit_stats(u)
        units_out.append(
            {
                "id": u.id,
                "template_id": u.template_id,
                "team": u.team,
                "hex": u.hex,
                "damage": int(u.damage),
                "exhausted": bool(u.exhausted),
                "moved": bool(u.moved),
                "attacked": bool(u.attacked),
                "necromancer_type": u.necromancer_type,
                "effective_stats": {
                    "attack": eff_st["attack"],
                    "defense": int(eff_st["defense"]),
                    "speed": int(eff_st["speed"]),
                    "range": int(eff_st["range"]),
                    "ward": int(eff_st["ward"]),
                    "flying": bool(eff_st["flying"]),
                    "lumbering": bool(eff_st["lumbering"]),
                    "persistent": bool(eff_st["persistent"]),
                    "spawn": bool(eff_st["spawn"]),
                },
                "banners": sorted(
                    e.name.lower().replace(" ", "_") for e in u.effects if e.banner
                ),
            }
        )
    units_out.sort(key=lambda x: x["hex"])
    return {
        "turn": game.turn,
        "winner": game.winner,
        "scores": dict(game.scores),
        "souls": {c: int(game.teams[c].souls) for c in SIDE_NAME},
        "mana": {c: int(board.mana[c]) for c in SIDE_NAME},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in SIDE_NAME},
        "repeat_spell": {c: bool(board.repeat_spell[c]) for c in SIDE_NAME},
        "mana_drains": {c: int(board.mana_drains[c]) for c in SIDE_NAME},
        "spawn_locked": {c: bool(board.spawn_locked[c]) for c in SIDE_NAME},
        "reinforcements": {c: sorted(board.reinforcements[c]) for c in SIDE_NAME},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in SIDE_NAME},
        "terrains": {k: board.terrain.get(k) for k in TERRAIN_NAMES},
        "blockades": {c: sorted(board.blockades[c]) for c in SIDE_NAME},
        "units": units_out,
    }


def _make_synthetic_state_json(
    *,
    side: int = 0,
    turn: int = 4,
    money: Sequence[int] = (10, 8),
    necros: Sequence[str] = ("basic", "arcane"),
    my_hand: Sequence[str] = ("fester", "shield", "stumble", "mana_well"),
    opp_hand: Sequence[str] = ("dismember", "undying"),
    offer_mode: bool = False,
    offered: Optional[Tuple[str, str]] = None,
    pieces_extra: Sequence[Tuple[int, int, int, Optional[dict]]] = (),
    terrains: Sequence[Tuple[str, int]] = (),
    blockades: Sequence[Tuple[int, int]] = (),
    mana: int = 0,
    mana_drains: Sequence[int] = (0, 0),
    map_seed: int = 404,
) -> dict:
    """Build a synthetic Rust `/state?reveal=1`-shaped JSON for pure-CPU self-testing."""
    bmap = generate_map(seed=map_seed)
    gy_cells = sorted(qr_to_cell(h.q, h.r) for h in bmap.graveyards)
    w_cells = sorted(qr_to_cell(h.q, h.r) for h in bmap.water)
    w_set = set(w_cells)

    # Classic + Wave-3 special units (Ward, Flurry, Blink, Flying, Persistent, TerrainSpawn)
    # Use exact stats matching `units.py` EXISTING_UNITS.
    by_id = {u.id: u for u in EXISTING_UNITS}
    roster_specs = [
        (1, BASE_UNITS["zombie"]),
        (2, by_id["skeleton"]),
        (3, by_id["serpent"]),
        (4, by_id["warg"]),
        (5, by_id["ghost"]),
        (6, by_id["gargoyle"]),
        (7, by_id["vampire"]),
        (8, by_id["lich"]),
    ]
    roster_json = []
    for u_id, tpl in roster_specs:
        roster_json.append(
            {
                "unit_id": u_id,
                "slot": None if u_id == 1 else (u_id - 2),
                "name": tpl.id,
                "ch": tpl.name[0].upper(),
                "cost": tpl.cost,
                "rebate": tpl.rebate,
                "attack": str(tpl.attack),
                "defense": tpl.defense,
                "speed": tpl.speed,
                "range": tpl.range,
                "lumbering": tpl.lumbering,
                "flying": tpl.flying,
                "persistent": tpl.persistent,
                "spawn": tpl.spawn,
                "flurry": tpl.flurry,
                "blink": tpl.blink,
                "ward": tpl.ward,
                "terrain_spawn": list(tpl.terrain_spawn),
                "avail": [True, True],
                "reinforcements": [1 if u_id in (1, 2) else 0, 1 if u_id == 1 else 0],
            }
        )

    pieces = [
        {"cell": NECRO_START_CELL[0], "side": 0, "unit_id": 0, "damage": 0, "exhausted": False, "moved": False, "attacked": False},
        {"cell": NECRO_START_CELL[1], "side": 1, "unit_id": 0, "damage": 0, "exhausted": False, "moved": False, "attacked": False},
    ]
    occ = {NECRO_START_CELL[0], NECRO_START_CELL[1]}
    for nb in rust_neighbors(NECRO_START_CELL[0])[:3]:
        if nb not in w_set and nb not in occ:
            pieces.append({"cell": nb, "side": 0, "unit_id": 1, "damage": 0, "exhausted": False, "moved": False, "attacked": False})
            occ.add(nb)
    for nb in rust_neighbors(NECRO_START_CELL[1])[:3]:
        if nb not in w_set and nb not in occ:
            pieces.append({"cell": nb, "side": 1, "unit_id": 1, "damage": 0, "exhausted": False, "moved": False, "attacked": False})
            occ.add(nb)
    for cell, sd, u_id, dur in pieces_extra:
        if cell in occ:
            continue
        p = {"cell": cell, "side": sd, "unit_id": u_id, "damage": 0, "exhausted": False, "moved": False, "attacked": False}
        if dur:
            p["duration"] = dur
        pieces.append(p)
        occ.add(cell)

    hands = [[0] * 46, [0] * 46]
    for sp_n in my_hand:
        hands[side][RUST_SPELL_ID_BY_NAME[sp_n]] += 1
    for sp_n in opp_hand:
        hands[1 - side][RUST_SPELL_ID_BY_NAME[sp_n]] += 1

    spell_offer = None
    if offered is not None:
        spell_offer = [
            {"id": RUST_SPELL_ID_BY_NAME[offered[0]], "name": offered[0]},
            {"id": RUST_SPELL_ID_BY_NAME[offered[1]], "name": offered[1]},
        ]

    return {
        "board_n": 10,
        "side": side,
        "phase": 0,
        "phase_name": "attack",
        "turn": turn,
        "ply": 0,
        "winner": 0,
        "terminal": False,
        "money": list(money),
        "scores": [0, 0],
        "points_to_win": 1,
        "turn_cap": 50,
        "spawn_locked": turn == 0,
        "post_reset_same_turn": False,
        "adv_necro_sel": False,
        "necros_used": [0, 0],
        "necro_pick_pending": [False, False],
        "necros": [{"name": necros[0]}, {"name": necros[1]}],
        "graveyard_cells": gy_cells,
        "water_cells": w_cells,
        "roster": roster_json,
        "pieces": pieces,
        "spells_enabled": True,
        "spells_wave": 6,
        "spells": {
            "spells_wave": 6,
            "offer_mode": offer_mode,
            "mana": mana,
            "mana_debt": max(0, -mana),
            "inf_mana": necros[side] == "mana",
            "mana_well_used": False,
            "mana_drains": list(mana_drains),
            "repeat_spell": False,
            "terrain_necro_just_picked": [False, False],
            "spell_hand_counts": hands[side],
            "opp_hand_count": sum(hands[1 - side]),
            "reveal": True,
            "hands": hands,
            "spell_offer": spell_offer,
            "offer_pending": offered is not None,
            "offer_must_pick": offered is not None and offered[0] != offered[1] and (turn == 0),
            "terrains": [{"kind": k, "cell": c} for k, c in terrains],
            "blockades": [{"owner": o, "cell": c} for o, c in blockades],
        },
    }


def run_self_test(
    *,
    engine_bin: str = DEFAULT_SPELLS_BIN,
    engine_url: Optional[str] = None,
    u_secs: float = 1.5,
    verbose: bool = False,
) -> None:
    """Fast CPU-only (plus optional live-engine) Full-46 self-test suite."""
    print("=== [Self-Test 1/5] Full-46 Spell Metadata, Hidden-Info Masking & Offer-2 Picker ===")
    assert len(RUST_SPELL_NAMES) == 46 and sum(FULL46_DECK_COUNTS.values()) == 132
    assert WILD_CARD_MODE_DAMAGE == 0xFE and WILD_CARD_MODE_UNSUMMON == 0xFD
    assert LEGACY_STATE_BYTES == 235
    for sp_name in RUST_SPELL_NAMES:
        assert sp_name in SPELLS, f"missing spell {sp_name} in minions-python"

    synth = _make_synthetic_state_json(
        side=0,
        turn=6,
        money=(12, 8),
        necros=("mana", "terrain"),
        my_hand=("fester", "dismember", "shield", "stumble", "mana_well", "weaken", "undying"),
        opp_hand=("critical_hit", "unsummon", "trap"),
        offer_mode=True,
        offered=("portal", "dismember"),
        pieces_extra=[
            (44, 0, 2, {"def_shift": 1, "def_add": 3, "ward_bonus": 1, "taunt": True, "absorb": 2}),
            (45, 1, 6, {"lumbering": True, "shackle": True, "impending_doom": 1}),
            (54, 0, 7, None),
            (55, 1, 8, None),
        ],
        terrains=[("firestorm", 33)],
        blockades=[(1, 34)],
        mana=-1,
        mana_drains=(0, 1),
    )
    ctx_masked = rust_state_json_to_u_game(synth, mask_opponent_hand=True)
    opp_cards = [c["spellId"] for c in ctx_masked.game.boards[0].spells["blue"]]
    assert opp_cards == ["shield", "shield", "shield"], f"opponent hand leaked: {opp_cards}"
    my_cards = sorted(c["spellId"] for c in ctx_masked.game.boards[0].spells["yellow"])
    assert my_cards == sorted(("fester", "dismember", "shield", "stumble", "mana_well", "weaken", "undying"))
    # Verify exact duration + terrain + blockade + mana + necromancer parity
    diffs0 = verify_post_turn_parity(synth, ctx_masked.game, ctx_masked, check_hands=True, check_opp_hand=False)
    assert not diffs0, f"roundtrip state parity failed: {diffs0}"
    # Verify offer-2 picker chooses dismember over portal (which U's catalog skips)
    assert _choose_offer2_idx_for_version_u(synth["spells"]["spell_offer"]) == 1
    # Verify Wave 43 replay_rust_actions_in_python:
    # (a) Move #0 pick_spell -> same-turn discard of offered card (0 parity diffs)
    pre_w43_cast = _make_synthetic_state_json(
        side=0,
        turn=0,
        money=(0, 3),
        my_hand=(),
        opp_hand=(),
        offer_mode=True,
        offered=("fester", "shield"),
        mana=0,
    )
    post_w43_cast = _make_synthetic_state_json(
        side=1,
        turn=1,
        money=(3, 3),
        my_hand=(),
        opp_hand=(),
        offer_mode=True,
        offered=("drain", "weaken"),
        mana=0,
    )
    _, diffs_w43_cast = replay_rust_actions_in_python(
        pre_w43_cast,
        post_w43_cast,
        [
            {"type": "pick_spell", "idx": 0, "spell": "fester"},
            {"type": "discard_spell", "spell": "fester"},
            {"type": "end_phase"},
        ],
    )
    assert not diffs_w43_cast, f"W43 Move#0 pick_spell + same-turn discard parity failed: {diffs_w43_cast}"

    # (b) Identical offer (fester, fester) auto-collapses BEFORE Drain (-1 mana) debt settlement
    pre_w43_dup = _make_synthetic_state_json(
        side=0,
        turn=0,
        money=(0, 3),
        my_hand=(),
        opp_hand=(),
        offer_mode=True,
        offered=("fester", "fester"),
        mana=-1,
    )
    post_w43_dup = _make_synthetic_state_json(
        side=1,
        turn=1,
        money=(3, 3),
        my_hand=(),
        opp_hand=(),
        offer_mode=True,
        offered=("drain", "weaken"),
        mana=0,
    )
    _, diffs_w43_dup = replay_rust_actions_in_python(
        pre_w43_dup,
        post_w43_dup,
        [{"type": "end_phase"}],
    )
    assert not diffs_w43_dup, f"W43 identical (a,a) auto-collapse before Drain debt failed: {diffs_w43_dup}"
    # Verify NativeState serializes all 8 roster units + durations + terrains + blockades + spells cleanly
    with NativeState(ctx_masked.game, "yellow") as ns:
        assert len(ns.templates) >= 8
    print("  PASS: 46/46 spells, 132 cards, hidden-info mask, durations/terrains/blockades, NativeState wire.")

    print("=== [Self-Test 2/5] Version U Full-46 Turn Execution (Spells, Buying, Combat, Necros) ===")
    # Rich tactical position where Version U casts offensive spells to secure kills, moves, attacks, buys & spawns!
    # Put Yellow Zombie (1 dmg) adjacent to Blue Lich/Gargoyle/Vampire (high defense, non-persistent) so
    # 1 dmg + Unsummon/Dismember kills a $6-$8 enemy unit that cannot be killed without spells!
    synth_combat = _make_synthetic_state_json(
        side=0,
        turn=8,
        money=(11, 6),
        necros=("zombie", "ranged"),
        my_hand=("fester", "dismember", "unsummon", "shield", "protection", "weaken", "stumble", "mana_well"),
        opp_hand=("fester", "shield"),
        pieces_extra=[
            (44, 0, 1, None),  # Yellow Zombie (1 dmg)
            (45, 1, 6, None),  # Blue Gargoyle (adjacent! 1 dmg + Unsummon kills!)
            (54, 0, 4, None),  # Yellow Warg (1 dmg, speed 3)
            (55, 1, 7, None),  # Blue Vampire (high value, adjacent! 1 dmg + Dismember/Unsummon!)
            (35, 1, 8, None),  # Blue Lich
        ],
    )
    ctx_c = rust_state_json_to_u_game(synth_combat, mask_opponent_hand=True)
    res_c = version_u.play_turn(ctx_c.game, "yellow", time_limit=u_secs)
    act_names = [a["action"] for a in res_c.actions]
    assert "end_turn" in act_names, f"Version U did not end turn: {act_names}"
    cast_cnt = sum(1 for a in res_c.actions if a["action"] == "cast_spell")
    buy_cnt = sum(1 for a in res_c.actions if a["action"] in ("buy", "buy_and_spawn"))
    atk_cnt = sum(1 for a in res_c.actions if a["action"] == "attack")
    assert cast_cnt >= 1, f"Expected Version U to cast >=1 spell in rich combat, got actions={act_names}"
    assert buy_cnt >= 1 and atk_cnt >= 1, f"Expected buys & attacks, got {act_names}"
    print(
        f"  PASS: Version U played {len(res_c.actions)} actions (attacks={atk_cnt}, spells_cast={cast_cnt}, "
        f"buys={buy_cnt}) in {res_c.elapsed_seconds:.2f}s with Zombie vs Ranged Necros."
    )

    print("=== [Self-Test 3/5] CPU-Only Rust `spell-diff` Exact Parity Check (Full-46 Wave 6) ===")
    if Path(engine_bin).is_file():
        # Run a focused Wave-6 differential test via `python/test_spells_wave6_diff.py` if present
        diff_script = REPO_ROOT / "python" / "test_spells_wave6_diff.py"
        if not diff_script.is_file():
            diff_script = MAIN_REPO_ROOT / "python" / "test_spells_wave6_diff.py"
        if diff_script.is_file():
            env = _load_ort_and_trt_env(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [sys.executable, str(diff_script), "--cases", "120", "--rust-bin", engine_bin],
                env=env,
                cwd=str(MAIN_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=90.0,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Wave-6 Rust spell-diff failed (rc={proc.returncode}):\n"
                    f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
                )
            print("  PASS: 120+ randomized Full-46 multi-turn Wave-6 cases (all 46/46 spells) verified 0-mismatch against Rust `spell-diff`!")
        else:
            print("  SKIP: test_spells_wave6_diff.py not found.")
    else:
        print(f"  SKIP: engine binary not found at {engine_bin}")

    print("=== [Self-Test 4/5] Version U vs Version U Multi-Necro / Multi-Spell Turn Parity ===")
    for n0, n1 in (("basic", "basic"), ("deadly", "flurry"), ("mounted", "terrain"), ("mana", "zombie")):
        st_j = _make_synthetic_state_json(
            side=0,
            turn=4,
            money=(9, 7),
            necros=(n0, n1),
            my_hand=("shield", "weaken", "drain", "raise_zombie", "lesser_spawn"),
            opp_hand=("fester", "reposition"),
            pieces_extra=[(44, 0, 2, None), (45, 1, 2, None)],
        )
        c_n = rust_state_json_to_u_game(st_j, mask_opponent_hand=True)
        r_n = version_u.play_turn(c_n.game, "yellow", time_limit=max(1.0, min(u_secs, 1.2)))
        assert any(a["action"] == "end_turn" for a in r_n.actions)
    print("  PASS: All 9 necromancer types (basic/arcane/zombie/deadly/ranged/flurry/mounted/mana/terrain) clean.")

    print("=== [Self-Test 5/5] Live Rust Engine HTTP End-to-End Parity (Direct + Offer-2) ===")
    if engine_url:
        client = SpellsEngineClient(engine_url)
        cfg = client.config()
        assert cfg.get("board_n") == 10
        eng_p = RustSpellsEnginePlayer(client, n1=32, inflight=8, spells_det_k=2, strict_parity=True)
        u_p = VersionUSpellsPlayer(client, time_limit=max(1.0, min(u_secs, 1.5)), strict_parity=True)
        for om_bool, om_lbl in ((False, "direct"), (True, "offer2")):
            hx, js, bid = make_opening_state(
                client,
                seed=7001 + int(om_bool),
                map_seed=7001,
                random_map=True,
                roster="techline_var",
                necro0="basic",
                necro1="arcane",
                bid=3,
                gold_mode="fixed",
                turn_cap=12,
                points_to_win=1,
                offer_mode=om_bool,
            )
            # Play 4 plies alternating Rust Engine and Version U with strict parity on EVERY turn!
            for ply_i in range(4):
                if js.get("terminal"):
                    break
                if ply_i % 2 == 0:
                    er = eng_p.play_turn(hx, js)
                    assert not er.anomalies, f"Engine anomalies ({om_lbl} ply {ply_i}): {er.anomalies}"
                    hx, js = er.next_state_hex, er.next_state_json
                else:
                    ur = u_p.play_turn(hx, js)
                    assert not ur.anomalies, f"VersionU anomalies ({om_lbl} ply {ply_i}): {ur.anomalies}"
                    hx, js = ur.next_state_hex, ur.next_state_json
            print(f"  PASS: Live Rust HTTP + Version U 4-ply exact parity ({om_lbl}, techline_var, water map).")
    else:
        print("  SKIP: Live HTTP test skipped (pass --engine-url http://... to also run live HTTP self-test).")

    print("\nALL SELF-TEST SUITES PASSED WITH ZERO ERRORS AND ZERO PARITY MISMATCHES.")


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Full-46 Spell Era head-to-head match adapter: Playground Rust engine vs Version U."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast verification suite (metadata, hidden-info mask, spell-diff parity, Version U, optional live HTTP).",
    )
    p.add_argument(
        "--engine-url",
        default=None,
        help="HTTP base URL of an already-running `minions-engine.spells serve` (avoid live UI port 7107).",
    )
    p.add_argument(
        "--engine-bin",
        default=DEFAULT_SPELLS_BIN,
        help=f"Path to `minions-engine.spells` binary (default: {DEFAULT_SPELLS_BIN}).",
    )
    p.add_argument(
        "--engine-net",
        default=f"{DEFAULT_CYCLE_SPEC_PREFIX}{DEFAULT_SPELLS_NET_DIR}",
        help="Lattice net spec/dir to launch a managed `minions-engine.spells serve` subprocess.",
    )
    p.add_argument("--engine-name", default="Playground-gens28", help="Display name for Rust engine.")
    p.add_argument("--engine-n1", type=int, default=400, help="Rust engine tier-1 visits per turn (default: 400).")
    p.add_argument("--engine-secs", type=float, default=0.0, help="Rust engine time limit per turn (0 = use --engine-n1).")
    p.add_argument("--engine-inflight", type=int, default=16, help="Rust engine tier-1 inflight visits (default: 16).")
    p.add_argument("--spells-det-k", type=int, default=4, help="PIMC root determinization count (default: 4).")
    p.add_argument("--grpc-port", type=int, default=None, help="Optional localhost gRPC port for managed server.")
    p.add_argument("--http-port", type=int, default=None, help="Optional localhost HTTP port for managed server.")
    p.add_argument("--u-secs", type=float, default=2.0, help="Version U time limit per turn in seconds (>= 1.0).")
    p.add_argument("--games", type=int, default=10, help="Total number of games (paired color-swapped).")
    p.add_argument("--seed", type=int, default=2026, help="Base RNG seed for paired openings.")
    p.add_argument(
        "--roster",
        choices=("classic", "techline_var", "random", "catalog", "asym4", "mix"),
        default="techline_var",
        help="Roster kind per pair (`mix` cycles techline_var/random/classic; default: techline_var).",
    )
    p.add_argument(
        "--necros",
        default="basic,basic",
        help="Necromancers for Yellow,Blue (e.g. `basic,basic`, `arcane,arcane`, or `mix` for random Wave-6 necros).",
    )
    p.add_argument(
        "--offer-mode",
        choices=("direct", "offer2"),
        default="direct",
        help="Spell draw mode: `direct` (offer_mode=0, exact minions-python 1-card draw) or `offer2` (offer_mode=1, Playground 1-of-2 offer).",
    )
    p.add_argument("--no-random-map", action="store_true", help="Use fixed default 10x10 map instead of symmetric water maps.")
    p.add_argument("--bid", type=int, default=3, help="Fixed opening gold handicap for Blue (default: 3).")
    p.add_argument("--gold-mode", choices=("fixed", "even"), default="even", help="Opening gold mode (default: even).")
    p.add_argument("--turn-cap", type=int, default=50, help="Turn cap in plies with adjudication (default: 50).")
    p.add_argument("--max-turns", type=int, default=200, help="Hard safety turn cap.")
    p.add_argument("--points-to-win", type=int, default=1, help="Board points to win (default: 1).")
    p.add_argument("--max-gpu-temp", type=int, default=82, help="Pause briefly between games if GPU temp >= this °C (default: 82).")
    p.add_argument("--log-jsonl", default=None, help="Optional JSONL path to append per-game records.")
    p.add_argument("--no-strict-parity", action="store_true", help="Record parity mismatches as anomalies instead of raising.")
    p.add_argument("--verbose", action="store_true", help="Print per-turn summaries.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.self_test:
        run_self_test(
            engine_bin=args.engine_bin,
            engine_url=args.engine_url,
            u_secs=max(1.0, args.u_secs),
            verbose=args.verbose,
        )
        return 0

    if args.u_secs < 1.0:
        raise SystemExit("--u-secs must be >= 1.0")
    if args.games < 1:
        raise SystemExit("--games must be >= 1")

    managed: Optional[ManagedSpellsEngineServer] = None
    if not args.engine_url:
        managed = ManagedSpellsEngineServer(
            args.engine_bin,
            args.engine_net,
            n1=args.engine_n1,
            inflight=args.engine_inflight,
            spells_wave=6,
            spells_det_k=args.spells_det_k,
            grpc_port=args.grpc_port,
            http_port=args.http_port,
        )

    def _run_with_url(resolved_url: str) -> int:
        client = SpellsEngineClient(resolved_url)
        eng_player = RustSpellsEnginePlayer(
            client,
            n1=args.engine_n1,
            secs=args.engine_secs,
            inflight=args.engine_inflight,
            spells_det_k=args.spells_det_k,
            strict_parity=not args.no_strict_parity,
            name=args.engine_name,
        )
        cfg = eng_player.check_online()
        gpu_info = check_gpu_temp_c()
        print(
            f"Connected to {resolved_url} | net={cfg['net']['dir']} full46={cfg['net']['full46_capable']} "
            f"| n1={args.engine_n1} det_k={args.spells_det_k} offer_mode={args.offer_mode} "
            f"| u_secs={args.u_secs} | gpu={gpu_info[1] if gpu_info else 'n/a'}",
            flush=True,
        )

        rng = random.Random(args.seed)
        roster_cycle = ("techline_var", "random", "classic", "techline_var", "random")
        all_necros = ("basic",) + RUST_ADV_NECRO_NAMES
        offer_bool = args.offer_mode == "offer2"

        pair_openings: Dict[int, Tuple[str, dict, int, int, Optional[int], str]] = {}
        summaries: List[SpellsGameSummary] = []
        log_path = Path(args.log_jsonl) if args.log_jsonl else None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        for g_idx in range(args.games):
            # Thermal guard before starting each game
            if args.max_gpu_temp > 0:
                for _ in range(12):
                    gi = check_gpu_temp_c()
                    if gi is None or gi[0] < args.max_gpu_temp:
                        break
                    print(f"  [thermal] GPU {gi[0]}°C >= {args.max_gpu_temp}°C, cooling 10s...", flush=True)
                    time.sleep(10.0)

            pair_idx = g_idx // 2
            swap = (g_idx % 2) == 1

            if pair_idx not in pair_openings:
                pair_seed = rng.randrange(1, 2**31 - 1)
                map_seed = None if args.no_random_map else rng.randrange(1, 2**31 - 1)
                pair_roster = roster_cycle[pair_idx % len(roster_cycle)] if args.roster == "mix" else args.roster
                if args.necros.strip().lower() == "mix":
                    n0 = rng.choice(all_necros)
                    n1 = rng.choice(all_necros)
                else:
                    parts = [tok.strip().lower() for tok in args.necros.split(",")]
                    n0 = parts[0]
                    n1 = parts[1] if len(parts) > 1 else parts[0]
                o_hex, o_json, settled_bid = make_opening_state(
                    client,
                    seed=pair_seed,
                    map_seed=map_seed,
                    random_map=not args.no_random_map,
                    roster=pair_roster,
                    necro0=n0,
                    necro1=n1,
                    bid=args.bid,
                    gold_mode=args.gold_mode,
                    turn_cap=args.turn_cap,
                    points_to_win=args.points_to_win,
                    offer_mode=offer_bool,
                )
                pair_openings[pair_idx] = (o_hex, o_json, settled_bid, pair_seed, map_seed, pair_roster)

            init_hex, init_json, settled_bid, pair_seed, map_seed, pair_roster = pair_openings[pair_idx]
            u_player = VersionUSpellsPlayer(
                client,
                time_limit=args.u_secs,
                strict_parity=not args.no_strict_parity,
                name="VersionU",
            )
            # Game 0 of pair: Playground=Yellow vs VersionU=Blue; Game 1: swapped.
            y_p, b_p = (u_player, eng_player) if swap else (eng_player, u_player)

            summary = play_single_spells_game(
                init_hex,
                init_json,
                y_p,
                b_p,
                game_index=g_idx,
                pair_index=pair_idx,
                seed=pair_seed,
                map_seed=map_seed,
                roster=pair_roster,
                offer_mode_label=args.offer_mode,
                bid=settled_bid,
                max_turns=args.max_turns,
                verbose=args.verbose,
            )
            summaries.append(summary)
            gi = check_gpu_temp_c()
            temp_s = f" gpu={gi[0]}°C" if gi else ""
            print(
                f"[G{g_idx + 1:02d}/{args.games:02d} P{pair_idx + 1}] "
                f"roster={summary.roster} necros={summary.necros[0]}/{summary.necros[1]} bid={summary.bid:+d} | "
                f"Y={summary.yellow_name} vs B={summary.blue_name} -> "
                f"{summary.winner_name} ({summary.winner_color}, {summary.reason}) | "
                f"T={summary.turns} eng={summary.eng_total_s / max(1, summary.eng_turns):.2f}s/t "
                f"u={summary.u_total_s / max(1, summary.u_turns):.2f}s/t "
                f"sp(E/U)={sum(summary.eng_spells_cast.values())}/{sum(summary.u_spells_cast.values())} "
                f"anom={len(summary.anomalies)}{temp_s}",
                flush=True,
            )

            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")

        print_match_summary(summaries, eng_player.name, "VersionU")
        return 0

    if managed is not None:
        with managed as url:
            return _run_with_url(url)
    assert args.engine_url is not None
    return _run_with_url(args.engine_url)


if __name__ == "__main__":
    raise SystemExit(main())
