#!/usr/bin/env python3
"""Head-to-head match adapter: minions-python Version U vs Playground board10 Rust engine.

Plays exact 10x10 Playground rules (`minions.playground.rules.PlaygroundState`)
between `minions.ai.version_u.play_turn` (configured spell-less with our exact
6-unit Playground roster + 7-HP Basic Necromancer + pre-teched sentinel techline)
and our Rust `minions-engine` (via `serve` HTTP `/plan` or managed subprocess),
with paired color-swapped matches, exact post-turn state parity checks, and
JSONL logging.

Usage examples:
  # CPU-only self-test (safe while GPU training is running):
  python3 scripts/minions/board10/vs_version_u.py --self-test

  # CPU-only 2-game Version U vs Version U sanity match:
  python3 scripts/minions/board10/vs_version_u.py --opponent version-u --games 2 --u-secs 1.5 --turn-cap 30

  # Head-to-head against an already-running `serve_ui.sh` / `minions-engine serve`:
  python3 scripts/minions/board10/vs_version_u.py \\
      --engine-url http://127.0.0.1:7107 --games 10 --engine-n1 800 --u-secs 2.0 \\
      --turn-cap 50 --points-to-win 1 --log-jsonl data/runs/vs_version_u.jsonl

  # Head-to-head launching a managed `minions-engine serve` subprocess:
  python3 scripts/minions/board10/vs_version_u.py \\
      --engine-bin data/models/minions/board10/bin/minions-engine.cycle \\
      --engine-net "pw=12/0.5:...:data/models/minions/board10/nets/gen42" \\
      --games 10 --engine-n1 800 --u-secs 2.0 --turn-cap 50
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
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# Ensure `minions-python` is importable regardless of working directory.
REPO_ROOT = Path(__file__).resolve().parents[3]
MINIONS_PY_ROOT = REPO_ROOT / "minions-python"
if str(MINIONS_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIONS_PY_ROOT))

from minions.ai import heuristic_u, version_u
from minions.ai.native_r import NativeState
from minions.playground.bridge import (
    PlaygroundEngineClient,
    action_dict_to_move_bytes,
)
from minions.playground.rules import (
    ATTACKED,
    BUYABLE_INDICES,
    EXHAUSTED,
    MOVED,
    NECRO_START,
    NEIGHBORS,
    PHASE_ATTACK,
    PHASE_SPAWN,
    PLAYGROUND_TEMPLATES,
    SIDE_INDEX,
    SIDE_NAME,
    START_MONEY_SECOND,
    UNIT_BY_ID,
    PlaygroundState,
    cell_name,
    cell_side,
    cell_to_hex_key,
    cell_to_qr,
    cell_unit,
    damage_of,
    encode_cell,
    encode_move_attack,
    encode_move_buy,
    encode_move_cycle,
    encode_move_end_phase,
    encode_move_exile,
    encode_move_move,
    encode_move_resign,
    encode_move_spawn,
    format_move,
    hex_dist_pg,
    infer_map_symmetry,
    qr_to_cell,
    states_equal_ignoring_ply,
)
from minions.rules.constants import OPPONENT, Phase, Terrain
from minions.rules.coords import Hex
from minions.rules.game import (
    GAME_MODE_TECHLINE,
    BoardState,
    Game,
    RuleError,
    TeamState,
)
from minions.rules.maps import BoardMap, generate_map
from minions.rules.units import UnitInstance

# Default sentinel techline ordering for the 4 non-Zombie Playground units.
# Note: in unmodified `strategy_n` when the legacy empirical counter graph is
# unavailable, ties among equal-scoring techline units break by highest index
# in `techline["order"]`. Placing `skeleton` ($4) last and `ghost` ($3) second
# gives Version U strong $4 Skeleton / $3 Ghost buys while preserving Zombie
# floor purchases when spawners <= 3. Configurable via `--u-techline-order`.
DEFAULT_TECHLINE_ORDER: Tuple[str, ...] = ("warg", "ghost", "serpent", "skeleton")
VALID_TECH_IDS: Set[str] = {"skeleton", "serpent", "warg", "ghost"}


# ── Version U Game Wrapper ───────────────────────────────────────────────────


@dataclass
class PlaygroundUGame(Game):
    """`Game` subclass carrying exact Playground `points_to_win` on a 1-board match."""

    points_to_win_override: Optional[int] = None

    @property
    def board_points_to_win(self) -> int:
        if self.points_to_win_override is not None:
            return int(self.points_to_win_override)
        return super().board_points_to_win


def parse_techline_order(raw: str) -> Tuple[str, ...]:
    items = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if set(items) != VALID_TECH_IDS or len(items) != len(VALID_TECH_IDS):
        raise ValueError(
            f"--u-techline-order must be a permutation of {sorted(VALID_TECH_IDS)}, got {raw!r}"
        )
    return tuple(items)


def playground_state_to_u_game(
    state: PlaygroundState,
    *,
    techline_order: Sequence[str] = DEFAULT_TECHLINE_ORDER,
) -> Tuple[PlaygroundUGame, Dict[str, int]]:
    """Wrap a 10x10 `PlaygroundState` into an exact spell-less Version U `Game`.

    Returns `(u_game, initial_unit_cells)` where `initial_unit_cells[uid]` is the
    Playground cell index (`0..99`) of each unit on the board at turn start.
    """
    if state.n != 10:
        raise ValueError(f"Version U adapter requires 10x10 board, got {state.n}x{state.n}")
    if state.is_terminal():
        raise ValueError("cannot wrap terminal PlaygroundState for Version U")

    n = state.n
    active_color = SIDE_NAME[state.side]
    opp_color = OPPONENT[active_color]

    gy_hexes = {Hex(*cell_to_qr(c, n)) for c in state.graveyard_cells()}
    water_hexes = {Hex(*cell_to_qr(c, n)) for c in state.water_cells()}
    y_center = Hex(*cell_to_qr(NECRO_START[n][0], n))
    b_center = Hex(*cell_to_qr(NECRO_START[n][1], n))
    y_spawns = [y_center] + [Hex(*cell_to_qr(c, n)) for c in NEIGHBORS[n][NECRO_START[n][0]]]
    b_spawns = [b_center] + [Hex(*cell_to_qr(c, n)) for c in NEIGHBORS[n][NECRO_START[n][1]]]

    board_map = BoardMap(
        water=water_hexes,
        graveyards=gy_hexes,
        spawn_tiles={"yellow": y_spawns, "blue": b_spawns},
        spawn_centers={"yellow": y_center, "blue": b_center},
        symmetry=infer_map_symmetry(n, int(state.graveyards), int(state.water)),
        terrain={t.value: None for t in Terrain},
    )

    board = BoardState(index=0, map=board_map)
    initial_unit_cells: Dict[str, int] = {}

    for cell_i, c in enumerate(state.cells):
        if c == 0:
            continue
        sd = SIDE_NAME[cell_side(c)]
        u_idx = cell_unit(c)
        tpl = PLAYGROUND_TEMPLATES[u_idx]
        uid = f"pg_{sd[0]}_{tpl.id}_{cell_i}"
        p = state.pstate[cell_i]
        board.units[uid] = UnitInstance(
            id=uid,
            template_id=tpl.id,
            team=sd,
            hex=cell_to_hex_key(cell_i, n),
            damage=damage_of(p),
            exhausted=bool(p & EXHAUSTED),
            moved=bool(p & MOVED),
            attacked=bool(p & ATTACKED),
            necromancer_type="basic" if u_idx == 0 else None,
        )
        initial_unit_cells[uid] = cell_i

    for si, sd in enumerate(SIDE_NAME):
        reinf: List[str] = []
        for slot, count in enumerate(state.reinforcements[si]):
            tpl_id = PLAYGROUND_TEMPLATES[BUYABLE_INDICES[slot]].id
            reinf.extend([tpl_id] * int(count))
        board.reinforcements[sd] = reinf

    board.spells = {"yellow": [], "blue": []}
    board.spawn_locked = {"yellow": False, "blue": False}
    board.spawn_locked[active_color] = bool(state.spawn_locked)
    board.necromancer_selection_pending = {"yellow": False, "blue": False}

    # Exact Playground unit templates for {skeleton, serpent, warg, ghost}.
    # `zombie` matches BASE_UNITS['zombie'] identically; `necromancer` gets
    # defense=7, attack='*' via advanced_necromancers=True + necromancer_type='basic'.
    catalog = {tpl.id: tpl for tpl in PLAYGROUND_TEMPLATES[2:]}
    order_list = list(techline_order)

    teams: Dict[str, TeamState] = {}
    for si, sd in enumerate(SIDE_NAME):
        turns_started = state.turn // 2 + 1 if si == 0 else (state.turn + 1) // 2
        ts = TeamState(
            sd,
            souls=int(state.money[si]),
            deck=[],
            turns_started=turns_started,
        )
        ts.researched = dict(catalog)
        teams[sd] = ts

    # Sentinel completed techline:
    # - `active_color` has all 4 Playground units in `teched` and 2 credits each,
    #   with `freeCredit=False`, `paidCredits=0`, `availableTurn={}`, so
    #   `_sync_techline_research` never clobbers `unit_catalog` and
    #   `economy_v070` has nothing to research.
    # - `opp_color` keeps all 4 templates in `teams[opp_color].researched` (for
    #   `native_r` & template lookups) while `techline['teched'][opp_color]=[]`,
    #   preventing `strategy_n._run_techline_research` from triggering a spurious
    #   50% "save-for-counter" funding cap on multi-point non-game-point turns
    #   when no empirical counter graph is active.
    techline: Dict[str, object] = {
        "piles": [order_list[:2], order_list[2:]],
        "order": list(order_list),
        "credits": {
            "yellow": {k: 2 for k in order_list},
            "blue": {k: 2 for k in order_list},
        },
        "freeCredit": {"yellow": False, "blue": False},
        "paidCredits": {"yellow": 0, "blue": 0},
        "teched": {
            active_color: list(order_list),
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

    u_game = PlaygroundUGame(
        code="PGADPT",
        board_count=1,
        boards=[board],
        teams=teams,
        mode=GAME_MODE_TECHLINE,
        turn=active_color,
        phase=Phase.SPAWN.value,
        scores={"yellow": int(state.scores[0]), "blue": int(state.scores[1])},
        winner=None,
        turn_number=int(state.turn) + 1,
        unit_catalog=dict(catalog),
        advanced_necromancers=True,
        techline=techline,
        points_to_win_override=int(state.points_to_win),
    )
    return u_game, initial_unit_cells


# ── Action Translation (Version U -> PlaygroundState) ────────────────────────


@dataclass
class TranslationAnomaly:
    turn: int
    side: str
    kind: str
    detail: str

    def to_dict(self) -> dict:
        return {
            "turn": self.turn,
            "side": self.side,
            "kind": self.kind,
            "detail": self.detail,
        }


@dataclass
class VersionUTurnResult:
    next_state: PlaygroundState
    pg_moves: List[bytes]
    raw_actions: List[dict]
    anomalies: List[TranslationAnomaly]
    elapsed_seconds: float
    buys: List[str] = field(default_factory=list)
    spawns: List[str] = field(default_factory=list)
    exiles: int = 0
    post_reset_stopped: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _SpawnRecord:
    tpl_idx: int
    tpl_id: str
    cell: int
    uid: Optional[str]
    exiled_later: bool = False


def _apply_move_block_with_cycles(
    state: PlaygroundState,
    move_pairs: Sequence[Tuple[str, int, int]],
    unit_cells: Dict[str, int],
    pg_moves: List[bytes],
    anomalies: List[TranslationAnomaly],
    turn_idx: int,
    side_name: str,
) -> PlaygroundState:
    """Apply a contiguous block of `move` ops using Playground `move` and `cycle`.

    Handles multi-step moves of the same unit (collapsing `A->B, B->C` into `A->C`),
    chained moves into vacated cells, and permutation cycles (`encode_move_cycle`).
    """
    # Compute net start -> end cell per unit in this block.
    start_of: Dict[str, int] = {}
    end_of: Dict[str, int] = {}
    order: List[str] = []
    for uid, frm, to in move_pairs:
        if uid not in start_of:
            start_of[uid] = frm
            order.append(uid)
        end_of[uid] = to

    # Drop no-op round-trips (unit returned to its starting cell).
    active: Dict[int, Tuple[str, int]] = {}
    for uid in order:
        s = start_of[uid]
        e = end_of[uid]
        if s != e:
            active[s] = (uid, e)

    if not active:
        return state

    cur = state
    # Greedily execute any move whose destination is currently empty.
    while active:
        progressed = False
        for frm in list(active.keys()):
            uid, to = active[frm]
            if cur.cells[to] == 0:
                mv = encode_move_move(frm, to)
                if cur.is_legal(mv):
                    cur = cur.apply(mv)
                    pg_moves.append(mv)
                    unit_cells[uid] = to
                    del active[frm]
                    progressed = True
        if progressed:
            continue

        # No destination is empty: look for directed cycles among remaining moves.
        cycle_applied = False
        visited_global: Set[int] = set()
        for start_cell in list(active.keys()):
            if start_cell in visited_global or start_cell not in active:
                continue
            chain: List[int] = []
            idx_map: Dict[int, int] = {}
            node = start_cell
            while node in active and node not in idx_map:
                idx_map[node] = len(chain)
                chain.append(node)
                _, node = active[node]
            visited_global.update(chain)
            if node in idx_map:
                cyc = chain[idx_map[node] :]
                mv = encode_move_cycle(cyc)
                if cur.is_legal(mv):
                    cur = cur.apply(mv)
                    pg_moves.append(mv)
                    for c_pos, c_frm in enumerate(cyc):
                        uid, c_to = active.pop(c_frm)
                        unit_cells[uid] = c_to
                    cycle_applied = True
                    break
        if cycle_applied:
            continue

        # Fallback: remaining moves could not be decomposed cleanly (e.g. unit
        # already MOVED in an earlier block or blocked). Log and abort block.
        for frm, (uid, to) in list(active.items()):
            anomalies.append(
                TranslationAnomaly(
                    turn=turn_idx,
                    side=side_name,
                    kind="unresolvable_move",
                    detail=f"could not apply move {uid} {cell_name(frm, cur.n)}->{cell_name(to, cur.n)}",
                )
            )
            del active[frm]
        break

    return cur


def _extract_spawned_uid(payload: Mapping[str, object]) -> Optional[str]:
    for key in ("_spawnedUnitId", "_unitId", "unitId"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _reconcile_multi_step_moves(
    attack_ops: List[Tuple[str, dict]],
    initial_cells: Mapping[str, int],
) -> List[Tuple[str, dict]]:
    """Collapse split multi-step moves of the same unit across intervening attacks.

    In `minions-python`, a speed >= 2 unit may move `A->B`, wait for an ally to
    attack/kill an enemy, and then finish `B->C` using `movement_remaining`.
    If nothing interacts with `A` or `B` in between, deferring the first step
    and merging into a single `A->C` makes it 100% legal in Playground's
    single-move-per-unit rule.
    """
    move_indices_by_uid: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, (kind, info) in enumerate(attack_ops):
        if kind == "move":
            move_indices_by_uid[info["uid"]].append(idx)

    multi_uids = {uid for uid, idxs in move_indices_by_uid.items() if len(idxs) > 1}
    if not multi_uids:
        return attack_ops

    # Try deferring earlier move steps of each multi-step unit to its last move
    # when no intervening action uses that unit as attacker or occupies its start cell.
    drop_indices: Set[int] = set()
    overrides: Dict[int, dict] = {}
    for uid in multi_uids:
        idxs = move_indices_by_uid[uid]
        first_idx, last_idx = idxs[0], idxs[-1]
        first_from = attack_ops[first_idx][1]["frm"]
        last_to = attack_ops[last_idx][1]["to"]
        intervening = attack_ops[first_idx + 1 : last_idx]
        # Safe to merge at `last_idx` if `uid` never attacks/exiles in between
        # and no other unit moves onto `first_from` in between.
        safe_defer = True
        for ikind, iinfo in intervening:
            if ikind == "attack" and iinfo["attacker_uid"] == uid:
                safe_defer = False
                break
            if ikind == "exile" and iinfo["uid"] == uid:
                safe_defer = False
                break
            if ikind == "move" and iinfo["uid"] != uid and iinfo["to"] == first_from:
                safe_defer = False
                break
        if safe_defer:
            for k in idxs[:-1]:
                drop_indices.add(k)
            merged = dict(attack_ops[last_idx][1])
            merged["frm"] = first_from
            merged["to"] = last_to
            overrides[last_idx] = merged

    if not drop_indices:
        return attack_ops

    rebuilt: List[Tuple[str, dict]] = []
    for idx, (kind, info) in enumerate(attack_ops):
        if idx in drop_indices:
            continue
        rebuilt.append((kind, overrides.get(idx, info)))
    return rebuilt


def translate_u_actions_to_playground(
    state: PlaygroundState,
    initial_unit_cells: Mapping[str, int],
    raw_actions: Sequence[Mapping[str, object]],
) -> Tuple[PlaygroundState, List[bytes], List[TranslationAnomaly], List[str], List[str], int, bool]:
    """Translate Version U's action queue into canonical 2-phase Playground moves.

    Returns:
      `(next_state, pg_moves, anomalies, buys, spawns, exile_count, post_reset_stopped)`
    """
    n = state.n
    turn_idx = state.turn
    side_name = SIDE_NAME[state.side]
    anomalies: List[TranslationAnomaly] = []

    # Shadow tracker of Version U's unit positions, templates, and damage as its raw queue executes.
    shadow_pos: Dict[str, int] = dict(initial_unit_cells)
    shadow_tpl: Dict[str, int] = {
        uid: cell_unit(state.cells[cell_i]) for uid, cell_i in initial_unit_cells.items()
    }
    shadow_dmg: Dict[str, int] = {
        uid: damage_of(state.pstate[cell_i]) for uid, cell_i in initial_unit_cells.items()
    }
    spawned_by_uid: Dict[str, _SpawnRecord] = {}
    spawn_records: List[_SpawnRecord] = []
    buy_ops: List[Tuple[int, str]] = []
    attack_ops: List[Tuple[str, dict]] = []
    resign_requested = False

    for rec in raw_actions:
        act = str(rec.get("action") or "")
        payload = rec.get("payload") or {}
        if not isinstance(payload, Mapping):
            payload = {}

        if act in ("end_turn", "set_phase"):
            continue

        if act == "buy":
            tpl_id = str(payload.get("templateId") or "")
            if tpl_id not in UNIT_BY_ID or UNIT_BY_ID[tpl_id] == 0:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "unknown_buy", f"templateId={tpl_id!r}")
                )
                continue
            buy_ops.append((UNIT_BY_ID[tpl_id], tpl_id))
            continue

        if act == "buy_and_spawn":
            tpl_id = str(payload.get("templateId") or "")
            if tpl_id not in UNIT_BY_ID or UNIT_BY_ID[tpl_id] == 0:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx, side_name, "unknown_buy_and_spawn", f"templateId={tpl_id!r}"
                    )
                )
                continue
            u_idx = UNIT_BY_ID[tpl_id]
            buy_ops.append((u_idx, tpl_id))
            at_cell = qr_to_cell(int(payload["q"]), int(payload["r"]), n)
            new_uid = _extract_spawned_uid(payload)
            srec = _SpawnRecord(tpl_idx=u_idx, tpl_id=tpl_id, cell=at_cell, uid=new_uid)
            spawn_records.append(srec)
            if new_uid:
                spawned_by_uid[new_uid] = srec
                shadow_pos[new_uid] = at_cell
            continue

        if act == "spawn":
            tpl_id = str(payload.get("templateId") or "")
            if tpl_id not in UNIT_BY_ID or UNIT_BY_ID[tpl_id] == 0:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "unknown_spawn", f"templateId={tpl_id!r}")
                )
                continue
            u_idx = UNIT_BY_ID[tpl_id]
            at_cell = qr_to_cell(int(payload["q"]), int(payload["r"]), n)
            new_uid = _extract_spawned_uid(payload)
            srec = _SpawnRecord(tpl_idx=u_idx, tpl_id=tpl_id, cell=at_cell, uid=new_uid)
            spawn_records.append(srec)
            if new_uid:
                spawned_by_uid[new_uid] = srec
                shadow_pos[new_uid] = at_cell
            continue

        if act == "move":
            uid = str(payload.get("unitId") or "")
            to_cell = qr_to_cell(int(payload["q"]), int(payload["r"]), n)
            if uid not in shadow_pos:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "unknown_move_unit",
                        f"unitId={uid!r} -> {cell_name(to_cell, n)}",
                    )
                )
                continue
            frm_cell = shadow_pos[uid]
            shadow_pos[uid] = to_cell
            attack_ops.append(("move", {"uid": uid, "frm": frm_cell, "to": to_cell}))
            continue

        if act == "attack":
            att_uid = str(payload.get("attackerId") or "")
            tgt_uid = str(payload.get("targetId") or "")
            if att_uid not in shadow_pos or tgt_uid not in shadow_pos:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "unknown_attack_unit",
                        f"attacker={att_uid!r} target={tgt_uid!r}",
                    )
                )
                continue
            attack_ops.append(
                (
                    "attack",
                    {
                        "attacker_uid": att_uid,
                        "target_uid": tgt_uid,
                        "frm": shadow_pos[att_uid],
                        "to": shadow_pos[tgt_uid],
                    },
                )
            )
            # Track shadow combat damage to detect immediate board reset on Necromancer kill.
            att_tpl_idx = shadow_tpl.get(att_uid)
            tgt_tpl_idx = shadow_tpl.get(tgt_uid)
            if att_tpl_idx is not None and tgt_tpl_idx is not None:
                att_tpl = PLAYGROUND_TEMPLATES[att_tpl_idx]
                tgt_tpl = PLAYGROUND_TEMPLATES[tgt_tpl_idx]
                if att_tpl.attack == "*":
                    if tgt_tpl.persistent:
                        dmg, bounce = 1, False
                    else:
                        dmg, bounce = 0, True
                else:
                    dmg, bounce = int(att_tpl.attack), False
                if bounce or (shadow_dmg.get(tgt_uid, 0) + dmg >= tgt_tpl.defense):
                    shadow_pos.pop(tgt_uid, None)
                    shadow_tpl.pop(tgt_uid, None)
                    shadow_dmg.pop(tgt_uid, None)
                    if not bounce and not tgt_tpl.minion:
                        # Enemy Necromancer killed -> minions-python immediately
                        # resets the board with fresh unit IDs (even when
                        # points_to_win == 1!). Stop parsing here so post-reset
                        # moves on new unit IDs are not mixed into pre-reset ops.
                        break
                else:
                    shadow_dmg[tgt_uid] = shadow_dmg.get(tgt_uid, 0) + dmg
            continue

        if act == "exile_unit":
            uid = str(payload.get("unitId") or "")
            if uid in spawned_by_uid:
                # Newly spawned unit exiled later in the same turn.
                spawned_by_uid[uid].exiled_later = True
                shadow_pos.pop(uid, None)
                continue
            if uid not in shadow_pos:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "unknown_exile_unit", f"unitId={uid!r}")
                )
                continue
            at_cell = shadow_pos.pop(uid)
            attack_ops.append(("exile", {"uid": uid, "at": at_cell}))
            continue

        if act == "resign_board":
            resign_requested = True
            continue

        anomalies.append(
            TranslationAnomaly(
                turn_idx,
                side_name,
                "unsupported_action",
                f"action={act!r} payload={dict(payload)}",
            )
        )

    attack_ops = _reconcile_multi_step_moves(attack_ops, initial_unit_cells)

    # Replay into PlaygroundState in canonical 2-phase order.
    cur = state.clone()
    live_pos: Dict[str, int] = dict(initial_unit_cells)
    pg_moves: List[bytes] = []
    applied_buys: List[str] = []
    applied_spawns: List[str] = []
    exile_count = 0
    post_reset_stopped = False

    # Check if an attack will cause a mid-turn Necromancer kill reset (points_to_win > 1).
    # If so, execute buys BEFORE the killing attack so gold accounting matches
    # Version U's economy-first order.
    pre_kill_buys_done = False

    def _apply_buys(st: PlaygroundState) -> PlaygroundState:
        for u_idx, tpl_id in buy_ops:
            mv = encode_move_buy(u_idx)
            if not st.is_legal(mv):
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "illegal_buy",
                        f"buy {tpl_id} illegal (money={st.money[st.side]})",
                    )
                )
                continue
            st = st.apply(mv)
            pg_moves.append(mv)
            applied_buys.append(tpl_id)
        return st

    # ── PHASE_ATTACK ─────────────────────────────────────────────────────────
    idx = 0
    while idx < len(attack_ops):
        if cur.is_terminal():
            break
        kind, info = attack_ops[idx]

        if kind == "move":
            # Collect maximal contiguous move block for direct/cycle execution.
            block: List[Tuple[str, int, int]] = []
            while idx < len(attack_ops) and attack_ops[idx][0] == "move":
                mi = attack_ops[idx][1]
                uid = mi["uid"]
                actual_frm = live_pos.get(uid, mi["frm"])
                block.append((uid, actual_frm, mi["to"]))
                idx += 1

            # Fast path: try direct sequential execution if every move in block
            # is individually legal and no unit moves twice in the block.
            uids_in_block = [u for u, _, _ in block]
            direct_ok = len(uids_in_block) == len(set(uids_in_block))
            if direct_ok:
                trial = cur.clone()
                trial_pos = dict(live_pos)
                trial_moves: List[bytes] = []
                for uid, _, to in block:
                    frm = trial_pos[uid]
                    if frm == to:
                        continue
                    mv = encode_move_move(frm, to)
                    if not trial.is_legal(mv):
                        direct_ok = False
                        break
                    trial = trial.apply(mv)
                    trial_moves.append(mv)
                    trial_pos[uid] = to
                if direct_ok:
                    cur = trial
                    live_pos = trial_pos
                    pg_moves.extend(trial_moves)
                    continue

            # General path: collapse multi-step moves & decompose cycles.
            cur = _apply_move_block_with_cycles(
                cur, block, live_pos, pg_moves, anomalies, turn_idx, side_name
            )
            continue

        idx += 1
        if kind == "attack":
            att_uid = info["attacker_uid"]
            tgt_uid = info["target_uid"]
            if att_uid not in live_pos or tgt_uid not in live_pos:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "missing_attack_unit",
                        f"attacker={att_uid!r} target={tgt_uid!r}",
                    )
                )
                continue
            frm = live_pos[att_uid]
            to = live_pos[tgt_uid]

            # If this attack will kill the enemy Necromancer in a multi-point match
            # (causing an immediate same-turn board reset), apply Version U's
            # pre-combat buys first so gold parity matches Version U.
            tgt_cell_val = cur.cells[to]
            att_cell_val = cur.cells[frm]
            if (
                not pre_kill_buys_done
                and buy_ops
                and cur.points_to_win > 1
                and tgt_cell_val != 0
                and cell_unit(tgt_cell_val) == 0
                and att_cell_val != 0
            ):
                att_tpl = PLAYGROUND_TEMPLATES[cell_unit(att_cell_val)]
                dmg = 1 if att_tpl.attack == "*" else int(att_tpl.attack)
                if damage_of(cur.pstate[to]) + dmg >= PLAYGROUND_TEMPLATES[0].defense:
                    cur = _apply_buys(cur)
                    pre_kill_buys_done = True

            mv = encode_move_attack(frm, to)
            if not cur.is_legal(mv):
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "illegal_attack",
                        f"attack {att_uid}({cell_name(frm, n)})->{tgt_uid}({cell_name(to, n)})",
                    )
                )
                continue

            was_post_reset = cur.post_reset_same_turn
            scores_before = list(cur.scores)
            cur = cur.apply(mv)
            pg_moves.append(mv)

            if cur.is_terminal():
                break

            if cur.scores != scores_before and cur.post_reset_same_turn and not was_post_reset:
                # Mid-turn Necromancer kill triggered an immediate board reset
                # (points_to_win > 1). Stop cleanly at the freshly reset opening
                # state so the match loop invokes Version U fresh on the reset board
                # (avoiding any advanced_necromancers selection drift).
                post_reset_stopped = True
                break

            if cur.cells[to] == 0:
                live_pos.pop(tgt_uid, None)
            continue

        if kind == "exile":
            uid = info["uid"]
            if uid not in live_pos:
                anomalies.append(
                    TranslationAnomaly(turn_idx, side_name, "missing_exile_unit", f"uid={uid!r}")
                )
                continue
            at = live_pos[uid]
            mv = encode_move_exile(at)
            if not cur.is_legal(mv):
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx, side_name, "illegal_exile", f"exile {uid} at {cell_name(at, n)}"
                    )
                )
                continue
            cur = cur.apply(mv)
            pg_moves.append(mv)
            live_pos.pop(uid, None)
            exile_count += 1
            continue

    if cur.is_terminal() or post_reset_stopped:
        return cur, pg_moves, anomalies, applied_buys, applied_spawns, exile_count, post_reset_stopped

    if resign_requested:
        if not pre_kill_buys_done and buy_ops:
            cur = _apply_buys(cur)
            pre_kill_buys_done = True
        mv_res = encode_move_resign()
        if cur.is_legal(mv_res):
            cur = cur.apply(mv_res)
            pg_moves.append(mv_res)
            return cur, pg_moves, anomalies, applied_buys, applied_spawns, exile_count, False
        anomalies.append(
            TranslationAnomaly(
                turn_idx, side_name, "illegal_resign", "resign not legal on post-reset same turn"
            )
        )

    # ── Transition PHASE_ATTACK -> PHASE_SPAWN (or EndTurn if spawn_locked) ──
    if cur.spawn_locked:
        if not pre_kill_buys_done and buy_ops:
            cur = _apply_buys(cur)
            pre_kill_buys_done = True
        if spawn_records:
            anomalies.append(
                TranslationAnomaly(
                    turn_idx,
                    side_name,
                    "spawn_while_locked",
                    f"Version U emitted {len(spawn_records)} spawn(s) while spawn_locked=True",
                )
            )
        mv_end = encode_move_end_phase()
        cur = cur.apply(mv_end)
        pg_moves.append(mv_end)
        return cur, pg_moves, anomalies, applied_buys, applied_spawns, exile_count, False

    # Enter PHASE_SPAWN.
    mv_to_spawn = encode_move_end_phase()
    cur = cur.apply(mv_to_spawn)
    pg_moves.append(mv_to_spawn)
    assert cur.phase == PHASE_SPAWN

    # ── PHASE_SPAWN: buys -> spawns -> EndPhase ──────────────────────────────
    if not pre_kill_buys_done and buy_ops:
        cur = _apply_buys(cur)
        pre_kill_buys_done = True

    for srec in spawn_records:
        mv_sp = encode_move_spawn(srec.tpl_idx, srec.cell)
        if not cur.is_legal(mv_sp):
            # Dominated / phase-order edge case (e.g. Version U spawned off a
            # spawner before moving or exiling that spawner, or spawned+exiled
            # a unit before moving another unit onto its hex).
            anomalies.append(
                TranslationAnomaly(
                    turn_idx,
                    side_name,
                    "dropped_dominated_spawn" if srec.exiled_later else "illegal_post_attack_spawn",
                    (
                        f"spawn {srec.tpl_id} at {cell_name(srec.cell, n)} not legal in PHASE_SPAWN "
                        f"(cell_occ={cur.cells[srec.cell]}, exiled_later={srec.exiled_later})"
                    ),
                )
            )
            continue
        cur = cur.apply(mv_sp)
        pg_moves.append(mv_sp)
        applied_spawns.append(srec.tpl_id)
        if srec.exiled_later:
            mv_ex = encode_move_exile(srec.cell)
            if cur.is_legal(mv_ex):
                cur = cur.apply(mv_ex)
                pg_moves.append(mv_ex)
                exile_count += 1
            else:
                anomalies.append(
                    TranslationAnomaly(
                        turn_idx,
                        side_name,
                        "illegal_spawn_exile",
                        f"could not exile newly spawned {srec.tpl_id} at {cell_name(srec.cell, n)}",
                    )
                )

    mv_end_turn = encode_move_end_phase()
    cur = cur.apply(mv_end_turn)
    pg_moves.append(mv_end_turn)
    return cur, pg_moves, anomalies, applied_buys, applied_spawns, exile_count, False


# ── Post-Turn Exact State Parity Verification ────────────────────────────────


def verify_post_turn_parity(
    pg_after: PlaygroundState,
    u_game_after: Game,
    *,
    post_reset_stopped: bool = False,
) -> List[str]:
    """Compare `PlaygroundState` after translated moves against `u_game` after `play_turn`.

    Returns a list of human-readable drift descriptions (empty == exact 100% parity).
    """
    if post_reset_stopped:
        # Mid-turn reset stopped before Version U's post-reset actions; checked on next turn.
        return []

    diffs: List[str] = []
    n = pg_after.n
    board = u_game_after.boards[0]

    # Account for pending score events in minions-python (e.g. 8-graveyard win at
    # start_turn_checks queues a pending score event whereas PlaygroundState
    # increments scores immediately).
    u_scores = [int(u_game_after.scores["yellow"]), int(u_game_after.scores["blue"])]
    for ev in getattr(u_game_after, "pending_score_events", ()):
        if ev.get("kind") == "board" and ev.get("winner") in SIDE_INDEX:
            u_scores[SIDE_INDEX[ev["winner"]]] += 1

    # 1. Scores
    if list(pg_after.scores) != u_scores:
        diffs.append(f"scores mismatch: pg={pg_after.scores} vs u={u_scores}")

    # 2. Winner (ignoring Playground turn_cap adjudication, which u_game does not have)
    pg_turn_cap_ended = pg_after.at_turn_cap() and pg_after.winner != 0
    if not pg_turn_cap_ended:
        pg_win_str = {0: None, 1: "yellow", 2: "blue", 3: "draw"}[pg_after.winner]
        u_win_str = u_game_after.winner
        if u_win_str is None:
            if u_scores[0] >= pg_after.points_to_win and u_scores[1] >= pg_after.points_to_win:
                u_win_str = "draw"
            elif u_scores[0] >= pg_after.points_to_win:
                u_win_str = "yellow"
            elif u_scores[1] >= pg_after.points_to_win:
                u_win_str = "blue"
        if pg_win_str != u_win_str:
            diffs.append(f"winner mismatch: pg={pg_win_str} vs u={u_win_str}")

    # On terminal games (e.g. Necromancer kill where Playground stops immediately
    # without calling `_end_turn` while `u_game.end_turn` collects income and
    # clears damage), stop after checking winner & scores.
    if pg_after.is_terminal() and not pg_turn_cap_ended:
        return diffs

    # 3. Active side
    if not pg_after.is_terminal():
        if SIDE_NAME[pg_after.side] != u_game_after.turn:
            diffs.append(f"side mismatch: pg={SIDE_NAME[pg_after.side]} vs u={u_game_after.turn}")

    # 4. Money (souls)
    u_money = [int(u_game_after.teams["yellow"].souls), int(u_game_after.teams["blue"].souls)]
    if list(pg_after.money) != u_money:
        diffs.append(f"money mismatch: pg={pg_after.money} vs u={u_money}")

    # 5. Reinforcements multisets
    for si, sd in enumerate(SIDE_NAME):
        pg_reinf = collections.Counter()
        for slot, cnt in enumerate(pg_after.reinforcements[si]):
            if cnt:
                pg_reinf[PLAYGROUND_TEMPLATES[BUYABLE_INDICES[slot]].id] = int(cnt)
        u_reinf = collections.Counter(board.reinforcements[sd])
        if pg_reinf != u_reinf:
            diffs.append(f"reinforcements[{sd}] mismatch: pg={dict(pg_reinf)} vs u={dict(u_reinf)}")

    # 6. Board cells & per-unit state (damage, exhausted, moved, attacked)
    u_cells: Dict[int, Tuple[int, int, int, bool, bool, bool]] = {}
    for unit in board.units.values():
        h = Hex.from_key(unit.hex)
        c_idx = qr_to_cell(h.q, h.r, n)
        if c_idx in u_cells:
            diffs.append(f"duplicate u_game unit on {cell_name(c_idx, n)}")
        u_cells[c_idx] = (
            SIDE_INDEX[unit.team],
            UNIT_BY_ID[unit.template_id],
            int(unit.damage),
            bool(unit.exhausted),
            bool(unit.moved),
            bool(unit.attacked),
        )

    for c_idx in range(n * n):
        c_val = pg_after.cells[c_idx]
        p_val = pg_after.pstate[c_idx]
        pg_entry = (
            None
            if c_val == 0
            else (
                cell_side(c_val),
                cell_unit(c_val),
                damage_of(p_val),
                bool(p_val & EXHAUSTED),
                bool(p_val & MOVED),
                bool(p_val & ATTACKED),
            )
        )
        u_entry = u_cells.get(c_idx)
        if pg_entry != u_entry:
            diffs.append(f"cell {cell_name(c_idx, n)} mismatch: pg={pg_entry} vs u={u_entry}")

    return diffs


# ── Players ──────────────────────────────────────────────────────────────────


class VersionUPlayer:
    """Plays full turns on `PlaygroundState` using `minions.ai.version_u.play_turn`."""

    def __init__(
        self,
        *,
        time_limit: float = 2.0,
        techline_order: Sequence[str] = DEFAULT_TECHLINE_ORDER,
        strict_parity: bool = True,
        name: str = "VersionU",
    ) -> None:
        self.time_limit = max(1.0, float(time_limit))
        self.techline_order = tuple(techline_order)
        self.strict_parity = bool(strict_parity)
        self.name = name

    def play_turn(self, state: PlaygroundState) -> VersionUTurnResult:
        color = SIDE_NAME[state.side]
        u_game, init_cells = playground_state_to_u_game(
            state, techline_order=self.techline_order
        )
        t0 = time.monotonic()
        res = version_u.play_turn(u_game, color, time_limit=self.time_limit)
        elapsed = time.monotonic() - t0

        (
            next_state,
            pg_moves,
            anomalies,
            buys,
            spawns,
            exile_count,
            post_reset_stopped,
        ) = translate_u_actions_to_playground(state, init_cells, res.actions)

        if not anomalies:
            diffs = verify_post_turn_parity(
                next_state, u_game, post_reset_stopped=post_reset_stopped
            )
            if diffs:
                detail = "; ".join(diffs[:6])
                anomalies.append(
                    TranslationAnomaly(
                        turn=state.turn,
                        side=color,
                        kind="parity_mismatch",
                        detail=detail,
                    )
                )
                if self.strict_parity:
                    raise RuntimeError(
                        f"Version U post-turn parity mismatch on turn {state.turn} ({color}): {detail}"
                    )

        diag_summary = {
            "actions": len(res.actions),
            "pgMoves": len(pg_moves),
            "evalCount": (res.diagnostics.get("greedy") or {}).get("evaluationCount"),
            "finalRank": res.diagnostics.get("nativeFinalRank"),
            "economyActions": ((res.diagnostics.get("stages") or {}).get("economy") or {}).get(
                "actions"
            ),
            "workerError": (res.diagnostics.get("nativeWorker") or {}).get("workerError"),
        }
        return VersionUTurnResult(
            next_state=next_state,
            pg_moves=pg_moves,
            raw_actions=list(res.actions),
            anomalies=anomalies,
            elapsed_seconds=elapsed,
            buys=buys,
            spawns=spawns,
            exiles=exile_count,
            post_reset_stopped=post_reset_stopped,
            diagnostics=diag_summary,
        )


@dataclass
class EngineTurnResult:
    next_state: PlaygroundState
    pg_moves: List[bytes]
    elapsed_seconds: float
    value: Optional[float] = None
    visits: int = 0
    ms: int = 0
    kill: Optional[str] = None


class RustEnginePlayer:
    """Plays full turns via `minions-engine serve` HTTP `/plan` with exact byte parity."""

    def __init__(
        self,
        base_url: str,
        *,
        n1: int = 800,
        secs: float = 0.0,
        inflight: int = 16,
        name: str = "RustEngine",
    ) -> None:
        self.client = PlaygroundEngineClient(base_url)
        self.n1 = int(n1)
        self.secs = float(secs)
        self.inflight = int(inflight)
        self.name = name

    def check_online(self) -> dict:
        status = self.client.status()
        if not status.get("online"):
            raise RuntimeError(
                f"Rust engine offline at {self.client.base_url}: {status.get('error')}"
            )
        if status.get("boardN") not in (None, 10):
            raise RuntimeError(
                f"Rust engine serves {status.get('boardN')}x{status.get('boardN')}, expected 10x10"
            )
        return status

    def query_even_bid(self, state: PlaygroundState) -> int:
        resp = self.client.bid(state.to_hex(), mode="even")
        settled = PlaygroundState.from_hex(resp["state"])
        return int(settled.money[1]) - int(settled.money[0])

    def play_turn(self, state: PlaygroundState) -> EngineTurnResult:
        t0 = time.monotonic()
        resp = self.client.plan(
            state.to_hex(),
            n1=self.n1,
            secs=self.secs if self.secs > 0.0 else None,
            inflight=self.inflight,
        )
        elapsed = time.monotonic() - t0
        raw_actions = resp.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            raise RuntimeError(f"Rust engine /plan returned no actions: {resp}")

        cur = state.clone()
        pg_moves: List[bytes] = []
        for act in raw_actions:
            mv = action_dict_to_move_bytes(act, cur.n)
            cur = cur.apply(mv)
            pg_moves.append(mv)

        expected_post = resp.get("post_board")
        if isinstance(expected_post, str) and expected_post:
            expected_bytes = bytes.fromhex(expected_post)
            if not states_equal_ignoring_ply(cur.encode(), expected_bytes):
                raise RuntimeError(
                    "Rust engine /plan post_board parity mismatch "
                    f"(expected {expected_post[:32]}..., got {cur.encode().hex()[:32]}...)"
                )

        return EngineTurnResult(
            next_state=cur,
            pg_moves=pg_moves,
            elapsed_seconds=elapsed,
            value=float(resp["value"]) if resp.get("value") is not None else None,
            visits=int(resp.get("visits") or 0),
            ms=int(resp.get("ms") or 0),
            kill=resp.get("kill"),
        )


class GreedyLegalPlayer:
    """Fast CPU-only heuristic legal player for end-to-end adapter sanity tests."""

    def __init__(self, *, seed: int = 0, random_mode: bool = False, name: str = "GreedyCPU") -> None:
        self.rng = random.Random(seed)
        self.random_mode = bool(random_mode)
        self.name = name

    def play_turn(self, state: PlaygroundState) -> EngineTurnResult:
        t0 = time.monotonic()
        cur = state.clone()
        pg_moves: List[bytes] = []
        side = cur.side
        gy_cells = cur.graveyard_cells()

        # Find enemy necromancer cell for simple targeting.
        enemy_necro: Optional[int] = None
        for i, c in enumerate(cur.cells):
            if c != 0 and cell_side(c) != side and cell_unit(c) == 0:
                enemy_necro = i
                break

        # PHASE_ATTACK: greedy attacks & moves toward graveyards / enemy necro.
        for _ in range(64):
            if cur.is_terminal() or cur.side != side or cur.phase != PHASE_ATTACK:
                break
            moves = [m for m in cur.legal_moves() if m[0] in (0, 1)]
            if not moves:
                break
            if self.random_mode:
                if self.rng.random() < 0.15:
                    break
                chosen = self.rng.choice(moves)
            else:
                # Prefer attacks (especially vs enemy necro / high-cost units),
                # then moves onto unoccupied graveyards or closer to enemy necro.
                best_mv = None
                best_score = -1e9
                for mv in moves:
                    if mv[0] == 1:
                        tgt_u = cell_unit(cur.cells[mv[2]])
                        sc = 100.0 if tgt_u == 0 else 20.0 + PLAYGROUND_TEMPLATES[tgt_u].cost * 3.0
                    else:
                        frm, to = mv[1], mv[2]
                        sc = 0.0
                        if cur.is_graveyard(to) and not cur.is_graveyard(frm):
                            sc += 12.0
                        elif cur.is_graveyard(frm) and not cur.is_graveyard(to):
                            sc -= 10.0
                        if enemy_necro is not None:
                            sc += (
                                hex_dist_pg(frm, enemy_necro, cur.n)
                                - hex_dist_pg(to, enemy_necro, cur.n)
                            ) * 1.5
                        if gy_cells:
                            d_before = min(hex_dist_pg(frm, g, cur.n) for g in gy_cells)
                            d_after = min(hex_dist_pg(to, g, cur.n) for g in gy_cells)
                            sc += (d_before - d_after) * 2.0
                    sc += self.rng.random() * 0.05
                    if sc > best_score:
                        best_score = sc
                        best_mv = mv
                if best_mv is None or best_score < 0.0:
                    break
                chosen = best_mv
            was_reset = cur.post_reset_same_turn
            scores_before = list(cur.scores)
            cur = cur.apply(chosen)
            pg_moves.append(chosen)
            if cur.is_terminal() or (
                cur.scores != scores_before and cur.post_reset_same_turn and not was_reset
            ):
                return EngineTurnResult(cur, pg_moves, time.monotonic() - t0)

        if cur.is_terminal() or cur.side != side:
            return EngineTurnResult(cur, pg_moves, time.monotonic() - t0)

        # Buy before end_phase if spawn_locked, else transition to PHASE_SPAWN first.
        if not cur.spawn_locked:
            mv = encode_move_end_phase()
            cur = cur.apply(mv)
            pg_moves.append(mv)

        # Buy units (Skeleton > Ghost > Warg > Zombie).
        buy_pref = (2, 5, 4, 3, 1)
        for _ in range(16):
            bought = False
            candidates = [u for u in buy_pref if cur.money[side] >= PLAYGROUND_TEMPLATES[u].cost]
            if not candidates:
                break
            u = self.rng.choice(candidates) if self.random_mode else candidates[0]
            mv = encode_move_buy(u)
            if cur.is_legal(mv):
                cur = cur.apply(mv)
                pg_moves.append(mv)
                bought = True
            if not bought:
                break

        # Spawn all available reinforcements in PHASE_SPAWN.
        if cur.phase == PHASE_SPAWN and not cur.spawn_locked:
            for _ in range(32):
                sp_moves = [m for m in cur.legal_moves() if m[0] == 3]
                if not sp_moves:
                    break
                if self.random_mode:
                    chosen = self.rng.choice(sp_moves)
                else:
                    chosen = max(
                        sp_moves,
                        key=lambda m: (
                            10.0 if cur.is_graveyard(m[2]) else 0.0,
                            PLAYGROUND_TEMPLATES[m[1]].cost,
                            -(
                                hex_dist_pg(m[2], enemy_necro, cur.n)
                                if enemy_necro is not None
                                else 0
                            ),
                        ),
                    )
                cur = cur.apply(chosen)
                pg_moves.append(chosen)

        mv_end = encode_move_end_phase()
        cur = cur.apply(mv_end)
        pg_moves.append(mv_end)
        return EngineTurnResult(cur, pg_moves, time.monotonic() - t0)


# ── Managed Rust `minions-engine serve` Subprocess ───────────────────────────


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_ort_env(base_env: Mapping[str, str]) -> Dict[str, str]:
    env = dict(base_env)
    ort_script = REPO_ROOT / "scripts" / "ort-env.sh"
    if ort_script.is_file():
        try:
            out = subprocess.check_output(
                ["bash", "-lc", f"source {str(ort_script)!r} >/dev/null 2>&1 && env -0"],
                cwd=str(REPO_ROOT),
            )
            for item in out.split(b"\0"):
                if b"=" in item:
                    k, v = item.split(b"=", 1)
                    env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
        except Exception:
            pass
    # Match serve_ui.sh runtime defaults without overriding user-set env vars.
    defaults = {
        "LATTICE_CUDA_GRAPH": "1",
        "LATTICE_SPAWN_INHERIT": "1",
        "STEPS_DP_REALIZE": "1",
        "LATTICE_EVICT": "1",
        "STEPS_INC": "1",
        "LATTICE_ONE_STREAM": "1",
        "LATTICE_HS_CACHE": "1",
        "LATTICE_SINK_TRUNKS": "0",
        "STEPS_HANDOFF_BUDGET": "64",
        "STEPS_FATE_DISPROVE": "1",
        "STEPS_LEGAL": "1",
        "STEPS_EXACT_MEMO": "1",
        "MIMALLOC_PURGE_DELAY": "500",
    }
    for k, v in defaults.items():
        env.setdefault(k, v)
    return env


class ManagedEngineServer:
    """Context manager launching `minions-engine serve` on ephemeral localhost ports."""

    def __init__(
        self,
        engine_bin: str,
        lattice_net: str,
        *,
        n1: int = 800,
        inflight: int = 16,
        grpc_port: Optional[int] = None,
        http_port: Optional[int] = None,
        startup_timeout: float = 120.0,
    ) -> None:
        self.engine_bin = engine_bin
        self.lattice_net = lattice_net
        self.n1 = int(n1)
        self.inflight = int(inflight)
        self.grpc_port = grpc_port or _pick_free_port()
        self.http_port = http_port or _pick_free_port()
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
        ]
        env = _load_ort_env(os.environ)
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        client = PlaygroundEngineClient(self.base_url)
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(
                    f"minions-engine serve exited early (rc={self.proc.returncode}): {err[-1500:]}"
                )
            st = client.status()
            if st.get("online"):
                return self.base_url
            time.sleep(0.25)
        self.__exit__(None, None, None)
        raise RuntimeError(
            f"Timed out waiting {self.startup_timeout:.0f}s for minions-engine serve at {self.base_url}"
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


# ── Match Loop & Reporting ───────────────────────────────────────────────────


@dataclass
class GameSummary:
    game_index: int
    pair_index: int
    map_seed: Optional[int]
    bid: int
    yellow_name: str
    blue_name: str
    winner_color: str  # "yellow" | "blue" | "draw"
    winner_name: str  # player name or "draw"
    reason: str
    turns: int
    scores: List[int]
    final_money: List[int]
    final_nw: List[int]
    u_turns: int
    u_total_s: float
    opp_turns: int
    opp_total_s: float
    u_buys: Dict[str, int]
    u_spawns: Dict[str, int]
    u_exiles: int
    anomalies: List[dict]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def make_initial_state(
    *,
    map_seed: Optional[int],
    random_map: bool,
    bid: int,
    turn_cap: int,
    points_to_win: int,
) -> PlaygroundState:
    if random_map:
        bmap = generate_map(seed=map_seed)
        return PlaygroundState.from_board_map(
            bmap,
            n=10,
            bid=bid,
            include_water=True,
            turn_cap=turn_cap,
            points_to_win=points_to_win,
        )
    return PlaygroundState.initial(
        n=10,
        bid=bid,
        turn_cap=turn_cap,
        points_to_win=points_to_win,
    )


def play_single_game(
    initial_state: PlaygroundState,
    yellow_player: Any,
    blue_player: Any,
    *,
    game_index: int,
    pair_index: int,
    map_seed: Optional[int],
    max_turns: int = 400,
    verbose: bool = False,
) -> GameSummary:
    state = initial_state.clone()
    players = (yellow_player, blue_player)
    bid = int(initial_state.money[1]) - int(initial_state.money[0])

    u_turns = 0
    u_total_s = 0.0
    opp_turns = 0
    opp_total_s = 0.0
    u_buys: collections.Counter = collections.Counter()
    u_spawns: collections.Counter = collections.Counter()
    u_exiles = 0
    all_anomalies: List[dict] = []

    reason = "decisive"
    step_guard = 0
    max_steps = max(max_turns * 2 + 20, 200)

    while not state.is_terminal():
        if max_turns > 0 and state.turn >= max_turns:
            state._adjudicate()
            reason = f"hard_max_turns({max_turns})"
            break
        step_guard += 1
        if step_guard > max_steps:
            state._adjudicate()
            reason = "step_guard_adjudication"
            break

        side = state.side
        player = players[side]
        turn_before = state.turn
        scores_before = list(state.scores)

        res = player.play_turn(state)
        state = res.next_state

        if isinstance(player, VersionUPlayer) and player.name == "VersionU":
            u_turns += 1
            u_total_s += res.elapsed_seconds
            u_buys.update(res.buys)
            u_spawns.update(res.spawns)
            u_exiles += res.exiles
            for anom in res.anomalies:
                all_anomalies.append(anom.to_dict())
            if verbose:
                mv_str = ", ".join(format_move(m, state.n) for m in res.pg_moves[:8])
                if len(res.pg_moves) > 8:
                    mv_str += f", ... (+{len(res.pg_moves) - 8})"
                print(
                    f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                    f"{res.elapsed_seconds:.2f}s moves={len(res.pg_moves)} "
                    f"buys={res.buys} anom={len(res.anomalies)} :: {mv_str}",
                    flush=True,
                )
        else:
            opp_turns += 1
            opp_total_s += res.elapsed_seconds
            if isinstance(player, VersionUPlayer):
                for anom in res.anomalies:
                    all_anomalies.append(anom.to_dict())
            if verbose:
                extra = ""
                if getattr(res, "value", None) is not None:
                    extra = f" val={res.value:.3f} v={res.visits}"
                print(
                    f"  [G{game_index} T{turn_before:02d} {SIDE_NAME[side][0].upper()} {player.name}] "
                    f"{res.elapsed_seconds:.2f}s moves={len(res.pg_moves)}{extra}",
                    flush=True,
                )

        if state.is_terminal():
            if state.at_turn_cap():
                reason = f"turn_cap({state.turn_cap})"
            elif state.scores != scores_before:
                reason = "score_win"
            else:
                reason = "terminal"

    winner_color = {1: "yellow", 2: "blue", 3: "draw"}.get(state.winner, "draw")
    if winner_color == "yellow":
        winner_name = yellow_player.name
    elif winner_color == "blue":
        winner_name = blue_player.name
    else:
        winner_name = "draw"

    return GameSummary(
        game_index=game_index,
        pair_index=pair_index,
        map_seed=map_seed,
        bid=bid,
        yellow_name=yellow_player.name,
        blue_name=blue_player.name,
        winner_color=winner_color,
        winner_name=winner_name,
        reason=reason,
        turns=int(state.turn),
        scores=list(state.scores),
        final_money=list(state.money),
        final_nw=[state.net_worth(0), state.net_worth(1)],
        u_turns=u_turns,
        u_total_s=round(u_total_s, 3),
        opp_turns=opp_turns,
        opp_total_s=round(opp_total_s, 3),
        u_buys=dict(u_buys),
        u_spawns=dict(u_spawns),
        u_exiles=u_exiles,
        anomalies=all_anomalies,
    )


def print_match_summary(summaries: Sequence[GameSummary], primary_name: str, opp_name: str) -> None:
    total = len(summaries)
    if total == 0:
        return
    p_wins = sum(1 for g in summaries if g.winner_name == primary_name)
    o_wins = sum(1 for g in summaries if g.winner_name == opp_name)
    draws = sum(1 for g in summaries if g.winner_color == "draw")
    p_score = p_wins + 0.5 * draws
    o_score = o_wins + 0.5 * draws

    p_as_y = [g for g in summaries if g.yellow_name == primary_name]
    p_as_b = [g for g in summaries if g.blue_name == primary_name]
    p_y_w = sum(1 for g in p_as_y if g.winner_color == "yellow")
    p_y_d = sum(1 for g in p_as_y if g.winner_color == "draw")
    p_b_w = sum(1 for g in p_as_b if g.winner_color == "blue")
    p_b_d = sum(1 for g in p_as_b if g.winner_color == "draw")

    avg_turns = sum(g.turns for g in summaries) / total
    tot_u_turns = sum(g.u_turns for g in summaries)
    tot_u_s = sum(g.u_total_s for g in summaries)
    tot_opp_turns = sum(g.opp_turns for g in summaries)
    tot_opp_s = sum(g.opp_total_s for g in summaries)
    tot_anom = sum(len(g.anomalies) for g in summaries)

    buys_all: collections.Counter = collections.Counter()
    spawns_all: collections.Counter = collections.Counter()
    exiles_all = sum(g.u_exiles for g in summaries)
    for g in summaries:
        buys_all.update(g.u_buys)
        spawns_all.update(g.u_spawns)

    print("\n=== Match Summary ===")
    print(
        f"  {primary_name} vs {opp_name}: "
        f"+{p_wins} -{o_wins} ={draws}  "
        f"({p_score:.1f}/{total} = {100.0 * p_score / total:.1f}% vs {o_score:.1f}/{total})"
    )
    if p_as_y:
        print(
            f"  {primary_name} as Yellow: {p_y_w}W {p_y_d}D {len(p_as_y) - p_y_w - p_y_d}L "
            f"({p_y_w + 0.5 * p_y_d:.1f}/{len(p_as_y)})"
        )
    if p_as_b:
        print(
            f"  {primary_name} as Blue:   {p_b_w}W {p_b_d}D {len(p_as_b) - p_b_w - p_b_d}L "
            f"({p_b_w + 0.5 * p_b_d:.1f}/{len(p_as_b)})"
        )
    print(
        f"  Avg turns: {avg_turns:.1f} | "
        f"VersionU avg move: {tot_u_s / max(1, tot_u_turns):.2f}s ({tot_u_turns} turns) | "
        f"Opp avg move: {tot_opp_s / max(1, tot_opp_turns):.2f}s ({tot_opp_turns} turns)"
    )
    print(
        f"  VersionU buys={dict(buys_all)} spawns={dict(spawns_all)} "
        f"exiles={exiles_all} anomalies={tot_anom}"
    )


# ── Thorough CPU-Only Self-Test ──────────────────────────────────────────────


def run_self_test(*, u_secs: float = 1.5, verbose: bool = False) -> None:
    """Verify wire encoding, value/retaliation models, legal translation, edge cases, and 2-game match."""
    print("=== [Self-Test 1/5] Wire Encoding & Template Parity ===")
    st0 = make_initial_state(map_seed=101, random_map=True, bid=3, turn_cap=50, points_to_win=2)
    u_game, _ = playground_state_to_u_game(st0)
    assert u_game.board_points_to_win == 2, f"expected points_to_win=2, got {u_game.board_points_to_win}"
    assert u_game.advanced_necromancers is True
    assert u_game.boards[0].necromancer_selection_pending == {"yellow": False, "blue": False}
    assert u_game.boards[0].spawn_locked == {"yellow": True, "blue": False}
    assert u_game.boards[0].spells == {"yellow": [], "blue": []}

    with NativeState(u_game, "yellow") as ns:
        by_key: Dict[str, List[tuple]] = collections.defaultdict(list)
        for rec in ns.templates:
            by_key[rec[0]].append(rec)
        # Verify exact Playground unit stats on the native wire:
        # record = (id, attack, defense, speed, range, ward, terrains, flags, cost, rebate, spell_mask)
        sk = by_key["skeleton"][0]
        assert (sk[1], sk[2], sk[3], sk[4], sk[5], sk[6], sk[8], sk[9]) == (5, 2, 1, 1, 0, (), 4, 2), sk
        sr = by_key["serpent"][0]
        assert (sr[1], sr[2], sr[3], sr[4], sr[5], sr[6], sr[8], sr[9]) == (3, 1, 2, 1, 0, (), 4, 2), sr
        assert not (sr[7] & 1), f"Playground Serpent must NOT have spawn flag, got flags={sr[7]}"
        wg = by_key["warg"][0]
        assert (wg[1], wg[2], wg[3], wg[4], wg[5], wg[6], wg[8], wg[9]) == (1, 1, 3, 1, 0, (), 3, 1), wg
        gh = by_key["ghost"][0]
        assert (gh[1], gh[2], gh[3], gh[4], gh[5], gh[6], gh[8], gh[9]) == (1, 4, 1, 1, 0, (), 3, 0), gh
        assert (gh[7] & 2), f"Playground Ghost must have persistent flag, got flags={gh[7]}"
        necro_7 = [r for r in by_key["necromancer"] if r[1] == "*" and r[2] == 7]
        assert necro_7, f"7-HP Basic Necromancer missing from wire templates: {by_key['necromancer']}"
        for unit in u_game.boards[0].units.values():
            if unit.template_id == "necromancer":
                disp = u_game.unit_display_template(unit)
                assert disp.defense == 7 and disp.attack == "*", disp
    print("  PASS: 7-HP Basic Necromancer (`*`/7), Z/K/R/W/G exact stats, spell-less, points_to_win=2.")

    print("=== [Self-Test 2/5] Value & Retaliation Model Sanity (Empty Spells) ===")
    import math

    # Load production U model via production_u reference.
    prod_ref = json.loads((MINIONS_PY_ROOT / "minions/resources/u-value-production.json").read_text())
    prod_model = heuristic_u.load_model(MINIONS_PY_ROOT / prod_ref["path"])
    ev_init = heuristic_u.evaluate_position(u_game, "yellow", model=prod_model)
    feats0 = ev_init["features"]
    assert all(math.isfinite(v) for v in feats0.values()), "non-finite feature in initial eval"
    assert feats0["board.spells"] == 0.0, f"expected board.spells==0, got {feats0['board.spells']}"
    assert feats0["board.mana_debt"] == 0.0, f"expected board.mana_debt==0, got {feats0['board.mana_debt']}"
    assert 0.0 < ev_init["expectedScore"] < 1.0, ev_init

    # Advantage position: add 2 Yellow Skeletons on graveyards -> score must strictly rise.
    st_adv = st0.clone()
    gys = [g for g in st_adv.graveyard_cells() if st_adv.cells[g] == 0]
    st_adv.cells[gys[0]] = encode_cell(0, 2)  # Yellow Skeleton
    st_adv.cells[gys[1]] = encode_cell(0, 2)  # Yellow Skeleton
    u_adv, _ = playground_state_to_u_game(st_adv)
    ev_adv = heuristic_u.evaluate_position(u_adv, "yellow", model=prod_model)
    assert ev_adv["score"] > ev_init["score"], (
        f"expected advantage score > init score: {ev_adv['score']} vs {ev_init['score']}"
    )

    # Threat position: put 2 Blue Skeletons adjacent to Yellow's 7-HP Necromancer
    # (10 total dmg >= 7 HP -> lethal retaliation/necromancer risk!).
    st_risk = st0.clone()
    st_risk.side = 0
    st_risk.spawn_locked = False
    y_necro = NECRO_START[10][0]
    nbs = NEIGHBORS[10][y_necro]
    st_risk.cells[nbs[0]] = encode_cell(1, 2)  # Blue Skeleton adjacent to Yellow Necromancer
    st_risk.cells[nbs[1]] = encode_cell(1, 2)  # Blue Skeleton adjacent to Yellow Necromancer
    u_risk, _ = playground_state_to_u_game(st_risk)
    ev_risk = heuristic_u.evaluate_position(u_risk, "yellow", model=prod_model)
    assert ev_risk["score"] < ev_init["score"], (
        f"expected threatened-necro score < init score: {ev_risk['score']} vs {ev_init['score']}"
    )
    retal_sum = sum(abs(ev_risk["features"][f"board.retaliation_{h}"]) for h in "DFGA")
    necro_risk_val = ev_risk["features"]["board.necromancer_risk"]
    print(
        f"  PASS: init_wp={ev_init['expectedScore']:.3f} -> adv_wp={ev_adv['expectedScore']:.3f} "
        f"| necro_threat_wp={ev_risk['expectedScore']:.3f} (necro_risk={necro_risk_val:.3f}, "
        f"retal_L1={retal_sum:.3f}, spells={feats0['board.spells']}, mana_debt={feats0['board.mana_debt']})"
    )

    print("=== [Self-Test 3/5] Synthetic Translator Edge Cases (Cycles, Multi-Step, Dominated Spawn) ===")
    # 3a. 2-cycle swap + multi-step move
    st_cyc = PlaygroundState.initial(n=10, bid=3, turn_cap=50, points_to_win=1)
    st_cyc.spawn_locked = False
    # Place two Yellow Zombies at (4,4) and (4,5) and a Yellow Warg at (2,5)
    c_a = 4 * 10 + 4
    c_b = 5 * 10 + 4
    c_w = 5 * 10 + 2
    st_cyc.cells[c_a] = encode_cell(0, 1)
    st_cyc.cells[c_b] = encode_cell(0, 1)
    st_cyc.cells[c_w] = encode_cell(0, 4)
    init_map = {f"z_a": c_a, "z_b": c_b, "w_1": c_w}
    qa, ra = cell_to_qr(c_a, 10)
    qb, rb = cell_to_qr(c_b, 10)
    w_mid = 5 * 10 + 3
    w_end = 6 * 10 + 3
    qwm, rwm = cell_to_qr(w_mid, 10)
    qwe, rwe = cell_to_qr(w_end, 10)
    fake_actions = [
        # Multi-step Warg move: (2,5) -> (3,5) -> (3,6)
        {"action": "move", "payload": {"board": 0, "unitId": "w_1", "q": qwm, "r": rwm}},
        {"action": "move", "payload": {"board": 0, "unitId": "w_1", "q": qwe, "r": rwe}},
        # Direct swap of two adjacent Zombies -> must decompose into Playground 2-cycle!
        {"action": "move", "payload": {"board": 0, "unitId": "z_a", "q": qb, "r": rb}},
        {"action": "move", "payload": {"board": 0, "unitId": "z_b", "q": qa, "r": ra}},
        {"action": "end_turn", "payload": {}},
    ]
    st_cyc_after, cyc_moves, cyc_anom, _, _, _, _ = translate_u_actions_to_playground(
        st_cyc, init_map, fake_actions
    )
    assert not cyc_anom, f"unexpected cycle/multi-step anomalies: {cyc_anom}"
    assert any(m[0] == 5 for m in cyc_moves), f"expected cycle move tag=5, got {cyc_moves}"
    assert st_cyc_after.cells[w_end] == encode_cell(0, 4) and st_cyc_after.cells[c_w] == 0
    assert st_cyc_after.cells[c_a] == encode_cell(0, 1) and st_cyc_after.cells[c_b] == encode_cell(0, 1)

    # 3b. Edge Case C2: spawn off an isolated Zombie, then exile that Zombie ->
    # translator must detect & log anomaly cleanly and drop the illegal spawn without crashing.
    st_dom = PlaygroundState.initial(n=10, bid=3, turn_cap=50, points_to_win=1)
    st_dom.spawn_locked = False
    iso_z = 5 * 10 + 5  # far from Necromancer at (2,2)
    sp_hex = 5 * 10 + 6  # adjacent to iso_z only
    st_dom.cells[iso_z] = encode_cell(0, 1)
    st_dom.reinforcements[0][1] = 1  # 1 Skeleton in reinforcements
    qsp, rsp = cell_to_qr(sp_hex, 10)
    dom_actions = [
        {"action": "spawn", "payload": {"board": 0, "templateId": "skeleton", "q": qsp, "r": rsp}},
        {"action": "exile_unit", "payload": {"board": 0, "unitId": "iso_z"}},
        {"action": "end_turn", "payload": {}},
    ]
    st_dom_after, _, dom_anom, _, _, dom_exiles, _ = translate_u_actions_to_playground(
        st_dom, {"iso_z": iso_z}, dom_actions
    )
    assert len(dom_anom) == 1 and dom_anom[0].kind == "illegal_post_attack_spawn", dom_anom
    assert dom_exiles == 1 and st_dom_after.cells[iso_z] == 0
    assert st_dom_after.reinforcements[0][1] == 1  # Skeleton cleanly preserved in reinforcements
    print("  PASS: 2-cycle decomposition, multi-step Warg collapse, and Edge Case C2 drop verified.")

    print("=== [Self-Test 4/5] Version U Multi-Map, Mid-Game Combat, 7-HP Lethal & Multi-Point Parity ===")
    u_player = VersionUPlayer(time_limit=u_secs, strict_parity=True)

    # 4a. Turn 0 Yellow + Turn 1 Blue across 2 random water maps.
    for seed in (2025, 2026):
        s = make_initial_state(map_seed=seed, random_map=True, bid=3, turn_cap=50, points_to_win=1)
        r0 = u_player.play_turn(s)
        assert not r0.anomalies, f"seed {seed} T0 anomalies: {r0.anomalies}"
        assert r0.next_state.side == 1 and r0.next_state.turn == 1
        r1 = u_player.play_turn(r0.next_state)
        assert not r1.anomalies, f"seed {seed} T1 anomalies: {r1.anomalies}"
        assert r1.next_state.side == 0 and r1.next_state.turn == 2
        print(
            f"  Map seed={seed}: T0(Y) {len(r0.pg_moves)} mv ({r0.elapsed_seconds:.2f}s) | "
            f"T1(B) {len(r1.pg_moves)} mv buys={r1.buys} spawns={r1.spawns} ({r1.elapsed_seconds:.2f}s) [PARITY OK]"
        )

    # 4b. Rich mid-game combat + water + buys + spawns + multi-point (points_to_win=2, non-game-point).
    st_mid = make_initial_state(map_seed=777, random_map=True, bid=3, turn_cap=50, points_to_win=2)
    st_mid.turn = 8
    st_mid.side = 0
    st_mid.spawn_locked = False
    st_mid.money = [11, 6]
    st_mid.reinforcements = [[1, 1, 1, 1, 1], [1, 0, 1, 0, 1]]
    # Put combat pieces around the center (respecting water for non-flyers).
    placements = [
        (4, 4, 0, 2),  # Yellow Skeleton
        (4, 5, 0, 5),  # Yellow Ghost
        (5, 4, 1, 2),  # Blue Skeleton (adjacent to Yellow Skeleton!)
        (5, 5, 1, 5),  # Blue Ghost
        (3, 5, 0, 3),  # Yellow Serpent
        (4, 6, 1, 4),  # Blue Warg
    ]
    for x, y, sd, u_i in placements:
        ci = y * 10 + x
        if st_mid.is_water(ci) and not PLAYGROUND_TEMPLATES[u_i].flying:
            continue
        st_mid.cells[ci] = encode_cell(sd, u_i)
    r_mid = u_player.play_turn(st_mid)
    assert not r_mid.anomalies, f"mid-game anomalies: {r_mid.anomalies}"
    assert len(r_mid.buys) >= 2, f"expected full spending on points_to_win=2, got buys={r_mid.buys}"
    print(
        f"  Mid-game (pts=2, $11): {len(r_mid.pg_moves)} mv buys={r_mid.buys} "
        f"spawns={r_mid.spawns} exiles={r_mid.exiles} ({r_mid.elapsed_seconds:.2f}s) [PARITY OK]"
    )

    # 4c. Exact 7-HP Necromancer lethal test: Blue Necromancer at (7,7) surrounded by
    # 2 Yellow Skeletons (5+5=10 >= 7 HP, < 10 HP? No, let's put 1 Skeleton (5) + 2 Zombies (1+1) = 7 dmg!).
    st_lethal = make_initial_state(map_seed=303, random_map=True, bid=3, turn_cap=50, points_to_win=1)
    st_lethal.turn = 10
    st_lethal.side = 0
    st_lethal.spawn_locked = False
    b_necro = NECRO_START[10][1]
    b_nbs = list(NEIGHBORS[10][b_necro])
    # Clear Blue's adjacent zombies and place exact 7-damage Yellow attackers (5 + 1 + 1 = 7, < 10!).
    for nb in b_nbs:
        st_lethal.cells[nb] = 0
    st_lethal.cells[b_nbs[0]] = encode_cell(0, 2)  # Skeleton (5 dmg)
    st_lethal.cells[b_nbs[1]] = encode_cell(0, 1)  # Zombie (1 dmg)
    st_lethal.cells[b_nbs[2]] = encode_cell(0, 1)  # Zombie (1 dmg)
    r_lethal = u_player.play_turn(st_lethal)
    assert not r_lethal.anomalies, f"7-HP lethal anomalies: {r_lethal.anomalies}"
    assert r_lethal.next_state.winner == 1, (
        f"Version U failed to find exact 7-HP Necromancer lethal! "
        f"winner={r_lethal.next_state.winner}, moves={[format_move(m, 10) for m in r_lethal.pg_moves]}"
    )
    print(
        f"  7-HP Necromancer lethal (5+1+1=7 dmg): FOUND & WON in {len(r_lethal.pg_moves)} moves "
        f"({r_lethal.elapsed_seconds:.2f}s) [PARITY OK]"
    )

    print("=== [Self-Test 5/5] 2-Game Color-Swapped CPU-Only End-to-End Sanity Match ===")
    summaries: List[GameSummary] = []
    map_seed = 9001
    init_st = make_initial_state(
        map_seed=map_seed, random_map=True, bid=3, turn_cap=24, points_to_win=1
    )
    for g_idx in range(2):
        opp = GreedyLegalPlayer(seed=500 + g_idx, name="GreedyCPU")
        u_p = VersionUPlayer(time_limit=u_secs, strict_parity=True, name="VersionU")
        if g_idx == 0:
            y_p, b_p = u_p, opp
        else:
            y_p, b_p = opp, u_p
        summary = play_single_game(
            init_st,
            y_p,
            b_p,
            game_index=g_idx,
            pair_index=0,
            map_seed=map_seed,
            max_turns=60,
            verbose=verbose,
        )
        summaries.append(summary)
        print(
            f"  Game {g_idx}: Y={summary.yellow_name} vs B={summary.blue_name} -> "
            f"winner={summary.winner_name} ({summary.winner_color}, {summary.reason}) "
            f"turns={summary.turns} scores={summary.scores} nw={summary.final_nw} "
            f"anom={len(summary.anomalies)}"
        )
        assert not summary.anomalies, f"self-test game {g_idx} had anomalies: {summary.anomalies}"

    print_match_summary(summaries, "VersionU", "GreedyCPU")
    print("\nALL 5 SELF-TEST SUITES PASSED WITH ZERO ERRORS AND ZERO STATE DRIFT.")


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Head-to-head match adapter: Version U vs Playground board10 Rust engine."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only verification suite (wire parity, value/retaliation sanity, edge cases, 2-game match).",
    )
    p.add_argument(
        "--opponent",
        choices=("engine", "version-u", "greedy", "random"),
        default="engine",
        help="Opponent for Version U (default: engine).",
    )
    p.add_argument(
        "--engine-url",
        default=None,
        help="HTTP base URL of an already-running `minions-engine serve` (e.g. http://127.0.0.1:7107).",
    )
    p.add_argument(
        "--engine-bin",
        default=str(REPO_ROOT / "data/models/minions/board10/bin/minions-engine.cycle"),
        help="Path to `minions-engine` binary when using `--engine-net` to launch a managed server.",
    )
    p.add_argument(
        "--engine-net",
        default=None,
        help="Lattice net spec/dir to launch a managed `minions-engine serve` subprocess.",
    )
    p.add_argument("--engine-n1", type=int, default=800, help="Rust engine tier-1 visits per turn.")
    p.add_argument(
        "--engine-secs",
        type=float,
        default=0.0,
        help="Rust engine time limit per turn in seconds (0 = use --engine-n1 visits).",
    )
    p.add_argument("--engine-inflight", type=int, default=16, help="Rust engine tier-1 inflight visits.")
    p.add_argument(
        "--u-secs",
        type=float,
        default=2.0,
        help="Version U time limit per turn in seconds (minimum 1.0).",
    )
    p.add_argument(
        "--u-techline-order",
        default=",".join(DEFAULT_TECHLINE_ORDER),
        help=f"Comma-separated order of the 4 Playground tech units (default: {','.join(DEFAULT_TECHLINE_ORDER)}).",
    )
    p.add_argument("--games", type=int, default=10, help="Total number of games (paired color-swapped).")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for map generation.")
    p.add_argument(
        "--no-random-map",
        action="store_true",
        help="Use the fixed default 10x10 map (no water) instead of random symmetric water maps.",
    )
    p.add_argument(
        "--bid",
        type=int,
        default=START_MONEY_SECOND,
        help="Fixed opening gold handicap for Blue (negative gives Yellow; default: 3 = $0 Y / $3 B).",
    )
    p.add_argument(
        "--gold-mode",
        choices=("fixed", "even"),
        default="fixed",
        help="Opening gold mode: 'fixed' (use --bid) or 'even' (query engine /bid?mode=even per map).",
    )
    p.add_argument(
        "--turn-cap",
        type=int,
        default=50,
        help="Playground turn cap with board-points then net-worth adjudication (0 = no cap).",
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=400,
        help="Hard safety turn cap when --turn-cap 0 to prevent infinite games.",
    )
    p.add_argument(
        "--points-to-win",
        type=int,
        default=1,
        help="Board points required to win the match (e.g. 1, 2, or 3; default: 1).",
    )
    p.add_argument("--log-jsonl", default=None, help="Optional path to append compact per-game JSONL logs.")
    p.add_argument(
        "--no-strict-parity",
        action="store_true",
        help="Log parity mismatches as anomalies instead of raising an exception.",
    )
    p.add_argument("--verbose", action="store_true", help="Print per-turn move summaries.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tech_order = parse_techline_order(args.u_techline_order)

    if args.self_test:
        run_self_test(u_secs=max(1.0, args.u_secs), verbose=args.verbose)
        return 0

    if args.u_secs < 1.0:
        raise SystemExit("--u-secs must be >= 1.0 (Version U minimum turn budget)")
    if args.games < 1:
        raise SystemExit("--games must be >= 1")
    if args.points_to_win < 1 or args.points_to_win > 10:
        raise SystemExit("--points-to-win must be between 1 and 10")
    if args.turn_cap < 0 or args.turn_cap > 1000:
        raise SystemExit("--turn-cap must be 0 (no cap) or between 1 and 1000")

    managed_server: Optional[ManagedEngineServer] = None
    engine_url: Optional[str] = args.engine_url

    if args.opponent == "engine":
        if not engine_url and not args.engine_net:
            raise SystemExit(
                "Opponent is 'engine': pass --engine-url http://... or --engine-net <SPEC> "
                "(or use --opponent version-u / greedy / random for CPU-only testing)."
            )
        if not engine_url and args.engine_net:
            managed_server = ManagedEngineServer(
                args.engine_bin,
                args.engine_net,
                n1=args.engine_n1,
                inflight=args.engine_inflight,
            )

    def _run_with_url(resolved_url: Optional[str]) -> int:
        engine_player: Optional[RustEnginePlayer] = None
        if args.opponent == "engine":
            assert resolved_url is not None
            engine_player = RustEnginePlayer(
                resolved_url,
                n1=args.engine_n1,
                secs=args.engine_secs,
                inflight=args.engine_inflight,
                name="RustEngine",
            )
            st = engine_player.check_online()
            print(
                f"Connected to Rust engine at {resolved_url} "
                f"(boardN={st.get('boardN')}, n1={args.engine_n1}, secs={args.engine_secs}, "
                f"inflight={args.engine_inflight}, canBid={st.get('canBid')})",
                flush=True,
            )
        elif args.gold_mode == "even":
            raise SystemExit("--gold-mode even requires --opponent engine")

        rng = random.Random(args.seed)
        summaries: List[GameSummary] = []
        log_path = Path(args.log_jsonl) if args.log_jsonl else None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        pair_states: Dict[int, Tuple[Optional[int], PlaygroundState]] = {}

        for g_idx in range(args.games):
            pair_idx = g_idx // 2
            swap = (g_idx % 2) == 1

            if pair_idx not in pair_states:
                map_seed = None if args.no_random_map else rng.randrange(1, 2**31 - 1)
                init_bid = args.bid
                base_st = make_initial_state(
                    map_seed=map_seed,
                    random_map=not args.no_random_map,
                    bid=0 if args.gold_mode == "even" else init_bid,
                    turn_cap=args.turn_cap,
                    points_to_win=args.points_to_win,
                )
                if args.gold_mode == "even":
                    assert engine_player is not None
                    init_bid = engine_player.query_even_bid(base_st)
                    base_st = make_initial_state(
                        map_seed=map_seed,
                        random_map=not args.no_random_map,
                        bid=init_bid,
                        turn_cap=args.turn_cap,
                        points_to_win=args.points_to_win,
                    )
                pair_states[pair_idx] = (map_seed, base_st)

            map_seed, init_st = pair_states[pair_idx]

            u_p = VersionUPlayer(
                time_limit=args.u_secs,
                techline_order=tech_order,
                strict_parity=not args.no_strict_parity,
                name="VersionU",
            )
            if args.opponent == "engine":
                assert engine_player is not None
                opp_p: Any = engine_player
                primary_name, opp_name = engine_player.name, u_p.name
                # Game 0 of pair: RustEngine=Yellow vs VersionU=Blue; Game 1: swapped.
                y_p, b_p = (u_p, opp_p) if swap else (opp_p, u_p)
            elif args.opponent == "version-u":
                opp_p = VersionUPlayer(
                    time_limit=args.u_secs,
                    techline_order=tech_order,
                    strict_parity=not args.no_strict_parity,
                    name="VersionU-B",
                )
                primary_name, opp_name = u_p.name, opp_p.name
                y_p, b_p = (opp_p, u_p) if swap else (u_p, opp_p)
            else:
                opp_p = GreedyLegalPlayer(
                    seed=args.seed * 1000 + g_idx,
                    random_mode=(args.opponent == "random"),
                    name="RandomCPU" if args.opponent == "random" else "GreedyCPU",
                )
                primary_name, opp_name = u_p.name, opp_p.name
                y_p, b_p = (opp_p, u_p) if swap else (u_p, opp_p)

            summary = play_single_game(
                init_st,
                y_p,
                b_p,
                game_index=g_idx,
                pair_index=pair_idx,
                map_seed=map_seed,
                max_turns=args.max_turns,
                verbose=args.verbose,
            )
            summaries.append(summary)

            print(
                f"[G{g_idx + 1:02d}/{args.games:02d} P{pair_idx + 1}] "
                f"seed={map_seed} bid={summary.bid:+d} | "
                f"Y={summary.yellow_name} vs B={summary.blue_name} -> "
                f"{summary.winner_name} ({summary.winner_color}, {summary.reason}) | "
                f"T={summary.turns} score={summary.scores[0]}-{summary.scores[1]} "
                f"nw={summary.final_nw[0]}/{summary.final_nw[1]} "
                f"u={summary.u_total_s / max(1, summary.u_turns):.2f}s/t "
                f"anom={len(summary.anomalies)}",
                flush=True,
            )

            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")

        print_match_summary(summaries, primary_name, opp_name)
        return 0

    if managed_server is not None:
        with managed_server as url:
            return _run_with_url(url)
    return _run_with_url(engine_url)


if __name__ == "__main__":
    raise SystemExit(main())
