#!/usr/bin/env python3
"""Spell Era Wave 3 — 1,000+-Case `minions-python` Differential Fuzz Harness (`test_spells_wave3_diff.py`).

Tests all 26 Wave-3 spells (12 Wave 1 + 7 Cat 3 + 6 Cat 2b: `normalize`, `firestorm`,
`earthquake`, `flood`, `whirlwind`, `terraform` + `blockade`), native `spawn_terrain`
(`ghost`, `haunt`, `void`, `cerberus`, `NECRO_TERRAIN`), `PickNecro(7)` selection-turn ban (E8),
all 4 terrain entry filters with live effective stats, E1-E8 edge cases, Opus R4 same-hex
`Blockade` + `Terrain`, `move`, `attack`, `buy`, `spawn`, `exile`, `discard`, and 300+ negative
rejection probes (`RuleError` <-> Rust `!Minions::is_legal`) live against `<rust-bin> spell-diff`!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave3_diff.py --cases 1000 --rust-bin target/debug/minions-engine
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave3_diff.py
"""

import argparse
import json
import os
import random
import subprocess
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_MINIONS_PY_CANDIDATES = (
    os.path.abspath(os.path.join(_THIS_DIR, "..", "minions-python")),
    "/home/matir/playground/minions-python",
)
_MINIONS_PY_ROOT = next(
    (p for p in _MINIONS_PY_CANDIDATES if os.path.isdir(os.path.join(p, "minions", "rules"))),
    None,
)
if _MINIONS_PY_ROOT is not None and _MINIONS_PY_ROOT not in sys.path:
    sys.path.insert(0, _MINIONS_PY_ROOT)

WAVE1_NAMES = (
    "shield",
    "protection",
    "persistent",
    "weaken",
    "nerf",
    "ray_of_enfeeblement",
    "freeze_ray",
    "lumbering",
    "shackle",
    "wing_clip",
    "drain",
    "mana_well",
)
CAT3_NAMES = (
    "reposition",
    "portal",
    "retreat",
    "spawn",
    "lesser_spawn",
    "farspawn",
    "raise_zombie",
)
CAT2B_NAMES = (
    "normalize",
    "firestorm",
    "earthquake",
    "flood",
    "whirlwind",
    "terraform",
)
TERRAIN_SPELLS = ("firestorm", "earthquake", "flood", "whirlwind")
WAVE3_NEW_NAMES = CAT2B_NAMES + ("blockade",)
WAVE3_NAMES = WAVE1_NAMES + CAT3_NAMES + WAVE3_NEW_NAMES

FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent")
ENEMY_DUR_NAMES = ("weaken", "nerf", "ray_of_enfeeblement", "freeze_ray", "lumbering", "shackle", "wing_clip")
GLOBAL_W1_NAMES = ("drain", "mana_well")

# Representative Wave-3 roster including all 4 native terrain spawners
# (ghost=flood, haunt=earthquake, void=whirlwind, cerberus=firestorm) + keywords.
ROSTER_IDS = ("warg", "ghost", "haunt", "void", "cerberus", "serpent", "gargoyle", "specter", "lich")


def _hex_dist(h1: str, h2: str) -> int:
    q1, r1 = map(int, h1.split(","))
    q2, r2 = map(int, h2.split(","))
    dq = q2 - q1
    dr = r2 - r1
    return max(abs(dq), abs(dr), abs(dq - dr))


def _hex_neighbors(h: str):
    q, r = map(int, h.split(","))
    out = []
    for dq, dr in ((-1, 0), (-1, -1), (0, -1), (1, 0), (1, 1), (0, 1)):
        nq, nr = q + dq, r + dr
        if 0 <= nq < 10 and 0 <= nr < 10:
            out.append(f"{nq},{nr}")
    return out


def _hex_ball(h: str, radius: int):
    q0, r0 = map(int, h.split(","))
    out = []
    for q in range(max(0, q0 - radius), min(10, q0 + radius + 1)):
        for r in range(max(0, r0 - radius), min(10, r0 + radius + 1)):
            cand = f"{q},{r}"
            d = _hex_dist(h, cand)
            if 1 <= d <= radius:
                out.append(cand)
    return out


def _template_dict(tpl) -> dict:
    return {
        "cost": int(tpl.cost),
        "rebate": int(tpl.rebate),
        "attack": tpl.attack,
        "defense": int(tpl.defense),
        "speed": int(tpl.speed),
        "range": int(tpl.range),
        "flying": bool(tpl.flying),
        "lumbering": bool(tpl.lumbering),
        "persistent": bool(tpl.persistent),
        "spawn": bool(tpl.spawn),
        "flurry": bool(tpl.flurry),
        "blink": bool(tpl.blink),
        "ward": int(tpl.ward),
        "terrain_spawn": list(tpl.terrain_spawn),
    }


def _snapshot_python_board(game, board) -> dict:
    units_snap = {}
    for uid, u in sorted(board.units.items()):
        st = game.unit_stats(u)
        units_snap[u.hex] = {
            "id": uid,
            "template_id": u.template_id,
            "team": u.team,
            "damage": int(u.damage),
            "necromancer_type": u.necromancer_type,
            "defense": int(st["defense"]),
            "attack": st["attack"],
            "ward": int(st["ward"]),
            "speed": int(st["speed"]),
            "range": int(st["range"]),
            "flying": bool(st["flying"]),
            "lumbering": bool(st["lumbering"]),
            "persistent": bool(st["persistent"]),
            "spawn": bool(st["spawn"]),
            "exhausted": bool(u.exhausted),
            "attacked": bool(u.attacked),
            "moved": bool(u.moved),
        }
    terrain_snap = {t: board.terrain.get(t) for t in TERRAIN_SPELLS}
    blockades_snap = {c: sorted(board.blockades.get(c, [])) for c in ("yellow", "blue")}
    return {
        "turn": game.turn,
        "turn_number": int(game.turn_number),
        "spawn_locked": {c: bool(board.spawn_locked.get(c, False)) for c in ("yellow", "blue")},
        "water": sorted(f"{h.q},{h.r}" for h in board.map.water),
        "graveyards": sorted(f"{h.q},{h.r}" for h in board.map.graveyards),
        "terrain": terrain_snap,
        "blockades": blockades_snap,
        "money": {c: int(game.teams[c].souls) for c in ("yellow", "blue")},
        "reinforcements": {c: sorted(board.reinforcements[c]) for c in ("yellow", "blue")},
        "mana": {c: int(board.mana[c]) for c in ("yellow", "blue")},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in ("yellow", "blue")},
        "mana_drains": {c: int(board.mana_drains[c]) for c in ("yellow", "blue")},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in ("yellow", "blue")},
        "units": units_snap,
    }


def _setup_base_game(
    seed: int,
    adv_necro: bool = False,
    spawn_locked_yellow: bool = False,
    fixed_water=None,
    fixed_graveyards=None,
):
    from minions.rules import game as G
    from minions.rules import units as U
    from minions.rules.spells import SPELLS

    game = G.create_game(1, seed=seed, advanced_necromancers=adv_necro)
    board = game.boards[0]
    board.spawn_locked["yellow"] = bool(spawn_locked_yellow)
    board.spawn_locked["blue"] = False
    if fixed_water is not None:
        board.map.water = {G.Hex(q, r) for q, r in fixed_water}
    if fixed_graveyards is not None:
        board.map.graveyards = {G.Hex(q, r) for q, r in fixed_graveyards}

    existing_by_id = {u.id: u for u in U.EXISTING_UNITS}
    templates = {}
    for tid in ROSTER_IDS:
        tpl = existing_by_id[tid]
        game.unit_catalog[tid] = tpl
        game.teams["yellow"].researched[tid] = 1
        game.teams["blue"].researched[tid] = 1
        templates[tid] = _template_dict(tpl)

    w3_deck = [sp for sp in WAVE3_NAMES for _ in range(SPELLS[sp].count)]
    rng_d = random.Random(seed ^ 0x55AA33)
    for col in ("yellow", "blue"):
        d = list(w3_deck)
        rng_d.shuffle(d)
        game.teams[col].deck = d

    return game, board, templates


def _cast_py(game, col: str, card_id: str, payload: dict):
    """Execute cast_spell via human reducer (`ai_version=None`)."""
    from minions.rules import game as G

    G.apply_action(
        game,
        col,
        "cast_spell",
        {"board": 0, "cardId": card_id, **payload},
        clear_redo=False,
        record_undo=False,
        ai_version=None,
    )


def _assert_py_reject(fn, label: str):
    from minions.rules import game as G

    try:
        fn()
    except G.RuleError:
        return
    raise AssertionError(f"minions-python ACCEPTED expected-illegal action: {label}")


def _find_card(board, col: str, spell_id: str):
    return next((c for c in board.spells[col] if c["spellId"] == spell_id), None)


def _finish_turn_py(game, board, col: str, actions: list, turn_records: list):
    from minions.rules import game as G
    from minions.rules.spells import make_card

    while board.mana[col] < 0 and (-board.mana[col]) > len(board.spells[col]):
        board.spells[col].append(make_card("shield"))
    capture = {}
    G.end_turn(game, col, ai_n_capture=capture)
    turn_records.append({
        "mover": col,
        "actions": actions,
        "manaDebtDiscards": capture.get("manaDebtDiscards", []),
        "turnSpellDraws": capture.get("turnSpellDraws", []),
        "post_turn_snapshot": _snapshot_python_board(game, board),
    })


def generate_targeted_edge_cases() -> list:
    """7 deterministic adversarial cases covering E1-E8 and Opus R4 same-hex Blockade+Terrain."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    cases = []

    # ── Case 0: All 4 terrain entry filters with live effective stats + E3 staying on terrain ──
    # Firestorm (def>=4 via Protection), Earthquake (spd>=2, Shackle E3 stay/leave),
    # Flood (flying, WingClip block), Whirlwind (persistent via Persistent, E3 stay after expiry).
    game, board, templates = _setup_base_game(seed=93000, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")       # def=1, spd=3, !fly, !pers
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "5,2")       # def=1, spd=3, !fly, !pers
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "2,6")        # def=4, spd=1, fly, pers
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "5,6")       # def=7, spd=1, fly
    board.units["bw"] = G.UnitInstance("bw", "warg", "blue", "7,5")           # def=1, spd=3
    board.terrain["firestorm"] = "2,3"   # adj to yw1(2,2)
    board.terrain["whirlwind"] = "5,3"   # adj to yw2(5,2)
    board.terrain["earthquake"] = "6,5"  # adj to bw(7,5) & bg(5,6)
    board.terrain["flood"] = "3,6"       # adj to yg(2,6)
    board.spells["yellow"] = [make_card("protection"), make_card("persistent"), make_card("reposition"), make_card("raise_zombie")]
    board.spells["blue"] = [make_card("shackle"), make_card("wing_clip")]
    board.reinforcements["yellow"] = ["warg", "ghost"]
    board.reinforcements["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []

    # Turn 0 (Yellow):
    acts0 = []
    # Warg(def=1) cannot enter Firestorm(2,3) before Protection
    _assert_py_reject(lambda: G.move_unit(game, "yellow", 0, "yw1", 2, 3), "warg def=1 into firestorm")
    acts0.append({"kind": "reject", "action": {"kind": "move", "from_hex": "2,2", "to_hex": "2,3"}})
    # Cast Protection on yw1 -> def=4 unlocks Firestorm!
    c_prot = _find_card(board, "yellow", "protection")
    _cast_py(game, "yellow", c_prot["cardId"], {"targetId": "yw1"})
    acts0.append({"kind": "cast", "spell": "protection", "target_hex": "2,2", "mana_after": int(board.mana["yellow"])})
    G.move_unit(game, "yellow", 0, "yw1", 2, 3)
    acts0.append({"kind": "move", "from_hex": "2,2", "to_hex": "2,3", "snapshot": _snapshot_python_board(game, board)})

    # Warg2(!pers) cannot enter Whirlwind(5,3) before Persistent
    _assert_py_reject(lambda: G.move_unit(game, "yellow", 0, "yw2", 5, 3), "warg !pers into whirlwind")
    acts0.append({"kind": "reject", "action": {"kind": "move", "from_hex": "5,2", "to_hex": "5,3"}})
    # Cast Persistent on yw2 -> unlocks Whirlwind!
    c_pers = _find_card(board, "yellow", "persistent")
    _cast_py(game, "yellow", c_pers["cardId"], {"targetId": "yw2"})
    acts0.append({"kind": "cast", "spell": "persistent", "target_hex": "5,2", "mana_after": int(board.mana["yellow"])})
    G.move_unit(game, "yellow", 0, "yw2", 5, 3)
    acts0.append({"kind": "move", "from_hex": "5,2", "to_hex": "5,3", "snapshot": _snapshot_python_board(game, board)})

    # E6: RaiseZombie rejected on Flood(3,6)
    c_rz = _find_card(board, "yellow", "raise_zombie")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yg", "q": 3, "r": 6}), "raise_zombie on flood")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "2,6", "target2_hex": "3,6"}})

    # Ghost enters Flood(3,6)
    G.move_unit(game, "yellow", 0, "yg", 3, 6)
    acts0.append({"kind": "move", "from_hex": "2,6", "to_hex": "3,6"})
    _finish_turn_py(game, board, "yellow", acts0, turns)

    # Turn 1 (Blue):
    acts1 = []
    # Blue Gargoyle (spd=1) cannot enter Earthquake(6,5)
    _assert_py_reject(lambda: G.move_unit(game, "blue", 0, "bg", 6, 5), "gargoyle spd=1 into earthquake")
    acts1.append({"kind": "reject", "action": {"kind": "move", "from_hex": "5,6", "to_hex": "6,5"}})
    # Blue Warg (spd=3) enters Earthquake(6,5)
    G.move_unit(game, "blue", 0, "bw", 6, 5)
    acts1.append({"kind": "move", "from_hex": "7,5", "to_hex": "6,5"})
    # Blue Shackles Yellow Warg yw1 (now on Firestorm(2,3)) — E3: stays legally!
    c_sh = _find_card(board, "blue", "shackle")
    _cast_py(game, "blue", c_sh["cardId"], {"targetId": "yw1"})
    acts1.append({"kind": "cast", "spell": "shackle", "target_hex": "2,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts1, turns)

    # Turn 2 (Yellow): Protection & Persistent expired! yw1 (def=1) is on Firestorm(2,3), yw2 (!pers) is on Whirlwind(5,3) (E3).
    # Both stay legally and CAN step off their terrain onto plain hexes!
    acts2 = []
    G.move_unit(game, "yellow", 0, "yw1", 2, 2)
    acts2.append({"kind": "move", "from_hex": "2,3", "to_hex": "2,2", "snapshot": _snapshot_python_board(game, board)})
    G.move_unit(game, "yellow", 0, "yw2", 5, 2)
    acts2.append({"kind": "move", "from_hex": "5,3", "to_hex": "5,2", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts2, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93000,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 1: Blockade (blocks flying pass-through & landing, spawns, RaiseZombie, Reposition;
    #    allows ranged attack & Farspawn over it; expires at caster's next turn start!) ──
    game, board, templates = _setup_base_game(seed=93001, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ysp"] = G.UnitInstance("ysp", "specter", "yellow", "3,3")   # flying, speed=2
    board.units["yl"] = G.UnitInstance("yl", "lich", "yellow", "2,2")        # range=2, dist 2 to bsp(2,4) over (2,3)
    board.units["yserp"] = G.UnitInstance("yserp", "serpent", "yellow", "1,2")  # spawn=True
    board.units["be"] = G.UnitInstance("be", "gargoyle", "blue", "3,4")      # dist 2 from yl(3,2) across (3,3)
    board.units["bsp"] = G.UnitInstance("bsp", "specter", "blue", "2,4")     # flying speed=2
    # Surround (3,3) so we can blockade (2,3) and test flying pass-through & landing
    board.spells["yellow"] = [
        make_card("blockade"),
        make_card("blockade"),
        make_card("farspawn"),
        make_card("raise_zombie"),
        make_card("reposition"),
    ]
    board.spells["blue"] = []
    board.reinforcements["yellow"] = ["warg", "ghost"]
    board.reinforcements["blue"] = ["ghost"]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    acts0 = []
    # Yellow casts Blockade on (2,3) (adj to ysp(3,3), yl(3,2), yserp(1,2))
    c_blk = _find_card(board, "yellow", "blockade")
    _cast_py(game, "yellow", c_blk["cardId"], {"q": 2, "r": 3})
    acts0.append({"kind": "cast", "spell": "blockade", "target_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Duplicate blockade on (2,3) rejected
    c_blk2 = _find_card(board, "yellow", "blockade")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_blk2["cardId"], {"q": 2, "r": 3}), "duplicate blockade")
    acts0.append({"kind": "reject", "action": {"kind": "cast", "spell": "blockade", "target_hex": "2,3"}})
    # Blockade on (4,3) too, plus check flying Specter cannot land on (2,3)
    _assert_py_reject(lambda: G.move_unit(game, "yellow", 0, "ysp", 2, 3), "flying specter into blockade")
    acts0.append({"kind": "reject", "action": {"kind": "move", "from_hex": "3,3", "to_hex": "2,3"}})
    # Reposition onto blockaded (2,3) rejected
    c_rep = _find_card(board, "yellow", "reposition")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "ysp", "q": 2, "r": 3}), "reposition into blockade")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "reposition", "target_hex": "3,3", "target2_hex": "2,3"}})
    # RaiseZombie onto blockaded (2,3) rejected
    c_rz = _find_card(board, "yellow", "raise_zombie")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "ysp", "q": 2, "r": 3}), "raise_zombie on blockade")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "3,3", "target2_hex": "2,3"}})
    # E7: Ranged attack OVER blockaded hex (2,3) from yl(2,2) -> bsp(2,4) (dist=2) SUCCEEDS!
    G.attack_unit(game, "yellow", 0, "yl", "bsp")
    acts0.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,4", "snapshot": _snapshot_python_board(game, board)})
    # Enter PHASE_SPAWN: Spawn onto blockaded (2,3) rejected, but Farspawn dist-2 OVER (2,3) from yserp(1,2) -> (3,4) blocked by unit -> (2,4) empty after kill!
    acts0.append({"kind": "end_phase"})
    _assert_py_reject(lambda: G.spawn_reinforcement(game, "yellow", 0, None, "ghost", 2, 3), "spawn ghost on blockade")
    acts0.append({"kind": "reject", "action": {"kind": "spawn", "template_id": "ghost", "at_hex": "2,3"}})
    c_fs = _find_card(board, "yellow", "farspawn")
    _cast_py(game, "yellow", c_fs["cardId"], {"targetId": "yserp"})
    acts0.append({"kind": "cast", "spell": "farspawn", "target_hex": "1,2", "mana_after": int(board.mana["yellow"])})
    # Spawn Warg at (2,4) (dist 2 from yserp(1,2), hopping over blockaded (2,3)) -> SUCCEEDS (E7)!
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 2, 4)
    acts0.append({"kind": "spawn", "template_id": "warg", "at_hex": "2,4", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)

    # Turn 1 (Blue): Yellow's blockade on (2,3) MUST still be active!
    acts1 = []
    # Blue Gargoyle (3,4) flying cannot enter blockaded (2,3)
    _assert_py_reject(lambda: G.move_unit(game, "blue", 0, "be", 2, 3), "blue flying into yellow blockade")
    acts1.append({"kind": "reject", "action": {"kind": "move", "from_hex": "3,4", "to_hex": "2,3"}})
    _finish_turn_py(game, board, "blue", acts1, turns)

    # Turn 2 (Yellow): Yellow's blockade on (2,3) MUST have expired at start of Yellow's turn!
    acts2 = []
    G.move_unit(game, "yellow", 0, "ysp", 2, 3)
    acts2.append({"kind": "move", "from_hex": "3,3", "to_hex": "2,3", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts2, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93001,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 2: E1 Asymmetry, E2 self-relocation, Opus R4 same-hex Blockade + Terrain ──
    game, board, templates = _setup_base_game(seed=93002, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "4,4")  # native Flood
    board.spells["yellow"] = [
        make_card("blockade"),
        make_card("blockade"),
        make_card("firestorm"),
        make_card("normalize"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts0 = []
    # 1. Blockade on (4,5) -> SUCCEEDS
    c_b1 = _find_card(board, "yellow", "blockade")
    _cast_py(game, "yellow", c_b1["cardId"], {"q": 4, "r": 5})
    acts0.append({"kind": "cast", "spell": "blockade", "target_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # 2. E1 / Opus R4: Native Flood ONTO blockaded (4,5) -> SUCCEEDS (both coexist)!
    G.spawn_terrain(game, "yellow", 0, "yg", "flood", 4, 5)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "4,4", "terrain": "flood", "dest_hex": "4,5", "snapshot": _snapshot_python_board(game, board)})
    # 3. E2: Self-relocation of Flood onto (4,5) -> REJECTED!
    _assert_py_reject(lambda: G.spawn_terrain(game, "yellow", 0, "yg", "flood", 4, 5), "self-relocate flood")
    acts0.append({"kind": "reject", "action": {"kind": "spawn_terrain", "unit_hex": "4,4", "terrain": "flood", "dest_hex": "4,5"}})
    # 4. Relocate Flood to (5,4) -> atomically vacates (4,5) while Blockade stays on (4,5)!
    G.spawn_terrain(game, "yellow", 0, "yg", "flood", 5, 4)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "4,4", "terrain": "flood", "dest_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})
    # 5. E1 asymmetry: Blockade ONTO terrain hex (5,4) -> REJECTED!
    c_b2 = _find_card(board, "yellow", "blockade")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_b2["cardId"], {"q": 5, "r": 4}), "blockade on terrain hex")
    acts0.append({"kind": "reject", "action": {"kind": "cast", "spell": "blockade", "target_hex": "5,4"}})
    # 6. Firestorm spell ONTO blockaded (4,5) -> SUCCEEDS, then Normalize (4,5) removes Firestorm leaving Blockade!
    c_fs = _find_card(board, "yellow", "firestorm")
    _cast_py(game, "yellow", c_fs["cardId"], {"targetId": "yg", "q": 4, "r": 5})
    acts0.append({"kind": "cast2", "spell": "firestorm", "target_hex": "4,4", "target2_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_norm = _find_card(board, "yellow", "normalize")
    _cast_py(game, "yellow", c_norm["cardId"], {"q": 4, "r": 5})
    acts0.append({"kind": "cast", "spell": "normalize", "target_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93002,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 3: E4 WingClip rejected on terrain, accepted immediately after Normalize Cantrip ──
    game, board, templates = _setup_base_game(seed=93003, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "4,4")  # flying, ward=1, def=7
    board.terrain["firestorm"] = "4,4"
    board.spells["yellow"] = [make_card("wing_clip"), make_card("normalize")]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts0 = []
    # WingClip on bg standing on Firestorm -> REJECTED (E4)
    c_wc = _find_card(board, "yellow", "wing_clip")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bg"}), "wing_clip on terrain")
    acts0.append({"kind": "reject", "action": {"kind": "cast", "spell": "wing_clip", "target_hex": "4,4"}})
    # Normalize on empty hex (3,3) -> REJECTED
    c_nm = _find_card(board, "yellow", "normalize")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_nm["cardId"], {"q": 3, "r": 3}), "normalize on empty hex")
    acts0.append({"kind": "reject", "action": {"kind": "cast", "spell": "normalize", "target_hex": "3,3"}})
    # Normalize on (4,4) -> Cantrip +1M, removes Firestorm!
    _cast_py(game, "yellow", c_nm["cardId"], {"q": 4, "r": 4})
    acts0.append({"kind": "cast", "spell": "normalize", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Now WingClip on bg -> SUCCEEDS (Cantrip +1M + previous +1M - ward 1 = +1M)!
    _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bg"})
    acts0.append({"kind": "cast", "spell": "wing_clip", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93003,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 4: Terraform with friendly minion, friendly Necro, enemy Necro (ward=0),
    #    enemy warded Gargoyle (ward=1), and ManaWell waiving enemy Ward! ──
    game, board, templates = _setup_base_game(seed=93004, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,3")
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "5,5")  # ward=1
    board.spells["yellow"] = [make_card("terraform"), make_card("mana_well")]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts0 = []
    # Without ManaWell: mana=0, rem_cards=1, Terraform on warded bg costs 1+1=2 -> -2 < -1 -> REJECTED!
    c_tf = _find_card(board, "yellow", "terraform")
    _assert_py_reject(
        lambda: _cast_py(game, "yellow", c_tf["cardId"], {"targetId": "bg", "terrain": "earthquake", "q": 5, "r": 6}),
        "terraform warded enemy unaffordable",
    )
    acts0.append({"kind": "reject", "action": {"kind": "cast3", "spell": "terraform", "target_hex": "5,5", "target2_hex": "5,6", "terrain": "earthquake"}})
    # Cast ManaWell -> inf_mana=True waives both sorcery cost AND enemy Ward!
    c_mw = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw["cardId"], {})
    acts0.append({"kind": "cast", "spell": "mana_well", "target_hex": None, "mana_after": int(board.mana["yellow"])})
    _cast_py(game, "yellow", c_tf["cardId"], {"targetId": "bg", "terrain": "earthquake", "q": 5, "r": 6})
    acts0.append({"kind": "cast3", "spell": "terraform", "target_hex": "5,5", "target2_hex": "5,6", "terrain": "earthquake", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93004,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 5: Terraform anchors (friendly minion, friendly Necro, enemy Necro ward=0, exhausted rejected)
    #    + all 4 native terrain spawners (ghost/haunt/void/cerberus) unlimited relocations ──
    game, board, templates = _setup_base_game(seed=93005, adv_necro=False, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "2,2")       # Flood
    board.units["yh"] = G.UnitInstance("yh", "haunt", "yellow", "2,6")       # Earthquake
    board.units["yv"] = G.UnitInstance("yv", "void", "yellow", "6,2")        # Whirlwind
    board.units["yc"] = G.UnitInstance("yc", "cerberus", "yellow", "6,6")    # Firestorm
    board.units["yex"] = G.UnitInstance("yex", "ghost", "yellow", "4,4")
    board.units["yex"].exhausted = True
    board.spells["yellow"] = [
        make_card("terraform"),
        make_card("terraform"),
        make_card("shield"),
        make_card("shield"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts0 = []
    # Wrong terrain for ghost -> REJECTED
    _assert_py_reject(lambda: G.spawn_terrain(game, "yellow", 0, "yg", "firestorm", 2, 3), "ghost wrong terrain")
    acts0.append({"kind": "reject", "action": {"kind": "spawn_terrain", "unit_hex": "2,2", "terrain": "firestorm", "dest_hex": "2,3"}})
    # Exhausted ghost -> REJECTED
    _assert_py_reject(lambda: G.spawn_terrain(game, "yellow", 0, "yex", "flood", 4, 5), "exhausted ghost native")
    acts0.append({"kind": "reject", "action": {"kind": "spawn_terrain", "unit_hex": "4,4", "terrain": "flood", "dest_hex": "4,5"}})
    # All 4 native spawners place + ghost relocates Flood twice in same turn!
    G.spawn_terrain(game, "yellow", 0, "yg", "flood", 2, 3)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "2,2", "terrain": "flood", "dest_hex": "2,3"})
    G.spawn_terrain(game, "yellow", 0, "yg", "flood", 3, 2)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "2,2", "terrain": "flood", "dest_hex": "3,2"})
    G.spawn_terrain(game, "yellow", 0, "yh", "earthquake", 2, 7)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "2,6", "terrain": "earthquake", "dest_hex": "2,7"})
    G.spawn_terrain(game, "yellow", 0, "yv", "whirlwind", 6, 3)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "6,2", "terrain": "whirlwind", "dest_hex": "6,3"})
    G.spawn_terrain(game, "yellow", 0, "yc", "firestorm", 6, 7)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "6,6", "terrain": "firestorm", "dest_hex": "6,7", "snapshot": _snapshot_python_board(game, board)})
    # Terraform anchored on friendly Necro (0,0) -> (1,0), cost 1
    c_tf1 = _find_card(board, "yellow", "terraform")
    _cast_py(game, "yellow", c_tf1["cardId"], {"targetId": "yn", "terrain": "firestorm", "q": 1, "r": 0})
    acts0.append({"kind": "cast3", "spell": "terraform", "target_hex": "0,0", "target2_hex": "1,0", "terrain": "firestorm", "mana_after": int(board.mana["yellow"])})
    # Terraform anchored on enemy Necro (9,9) -> (8,9), ward=0, cost 1 (mana=-2, rem_cards=2 -> legal!)
    c_tf2 = _find_card(board, "yellow", "terraform")
    _cast_py(game, "yellow", c_tf2["cardId"], {"targetId": "bn", "terrain": "whirlwind", "q": 8, "r": 9})
    acts0.append({"kind": "cast3", "spell": "terraform", "target_hex": "9,9", "target2_hex": "8,9", "terrain": "whirlwind", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93005,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 6: E8 NECRO_TERRAIN selection-turn ban (PickNecro(7) bans native only, allows spell,
    #    allows Ghost native on same turn, unlocks NECRO_TERRAIN native on next turn!) ──
    game, board, templates = _setup_base_game(seed=93006, adv_necro=True, spawn_locked_yellow=False, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    yn = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    yn.necromancer_type = "basic"
    bn = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    bn.necromancer_type = "basic"
    board.units["yn"] = yn
    board.units["bn"] = bn
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "3,3")
    board.necromancer_selection_pending = {"yellow": True, "blue": False}
    board.used_necromancer_types = {"yellow": [], "blue": []}
    board.spells["yellow"] = [make_card("firestorm")]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    init_snap["necro_pick_pending"] = {"yellow": True, "blue": False}
    init_snap["necros_used"] = {"yellow": 0, "blue": 0}
    turns = []

    acts0 = []
    G.cycle_necromancer(game, "yellow", 0, "terrain")
    acts0.append({"kind": "pick_necro", "necro": "terrain", "snapshot": _snapshot_python_board(game, board)})
    # E8: Native SpawnTerrain from NECRO_TERRAIN rejected on selection turn!
    _assert_py_reject(lambda: G.spawn_terrain(game, "yellow", 0, "yn", "earthquake", 1, 0), "NECRO_TERRAIN native on pick turn")
    acts0.append({"kind": "reject", "action": {"kind": "spawn_terrain", "unit_hex": "0,0", "terrain": "earthquake", "dest_hex": "1,0"}})
    # Terrain SPELL anchored on NECRO_TERRAIN SUCCEEDS on selection turn!
    c_fs = _find_card(board, "yellow", "firestorm")
    _cast_py(game, "yellow", c_fs["cardId"], {"targetId": "yn", "q": 1, "r": 0})
    acts0.append({"kind": "cast2", "spell": "firestorm", "target_hex": "0,0", "target2_hex": "1,0", "mana_after": int(board.mana["yellow"])})
    # Native SpawnTerrain from Ghost SUCCEEDS on same turn!
    G.spawn_terrain(game, "yellow", 0, "yg", "flood", 3, 4)
    acts0.append({"kind": "spawn_terrain", "unit_hex": "3,3", "terrain": "flood", "dest_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)

    # Blue passes turn
    _finish_turn_py(game, board, "blue", [], turns)

    # Turn 2 (Yellow): NECRO_TERRAIN native SpawnTerrain for ALL 4 terrains now SUCCEEDS!
    acts2 = []
    G.spawn_terrain(game, "yellow", 0, "yn", "earthquake", 0, 1)
    acts2.append({"kind": "spawn_terrain", "unit_hex": "0,0", "terrain": "earthquake", "dest_hex": "0,1"})
    G.spawn_terrain(game, "yellow", 0, "yn", "whirlwind", 1, 1)
    acts2.append({"kind": "spawn_terrain", "unit_hex": "0,0", "terrain": "whirlwind", "dest_hex": "1,1", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts2, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 3,
        "seed": 93006,
        "advanced_necromancers": True,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    return cases


def generate_random_wave3_case(case_id: int, rng: random.Random) -> dict:
    """Randomized 2-turn Wave-3 differential case covering all 26/26 spells + native terrain + rejects."""
    from minions.rules import game as G
    from minions.rules.spells import SPELLS, make_card

    seed = rng.randint(1, 2**31 - 1)
    use_adv_necro = rng.random() < 0.35
    spawn_locked_y = rng.random() < 0.15

    # Small random water patch away from corners
    all_mid = [
        (q, r)
        for q in range(1, 9)
        for r in range(1, 9)
        if (q, r) not in {(0, 0), (9, 9)}
    ]
    n_water = rng.randint(0, 4)
    water_coords = rng.sample(all_mid, n_water)
    water_set = {f"{q},{r}" for q, r in water_coords}

    game, board, templates = _setup_base_game(
        seed=seed,
        adv_necro=use_adv_necro,
        spawn_locked_yellow=spawn_locked_y,
        fixed_water=water_coords,
    )
    gy_set = {f"{h.q},{h.r}" for h in board.map.graveyards}

    # Configure Necromancers (incl. mana & terrain when adv_necro is on)
    necro_pool = ["arcane", "zombie", "deadly", "ranged", "flurry", "mounted", "mana", "terrain"]
    necro_setup = {}
    board.units.clear()
    for col, nhex in (("yellow", "0,0"), ("blue", "9,9")):
        nt = rng.choice(necro_pool) if use_adv_necro else "basic"
        necro_setup[col] = nt
        u = G.UnitInstance(f"{col[0]}n", "necromancer", col, nhex)
        u.necromancer_type = nt
        u.advanced_selected_team_turn = None
        board.units[u.id] = u

    # Place 3-5 minions per side in a contested middle zone so combat, spells, terrains & blockades interact!
    occupied = {"0,0", "9,9"}
    mid_hexes = [f"{q},{r}" for q in range(2, 8) for r in range(2, 8)]
    rng.shuffle(mid_hexes)
    uid_ctr = 0
    for col in ("yellow", "blue"):
        n_m = rng.randint(3, 5)
        for _ in range(n_m):
            tid = rng.choice(ROSTER_IDS)
            tpl = game.template(tid)
            placed = False
            for h in mid_hexes:
                if h in occupied:
                    continue
                if h in water_set and not tpl.flying:
                    continue
                occupied.add(h)
                uid_ctr += 1
                u = G.UnitInstance(f"u{uid_ctr}", tid, col, h)
                board.units[u.id] = u
                placed = True
                break
            if not placed:
                break

    # Seed 0-2 initial singleton terrains on empty plain hexes (never water/gy/unit)
    plain_empty = [
        f"{q},{r}"
        for q in range(1, 9)
        for r in range(1, 9)
        if f"{q},{r}" not in occupied and f"{q},{r}" not in water_set and f"{q},{r}" not in gy_set
    ]
    rng.shuffle(plain_empty)
    n_init_t = rng.randint(0, 2)
    for t_name in rng.sample(TERRAIN_SPELLS, n_init_t):
        if plain_empty:
            board.terrain[t_name] = plain_empty.pop()

    # Occasional initial blockade on an empty plain hex (possibly coexisting with a terrain per E1!)
    if rng.random() < 0.25 and plain_empty:
        blk_owner = rng.choice(("yellow", "blue"))
        board.blockades[blk_owner].append(plain_empty.pop())

    # Money, reinforcements, mana, hands (weighted heavily toward Wave-3 new spells so all 26 get rich coverage)
    for col in ("yellow", "blue"):
        game.teams[col].souls = rng.randint(3, 12)
        board.reinforcements[col] = [rng.choice(("zombie",) + ROSTER_IDS) for _ in range(rng.randint(1, 3))]
        board.mana[col] = rng.randint(-1, 2) if col == "yellow" else 0
        n_cards = rng.randint(4, 7)
        cards = []
        for _ in range(n_cards):
            r_pick = rng.random()
            if r_pick < 0.45:
                sp = rng.choice(WAVE3_NEW_NAMES)
            elif r_pick < 0.72:
                sp = rng.choice(CAT3_NAMES)
            else:
                sp = rng.choice(WAVE1_NAMES)
            cards.append(make_card(sp))
        board.spells[col] = cards

    init_snap = _snapshot_python_board(game, board)
    turns = []

    for _t_idx in range(2):
        col = game.turn
        opp = "blue" if col == "yellow" else "yellow"
        actions = []

        def try_native_terrain_step():
            f_ready = [
                u for u in board.units.values()
                if u.team == col and not u.exhausted and game.unit_display_template(u).terrain_spawn
            ]
            if not f_ready:
                return
            u = rng.choice(f_ready)
            ts = game.unit_display_template(u).terrain_spawn
            # 80% valid terrain for unit, 20% wrong terrain for negative rejection test!
            t_name = rng.choice(ts) if rng.random() < 0.80 else rng.choice(TERRAIN_SPELLS)
            nbrs = _hex_neighbors(u.hex)
            if not nbrs:
                return
            dst = rng.choice(nbrs)
            q, r = map(int, dst.split(","))
            try:
                G.spawn_terrain(game, col, 0, u.id, t_name, q, r)
                actions.append({"kind": "spawn_terrain", "unit_hex": u.hex, "terrain": t_name, "dest_hex": dst})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "spawn_terrain", "unit_hex": u.hex, "terrain": t_name, "dest_hex": dst}})

        def try_spell_step():
            if not board.spells[col]:
                return
            card = rng.choice(board.spells[col])
            sp = card["spellId"]
            sp_obj = SPELLS[sp]

            if not sp_obj.cantrip and (board.mana[col] < 0 or rng.random() < 0.08):
                G.cast_spell(game, col, card["cardId"], {"board": 0}, discarded=True)
                actions.append({"kind": "discard", "spell": sp})
                return

            f_minions = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
            f_all = [u for u in board.units.values() if u.team == col]
            e_minions = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
            all_units = list(board.units.values())
            occ = {u.hex for u in all_units}

            if sp in GLOBAL_W1_NAMES:
                try:
                    _cast_py(game, col, card["cardId"], {})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": None, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": None}})
                return

            if sp in FRIENDLY_DUR_NAMES:
                if not f_minions:
                    return
                tgt = rng.choice(f_minions)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp in ENEMY_DUR_NAMES:
                if not e_minions:
                    return
                tgt = rng.choice(e_minions)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp == "normalize":
                active_t = [hx for hx in board.terrain.values() if hx is not None]
                if active_t and rng.random() < 0.80:
                    dst = rng.choice(active_t)
                else:
                    dst = f"{rng.randint(1, 8)},{rng.randint(1, 8)}"
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                    actions.append({"kind": "cast", "spell": "normalize", "target_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "normalize", "target_hex": dst}})
                return

            if sp == "blockade":
                ready = [u for u in f_all if not u.exhausted]
                pool = ready if (ready and rng.random() < 0.85) else f_all
                if not pool:
                    return
                anchor = rng.choice(pool)
                nbrs = _hex_neighbors(anchor.hex)
                if not nbrs:
                    return
                # Prefer empty plain non-blockaded 75% of the time, else random neighbor to test rejection parity!
                t_set = {hx for hx in board.terrain.values() if hx is not None}
                b_set = set(board.blockades["yellow"]) | set(board.blockades["blue"])
                good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set and h not in b_set]
                dst = rng.choice(good) if (good and rng.random() < 0.75) else rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                    actions.append({"kind": "cast", "spell": "blockade", "target_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "blockade", "target_hex": dst}})
                return

            if sp in TERRAIN_SPELLS:
                ready = [u for u in f_all if not u.exhausted]
                pool = ready if (ready and rng.random() < 0.85) else f_all
                if not pool:
                    return
                anchor = rng.choice(pool)
                nbrs = _hex_neighbors(anchor.hex)
                if not nbrs:
                    return
                t_set = {hx for hx in board.terrain.values() if hx is not None}
                good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set]
                dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": anchor.id, "q": q, "r": r})
                    actions.append({"kind": "cast2", "spell": sp, "target_hex": anchor.hex, "target2_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": anchor.hex, "target2_hex": dst}})
                return

            if sp == "terraform":
                ready = [u for u in all_units if not u.exhausted]
                pool = ready if (ready and rng.random() < 0.85) else all_units
                if not pool:
                    return
                anchor = rng.choice(pool)
                nbrs = _hex_neighbors(anchor.hex)
                if not nbrs:
                    return
                t_set = {hx for hx in board.terrain.values() if hx is not None}
                good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set]
                dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
                t_name = rng.choice(TERRAIN_SPELLS)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": anchor.id, "terrain": t_name, "q": q, "r": r})
                    actions.append({"kind": "cast3", "spell": "terraform", "target_hex": anchor.hex, "target2_hex": dst, "terrain": t_name, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast3", "spell": "terraform", "target_hex": anchor.hex, "target2_hex": dst, "terrain": t_name}})
                return

            if sp in ("spawn", "lesser_spawn", "farspawn"):
                pool = f_all if sp == "farspawn" else f_minions
                if not pool:
                    return
                ready = [u for u in pool if not u.exhausted]
                tgt = rng.choice(ready) if (ready and rng.random() < 0.8) else rng.choice(pool)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp in ("reposition", "retreat"):
                if not f_minions:
                    return
                cands = [u for u in f_minions if (sp == "reposition" or u.attacked)]
                tgt = rng.choice(cands) if cands else rng.choice(f_minions)
                nbrs = [h for h in _hex_neighbors(tgt.hex) if h not in occ]
                if not nbrs:
                    return
                dst = rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                src_hex = tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                    actions.append({"kind": "cast2", "spell": sp, "target_hex": src_hex, "target2_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": src_hex, "target2_hex": dst}})
                return

            if sp == "portal":
                if len(f_minions) < 2:
                    return
                u1, u2 = rng.sample(f_minions, 2)
                h1, h2 = u1.hex, u2.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": u1.id, "otherTargetId": u2.id})
                    actions.append({"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2}})
                return

            if sp == "raise_zombie":
                if not f_minions:
                    return
                ready = [u for u in f_minions if not u.exhausted]
                tgt = rng.choice(ready) if ready else rng.choice(f_minions)
                has_far = any(e.farspawn for e in tgt.effects)
                ball = [h for h in _hex_ball(tgt.hex, 2 if (has_far or rng.random() < 0.2) else 1) if h not in occ]
                if not ball:
                    return
                dst = rng.choice(ball)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                    actions.append({"kind": "cast2", "spell": "raise_zombie", "target_hex": tgt.hex, "target2_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": tgt.hex, "target2_hex": dst}})

        # ── PHASE_ATTACK ──
        # 1. Optional native terrain spawn before moving
        if rng.random() < 0.60:
            try_native_terrain_step()

        # 2. Optional move (testing terrain/blockade entry & flying pass-through parity, including rejects!)
        f_movers = [u for u in board.units.values() if u.team == col and not u.moved and not u.exhausted]
        if f_movers and rng.random() < 0.70:
            u = rng.choice(f_movers)
            st = game.unit_stats(u)
            occ = {x.hex for x in board.units.values()}
            ball = [h for h in _hex_ball(u.hex, int(st["speed"])) if h not in occ]
            if ball:
                dst = rng.choice(ball)
                q, r = map(int, dst.split(","))
                src = u.hex
                try:
                    G.move_unit(game, col, 0, u.id, q, r)
                    actions.append({"kind": "move", "from_hex": src, "to_hex": dst})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "move", "from_hex": src, "to_hex": dst}})

        # 3. Optional attack on an enemy minion (skip enemy Necro so board doesn't reset mid-turn)
        f_att = [u for u in board.units.values() if u.team == col and not u.exhausted and not u.attacked]
        e_min = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
        for att in f_att:
            st = game.unit_stats(att)
            if st["attack"] == 0 or (st["lumbering"] and att.moved) or st["flurry"]:
                continue
            in_rng = [e for e in e_min if _hex_dist(att.hex, e.hex) <= int(st["range"])]
            if in_rng:
                victim = rng.choice(in_rng)
                a_hex, v_hex = att.hex, victim.hex
                try:
                    G.attack_unit(game, col, 0, att.id, victim.id)
                    actions.append({"kind": "attack", "from_hex": a_hex, "to_hex": v_hex})
                    break
                except G.RuleError:
                    pass

        # 4. 2-3 spell casts in PHASE_ATTACK
        for _ in range(rng.randint(2, 3)):
            try_spell_step()

        # 5. Optional buy
        if rng.random() < 0.30:
            tid = rng.choice(("zombie",) + ROSTER_IDS)
            if game.teams[col].souls >= game.template(tid).cost:
                G.buy_reinforcement(game, col, 0, tid)
                actions.append({"kind": "buy", "template_id": tid})

        # 6. Optional exile
        f_min_ex = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        if len(f_min_ex) >= 3 and rng.random() < 0.20:
            u_ex = rng.choice(f_min_ex)
            hx = u_ex.hex
            if game.unit_stats(u_ex)["blink"] and not u_ex.exhausted:
                G.blink_unit(game, col, 0, u_ex.id)
            else:
                G.exile_unit(game, col, 0, u_ex.id)
            actions.append({"kind": "exile", "target_hex": hx})

        # ── PHASE_SPAWN (if not spawn_locked) ──
        if not board.spawn_locked.get(col, False):
            actions.append({"kind": "end_phase"})
            for _ in range(rng.randint(1, 2)):
                try_spell_step()

            for _ in range(rng.randint(1, 2)):
                if not board.reinforcements[col]:
                    break
                tid = rng.choice(board.reinforcements[col])
                occ = {u.hex for u in board.units.values()}
                cand_hexes = set()
                for u in board.units.values():
                    if u.team != col or u.exhausted:
                        continue
                    if game.unit_stats(u)["spawn"]:
                        cand_hexes.update(_hex_neighbors(u.hex))
                    for eff in u.effects:
                        if eff.farspawn:
                            cand_hexes.update(_hex_ball(u.hex, 2))
                        elif eff.lesser_spawn:
                            cand_hexes.update(_hex_neighbors(u.hex))
                cand_list = [h for h in cand_hexes if h not in occ]
                if cand_list:
                    dst = rng.choice(cand_list)
                    q, r = map(int, dst.split(","))
                    try:
                        G.spawn_reinforcement(game, col, 0, None, tid, q, r)
                        actions.append({"kind": "spawn", "template_id": tid, "at_hex": dst})
                    except G.RuleError:
                        actions.append({"kind": "reject", "action": {"kind": "spawn", "template_id": tid, "at_hex": dst}})

            if rng.random() < 0.35:
                try_native_terrain_step()
            try_spell_step()

        _finish_turn_py(game, board, col, actions, turns)

    return {
        "case_id": case_id,
        "wave": 3,
        "seed": seed,
        "advanced_necromancers": use_adv_necro,
        "necros": necro_setup,
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    }


def _find_rust_bin() -> str:
    root = os.path.abspath(os.path.join(_THIS_DIR, ".."))
    for rel in ("target/debug/minions-engine", "target/release/minions-engine"):
        p = os.path.join(root, rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return ""


def run_rust_spell_diff(rust_bin: str, cases: list) -> str:
    jsonl = "\n".join(json.dumps(c) for c in cases) + "\n"
    proc = subprocess.run(
        [rust_bin, "spell-diff"],
        input=jsonl,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{rust_bin} spell-diff failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc.stdout


def build_all_cases(n_random: int = 1000, seed: int = 20261211) -> list:
    cases = generate_targeted_edge_cases()
    rng = random.Random(seed)
    base_id = len(cases)
    for i in range(n_random):
        cases.append(generate_random_wave3_case(base_id + i, rng))
    return cases


class TestSpellsWave3Diff(unittest.TestCase):
    def test_1000_plus_minions_python_wave3_cases_and_rust_diff(self):
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        n_random = int(os.environ.get("SPELLS_W3_DIFF_CASES", "1000"))
        cases = build_all_cases(n_random=n_random, seed=20261211)
        self.assertGreaterEqual(len(cases), 1000)

        seen_spells = set()
        seen_kinds = set()
        n_rejects = 0
        for c in cases:
            for t in c["turns"]:
                for a in t["actions"]:
                    k = a["kind"]
                    seen_kinds.add(k)
                    if k in ("cast", "cast2", "cast3"):
                        seen_spells.add(a["spell"])
                    elif k == "reject":
                        n_rejects += 1

        self.assertEqual(
            seen_spells,
            set(WAVE3_NAMES),
            f"unexercised Wave-3 spells: {set(WAVE3_NAMES) - seen_spells}",
        )
        for req_k in (
            "cast",
            "cast2",
            "cast3",
            "spawn_terrain",
            "pick_necro",
            "discard",
            "move",
            "attack",
            "buy",
            "spawn",
            "exile",
            "reject",
        ):
            self.assertIn(req_k, seen_kinds, f"missing action kind {req_k}")
        self.assertGreaterEqual(n_rejects, 300)

        rust_bin = os.environ.get("MINIONS_RUST_BIN", "") or _find_rust_bin()
        if rust_bin:
            out = run_rust_spell_diff(rust_bin, cases)
            self.assertIn(f"{len(cases)}/{len(cases)} PASS", out)


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 3 1,000+-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (plus 7 targeted edge cases)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--rust-bin", default="", help="path to minions-engine binary supporting `spell-diff`")
    ap.add_argument("--dump-jsonl", default="", help="optional path to write generated JSONL differential fixture")
    args = ap.parse_args()

    if _MINIONS_PY_ROOT is None:
        sys.exit("ERROR: minions-python rules package not found")
    cases = build_all_cases(n_random=args.cases, seed=args.seed)
    seen = {
        a["spell"]
        for c in cases
        for t in c["turns"]
        for a in t["actions"]
        if a["kind"] in ("cast", "cast2", "cast3")
    }
    n_rej = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "reject")
    n_st = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "spawn_terrain")
    assert seen == set(WAVE3_NAMES), f"missing Wave-3 spells: {set(WAVE3_NAMES) - seen}"
    assert n_rej >= 300, f"expected >= 300 negative rejections, got {n_rej}"
    print(
        f"generated {len(cases)} minions-python Wave-3 cases "
        f"(all {len(seen)}/26 Wave-3 spells covered, {n_st} native spawn_terrain, {n_rej} negative rejection checks)"
    )
    if args.dump_jsonl:
        with open(args.dump_jsonl, "w") as f:
            for c in cases:
                f.write(json.dumps(c) + "\n")
        print(f"wrote {args.dump_jsonl}")
    rust_bin = args.rust_bin or _find_rust_bin()
    if not rust_bin:
        sys.exit("ERROR: minions-engine binary not found (pass --rust-bin)")
    out = run_rust_spell_diff(rust_bin, cases)
    print(out.strip())


if __name__ == "__main__":
    main()
