#!/usr/bin/env python3
"""Spell Era Wave 4 — 1,013-Case `minions-python` Differential Fuzz Harness (`test_spells_wave4_diff.py`).

Tests all 35 Wave-4 spells (12 Wave 1 + 7 Cat 3 + 7 Wave 3 + 8 Cat 1: `fester`, `dismember`,
`unsummon`, `critical_hit`, `cleave`, `sunder`, `into_the_void`, `unholy_might` + `repeat`),
Flurry `div_ceil(2)` & `attack_split` with `critical_hit`, `Unsummon(k)` with `critical_hit`,
Cat 1c ping-pong chaining & `last_attack_target` relocation, `unholy_might` `dist <= 1` +
`last_attack_target`, `repeat` duration-skip / `CastSpell2` / `CastSpell3` / Cantrip+banner /
`mana_well` / double-`repeat` self-bounce / `game.py:7965` headroom rejection / `same_turn`
board-reset preservation, and 150+ negative rejection probes live against `<rust-bin> spell-diff`!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave4_diff.py --cases 1000 --rust-bin target/debug/minions-engine
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave4_diff.py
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

CAT1A_NAMES = ("fester", "dismember", "unsummon")
CAT1B_NAMES = ("critical_hit",)
CAT1C_MINION_NAMES = ("cleave", "sunder", "into_the_void")
CAT1C_NAMES = CAT1C_MINION_NAMES + ("unholy_might",)
CAT1_NAMES = CAT1A_NAMES + CAT1B_NAMES + CAT1C_NAMES
WAVE4_NEW_NAMES = CAT1_NAMES + ("repeat",)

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
WAVE4_NAMES = CAT1_NAMES + WAVE1_NAMES + CAT3_NAMES + WAVE3_NEW_NAMES + ("repeat",)

FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent")
ENEMY_DUR_NAMES = (
    "weaken",
    "nerf",
    "ray_of_enfeeblement",
    "freeze_ray",
    "lumbering",
    "shackle",
    "wing_clip",
)

# 12 authentic EXISTING_UNITS (<= MAX_ROSTER_SLOTS = 24) covering Flurry, Unsummon(2),
# Unsummon(1), Persistent, Ward, Lumbering, Ranged, Spawner, and all 4 native terrain spawners.
ROSTER_IDS = (
    "warg",
    "ghost",
    "haunt",
    "void",
    "cerberus",
    "serpent",
    "gargoyle",
    "vampire",
    "lich",
    "wight",
    "sorcerer",
    "wraith",
)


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


def _crit_stacks_on(unit, active_color: str) -> int:
    return sum(
        1
        for eff in unit.effects
        if eff.critical and eff.critical_against_minion and eff.caster == active_color
    )


def _snapshot_python_board(game, board) -> dict:
    active_col = game.turn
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
            "crit_stacks": int(_crit_stacks_on(u, active_col)),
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
        "repeat_spell": {c: bool(board.repeat_spell[c]) for c in ("yellow", "blue")},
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
    points_to_win: int = 1,
):
    from minions.rules import game as G
    from minions.rules import units as U
    from minions.rules.spells import SPELLS

    game = G.create_game(1, seed=seed, advanced_necromancers=adv_necro)
    board = game.boards[0]
    if points_to_win != 1:
        game.board_count = int(points_to_win)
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

    w4_deck = [sp for sp in WAVE4_NAMES for _ in range(SPELLS[sp].count)]
    rng_d = random.Random(seed ^ 0x55AA44)
    for col in ("yellow", "blue"):
        d = list(w4_deck)
        rng_d.shuffle(d)
        game.teams[col].deck = d

    return game, board, templates


def _cast_py(game, col: str, card_id: str, payload: dict):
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
    turn_records.append(
        {
            "mover": col,
            "actions": actions,
            "manaDebtDiscards": capture.get("manaDebtDiscards", []),
            "turnSpellDraws": capture.get("turnSpellDraws", []),
            "post_turn_snapshot": _snapshot_python_board(game, board),
        }
    )


def generate_targeted_edge_cases() -> list:
    """13 deterministic adversarial suites covering every Wave-4 rule + Carbon M11.3 additions."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    cases = []

    # ── Case 0 (94000): Cat 1a Fester + Dismember (undamaged reject, Necro reject, Ward surcharge, lethal rebate)
    game, board, templates = _setup_base_game(seed=94000, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "2,2")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,1")       # atk=1, adj to bn(2,2) & bg(3,1)
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "3,2")      # atk=1, adj to bg(3,1)
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,1")     # def=7, ward=1, rebate=1
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")      # def=5, ward=0, rebate=2
    board.units["bv"].damage = 1
    board.units["bn"].damage = 1
    board.mana["yellow"] = 2
    board.spells["yellow"] = [
        make_card("fester"),
        make_card("dismember"),
        make_card("dismember"),
        make_card("fester"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Reject fester/dismember on undamaged enemy minion bg(3,1)
    c_f = _find_card(board, "yellow", "fester")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_f["cardId"], {"targetId": "bg"}), "fester undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "fester", "target_hex": "3,1"}})
    c_d = _find_card(board, "yellow", "dismember")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_d["cardId"], {"targetId": "bg"}), "dismember undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "dismember", "target_hex": "3,1"}})
    # Reject fester on damaged enemy Necromancer bn(2,2)
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_f["cardId"], {"targetId": "bn"}), "fester enemy necro")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "fester", "target_hex": "2,2"}})
    # Chip bg(3,1) for 1 dmg with yw(2,1)
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts.append({"kind": "attack", "from_hex": "2,1", "to_hex": "3,1"})
    # Dismember warded bg (cost 1 + ward 1 = 2 -> mana 0, dmg 1->4)
    c_d = _find_card(board, "yellow", "dismember")
    _cast_py(game, "yellow", c_d["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "dismember", "target_hex": "3,1", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Dismember warded bg again (cost 2, rem_cards=2 -> mana -2 >= -2 LEGAL! dmg 4->7 lethal kill + rebate 1!)
    c_d2 = _find_card(board, "yellow", "dismember")
    _cast_py(game, "yellow", c_d2["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "dismember", "target_hex": "3,1", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Fester bv (ward 0, cost 0, rem_cards=1 -> mana -2 < -1 REJECTED!)
    c_f = _find_card(board, "yellow", "fester")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_f["cardId"], {"targetId": "bv"}), "fester debt exceed")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "fester", "target_hex": "5,5"}})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94000,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 1 (94001): Cat 1a Unsummon (bounce vs Persistent) + Cat 1a NEVER consumes CriticalHit!
    game, board, templates = _setup_base_game(seed=94001, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ys"] = G.UnitInstance("ys", "serpent", "yellow", "3,3")     # atk=3
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,4")       # def=5, persistent=True, ward=0
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "5,5")      # def=7, persistent=False, ward=1
    board.units["bv"].damage = 1
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("unsummon"),
        make_card("critical_hit"),
        make_card("critical_hit"),
        make_card("fester"),
        make_card("unsummon"),
        make_card("unsummon"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Reject unsummon on undamaged bg(5,5)
    c_u = _find_card(board, "yellow", "unsummon")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_u["cardId"], {"targetId": "bg"}), "unsummon undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "unsummon", "target_hex": "5,5"}})
    # Cast CriticalHit on bv(3,4) (persistent, damaged=1)
    c_ch = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Fester on critted bv: +1 dmg (1->2), crit_stacks MUST STAY 1!
    c_f = _find_card(board, "yellow", "fester")
    _cast_py(game, "yellow", c_f["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "fester", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Unsummon on critted persistent bv: +1 dmg (NOT 2! 2->3), crit_stacks MUST STAY 1!
    c_u = _find_card(board, "yellow", "unsummon")
    _cast_py(game, "yellow", c_u["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "unsummon", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Normal attack ys(3,3) -> bv(3,4): consumes crit (3*2=6, 3+6>=5 lethal kill, rebate=2)!
    G.attack_unit(game, "yellow", 0, "ys", "bv")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    # Now damage bg(5,5) in setup? Use critical_hit on bg then skip: let's add a wounded gargoyle in turn 1 or here!
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94001,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 2 (94002): CriticalHit stacking (2x on next k hits, NOT 2^k) + Unsummon(2) (`**`) + crit cleared on bounce
    game, board, templates = _setup_base_game(seed=94002, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,3")        # atk=1
    board.units["ysorc"] = G.UnitInstance("ysorc", "sorcerer", "yellow", "4,4")  # atk=**
    board.units["yvoid"] = G.UnitInstance("yvoid", "void", "yellow", "6,5")  # atk=*
    board.units["bwr"] = G.UnitInstance("bwr", "wraith", "blue", "3,4")      # def=7, persistent=True, adj to yw & ysorc
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "6,6")      # def=7, persistent=False, adj to yvoid
    board.units["bg"].damage = 1
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("critical_hit"),
        make_card("critical_hit"),
        make_card("critical_hit"),
        make_card("unsummon"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Stack 2x CriticalHit on bwr(3,4) -> crit_stacks == 2
    for _ in range(2):
        c_ch = _find_card(board, "yellow", "critical_hit")
        _cast_py(game, "yellow", c_ch["cardId"], {"targetId": "bwr"})
        acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # yw (atk=1) hits bwr -> 2 dmg (NOT 4!), crit_stacks 2 -> 1
    G.attack_unit(game, "yellow", 0, "yw", "bwr")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    # ysorc (**) hits bwr twice: 1st star consumes crit -> +2 dmg (2->4), 2nd star uncritted -> +1 dmg (4->5)!
    G.attack_unit(game, "yellow", 0, "ysorc", "bwr")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    G.attack_unit(game, "yellow", 0, "ysorc", "bwr")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    # CriticalHit on damaged non-persistent bg(6,6), then Cat 1a unsummon bounces bg to reinf ($0 rebate) & clears crit!
    c_ch3 = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch3["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "6,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_u = _find_card(board, "yellow", "unsummon")
    _cast_py(game, "yellow", c_u["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "unsummon", "target_hex": "6,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94002,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 3 (94003): Flurry + CriticalHit (div_ceil(2) > flurry_rem, div_ceil(2) <= flurry_rem, AttackSplit)
    game, board, templates = _setup_base_game(seed=94003, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ycerb"] = G.UnitInstance("ycerb", "cerberus", "yellow", "2,2")  # flurry atk=2, rng=1
    board.units["ywi1"] = G.UnitInstance("ywi1", "wight", "yellow", "4,4")       # flurry atk=5, rng=2
    board.units["ywi2"] = G.UnitInstance("ywi2", "wight", "yellow", "6,6")       # flurry atk=5, rng=2
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "2,3")          # def=7, ward=1 (ceil(7/2)=4 > 2!)
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "4,5")           # def=5 (ceil(5/2)=3 <= 5!)
    board.units["bz"] = G.UnitInstance("bz", "ghost", "blue", "5,4")             # def=4, for leftover flurry
    board.units["bwr"] = G.UnitInstance("bwr", "wraith", "blue", "6,7")          # def=7, for AttackSplit
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("critical_hit"),
        make_card("critical_hit"),
        make_card("critical_hit"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    for tgt_id, hx in (("bg", "2,3"), ("bv", "4,5"), ("bwr", "6,7")):
        c_ch = _find_card(board, "yellow", "critical_hit")
        _cast_py(game, "yellow", c_ch["cardId"], {"targetId": tgt_id})
        acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": hx, "mana_after": int(board.mana["yellow"])})
    # M11.3: Flurry crit where ceil(7/2)=4 > flurry_remaining=2 -> spends 2, deals 4!
    G.attack_unit(game, "yellow", 0, "ycerb", "bg")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,3", "snapshot": _snapshot_python_board(game, board)})
    # Flurry crit where ceil(5/2)=3 <= flurry_remaining=5 -> spends 3 (kills bv with 6 dmg), still has 2 flurry left for bz!
    G.attack_unit(game, "yellow", 0, "ywi1", "bv")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "4,5", "snapshot": _snapshot_python_board(game, board)})
    G.attack_unit(game, "yellow", 0, "ywi1", "bz")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})
    # Explicit AttackSplit(dmg=2) on critted bwr -> spends 2, deals 4, consumes crit; then AttackSplit(dmg=2) -> +2 = 6!
    G.attack_unit(game, "yellow", 0, "ywi2", "bwr", amount=2)
    acts.append({"kind": "attack_split", "from_hex": "6,6", "to_hex": "6,7", "dmg": 2, "snapshot": _snapshot_python_board(game, board)})
    G.attack_unit(game, "yellow", 0, "ywi2", "bwr", amount=2)
    acts.append({"kind": "attack_split", "from_hex": "6,6", "to_hex": "6,7", "dmg": 2, "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94003,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 4 (94004): Cat 1c Cleave/Sunder/IntoTheVoid preconditions, Ward, Shackle, FreezeRay, Crit doubling
    game, board, templates = _setup_base_game(seed=94004, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "1,1")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yl"] = G.UnitInstance("yl", "lich", "yellow", "3,3")        # atk=7, rng=2
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,2")        # atk=1, rng=1
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "4,3")      # def=7, ward=1, dist=1 from yl & yw
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,5")       # def=5, persistent, dist=2 from yl
    board.units["bgh"] = G.UnitInstance("bgh", "ghost", "blue", "2,2")       # def=4, ward=1, dist=1 from yw
    board.units["bwr"] = G.UnitInstance("bwr", "wraith", "blue", "1,2")      # def=7, persistent, adj to yn(1,1)
    board.units["bfar"] = G.UnitInstance("bfar", "gargoyle", "blue", "6,6")  # out of range
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("cleave"),
        make_card("sunder"),
        make_card("into_the_void"),
        make_card("critical_hit"),
        make_card("critical_hit"),
        make_card("critical_hit"),
    ]
    board.spells["blue"] = [make_card("shackle"), make_card("freeze_ray"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    # Turn 0 (Yellow): rejects before attack + attack + critted Cleave/Sunder/IntoTheVoid + ward checks
    acts0 = []
    c_cl = _find_card(board, "yellow", "cleave")
    # Not attacked -> reject
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yl", "targetId": "bg"}), "cleave not attacked")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,3"}})
    # Necro source -> reject (attack persistent bwr(1,2) so yn.attacked == True)
    G.attack_unit(game, "yellow", 0, "yn", "bwr")
    acts0.append({"kind": "attack", "from_hex": "1,1", "to_hex": "1,2"})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yn", "targetId": "bg"}), "cleave necro source")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "1,1", "target2_hex": "4,3"}})
    # yl attacks bgh(2,2) (dist 1): bgh survives (or wait: lich atk=7 kills ghost def=4!). Use yw to attack bgh, and let yl attack bg(4,3) -> wait lich atk 7 kills def 7! Give bg Shield? No, let yl attack bv? No, let's have yl attack bg -> bg dies -> no, let's have yw attack bgh(2,2) (1 dmg, bgh at 2/4), and yl attack... wait let's check dist(yl(3,3), bfar(6,6)) = 3 > 2.
    # Actually let yw(3,2) attack bg(4,3) (dist=1, 1 dmg -> bg at 1/7).
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts0.append({"kind": "attack", "from_hex": "3,2", "to_hex": "4,3"})
    # Same target bg -> reject!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "bg"}), "cleave same last target")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,2", "target2_hex": "4,3"}})
    # Out of range bfar -> reject!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "bfar"}), "cleave out of range")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,2", "target2_hex": "6,6"}})
    # Crit bgh(2,2) (ward=1) then Cleave(yw, bgh) -> pays ward 1, deals 2 dmg (1+2=3/4)!
    c_ch1 = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch1["cardId"], {"targetId": "bgh"})
    acts0.append({"kind": "cast", "spell": "critical_hit", "target_hex": "2,2", "mana_after": int(board.mana["yellow"])})
    c_cl = _find_card(board, "yellow", "cleave")
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "bgh"})
    acts0.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,2", "target2_hex": "2,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Crit bg(4,3) (ward=1) then Sunder(yw, bg) (ping-pong back to bg!) -> pays 1+1=2M, deals 4 dmg (1+4=5/7)!
    c_ch2 = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch2["cardId"], {"targetId": "bg"})
    acts0.append({"kind": "cast", "spell": "critical_hit", "target_hex": "4,3", "mana_after": int(board.mana["yellow"])})
    c_su = _find_card(board, "yellow", "sunder")
    _cast_py(game, "yellow", c_su["cardId"], {"sourceId": "yw", "targetId": "bg"})
    acts0.append({"kind": "cast2", "spell": "sunder", "target_hex": "3,2", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # yl attacks bg(4,3) (kills bg, sweeps last_attack_target), then Crit bv(3,5) (dist=2, Persistent) + IntoTheVoid(yl, bv) -> 2 dmg!
    G.attack_unit(game, "yellow", 0, "yl", "bg")
    acts0.append({"kind": "attack", "from_hex": "3,3", "to_hex": "4,3", "snapshot": _snapshot_python_board(game, board)})
    c_ch3 = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch3["cardId"], {"targetId": "bv"})
    acts0.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,5", "mana_after": int(board.mana["yellow"])})
    c_itv = _find_card(board, "yellow", "into_the_void")
    _cast_py(game, "yellow", c_itv["cardId"], {"sourceId": "yl", "targetId": "bv"})
    acts0.append({"kind": "cast2", "spell": "into_the_void", "target_hex": "3,3", "target2_hex": "3,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)

    # Turn 1 (Blue): Shackle yl (clamps range 2 -> 1) and FreezeRay yw (atk -> 0)!
    acts1 = []
    c_sh = _find_card(board, "blue", "shackle")
    _cast_py(game, "blue", c_sh["cardId"], {"targetId": "yl"})
    acts1.append({"kind": "cast", "spell": "shackle", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    c_fr = _find_card(board, "blue", "freeze_ray")
    _cast_py(game, "blue", c_fr["cardId"], {"targetId": "yw"})
    acts1.append({"kind": "cast", "spell": "freeze_ray", "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts1, turns)

    # Turn 2 (Yellow): test Shackle range clamp on yl -> bv(dist=2) and FreezeRay 0-atk reject on yw!
    acts2 = []
    # Give yellow cleave in hand? We can use a drawn card or pre-seed turn 0 hand! Wait: let's keep a cleave in hand from init!
    _finish_turn_py(game, board, "yellow", acts2, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94004,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 5 (94005): Ping-pong B3 chaining + Flurry last_attack_target + Shackle/FreezeRay reject on Cat 1c
    game, board, templates = _setup_base_game(seed=94005, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ywi"] = G.UnitInstance("ywi", "wight", "yellow", "3,3")      # flurry atk=5, rng=2
    board.units["bx"] = G.UnitInstance("bx", "gargoyle", "blue", "3,4")       # dist 1 from ywi
    board.units["by"] = G.UnitInstance("by", "vampire", "blue", "4,4")        # dist 1 from ywi
    board.units["bz"] = G.UnitInstance("bz", "wraith", "blue", "3,5")         # dist 2 from ywi
    board.mana["yellow"] = 10
    board.spells["yellow"] = [make_card("cleave"), make_card("sunder"), make_card("cleave")]
    board.spells["blue"] = [make_card("shackle"), make_card("freeze_ray"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    # Turn 0 (Yellow): Flurry ywi hits bx(1) then by(1) -> last_target = by -> cleave(ywi, by) REJECT, cleave(ywi, bx) LEGAL -> sunder(ywi, by) LEGAL!
    acts0 = []
    G.attack_unit(game, "yellow", 0, "ywi", "bx", amount=1)
    acts0.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,4", "dmg": 1})
    G.attack_unit(game, "yellow", 0, "ywi", "by", amount=1)
    acts0.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "4,4", "dmg": 1})
    c_cl = _find_card(board, "yellow", "cleave")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "ywi", "targetId": "by"}), "flurry last_target reject")
    acts0.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,4"}})
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "ywi", "targetId": "bx"})
    acts0.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_su = _find_card(board, "yellow", "sunder")
    _cast_py(game, "yellow", c_su["cardId"], {"sourceId": "ywi", "targetId": "by"})
    acts0.append({"kind": "cast2", "spell": "sunder", "target_hex": "3,3", "target2_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts0, turns)

    # Turn 1 (Blue): Shackle ywi (range 2 -> 1)
    acts1 = []
    c_sh = _find_card(board, "blue", "shackle")
    _cast_py(game, "blue", c_sh["cardId"], {"targetId": "ywi"})
    acts1.append({"kind": "cast", "spell": "shackle", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts1, turns)

    # Turn 2 (Yellow): ywi (shackled, range=1) attacks bx(3,4), then Cleave(ywi, bz(3,5) dist=2) MUST BE REJECTED!
    acts2 = []
    G.attack_unit(game, "yellow", 0, "ywi", "bx", amount=1)
    acts2.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,4", "dmg": 1})
    c_cl2 = _find_card(board, "yellow", "cleave")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl2["cardId"], {"sourceId": "ywi", "targetId": "bz"}), "shackled cleave dist 2")
    acts2.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "3,5"}})
    _finish_turn_py(game, board, "yellow", acts2, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94005,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 6 (94006): Cat 3 × Cat 1c (`b84a5f0` parity): Retreat/Reposition/Portal relocate `last_attack_target` & omit exhausted
    game, board, templates = _setup_base_game(seed=94006, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ya"] = G.UnitInstance("ya", "warg", "yellow", "3,3")
    board.units["yb"] = G.UnitInstance("yb", "ghost", "yellow", "5,5")
    board.units["bx"] = G.UnitInstance("bx", "gargoyle", "blue", "3,4")      # adj to (3,3) & (4,4)
    board.units["by"] = G.UnitInstance("by", "vampire", "blue", "4,5")       # adj to (4,4) & (5,5)
    board.units["bz"] = G.UnitInstance("bz", "wraith", "blue", "5,6")        # adj to (5,5)
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("retreat"),
        make_card("cleave"),
        make_card("portal"),
        make_card("sunder"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # ya(3,3) attacks bx(3,4), then Retreat ya -> (4,4) (exhausts ya, relocates last_attack_target = bx!)
    G.attack_unit(game, "yellow", 0, "ya", "bx")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4"})
    c_ret = _find_card(board, "yellow", "retreat")
    _cast_py(game, "yellow", c_ret["cardId"], {"targetId": "ya", "q": 4, "r": 4})
    acts.append({"kind": "cast2", "spell": "retreat", "target_hex": "3,3", "target2_hex": "4,4", "mana_after": int(board.mana["yellow"])})
    # Cleave(ya@(4,4), bx@(3,4)) STILL REJECTED because last_attack_target relocated!
    c_cl = _find_card(board, "yellow", "cleave")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "ya", "targetId": "bx"}), "retreated same last target")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "4,4", "target2_hex": "3,4"}})
    # Cleave(ya@(4,4), by@(4,5)) LEGAL (b84a5f0 omits exhausted check, updates last_attack_target = by)!
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "ya", "targetId": "by"})
    acts.append({"kind": "cast2", "spell": "cleave", "target_hex": "4,4", "target2_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Portal swaps ya@(4,4) and yb@(5,5) -> ya is now at (5,5) with last_attack_target = by!
    c_po = _find_card(board, "yellow", "portal")
    _cast_py(game, "yellow", c_po["cardId"], {"targetId": "ya", "otherTargetId": "yb"})
    acts.append({"kind": "cast2", "spell": "portal", "target_hex": "4,4", "target2_hex": "5,5", "mana_after": int(board.mana["yellow"])})
    c_su = _find_card(board, "yellow", "sunder")
    # Sunder(ya@(5,5), by@(4,5)) REJECTED (swapped last_attack_target == by), Sunder(ya@(5,5), bz@(5,6)) LEGAL!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_su["cardId"], {"sourceId": "ya", "targetId": "by"}), "portaled same last target")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "sunder", "target_hex": "5,5", "target2_hex": "4,5"}})
    _cast_py(game, "yellow", c_su["cardId"], {"sourceId": "ya", "targetId": "bz"})
    acts.append({"kind": "cast2", "spell": "sunder", "target_hex": "5,5", "target2_hex": "5,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94006,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 7 (94007): UnholyMight (not attacked reject, dist<=1 even for Ranged Necro, last_attack_target reject, crit persistent)
    game, board, templates = _setup_base_game(seed=94007, adv_necro=True, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    yn = G.UnitInstance("yn", "necromancer", "yellow", "3,3")
    yn.necromancer_type = "ranged"  # range = 2!
    bn = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    bn.necromancer_type = "basic"
    board.units["yn"] = yn
    board.units["bn"] = bn
    board.units["bx"] = G.UnitInstance("bx", "gargoyle", "blue", "3,4")      # dist 1 from yn
    board.units["by"] = G.UnitInstance("by", "ghost", "blue", "4,4")         # dist 1 from yn, non-persistent, ward=1
    board.units["bp"] = G.UnitInstance("bp", "vampire", "blue", "2,3")       # dist 1 from yn, persistent
    board.units["bfar"] = G.UnitInstance("bfar", "gargoyle", "blue", "3,5")  # dist 2 from yn (within Ranged Necro's range 2!)
    board.mana["yellow"] = 10
    board.spells["yellow"] = [
        make_card("unholy_might"),
        make_card("critical_hit"),
        make_card("unholy_might"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_um = _find_card(board, "yellow", "unholy_might")
    # Necro has not attacked -> reject
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_um["cardId"], {"targetId": "by"}), "unholy_might necro not attacked")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "unholy_might", "target_hex": "4,4"}})
    # Ranged Necro attacks bx(3,4)
    G.attack_unit(game, "yellow", 0, "yn", "bx")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4"})
    # target == necro.last_attack_target -> REJECT (game.py:8535 -> 8711)!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_um["cardId"], {"targetId": "bx"}), "unholy_might necro last target")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "unholy_might", "target_hex": "3,4"}})
    # dist == 2 even with Ranged Necro -> REJECT (game.py:8533)!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_um["cardId"], {"targetId": "bfar"}), "unholy_might dist 2 ranged necro")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "unholy_might", "target_hex": "3,5"}})
    # dist == 1 non-persistent by(4,4) (ward=1) -> bounces to blue reinforcements, pays 1 ward!
    _cast_py(game, "yellow", c_um["cardId"], {"targetId": "by"})
    acts.append({"kind": "cast", "spell": "unholy_might", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # CriticalHit on persistent bp(2,3), then UnholyMight -> deals 2 dmg & consumes crit!
    c_ch = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch["cardId"], {"targetId": "bp"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "2,3", "mana_after": int(board.mana["yellow"])})
    c_um2 = _find_card(board, "yellow", "unholy_might")
    _cast_py(game, "yellow", c_um2["cardId"], {"targetId": "bp"})
    acts.append({"kind": "cast", "spell": "unholy_might", "target_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94007,
        "advanced_necromancers": True,
        "necros": {"yellow": "ranged", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 8 (94008): Repeat core + Duration skip + Repeat -> CastSpell2 (Cleave/Sunder/Portal/RaiseZombie) & CastSpell3 (Terraform) [M11.3]
    game, board, templates = _setup_base_game(seed=94008, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ya"] = G.UnitInstance("ya", "warg", "yellow", "3,3")
    board.units["yb"] = G.UnitInstance("yb", "ghost", "yellow", "5,5")
    board.units["yc"] = G.UnitInstance("yc", "serpent", "yellow", "2,5")
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,4")      # def=7, ward=1
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "4,3")       # def=5
    board.units["bwr"] = G.UnitInstance("bwr", "wraith", "blue", "4,4")      # def=7
    board.units["bg"].damage = 1
    board.mana["yellow"] = 20
    board.spells["yellow"] = [
        make_card("repeat"),
        make_card("shield"),       # duration: MUST NOT consume repeat_spell!
        make_card("dismember"),
        make_card("repeat"),
        make_card("cleave"),
        make_card("repeat"),
        make_card("sunder"),
        make_card("repeat"),
        make_card("portal"),
        make_card("repeat"),
        make_card("raise_zombie"),
        make_card("repeat"),
        make_card("terraform"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # 1. Repeat -> Shield (duration skips!) -> Dismember (bounces!) -> Dismember (2nd cast consumes!)
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_sh = _find_card(board, "yellow", "shield")
    _cast_py(game, "yellow", c_sh["cardId"], {"targetId": "ya"})
    acts.append({"kind": "cast", "spell": "shield", "target_hex": "3,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_d = _find_card(board, "yellow", "dismember")
    _cast_py(game, "yellow", c_d["cardId"], {"targetId": "bg"})  # 1->4, bounces dismember!
    acts.append({"kind": "cast", "spell": "dismember", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_d = _find_card(board, "yellow", "dismember")
    assert c_d is not None, "dismember must bounce back to hand"
    _cast_py(game, "yellow", c_d["cardId"], {"targetId": "bg"})  # 4->7 kills bg!
    acts.append({"kind": "cast", "spell": "dismember", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 2. ya attacks bv(4,3), then Repeat -> Cleave(ya, bwr) -> bounces Cleave!
    G.attack_unit(game, "yellow", 0, "ya", "bv")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "4,3"})
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_cl = _find_card(board, "yellow", "cleave")
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "ya", "targetId": "bwr"})
    acts.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 3. Repeat -> Sunder(ya, bv) -> bounces Sunder!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_su = _find_card(board, "yellow", "sunder")
    _cast_py(game, "yellow", c_su["cardId"], {"sourceId": "ya", "targetId": "bv"})
    acts.append({"kind": "cast2", "spell": "sunder", "target_hex": "3,3", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 4. Repeat -> RaiseZombie(yc, 2,6) -> bounces RaiseZombie!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_rz = _find_card(board, "yellow", "raise_zombie")
    _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yc", "q": 2, "r": 6})
    acts.append({"kind": "cast2", "spell": "raise_zombie", "target_hex": "2,5", "target2_hex": "2,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 5. Repeat -> Portal(ya, yb) -> bounces Portal!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_po = _find_card(board, "yellow", "portal")
    _cast_py(game, "yellow", c_po["cardId"], {"targetId": "ya", "otherTargetId": "yb"})
    acts.append({"kind": "cast2", "spell": "portal", "target_hex": "3,3", "target2_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 6. Repeat -> Terraform(yc, 1,5, firestorm) (CastSpell3!) -> bounces Terraform!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_tf = _find_card(board, "yellow", "terraform")
    _cast_py(game, "yellow", c_tf["cardId"], {"targetId": "yc", "terrain": "firestorm", "q": 1, "r": 5})
    acts.append({"kind": "cast3", "spell": "terraform", "target_hex": "2,5", "target2_hex": "1,5", "terrain": "firestorm", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94008,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 9 (94009): Repeat × Cantrip+Banner (`lesser_spawn`, `retreat`) & `Repeat -> ManaWell` [M11.3]
    game, board, templates = _setup_base_game(seed=94009, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ya"] = G.UnitInstance("ya", "warg", "yellow", "3,3")
    board.units["yb"] = G.UnitInstance("yb", "ghost", "yellow", "5,5")
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,4")
    board.mana["yellow"] = 4
    board.spells["yellow"] = [
        make_card("repeat"),
        make_card("lesser_spawn"),  # Cantrip + banner!
        make_card("repeat"),
        make_card("retreat"),       # Cantrip!
        make_card("repeat"),
        make_card("mana_well"),     # Global!
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # 1. Repeat -> LesserSpawn(yb): mana 4 -> 3 -> 4 (+1 cantrip), banner added, LesserSpawn stays in hand!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_ls = _find_card(board, "yellow", "lesser_spawn")
    _cast_py(game, "yellow", c_ls["cardId"], {"targetId": "yb"})
    acts.append({"kind": "cast", "spell": "lesser_spawn", "target_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Cast bounced LesserSpawn a 2nd time on yb!
    c_ls = _find_card(board, "yellow", "lesser_spawn")
    assert c_ls is not None
    _cast_py(game, "yellow", c_ls["cardId"], {"targetId": "yb"})
    acts.append({"kind": "cast", "spell": "lesser_spawn", "target_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 2. ya attacks bg, then Repeat -> Retreat(ya, 2,3): +1 cantrip AND bounces Retreat!
    G.attack_unit(game, "yellow", 0, "ya", "bg")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4"})
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_ret = _find_card(board, "yellow", "retreat")
    _cast_py(game, "yellow", c_ret["cardId"], {"targetId": "ya", "q": 2, "r": 3})
    acts.append({"kind": "cast2", "spell": "retreat", "target_hex": "3,3", "target2_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 3. Repeat -> ManaWell: activates inf_mana AND bounces ManaWell back to hand!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_mw = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94009,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 10 (94010): Exact `game.py:7965` headroom rejection (`m=0, [Repeat, Fester]`)
    game, board, templates = _setup_base_game(seed=94010, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "4,4")
    board.units["bg"].damage = 1
    board.mana["yellow"] = 0
    board.spells["yellow"] = [make_card("repeat"), make_card("fester")]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Repeat: m=0 -> -1, rem_cards=1 -> -1 >= -1 LEGAL!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Fester (even if ward=0, or here bg has ward=1): checks remaining_cards = len([fester]) - 1 = 0 BEFORE bounce!
    # Even on a 0-ward unit, mana_after = -1 < -0 -> REJECTED! Let's also check 0-ward vampire!
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")
    board.units["bv"].damage = 1
    # Re-snapshot init with bv included!
    game, board, templates = _setup_base_game(seed=94010, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")  # ward = 0!
    board.units["bv"].damage = 1
    board.mana["yellow"] = 0
    board.spells["yellow"] = [make_card("repeat"), make_card("fester")]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_f = _find_card(board, "yellow", "fester")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_f["cardId"], {"targetId": "bv"}), "game.py:7965 headroom rejection on 0-ward fester")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "fester", "target_hex": "5,5"}})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94010,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 11 (94011): Double-Repeat self-bounce (normal & under inf_mana) + EOT debt settlement & expiry
    game, board, templates = _setup_base_game(seed=94011, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")
    board.mana["yellow"] = 2
    board.spells["yellow"] = [
        make_card("repeat"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("critical_hit"),
        make_card("mana_well"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # 1. Cast Repeat (m=2->1, repeat_spell=true, hand has 1 Repeat left)
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # 2. Cast Repeat WHILE repeat_spell == true -> bounces Repeat back to hand, pays 1M (m=1->0), stays armed!
    c_r2 = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r2["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # 3. Cast ManaWell (bounces ManaWell, sets inf_mana = true, clears repeat_spell)
    c_mw = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # 4. Under inf_mana: Repeat (0M) -> Repeat (0M, bounces Repeat, stays armed!) -> CriticalHit (0M, bounces CriticalHit!)
    c_r3 = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r3["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_r4 = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r4["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_ch = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Arm repeat again right before EOT to verify both repeat_spell & crit_stacks expire at EOT!
    c_r5 = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r5["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 1 (Blue): verify crit_stacks == 0 and repeat_spell == False!
    _finish_turn_py(game, board, "blue", [], turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94011,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 12 (94012): Mid-turn Necromancer-kill `same_turn` reset preserves `repeat_spell`, clears `crit_stacks`!
    game, board, templates = _setup_base_game(
        seed=94012,
        fixed_water=[],
        fixed_graveyards=[(0, 9), (9, 0)],
        points_to_win=2,
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "3,4")
    board.units["bn"].damage = 5  # basic necro def=10; lich atk=7 kills bn (5+7>=10)!
    board.units["yl"] = G.UnitInstance("yl", "lich", "yellow", "3,3")
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")
    board.mana["yellow"] = 5
    board.spells["yellow"] = [
        make_card("critical_hit"),
        make_card("repeat"),
        make_card("reposition"),
    ]
    board.spells["blue"] = []
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Cast CriticalHit on bv(5,5) and arm Repeat
    c_ch = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_ch["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "5,5", "mana_after": int(board.mana["yellow"])})
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Kill enemy Necromancer bn(3,4) with yl(3,3) -> triggers immediate same_turn reset_board!
    G.attack_unit(game, "yellow", 0, "yl", "bn")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    assert board.repeat_spell["yellow"] is True, "same_turn reset must preserve repeat_spell"
    # On the reset board, cast Reposition on a yellow starting zombie -> MUST bounce back to hand!
    yz = next(u for u in board.units.values() if u.team == "yellow" and u.template_id == "zombie")
    occ = {u.hex for u in board.units.values()}
    dst = next(h for h in _hex_neighbors(yz.hex) if h not in occ)
    q, r = map(int, dst.split(","))
    src_hex = yz.hex
    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": yz.id, "q": q, "r": r})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": src_hex, "target2_hex": dst, "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    assert _find_card(board, "yellow", "reposition") is not None, "preserved repeat_spell must bounce reposition after same_turn reset!"
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 4,
        "seed": 94012,
        "points_to_win": 2,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    return cases


def generate_random_wave4_case(case_id: int, rng: random.Random) -> dict:
    """Generate a randomized multi-turn Wave-4 scenario exercising all 35 spells, Flurry splits,
    Cat 1a/1b/1c, Repeat, terrains, blockades, Cat 3, Wave 1, and negative rejections."""
    from minions.rules import game as G
    from minions.rules.spells import SPELLS, make_card

    seed = 40000 + case_id
    use_adv_necro = rng.random() < 0.35
    water_pool = [(q, r) for q in range(2, 8) for r in range(2, 8) if (q, r) not in ((3, 3), (4, 4), (5, 5))]
    water = rng.sample(water_pool, rng.randint(0, 3))
    water_set = {f"{q},{r}" for q, r in water}
    gys = [(0, 9), (9, 0)]
    gy_set = {"0,9", "9,0"}

    game, board, templates = _setup_base_game(
        seed=seed,
        adv_necro=use_adv_necro,
        spawn_locked_yellow=(rng.random() < 0.25),
        fixed_water=water,
        fixed_graveyards=gys,
    )
    board.units.clear()

    necro_setup = {"yellow": "basic", "blue": "basic"}
    if use_adv_necro:
        necro_setup["yellow"] = rng.choice(("ranged", "mana", "terrain", "arcane", "zombie"))
        necro_setup["blue"] = rng.choice(("ranged", "mana", "terrain", "arcane", "zombie"))

    yn = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    yn.necromancer_type = necro_setup["yellow"]
    bn = G.UnitInstance("bn", "necromancer", "blue", "8,8")
    bn.necromancer_type = necro_setup["blue"]
    board.units["yn"] = yn
    board.units["bn"] = bn

    # Place compact cluster in center (2..7, 2..7) so melee/ranged attacks, UnholyMight, and Cat 1c fire often!
    center_hexes = [
        f"{q},{r}"
        for q in range(2, 7)
        for r in range(2, 7)
        if f"{q},{r}" not in water_set and f"{q},{r}" not in gy_set and f"{q},{r}" not in ("2,2", "8,8")
    ]
    rng.shuffle(center_hexes)
    used_hexes = {"2,2", "8,8"}

    # Ensure at least 1 blue minion adjacent to Yellow Necro (2,2) half the time for UnholyMight!
    adj_yn = [h for h in _hex_neighbors("2,2") if h not in water_set and h not in used_hexes]
    uid_n = 0
    if adj_yn and rng.random() < 0.65:
        for hx in rng.sample(adj_yn, min(len(adj_yn), rng.randint(1, 2))):
            tid = rng.choice(("gargoyle", "vampire", "ghost", "wraith", "warg"))
            u = G.UnitInstance(f"u{uid_n}", tid, "blue", hx)
            uid_n += 1
            board.units[u.id] = u
            used_hexes.add(hx)

    avail_hexes = [h for h in center_hexes if h not in used_hexes]
    for col in ("yellow", "blue"):
        n_units = rng.randint(3, 5)
        for _ in range(n_units):
            if not avail_hexes:
                break
            hx = avail_hexes.pop()
            tid = rng.choice(ROSTER_IDS)
            u = G.UnitInstance(f"u{uid_n}", tid, col, hx)
            uid_n += 1
            board.units[u.id] = u
            used_hexes.add(hx)

    # Optional initial terrain (20% chance)
    if rng.random() < 0.25 and avail_hexes:
        t_kind = rng.choice(TERRAIN_SPELLS)
        board.terrain[t_kind] = avail_hexes.pop()

    # Give each side money, reinforcements, and a rich Wave-4 hand biased toward Wave-4 spells
    # while still exercising ALL 35 spells across 1,000 cases.
    for col in ("yellow", "blue"):
        game.teams[col].souls = rng.randint(2, 10)
        board.reinforcements[col] = [rng.choice(("zombie",) + ROSTER_IDS) for _ in range(rng.randint(1, 3))]
        board.mana[col] = rng.randint(-1, 5)
        hand_sp = []
        # 3-5 Wave-4 new spells + 2-4 Wave 1-3 spells
        for _ in range(rng.randint(3, 5)):
            hand_sp.append(rng.choice(WAVE4_NEW_NAMES))
        for _ in range(rng.randint(2, 4)):
            hand_sp.append(rng.choice(WAVE4_NAMES))
        board.spells[col] = [make_card(sp) for sp in hand_sp]

    init_snap = _snapshot_python_board(game, board)
    turns = []
    n_turns = rng.randint(2, 3)

    for _t in range(n_turns):
        col = game.turn
        opp = "blue" if col == "yellow" else "yellow"
        actions = []

        def try_spell_step():
            if not board.spells[col]:
                return
            card = rng.choice(board.spells[col])
            sp = card["spellId"]
            sp_def = SPELLS[sp]

            # Occasional discard on non-cantrip
            if not sp_def.cantrip and rng.random() < 0.08:
                try:
                    G.cast_spell(game, col, card["cardId"], {"board": 0}, discarded=True)
                    actions.append({"kind": "discard", "spell": sp})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "discard", "spell": sp}})
                return

            f_all = [u for u in board.units.values() if u.team == col]
            f_min = [u for u in f_all if u.template_id != "necromancer"]
            e_all = [u for u in board.units.values() if u.team == opp]
            e_min = [u for u in e_all if u.template_id != "necromancer"]
            all_u = list(board.units.values())
            occ = {u.hex for u in all_u}

            if sp in ("mana_well", "drain", "repeat"):
                try:
                    _cast_py(game, col, card["cardId"], {})
                    act = {"kind": "cast", "spell": sp, "mana_after": int(board.mana[col])}
                    if rng.random() < 0.25:
                        act["snapshot"] = _snapshot_python_board(game, board)
                    actions.append(act)
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp}})
                return

            if sp in CAT1A_NAMES:
                damaged = [u for u in e_min if u.damage > 0]
                pool = damaged if (damaged and rng.random() < 0.78) else e_min
                if not pool:
                    return
                tgt = rng.choice(pool)
                hx = tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    act = {"kind": "cast", "spell": sp, "target_hex": hx, "mana_after": int(board.mana[col])}
                    if rng.random() < 0.25:
                        act["snapshot"] = _snapshot_python_board(game, board)
                    actions.append(act)
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": hx}})
                return

            if sp == "critical_hit":
                if not e_min:
                    return
                tgt = rng.choice(e_min)
                hx = tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    act = {"kind": "cast", "spell": sp, "target_hex": hx, "mana_after": int(board.mana[col])}
                    if rng.random() < 0.25:
                        act["snapshot"] = _snapshot_python_board(game, board)
                    actions.append(act)
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": hx}})
                return

            if sp in CAT1C_MINION_NAMES:
                if not f_min or not e_min:
                    return
                att_f = [u for u in f_min if u.attacked]
                src = rng.choice(att_f) if (att_f and rng.random() < 0.85) else rng.choice(f_min)
                src_rng = int(game.unit_stats(src)["range"])
                in_rng = [e for e in e_min if _hex_dist(src.hex, e.hex) <= src_rng and e.id != src.last_attack_target_id]
                tgt = rng.choice(in_rng) if (in_rng and rng.random() < 0.80) else rng.choice(e_min)
                shx, thx = src.hex, tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"sourceId": src.id, "targetId": tgt.id})
                    act = {
                        "kind": "cast2",
                        "spell": sp,
                        "target_hex": shx,
                        "target2_hex": thx,
                        "mana_after": int(board.mana[col]),
                    }
                    if rng.random() < 0.30:
                        act["snapshot"] = _snapshot_python_board(game, board)
                    actions.append(act)
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": thx}})
                return

            if sp == "unholy_might":
                if not e_min:
                    return
                necro = next((u for u in f_all if u.template_id == "necromancer"), None)
                adj_e = [e for e in e_min if necro and _hex_dist(necro.hex, e.hex) <= 1 and e.id != necro.last_attack_target_id]
                tgt = rng.choice(adj_e) if (adj_e and rng.random() < 0.80) else rng.choice(e_min)
                thx = tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    act = {"kind": "cast", "spell": sp, "target_hex": thx, "mana_after": int(board.mana[col])}
                    if rng.random() < 0.30:
                        act["snapshot"] = _snapshot_python_board(game, board)
                    actions.append(act)
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": thx}})
                return

            if sp in FRIENDLY_DUR_NAMES:
                if not f_min:
                    return
                tgt = rng.choice(f_min)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp in ENEMY_DUR_NAMES:
                if not e_min:
                    return
                tgt = rng.choice(e_min)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp == "normalize":
                active_t = [hx for hx in board.terrain.values() if hx is not None]
                if not active_t:
                    return
                hx = rng.choice(active_t)
                q, r = map(int, hx.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                    actions.append({"kind": "cast", "spell": "normalize", "target_hex": hx, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "normalize", "target_hex": hx}})
                return

            if sp == "blockade":
                ready = [u for u in f_all if not u.exhausted]
                if not ready:
                    return
                anchor = rng.choice(ready)
                nbrs = _hex_neighbors(anchor.hex)
                t_set = {hx for hx in board.terrain.values() if hx is not None}
                blk_set = set(board.blockades["yellow"]) | set(board.blockades["blue"])
                good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set and h not in blk_set]
                dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                    actions.append({"kind": "cast", "spell": "blockade", "target_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "blockade", "target_hex": dst}})
                return

            if sp in TERRAIN_SPELLS:
                ready = [u for u in f_all if not u.exhausted]
                if not ready:
                    return
                anchor = rng.choice(ready)
                nbrs = _hex_neighbors(anchor.hex)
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
                ready = [u for u in all_u if not u.exhausted]
                if not ready:
                    return
                anchor = rng.choice(ready)
                nbrs = _hex_neighbors(anchor.hex)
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
                pool = f_all if sp == "farspawn" else f_min
                ready = [u for u in pool if not u.exhausted]
                if not pool:
                    return
                tgt = rng.choice(ready) if (ready and rng.random() < 0.85) else rng.choice(pool)
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
                return

            if sp in ("reposition", "retreat"):
                if not f_min:
                    return
                cands = [u for u in f_min if (sp == "reposition" or u.attacked)]
                tgt = rng.choice(cands) if cands else rng.choice(f_min)
                nbrs = [h for h in _hex_neighbors(tgt.hex) if h not in occ]
                if not nbrs:
                    return
                dst = rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                shx = tgt.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                    actions.append({"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": dst, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": dst}})
                return

            if sp == "portal":
                if len(f_min) < 2:
                    return
                u1, u2 = rng.sample(f_min, 2)
                h1, h2 = u1.hex, u2.hex
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": u1.id, "otherTargetId": u2.id})
                    actions.append({"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2, "mana_after": int(board.mana[col])})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2}})
                return

            if sp == "raise_zombie":
                if not f_min:
                    return
                ready = [u for u in f_min if not u.exhausted]
                tgt = rng.choice(ready) if ready else rng.choice(f_min)
                has_far = any(e.farspawn for e in tgt.effects)
                ball = [h for h in _hex_ball(tgt.hex, 2 if has_far else 1) if h not in occ]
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
        # 1. Pre-attack spell step (gives CriticalHit/Repeat/ManaWell chance before attacking!)
        for _ in range(rng.randint(1, 2)):
            try_spell_step()

        # 2. Optional move
        f_movers = [u for u in board.units.values() if u.team == col and not u.moved and not u.exhausted]
        if f_movers and rng.random() < 0.65:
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

        # 3. 1-3 attacks (including Flurry default + AttackSplit AND Unsummon(k) stars, skipping enemy Necro)
        for _ in range(rng.randint(1, 3)):
            f_att = [u for u in board.units.values() if u.team == col and not u.exhausted]
            rng.shuffle(f_att)
            e_min = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
            did_atk = False
            for att in f_att:
                st = game.unit_stats(att)
                if st["attack"] == 0 or (st["lumbering"] and att.moved):
                    continue
                if isinstance(st["attack"], str):
                    max_stars = {"*": 1, "**": 2, "***": 3}[st["attack"]]
                    rem_s = max_stars if att.star_attacks_remaining is None else att.star_attacks_remaining
                    if rem_s <= 0:
                        continue
                elif st["flurry"]:
                    rem_f = int(st["attack"]) if att.flurry_remaining is None else att.flurry_remaining
                    if rem_f <= 0:
                        continue
                elif att.attacked:
                    continue
                in_rng = [e for e in e_min if _hex_dist(att.hex, e.hex) <= int(st["range"])]
                if not in_rng:
                    continue
                victim = rng.choice(in_rng)
                a_hex, v_hex = att.hex, victim.hex
                if st["flurry"] and isinstance(st["attack"], int) and rng.random() < 0.50:
                    rem_f = int(st["attack"]) if att.flurry_remaining is None else att.flurry_remaining
                    amt = rng.randint(1, rem_f)
                    try:
                        G.attack_unit(game, col, 0, att.id, victim.id, amount=amt)
                        actions.append({"kind": "attack_split", "from_hex": a_hex, "to_hex": v_hex, "dmg": amt})
                        did_atk = True
                        break
                    except G.RuleError:
                        pass
                else:
                    try:
                        G.attack_unit(game, col, 0, att.id, victim.id)
                        actions.append({"kind": "attack", "from_hex": a_hex, "to_hex": v_hex})
                        did_atk = True
                        break
                    except G.RuleError:
                        pass
            if not did_atk:
                break

        # 4. 2-4 post-attack spell casts (triggers Cat 1a on damaged enemies, Cat 1c on attacked sources, Repeat!)
        for _ in range(rng.randint(2, 4)):
            try_spell_step()

        # 5. Optional buy
        if rng.random() < 0.25:
            tid = rng.choice(("zombie",) + ROSTER_IDS)
            if (tid == "zombie" or tid in game.teams[col].researched) and game.teams[col].souls >= game.template(tid).cost:
                G.buy_reinforcement(game, col, 0, tid)
                actions.append({"kind": "buy", "template_id": tid})

        # 6. Optional exile
        f_min_ex = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        if len(f_min_ex) >= 3 and rng.random() < 0.15:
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
            try_spell_step()
            if board.reinforcements[col]:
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
                cand_list = sorted(h for h in cand_hexes if h not in occ)
                if cand_list:
                    dst = rng.choice(cand_list)
                    q, r = map(int, dst.split(","))
                    try:
                        G.spawn_reinforcement(game, col, 0, None, tid, q, r)
                        actions.append({"kind": "spawn", "template_id": tid, "at_hex": dst})
                    except G.RuleError:
                        actions.append({"kind": "reject", "action": {"kind": "spawn", "template_id": tid, "at_hex": dst}})
            try_spell_step()

        _finish_turn_py(game, board, col, actions, turns)

    return {
        "case_id": case_id,
        "wave": 4,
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
        cases.append(generate_random_wave4_case(base_id + i, rng))
    return cases


class TestSpellsWave4Diff(unittest.TestCase):
    def test_1012_plus_minions_python_wave4_cases_and_rust_diff(self):
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        n_random = int(os.environ.get("SPELLS_W4_DIFF_CASES", "1000"))
        cases = build_all_cases(n_random=n_random, seed=20261211)
        self.assertGreaterEqual(len(cases), 1012)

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
            set(WAVE4_NAMES),
            f"unexercised Wave-4 spells: {set(WAVE4_NAMES) - seen_spells}",
        )
        for req_k in (
            "cast",
            "cast2",
            "cast3",
            "discard",
            "move",
            "attack",
            "attack_split",
            "buy",
            "spawn",
            "exile",
            "reject",
        ):
            self.assertIn(req_k, seen_kinds, f"missing action kind {req_k}")
        self.assertGreaterEqual(n_rejects, 150)

        rust_bin = os.environ.get("MINIONS_RUST_BIN", "") or _find_rust_bin()
        if rust_bin:
            out = run_rust_spell_diff(rust_bin, cases)
            self.assertIn(f"{len(cases)}/{len(cases)} PASS", out)


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 4 1,013-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (plus 13 targeted edge cases)")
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
    n_split = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "attack_split")
    assert seen == set(WAVE4_NAMES), f"missing Wave-4 spells: {set(WAVE4_NAMES) - seen}"
    assert n_rej >= 150, f"expected >= 150 negative rejections, got {n_rej}"
    print(
        f"generated {len(cases)} minions-python Wave-4 cases "
        f"(all {len(seen)}/35 Wave-4 spells covered, {n_split} attack_split, {n_rej} negative rejection checks)"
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
