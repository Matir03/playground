#!/usr/bin/env python3
"""Spell Era Wave 2 — 1,000+-Case `minions-python` Differential Fuzz Harness (`test_spells_wave2_diff.py`).

Tests all 19 Wave-2 spells (12 Wave 1 + 7 Cat 3: `reposition`, `portal`, `retreat`, `spawn`,
`lesser_spawn`, `farspawn`, `raise_zombie`) plus `move`, `attack`, `buy`, `spawn`, `exile`,
`discard`, and negative legality (`reject`) against the ground-truth `minions-python` rules engine
(`minions.rules.game`, `ai_version=None` for human-reducer parity per Carbon M8) and streams
every generated case live to `<rust-bin> spell-diff` asserting 0 mismatches across:
  - board units, template IDs, effective stats (incl. `spawn`), damage, `exhausted`, `attacked`, `moved`
  - `mana`, `infinite_mana`, `mana_drains`, `hands`, `money` (`souls`), `reinforcements`
  - `manaDebtDiscards` and `turnSpellDraws` EOT settlement across multi-turn play
  - both positive legality AND negative rejection parity (`RuleError` <-> Rust `!Minions::is_legal`).

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave2_diff.py --cases 1000 --rust-bin target/debug/minions-engine
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave2_diff.py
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

import minions_lattice_learner as L  # noqa: E402

WAVE1_NAMES = tuple(L.SPELL_NAMES[i] for i in L.WAVE1_SPELL_IDS)
CAT3_NAMES = tuple(L.SPELL_NAMES[i] for i in L.CAT3_SPELL_IDS)
WAVE2_NAMES = tuple(L.SPELL_NAMES[i] for i in L.WAVE2_SPELL_IDS)

FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent")
ENEMY_DUR_NAMES = ("weaken", "nerf", "ray_of_enfeeblement", "freeze_ray", "lumbering", "shackle", "wing_clip")
GLOBAL_W1_NAMES = ("drain", "mana_well")

# Representative subset of minions-python EXISTING_UNITS exercising every keyword
# (flying, ward, blink, spawn, lumbering, persistent, symbolic **, ranged, fast).
ROSTER_IDS = ("warg", "ghost", "haunt", "serpent", "gargoyle", "sorcerer", "lich")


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
    return {
        "turn": game.turn,
        "turn_number": int(game.turn_number),
        "spawn_locked": {c: bool(board.spawn_locked.get(c, False)) for c in ("yellow", "blue")},
        "water": sorted(f"{h.q},{h.r}" for h in board.map.water),
        "graveyards": sorted(f"{h.q},{h.r}" for h in board.map.graveyards),
        "money": {c: int(game.teams[c].souls) for c in ("yellow", "blue")},
        "reinforcements": {c: sorted(board.reinforcements[c]) for c in ("yellow", "blue")},
        "mana": {c: int(board.mana[c]) for c in ("yellow", "blue")},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in ("yellow", "blue")},
        "mana_drains": {c: int(board.mana_drains[c]) for c in ("yellow", "blue")},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in ("yellow", "blue")},
        "units": units_snap,
    }


def _setup_base_game(seed: int, adv_necro: bool = False, spawn_locked_yellow: bool = False, fixed_water=None):
    from minions.rules import game as G
    from minions.rules import units as U
    from minions.rules.spells import SPELLS

    game = G.create_game(1, seed=seed, advanced_necromancers=adv_necro)
    board = game.boards[0]
    board.spawn_locked["yellow"] = bool(spawn_locked_yellow)
    board.spawn_locked["blue"] = False
    if fixed_water is not None:
        board.map.water = {G.Hex(q, r) for q, r in fixed_water}

    # Register roster units in game.unit_catalog and both teams' researched sets.
    existing_by_id = {u.id: u for u in U.EXISTING_UNITS}
    templates = {}
    for tid in ROSTER_IDS:
        tpl = existing_by_id[tid]
        game.unit_catalog[tid] = tpl
        game.teams["yellow"].researched[tid] = 1
        game.teams["blue"].researched[tid] = 1
        templates[tid] = _template_dict(tpl)

    # Restrict decks to Wave-2 cards.
    w2_deck = [sp for sp in WAVE2_NAMES for _ in range(SPELLS[sp].count)]
    rng_d = random.Random(seed ^ 0x55AA)
    for col in ("yellow", "blue"):
        d = list(w2_deck)
        rng_d.shuffle(d)
        game.teams[col].deck = d

    return game, board, templates


def _cast_py(game, col: str, card_id: str, payload: dict):
    """Execute cast_spell via human reducer (`ai_version=None`) per Carbon M8."""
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


def _unit_at_hex(board, hx: str):
    return next((u for u in board.units.values() if u.hex == hx), None)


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
    """8 focused deterministic cases covering every edge case in #1575 §4.1 and #1579 M8."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    cases = []

    # ── Case 0: Reposition (water rejection, flying over water, freshly-spawned exhausted shift,
    #    chained 2-step shift, preserves attacked for reposition -> retreat, Necro rejection) ──
    game, board, templates = _setup_base_game(seed=90000, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")  # adj to water (2,3) & (3,2)
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "3,3")  # flying, adj to water (2,3), (3,2)
    board.units["yz"] = G.UnitInstance("yz", "zombie", "yellow", "1,1")
    board.units["be"] = G.UnitInstance("be", "gargoyle", "blue", "2,1")  # adj to yw (2,2), def=7
    board.reinforcements["yellow"] = ["warg"]
    board.reinforcements["blue"] = []
    game.teams["yellow"].souls = 5
    game.teams["blue"].souls = 4
    board.spells["yellow"] = [
        make_card("reposition"),
        make_card("reposition"),
        make_card("reposition"),
        make_card("reposition"),
        make_card("retreat"),
    ]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Reject: reposition Necro
    c_rep = _find_card(board, "yellow", "reposition")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "yn", "q": 0, "r": 1}), "repo necro")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "reposition", "target_hex": "0,0", "target2_hex": "0,1"}})

    # Reject: reposition non-flying warg onto water (2,3)
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "yw", "q": 2, "r": 3}), "repo warg water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "reposition", "target_hex": "2,2", "target2_hex": "2,3"}})

    # Reject: retreat non-attacked warg
    c_ret = _find_card(board, "yellow", "retreat")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_ret["cardId"], {"targetId": "yw", "q": 1, "r": 2}), "retreat non-attacked")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "retreat", "target_hex": "2,2", "target2_hex": "1,2"}})

    # Attack be (2,1) with yw (2,2), then reposition yw 2,2 -> 1,2, then retreat yw 1,2 -> 0,2!
    G.attack_unit(game, "yellow", 0, "yw", "be")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,1", "snapshot": _snapshot_python_board(game, board)})

    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "yw", "q": 1, "r": 2})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": "2,2", "target2_hex": "1,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    c_ret = _find_card(board, "yellow", "retreat")
    _cast_py(game, "yellow", c_ret["cardId"], {"targetId": "yw", "q": 0, "r": 2})
    acts.append({"kind": "cast2", "spell": "retreat", "target_hex": "1,2", "target2_hex": "0,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # Flying ghost repositions onto water (2,3)!
    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "yg", "q": 2, "r": 3})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": "3,3", "target2_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # Enter PHASE_SPAWN, spawn warg at 0,1 (exhausted), then chained 2-step reposition 0,1 -> 1,1? (1,1 occupied) -> 1,2 -> 2,2!
    acts.append({"kind": "end_phase"})
    u_sp, _ = G.spawn_reinforcement(game, "yellow", 0, None, "warg", 0, 1)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "0,1", "snapshot": _snapshot_python_board(game, board)})

    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": u_sp.id, "q": 1, "r": 2})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": "0,1", "target2_hex": "1,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": u_sp.id, "q": 2, "r": 2})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": "1,2", "target2_hex": "2,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90000,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 1: Portal (mutual water check, freshly-spawned + existing swap, exhausts both,
    #    Necro/self rejection, reverse target order) ──
    game, board, templates = _setup_base_game(seed=90001, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,4")
    board.units["yg_w"] = G.UnitInstance("yg_w", "ghost", "yellow", "2,3")  # on water
    board.units["yg2"] = G.UnitInstance("yg2", "gargoyle", "yellow", "5,5")  # flying on water (5,5)
    board.reinforcements["yellow"] = ["warg"]
    board.reinforcements["blue"] = []
    game.teams["yellow"].souls = 4
    game.teams["blue"].souls = 4
    board.spells["yellow"] = [make_card("portal"), make_card("portal")]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_p = _find_card(board, "yellow", "portal")
    # Reject self-portal
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_p["cardId"], {"targetId": "yw", "otherTargetId": "yw"}), "portal self")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": "4,4", "target2_hex": "4,4"}})
    # Reject Necro portal
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_p["cardId"], {"targetId": "yn", "otherTargetId": "yw"}), "portal necro")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": "0,0", "target2_hex": "4,4"}})
    # Reject warg (land) <-> ghost (water 2,3)
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_p["cardId"], {"targetId": "yw", "otherTargetId": "yg_w"}), "portal warg to water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": "4,4", "target2_hex": "2,3"}})

    # Legal: flying ghost (2,3) <-> flying gargoyle (5,5) in reverse order (5,5, 2,3)!
    _cast_py(game, "yellow", c_p["cardId"], {"targetId": "yg2", "otherTargetId": "yg_w"})
    acts.append({"kind": "cast2", "spell": "portal", "target_hex": "5,5", "target2_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # Spawn freshly-exhausted warg at 1,0 and portal with ready warg at 4,4 -> exhausts both!
    acts.append({"kind": "end_phase"})
    u_sp, _ = G.spawn_reinforcement(game, "yellow", 0, None, "warg", 1, 0)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "1,0", "snapshot": _snapshot_python_board(game, board)})
    c_p = _find_card(board, "yellow", "portal")
    _cast_py(game, "yellow", c_p["cardId"], {"targetId": u_sp.id, "otherTargetId": "yw"})
    acts.append({"kind": "cast2", "spell": "portal", "target_hex": "1,0", "target2_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90001,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 2: Retreat Cantrip +1 before debt under mana=-1 with last card in hand ──
    game, board, templates = _setup_base_game(seed=90002, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,4", attacked=True)
    board.mana["yellow"] = -1
    board.reinforcements["yellow"] = []
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [make_card("retreat")]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_ret = _find_card(board, "yellow", "retreat")
    _cast_py(game, "yellow", c_ret["cardId"], {"targetId": "yw", "q": 4, "r": 5})
    acts.append({"kind": "cast2", "spell": "retreat", "target_hex": "4,4", "target2_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90002,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 3: Spawn (M8: allowed on native/already-granted spawn, rejects exhausted/Necro,
    #    does NOT consume lesser_spawn/farspawn when covered) ──
    game, board, templates = _setup_base_game(seed=90003, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,4")
    board.units["yz"] = G.UnitInstance("yz", "zombie", "yellow", "6,6")  # native spawn=True
    board.units["ye"] = G.UnitInstance("ye", "warg", "yellow", "7,7", exhausted=True)
    board.reinforcements["yellow"] = ["warg", "warg"]
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [
        make_card("lesser_spawn"),
        make_card("spawn"),
        make_card("spawn"),
        make_card("spawn"),
    ]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_sp = _find_card(board, "yellow", "spawn")
    # Reject exhausted minion (human reducer ai_version=None)
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "ye"}), "spawn exhausted")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "spawn", "target_hex": "7,7"}})
    # Reject Necromancer
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "yn"}), "spawn necro")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "spawn", "target_hex": "0,0"}})

    # M8: Spawn on native-spawn zombie (6,6) IS LEGAL!
    _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "yz"})
    acts.append({"kind": "cast", "spell": "spawn", "target_hex": "6,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # Cast lesser_spawn + spawn + second spawn on yw (4,4), then spawn adjacent -> lesser_spawn NOT consumed!
    c_ls = _find_card(board, "yellow", "lesser_spawn")
    _cast_py(game, "yellow", c_ls["cardId"], {"targetId": "yw"})
    acts.append({"kind": "cast", "spell": "lesser_spawn", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    c_sp = _find_card(board, "yellow", "spawn")
    _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "yw"})
    acts.append({"kind": "cast", "spell": "spawn", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    c_sp = _find_card(board, "yellow", "spawn")
    _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "yw"})
    acts.append({"kind": "cast", "spell": "spawn", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    acts.append({"kind": "end_phase"})
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 4, 5)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "4,5", "snapshot": _snapshot_python_board(game, board)})
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 5, 4)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90003,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 4: LesserSpawn + Farspawn (Necro target!), newest grant tie-break, 3-banner cap ──
    game, board, templates = _setup_base_game(seed=90004, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,4")
    board.reinforcements["yellow"] = ["warg", "warg", "warg"]
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [
        make_card("lesser_spawn"),
        make_card("farspawn"),
        make_card("lesser_spawn"),
        make_card("farspawn"),
        make_card("farspawn"),
        make_card("spawn"),
    ]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    # Farspawn on Necromancer (0,0) IS LEGAL!
    c_fs = _find_card(board, "yellow", "farspawn")
    _cast_py(game, "yellow", c_fs["cardId"], {"targetId": "yn"})
    acts.append({"kind": "cast", "spell": "farspawn", "target_hex": "0,0", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # Stack 3 banners on yw (4,4): lesser_spawn (#2), lesser_spawn (#3), farspawn (#4)
    for sp_name in ("lesser_spawn", "lesser_spawn", "farspawn"):
        c = _find_card(board, "yellow", sp_name)
        _cast_py(game, "yellow", c["cardId"], {"targetId": "yw"})
        acts.append({"kind": "cast", "spell": sp_name, "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    # 4th banner on yw (4,4) MUST be rejected!
    c_fs4 = _find_card(board, "yellow", "farspawn")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_fs4["cardId"], {"targetId": "yw"}), "4th banner")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "farspawn", "target_hex": "4,4"}})

    # Enter PHASE_SPAWN: spawn adj to yw (4,5) consumes NEWEST grant (farspawn #4), freeing a banner slot
    # AND leaving only lesser_spawn (reach=1), so dist-2 spawn at (4,6) MUST now be rejected!
    acts.append({"kind": "end_phase"})
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 4, 5)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "4,5", "snapshot": _snapshot_python_board(game, board)})

    _assert_py_reject(lambda: G.spawn_reinforcement(game, "yellow", 0, None, "warg", 4, 6), "dist-2 after farspawn consumed")
    acts.append({"kind": "reject", "action": {"kind": "spawn", "template_id": "warg", "at_hex": "4,6"}})

    # Now 1 slot is free on yw (2 banners) -> casting farspawn succeeds again -> dist-2 spawn (4,6) succeeds!
    c_fs4 = _find_card(board, "yellow", "farspawn")
    _cast_py(game, "yellow", c_fs4["cardId"], {"targetId": "yw"})
    acts.append({"kind": "cast", "spell": "farspawn", "target_hex": "4,4", "mana_after": int(board.mana["yellow"])})

    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 4, 6)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "4,6", "snapshot": _snapshot_python_board(game, board)})

    # Dist-2 spawn from Necromancer (0,0) at (0,2) consumes Necro's farspawn!
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 0, 2)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "0,2", "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90004,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 5: RaiseZombie (adj free zombie, dist-2 consuming farspawn, rejects dist-2 w/o farspawn,
    #    water, Necro, exhausted; M8: RaiseZombie in PHASE_ATTACK followed by Move(anchor) is legal!) ──
    game, board, templates = _setup_base_game(seed=90005, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")  # adj to water (2,3)
    board.units["ye"] = G.UnitInstance("ye", "warg", "yellow", "7,7", exhausted=True)
    board.reinforcements["yellow"] = []
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [
        make_card("raise_zombie"),
        make_card("raise_zombie"),
        make_card("farspawn"),
    ]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_rz = _find_card(board, "yellow", "raise_zombie")
    # Rejects: Necro anchor, exhausted anchor, water hex, dist-2 without farspawn
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yn", "q": 0, "r": 1}), "rz necro")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "0,0", "target2_hex": "0,1"}})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "ye", "q": 7, "r": 6}), "rz exhausted")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "7,7", "target2_hex": "7,6"}})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yw", "q": 2, "r": 3}), "rz water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "2,2", "target2_hex": "2,3"}})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yw", "q": 4, "r": 4}), "rz dist2 no farspawn")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "2,2", "target2_hex": "4,4"}})

    # Legal: RaiseZombie dist-1 in PHASE_ATTACK, then Move(yw) (M8 parity with b84a5f0!)
    _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yw", "q": 1, "r": 2})
    acts.append({"kind": "cast2", "spell": "raise_zombie", "target_hex": "2,2", "target2_hex": "1,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    G.move_unit(game, "yellow", 0, "yw", 4, 4)
    acts.append({"kind": "move", "from_hex": "2,2", "to_hex": "4,4", "snapshot": _snapshot_python_board(game, board)})

    # Cast Farspawn on yw (4,4), then RaiseZombie dist-2 at (4,6) consuming Farspawn!
    c_fs = _find_card(board, "yellow", "farspawn")
    _cast_py(game, "yellow", c_fs["cardId"], {"targetId": "yw"})
    acts.append({"kind": "cast", "spell": "farspawn", "target_hex": "4,4", "mana_after": int(board.mana["yellow"])})

    c_rz = _find_card(board, "yellow", "raise_zombie")
    _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yw", "q": 4, "r": 6})
    acts.append({"kind": "cast2", "spell": "raise_zombie", "target_hex": "4,4", "target2_hex": "4,6", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90005,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 6: RaiseZombie rejected when spawn_locked == True ──
    game, board, templates = _setup_base_game(seed=90006, adv_necro=False, spawn_locked_yellow=True, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,4")
    board.reinforcements["yellow"] = []
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [make_card("raise_zombie")]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []

    c_rz = _find_card(board, "yellow", "raise_zombie")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rz["cardId"], {"targetId": "yw", "q": 4, "r": 5}), "rz spawn_locked")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": "4,4", "target2_hex": "4,5"}})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90006,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    # ── Case 7: Wave 1 + Cat 3 interactions (WingClip/Shackle preserved across reposition/portal,
    #    Shield/Protection preserved across shift, Drain + LesserSpawn/Retreat cantrip recovery,
    #    blink exile + grant relocation across move) ──
    game, board, templates = _setup_base_game(seed=90007, adv_necro=False, spawn_locked_yellow=False, fixed_water=[(2, 3), (5, 5)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yh"] = G.UnitInstance("yh", "haunt", "yellow", "4,4")  # blink=True
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "5,4")
    board.units["bg"] = G.UnitInstance("bg", "ghost", "blue", "3,3")  # flying, adj to water (2,3)
    board.units["bw"] = G.UnitInstance("bw", "warg", "blue", "6,6")
    board.reinforcements["yellow"] = ["warg"]
    board.reinforcements["blue"] = []
    board.spells["yellow"] = [
        make_card("wing_clip"),
        make_card("shackle"),
        make_card("drain"),
        make_card("shield"),
        make_card("protection"),
        make_card("farspawn"),
        make_card("reposition"),
    ]
    board.spells["blue"] = [
        make_card("reposition"),
        make_card("portal"),
        make_card("lesser_spawn"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    # Turn 0 (Yellow): WingClip + Shackle on bg (3,3), Drain Blue, Shield+Protection+Farspawn on yw (5,4),
    # blink-exile yh (4,4) -> returns haunt to reinforcements, move yw (5,4) -> (4,4) relocating grants & durs,
    # spawn haunt from reinforcements via Farspawn dist-2 at (4,6), reposition yw -> (4,5).
    acts_y = []
    for sp_name, tid, th in (
        ("wing_clip", "bg", "3,3"),
        ("shackle", "bg", "3,3"),
        ("drain", None, None),
        ("protection", "yw", "5,4"),
        ("shield", "yw", "5,4"),
        ("farspawn", "yw", "5,4"),
    ):
        c = _find_card(board, "yellow", sp_name)
        payload = {"targetId": tid} if tid is not None else {}
        _cast_py(game, "yellow", c["cardId"], payload)
        acts_y.append({"kind": "cast", "spell": sp_name, "target_hex": th, "mana_after": int(board.mana["yellow"])})

    G.blink_unit(game, "yellow", 0, "yh")
    acts_y.append({"kind": "exile", "target_hex": "4,4", "snapshot": _snapshot_python_board(game, board)})

    G.move_unit(game, "yellow", 0, "yw", 4, 4)
    acts_y.append({"kind": "move", "from_hex": "5,4", "to_hex": "4,4", "snapshot": _snapshot_python_board(game, board)})

    acts_y.append({"kind": "end_phase"})
    G.spawn_reinforcement(game, "yellow", 0, None, "haunt", 4, 6)
    acts_y.append({"kind": "spawn", "template_id": "haunt", "at_hex": "4,6", "snapshot": _snapshot_python_board(game, board)})

    c_rep = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rep["cardId"], {"targetId": "yw", "q": 4, "r": 5})
    acts_y.append({"kind": "cast2", "spell": "reposition", "target_hex": "4,4", "target2_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts_y, turns)

    # Turn 1 (Blue): drained to mana=-1; bg (3,3) is WingClipped+Shackled!
    # Reject reposition bg onto water (2,3) because WingClip removed flying!
    # Cast lesser_spawn (Cantrip +1 -> mana=0) on bw (6,6), reposition bg (3,3)->(3,4), portal bg<->bw
    # preserving WingClip+Shackle across both reposition and portal!
    acts_b = []
    c_rep = _find_card(board, "blue", "reposition")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_rep["cardId"], {"targetId": "bg", "q": 2, "r": 3}), "wingclipped ghost repo water")
    acts_b.append({"kind": "reject", "action": {"kind": "cast2", "spell": "reposition", "target_hex": "3,3", "target2_hex": "2,3"}})

    c_ls = _find_card(board, "blue", "lesser_spawn")
    _cast_py(game, "blue", c_ls["cardId"], {"targetId": "bw"})
    acts_b.append({"kind": "cast", "spell": "lesser_spawn", "target_hex": "6,6", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})

    c_rep = _find_card(board, "blue", "reposition")
    _cast_py(game, "blue", c_rep["cardId"], {"targetId": "bg", "q": 3, "r": 4})
    acts_b.append({"kind": "cast2", "spell": "reposition", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})

    c_p = _find_card(board, "blue", "portal")
    _cast_py(game, "blue", c_p["cardId"], {"targetId": "bg", "otherTargetId": "bw"})
    acts_b.append({"kind": "cast2", "spell": "portal", "target_hex": "3,4", "target2_hex": "6,6", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})

    _finish_turn_py(game, board, "blue", acts_b, turns)
    cases.append({
        "case_id": len(cases),
        "wave": 2,
        "seed": 90007,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    })

    return cases


def generate_random_wave2_case(case_id: int, rng: random.Random) -> dict:
    """Generate and execute one randomized multi-turn Wave-2 scenario across all 19 spells,
    moves, attacks, buys, spawns, exiles, and negative rejection probes."""
    from minions.rules import game as G
    from minions.rules.spells import SPELLS, make_card

    seed = 20000 + case_id
    use_adv_necro = (case_id % 3 == 0)
    spawn_locked_y = (case_id % 11 == 0)
    game, board, templates = _setup_base_game(seed=seed, adv_necro=use_adv_necro, spawn_locked_yellow=spawn_locked_y)

    necro_setup = {"yellow": "basic", "blue": "basic"}
    if use_adv_necro:
        for col in ("yellow", "blue"):
            if rng.random() < 0.4:
                necro = next((u for u in board.units.values() if u.team == col and u.template_id == "necromancer"), None)
                if necro is not None:
                    necro.necromancer_type = "mana"
                    necro_setup[col] = "mana"

    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    occupied = {u.hex for u in board.units.values()}
    all_hexes = [f"{q},{r}" for q in range(10) for r in range(10)]
    land_hexes = [h for h in all_hexes if h not in water_set and h not in occupied]
    water_hexes = [h for h in all_hexes if h in water_set and h not in occupied]
    rng.shuffle(land_hexes)
    rng.shuffle(water_hexes)

    # Place 2-3 minions per side, deliberately putting some adjacent to each other so attacks & retreats happen!
    cluster_centers = [h for h in land_hexes if 2 <= int(h.split(",")[0]) <= 7 and 2 <= int(h.split(",")[1]) <= 7]
    anchor_h = cluster_centers[0] if cluster_centers else land_hexes[0]
    land_hexes.remove(anchor_h)
    adj_land = [h for h in _hex_neighbors(anchor_h) if h in land_hexes]
    rng.shuffle(adj_land)

    def _place(uid, tid, col, hx, exhausted=False):
        board.units[uid] = G.UnitInstance(uid, tid, col, hx, exhausted=exhausted)
        occupied.add(hx)
        if hx in land_hexes:
            land_hexes.remove(hx)
        if hx in water_hexes:
            water_hexes.remove(hx)

    _place(f"y_m0_{case_id}", rng.choice(ROSTER_IDS), "yellow", anchor_h)
    if adj_land:
        _place(f"b_m0_{case_id}", rng.choice(ROSTER_IDS), "blue", adj_land[0])
    for col in ("yellow", "blue"):
        for k in range(1, 3):
            tid = rng.choice(ROSTER_IDS)
            if tid in ("ghost", "gargoyle") and water_hexes and rng.random() < 0.35:
                hx = water_hexes[0]
            elif land_hexes:
                hx = land_hexes[0]
            else:
                break
            _place(f"{col[0]}_m{k}_{case_id}", tid, col, hx, exhausted=(k == 2 and rng.random() < 0.25))

    # Give money & reinforcements so buy/spawn are exercised cleanly.
    game.teams["yellow"].souls = rng.randint(3, 10)
    game.teams["blue"].souls = rng.randint(3, 10)
    board.reinforcements["yellow"] = [rng.choice(("zombie",) + ROSTER_IDS) for _ in range(rng.randint(1, 3))]
    board.reinforcements["blue"] = [rng.choice(("zombie",) + ROSTER_IDS) for _ in range(rng.randint(1, 3))]

    # Deal 4-7 Wave-2 cards biasing ~55% Cat 3 + ~45% Wave 1 so all 19 spells get heavy coverage.
    for col in ("yellow", "blue"):
        hand_sz = rng.randint(4, 7)
        cards = []
        for _ in range(hand_sz):
            sp = rng.choice(CAT3_NAMES) if rng.random() < 0.55 else rng.choice(WAVE1_NAMES)
            cards.append(make_card(sp))
        board.spells[col] = cards

    init_snap = _snapshot_python_board(game, board)
    turns = []

    for t_idx in range(2):
        col = game.turn
        opp = "blue" if col == "yellow" else "yellow"
        actions = []

        # Helper: execute a spell cast attempt (Cat 3 or Wave 1), emitting either legal action or occasional reject probe.
        def try_spell_step(in_spawn_phase: bool):
            if not board.spells[col]:
                return
            card = rng.choice(board.spells[col])
            sp = card["spellId"]
            sp_obj = SPELLS[sp]

            # Occasional voluntary non-cantrip discard
            if not sp_obj.cantrip and (board.mana[col] < 0 or rng.random() < 0.12):
                G.cast_spell(game, col, card["cardId"], {"board": 0}, discarded=True)
                actions.append({"kind": "discard", "spell": sp})
                return

            f_minions = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
            f_all = [u for u in board.units.values() if u.team == col]
            e_minions = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
            occ = {u.hex for u in board.units.values()}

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

            if sp in ("spawn", "lesser_spawn", "farspawn"):
                pool = f_all if sp == "farspawn" else f_minions
                if not pool:
                    return
                # Prefer ready targets 80% of the time, exhausted/illegal 20% to test rejection parity!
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

        # ── PHASE_ATTACK: moves, attacks (on enemy minions only), optional buy/exile, spells ──
        # 1. Optional move of 1 friendly unit
        f_movers = [u for u in board.units.values() if u.team == col and not u.moved and not u.exhausted]
        if f_movers and rng.random() < 0.55:
            u = rng.choice(f_movers)
            st = game.unit_stats(u)
            occ = {x.hex for x in board.units.values()}
            cands = [h for h in _hex_neighbors(u.hex) if h not in occ and (st["flying"] or h not in water_set)]
            if cands:
                dst = rng.choice(cands)
                q, r = map(int, dst.split(","))
                src = u.hex
                try:
                    G.move_unit(game, col, 0, u.id, q, r)
                    actions.append({"kind": "move", "from_hex": src, "to_hex": dst})
                except G.RuleError:
                    pass

        # 2. Optional attack on an enemy minion (never enemy Necromancer so board does not reset mid-test)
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

        # 3. 1-2 spells in PHASE_ATTACK
        for _ in range(rng.randint(1, 2)):
            try_spell_step(in_spawn_phase=False)

        # 4. Optional buy
        if rng.random() < 0.35:
            tid = rng.choice(("zombie",) + ROSTER_IDS)
            if game.teams[col].souls >= game.template(tid).cost:
                G.buy_reinforcement(game, col, 0, tid)
                actions.append({"kind": "buy", "template_id": tid})

        # 5. Optional exile (blink if ready & blink, else sacrifice)
        f_min_ex = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        if len(f_min_ex) >= 3 and rng.random() < 0.25:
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
            # 1-2 spells before spawning (e.g. spawn/lesser_spawn/farspawn/raise_zombie)
            for _ in range(rng.randint(1, 2)):
                try_spell_step(in_spawn_phase=True)

            # Attempt 1-2 spawns from reinforcements
            for _ in range(rng.randint(1, 2)):
                if not board.reinforcements[col]:
                    break
                tid = rng.choice(board.reinforcements[col])
                tpl = game.template(tid)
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
                legal_hexes = [h for h in cand_hexes if h not in occ and (tpl.flying or h not in water_set)]
                if legal_hexes:
                    dst = rng.choice(legal_hexes)
                    q, r = map(int, dst.split(","))
                    G.spawn_reinforcement(game, col, 0, None, tid, q, r)
                    actions.append({"kind": "spawn", "template_id": tid, "at_hex": dst})

            # 1 more post-spawn spell (reposition/portal freshly spawned unit or Cat 4a buff!)
            try_spell_step(in_spawn_phase=True)

        _finish_turn_py(game, board, col, actions, turns)

    return {
        "case_id": case_id,
        "wave": 2,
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
    for rel in ("target/release/minions-engine", "target/debug/minions-engine"):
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


def build_all_cases(n_random: int = 1000, seed: int = 20261210) -> list:
    cases = generate_targeted_edge_cases()
    rng = random.Random(seed)
    base_id = len(cases)
    for i in range(n_random):
        cases.append(generate_random_wave2_case(base_id + i, rng))
    return cases


class TestSpellsWave2Diff(unittest.TestCase):
    def test_1000_plus_minions_python_wave2_cases_and_rust_diff(self):
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        n_random = int(os.environ.get("SPELLS_W2_DIFF_CASES", "1000"))
        cases = build_all_cases(n_random=n_random, seed=20261210)
        self.assertGreaterEqual(len(cases), 1000)

        seen_spells = set()
        seen_kinds = set()
        n_rejects = 0
        for c in cases:
            for t in c["turns"]:
                for a in t["actions"]:
                    k = a["kind"]
                    seen_kinds.add(k)
                    if k in ("cast", "cast2"):
                        seen_spells.add(a["spell"])
                    elif k == "reject":
                        n_rejects += 1

        self.assertEqual(
            seen_spells,
            set(WAVE2_NAMES),
            f"unexercised Wave-2 spells: {set(WAVE2_NAMES) - seen_spells}",
        )
        for req_k in ("cast", "cast2", "discard", "move", "attack", "buy", "spawn", "exile", "reject"):
            self.assertIn(req_k, seen_kinds, f"missing action kind {req_k}")
        self.assertGreater(n_rejects, 50)

        rust_bin = os.environ.get("MINIONS_RUST_BIN", "") or _find_rust_bin()
        if rust_bin:
            out = run_rust_spell_diff(rust_bin, cases)
            self.assertIn(f"{len(cases)}/{len(cases)} PASS", out)


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 2 1,000+-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (plus 8 targeted edge cases)")
    ap.add_argument("--seed", type=int, default=20261210)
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
        if a["kind"] in ("cast", "cast2")
    }
    n_rej = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "reject")
    assert seen == set(WAVE2_NAMES), f"missing Wave-2 spells: {set(WAVE2_NAMES) - seen}"
    print(
        f"generated {len(cases)} minions-python Wave-2 cases "
        f"(all {len(seen)}/19 Wave-2 spells covered, {n_rej} negative rejection checks)"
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
