#!/usr/bin/env python3
"""Spell Era Wave 6 — 1,020+-Case Full-46 `minions-python` Differential Fuzz Harness (`test_spells_wave6_diff.py`).

Tests ALL 46 / 46 Minions spells (`132 / 132` cards: 41 Wave 5 + final 5 Cat 2a spells:
`stumble`, `double_stumble`, `force_back`, `wild_card`, `trap`) live against `<rust-bin> spell-diff`,
covering every rule and Carbon FINAL JUDGE amendment (`#1602` §1 & §3.1, `#1618 M1, M9, M10`):
  1. `stumble`: damaged-enemy prereq, Necro reject, water reject (non-flier), flier onto water,
     occupied dst reject, dist-2 reject, Ward surcharge, `exhausted` unchanged, `pstate` damage
     preserved without `MOVED`.
  2. `double_stumble`: direct radius-2 jump OVER water / friendly / enemy / blockade / terrain;
     dist-3 reject; Sorcery `1 + ward`; landing on water / blockade / impassable terrain rejects.
  3. `force_back`: Cantrip `+1M` paying Ward 1 on self-cast; blocks `Attack`, `AttackSplit`,
     AND Cat 1c (`cleave`, `sunder`, `into_the_void`, `unholy_might`); does NOT block Cat 1a
     (`fester`/`dismember`/`unsummon`), `wild_card`, `trap`, 2nd displacement, or durations;
     survives subsequent `stumble` relocation AND `Undying` revive; clears at EOT (`end_turn`).
  4. `wild_card`: all 3 modes (`damage` non-lethal & lethal, `unsummon` normal & `Persistent`,
     `move` 1-hex), bypasses `Absorb`/`force_back`, does NOT consume `CriticalHit`, Ward surcharge,
     invalid mode / undamaged / Necro rejections.
  5. `trap`: canonical dual encoding — lethal (`dmg + 1 >= eff_def`) uses `CastSpell` with NO
     destination/movement EVEN if `Undying` revives in place; non-lethal uses `CastSpell2` (+1 dmg
     then 1-hex move); bypasses `Absorb`/`force_back`, does NOT consume `CriticalHit`.
  6. Cross-wave Full-46 matrix: `Sticky`-locked enemy displaced onto plain (accepted) vs `Earthquake`
     (rejected); `Taunt` broken & created by displacement; `M1.1` `last_attack_target` remapped
     across `stumble` into `Cleave`; lockstep `Shield`/`Crit`/`Doom`/`SoulCatcher`/`Absorb`/`dmg_hi`;
     `Repeat` bouncing all 5 Wave-6 spells; `WingClip` + `Flood`/`Firestorm`; chained `double_stumble`
     + `stumble` into `UnholyMight`/`Cleave` kill; in-bounds destinations only (`game.py:8763`).
  7. 1,000+ randomized multi-turn Full-46 cases covering ALL 46 / 46 spells with V8 roundtrip,
     move & state `rotated()` parity, and negative rejection parity!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave6_diff.py --cases 1000 --rust-bin target/debug/minions-engine
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave6_diff.py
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

CAT2A_DISP_NAMES = ("stumble", "double_stumble", "force_back", "wild_card", "trap")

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
WAVE5_FRIENDLY_NAMES = ("taunt", "sticky", "absorb", "undying", "soul_catcher")
WAVE5_NEW_NAMES = WAVE5_FRIENDLY_NAMES + ("impending_doom",)
WAVE5_NAMES = CAT1_NAMES + WAVE1_NAMES + CAT3_NAMES + WAVE3_NEW_NAMES + ("repeat",) + WAVE5_NEW_NAMES
FULL_46_NAMES = WAVE5_NAMES + CAT2A_DISP_NAMES
assert len(FULL_46_NAMES) == 46 and len(set(FULL_46_NAMES)) == 46

FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent") + WAVE5_FRIENDLY_NAMES
ENEMY_DUR_NAMES = (
    "weaken",
    "nerf",
    "ray_of_enfeeblement",
    "freeze_ray",
    "lumbering",
    "shackle",
    "wing_clip",
)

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


def _snapshot_python_board(game, board, *, include_units: bool = True) -> dict:
    active_col = game.turn
    fb_active_ids = set(board.force_back.get(active_col, []))
    units_snap = None
    if include_units:
        units_snap = {}
        for uid, u in sorted(board.units.items()):
            st = game.unit_stats(u)
            entry = {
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
                "banner_count": int(sum(1 for e in u.effects if e.banner)),
                "taunt": any(e.taunt for e in u.effects),
                "sticky": any(e.sticky for e in u.effects),
                "undying": any(e.undying for e in u.effects),
                "absorb": int(sum(1 for e in u.effects if e.absorb)),
                "soul_catcher": int(sum(1 for e in u.effects if e.soul_catcher)),
                "impending_doom": int(sum(1 for e in u.effects if e.impending_doom)),
                "force_backed": bool(uid in fb_active_ids),
            }
            if (
                u.team == active_col
                and st["flurry"]
                and isinstance(st["attack"], int)
                and not u.exhausted
                and not (st["lumbering"] and u.moved)
            ):
                rem = int(st["attack"]) if u.flurry_remaining is None else int(u.flurry_remaining)
                entry["flurry_remaining"] = max(0, rem)
            units_snap[u.hex] = entry
    terrain_snap = {t: board.terrain.get(t) for t in TERRAIN_SPELLS}
    blockades_snap = {c: sorted(board.blockades.get(c, [])) for c in ("yellow", "blue")}
    force_back_snap = {
        c: sorted({board.units[uid].hex for uid in board.force_back.get(c, []) if uid in board.units})
        for c in ("yellow", "blue")
    }
    out = {
        "turn": game.turn,
        "turn_number": int(game.turn_number),
        "spawn_locked": {c: bool(board.spawn_locked.get(c, False)) for c in ("yellow", "blue")},
        "water": sorted(f"{h.q},{h.r}" for h in board.map.water),
        "graveyards": sorted(f"{h.q},{h.r}" for h in board.map.graveyards),
        "terrain": terrain_snap,
        "blockades": blockades_snap,
        "force_back": force_back_snap,
        "money": {c: int(game.teams[c].souls) for c in ("yellow", "blue")},
        "reinforcements": {c: sorted(board.reinforcements[c]) for c in ("yellow", "blue")},
        "mana": {c: int(board.mana[c]) for c in ("yellow", "blue")},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in ("yellow", "blue")},
        "repeat_spell": {c: bool(board.repeat_spell[c]) for c in ("yellow", "blue")},
        "mana_drains": {c: int(board.mana_drains[c]) for c in ("yellow", "blue")},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in ("yellow", "blue")},
        "scores": {c: int(game.scores[c]) for c in ("yellow", "blue")},
        "winner": game.winner or "",
    }
    if include_units:
        out["units"] = units_snap
    return out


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
        if tid in existing_by_id:
            tpl = existing_by_id[tid]
            game.unit_catalog[tid] = tpl
            game.teams["yellow"].researched[tid] = 1
            game.teams["blue"].researched[tid] = 1
            templates[tid] = _template_dict(tpl)

    full_deck = [sp for sp in FULL_46_NAMES for _ in range(SPELLS[sp].count)]
    assert len(full_deck) == 132, f"expected 132-card full deck, got {len(full_deck)}"
    rng_d = random.Random(seed ^ 0x66AA66)
    for col in ("yellow", "blue"):
        d = list(full_deck)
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


def _finish_turn_py(game, board, col: str, actions: list, turn_records: list, *, resigned: bool = False):
    from minions.rules import game as G
    from minions.rules.spells import make_card

    if resigned:
        G.resign_board(game, col, 0)
    while board.mana[col] < 0 and (-board.mana[col]) > len(board.spells[col]):
        board.spells[col].append(make_card("shield"))
    capture = {}
    G.end_turn(game, col, ai_n_capture=capture)
    turn_records.append(
        {
            "mover": col,
            "actions": actions,
            "resigned": bool(resigned),
            "manaDebtDiscards": capture.get("manaDebtDiscards", []),
            "turnSpellDraws": capture.get("turnSpellDraws", []),
            "post_turn_snapshot": _snapshot_python_board(game, board, include_units=not resigned),
        }
    )


def _make_case(
    case_id: int,
    seed: int,
    templates: dict,
    init_snap: dict,
    turns: list,
    game,
    board,
    *,
    points_to_win: int = 1,
    include_final_units: bool = True,
) -> dict:
    return {
        "case_id": case_id,
        "wave": 6,
        "seed": seed,
        "points_to_win": points_to_win,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board, include_units=include_final_units),
    }


def generate_targeted_edge_cases() -> list:
    """20 deterministic adversarial edge-case suites across all 5 Wave-6 spells & Full-46 matrix."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    cases = []
    cid = 0

    def next_id():
        nonlocal cid
        v = cid
        cid += 1
        return v

    # ── Case 0: Stumble basics & rejections ────────────────────────────────────
    # Damaged prereq reject, Necro reject, water reject (non-flier), flying onto water accepted,
    # occupied dst reject, dist-2 reject, Ward surcharge, exhausted unchanged, damage preserved.
    game, board, templates = _setup_base_game(
        seed=96000, fixed_water=[(4, 3)], fixed_graveyards=[(0, 9), (9, 0)]
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "8,8")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")          # atk 1
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "3,4")        # atk 1, adj to bfly(4,4)
    board.units["bg"] = G.UnitInstance("bg", "cerberus", "blue", "3,3")        # ground, def 3, adj to water(4,3)
    board.units["bfly"] = G.UnitInstance("bfly", "gargoyle", "blue", "4,4")    # flying, def 7, ward 1, adj to water(4,3)
    board.units["bz"] = G.UnitInstance("bz", "zombie", "blue", "3,2")          # occupies (3,2)
    board.mana["yellow"] = 4
    board.spells["yellow"] = [make_card("stumble"), make_card("stumble"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    c_st = _find_card(board, "yellow", "stumble")
    # Undamaged bg rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bg", "q": 2, "r": 3}), "stumble undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "2,3"}})
    # Necro bn rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bn", "q": 7, "r": 8}), "stumble necro")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "8,8", "target2_hex": "7,8"}})
    # Chip bg(3,3) and bfly(4,4)
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    G.attack_unit(game, "yellow", 0, "yw2", "bfly")
    acts.append({"kind": "attack", "from_hex": "3,4", "to_hex": "4,4"})
    # Ground bg onto water(4,3) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bg", "q": 4, "r": 3}), "stumble ground onto water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "4,3"}})
    # Occupied (3,2) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bg", "q": 3, "r": 2}), "stumble occupied")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "3,2"}})
    # Dist-2 (5,5) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bg", "q": 5, "r": 5}), "stumble dist 2")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "5,5"}})
    # Valid Stumble ground bg(3,3) -> (2,3)
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bg", "q": 2, "r": 3})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Valid Stumble flying ward-1 bfly(4,4) -> water(4,3) pays Ward 1 (mana 4 -> 3)!
    c_st2 = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st2["cardId"], {"targetId": "bfly", "q": 4, "r": 3})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "4,4", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96000, templates, init_snap, turns, game, board))

    # ── Case 1: DoubleStumble direct jump over water/units/blockade/terrain ────
    game, board, templates = _setup_base_game(
        seed=96001, fixed_water=[(4, 4)], fixed_graveyards=[(0, 9), (9, 0)]
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,3")          # adj to bg(3,3)
    board.units["bg"] = G.UnitInstance("bg", "cerberus", "blue", "3,3")        # ground, def 3, spd 3
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "4,3")         # blocker between (3,3) and (5,3)
    board.terrain["flood"] = "3,4"                                             # impassable for ground bg!
    board.blockades["yellow"] = ["3,2"]
    board.mana["yellow"] = 6
    board.spells["yellow"] = [make_card("double_stumble"), make_card("double_stumble"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts.append({"kind": "attack", "from_hex": "2,3", "to_hex": "3,3"})
    c_ds = _find_card(board, "yellow", "double_stumble")
    # Dist-3 (6,6) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bg", "q": 6, "r": 6}), "double_stumble dist 3")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "double_stumble", "target_hex": "3,3", "target2_hex": "6,6"}})
    # Landing on blockade(3,2) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bg", "q": 3, "r": 2}), "double_stumble onto blockade")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "double_stumble", "target_hex": "3,3", "target2_hex": "3,2"}})
    # Landing on Flood(3,4) rejected for ground bg
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bg", "q": 3, "r": 4}), "double_stumble onto flood")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "double_stumble", "target_hex": "3,3", "target2_hex": "3,4"}})
    # Jump directly OVER water(4,4) from (3,3) -> (5,5)! Cost = 1 (Sorcery) (mana 6 -> 5)
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bg", "q": 5, "r": 5})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "3,3", "target2_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Jump OVER unit(4,3) from (5,5) -> (5,3)
    c_ds2 = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds2["cardId"], {"targetId": "bg", "q": 5, "r": 3})  # dist(5,5 -> 5,3)=2
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "5,5", "target2_hex": "5,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96001, templates, init_snap, turns, game, board))

    # ── Case 2: ForceBack Cantrip+Ward + blocks Attack/AttackSplit/Cat 1c ──────
    game, board, templates = _setup_base_game(seed=96002, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "3,3")   # adj to (3,2) & (2,2)
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "4,3")         # flurry atk 5, rng 2
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,2")          # atk 1, adj to (3,2)
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,2")        # def 7, ward 1
    board.units["bz"] = G.UnitInstance("bz", "zombie", "blue", "2,2")          # adj to yn so yn can attack first
    board.units["bz2"] = G.UnitInstance("bz2", "zombie", "blue", "5,3")        # adj to yc so yc attacks something else
    board.mana["yellow"] = 0  # EXACT 0 mana! ForceBack Cantrip (+1) pays Ward 1 on self-cast!
    board.spells["yellow"] = [
        make_card("force_back"),
        make_card("cleave"),
        make_card("sunder"),
        make_card("into_the_void"),
        make_card("unholy_might"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    # Chip bg(3,2) with yw(4,2)
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts.append({"kind": "attack", "from_hex": "4,2", "to_hex": "3,2"})
    # yn attacks bz(2,2) so yn has ATTACKED for unholy_might; yc attacks bz2(5,3) with AttackSplit(1)
    G.attack_unit(game, "yellow", 0, "yn", "bz")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "2,2"})
    G.attack_unit(game, "yellow", 0, "yc", "bz2", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "4,3", "to_hex": "5,3", "dmg": 1})
    # Cast ForceBack on bg(3,2) -> (2,2) (adj to yn(3,3) and in rng 2 of yc(4,3)!):
    # Cantrip +1 pays Ward 1 -> mana stays 0!
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bg", "q": 2, "r": 2})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "3,2", "target2_hex": "2,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Now bg@(2,2) is force_backed: Attack, AttackSplit, Cleave, Sunder, IntoTheVoid, UnholyMight ALL REJECTED!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yc", "bg"), "fb blocks attack")
    acts.append({"kind": "reject", "action": {"kind": "attack", "from_hex": "4,3", "to_hex": "2,2"}})
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1), "fb blocks attack_split")
    acts.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": "4,3", "to_hex": "2,2", "dmg": 1}})
    for sp_c in ("cleave", "sunder", "into_the_void"):
        c_x = _find_card(board, "yellow", sp_c)
        _assert_py_reject(lambda c_x=c_x: _cast_py(game, "yellow", c_x["cardId"], {"sourceId": "yc", "targetId": "bg"}), f"fb blocks {sp_c}")
        acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp_c, "target_hex": "4,3", "target2_hex": "2,2"}})
    c_um = _find_card(board, "yellow", "unholy_might")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_um["cardId"], {"targetId": "bg"}), "fb blocks unholy_might")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "unholy_might", "target_hex": "2,2"}})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96002, templates, init_snap, turns, game, board))

    # ── Case 3: ForceBack allows Cat 1a/WildCard/Trap/Stumble/Dur, survives Stumble & Undying, clears EOT ──
    game, board, templates = _setup_base_game(seed=96003, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")
    board.units["ya"] = G.UnitInstance("ya", "wraith", "yellow", "5,4")
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,3")         # def 5, will get Undying!
    board.mana["yellow"] = 8
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("undying")]
    board.spells["yellow"] = [
        make_card("force_back"),
        make_card("stumble"),
        make_card("fester"),
        make_card("dismember"),
        make_card("weaken"),
        make_card("shield"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    # Turn 0 (yellow): pass
    _finish_turn_py(game, board, "yellow", [], turns)
    # Turn 1 (blue): cast Undying on bv(3,3)
    acts = []
    c_u = _find_card(board, "blue", "undying")
    _cast_py(game, "blue", c_u["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "undying", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow): chip bv (1/5), ForceBack (3,3)->(3,4), Stumble (3,4)->(4,4) [fb survives!],
    # Fester (+1 -> 2/5), Weaken (duration legal!), Dismember (+3 -> 5/5 lethal -> Undying revives at 0 dmg, fb STILL survives!)
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bv")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bv", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bv", "q": 4, "r": 4})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,4", "target2_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_fe = _find_card(board, "yellow", "fester")
    _cast_py(game, "yellow", c_fe["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "fester", "target_hex": "4,4", "mana_after": int(board.mana["yellow"])})
    c_wk = _find_card(board, "yellow", "weaken")
    _cast_py(game, "yellow", c_wk["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "weaken", "target_hex": "4,4", "mana_after": int(board.mana["yellow"])})
    c_dm = _find_card(board, "yellow", "dismember")
    _cast_py(game, "yellow", c_dm["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "dismember", "target_hex": "4,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # After Undying revive, ya(5,4) STILL cannot attack bv@(4,4) because force_back survived!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "ya", "bv"), "fb survives undying revive")
    acts.append({"kind": "reject", "action": {"kind": "attack", "from_hex": "5,4", "to_hex": "4,4"}})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 3 (blue): pass; verify force_back cleared at EOT!
    _finish_turn_py(game, board, "blue", [], turns)
    # Turn 4 (yellow): now ya(5,4) CAN attack bv@(4,4)!
    acts = []
    G.attack_unit(game, "yellow", 0, "ya", "bv")
    acts.append({"kind": "attack", "from_hex": "5,4", "to_hex": "4,4", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96003, templates, init_snap, turns, game, board))

    # ── Case 4: WildCard damage (non-lethal & lethal) + unsummon (normal & Persistent) ──
    # Also verifies bypasses Absorb & force_back, does NOT consume CriticalHit, pays Ward!
    game, board, templates = _setup_base_game(seed=96004, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "4,4")
    board.units["bv"] = G.UnitInstance("bv", "haunt", "blue", "3,3")           # non-persistent, def 2
    board.units["bg"] = G.UnitInstance("bg", "wraith", "blue", "4,3")          # persistent, def 7
    board.units["bs"] = G.UnitInstance("bs", "wight", "blue", "2,3")           # non-persistent, def 3
    board.mana["yellow"] = 10
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("absorb")]
    board.spells["yellow"] = [
        make_card("mana_well"),
        make_card("mana_well"),
        make_card("critical_hit"),
        make_card("force_back"),
        make_card("wild_card"),
        make_card("wild_card"),
        make_card("wild_card"),
        make_card("wild_card"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_ab = _find_card(board, "blue", "absorb")
    _cast_py(game, "blue", c_ab["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "absorb", "target_hex": "4,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    c_mw1 = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw1["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"])})
    # Undamaged bg rejected for wild_card
    c_wc0 = _find_card(board, "yellow", "wild_card")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_wc0["cardId"], {"targetId": "bg", "choice": "damage"}), "wc undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "wild_card", "target_hex": "4,3", "choice": "damage"}})
    G.attack_unit(game, "yellow", 0, "yw1", "bv")  # bv 1/2
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    G.attack_unit(game, "yellow", 0, "yw2", "bg")  # pops Absorb on bg (0/7)
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "4,3"})
    # CriticalHit on bv(3,3) + ForceBack bv(3,3)->(3,4)
    c_cr = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_cr["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bv", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"])})
    # WildCard(unsummon) on non-persistent force_backed bv@(3,4) -> bounces to blue reinf!
    c_wc1 = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc1["cardId"], {"targetId": "bv", "choice": "unsummon"})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "3,4", "choice": "unsummon", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    _finish_turn_py(game, board, "blue", [], turns)
    acts = []
    c_mw2 = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw2["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"])})
    # Turn 4 (yellow): chip persistent bg(4,3) with yw2(4,4) -> 1/7, cast CriticalHit on bg,
    # WildCard(damage) -> 2/7 (does NOT consume CriticalHit!), WildCard(unsummon) -> persistent_damage=1 -> 3/7 (still does NOT consume CriticalHit!)
    G.attack_unit(game, "yellow", 0, "yw2", "bg")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "4,3"})
    c_wc2 = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc2["cardId"], {"targetId": "bg", "choice": "damage"})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "4,3", "choice": "damage", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    c_wc3 = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc3["cardId"], {"targetId": "bg", "choice": "unsummon"})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "4,3", "choice": "unsummon", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Chip bs(2,3) -> 1/3, WildCard(move) bs(2,3) -> (2,4)
    G.attack_unit(game, "yellow", 0, "yw1", "bs")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,3"})
    c_wc4 = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc4["cardId"], {"targetId": "bs", "choice": "move", "q": 2, "r": 4})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "2,3", "choice": "move", "target2_hex": "2,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96004, templates, init_snap, turns, game, board))

    # ── Case 5: WildCard lethal damage + move rejections (water/blockade/dist-2) + Crit non-consumption ──
    game, board, templates = _setup_base_game(
        seed=96005, fixed_water=[(4, 3)], fixed_graveyards=[(0, 9), (9, 0)]
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")          # atk 1
    board.units["bh"] = G.UnitInstance("bh", "haunt", "blue", "3,3")           # def 2
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,2")        # def 7, ward 1, ground
    board.blockades["blue"] = ["2,3"]
    board.mana["yellow"] = 8
    board.spells["yellow"] = [make_card("critical_hit"), make_card("wild_card"), make_card("wild_card")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    # Chip bh(3,3) -> 1/2, cast CriticalHit on bh, WildCard(damage) kills bh (rebate paid!)
    G.attack_unit(game, "yellow", 0, "yw", "bh")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    c_cr = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_cr["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_wc = _find_card(board, "yellow", "wild_card")
    # WildCard move onto blockade(2,3) rejected, dist-2 (5,5) rejected
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bh", "choice": "move", "q": 2, "r": 3}), "wc move blockade")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "wild_card", "target_hex": "3,3", "choice": "move", "target2_hex": "2,3"}})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bh", "choice": "move", "q": 5, "r": 5}), "wc move dist 2")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "wild_card", "target_hex": "3,3", "choice": "move", "target2_hex": "5,5"}})
    # WildCard lethal damage kills bh!
    _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bh", "choice": "damage"})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "3,3", "choice": "damage", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96005, templates, init_snap, turns, game, board))

    # ── Case 6: Trap non-lethal vs lethal canonical dual encoding + water/blockade dst reject ──
    game, board, templates = _setup_base_game(
        seed=96006, fixed_water=[(4, 3)], fixed_graveyards=[(0, 9), (9, 0)]
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")          # atk 1
    board.units["bs"] = G.UnitInstance("bs", "cerberus", "blue", "3,3")        # ground, def 3
    board.mana["yellow"] = 6
    board.spells["yellow"] = [make_card("critical_hit"), make_card("trap"), make_card("trap")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    # Chip bs(3,3) -> 1/3, cast CriticalHit on bs
    G.attack_unit(game, "yellow", 0, "yw", "bs")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    c_cr = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_cr["cardId"], {"targetId": "bs"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_tr1 = _find_card(board, "yellow", "trap")
    # Non-lethal (1+1 < 3): water(4,3) rejected!
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_tr1["cardId"], {"targetId": "bs", "q": 4, "r": 3}), "trap non-lethal water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "trap", "target_hex": "3,3", "target2_hex": "4,3"}})
    # Non-lethal Trap: CastSpell (lethal form) rejected by Rust too!
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "trap", "target_hex": "3,3"}})
    # Non-lethal Trap CastSpell2: bs(3,3) -> (3,4), dmg 1 -> 2/3, CriticalHit NOT consumed!
    _cast_py(game, "yellow", c_tr1["cardId"], {"targetId": "bs", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "trap", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Now bs@(3,4) is 2/3 -> Trap is LETHAL (2+1 >= 3): CastSpell2 rejected in Rust, CastSpell kills bs!
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "trap", "target_hex": "3,4", "target2_hex": "3,3"}})
    c_tr2 = _find_card(board, "yellow", "trap")
    _cast_py(game, "yellow", c_tr2["cardId"], {"targetId": "bs"})
    acts.append({"kind": "cast", "spell": "trap", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96006, templates, init_snap, turns, game, board))

    # ── Case 7: Lethal Trap + Undying revive-in-place WITHOUT moving + ForceBack survival! ──
    game, board, templates = _setup_base_game(seed=96007, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")
    board.units["bh"] = G.UnitInstance("bh", "haunt", "blue", "3,3")           # def 2
    board.mana["yellow"] = 6
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("undying")]
    board.spells["yellow"] = [make_card("force_back"), make_card("trap")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_u = _find_card(board, "blue", "undying")
    _cast_py(game, "blue", c_u["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "undying", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bh")  # bh 1/2
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bh", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"])})
    # Lethal Trap on bh@(3,4) (1+1 >= 2) with Undying: revives IN PLACE at (3,4) at 0 dmg, NO move, force_back survives!
    c_tr = _find_card(board, "yellow", "trap")
    _cast_py(game, "yellow", c_tr["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "trap", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96007, templates, init_snap, turns, game, board))

    # ── Case 8: Sticky-locked enemy displaced onto plain (OK) vs Earthquake (REJECTED!) ──
    game, board, templates = _setup_base_game(seed=96008, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ys"] = G.UnitInstance("ys", "warg", "yellow", "2,2")          # will get Sticky! adj to bw(3,3)
    board.units["bw"] = G.UnitInstance("bw", "cerberus", "blue", "3,3")        # base speed 3, def 3, ground
    board.terrain["earthquake"] = "3,4"                                        # adj to bw(3,3)
    board.mana["yellow"] = 8
    board.spells["yellow"] = [
        make_card("sticky"),
        make_card("stumble"),
        make_card("double_stumble"),
        make_card("trap"),
        make_card("wild_card"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    # Cast Sticky on ys(2,2) -> immediately pins adjacent enemy bw(3,3) to speed=0!
    c_sk = _find_card(board, "yellow", "sticky")
    _cast_py(game, "yellow", c_sk["cardId"], {"targetId": "ys"})
    acts.append({"kind": "cast", "spell": "sticky", "target_hex": "2,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Chip bw(3,3) -> 1/3
    G.attack_unit(game, "yellow", 0, "ys", "bw")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    # Sticky-pinned bw(3,3) has speed=0 at origin -> Stumble/DoubleStumble/Trap/WildCard(move) onto Earthquake(3,4) ALL REJECTED!
    for sp_d in ("stumble", "double_stumble", "trap"):
        c_d = _find_card(board, "yellow", sp_d)
        _assert_py_reject(lambda c_d=c_d: _cast_py(game, "yellow", c_d["cardId"], {"targetId": "bw", "q": 3, "r": 4}), f"sticky {sp_d} EQ")
        acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp_d, "target_hex": "3,3", "target2_hex": "3,4"}})
    c_wc = _find_card(board, "yellow", "wild_card")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bw", "choice": "move", "q": 3, "r": 4}), "sticky wc EQ")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "wild_card", "target_hex": "3,3", "choice": "move", "target2_hex": "3,4"}})
    # Displacing sticky-pinned bw(3,3) onto PLAIN hex (4,3) SUCCEEDS!
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bw", "q": 4, "r": 3})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Once away from Sticky ys(2,2), bw@(4,3) has speed=3 again -> CAN now be DoubleStumbled onto Earthquake(3,4)!
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bw", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "4,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96008, templates, init_snap, turns, game, board))

    # ── Case 9: Taunt broken AND created by enemy displacement! ────────────────
    game, board, templates = _setup_base_game(seed=96009, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")         # flurry atk 5, rng 2
    board.units["ya"] = G.UnitInstance("ya", "haunt", "yellow", "5,5")         # ranged rng 3
    board.units["bt"] = G.UnitInstance("bt", "gargoyle", "blue", "3,4")        # adj to yc(3,3), NOT adj to ya(5,5); will get Taunt!
    board.units["bo"] = G.UnitInstance("bo", "vampire", "blue", "4,4")         # non-taunting, in range of both yc & ya
    board.mana["yellow"] = 6
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("taunt")]
    board.spells["yellow"] = [make_card("stumble"), make_card("double_stumble")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_t = _find_card(board, "blue", "taunt")
    _cast_py(game, "blue", c_t["cardId"], {"targetId": "bt"})
    acts.append({"kind": "cast", "spell": "taunt", "target_hex": "3,4", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Initially yc(3,3) CANNOT attack bo(4,4) (forced onto taunting bt(3,4))
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yc", "bo", amount=1), "taunt blocks yc->bo")
    acts.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": "3,3", "to_hex": "4,4", "dmg": 1}})
    # Chip taunting bt(3,4) with yc AttackSplit(1), then DoubleStumble bt(3,4) -> (4,5) [away from yc(3,3), NOW adj to ya(5,5)!]
    G.attack_unit(game, "yellow", 0, "yc", "bt", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,4", "dmg": 1})
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bt", "q": 4, "r": 5})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "3,4", "target2_hex": "4,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Taunt BROKEN for yc(3,3): yc CAN now attack bo(4,4)!
    G.attack_unit(game, "yellow", 0, "yc", "bo", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "4,4", "dmg": 1})
    # Taunt CREATED for ya(5,5): ya CAN NO LONGER attack bo(4,4) (forced onto taunting bt@(4,5))!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "ya", "bo"), "taunt created blocks ya->bo")
    acts.append({"kind": "reject", "action": {"kind": "attack", "from_hex": "5,5", "to_hex": "4,4"}})
    G.attack_unit(game, "yellow", 0, "ya", "bt")
    acts.append({"kind": "attack", "from_hex": "5,5", "to_hex": "4,5", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96009, templates, init_snap, turns, game, board))

    # ── Case 10 (M1.1 CRITICAL): last_attack_target remapped across Stumble into Cleave! ──
    game, board, templates = _setup_base_game(seed=96010, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,3")          # atk 1, rng 1
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "4,4")        # chips b2
    board.units["b1"] = G.UnitInstance("b1", "vampire", "blue", "3,2")         # def 5, adj to yw
    board.units["b2"] = G.UnitInstance("b2", "cerberus", "blue", "4,3")        # def 3, adj to yw & yw2 & (3,2)
    board.mana["yellow"] = 6
    board.spells["yellow"] = [make_card("stumble"), make_card("stumble"), make_card("cleave")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    # yw(3,3) attacks b1(3,2) -> last_attack_target[yw] = b1! yw2(4,4) chips b2(4,3).
    G.attack_unit(game, "yellow", 0, "yw", "b1")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,2"})
    G.attack_unit(game, "yellow", 0, "yw2", "b2")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "4,3"})
    # Stumble b1(3,2) -> (2,2) [still adj to yw(3,3)!]
    c_st1 = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st1["cardId"], {"targetId": "b1", "q": 2, "r": 2})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,2", "target2_hex": "2,2", "mana_after": int(board.mana["yellow"])})
    # M1.1: Cleave(yw, b1@(2,2)) MUST BE REJECTED because last_attack_target remapped (3,2) -> (2,2)!
    c_cl = _find_card(board, "yellow", "cleave")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "b1"}), "M1.1 cleave remapped same unit")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "2,2"}})
    # Stumble b2(4,3) -> (3,2) [the hex b1 vacated!]
    c_st2 = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st2["cardId"], {"targetId": "b2", "q": 3, "r": 2})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "4,3", "target2_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    # M1.1: Cleave(yw, b2@(3,2)) MUST BE ACCEPTED because b2 is a DIFFERENT unit now on (3,2)!
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "b2"})
    acts.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "3,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96010, templates, init_snap, turns, game, board))

    # ── Case 11: Lockstep state across DoubleStumble (Shield/Crit/Doom/SoulCatcher/Absorb/dmg_hi) ──
    game, board, templates = _setup_base_game(seed=96011, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "2,2")         # flurry atk 5, rng 2
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,3")        # def 7, ward 1
    board.mana["yellow"] = 12
    board.mana["blue"] = 6
    board.spells["blue"] = [make_card("shield"), make_card("shield"), make_card("soul_catcher"), make_card("absorb")]
    board.spells["yellow"] = [
        make_card("critical_hit"),
        make_card("impending_doom"),
        make_card("double_stumble"),
    ] + [make_card("shield") for _ in range(12)]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    # Blue stacks 2x Shield (def 7->28, ward 1->3!) + SoulCatcher + Absorb on bg(3,3)
    for sp in ("shield", "shield", "soul_catcher", "absorb"):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": "bg"})
        acts.append({"kind": "cast", "spell": sp, "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Discard 12 shields to generate 12 mana so we genuinely pay Ward 3 on every spell!
    for _ in range(12):
        c_sh = _find_card(board, "yellow", "shield")
        G.apply_action(game, "yellow", "discard_spell", {"board": 0, "cardId": c_sh["cardId"]}, clear_redo=False, record_undo=False, ai_version=None)
        acts.append({"kind": "discard", "spell": "shield"})
    # Yellow pops Absorb with AttackSplit(1), then deals AttackSplit(4) -> 4/28 dmg, casts CriticalHit + ImpendingDoom,
    # then DoubleStumbles bg(3,3) -> (5,5) paying Ward 3 + Sorcery 1 = 4 mana!
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "2,2", "to_hex": "3,3", "dmg": 1})
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=4)
    acts.append({"kind": "attack_split", "from_hex": "2,2", "to_hex": "3,3", "dmg": 4})
    c_cr = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_cr["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_id = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bg", "q": 5, "r": 5})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "3,3", "target2_hex": "5,5", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 3 (blue): EOT ImpendingDoom triggers on bg@(5,5) -> SoulCatcher saves it to blue reinforcements!
    _finish_turn_py(game, board, "blue", [], turns)
    cases.append(_make_case(next_id(), 96011, templates, init_snap, turns, game, board))

    # ── Case 12: Repeat + ALL 5 Wave-6 spells (all duration=False -> all 5 bounce!) ──
    game, board, templates = _setup_base_game(seed=96012, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,3")         # def 5, ward 0
    board.mana["yellow"] = 20
    board.spells["yellow"] = [
        make_card("mana_well"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("repeat"),
        make_card("stumble"),
        make_card("double_stumble"),
        make_card("force_back"),
        make_card("wild_card"),
        make_card("trap"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    c_mw = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "yw", "bv")  # 1/5
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    # 1. Repeat -> Stumble (3,3)->(3,4) -> Stumble bounced -> cast Stumble again (3,4)->(4,4)!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat"})
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bv", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "3,4", "snapshot": _snapshot_python_board(game, board)})
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bv", "q": 4, "r": 4})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,4", "target2_hex": "4,4"})
    # 2. Repeat -> DoubleStumble (4,4)->(6,6) -> bounced -> cast again (6,6)->(4,6)!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat"})
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bv", "q": 6, "r": 6})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "4,4", "target2_hex": "6,6"})
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "bv", "q": 4, "r": 6})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "6,6", "target2_hex": "4,6"})
    # 3. Repeat -> ForceBack (4,6)->(4,5) -> bounced -> cast again (4,5)->(5,5)!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat"})
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bv", "q": 4, "r": 5})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "4,6", "target2_hex": "4,5"})
    c_fb = _find_card(board, "yellow", "force_back")
    _cast_py(game, "yellow", c_fb["cardId"], {"targetId": "bv", "q": 5, "r": 5})
    acts.append({"kind": "cast2", "spell": "force_back", "target_hex": "4,5", "target2_hex": "5,5"})
    # 4. Repeat -> WildCard(damage) (+1 -> 2/5) -> bounced -> WildCard(move) (5,5)->(5,6)!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat"})
    c_wc = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bv", "choice": "damage"})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "5,5", "choice": "damage"})
    c_wc = _find_card(board, "yellow", "wild_card")
    _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bv", "choice": "move", "q": 5, "r": 6})
    acts.append({"kind": "cast2", "spell": "wild_card", "target_hex": "5,5", "choice": "move", "target2_hex": "5,6"})
    # 5. Repeat -> Trap non-lethal (+1 -> 3/5, (5,6)->(5,5)) -> bounced -> Trap non-lethal (+1 -> 4/5, (5,5)->(5,4))!
    c_r = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_r["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat"})
    c_tr = _find_card(board, "yellow", "trap")
    _cast_py(game, "yellow", c_tr["cardId"], {"targetId": "bv", "q": 5, "r": 5})
    acts.append({"kind": "cast2", "spell": "trap", "target_hex": "5,6", "target2_hex": "5,5"})
    c_tr = _find_card(board, "yellow", "trap")
    _cast_py(game, "yellow", c_tr["cardId"], {"targetId": "bv", "q": 5, "r": 4})
    acts.append({"kind": "cast2", "spell": "trap", "target_hex": "5,5", "target2_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96012, templates, init_snap, turns, game, board))

    # ── Case 13: WingClip + Shield terrain-entry interaction with Stumble ──────
    game, board, templates = _setup_base_game(seed=96013, fixed_water=[(4, 3)], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "5,5")
    board.units["bf"] = G.UnitInstance("bf", "ghost", "blue", "3,3")           # flying, def 4 -> CAN enter Flood/water until WingClip!
    board.units["bh"] = G.UnitInstance("bh", "haunt", "blue", "5,4")           # ground, def 2 -> cannot enter Firestorm until Shield (2->4)!
    board.terrain["flood"] = "3,4"
    board.terrain["firestorm"] = "5,3"
    board.mana["yellow"] = 8
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("shield")]
    board.spells["yellow"] = [make_card("wing_clip"), make_card("stumble"), make_card("stumble")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    # Blue casts Shield on bh(5,4) -> def 2 -> 4 (now >= 4, so CAN enter Firestorm!)
    c_sh = _find_card(board, "blue", "shield")
    _cast_py(game, "blue", c_sh["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "shield", "target_hex": "5,4", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bf")  # 1/4
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    G.attack_unit(game, "yellow", 0, "yw2", "bh")  # 1/4
    acts.append({"kind": "attack", "from_hex": "5,5", "to_hex": "5,4"})
    # WingClip removes flying from bf(3,3) -> Flood(3,4) and water(4,3) now REJECTED!
    c_wc = _find_card(board, "yellow", "wing_clip")
    _cast_py(game, "yellow", c_wc["cardId"], {"targetId": "bf"})
    acts.append({"kind": "cast", "spell": "wing_clip", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_st = _find_card(board, "yellow", "stumble")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bf", "q": 3, "r": 4}), "wing_clip stumble flood")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "3,4"}})
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bf", "q": 4, "r": 3}), "wing_clip stumble water")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "4,3"}})
    # Shielded bh(5,4) has eff.def = 4 -> Stumble onto Firestorm(5,3) ACCEPTED!
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bh", "q": 5, "r": 3})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "5,4", "target2_hex": "5,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96013, templates, init_snap, turns, game, board))

    # ── Case 14: Chained DoubleStumble + Stumble into UnholyMight / Cleave kill! ──
    game, board, templates = _setup_base_game(seed=96014, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "5,5")          # chips b1
    board.units["yb"] = G.UnitInstance("yb", "warg", "yellow", "3,2")          # melee finisher for Cleave
    board.units["bz"] = G.UnitInstance("bz", "zombie", "blue", "2,1")          # fodder adj to yn & yb
    board.units["bz2"] = G.UnitInstance("bz2", "zombie", "blue", "4,2")        # fodder adj to yb
    board.units["b1"] = G.UnitInstance("b1", "haunt", "blue", "5,4")           # def 2, dist 3 from yn(2,2)
    board.mana["yellow"] = 8
    board.spells["yellow"] = [
        make_card("double_stumble"),
        make_card("stumble"),
        make_card("unholy_might"),
        make_card("cleave"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "b1")  # b1 1/2 at (5,4)
    acts.append({"kind": "attack", "from_hex": "5,5", "to_hex": "5,4"})
    G.attack_unit(game, "yellow", 0, "yn", "bz")  # yn attacked
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,1"})
    G.attack_unit(game, "yellow", 0, "yb", "bz2")  # yb attacked
    acts.append({"kind": "attack", "from_hex": "3,2", "to_hex": "4,2"})
    # DoubleStumble b1(5,4) -> (3,3), then Stumble b1(3,3) -> (2,3) [adj to yn(2,2)!]
    c_ds = _find_card(board, "yellow", "double_stumble")
    _cast_py(game, "yellow", c_ds["cardId"], {"targetId": "b1", "q": 3, "r": 3})
    acts.append({"kind": "cast2", "spell": "double_stumble", "target_hex": "5,4", "target2_hex": "3,3"})
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "b1", "q": 2, "r": 3})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "2,3"})
    # UnholyMight from yn(2,2) unsummons b1@(2,3)!
    c_um = _find_card(board, "yellow", "unholy_might")
    _cast_py(game, "yellow", c_um["cardId"], {"targetId": "b1"})
    acts.append({"kind": "cast", "spell": "unholy_might", "target_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96014, templates, init_snap, turns, game, board))

    # ── Case 15: Lethal Trap + SoulCatcher + ImpendingDoom leave-play hook + Lumbering/Shackle disp ──
    game, board, templates = _setup_base_game(seed=96015, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")
    board.units["bh"] = G.UnitInstance("bh", "haunt", "blue", "3,3")           # def 2
    board.mana["yellow"] = 8
    board.mana["blue"] = 4
    board.spells["blue"] = [make_card("soul_catcher")]
    board.spells["yellow"] = [
        make_card("lumbering"),
        make_card("shackle"),
        make_card("impending_doom"),
        make_card("stumble"),
        make_card("trap"),
        make_card("shield"),
        make_card("shield"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_sc = _find_card(board, "blue", "soul_catcher")
    _cast_py(game, "blue", c_sc["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "soul_catcher", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Lumbering + Shackle + chip + ImpendingDoom + Stumble (lumbering/shackle don't block stumble!) + Lethal Trap!
    for sp in ("lumbering", "shackle"):
        c = _find_card(board, "yellow", sp)
        _cast_py(game, "yellow", c["cardId"], {"targetId": "bh"})
        acts.append({"kind": "cast", "spell": sp, "target_hex": "3,3"})
    G.attack_unit(game, "yellow", 0, "yw", "bh")  # 1/2
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,3"})
    c_id = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,3"})
    c_st = _find_card(board, "yellow", "stumble")
    _cast_py(game, "yellow", c_st["cardId"], {"targetId": "bh", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "stumble", "target_hex": "3,3", "target2_hex": "3,4"})
    # Lethal Trap kills bh@(3,4): SoulCatcher triggers leave-play ImpendingDoom -> real death + rebate!
    c_tr = _find_card(board, "yellow", "trap")
    _cast_py(game, "yellow", c_tr["cardId"], {"targetId": "bh"})
    acts.append({"kind": "cast", "spell": "trap", "target_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 96015, templates, init_snap, turns, game, board))

    # ── Cases 16..19: 4 Stratified Wave-6 Multi-Turn Stress Cases ──────────────
    rng_s = random.Random(20261216)
    for mode in range(4):
        cases.append(_generate_stratified_w6_case(next_id(), mode, rng_s))

    return cases


def _generate_stratified_w6_case(case_id: int, mode: int, rng: random.Random) -> dict:
    from minions.rules import game as G
    from minions.rules.spells import make_card

    seed = 97000 + case_id
    game, board, templates = _setup_base_game(
        seed=seed, fixed_water=[(4, 5), (5, 4)], fixed_graveyards=[(0, 9), (9, 0), (4, 4)]
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    coords_y = ["3,3", "3,4", "2,3", "4,4"]
    coords_b = ["4,3", "3,2", "5,5", "2,2"]
    pool_y = ["wight", "cerberus", "void", "vampire", "warg", "ghost", "sorcerer", "haunt", "wraith"]
    pool_b = ["gargoyle", "vampire", "warg", "ghost", "haunt", "zombie", "cerberus", "wraith"]
    for i, hx in enumerate(coords_y):
        board.units[f"y{i}"] = G.UnitInstance(f"y{i}", rng.choice(pool_y), "yellow", hx)
    for i, hx in enumerate(coords_b):
        board.units[f"b{i}"] = G.UnitInstance(f"b{i}", rng.choice(pool_b), "blue", hx)

    mode_spells = {
        0: ("stumble", "double_stumble", "force_back", "cleave", "fester"),
        1: ("wild_card", "trap", "undying", "absorb", "critical_hit"),
        2: ("stumble", "sticky", "taunt", "earthquake", "wing_clip"),
        3: ("double_stumble", "force_back", "wild_card", "trap", "repeat", "impending_doom"),
    }[mode]

    board.mana["yellow"] = rng.randint(5, 9)
    board.mana["blue"] = rng.randint(5, 9)
    board.spells["yellow"] = [make_card(rng.choice(mode_spells)) for _ in range(5)] + [make_card(rng.choice(CAT2A_DISP_NAMES))]
    board.spells["blue"] = [make_card(rng.choice(mode_spells)) for _ in range(5)] + [make_card(rng.choice(CAT2A_DISP_NAMES))]
    board.reinforcements["yellow"] = ["warg", "ghost"]
    board.reinforcements["blue"] = ["warg", "ghost"]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    for _ in range(3):
        if game.winner:
            break
        col = game.turn
        actions = _play_random_w6_turn(game, board, col, rng)
        _finish_turn_py(game, board, col, actions, turns)

    return _make_case(case_id, seed, templates, init_snap, turns, game, board)


def _play_random_w6_turn(game, board, col: str, rng: random.Random) -> list:
    from minions.rules import game as G

    opp = "blue" if col == "yellow" else "yellow"
    actions = []
    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    gy_set = {f"{h.q},{h.r}" for h in board.map.graveyards}

    def try_spell_step():
        if not board.spells[col]:
            return
        card = rng.choice(board.spells[col])
        sp = card["spellId"]
        f_min = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        f_all = [u for u in board.units.values() if u.team == col]
        e_min = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
        all_u = list(board.units.values())
        occ = {u.hex for u in all_u}

        # Occasional voluntary discard of non-cantrip
        if rng.random() < 0.06:
            from minions.rules.spells import SPELLS

            if not SPELLS[sp].cantrip:
                G.apply_action(
                    game,
                    col,
                    "discard_spell",
                    {"board": 0, "cardId": card["cardId"]},
                    clear_redo=False,
                    record_undo=False,
                    ai_version=None,
                )
                actions.append({"kind": "discard", "spell": sp})
                return

        if sp in ("drain", "mana_well", "repeat"):
            try:
                _cast_py(game, col, card["cardId"], {})
                actions.append({"kind": "cast", "spell": sp, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp}})
            return

        # ── Wave 6 Cat 2a spells (all in-bounds destinations per game.py:8763!) ──
        if sp in ("stumble", "double_stumble", "force_back"):
            if not e_min:
                return
            dmgd = [u for u in e_min if u.damage > 0]
            tgt = rng.choice(dmgd) if (dmgd and rng.random() < 0.88) else rng.choice(e_min)
            rad = 2 if sp == "double_stumble" else 1
            ball = _hex_ball(tgt.hex, rad)
            empty_ball = [h for h in ball if h not in occ]
            if not ball:
                return
            dst = rng.choice(empty_ball) if (empty_ball and rng.random() < 0.85) else rng.choice(ball)
            q, r = map(int, dst.split(","))
            shx = tgt.hex
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                actions.append(
                    {
                        "kind": "cast2",
                        "spell": sp,
                        "target_hex": shx,
                        "target2_hex": dst,
                        "mana_after": int(board.mana[col]),
                    }
                )
            except G.RuleError:
                actions.append(
                    {
                        "kind": "reject",
                        "action": {"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": dst},
                    }
                )
            return

        if sp == "wild_card":
            if not e_min:
                return
            dmgd = [u for u in e_min if u.damage > 0]
            tgt = rng.choice(dmgd) if (dmgd and rng.random() < 0.88) else rng.choice(e_min)
            choice = rng.choice(("damage", "unsummon", "move"))
            shx = tgt.hex
            if choice in ("damage", "unsummon"):
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "choice": choice})
                    actions.append(
                        {
                            "kind": "cast2",
                            "spell": "wild_card",
                            "target_hex": shx,
                            "choice": choice,
                            "mana_after": int(board.mana[col]),
                        }
                    )
                except G.RuleError:
                    actions.append(
                        {
                            "kind": "reject",
                            "action": {
                                "kind": "cast2",
                                "spell": "wild_card",
                                "target_hex": shx,
                                "choice": choice,
                            },
                        }
                    )
            else:
                nbrs = _hex_neighbors(shx)
                empty_nbrs = [h for h in nbrs if h not in occ]
                if not nbrs:
                    return
                dst = rng.choice(empty_nbrs) if (empty_nbrs and rng.random() < 0.85) else rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(
                        game, col, card["cardId"], {"targetId": tgt.id, "choice": "move", "q": q, "r": r}
                    )
                    actions.append(
                        {
                            "kind": "cast2",
                            "spell": "wild_card",
                            "target_hex": shx,
                            "choice": "move",
                            "target2_hex": dst,
                            "mana_after": int(board.mana[col]),
                        }
                    )
                except G.RuleError:
                    actions.append(
                        {
                            "kind": "reject",
                            "action": {
                                "kind": "cast2",
                                "spell": "wild_card",
                                "target_hex": shx,
                                "choice": "move",
                                "target2_hex": dst,
                            },
                        }
                    )
            return

        if sp == "trap":
            if not e_min:
                return
            dmgd = [u for u in e_min if u.damage > 0]
            tgt = rng.choice(dmgd) if (dmgd and rng.random() < 0.88) else rng.choice(e_min)
            shx = tgt.hex
            eff_def = int(game.unit_stats(tgt)["defense"])
            lethal = (tgt.damage + 1) >= eff_def
            if lethal:
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                    actions.append(
                        {
                            "kind": "cast",
                            "spell": "trap",
                            "target_hex": shx,
                            "mana_after": int(board.mana[col]),
                        }
                    )
                except G.RuleError:
                    actions.append(
                        {
                            "kind": "reject",
                            "action": {"kind": "cast", "spell": "trap", "target_hex": shx},
                        }
                    )
            else:
                nbrs = _hex_neighbors(shx)
                empty_nbrs = [h for h in nbrs if h not in occ]
                if not nbrs:
                    return
                dst = rng.choice(empty_nbrs) if (empty_nbrs and rng.random() < 0.85) else rng.choice(nbrs)
                q, r = map(int, dst.split(","))
                try:
                    _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                    actions.append(
                        {
                            "kind": "cast2",
                            "spell": "trap",
                            "target_hex": shx,
                            "target2_hex": dst,
                            "mana_after": int(board.mana[col]),
                        }
                    )
                except G.RuleError:
                    actions.append(
                        {
                            "kind": "reject",
                            "action": {
                                "kind": "cast2",
                                "spell": "trap",
                                "target_hex": shx,
                                "target2_hex": dst,
                            },
                        }
                    )
            return

        if sp in FRIENDLY_DUR_NAMES:
            pool = f_min if (f_min and rng.random() < 0.90) else f_all
            if not pool:
                return
            tgt = rng.choice(pool)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp in ENEMY_DUR_NAMES or sp in CAT1A_NAMES or sp in CAT1B_NAMES or sp == "impending_doom":
            if not e_min:
                return
            if sp in CAT1A_NAMES or sp == "impending_doom":
                dmgd = [u for u in e_min if u.damage > 0]
                tgt = rng.choice(dmgd) if (dmgd and rng.random() < 0.85) else rng.choice(e_min)
            else:
                tgt = rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp == "unholy_might":
            necro = next((u for u in f_all if u.template_id == "necromancer"), None)
            if not necro or not e_min:
                return
            adj = [e for e in e_min if _hex_dist(necro.hex, e.hex) <= 1]
            tgt = rng.choice(adj) if (adj and rng.random() < 0.85) else rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp in CAT1C_MINION_NAMES:
            if not f_min or not e_min:
                return
            atkd = [u for u in f_min if u.attacked]
            src = rng.choice(atkd) if (atkd and rng.random() < 0.90) else rng.choice(f_min)
            in_r = [e for e in e_min if _hex_dist(src.hex, e.hex) <= int(game.unit_stats(src)["range"])]
            tgt = rng.choice(in_r) if (in_r and rng.random() < 0.85) else rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"sourceId": src.id, "targetId": tgt.id})
                actions.append({"kind": "cast2", "spell": sp, "target_hex": src.hex, "target2_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": src.hex, "target2_hex": tgt.hex}})
            return

        if sp == "normalize":
            active_t = [hx for hx in board.terrain.values() if hx is not None]
            if not active_t:
                return
            dst = rng.choice(active_t)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                actions.append({"kind": "cast", "spell": "normalize", "target_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "normalize", "target_hex": dst}})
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

    # 1. Pre-attack spell step
    for _ in range(rng.randint(1, 2)):
        try_spell_step()

    # 2. Optional move
    f_movers = [u for u in board.units.values() if u.team == col and not u.moved and not u.exhausted]
    if f_movers and rng.random() < 0.65:
        u = rng.choice(f_movers)
        st = game.unit_stats(u)
        occ = {x.hex for x in board.units.values()}
        rad = max(1, int(st["speed"]))
        ball = [h for h in _hex_ball(u.hex, rad) if h not in occ]
        if ball:
            dst = rng.choice(ball)
            q, r = map(int, dst.split(","))
            src = u.hex
            try:
                G.move_unit(game, col, 0, u.id, q, r)
                actions.append({"kind": "move", "from_hex": src, "to_hex": dst})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "move", "from_hex": src, "to_hex": dst}})

    # 3. Interleaved attacks & mid-combat spells (stumble/double_stumble/force_back/wild_card/trap + follow-up attacks!)
    for _ in range(rng.randint(2, 4)):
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
            if st["flurry"] and isinstance(st["attack"], int) and rng.random() < 0.55:
                rem_f = int(st["attack"]) if att.flurry_remaining is None else att.flurry_remaining
                amt = rng.randint(1, rem_f)
                try:
                    G.attack_unit(game, col, 0, att.id, victim.id, amount=amt)
                    actions.append({"kind": "attack_split", "from_hex": a_hex, "to_hex": v_hex, "dmg": amt})
                    did_atk = True
                    break
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": a_hex, "to_hex": v_hex, "dmg": amt}})
            else:
                try:
                    G.attack_unit(game, col, 0, att.id, victim.id)
                    actions.append({"kind": "attack", "from_hex": a_hex, "to_hex": v_hex})
                    did_atk = True
                    break
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "attack", "from_hex": a_hex, "to_hex": v_hex}})
        # Interleave mid-combat spell cast right after an attack (tests Cat 2a + follow-up attacks / Cat 1c!)
        if rng.random() < 0.70:
            try_spell_step()
        if not did_atk:
            break

    # 4. 2-3 post-attack spell casts
    for _ in range(rng.randint(2, 3)):
        try_spell_step()

    # 5. Optional buy
    if rng.random() < 0.25:
        tid = rng.choice(("zombie",) + tuple(t for t in ROSTER_IDS if t in game.unit_catalog))
        if (tid == "zombie" or tid in game.teams[col].researched) and game.teams[col].souls >= game.template(tid).cost:
            G.buy_reinforcement(game, col, 0, tid)
            actions.append({"kind": "buy", "template_id": tid})

    # 6. Optional exile / blink
    f_min_ex = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
    if len(f_min_ex) >= 2 and rng.random() < 0.20:
        u_ex = rng.choice(f_min_ex)
        hx = u_ex.hex
        if game.unit_stats(u_ex)["blink"] and not u_ex.exhausted:
            G.blink_unit(game, col, 0, u_ex.id)
        else:
            G.exile_unit(game, col, 0, u_ex.id)
        actions.append({"kind": "exile", "target_hex": hx})

    # 7. PHASE_SPAWN (if not spawn_locked)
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

    return actions


def generate_random_wave6_case(case_id: int, rng: random.Random) -> dict:
    """Generate a randomized 3-4 turn Full-46 differential case covering all 46 / 46 spells."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    seed = rng.randrange(1, 1 << 30)
    use_adv_necro = rng.random() < 0.25
    game, board, templates = _setup_base_game(seed=seed, adv_necro=use_adv_necro)
    necro_setup = {"yellow": "basic", "blue": "basic"}
    if use_adv_necro:
        adv_choices = ("basic", "mana", "army", "combat", "terrain")
        for col in ("yellow", "blue"):
            nc = rng.choice(adv_choices)
            necro_setup[col] = nc
            necro = next(u for u in board.units.values() if u.team == col and u.template_id == "necromancer")
            necro.necromancer_type = nc
            if nc == "mana":
                board.infinite_mana[col] = True

    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    occ = {u.hex for u in board.units.values()}
    center = [f"{q},{r}" for q in range(2, 8) for r in range(2, 8) if f"{q},{r}" not in occ and f"{q},{r}" not in water_set]
    rng.shuffle(center)
    avail_tids = [t for t in ROSTER_IDS if t in game.unit_catalog]
    n_each = rng.randint(3, 5)
    for col, pref in (("yellow", "ry"), ("blue", "rb")):
        for i in range(n_each):
            if not center:
                break
            hx = center.pop()
            tid = rng.choice(avail_tids)
            u = G.UnitInstance(f"{pref}{i}", tid, col, hx)
            board.units[u.id] = u

    for col in ("yellow", "blue"):
        board.mana[col] = rng.randint(1, 7)
        hand_n = rng.randint(5, 7)
        cards = [make_card(rng.choice(CAT2A_DISP_NAMES)) for _ in range(2)]
        cards += [make_card(rng.choice(FULL_46_NAMES)) for _ in range(hand_n - 2)]
        board.spells[col] = cards
        board.reinforcements[col] = [rng.choice(("zombie",) + tuple(avail_tids)) for _ in range(rng.randint(1, 3))]

    init_snap = _snapshot_python_board(game, board)
    turns = []
    n_turns = rng.randint(3, 4)
    for _ in range(n_turns):
        if game.winner:
            break
        col = game.turn
        actions = _play_random_w6_turn(game, board, col, rng)
        _finish_turn_py(game, board, col, actions, turns)

    return {
        "case_id": case_id,
        "wave": 6,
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


def build_all_cases(n_random: int = 1000, seed: int = 20261216) -> list:
    cases = generate_targeted_edge_cases()
    rng = random.Random(seed)
    base_id = len(cases)
    for i in range(n_random):
        cases.append(generate_random_wave6_case(base_id + i, rng))
    return cases


class TestSpellsWave6Diff(unittest.TestCase):
    def test_1020_plus_minions_python_full46_cases_and_rust_diff(self):
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        n_random = int(os.environ.get("SPELLS_W6_DIFF_CASES", "1000"))
        cases = build_all_cases(n_random=n_random, seed=20261216)
        self.assertGreaterEqual(len(cases), 1016)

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
            set(FULL_46_NAMES),
            f"unexercised Full-46 spells: {set(FULL_46_NAMES) - seen_spells}",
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
        self.assertGreaterEqual(n_rejects, 200)

        rust_bin = os.environ.get("MINIONS_RUST_BIN", "") or _find_rust_bin()
        if rust_bin:
            out = run_rust_spell_diff(rust_bin, cases)
            self.assertIn(f"{len(cases)}/{len(cases)} PASS", out)


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 6 Full-46 1,020+-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (plus 20 targeted/stratified cases)")
    ap.add_argument("--seed", type=int, default=20261216)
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
    assert seen == set(FULL_46_NAMES), f"missing Full-46 spells: {set(FULL_46_NAMES) - seen}"
    assert n_rej >= 200, f"expected >= 200 negative rejections, got {n_rej}"
    print(
        f"generated {len(cases)} minions-python Full-46 Wave-6 cases "
        f"(ALL {len(seen)}/46 SPELLS covered, {n_split} attack_split, {n_rej} negative rejection checks)"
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
