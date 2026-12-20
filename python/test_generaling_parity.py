#!/usr/bin/env python3
"""Differential parity oracle & test suite against `minions-python/minions/rules/game.py`.

Usage:
  1. As a JSON oracle invoked by Rust integration tests (`tests/generaling_rules_test.rs`):
     `python3 python/test_generaling_parity.py --oracle`
     Reads a JSON list of scenarios from stdin and writes JSON step-by-step reference states
     produced by `minions-python/minions/rules/game.py` to stdout.
  2. Standalone Python self-check:
     `python3 python/test_generaling_parity.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

MINIONS_PY_ROOT = Path("/home/matir/playground/minions-python")
if str(MINIONS_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIONS_PY_ROOT))

import minions.rules.game as g  # noqa: E402


SIDE_TO_COLOR = ("yellow", "blue")
SPECIAL_IDS = ("copycat", "metamagic", "thaumaturgy")
ORDINARY_UNIT_IDS = [u.id for u in g.EXISTING_UNITS]


def _snapshot(game: g.Game, order: List[str], side: int) -> Dict[str, Any]:
    color = SIDE_TO_COLOR[side]
    idx_map = {item_id: i for i, item_id in enumerate(order)}
    credits = [
        [int(game.techline["credits"][c].get(item_id, 0)) for item_id in order]
        for c in SIDE_TO_COLOR
    ]
    next_march = g._next_march_item(game, color)
    next_march_idx = idx_map[next_march] if next_march is not None else len(order)
    tech_targets = [idx_map[item_id] for item_id in g._tech_targets(game, color)]
    teched_units = [
        sorted(
            item_id
            for item_id in game.techline["teched"][c]
            if g._techline_item_kind(item_id) == "unit"
        )
        for c in SIDE_TO_COLOR
    ]
    avail_units = [
        sorted(
            item_id
            for item_id in game.teams[c].researched.keys()
            if item_id in ORDINARY_UNIT_IDS
        )
        for c in SIDE_TO_COLOR
    ]
    special_owned = [
        {sp: g._team_has_tech(game, c, sp) for sp in SPECIAL_IDS}
        for c in SIDE_TO_COLOR
    ]
    thaum = game.techline["activeEffects"]["thaumaturgy"]
    return {
        "turn_side": 0 if game.turn == "yellow" else 1,
        "souls": [int(game.teams["yellow"].souls), int(game.teams["blue"].souls)],
        "credits": credits,
        "next_march_idx": next_march_idx,
        "tech_targets": tech_targets,
        "teched_units": teched_units,
        "avail_units": avail_units,
        "special_owned": special_owned,
        "thaumaturgy_active": [bool(thaum["yellow"]), bool(thaum["blue"])],
        "credits_left": int(g._tech_credit_count(game, color)),
        "board_hand_sizes": [
            [len(b.spells["yellow"]) for b in game.boards],
            [len(b.spells["blue"]) for b in game.boards],
        ],
    }


def _install_order(game: g.Game, order: List[str]) -> None:
    top_len = len(order) // 2
    paired = top_len * 2
    top = [order[i] for i in range(0, paired, 2)]
    bottom = [order[i + 1] for i in range(0, paired, 2)]
    if paired < len(order):
        bottom.append(order[paired])
    game.techline["order"] = list(order)
    game.techline["piles"] = [top, bottom]


def run_oracle_scenario(spec: Dict[str, Any]) -> Dict[str, Any]:
    board_count = int(spec["board_count"])
    order = list(spec["order"])
    starting_souls = [int(spec["starting_souls"][0]), int(spec["starting_souls"][1])]
    turns = spec["turns"]

    game = g.create_game(board_count=board_count, mode="techline", seed=12345)
    _install_order(game, order)
    game.teams["yellow"].souls = starting_souls[0]
    game.teams["blue"].souls = starting_souls[1]
    # Clear any auto-researched units so Zombie is the sole starting buyable unit.
    for c in SIDE_TO_COLOR:
        game.teams[c].researched = {}

    turn_reports: List[Dict[str, Any]] = []
    for turn_moves in turns:
        color = game.turn
        side = 0 if color == "yellow" else 1
        pre_turn_snap = _snapshot(game, order, side)
        move_results: List[Dict[str, Any]] = []
        metamagic_draws_total = 0

        for mv in turn_moves:
            kind = mv["kind"]
            if kind == "march":
                item_id = g._next_march_item(game, color)
                assert item_id is not None, "no march item"
                g.place_tech_credit(game, color, item_id, "march")
            elif kind == "tech":
                slot_idx = int(mv["slot"])
                g.place_tech_credit(game, color, order[slot_idx], "tech")
            elif kind == "buy_extra_credit":
                g.buy_tech_credit(game, color)
            elif kind == "activate_metamagic":
                _, drawn = g.activate_tech(game, color, "metamagic")
                metamagic_draws_total += len(drawn)
            elif kind == "activate_thaumaturgy":
                g.activate_tech(game, color, "thaumaturgy")
            elif kind == "end_generaling":
                pass
            else:
                raise ValueError(f"unknown move kind: {kind}")

            move_results.append(
                {
                    "move": mv,
                    "souls": [int(game.teams["yellow"].souls), int(game.teams["blue"].souls)],
                    "credits_left": int(g._tech_credit_count(game, color)),
                    "tech_targets": [
                        order.index(item_id) for item_id in g._tech_targets(game, color)
                    ],
                }
            )

        pre_eot_souls = [int(game.teams["yellow"].souls), int(game.teams["blue"].souls)]
        expected_board_incomes = [int(g._board_income(game, color, b)) for b in game.boards]
        g.end_turn(game, color)
        post_eot_snap = _snapshot(game, order, 0 if game.turn == "yellow" else 1)

        turn_reports.append(
            {
                "side": side,
                "pre_turn": pre_turn_snap,
                "moves": move_results,
                "pre_eot_souls": pre_eot_souls,
                "eot_board_incomes": expected_board_incomes,
                "metamagic_draws_total": metamagic_draws_total,
                "post_eot": post_eot_snap,
            }
        )

    return {
        "board_count": board_count,
        "turns": turn_reports,
    }


def run_standalone_checks() -> None:
    # 1. Verify 2-pile shuffle invariants across multiple seeds in minions-python.
    for seed in range(1, 10):
        game = g.create_game(board_count=2, mode="techline", seed=seed)
        order = game.techline["order"]
        top, bottom = game.techline["piles"]
        assert len(order) == 22, len(order)
        assert order[0] == "skeleton" and order[1] == "serpent"
        assert top[0] == "skeleton" and bottom[0] == "serpent"
        assert len(top) == 11 and len(bottom) == 11
        pos = {item: i for i, item in enumerate(g.TECHLINE_ORDER)}
        assert all(pos[a] < pos[b] for a, b in zip(top[1:], top[2:]))
        assert all(pos[a] < pos[b] for a, b in zip(bottom[1:], bottom[2:]))

    # 2. Verify $4n pre-credit buy + completion refund + ply-3 unlock + Copycat + Metamagic + Thaumaturgy.
    spec = {
        "board_count": 2,
        "order": ["skeleton", "copycat", "metamagic", "thaumaturgy", "serpent"],
        "starting_souls": [8, 90],  # 4n = 8 for side 0!
        "turns": [
            # Turn 0 (yellow, souls=8, B=2 -> 5n=10, 4n=8, refund=2):
            # March skeleton (free), BuyExtraCredit (8-10=-2, within -2 debt limit), Tech skeleton (-2+2=0).
            [
                {"kind": "march"},
                {"kind": "buy_extra_credit"},
                {"kind": "tech", "slot": 0},
            ],
            # Turn 1 (blue, souls=40):
            # March skeleton (blocked without copycat), buy credits, march+tech copycat,
            # tech skeleton, march+tech metamagic & thaumaturgy, activate both once.
            [
                {"kind": "march"},
                {"kind": "buy_extra_credit"},
                {"kind": "march"},
                {"kind": "buy_extra_credit"},
                {"kind": "tech", "slot": 1},
                {"kind": "buy_extra_credit"},
                {"kind": "tech", "slot": 0},
                {"kind": "buy_extra_credit"},
                {"kind": "march"},
                {"kind": "buy_extra_credit"},
                {"kind": "tech", "slot": 2},
                {"kind": "buy_extra_credit"},
                {"kind": "march"},
                {"kind": "buy_extra_credit"},
                {"kind": "tech", "slot": 3},
                {"kind": "buy_extra_credit"},
                {"kind": "activate_metamagic"},
                {"kind": "buy_extra_credit"},
                {"kind": "activate_thaumaturgy"},
            ],
            # Turn 2 (yellow): skeleton NOW available (ply 3!), suffers -$2/board Thaumaturgy penalty at EOT!
            [
                {"kind": "march"},
            ],
        ],
    }
    res = run_oracle_scenario(spec)
    t0, t1, t2 = res["turns"]
    # Turn 0: yellow ends generaling at $0, skeleton NOT yet in avail_units during turn 0!
    assert t0["pre_eot_souls"][0] == 0
    assert "skeleton" not in t0["pre_turn"]["avail_units"][0]
    # Turn 1: blue activated Metamagic -> drew 2 cards (1 per board), Thaumaturgy active!
    assert t1["metamagic_draws_total"] == 2
    assert t1["post_eot"]["thaumaturgy_active"][1] is True
    # Turn 2 (yellow's next turn = ply 3): skeleton IS now in avail_units[0]!
    assert "skeleton" in t2["pre_turn"]["avail_units"][0]
    # Yellow EOT board income reduced by -$2 per board (3 base - 2 = 1 per board)!
    assert t2["eot_board_incomes"] == [1, 1], t2["eot_board_incomes"]
    # After Turn 2 EOT, blue's Thaumaturgy effect is cleared.
    assert t2["post_eot"]["thaumaturgy_active"][1] is False
    print("test_generaling_parity.py standalone checks PASSED")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--oracle":
        payload = json.load(sys.stdin)
        results = [run_oracle_scenario(spec) for spec in payload["scenarios"]]
        json.dump({"results": results}, sys.stdout)
        return
    run_standalone_checks()


if __name__ == "__main__":
    main()
