# MinionsRealize

Lean 4 (Mathlib) proofs about the correctness of the Minions turn-legality algorithms in
`crates/games/minions/src` (`steps.rs`, `legal.rs`). Build: `lake build` (no `sorry`, no axioms).

**Status: closed (2026-11-17).** The algorithms are proved correct on their abstract models. The correspondence
between the Rust code and these models is deliberately not formalized; the Rust side is checked empirically instead
(census against the exact SAT solver, `STEPS_INC_VERIFY`, `LATTICE_CHECK_STATS`).

| File | What it proves |
|---|---|
| `Model.lean` | The attack phase of a complete declaration as an abstract instance (units, targets, damage, moves). |
| `MovesFirst.lean` | Playing a possible move never loses a realization, so a realizer may make every move first. |
| `Groups.lean` | Every realization can be rearranged so that each target falls to one group of attacks (`reach_iff_nreach`). |
| `DP.lean` | The `dp_realize` search (moves, then a minimal attacker group per target, memoized) is complete (`realizable_iff_dpReach`). |
| `Greedy.lean` | The greedy sequential realizer is incomplete (a three-unit counterexample). |
| `HallBound.lean` | The relaxed Hall (deficiency) rejection never rejects a realizable declaration (`hall_bound`; necromancer kills excepted). |
| `Contract.lean` | The three-verdict contract (accept only realizable, reject only unrealizable, unknown decides nothing) and that certificate-checked accepts satisfy it. |
| `Legal.lean` | `legal::decide` on lattice nodes: every rejection is sound under the `Run` relaxation (layering fixpoint, closed hexes, slot and cover bounds, implied removals, relaxed assignment), and its running time is polynomial, at most K (N+1)^5 steps on N hexes (`decideCost_le`). |
