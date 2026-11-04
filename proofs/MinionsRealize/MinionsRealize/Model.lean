import Mathlib

/-!
# The attack phase of a complete Minions turn, abstractly

A *complete declaration* fixes, for every friendly unit, where it ends the turn, and for every enemy whether
it is killed (or unsummoned) or stays. Realizing it means ordering single moves and attacks so that all of
that happens (`crates/games/minions/src/steps.rs`: `attack_part_fast`, `realize_sequential`, `exact_realize`).

The model keeps exactly what decides realizability:

* A unit attacks at most once, and never moves after attacking (`ATTACKED` blocks `can_move_piece`), so a
  unit declared to move attacks from its destination, after moving; a staying unit attacks from its origin.
  Hence which targets a unit can damage, and by how much, is fixed by the declaration: `dmg u e`
  (0 when out of range, when the attack type would give the target the wrong fate, or when the unit cannot
  attack at all, e.g. a lumbering unit that moves).
* Whether a declared move can happen depends only on which enemies are already dead (dead enemies stop
  blocking paths and free their hexes) and which friends have already moved (freeing destination hexes);
  more of either never hurts (`canMove_mono`). Friends never block paths.
* Damage accumulates on a target until it reaches `hp e`; then the target leaves the board.
* Killing an enemy necromancer wins the game at once, which completes any declaration.

Attacks on enemies declared to stay are left out of the model: they can only consume an attacker or kill an
enemy that must survive, so no realization needs one.

Declared cycles (units rotating through each other's hexes, `MinionsMove::Cycle`) are not modelled: in the
engine they are one simultaneous action. This file proves results for turns without cycles.
-/

namespace Minions

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]

/-- A complete declaration in a fixed position. -/
structure Inst (U E : Type) [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E] where
  /-- The unit is declared to move (it must, and it attacks only after moving). -/
  mover : U → Bool
  /-- Damage the unit deals the target from its final hex (0 if it cannot attack it with the declared fate). -/
  dmg : U → E → ℕ
  /-- Damage still needed to remove the target. -/
  hp : E → ℕ
  /-- Every enemy on the board still stands (damage below its defense). -/
  hp_pos : ∀ e, 0 < hp e
  /-- The target is declared to be killed or unsummoned (otherwise it stays). -/
  kill : E → Bool
  /-- The target is the enemy necromancer: removing it wins the game. -/
  necro : E → Bool
  /-- The declared move of the unit is possible once these enemies are dead and these friends have moved. -/
  canMove : U → Finset E → Finset U → Bool
  canMove_mono : ∀ u D D' M M', D ⊆ D' → M ⊆ M' → canMove u D M = true → canMove u D' M' = true

/-- What has happened so far in the attack phase. -/
@[ext]
structure St (U E : Type) where
  dead : Finset E
  moved : Finset U
  used : Finset U
  acc : E → ℕ

variable (I : Inst U E)

/-- The single actions of the attack phase. -/
inductive Act (U E : Type)
  | move (u : U)
  | atk (u : U) (e : E)
  deriving DecidableEq

/-- Whether an action may be played now. -/
def enabled (s : St U E) : Act U E → Prop
  | .move u => I.mover u = true ∧ u ∉ s.moved ∧ u ∉ s.used ∧ I.canMove u s.dead s.moved = true
  | .atk u e => u ∉ s.used ∧ (I.mover u = true → u ∈ s.moved) ∧ e ∉ s.dead ∧ I.kill e = true ∧ 0 < I.dmg u e

instance (s : St U E) (a : Act U E) : Decidable (enabled I s a) := by
  cases a <;> unfold enabled <;> infer_instance

/-- The position after an action. -/
def apply (s : St U E) : Act U E → St U E
  | .move u => { s with moved := insert u s.moved }
  | .atk u e =>
    let a := s.acc e + I.dmg u e
    { s with used := insert u s.used
             acc := Function.update s.acc e a
             dead := if I.hp e ≤ a then insert e s.dead else s.dead }

/-- The declaration has happened: the game was won, or every move and every declared removal took place. -/
def goal (s : St U E) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.mover u = true → u ∈ s.moved) ∧ (∀ e, I.kill e = true → e ∈ s.dead))

instance (s : St U E) : Decidable (goal I s) := by unfold goal; infer_instance

/-- Some sequence of enabled actions reaches the goal. -/
inductive Reach : St U E → Prop
  | done {s} : goal I s → Reach s
  | step {s} (a : Act U E) : enabled I s a → Reach (apply I s a) → Reach s

/-- The start of the attack phase. -/
def start : St U E := ⟨∅, ∅, ∅, fun _ => 0⟩

/-- The declaration is realizable. -/
def Realizable : Prop := Reach I (start (U := U) (E := E))

end Minions
