import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Tauto

/-!
# The attack phase of a complete Minions turn, abstractly (with `allow_exile` / `Exile`)

A *complete declaration* fixes, for every friendly unit, where it ends the turn (`DestCommit.at_ d` for a
non-exiled destination or `DestCommit.exiled` / `MOVE_EXILE` for a declared exile), and for every enemy whether
it is killed (or unsummoned) or stays. Realizing it means ordering single moves, attacks, and exiles so that all
of that happens (`crates/games/minions/src/steps.rs`: `attack_part_fast`, `realize_sequential`, `exact_realize`,
`dp_realize_log_bounded`).

The model keeps what decides realizability:

* `allowExile : Bool` controls whether `Act.exile` is permitted at all; friendly necromancers (`isNecro u = true`)
  and friends committed to a board destination (`DestCommit.at_ _`) can never exile (`canExileUnit`).
* A unit attacks at most once, never moves after attacking (`ATTACKED` blocks `can_move_piece`), and never moves
  or attacks after exiling. A non-exiled unit declared to move (`mover u = true ∧ exile u = false`) attacks from
  its destination after moving; a staying unit attacks from its origin.
* Whether a declared non-exiled move can happen depends only on which enemies are already dead (dead enemies stop
  blocking paths and free their hexes) and which friends have already left their origin — either by moving or by
  exiling (`moved ∪ exiled`); more of either never hurts (`canMove_mono`). Friends never block paths.
* Damage accumulates on a target until it reaches `hp e`; then the target leaves the board.
* Killing an enemy necromancer wins the game at once, which completes any declaration.

Backwards compatibility: all new exile fields on `Inst` default to `false` (`allowExile := false`,
`isNecro := fun _ => false`, `exile := fun _ => false`), so every non-exile declaration embeds unchanged.

Note on combat exiles: in this hex-abstract model `Inst`, `dmg u e` is fixed per unit and target. When
`allowExile = true` and a declared `MOVE_EXILE` unit can attack a target (`combat_exiles ≠ 0`), its relay hex is
chosen dynamically during the turn and can be blocked by a non-exiled mover — `DP.lean` formalizes that concrete
hex-level interaction and proves why `can_prove_impossible` in `dp_realize_log_bounded` requires `combat_exiles = 0`.
-/

namespace Minions

/-- A friendly unit's destination commitment in a lattice node or declaration (`legal.rs::DestCommit`). -/
inductive DestCommit (H : Type)
  | open_
  | at_ (h : H)
  | exiled
  deriving DecidableEq, Repr

/-- Whether a friendly unit is permitted to exile (`legal.rs::can_exile_f`): requires `allowExile = true`,
not a friendly necromancer, and not committed to a board hex `DestCommit.at_ _`. -/
def canExileUnit {H : Type} (allowExile : Bool) (isNecro : Bool) (d : DestCommit H) : Bool :=
  allowExile && !isNecro && match d with
    | .at_ _ => false
    | .open_ | .exiled => true

theorem canExileUnit_at {H : Type} (allowExile isNecro : Bool) (h : H) :
    canExileUnit allowExile isNecro (.at_ h) = false := by
  simp [canExileUnit]

theorem canExileUnit_necro {H : Type} (allowExile : Bool) (d : DestCommit H) :
    canExileUnit allowExile true d = false := by
  simp [canExileUnit]

theorem canExileUnit_disallow {H : Type} (isNecro : Bool) (d : DestCommit H) :
    canExileUnit false isNecro d = false := by
  simp [canExileUnit]

theorem canExileUnit_eq_true_iff {H : Type} (allowExile isNecro : Bool) (d : DestCommit H) :
    canExileUnit allowExile isNecro d = true ↔
      allowExile = true ∧ isNecro = false ∧ ∀ h, d ≠ .at_ h := by
  cases d <;> simp [canExileUnit]

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]

/-- A complete declaration in a fixed position (generalized for `allow_exile` / `MOVE_EXILE`). -/
structure Inst (U E : Type) [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E] where
  /-- The unit is declared to move to a board hex distinct from its origin (it must, and attacks only after moving). -/
  mover : U → Bool
  /-- Damage the unit deals the target (0 if it cannot attack it with the declared fate). -/
  dmg : U → E → ℕ
  /-- Damage still needed to remove the target. -/
  hp : E → ℕ
  /-- Every enemy on the board still stands (damage below its defense). -/
  hp_pos : ∀ e, 0 < hp e
  /-- The target is declared to be killed or unsummoned (otherwise it stays). -/
  kill : E → Bool
  /-- The target is the enemy necromancer: removing it wins the game. -/
  necro : E → Bool
  /-- The declared move of the unit is possible once these enemies are dead and these friends have vacated
  their origins (by moving or exiling). -/
  canMove : U → Finset E → Finset U → Bool
  canMove_mono : ∀ u D D' M M', D ⊆ D' → M ⊆ M' → canMove u D M = true → canMove u D' M' = true
  /-- Whether the `Exile` action is allowed in this game variant (`allow_exile`). -/
  allowExile : Bool := false
  /-- Whether the friendly unit is our necromancer (necromancers can never exile). -/
  isNecro : U → Bool := fun _ => false
  /-- Whether the friendly unit is declared `MOVE_EXILE` (`DestCommit.exiled`). -/
  exile : U → Bool := fun _ => false

/-- What has happened so far in the attack phase. -/
@[ext]
structure St (U E : Type) where
  dead : Finset E
  moved : Finset U
  used : Finset U
  exiled : Finset U
  acc : E → ℕ

variable (I : Inst U E)

/-- Whether friendly unit `u` is allowed to exile under `I` (complete declaration: `exile u = true` corresponds to
`DestCommit.exiled`, `exile u = false` to `DestCommit.at_ _`). -/
def Inst.canExile (u : U) : Bool :=
  I.allowExile && !I.isNecro u && I.exile u

/-- Pure non-combat exiles only: no unit declared `MOVE_EXILE` can deal damage to any declared target
(matching `combat_exiles == 0` in `steps.rs::dp_realize_log_bounded`). Automatically holds when
`I.allowExile = false` or `∀ u, I.exile u = false`. -/
def NoCombatExiles : Prop :=
  ∀ u e, I.exile u = true → I.kill e = true → I.dmg u e = 0

/-- The single actions of the attack phase. -/
inductive Act (U E : Type)
  | move (u : U)
  | atk (u : U) (e : E)
  | exile (u : U)
  deriving DecidableEq

/-- Whether an action may be played now. -/
def enabled (s : St U E) : Act U E → Prop
  | .move u =>
      I.mover u = true ∧ I.exile u = false ∧ u ∉ s.moved ∧ u ∉ s.used ∧ u ∉ s.exiled ∧
        I.canMove u s.dead (s.moved ∪ s.exiled) = true
  | .atk u e =>
      u ∉ s.used ∧ u ∉ s.exiled ∧ (I.mover u = true → I.exile u = false → u ∈ s.moved) ∧
        e ∉ s.dead ∧ I.kill e = true ∧ 0 < I.dmg u e
  | .exile u =>
      I.allowExile = true ∧ I.isNecro u = false ∧ I.exile u = true ∧ u ∉ s.exiled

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
  | .exile u => { s with exiled := insert u s.exiled }

/-- The declaration has happened: the game was won, or every non-exiled move, every declared exile, and every
declared removal took place. -/
def goal (s : St U E) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.mover u = true → I.exile u = false → u ∈ s.moved) ∧
     (∀ u, I.exile u = true → u ∈ s.exiled) ∧
     (∀ e, I.kill e = true → e ∈ s.dead))

instance (s : St U E) : Decidable (goal I s) := by unfold goal; infer_instance

/-- Some sequence of enabled actions reaches the goal. -/
inductive Reach : St U E → Prop
  | done {s} : goal I s → Reach s
  | step {s} (a : Act U E) : enabled I s a → Reach (apply I s a) → Reach s

/-- The start of the attack phase. -/
def start : St U E := ⟨∅, ∅, ∅, ∅, fun _ => 0⟩

/-- The declaration is realizable. -/
def Realizable : Prop := Reach I (start (U := U) (E := E))

/-! ## Basic exile invariants -/

theorem exile_not_enabled_of_disallow (h : I.allowExile = false) (s : St U E) (u : U) :
    ¬ enabled I s (.exile u) := by
  simp [enabled, h]

theorem exile_not_enabled_of_necro {u : U} (h : I.isNecro u = true) (s : St U E) :
    ¬ enabled I s (.exile u) := by
  simp [enabled, h]

theorem noCombatExiles_of_no_exile (h : ∀ u, I.exile u = false) : NoCombatExiles I := by
  intro u _ hx
  simp [h u] at hx

/-- If a friendly unit is declared `MOVE_EXILE` while exiling is disallowed or the unit is our necromancer,
and no declared target is the enemy necromancer, the declaration is unrealizable. -/
theorem not_reach_of_illegal_exile (hn : ∀ e, I.kill e = true → I.necro e = false)
    {u : U} (hx : I.exile u = true) (hbad : I.allowExile = false ∨ I.isNecro u = true)
    {s : St U E} (h : Reach I s) :
    (∀ e ∈ s.dead, I.kill e = true) → u ∉ s.exiled → False := by
  induction h with
  | @done s hg =>
    intro hdead hnu
    rcases hg with ⟨e, he, hne⟩ | ⟨_, hex, _⟩
    · have := hn e (hdead e he)
      simp [this] at hne
    · exact hnu (hex u hx)
  | @step s a ha _ ih =>
    intro hdead hnu
    cases a with
    | move v => exact ih hdead hnu
    | atk v e' =>
      obtain ⟨_, _, _, _, hk, _⟩ := ha
      refine ih (fun e he => ?_) hnu
      simp only [apply] at he
      split_ifs at he
      · rcases Finset.mem_insert.1 he with rfl | he
        · exact hk
        · exact hdead e he
      · exact hdead e he
    | exile v =>
      have hvu : v ≠ u := by
        rintro rfl
        rcases hbad with h0 | h1
        · exact exile_not_enabled_of_disallow I h0 s v ha
        · exact exile_not_enabled_of_necro I h1 s ha
      exact ih hdead (by simp [apply, hvu.symm, hnu])

theorem not_realizable_of_illegal_exile (hn : ∀ e, I.kill e = true → I.necro e = false)
    {u : U} (hx : I.exile u = true) (hbad : I.allowExile = false ∨ I.isNecro u = true) :
    ¬ Realizable I :=
  fun hr => not_reach_of_illegal_exile I hn hx hbad hr (by simp [start]) (by simp [start])

end Minions
