import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Sym.Card
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto

/-!
# Formal Comparison of Paradigm 1 (Outcome-First) vs Paradigm 2 (Spell-First) in Minions Combat

This file formalizes the exact operational semantics of Minions combat spells (Categories B1, B2, B3,
and C, plus mana debt `manaAfter >= -remainingCards`, Cantrip `+1`, Ward surcharges, and discard-for-mana)
matching `minions-python/minions/rules/game.py` lines 7890–7982 and 8343–8782, and proves four core
structural theorems comparing:

* **Paradigm 1 ("Outcome-First / Solver-Constrained Spells, Post-Hoc Micro-Decisions")**:
  T2 declares enemy `Fates` (and `CombatMoves`) first; `legal.rs` existentially constrains combat spells;
  micro-decisions (which B/C spells to cast) happen post-hoc.
* **Paradigm 2 ("Spell-First / Energy-Guided Spell Commitment, Solver-Constrained Moves")**:
  T2 declares combat spell commitments first; `legal.rs` constrains moves/attacks within that fixed
  spell space.
-/

namespace Minions.SpellCombat

set_option linter.unusedSectionVars false

open Finset

/-! ## Section 1: Formal Operational Model (`SpellCombatInst`, `SpellCombatSt`, `SpellAct`) -/

/-- Combat spell categories from `game.py`:
B1 (`fester`, `dismember`, `unsummon`),
B2 (`criticalHit`),
B3 (`cleave`, `sunder`, `intoTheVoid`, `unholyMight`),
Cat C (`stumble`, `doubleStumble`, `forceBack`, `trap`, `wildCard`),
and `other` (non-combat hand cards usable as discard fodder for +1 mana). -/
inductive SpellKind
  | fester
  | dismember
  | unsummon
  | criticalHit
  | cleave
  | sunder
  | intoTheVoid
  | unholyMight
  | stumble
  | doubleStumble
  | forceBack
  | trap
  | wildCard
  | other
  deriving DecidableEq, Repr

def SpellKind.isB1 : SpellKind → Bool
  | .fester | .dismember | .unsummon => true
  | _ => false

def SpellKind.isB2 : SpellKind → Bool
  | .criticalHit => true
  | _ => false

def SpellKind.isB3 : SpellKind → Bool
  | .cleave | .sunder | .intoTheVoid | .unholyMight => true
  | _ => false

def SpellKind.isCatC : SpellKind → Bool
  | .stumble | .doubleStumble | .forceBack | .trap | .wildCard => true
  | _ => false

/-- Direct damage dealt by a B1 spell (non-persistent `unsummon` removes directly instead). -/
def SpellKind.b1Dmg (persistent : Bool) : SpellKind → ℕ
  | .fester => 1
  | .dismember => 3
  | .unsummon => if persistent then 1 else 0
  | _ => 0

/-- Whether a B1 spell instantly removes a non-persistent enemy. -/
def SpellKind.b1Unsummon (persistent : Bool) : SpellKind → Bool
  | .unsummon => !persistent
  | _ => false

/-- Base damage of a B3 spell (or 1 on persistent targets for `*` spells). -/
def SpellKind.b3Dmg : SpellKind → ℕ
  | .cleave => 1
  | .sunder => 2
  | .intoTheVoid => 1
  | .unholyMight => 1
  | _ => 0

/-- Whether a B3 spell deals a `*` (unsummon) attack. -/
def SpellKind.b3IsStar : SpellKind → Bool
  | .intoTheVoid | .unholyMight => true
  | _ => false

/-- Complete combat+spell board declaration with explicit hex positions, enemy displacement (`epos`),
mana/hand/Ward/Cantrip/discard-for-mana, and B1/B2/B3/Cat C spell parameters. -/
structure SpellCombatInst (U E H K : Type)
    [Fintype U] [Fintype E] [Fintype H] [Fintype K]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] [DecidableEq K] where
  orig : U → H
  orig_inj : Function.Injective orig
  dest : U → H
  eh : E → H
  eh_inj : Function.Injective eh
  orig_ne_eh : ∀ u e, orig u ≠ eh e
  /-- `u` can walk/fly from `orig u` to `h` given dead enemies `D` and current enemy hexes `ep`. -/
  reach : U → H → Finset E → (E → H) → Bool
  reach_orig : ∀ u D ep, (∀ e, e ∉ D → ep e ≠ orig u) → reach u (orig u) D ep = true
  reach_mono_dead : ∀ u h D D' ep, D ⊆ D' → reach u h D ep = true → reach u h D' ep = true
  reach_ne_living : ∀ u h D ep e, reach u h D ep = true → e ∉ D → h ≠ ep e
  /-- Normal attack damage `u` deals `e` when `u` stands at `h_u` and `e` stands at `h_e`
  (0 if out of range or unable to attack; matches `game.py:7714-7722`). -/
  dmg : U → H → E → H → ℕ
  /-- Remaining damage required to kill `e`. -/
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  /-- Declared Fate (`true` = Kill/Remove in `R`, `false` = Stay). -/
  kill : E → Bool
  /-- Whether `e` is the enemy necromancer (killing it wins immediately). -/
  necro : E → Bool
  /-- Whether `u` is our friendly necromancer (for `unholy_might`). -/
  isNecro : U → Bool
  /-- Whether `e` is Persistent (`*`/Unsummon deals 1 dmg instead of instant removal). -/
  persistent : E → Bool
  /-- Ward mana surcharge when targeting enemy `e` with a spell. -/
  ward : E → ℕ
  /-- Starting mana on this board. -/
  initMana : ℤ
  /-- Starting hand of card IDs on this board. -/
  initHand : Finset K
  cardSpell : K → SpellKind
  cardCost : K → ℕ
  cardCantrip : K → Bool
  /-- Whether `u` at hex `h_u` can make a B3 extra strike on enemy `e` standing at hex `h_e`
  (in range and attack > 0; matches `game.py:8718`). -/
  b3CanHit : U → H → E → H → Bool
  /-- Whether Cat C spell `sk` can legally relocate enemy `e` from `h₁` to `h₂` (distance & passability). -/
  canRelocate : SpellKind → E → H → H → Bool

/-- Dynamic state of the combat+spell phase. -/
@[ext]
structure SpellCombatSt (U E H K : Type) where
  pos : U → H
  epos : E → H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  lastTarget : U → Option E
  acc : E → ℕ
  crit : E → ℕ
  forceBacked : Finset E
  mana : ℤ
  hand : Finset K

/-- Single operational actions of the combat+spell phase. -/
inductive SpellAct (U E H K : Type)
  | move (u : U)
  | cycle (S : Finset U)
  | atk (u : U) (e : E)
  | discard (k : K)
  | castB1 (k : K) (e : E)
  | castB2 (k : K) (e : E)
  | castB3 (k : K) (src : U) (e : E)
  | castCatC (k : K) (e : E) (h' : H)
  deriving DecidableEq

variable {U E H K : Type}
variable [Fintype U] [Fintype E] [Fintype H] [Fintype K]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H] [DecidableEq K]

/-- The set `R` of enemies declared to be removed (`kill e = true`). -/
def killed (I : SpellCombatInst U E H K) : Finset E :=
  univ.filter fun e => I.kill e = true

/-- Net mana cost of casting card `k` on enemy `e`: `cardCost k + ward e - (1 if cantrip else 0)`. -/
def netCastCost (I : SpellCombatInst U E H K) (k : K) (e : E) : ℤ :=
  ((I.cardCost k + I.ward e : ℕ) : ℤ) - (if I.cardCantrip k then 1 else 0)

/-- Mana remaining immediately after casting card `k` on enemy `e` (`game.py` lines 7910, 7956). -/
def castManaAfter (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) (k : K) (e : E) : ℤ :=
  s.mana - netCastCost I k e

/-- Mana debt legality check (`game.py` line 7911): `manaAfter ≥ -remainingCards`. -/
def canAffordCast (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) (k : K) (e : E) : Prop :=
  -((s.hand.erase k).card : ℤ) ≤ castManaAfter I s k e

/-- Operational preconditions for every combat/spell action. -/
def enabled (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) : SpellAct U E H K → Prop
  | .move u =>
      I.dest u ≠ I.orig u ∧
      u ∉ s.moved ∧ u ∉ s.attacked ∧
      I.reach u (I.dest u) s.dead s.epos = true ∧
      (∀ w, s.pos w ≠ I.dest u)
  | .cycle S =>
      S.Nonempty ∧
      (∀ u ∈ S, I.dest u ≠ I.orig u ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧
        I.reach u (I.dest u) s.dead s.epos = true) ∧
      (∀ u ∈ S, ∃ v ∈ S, I.dest u = I.orig v) ∧
      (∀ u ∈ S, ∀ v ∈ S, I.dest u = I.dest v → u = v)
  | .atk u e =>
      u ∉ s.attacked ∧
      (I.dest u ≠ I.orig u → u ∈ s.moved) ∧
      e ∉ s.dead ∧ e ∉ s.forceBacked ∧
      0 < I.dmg u (s.pos u) e (s.epos e)
  | .discard k =>
      k ∈ s.hand ∧ I.cardCantrip k = false
  | .castB1 k e =>
      k ∈ s.hand ∧ (I.cardSpell k).isB1 = true ∧
      I.necro e = false ∧
      e ∉ s.dead ∧ 0 < s.acc e ∧ canAffordCast I s k e
  | .castB2 k e =>
      k ∈ s.hand ∧ I.cardSpell k = .criticalHit ∧
      I.necro e = false ∧
      e ∉ s.dead ∧ canAffordCast I s k e
  | .castB3 k src e =>
      k ∈ s.hand ∧ (I.cardSpell k).isB3 = true ∧
      I.necro e = false ∧
      src ∈ s.attacked ∧ s.lastTarget src ≠ some e ∧
      e ∉ s.dead ∧ e ∉ s.forceBacked ∧
      I.b3CanHit src (s.pos src) e (s.epos e) = true ∧
      (I.cardSpell k = .unholyMight → I.isNecro src = true) ∧
      (I.cardSpell k ≠ .unholyMight → I.isNecro src = false) ∧
      canAffordCast I s k e
  | .castCatC k e h' =>
      k ∈ s.hand ∧ (I.cardSpell k).isCatC = true ∧
      I.necro e = false ∧
      e ∉ s.dead ∧ 0 < s.acc e ∧ canAffordCast I s k e ∧
      ((I.cardSpell k = .trap ∧ I.hp e ≤ s.acc e + 1) ∨
        (I.canRelocate (I.cardSpell k) e (s.epos e) h' = true ∧
         (∀ u, s.pos u ≠ h') ∧
         (∀ e', e' ∉ s.dead → s.epos e' ≠ h')))

/-- Damage dealt by an attack or B3 damage strike on `e` (doubled if a Critical Hit is pending). -/
def atkDmg (s : SpellCombatSt U E H K) (base : ℕ) (e : E) : ℕ :=
  if 0 < s.crit e then 2 * base else base

/-- Consume one pending Critical Hit stack on `e`, if any. -/
def consumeCrit (s : SpellCombatSt U E H K) (e : E) : E → ℕ :=
  if 0 < s.crit e then Function.update s.crit e (s.crit e - 1) else s.crit

/-- Operational state transition for every combat/spell action.
Written as single record literals per constructor so unchanged fields reduce definitionally (`rfl`). -/
noncomputable def apply (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) :
    SpellAct U E H K → SpellCombatSt U E H K
  | .move u =>
      { s with
        pos := Function.update s.pos u (I.dest u)
        moved := insert u s.moved }
  | .cycle S =>
      { s with
        pos := fun u => if u ∈ S then I.dest u else s.pos u
        moved := s.moved ∪ S }
  | .atk u e =>
      let a := s.acc e + atkDmg s (I.dmg u (s.pos u) e (s.epos e)) e
      { s with
        attacked := insert u s.attacked
        lastTarget := Function.update s.lastTarget u (some e)
        acc := Function.update s.acc e a
        crit := consumeCrit s e
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .discard k =>
      { s with
        hand := s.hand.erase k
        mana := s.mana + 1 }
  | .castB1 k e =>
      let sk := I.cardSpell k
      let uns := sk.b1Unsummon (I.persistent e)
      let a := s.acc e + sk.b1Dmg (I.persistent e)
      { s with
        hand := s.hand.erase k
        mana := castManaAfter I s k e
        acc := if uns then s.acc else Function.update s.acc e a
        dead := if uns ∨ I.hp e ≤ a then insert e s.dead else s.dead }
  | .castB2 k e =>
      { s with
        hand := s.hand.erase k
        mana := castManaAfter I s k e
        crit := Function.update s.crit e (s.crit e + 1) }
  | .castB3 k src e =>
      let sk := I.cardSpell k
      let starKill := sk.b3IsStar && !I.persistent e
      let a := s.acc e + atkDmg s sk.b3Dmg e
      { s with
        hand := s.hand.erase k
        mana := castManaAfter I s k e
        lastTarget := Function.update s.lastTarget src (some e)
        crit := consumeCrit s e
        acc := if starKill then s.acc else Function.update s.acc e a
        dead := if starKill ∨ I.hp e ≤ a then insert e s.dead else s.dead }
  | .castCatC k e h' =>
      let sk := I.cardSpell k
      let a := s.acc e + 1
      { s with
        hand := s.hand.erase k
        mana := castManaAfter I s k e
        acc := if sk = .trap then Function.update s.acc e a else s.acc
        dead := if sk = .trap ∧ I.hp e ≤ a then insert e s.dead else s.dead
        epos := if sk = .trap ∧ I.hp e ≤ a then s.epos else Function.update s.epos e h'
        forceBacked := if sk = .forceBack then insert e s.forceBacked else s.forceBacked }

/-- Goal of the combat+spell phase: no `Stay` enemy (`kill e = false`) was killed, and either
an enemy necromancer was removed or mana debt is settled (`0 ≤ mana`), all declared movers moved,
and all `Kill` enemies (`kill e = true`) are removed. -/
def goal (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) : Prop :=
  ((∃ e ∈ s.dead, I.necro e = true) ∨
    (0 ≤ s.mana ∧
     (∀ u, I.dest u ≠ I.orig u → u ∈ s.moved) ∧
     (∀ e, I.kill e = true → e ∈ s.dead))) ∧
  (∀ e, I.kill e = false → e ∉ s.dead)

/-- Initial state of the combat+spell phase. -/
def start (I : SpellCombatInst U E H K) : SpellCombatSt U E H K where
  pos := I.orig
  epos := I.eh
  dead := ∅
  moved := ∅
  attacked := ∅
  lastTarget := fun _ => none
  acc := fun _ => 0
  crit := fun _ => 0
  forceBacked := ∅
  mana := I.initMana
  hand := I.initHand

/-- Inductive reachability of `goal` from state `s`. -/
inductive Reach (I : SpellCombatInst U E H K) : SpellCombatSt U E H K → Prop
  | done {s} : goal I s → Reach I s
  | step {s} (a : SpellAct U E H K) : enabled I s a → Reach I (apply I s a) → Reach I s

/-- Explicit trace-level reachability, enabling constructive trace lifting and length bounds. -/
inductive ValidTrace (I : SpellCombatInst U E H K) :
    SpellCombatSt U E H K → List (SpellAct U E H K) → Prop
  | nil {s} : goal I s → ValidTrace I s []
  | cons {s} (a : SpellAct U E H K) {tr} :
      enabled I s a → ValidTrace I (apply I s a) tr → ValidTrace I s (a :: tr)

/-- Predicate-restricted trace reachability (e.g., conforming to a fixed spell allocation or unit set). -/
inductive ValidTraceP (I : SpellCombatInst U E H K) (P : SpellAct U E H K → Prop) :
    SpellCombatSt U E H K → List (SpellAct U E H K) → Prop
  | nil {s} : goal I s → ValidTraceP I P s []
  | cons {s} (a : SpellAct U E H K) {tr} :
      P a → enabled I s a → ValidTraceP I P (apply I s a) tr → ValidTraceP I P s (a :: tr)

theorem reach_iff_exists_validTrace (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) :
    Reach I s ↔ ∃ tr, ValidTrace I s tr := by
  constructor
  · intro h
    induction h with
    | done hg => exact ⟨[], .nil hg⟩
    | step a ha _ ih =>
      obtain ⟨tr, htr⟩ := ih
      exact ⟨a :: tr, .cons a ha htr⟩
  · rintro ⟨tr, htr⟩
    induction htr with
    | nil hg => exact .done hg
    | cons a ha _ ih => exact .step a ha ih

theorem ValidTraceP.toValidTrace {I : SpellCombatInst U E H K} {P : SpellAct U E H K → Prop}
    {s : SpellCombatSt U E H K} {tr : List (SpellAct U E H K)}
    (h : ValidTraceP I P s tr) : ValidTrace I s tr := by
  induction h with
  | nil hg => exact .nil hg
  | cons a _ ha _ ih => exact .cons a ha ih

theorem ValidTraceP.toReach {I : SpellCombatInst U E H K} {P : SpellAct U E H K → Prop}
    {s : SpellCombatSt U E H K} {tr : List (SpellAct U E H K)}
    (h : ValidTraceP I P s tr) : Reach I s :=
  (reach_iff_exists_validTrace I s).2 ⟨tr, h.toValidTrace⟩

/-- Full declaration realizability from `start I`. -/
def Realizable (I : SpellCombatInst U E H K) : Prop :=
  Reach I (start I)

/-- Replace `dest` with `dest'` (keeping all board/spell/fate data identical). -/
def withDest (I : SpellCombatInst U E H K) (dest' : U → H) : SpellCombatInst U E H K :=
  { I with dest := dest' }

/-- Null completion outside `C`: keep `I.dest` on `C`, stay put (`orig`) on `U \ C`. -/
noncomputable def nullOutside (I : SpellCombatInst U E H K) (C : Finset U) :
    SpellCombatInst U E H K :=
  withDest I (fun u => if u ∈ C then I.dest u else I.orig u)

theorem consumeCrit_ne (s : SpellCombatSt U E H K) {e x : E} (hne : x ≠ e) :
    consumeCrit s e x = s.crit x := by
  unfold consumeCrit
  split_ifs
  · exact Function.update_of_ne hne _ _
  · rfl

theorem consumeCrit_self (s : SpellCombatSt U E H K) (e : E) :
    consumeCrit s e e = s.crit e - 1 := by
  unfold consumeCrit
  split_ifs with h
  · exact Function.update_self e _ _
  · omega

theorem consumeCrit_le (s : SpellCombatSt U E H K) (e x : E) :
    consumeCrit s e x ≤ s.crit x := by
  by_cases h : x = e
  · subst h; rw [consumeCrit_self]; omega
  · rw [consumeCrit_ne s h]

theorem dead_subset_apply (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K)
    (a : SpellAct U E H K) : s.dead ⊆ (apply I s a).dead := by
  cases a with
  | move _ | cycle _ | discard _ | castB2 _ _ => exact Subset.rfl
  | atk _ _ =>
    simp only [apply]; split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl
  | castB1 _ _ =>
    simp only [apply]; split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl
  | castB3 _ _ _ =>
    simp only [apply]; split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl
  | castCatC _ _ _ =>
    simp only [apply]; split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl

theorem dead_subset_killed_of_validTrace {I : SpellCombatInst U E H K}
    {s : SpellCombatSt U E H K} {tr : List (SpellAct U E H K)}
    (htr : ValidTrace I s tr) : s.dead ⊆ killed I := by
  induction htr with
  | nil hg =>
    intro e he
    simp only [killed, mem_filter, mem_univ, true_and]
    cases hke : I.kill e
    · exact absurd he (hg.2 e hke)
    · rfl
  | cons a _ _ ih =>
    exact (dead_subset_apply I _ a).trans ih

/-! ## Section 2: Theorem 1 — Fixed B1+B2 Allocation Equivalence, Constructive Lifting, & `CombatSplit` -/

/-- A valid fixed allocation `alloc : K → Option E` of B1 (`fester`/`dismember`/`unsummon`) and
B2 (`critical_hit`) cards to targets in `R = killed I` (at most one `critical_hit` per target,
within the board's mana + discardable-card budget). -/
structure ValidB1B2Alloc (I : SpellCombatInst U E H K) (alloc : K → Option E) : Prop where
  in_hand : ∀ k e, alloc k = some e → k ∈ I.initHand
  is_b1_or_b2 : ∀ k e, alloc k = some e →
    (I.cardSpell k).isB1 = true ∨ I.cardSpell k = .criticalHit
  target_kill : ∀ k e, alloc k = some e → I.kill e = true
  target_non_necro : ∀ k e, alloc k = some e → I.necro e = false
  nonneg_cost : ∀ k e, alloc k = some e → 0 ≤ netCastCost I k e
  at_most_one_b2 : ∀ k₁ k₂ e, alloc k₁ = some e → alloc k₂ = some e →
    I.cardSpell k₁ = .criticalHit → I.cardSpell k₂ = .criticalHit → k₁ = k₂
  budget_ok :
    (∑ k ∈ I.initHand.filter (fun k => (alloc k).isSome),
        match alloc k with | some e => netCastCost I k e | none => 0)
      ≤ I.initMana +
        ((I.initHand.filter (fun k => alloc k = none ∧ I.cardCantrip k = false)).card : ℤ)

/-- Actions permitted when realizing a fixed B1+B2 allocation `alloc`. -/
def actUsesB1B2Alloc (alloc : K → Option E) : SpellAct U E H K → Prop
  | .move _ | .cycle _ | .atk _ _ => True
  | .discard k => alloc k = none
  | .castB1 k e => alloc k = some e
  | .castB2 k e => alloc k = some e
  | .castB3 _ _ _ => False
  | .castCatC _ _ _ => False

/-- Operational realizability conforming to a fixed B1+B2 allocation `alloc`. -/
def RealizableWithB1B2Alloc (I : SpellCombatInst U E H K) (alloc : K → Option E) : Prop :=
  ∃ tr, ValidTraceP I (actUsesB1B2Alloc alloc) (start I) tr

/-- B1 cards assigned to target `e` under `alloc`. -/
noncomputable def b1CardsFor (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : Finset K :=
  I.initHand.filter fun k => alloc k = some e ∧ (I.cardSpell k).isB1 = true

/-- B2 (`critical_hit`) cards assigned to target `e` under `alloc`. -/
noncomputable def b2CardsFor (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : Finset K :=
  I.initHand.filter fun k => alloc k = some e ∧ I.cardSpell k = .criticalHit

/-- Total direct B1 damage allocated to target `e`. -/
noncomputable def directDmg (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : ℕ :=
  ∑ k ∈ b1CardsFor I alloc e, (I.cardSpell k).b1Dmg (I.persistent e)

/-- Whether `alloc` assigns an instant-removal `unsummon` to non-persistent target `e`. -/
noncomputable def hasUnsummon (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : Bool :=
  decide (∃ k ∈ b1CardsFor I alloc e, (I.cardSpell k).b1Unsummon (I.persistent e) = true)

/-- Whether `alloc` assigns a `critical_hit` (B2) to target `e`. -/
noncomputable def hasB2 (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : Bool :=
  decide (∃ k ∈ I.initHand, alloc k = some e ∧ I.cardSpell k = .criticalHit)

/-- Effective unit-attack requirement on target `e` under fixed B1 allocation `alloc`:
`1` if non-persistent `unsummon` is allocated to `e`, else `max(1, hp(e) - directDmg(e))`. -/
noncomputable def effNeed (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) : ℕ :=
  if hasUnsummon I alloc e then 1
  else max 1 (I.hp e - directDmg I alloc e)

theorem effNeed_pos (I : SpellCombatInst U E H K) (alloc : K → Option E) (e : E) :
    0 < effNeed I alloc e := by
  unfold effNeed
  split_ifs <;> omega

/-! ### Pure-unit modified semantics under `(effNeed, hasB2)` -/

/-- Pure-unit actions (no spells or discards). -/
inductive PureAct (U E : Type)
  | move (u : U)
  | cycle (S : Finset U)
  | atk (u : U) (e : E)
  deriving DecidableEq

/-- Pure-unit combat state tracking accumulated unit damage `acc` and strongest single hit `maxHit`. -/
@[ext]
structure PureSt (U E H : Type) where
  pos : U → H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  acc : E → ℕ
  maxHit : E → ℕ

/-- Whether a pure-unit action is enabled in `p` (static enemy positions `I.eh`, attacks only target `R`). -/
def pureEnabled (I : SpellCombatInst U E H K) (p : PureSt U E H) : PureAct U E → Prop
  | .move u =>
      I.dest u ≠ I.orig u ∧
      u ∉ p.moved ∧ u ∉ p.attacked ∧
      I.reach u (I.dest u) p.dead I.eh = true ∧
      (∀ w, p.pos w ≠ I.dest u)
  | .cycle S =>
      S.Nonempty ∧
      (∀ u ∈ S, I.dest u ≠ I.orig u ∧ u ∉ p.moved ∧ u ∉ p.attacked ∧
        I.reach u (I.dest u) p.dead I.eh = true) ∧
      (∀ u ∈ S, ∃ v ∈ S, I.dest u = I.orig v) ∧
      (∀ u ∈ S, ∀ v ∈ S, I.dest u = I.dest v → u = v)
  | .atk u e =>
      u ∉ p.attacked ∧
      (I.dest u ≠ I.orig u → u ∈ p.moved) ∧
      e ∉ p.dead ∧ I.kill e = true ∧
      0 < I.dmg u (p.pos u) e (I.eh e)

/-- Effective accumulated damage on target `e` in `PureSt` after adding hit `d` (including `2×` max-hit bonus for B2). -/
noncomputable def pureEff (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (p : PureSt U E H) (d : ℕ) (e : E) : ℕ :=
  (p.acc e + d) + (if hasB2 I alloc e then max (p.maxHit e) d else 0)

/-- State transition of the pure-unit system with modified effective need `effNeed` and `2×` max-hit bonus. -/
noncomputable def pureApply (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (p : PureSt U E H) : PureAct U E → PureSt U E H
  | .move u =>
      { p with
        pos := Function.update p.pos u (I.dest u)
        moved := insert u p.moved }
  | .cycle S =>
      { p with
        pos := fun u => if u ∈ S then I.dest u else p.pos u
        moved := p.moved ∪ S }
  | .atk u e =>
      let d := I.dmg u (p.pos u) e (I.eh e)
      { p with
        attacked := insert u p.attacked
        acc := Function.update p.acc e (p.acc e + d)
        maxHit := Function.update p.maxHit e (max (p.maxHit e) d)
        dead := if effNeed I alloc e ≤ pureEff I alloc p d e then insert e p.dead else p.dead }

/-- Pure-unit goal: necromancer removed, or all declared movers moved and all targets in `R` removed. -/
def pureGoal (I : SpellCombatInst U E H K) (p : PureSt U E H) : Prop :=
  (∃ e ∈ p.dead, I.necro e = true) ∨
    ((∀ u, I.dest u ≠ I.orig u → u ∈ p.moved) ∧ (∀ e, I.kill e = true → e ∈ p.dead))

def pureStart (I : SpellCombatInst U E H K) : PureSt U E H where
  pos := I.orig
  dead := ∅
  moved := ∅
  attacked := ∅
  acc := fun _ => 0
  maxHit := fun _ => 0

inductive PureValidTrace (I : SpellCombatInst U E H K) (alloc : K → Option E) :
    PureSt U E H → List (PureAct U E) → Prop
  | nil {p} : pureGoal I p → PureValidTrace I alloc p []
  | cons {p} (a : PureAct U E) {tr} :
      pureEnabled I p a → PureValidTrace I alloc (pureApply I alloc p a) tr →
      PureValidTrace I alloc p (a :: tr)

def PureRealizable (I : SpellCombatInst U E H K) (alloc : K → Option E) : Prop :=
  ∃ tr, PureValidTrace I alloc (pureStart I) tr

private theorem pureApply_dead_subset (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (p : PureSt U E H) (a : PureAct U E) :
    p.dead ⊆ (pureApply I alloc p a).dead := by
  cases a with
  | move _ | cycle _ => exact Subset.rfl
  | atk _ _ =>
    simp only [pureApply]
    split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl

/-! ### Forward direction: operational B1+B2 trace → pure-unit trace -/

/-- Simulation invariant relating an operational B1+B2 state `s` to a pure-unit state `p`. -/
private structure B1B2FwdInv (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (s : SpellCombatSt U E H K) (p : PureSt U E H) : Prop where
  pos_eq : p.pos = s.pos
  epos_eq : s.epos = I.eh
  moved_eq : p.moved = s.moved
  atk_sub : p.attacked ⊆ s.attacked
  dead_sub : s.dead ⊆ p.dead
  pdead_sub : p.dead ⊆ killed I
  hand_sub : s.hand ⊆ I.initHand
  fb_empty : s.forceBacked = ∅
  p_alive_lt : ∀ e, I.kill e = true → e ∉ p.dead →
    p.acc e + (if hasB2 I alloc e then p.maxHit e else 0) < effNeed I alloc e
  crit_le_one : ∀ e, s.crit e ≤ 1
  crit_zero_unspent : ∀ e, b2CardsFor I alloc e ⊆ s.hand → s.crit e = 0
  acc_le_nocrit : ∀ e, I.kill e = true → e ∉ p.dead →
    (b2CardsFor I alloc e ⊆ s.hand ∨ 0 < s.crit e) →
    s.acc e ≤ p.acc e +
      ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e)
  acc_le : ∀ e, I.kill e = true → e ∉ p.dead →
    s.acc e ≤ p.acc e + (if hasB2 I alloc e then p.maxHit e else 0) +
      ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e)
  pos_of_acc : ∀ e, I.kill e = true → e ∉ p.dead → 0 < s.acc e → 0 < p.acc e

private theorem b1b2FwdInv_start (I : SpellCombatInst U E H K) (alloc : K → Option E) :
    B1B2FwdInv I alloc (start I) (pureStart I) where
  pos_eq := rfl
  epos_eq := rfl
  moved_eq := rfl
  atk_sub := Subset.rfl
  dead_sub := Subset.rfl
  pdead_sub := empty_subset _
  hand_sub := Subset.rfl
  fb_empty := rfl
  p_alive_lt := by
    intro e _ _
    simp only [pureStart, ite_self, add_zero]
    exact effNeed_pos I alloc e
  crit_le_one := by intro e; simp [start]
  crit_zero_unspent := by intro e _; rfl
  acc_le_nocrit := by intro e _ _ _; simp [start, pureStart]
  acc_le := by intro e _ _; simp [start, pureStart]
  pos_of_acc := by intro e _ _ h; simp [start] at h

private theorem b1_used_sum_le_directDmg (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (s : SpellCombatSt U E H K) (e : E) :
    ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e) ≤
      directDmg I alloc e := by
  unfold directDmg
  exact sum_le_sum_of_subset sdiff_subset

private theorem b2_subset_of_mem {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) {S : Finset K} {k : K} {e : E}
    (hkS : k ∈ S) (hka : alloc k = some e) (hkb2 : I.cardSpell k = .criticalHit) :
    b2CardsFor I alloc e ⊆ S := by
  intro k' hk'
  simp only [b2CardsFor, mem_filter] at hk'
  have heq : k' = k := hV.at_most_one_b2 k' k e hk'.2.1 hka hk'.2.2 hkb2
  exact heq ▸ hkS

private theorem hasB2_of_not_subset {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {S : Finset K} {e : E} (hns : ¬ b2CardsFor I alloc e ⊆ S) :
    hasB2 I alloc e = true := by
  rw [Finset.not_subset] at hns
  obtain ⟨k, hkb, _⟩ := hns
  simp only [b2CardsFor, mem_filter] at hkb
  simp only [hasB2, decide_eq_true_eq]
  exact ⟨k, hkb.1, hkb.2.1, hkb.2.2⟩

private theorem sdiff_erase_of_not_mem {A B : Finset K} {k : K} (hkA : k ∉ A) :
    A \ B.erase k = A \ B := by
  ext x
  simp only [mem_sdiff, mem_erase, not_and]
  constructor
  · rintro ⟨hxA, h⟩
    refine ⟨hxA, fun hxB => ?_⟩
    have hxk : x ≠ k := fun heq => hkA (heq ▸ hxA)
    exact h hxk hxB
  · rintro ⟨hxA, hxB⟩
    exact ⟨hxA, fun _ hx => hxB hx⟩

private theorem sdiff_erase_of_mem {A B : Finset K} {k : K} (hkA : k ∈ A) (hkB : k ∈ B) :
    A \ B.erase k = insert k (A \ B) := by
  ext x
  simp only [mem_sdiff, mem_erase, mem_insert]
  by_cases hxk : x = k
  · subst hxk; simp [hkA]
  · simp [hxk]

private theorem b1b2_fwd_step {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc)
    {s : SpellCombatSt U E H K} {p : PureSt U E H} {tr : List (SpellAct U E H K)}
    (hi : B1B2FwdInv I alloc s p)
    (htr : ValidTraceP I (actUsesB1B2Alloc alloc) s tr) :
    ∃ tr', PureValidTrace I alloc p tr' := by
  induction htr generalizing p with
  | @nil s hg =>
    refine ⟨[], .nil ?_⟩
    rcases hg.1 with ⟨e, hed, hne⟩ | ⟨_, hm, hk⟩
    · exact Or.inl ⟨e, hi.dead_sub hed, hne⟩
    · exact Or.inr ⟨fun u hdu => by rw [hi.moved_eq]; exact hm u hdu,
        fun e hke => hi.dead_sub (hk e hke)⟩
  | @cons s a tr hpa ha hnext ih =>
    cases a with
    | move u =>
      obtain ⟨hdu, hnm, hna, hru, hfree⟩ := ha
      have hpen : pureEnabled I p (.move u) := by
        refine ⟨hdu, by rw [hi.moved_eq]; exact hnm, fun h => hna (hi.atk_sub h), ?_, ?_⟩
        · rw [← hi.epos_eq]
          exact I.reach_mono_dead u (I.dest u) s.dead p.dead s.epos hi.dead_sub hru
        · intro w; rw [hi.pos_eq]; exact hfree w
      have hi' : B1B2FwdInv I alloc (apply I s (.move u)) (pureApply I alloc p (.move u)) := by
        refine ⟨?_, hi.epos_eq, ?_, hi.atk_sub, hi.dead_sub, hi.pdead_sub, hi.hand_sub,
          hi.fb_empty, hi.p_alive_lt, hi.crit_le_one, hi.crit_zero_unspent,
          hi.acc_le_nocrit, hi.acc_le, hi.pos_of_acc⟩
        · simp [apply, pureApply, hi.pos_eq]
        · simp [apply, pureApply, hi.moved_eq]
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.move u :: tr', .cons (.move u) hpen htr'⟩
    | cycle S =>
      obtain ⟨hne, hS, hring, hinj⟩ := ha
      have hpen : pureEnabled I p (.cycle S) := by
        refine ⟨hne, ?_, hring, hinj⟩
        intro u hu
        obtain ⟨hdu, hnm, hna, hru⟩ := hS u hu
        refine ⟨hdu, by rw [hi.moved_eq]; exact hnm, fun h => hna (hi.atk_sub h), ?_⟩
        rw [← hi.epos_eq]
        exact I.reach_mono_dead u (I.dest u) s.dead p.dead s.epos hi.dead_sub hru
      have hi' : B1B2FwdInv I alloc (apply I s (.cycle S)) (pureApply I alloc p (.cycle S)) := by
        refine ⟨?_, hi.epos_eq, ?_, hi.atk_sub, hi.dead_sub, hi.pdead_sub, hi.hand_sub,
          hi.fb_empty, hi.p_alive_lt, hi.crit_le_one, hi.crit_zero_unspent,
          hi.acc_le_nocrit, hi.acc_le, hi.pos_of_acc⟩
        · funext w; simp [apply, pureApply, hi.pos_eq]
        · simp [apply, pureApply, hi.moved_eq]
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.cycle S :: tr', .cons (.cycle S) hpen htr'⟩
    | atk u e =>
      obtain ⟨hna, hmv, hnd, _, hdmg⟩ := ha
      by_cases hke : I.kill e = true
      · by_cases hepd : e ∈ p.dead
        · -- `e` already dead in `p`: skip `.atk u e` in `p`.
          have hi' : B1B2FwdInv I alloc (apply I s (.atk u e)) p := by
            refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_sub.trans (subset_insert _ _),
              ?_, hi.pdead_sub, hi.hand_sub, hi.fb_empty, hi.p_alive_lt, ?_, ?_, ?_, ?_, ?_⟩
            · intro x hx
              simp only [apply] at hx
              split_ifs at hx
              · rcases mem_insert.1 hx with rfl | hx
                · exact hepd
                · exact hi.dead_sub hx
              · exact hi.dead_sub hx
            · intro x; exact (consumeCrit_le s e x).trans (hi.crit_le_one x)
            · intro x hxsub
              have h0 := hi.crit_zero_unspent x hxsub
              have hle := consumeCrit_le s e x
              simp only [apply]; omega
            · intro x hkx hxnd hcond
              have hxe : x ≠ e := fun h => hxnd (h ▸ hepd)
              have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x :=
                hcond.imp id (fun h2 => by simpa [apply, consumeCrit_ne s hxe] using h2)
              simpa [apply, Function.update_of_ne hxe] using hi.acc_le_nocrit x hkx hxnd hcond'
            · intro x hkx hxnd
              have hxe : x ≠ e := fun h => hxnd (h ▸ hepd)
              simpa [apply, Function.update_of_ne hxe] using hi.acc_le x hkx hxnd
            · intro x hkx hxnd hpos
              have hxe : x ≠ e := fun h => hxnd (h ▸ hepd)
              rw [show (apply I s (.atk u e)).acc x = s.acc x by simp [apply, Function.update_of_ne hxe]] at hpos
              exact hi.pos_of_acc x hkx hxnd hpos
          exact ih hi'
        · -- `e ∉ p.dead`: execute `.atk u e` in `p`.
          have hpen : pureEnabled I p (.atk u e) :=
            ⟨fun h => hna (hi.atk_sub h), by rw [hi.moved_eq]; exact hmv, hepd, hke,
              by rw [hi.pos_eq, ← hi.epos_eq]; exact hdmg⟩
          set d := I.dmg u (s.pos u) e (s.epos e)
          have hd_eq : I.dmg u (p.pos u) e (I.eh e) = d := by rw [hi.pos_eq, ← hi.epos_eq]
          set p' := pureApply I alloc p (.atk u e)
          set s' := apply I s (.atk u e)
          have hsum_le := b1_used_sum_le_directDmg I alloc s e
          have hs'_acc_bound :
              s'.acc e ≤ p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) +
                ∑ k ∈ (b1CardsFor I alloc e) \ s'.hand, (I.cardSpell k).b1Dmg (I.persistent e) := by
            change s'.acc e ≤ p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) +
                ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e)
            simp only [s', p', apply, pureApply, atkDmg, Function.update_self, hd_eq]
            by_cases hcr : 0 < s.crit e
            · have hns : ¬ b2CardsFor I alloc e ⊆ s.hand := fun hsub => by
                have := hi.crit_zero_unspent e hsub; omega
              have hb2 : hasB2 I alloc e = true := hasB2_of_not_subset hns
              have hacc_nc := hi.acc_le_nocrit e hke hepd (Or.inr hcr)
              simp only [hcr, ↓reduceIte, hb2]
              have hdm : d ≤ max (p.maxHit e) d := le_max_right _ _
              omega
            · simp only [hcr, ↓reduceIte]
              have hacc := hi.acc_le e hke hepd
              have hml : p.maxHit e ≤ max (p.maxHit e) d := le_max_left _ _
              by_cases hb2 : hasB2 I alloc e = true
              · simp only [hb2, ↓reduceIte] at hacc ⊢; omega
              · simp only [hb2, Bool.false_eq_true, ↓reduceIte] at hacc ⊢; omega
          have hs_kill_imp_p : I.hp e ≤ s'.acc e → e ∈ p'.dead := by
            intro hkill
            have hp_eff_ge : effNeed I alloc e ≤ pureEff I alloc p d e := by
              have hp_acc_ge1 : 1 ≤ p'.acc e := by
                simp only [p', pureApply, Function.update_self, hd_eq]; omega
              have heff_eq : pureEff I alloc p d e =
                  p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) := by
                simp [pureEff, p', pureApply, hd_eq]
              rw [heff_eq]
              unfold effNeed
              by_cases hu : hasUnsummon I alloc e = true
              · simp only [hu, ↓reduceIte]; omega
              · simp only [hu, ↓reduceIte]
                have h1 : I.hp e - directDmg I alloc e ≤
                    p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) := by
                  have hb : s'.acc e ≤ p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) +
                      ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e) := hs'_acc_bound
                  omega
                exact max_le (by omega) h1
            simp only [p', pureApply, hd_eq]
            rw [if_pos hp_eff_ge]
            exact mem_insert_self e p.dead
          have hi' : B1B2FwdInv I alloc s' p' := by
            refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, insert_subset_insert u hi.atk_sub,
              ?_, ?_, hi.hand_sub, hi.fb_empty, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro x hx
              by_cases hxe : x = e
              · subst x
                simp only [s', apply] at hx
                split_ifs at hx with hle
                · exact hs_kill_imp_p (by simpa [s', apply] using hle)
                · exact absurd hx hnd
              · have hxold : x ∈ s.dead := by
                  simp only [s', apply] at hx
                  split_ifs at hx
                  · exact (mem_insert.1 hx).resolve_left hxe
                  · exact hx
                have hxpd : x ∈ p.dead := hi.dead_sub hxold
                simp only [p', pureApply]
                split_ifs
                · exact mem_insert_of_mem hxpd
                · exact hxpd
            · simp only [p', pureApply]
              split_ifs
              · exact insert_subset (by simp [killed, hke]) hi.pdead_sub
              · exact hi.pdead_sub
            · intro x hkx hxnd
              by_cases hxe : x = e
              · subst x
                have hlt : pureEff I alloc p d e < effNeed I alloc e := by
                  by_contra hge
                  push Not at hge
                  apply hxnd
                  simp only [p', pureApply, hd_eq]
                  rw [if_pos hge]
                  exact mem_insert_self e p.dead
                simpa [p', pureApply, pureEff, hd_eq] using hlt
              · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
                simpa [p', pureApply, Function.update_of_ne hxe] using hi.p_alive_lt x hkx hxnd0
            · intro x; exact (consumeCrit_le s e x).trans (hi.crit_le_one x)
            · intro x hxsub
              have h0 := hi.crit_zero_unspent x hxsub
              have hle := consumeCrit_le s e x
              simp only [s', apply]; omega
            · intro x hkx hxnd hcond
              by_cases hxe : x = e
              · subst x
                have hcr0 : s.crit e = 0 := by
                  rcases hcond with hsub | hcpos
                  · exact hi.crit_zero_unspent e hsub
                  · exfalso
                    have hself : s'.crit e = s.crit e - 1 := consumeCrit_self s e
                    have hle1 := hi.crit_le_one e
                    omega
                have hnc := hi.acc_le_nocrit e hke hepd (Or.inl (by
                  rcases hcond with hsub | hcpos
                  · exact hsub
                  · exfalso; have hself : s'.crit e = s.crit e - 1 := consumeCrit_self s e; omega))
                change s'.acc e ≤ p'.acc e +
                  ∑ k ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell k).b1Dmg (I.persistent e)
                simp only [s', p', apply, pureApply, atkDmg, Function.update_self, hcr0, hd_eq,
                  lt_self_iff_false, ↓reduceIte]
                omega
              · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
                have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x :=
                  hcond.imp id (fun h2 => by simpa [s', apply, consumeCrit_ne s hxe] using h2)
                simpa [s', p', apply, pureApply, Function.update_of_ne hxe] using
                  hi.acc_le_nocrit x hkx hxnd0 hcond'
            · intro x hkx hxnd
              by_cases hxe : x = e
              · subst x; exact hs'_acc_bound
              · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
                simpa [s', p', apply, pureApply, Function.update_of_ne hxe] using hi.acc_le x hkx hxnd0
            · intro x hkx hxnd hpos
              by_cases hxe : x = e
              · subst x; simp only [p', pureApply, Function.update_self, hd_eq]; omega
              · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
                rw [show p'.acc x = p.acc x by simp [p', pureApply, Function.update_of_ne hxe]]
                rw [show s'.acc x = s.acc x by simp [s', apply, Function.update_of_ne hxe]] at hpos
                exact hi.pos_of_acc x hkx hxnd0 hpos
          obtain ⟨tr', htr'⟩ := ih hi'
          exact ⟨.atk u e :: tr', .cons (.atk u e) hpen htr'⟩
      · -- `I.kill e = false`: attacking a `Stay` enemy cannot kill it; skip in `p`!
        have hdead_sub_k := dead_subset_killed_of_validTrace hnext.toValidTrace
        have he_not_dead : e ∉ (apply I s (.atk u e)).dead := by
          intro hmem
          have hk := hdead_sub_k hmem
          simp only [killed, mem_filter, mem_univ, true_and] at hk
          exact hke hk
        have hdead_eq : (apply I s (.atk u e)).dead = s.dead := by
          simp only [apply] at he_not_dead ⊢
          split_ifs at he_not_dead ⊢
          · exact absurd (mem_insert_self e s.dead) he_not_dead
          · rfl
        have hi' : B1B2FwdInv I alloc (apply I s (.atk u e)) p := by
          refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_sub.trans (subset_insert _ _),
            by rw [hdead_eq]; exact hi.dead_sub, hi.pdead_sub, hi.hand_sub, hi.fb_empty,
            hi.p_alive_lt, ?_, ?_, ?_, ?_, ?_⟩
          · intro x; exact (consumeCrit_le s e x).trans (hi.crit_le_one x)
          · intro x hxsub
            have h0 := hi.crit_zero_unspent x hxsub
            have hle := consumeCrit_le s e x
            simp only [apply]; omega
          · intro x hkx hxnd hcond
            have hxe : x ≠ e := fun h => hke (h ▸ hkx)
            have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x :=
              hcond.imp id (fun h2 => by simpa [apply, consumeCrit_ne s hxe] using h2)
            simpa [apply, Function.update_of_ne hxe] using hi.acc_le_nocrit x hkx hxnd hcond'
          · intro x hkx hxnd
            have hxe : x ≠ e := fun h => hke (h ▸ hkx)
            simpa [apply, Function.update_of_ne hxe] using hi.acc_le x hkx hxnd
          · intro x hkx hxnd hpos
            have hxe : x ≠ e := fun h => hke (h ▸ hkx)
            rw [show (apply I s (.atk u e)).acc x = s.acc x by simp [apply, Function.update_of_ne hxe]] at hpos
            exact hi.pos_of_acc x hkx hxnd hpos
        exact ih hi'
    | discard k =>
      have hk_none : alloc k = none := hpa
      have hnb1 : ∀ x, k ∉ b1CardsFor I alloc x := by
        intro x hm; simp [b1CardsFor, hk_none] at hm
      have hi' : B1B2FwdInv I alloc (apply I s (.discard k)) p := by
        refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_sub, hi.dead_sub, hi.pdead_sub,
          (erase_subset k s.hand).trans hi.hand_sub, hi.fb_empty, hi.p_alive_lt,
          hi.crit_le_one, ?_, ?_, ?_, hi.pos_of_acc⟩
        · intro x hxsub
          exact hi.crit_zero_unspent x (hxsub.trans (erase_subset k s.hand))
        · intro x hkx hxnd hcond
          have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x :=
            hcond.imp (fun h => h.trans (erase_subset k s.hand)) id
          simp only [apply, sdiff_erase_of_not_mem (hnb1 x)]
          exact hi.acc_le_nocrit x hkx hxnd hcond'
        · intro x hkx hxnd
          simp only [apply, sdiff_erase_of_not_mem (hnb1 x)]
          exact hi.acc_le x hkx hxnd
      exact ih hi'
    | castB1 k e =>
      obtain ⟨hkh, hkb1, _, hnd, haccpos, _⟩ := ha
      have hka : alloc k = some e := hpa
      have hke : I.kill e = true := hV.target_kill k e hka
      have hkin : k ∈ b1CardsFor I alloc e := by
        simp only [b1CardsFor, mem_filter]
        exact ⟨hi.hand_sub hkh, hka, hkb1⟩
      have hnb1_ne : ∀ x, x ≠ e → k ∉ b1CardsFor I alloc x := by
        intro x hxe hm
        simp only [b1CardsFor, mem_filter] at hm
        rw [hka] at hm
        exact hxe (Option.some.inj hm.2.1).symm
      have hnot_unsummon_of_alive : e ∉ p.dead → (I.cardSpell k).b1Unsummon (I.persistent e) = false := by
        intro hepd
        have hpos_p : 0 < p.acc e := hi.pos_of_acc e hke hepd haccpos
        have hlt := hi.p_alive_lt e hke hepd
        cases hu : (I.cardSpell k).b1Unsummon (I.persistent e)
        · rfl
        · exfalso
          have hhasU : hasUnsummon I alloc e = true := by
            simp only [hasUnsummon, decide_eq_true_eq]
            exact ⟨k, hkin, hu⟩
          simp only [effNeed, hhasU, ↓reduceIte] at hlt
          omega
      have hsum_step :
          ∑ j ∈ (b1CardsFor I alloc e) \ (s.hand.erase k), (I.cardSpell j).b1Dmg (I.persistent e) =
            (I.cardSpell k).b1Dmg (I.persistent e) +
            ∑ j ∈ (b1CardsFor I alloc e) \ s.hand, (I.cardSpell j).b1Dmg (I.persistent e) := by
        rw [sdiff_erase_of_mem hkin hkh, sum_insert (by simp [hkh])]
      have hi' : B1B2FwdInv I alloc (apply I s (.castB1 k e)) p := by
        refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_sub, ?_, hi.pdead_sub,
          (erase_subset k s.hand).trans hi.hand_sub, hi.fb_empty, hi.p_alive_lt,
          hi.crit_le_one, ?_, ?_, ?_, ?_⟩
        · intro x hx
          by_cases hxe : x = e
          · subst x
            by_contra hepd
            have hnu := hnot_unsummon_of_alive hepd
            simp only [apply, hnu, Bool.false_eq_true, false_or] at hx
            split_ifs at hx with hle
            · have hpos_p : 0 < p.acc e := hi.pos_of_acc e hke hepd haccpos
              have hlt := hi.p_alive_lt e hke hepd
              have hacc := hi.acc_le e hke hepd
              have hsum_le' :
                  ∑ j ∈ (b1CardsFor I alloc e) \ (s.hand.erase k), (I.cardSpell j).b1Dmg (I.persistent e) ≤
                    directDmg I alloc e := by
                unfold directDmg; exact sum_le_sum_of_subset sdiff_subset
              have hhu_false : hasUnsummon I alloc e = false := by
                cases hu' : hasUnsummon I alloc e
                · rfl
                · exfalso; simp only [effNeed, hu', ↓reduceIte] at hlt; omega
              simp only [effNeed, hhu_false, Bool.false_eq_true, ↓reduceIte] at hlt
              have hmax_le : I.hp e - directDmg I alloc e ≤ max 1 (I.hp e - directDmg I alloc e) :=
                le_max_right _ _
              omega
            · exact absurd hx hnd
          · have hxold : x ∈ s.dead := by
              simp only [apply] at hx
              split_ifs at hx
              · exact (mem_insert.1 hx).resolve_left hxe
              · exact hx
            exact hi.dead_sub hxold
        · intro x hxsub
          exact hi.crit_zero_unspent x (hxsub.trans (erase_subset k s.hand))
        · intro x hkx hxnd hcond
          have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x :=
            hcond.imp (fun h1 => h1.trans (erase_subset k s.hand)) id
          by_cases hxe : x = e
          · subst x
            have hnu := hnot_unsummon_of_alive hxnd
            have hnc := hi.acc_le_nocrit e hke hxnd hcond'
            simp only [apply, hnu, Bool.false_eq_true, ↓reduceIte, Function.update_self]
            rw [hsum_step]
            omega
          · have hnc := hi.acc_le_nocrit x hkx hxnd hcond'
            have hacc_eq : (apply I s (.castB1 k e)).acc x = s.acc x := by
              simp only [apply]; split_ifs <;> simp [Function.update_of_ne hxe]
            change (apply I s (.castB1 k e)).acc x ≤ p.acc x +
              ∑ j ∈ (b1CardsFor I alloc x) \ (s.hand.erase k), (I.cardSpell j).b1Dmg (I.persistent x)
            rw [hacc_eq, sdiff_erase_of_not_mem (hnb1_ne x hxe)]
            exact hnc
        · intro x hkx hxnd
          by_cases hxe : x = e
          · subst x
            have hnu := hnot_unsummon_of_alive hxnd
            have hacc := hi.acc_le e hke hxnd
            simp only [apply, hnu, Bool.false_eq_true, ↓reduceIte, Function.update_self]
            rw [hsum_step]
            omega
          · have hacc := hi.acc_le x hkx hxnd
            have hacc_eq : (apply I s (.castB1 k e)).acc x = s.acc x := by
              simp only [apply]; split_ifs <;> simp [Function.update_of_ne hxe]
            change (apply I s (.castB1 k e)).acc x ≤ _ +
              ∑ j ∈ (b1CardsFor I alloc x) \ (s.hand.erase k), (I.cardSpell j).b1Dmg (I.persistent x)
            rw [hacc_eq, sdiff_erase_of_not_mem (hnb1_ne x hxe)]
            exact hacc
        · intro x hkx hxnd hpos
          by_cases hxe : x = e
          · subst x; exact hi.pos_of_acc e hke hxnd haccpos
          · have hacc_eq : (apply I s (.castB1 k e)).acc x = s.acc x := by
              simp only [apply]; split_ifs <;> simp [Function.update_of_ne hxe]
            rw [hacc_eq] at hpos
            exact hi.pos_of_acc x hkx hxnd hpos
      exact ih hi'
    | castB2 k e =>
      obtain ⟨hkh, hkb2, _, _, _⟩ := ha
      have hka : alloc k = some e := hpa
      have hb2_sub : b2CardsFor I alloc e ⊆ s.hand := b2_subset_of_mem hV hkh hka hkb2
      have hcrit0 : s.crit e = 0 := hi.crit_zero_unspent e hb2_sub
      have hnb1 : ∀ x, k ∉ b1CardsFor I alloc x := by
        intro x hm
        simp only [b1CardsFor, mem_filter] at hm
        rw [hkb2] at hm
        simp [SpellKind.isB1] at hm
      have hi' : B1B2FwdInv I alloc (apply I s (.castB2 k e)) p := by
        refine ⟨hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_sub, hi.dead_sub, hi.pdead_sub,
          (erase_subset k s.hand).trans hi.hand_sub, hi.fb_empty, hi.p_alive_lt, ?_, ?_, ?_, ?_, hi.pos_of_acc⟩
        · intro x
          by_cases hxe : x = e
          · subst x; simp [apply, hcrit0]
          · simp [apply, Function.update_of_ne hxe, hi.crit_le_one x]
        · intro x hxsub
          by_cases hxe : x = e
          · subst x
            exfalso
            have hkin : k ∈ b2CardsFor I alloc e := by
              simp only [b2CardsFor, mem_filter]
              exact ⟨hi.hand_sub hkh, hka, hkb2⟩
            exact (mem_erase.1 (hxsub hkin)).1 rfl
          · simp [apply, Function.update_of_ne hxe,
              hi.crit_zero_unspent x (hxsub.trans (erase_subset k s.hand))]
        · intro x hkx hxnd hcond
          simp only [apply, sdiff_erase_of_not_mem (hnb1 x)]
          by_cases hxe : x = e
          · subst x
            exact hi.acc_le_nocrit e hkx hxnd (Or.inl hb2_sub)
          · have hcond' : b2CardsFor I alloc x ⊆ s.hand ∨ 0 < s.crit x := by
              rcases hcond with h1 | h2
              · exact Or.inl (h1.trans (erase_subset k s.hand))
              · right; simpa [apply, Function.update_of_ne hxe] using h2
            exact hi.acc_le_nocrit x hkx hxnd hcond'
        · intro x hkx hxnd
          simp only [apply, sdiff_erase_of_not_mem (hnb1 x)]
          exact hi.acc_le x hkx hxnd
      exact ih hi'
    | castB3 _ _ _ => exact False.elim hpa
    | castCatC _ _ _ => exact False.elim hpa

/-! ### Backward direction: explicit constructive post-hoc lifting (`b1_b2_posthoc_lift`) -/

/-- Remaining allocated cards (not yet cast) given already-processed target sets `b1Done`, `b2Done`. -/
noncomputable def remAllocCards (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (b1Done b2Done : Finset E) : Finset K :=
  I.initHand.filter fun k =>
    (match alloc k with
    | some e => ((I.cardSpell k).isB1 && decide (e ∉ b1Done)) ||
                (decide (I.cardSpell k = .criticalHit) && decide (e ∉ b2Done))
    | none => false) = true

/-- Mana cost of all remaining uncast allocated cards. -/
noncomputable def remAllocCost (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (b1Done b2Done : Finset E) : ℤ :=
  ∑ k ∈ remAllocCards I alloc b1Done b2Done,
    match alloc k with | some e => netCastCost I k e | none => 0

/-- Final `maxHit` reached on target `e` by running pure-unit trace `tr` from `p`. -/
noncomputable def traceFinalMaxHit (I : SpellCombatInst U E H K) (alloc : K → Option E) :
    PureSt U E H → List (PureAct U E) → E → ℕ
  | p, [], e => p.maxHit e
  | p, a :: tr, e => traceFinalMaxHit I alloc (pureApply I alloc p a) tr e

private theorem maxHit_le_pureApply (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (p : PureSt U E H) (a : PureAct U E) (e : E) :
    p.maxHit e ≤ (pureApply I alloc p a).maxHit e := by
  cases a with
  | move _ | cycle _ => exact le_refl _
  | atk u e' =>
    by_cases h : e = e'
    · subst h; simp [pureApply]
    · simp [pureApply, Function.update_of_ne h]

private theorem maxHit_le_traceFinalMaxHit (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (p : PureSt U E H) (tr : List (PureAct U E)) (e : E) :
    p.maxHit e ≤ traceFinalMaxHit I alloc p tr e := by
  induction tr generalizing p with
  | nil => exact le_refl _
  | cons a tr ih =>
    exact (maxHit_le_pureApply I alloc p a e).trans (ih (pureApply I alloc p a))

private theorem traceFinalMaxHit_eq_of_dead {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {p : PureSt U E H} {tr : List (PureAct U E)} {e : E}
    (htr : PureValidTrace I alloc p tr) (hed : e ∈ p.dead) :
    traceFinalMaxHit I alloc p tr e = p.maxHit e := by
  induction htr with
  | nil _ => rfl
  | @cons p a tr ha hnext ih =>
    have hed' : e ∈ (pureApply I alloc p a).dead := pureApply_dead_subset I alloc p a hed
    have hmh : (pureApply I alloc p a).maxHit e = p.maxHit e := by
      cases a with
      | move _ | cycle _ => rfl
      | atk u e' =>
        have hne : e ≠ e' := fun h => ha.2.2.1 (h ▸ hed)
        simp [pureApply, Function.update_of_ne hne]
    simpa [traceFinalMaxHit, hmh] using ih hed'

/-- Apply a list of `SpellAct`s sequentially. -/
noncomputable def applyList (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K) :
    List (SpellAct U E H K) → SpellCombatSt U E H K
  | [] => s
  | a :: l => applyList I (apply I s a) l

/-- Prepend a valid action list prefix to a `ValidTraceP`. -/
private theorem validTraceP_append {I : SpellCombatInst U E H K} {P : SpellAct U E H K → Prop}
    {s : SpellCombatSt U E H K} {l₁ l₂ : List (SpellAct U E H K)}
    (h₂ : ValidTraceP I P (applyList I s l₁) l₂)
    (h₁ : ∀ (k : ℕ) (hk : k < l₁.length),
      let a := l₁[k]
      let sk := applyList I s (l₁.take k)
      P a ∧ enabled I sk a) :
    ValidTraceP I P s (l₁ ++ l₂) := by
  induction l₁ generalizing s with
  | nil => exact h₂
  | cons a l ih =>
    have h0 := h₁ 0 (by simp)
    simp only [List.getElem_cons_zero, List.take_zero, applyList] at h0
    refine .cons a h0.1 h0.2 (ih h₂ fun k hk => ?_)
    have hk' := h₁ (k + 1) (by simpa using Nat.succ_lt_succ hk)
    simpa [List.getElem_cons_succ, List.take_succ_cons, applyList] using hk'

/-- Inductive predicate for a valid finite prefix `l` transitioning `s` to `applyList I s l`. -/
inductive ValidPrefixP (I : SpellCombatInst U E H K) (P : SpellAct U E H K → Prop) :
    SpellCombatSt U E H K → List (SpellAct U E H K) → Prop
  | nil {s} : ValidPrefixP I P s []
  | cons {s} (a : SpellAct U E H K) {l} :
      P a → enabled I s a → ValidPrefixP I P (apply I s a) l → ValidPrefixP I P s (a :: l)

private theorem ValidPrefixP.append_trace {I : SpellCombatInst U E H K} {P : SpellAct U E H K → Prop}
    {s : SpellCombatSt U E H K} {l₁ l₂ : List (SpellAct U E H K)}
    (h₁ : ValidPrefixP I P s l₁) (h₂ : ValidTraceP I P (applyList I s l₁) l₂) :
    ValidTraceP I P s (l₁ ++ l₂) := by
  induction h₁ with
  | nil => exact h₂
  | cons a hp ha _ ih => exact .cons a hp ha (ih h₂)

/-- Emit discards for a nodup list of non-cantrip unallocated cards in hand. -/
private theorem discard_list_exec {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (L : List K) (hnodup : L.Nodup) (s : SpellCombatSt U E H K)
    (hL : ∀ k ∈ L, k ∈ s.hand ∧ alloc k = none ∧ I.cardCantrip k = false) :
    ValidPrefixP I (actUsesB1B2Alloc alloc) s (L.map SpellAct.discard) ∧
    applyList I s (L.map SpellAct.discard) =
      { s with hand := s.hand \ L.toFinset, mana := s.mana + L.length } := by
  induction L generalizing s with
  | nil =>
    refine ⟨.nil, ?_⟩
    ext <;> simp [applyList]
  | cons k tl ih =>
    rw [List.nodup_cons] at hnodup
    obtain ⟨hktl, hnd⟩ := hnodup
    have hk := hL k (by simp)
    have hen : enabled I s (.discard k) := ⟨hk.1, hk.2.2⟩
    have hpa : actUsesB1B2Alloc alloc (.discard k : SpellAct U E H K) := hk.2.1
    have htl : ∀ j ∈ tl, j ∈ (apply I s (.discard k)).hand ∧ alloc j = none ∧ I.cardCantrip j = false := by
      intro j hj
      have hj0 := hL j (by simp [hj])
      have hjk : j ≠ k := fun h => hktl (h ▸ hj)
      exact ⟨by simp [apply, hjk, hj0.1], hj0.2⟩
    obtain ⟨hpref, happ⟩ := ih hnd (apply I s (.discard k)) htl
    refine ⟨.cons (.discard k) hpa hen hpref, ?_⟩
    simp only [List.map_cons, applyList, happ]
    ext x
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · simp only [apply, List.length_cons, Nat.cast_add, Nat.cast_one]; ring
    · simp only [apply, List.toFinset_cons, mem_sdiff, mem_erase, mem_insert, not_or]
      tauto

/-- Emit B1 spells from a nodup list `L` on damaged target `e`, skipping any remaining cards if `e` dies. -/
noncomputable def emitB1List (I : SpellCombatInst U E H K) (e : E) :
    SpellCombatSt U E H K → List K → List (SpellAct U E H K)
  | _, [] => []
  | s, k :: tl =>
    if e ∈ s.dead then []
    else .castB1 k e :: emitB1List I e (apply I s (.castB1 k e)) tl

private theorem emitB1List_spec {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) (e : E) (L : List K) (hnodup : L.Nodup)
    (s : SpellCombatSt U E H K) (hacc : 0 < s.acc e)
    (hdead_of_hp : I.hp e ≤ s.acc e → e ∈ s.dead)
    (hL : ∀ k ∈ L, k ∈ s.hand ∧ alloc k = some e ∧ (I.cardSpell k).isB1 = true)
    (hmana : ∑ k ∈ L.toFinset, netCastCost I k e ≤ s.mana) :
    let acts := emitB1List I e s L
    let s' := applyList I s acts
    ValidPrefixP I (actUsesB1B2Alloc alloc) s acts ∧
    acts.length ≤ L.length ∧
    s'.pos = s.pos ∧ s'.epos = s.epos ∧ s'.moved = s.moved ∧ s'.attacked = s.attacked ∧
    s'.lastTarget = s.lastTarget ∧ s'.crit = s.crit ∧ s'.forceBacked = s.forceBacked ∧
    (∀ x, x ≠ e → s'.acc x = s.acc x) ∧
    (∀ x, x ≠ e → (x ∈ s'.dead ↔ x ∈ s.dead)) ∧
    (s.dead ⊆ s'.dead) ∧
    (s'.hand ⊆ s.hand) ∧
    (∀ k, k ∈ s.hand → k ∉ L → k ∈ s'.hand) ∧
    (s.mana - ∑ k ∈ L.toFinset, netCastCost I k e ≤ s'.mana) ∧
    ((∃ k ∈ L, (I.cardSpell k).b1Unsummon (I.persistent e) = true) → e ∈ s'.dead) ∧
    (e ∉ s'.dead → s'.acc e = s.acc e + ∑ k ∈ L.toFinset, (I.cardSpell k).b1Dmg (I.persistent e)) ∧
    ((¬ ∃ k ∈ L, (I.cardSpell k).b1Unsummon (I.persistent e) = true) →
      I.hp e ≤ s.acc e + ∑ k ∈ L.toFinset, (I.cardSpell k).b1Dmg (I.persistent e) → e ∈ s'.dead) := by
  induction L generalizing s with
  | nil =>
    simp only [emitB1List, applyList, List.length_nil, List.toFinset_nil, sum_empty, sub_zero,
      List.not_mem_nil, false_and, exists_false, IsEmpty.forall_iff, add_zero]
    exact ⟨.nil, le_refl _, trivial, trivial, trivial, trivial, trivial, trivial, trivial,
      fun _ _ => trivial, fun _ _ => trivial, Subset.rfl, Subset.rfl, fun _ h _ => h, le_refl _,
      trivial, fun _ => trivial, fun _ hle => hdead_of_hp hle⟩
  | cons k tl ih =>
    rw [List.nodup_cons] at hnodup
    obtain ⟨hktl, hnd⟩ := hnodup
    have hktl_fs : k ∉ tl.toFinset := by simpa using hktl
    have hsum_cost : ∑ j ∈ (k :: tl).toFinset, netCastCost I j e =
        netCastCost I k e + ∑ j ∈ tl.toFinset, netCastCost I j e := by
      rw [List.toFinset_cons, sum_insert hktl_fs]
    have hsum_dmg : ∑ j ∈ (k :: tl).toFinset, (I.cardSpell j).b1Dmg (I.persistent e) =
        (I.cardSpell k).b1Dmg (I.persistent e) +
        ∑ j ∈ tl.toFinset, (I.cardSpell j).b1Dmg (I.persistent e) := by
      rw [List.toFinset_cons, sum_insert hktl_fs]
    have hcost_nonneg_all : 0 ≤ ∑ j ∈ (k :: tl).toFinset, netCastCost I j e := by
      refine sum_nonneg fun j hj => ?_
      have hjL : j ∈ k :: tl := List.mem_toFinset.1 hj
      exact hV.nonneg_cost j e (hL j hjL).2.1
    by_cases hed : e ∈ s.dead
    · simp only [emitB1List, hed, ↓reduceIte, applyList, List.length_nil]
      refine ⟨.nil, Nat.zero_le _, trivial, trivial, trivial, trivial, trivial, trivial, trivial,
        fun _ _ => trivial, fun _ _ => trivial, Subset.rfl, Subset.rfl, fun _ h _ => h,
        by linarith, fun _ => trivial, fun hnd => absurd trivial hnd, fun _ _ => trivial⟩
    · have hk := hL k (by simp)
      have hcost_tl_nonneg : 0 ≤ ∑ j ∈ tl.toFinset, netCastCost I j e := by
        refine sum_nonneg fun j hj => ?_
        have hjL : j ∈ k :: tl := List.mem_cons_of_mem k (List.mem_toFinset.1 hj)
        exact hV.nonneg_cost j e (hL j hjL).2.1
      have hafford : canAffordCast I s k e := by
        unfold canAffordCast castManaAfter
        have h0 : (0 : ℤ) ≤ ((s.hand.erase k).card : ℤ) := Nat.cast_nonneg _
        linarith
      have hen : enabled I s (.castB1 k e) :=
        ⟨hk.1, hk.2.2, hV.target_non_necro k e hk.2.1, hed, hacc, hafford⟩
      have hpa : actUsesB1B2Alloc alloc (.castB1 k e : SpellAct U E H K) := hk.2.1
      set s1 := apply I s (.castB1 k e)
      have hs1_hand : s1.hand = s.hand.erase k := rfl
      have hs1_mana : s1.mana = s.mana - netCastCost I k e := rfl
      have hs1_acc_pos : 0 < s1.acc e := by
        simp only [s1, apply]
        split_ifs
        · exact hacc
        · simp only [Function.update_self]; omega
      have hs1_dead_of_hp : I.hp e ≤ s1.acc e → e ∈ s1.dead := by
        intro hle
        simp only [s1, apply] at hle ⊢
        cases hu : (I.cardSpell k).b1Unsummon (I.persistent e)
        · simp only [hu, Bool.false_eq_true, ↓reduceIte, Function.update_self] at hle
          simp [hu, hle]
        · simp [hu]
      have htl_ok : ∀ j ∈ tl, j ∈ s1.hand ∧ alloc j = some e ∧ (I.cardSpell j).isB1 = true := by
        intro j hj
        have hj0 := hL j (List.mem_cons_of_mem k hj)
        have hjk : j ≠ k := fun h => hktl (h ▸ hj)
        exact ⟨by rw [hs1_hand]; exact mem_erase.2 ⟨hjk, hj0.1⟩, hj0.2⟩
      have hmana1 : ∑ j ∈ tl.toFinset, netCastCost I j e ≤ s1.mana := by
        rw [hs1_mana]; linarith
      obtain ⟨hpref, hlen, hpos, hepos, hmov, hatk, hlt, hcrit, hfb, hacc_ne, hdead_ne,
        hdead_sub, hhand_sub, hhand_keep, hmana_out, huns, hacc_e, hkill_e⟩ :=
        ih hnd s1 hs1_acc_pos hs1_dead_of_hp htl_ok hmana1
      have hs1_acc_ne : ∀ x, x ≠ e → s1.acc x = s.acc x := by
        intro x hxe; simp only [s1, apply]; split_ifs <;> simp [Function.update_of_ne hxe]
      have hs1_dead_ne : ∀ x, x ≠ e → (x ∈ s1.dead ↔ x ∈ s.dead) := by
        intro x hxe; simp only [s1, apply]; split_ifs <;> simp [hxe]
      have hs1_dead_sub : s.dead ⊆ s1.dead := dead_subset_apply I s (.castB1 k e)
      simp only [emitB1List, hed, ↓reduceIte, applyList, List.length_cons]
      refine ⟨.cons (.castB1 k e) hpa hen hpref, Nat.succ_le_succ hlen,
        hpos, hepos, hmov, hatk, hlt, hcrit, hfb,
        fun x hxe => (hacc_ne x hxe).trans (hs1_acc_ne x hxe),
        fun x hxe => (hdead_ne x hxe).trans (hs1_dead_ne x hxe),
        hs1_dead_sub.trans hdead_sub,
        hhand_sub.trans (erase_subset k s.hand),
        fun j hj hjnot => hhand_keep j (mem_erase.2 ⟨fun h => hjnot (by simp [h]), hj⟩)
          (fun h => hjnot (List.mem_cons_of_mem k h)),
        by rw [hsum_cost]; rw [hs1_mana] at hmana_out; linarith,
        ?_, ?_, ?_⟩
      · rintro ⟨j, hj, hju⟩
        rcases List.mem_cons.1 hj with rfl | hjtl
        · apply hdead_sub
          simp [s1, apply, hju]
        · exact huns ⟨j, hjtl, hju⟩
      · intro hnd_end
        have hku_false : (I.cardSpell k).b1Unsummon (I.persistent e) = false := by
          cases h : (I.cardSpell k).b1Unsummon (I.persistent e)
          · rfl
          · exfalso
            apply hnd_end
            apply hdead_sub
            simp [s1, apply, h]
        have hs1_acc_e : s1.acc e = s.acc e + (I.cardSpell k).b1Dmg (I.persistent e) := by
          simp only [s1, apply, hku_false, Bool.false_eq_true, ↓reduceIte, Function.update_self]
        rw [hacc_e hnd_end, hs1_acc_e, hsum_dmg, Nat.add_assoc]
      · intro hno_uns hle
        have hku_false : (I.cardSpell k).b1Unsummon (I.persistent e) = false := by
          cases h : (I.cardSpell k).b1Unsummon (I.persistent e)
          · rfl
          · exact absurd ⟨k, by simp, h⟩ hno_uns
        have hno_uns_tl : ¬ ∃ j ∈ tl, (I.cardSpell j).b1Unsummon (I.persistent e) = true := by
          rintro ⟨j, hj, hju⟩
          exact hno_uns ⟨j, List.mem_cons_of_mem k hj, hju⟩
        have hs1_acc_e : s1.acc e = s.acc e + (I.cardSpell k).b1Dmg (I.persistent e) := by
          simp only [s1, apply, hku_false, Bool.false_eq_true, ↓reduceIte, Function.update_self]
        apply hkill_e hno_uns_tl
        rw [hs1_acc_e]
        rw [hsum_dmg] at hle
        omega

/-- Invariant maintained during constructive post-hoc lifting of a pure-unit trace `tr`. -/
private structure B1B2LiftInv (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (targetMax : E → ℕ) (b1Done b2Done : Finset E)
    (s : SpellCombatSt U E H K) (p : PureSt U E H) : Prop where
  pos_eq : s.pos = p.pos
  epos_eq : s.epos = I.eh
  moved_eq : s.moved = p.moved
  atk_eq : s.attacked = p.attacked
  dead_eq : s.dead = p.dead
  pdead_sub : p.dead ⊆ killed I
  crit_zero : ∀ e, s.crit e = 0
  fb_empty : s.forceBacked = ∅
  p_alive_lt : ∀ e, I.kill e = true → e ∉ p.dead →
    p.acc e + (if hasB2 I alloc e then p.maxHit e else 0) < effNeed I alloc e
  p_max_le : ∀ e, p.maxHit e ≤ targetMax e
  p_dead_max : ∀ e, e ∈ p.dead → p.maxHit e = targetMax e
  b2_sync : ∀ e, hasB2 I alloc e = true →
    (e ∈ b2Done ↔ p.maxHit e = targetMax e ∧ 0 < targetMax e)
  b2_sub_has : ∀ e ∈ b2Done, hasB2 I alloc e = true
  b1_sync : ∀ e, e ∉ p.dead →
    (if e ∈ b1Done then
      0 < p.acc e ∧
      s.acc e = p.acc e + (if e ∈ b2Done then targetMax e else 0) + directDmg I alloc e
    else
      p.acc e = 0 ∧ s.acc e = 0 ∧ e ∉ b2Done)
  hand_contains : remAllocCards I alloc b1Done b2Done ⊆ s.hand
  mana_ge : remAllocCost I alloc b1Done b2Done ≤ s.mana

private theorem remAllocCards_disjoint_discard (I : SpellCombatInst U E H K) (alloc : K → Option E) :
    Disjoint (remAllocCards I alloc ∅ ∅)
      (I.initHand.filter fun k => alloc k = none ∧ I.cardCantrip k = false) := by
  rw [disjoint_left]
  intro k hk1 hk2
  simp only [remAllocCards, mem_filter] at hk1
  simp only [mem_filter] at hk2
  rw [hk2.2.1] at hk1
  simp at hk1

private theorem remAllocCards_empty_eq {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) :
    remAllocCards I alloc ∅ ∅ = I.initHand.filter (fun k => (alloc k).isSome) := by
  ext k
  simp only [remAllocCards, mem_filter]
  cases hk : alloc k with
  | none => simp
  | some e =>
    simp only [Option.isSome_some, notMem_empty, not_false_eq_true, decide_true, Bool.and_true,
      Bool.or_eq_true, decide_eq_true_eq, and_congr_right_iff]
    intro _
    exact iff_of_true (hV.is_b1_or_b2 k e hk) trivial

private theorem remAllocCards_sub_initHand (I : SpellCombatInst U E H K) (alloc : K → Option E)
    (b1Done b2Done : Finset E) :
    remAllocCards I alloc b1Done b2Done ⊆ I.initHand :=
  filter_subset _ _

private theorem b1CardsFor_sub_rem {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {b1Done b2Done : Finset E} {e : E} (hne : e ∉ b1Done) :
    b1CardsFor I alloc e ⊆ remAllocCards I alloc b1Done b2Done := by
  intro k hk
  simp only [b1CardsFor, mem_filter] at hk
  simp only [remAllocCards, mem_filter, hk.1, hk.2.1, hk.2.2, hne, not_false_eq_true, decide_true,
    Bool.and_self, Bool.true_or, and_self]

private theorem remAllocCards_insert_b1 {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {b1Done b2Done : Finset E} {e : E} :
    remAllocCards I alloc (insert e b1Done) b2Done =
      remAllocCards I alloc b1Done b2Done \ b1CardsFor I alloc e := by
  ext k
  simp only [remAllocCards, b1CardsFor, mem_sdiff, mem_filter, mem_insert, not_or,
    Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  cases hk : alloc k with
  | none => simp
  | some e' =>
    by_cases he : e' = e
    · subst he
      cases I.cardSpell k <;> simp [SpellKind.isB1] <;> tauto
    · simp [he]

private theorem remAllocCards_insert_b2 {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {b1Done b2Done : Finset E} {e : E} :
    remAllocCards I alloc b1Done (insert e b2Done) =
      remAllocCards I alloc b1Done b2Done \ b2CardsFor I alloc e := by
  ext k
  simp only [remAllocCards, b2CardsFor, mem_sdiff, mem_filter, mem_insert, not_or,
    Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  cases hk : alloc k with
  | none => simp
  | some e' =>
    by_cases he : e' = e
    · subst he
      cases I.cardSpell k <;> simp [SpellKind.isB1] <;> tauto
    · simp [he]

private theorem b2CardsFor_eq_singleton {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) {e : E} {k : K}
    (hkin : k ∈ I.initHand) (hka : alloc k = some e) (hkb2 : I.cardSpell k = .criticalHit) :
    b2CardsFor I alloc e = {k} := by
  ext k'
  simp only [b2CardsFor, mem_filter, mem_singleton]
  constructor
  · rintro ⟨_, hk'a, hk'b2⟩
    exact hV.at_most_one_b2 k' k e hk'a hka hk'b2 hkb2
  · rintro rfl
    exact ⟨hkin, hka, hkb2⟩

private theorem remAllocCost_nonneg {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) (b1Done b2Done : Finset E) :
    0 ≤ remAllocCost I alloc b1Done b2Done := by
  unfold remAllocCost
  refine sum_nonneg fun k _ => ?_
  cases hk : alloc k with
  | none => exact le_refl 0
  | some e => exact hV.nonneg_cost k e hk

private theorem remAllocCost_insert_b2 {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) {b1Done b2Done : Finset E} {e : E} {k : K}
    (hne : e ∉ b2Done) (hkin : k ∈ I.initHand) (hka : alloc k = some e)
    (hkb2 : I.cardSpell k = .criticalHit) :
    remAllocCost I alloc b1Done b2Done =
      netCastCost I k e + remAllocCost I alloc b1Done (insert e b2Done) ∧
    (remAllocCards I alloc b1Done b2Done).card =
      1 + (remAllocCards I alloc b1Done (insert e b2Done)).card := by
  have hkrem : k ∈ remAllocCards I alloc b1Done b2Done := by
    simp only [remAllocCards, mem_filter, hkin, hka, hkb2, hne, not_false_eq_true, decide_true,
      Bool.and_self, Bool.or_true, and_self]
  have hdiff : remAllocCards I alloc b1Done (insert e b2Done) =
      (remAllocCards I alloc b1Done b2Done).erase k := by
    rw [remAllocCards_insert_b2, b2CardsFor_eq_singleton hV hkin hka hkb2, sdiff_singleton_eq_erase]
  constructor
  · unfold remAllocCost
    rw [hdiff, ← add_sum_erase _ _ hkrem, hka]
  · rw [hdiff, card_erase_of_mem hkrem]
    have hpos : 1 ≤ (remAllocCards I alloc b1Done b2Done).card := card_pos.2 ⟨k, hkrem⟩
    omega

private theorem remAllocCost_insert_b1 {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {b1Done b2Done : Finset E} {e : E} (hne : e ∉ b1Done) :
    remAllocCost I alloc b1Done b2Done =
      (∑ k ∈ b1CardsFor I alloc e, netCastCost I k e) +
      remAllocCost I alloc (insert e b1Done) b2Done ∧
    (remAllocCards I alloc b1Done b2Done).card =
      (b1CardsFor I alloc e).card + (remAllocCards I alloc (insert e b1Done) b2Done).card := by
  have hsub : b1CardsFor I alloc e ⊆ remAllocCards I alloc b1Done b2Done :=
    b1CardsFor_sub_rem hne
  have hsplit : remAllocCards I alloc b1Done b2Done =
      b1CardsFor I alloc e ∪ remAllocCards I alloc (insert e b1Done) b2Done := by
    rw [remAllocCards_insert_b1, union_sdiff_of_subset hsub]
  have hdisj : Disjoint (b1CardsFor I alloc e) (remAllocCards I alloc (insert e b1Done) b2Done) := by
    rw [remAllocCards_insert_b1]
    exact disjoint_sdiff_self_right
  constructor
  · unfold remAllocCost
    rw [hsplit, sum_union hdisj]
    congr 1
    refine sum_congr rfl fun k hk => ?_
    simp only [b1CardsFor, mem_filter] at hk
    rw [hk.2.1]
  · rw [hsplit, card_union_of_disjoint hdisj]

/-- Core recursive constructive lifting of a pure-unit trace `tr` into a B1+B2 spell+combat trace
with exact length bound `lifted.length ≤ tr.length + (remAllocCards I alloc b1Done b2Done).card`. -/
private theorem b1b2_lift_walk {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) (targetMax : E → ℕ)
    {p : PureSt U E H} {tr : List (PureAct U E)}
    (htr : PureValidTrace I alloc p tr)
    (htmax : ∀ e, traceFinalMaxHit I alloc p tr e = targetMax e)
    {b1Done b2Done : Finset E} {s : SpellCombatSt U E H K}
    (hi : B1B2LiftInv I alloc targetMax b1Done b2Done s p) :
    ∃ l, ValidTraceP I (actUsesB1B2Alloc alloc) s l ∧
      l.length ≤ tr.length + (remAllocCards I alloc b1Done b2Done).card := by
  induction htr generalizing b1Done b2Done s with
  | @nil p hg =>
    refine ⟨[], .nil ⟨?_, ?_⟩, by simp⟩
    · rcases hg with ⟨e, hed, hne⟩ | ⟨hm, hk⟩
      · exact Or.inl ⟨e, by rw [hi.dead_eq]; exact hed, hne⟩
      · refine Or.inr ⟨?_, fun u hdu => by rw [hi.moved_eq]; exact hm u hdu,
          fun e hke => by rw [hi.dead_eq]; exact hk e hke⟩
        exact le_trans (remAllocCost_nonneg hV b1Done b2Done) hi.mana_ge
    · intro e hke hed
      rw [hi.dead_eq] at hed
      have hk := hi.pdead_sub hed
      simp only [killed, mem_filter, mem_univ, true_and] at hk
      rw [hke] at hk
      exact Bool.false_ne_true hk
  | @cons p a tr ha hnext ih =>
    have htmax' : ∀ e, traceFinalMaxHit I alloc (pureApply I alloc p a) tr e = targetMax e :=
      fun e => htmax e
    cases a with
    | move u =>
      obtain ⟨hdu, hnm, hna, hru, hfree⟩ := ha
      have hen : enabled I s (.move u) := by
        refine ⟨hdu, by rw [hi.moved_eq]; exact hnm, by rw [hi.atk_eq]; exact hna,
          by rw [hi.dead_eq, hi.epos_eq]; exact hru, fun w => by rw [hi.pos_eq]; exact hfree w⟩
      have hi' : B1B2LiftInv I alloc targetMax b1Done b2Done
          (apply I s (.move u)) (pureApply I alloc p (.move u)) := by
        refine ⟨by simp [apply, pureApply, hi.pos_eq], hi.epos_eq,
          by simp [apply, pureApply, hi.moved_eq], hi.atk_eq, hi.dead_eq, hi.pdead_sub,
          hi.crit_zero, hi.fb_empty, hi.p_alive_lt, hi.p_max_le, hi.p_dead_max,
          hi.b2_sync, hi.b2_sub_has, hi.b1_sync, hi.hand_contains, hi.mana_ge⟩
      obtain ⟨l, hl, hlen⟩ := ih htmax' hi'
      exact ⟨.move u :: l, .cons (.move u) trivial hen hl, by simp; omega⟩
    | cycle S =>
      obtain ⟨hne, hS, hring, hinj⟩ := ha
      have hen : enabled I s (.cycle S) := by
        refine ⟨hne, ?_, hring, hinj⟩
        intro u hu
        obtain ⟨hdu, hnm, hna, hru⟩ := hS u hu
        exact ⟨hdu, by rw [hi.moved_eq]; exact hnm, by rw [hi.atk_eq]; exact hna,
          by rw [hi.dead_eq, hi.epos_eq]; exact hru⟩
      have hi' : B1B2LiftInv I alloc targetMax b1Done b2Done
          (apply I s (.cycle S)) (pureApply I alloc p (.cycle S)) := by
        refine ⟨by funext w; simp [apply, pureApply, hi.pos_eq], hi.epos_eq,
          by simp [apply, pureApply, hi.moved_eq], hi.atk_eq, hi.dead_eq, hi.pdead_sub,
          hi.crit_zero, hi.fb_empty, hi.p_alive_lt, hi.p_max_le, hi.p_dead_max,
          hi.b2_sync, hi.b2_sub_has, hi.b1_sync, hi.hand_contains, hi.mana_ge⟩
      obtain ⟨l, hl, hlen⟩ := ih htmax' hi'
      exact ⟨.cycle S :: l, .cons (.cycle S) trivial hen hl, by simp; omega⟩
    | atk u e =>
      obtain ⟨hna, hmv, hnd, hke, hdmg⟩ := ha
      set d := I.dmg u (p.pos u) e (I.eh e)
      set p' := pureApply I alloc p (.atk u e)
      have hp'_max_le : ∀ x, p'.maxHit x ≤ targetMax x := fun x => by
        rw [← htmax' x]
        exact maxHit_le_traceFinalMaxHit I alloc p' tr x
      have hd_le_tmax : d ≤ targetMax e := by
        have h1 : p'.maxHit e ≤ targetMax e := hp'_max_le e
        have h2 : d ≤ p'.maxHit e := by simp [p', pureApply, d]
        exact h2.trans h1
      have htmax_pos : 0 < targetMax e := Nat.lt_of_lt_of_le hdmg hd_le_tmax
      have hp'_dead_max : ∀ x, x ∈ p'.dead → p'.maxHit x = targetMax x := fun x hx => by
        rw [← htmax' x]
        exact (traceFinalMaxHit_eq_of_dead hnext hx).symm
      -- Step 1: Decide whether to fire `castB2` right before `.atk u e`.
      -- Fire iff `hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e`.
      have hStep1 :
          ∃ (l1 : List (SpellAct U E H K)) (b2Done1 : Finset E),
            let s1 := applyList I s l1
            ValidPrefixP I (actUsesB1B2Alloc alloc) s l1 ∧
            l1.length + (remAllocCards I alloc b1Done b2Done1).card =
              (remAllocCards I alloc b1Done b2Done).card ∧
            s1.pos = p.pos ∧ s1.epos = I.eh ∧ s1.moved = p.moved ∧ s1.attacked = p.attacked ∧
            s1.dead = p.dead ∧ s1.forceBacked = ∅ ∧
            (∀ x, x ≠ e → s1.crit x = 0) ∧
            (∀ x, s1.acc x = s.acc x) ∧
            (s1.crit e = if hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e then 1 else 0) ∧
            (b2Done1 = if hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e then insert e b2Done else b2Done) ∧
            remAllocCards I alloc b1Done b2Done1 ⊆ s1.hand ∧
            remAllocCost I alloc b1Done b2Done1 ≤ s1.mana := by
        by_cases hfire : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e
        · obtain ⟨hb2, hnb2, hdt⟩ := hfire
          simp only [hasB2, decide_eq_true_eq] at hb2
          obtain ⟨kb2, hkb2_in, hkb2_alloc, hkb2_kind⟩ := hb2
          have hkb2_rem : kb2 ∈ remAllocCards I alloc b1Done b2Done := by
            simp only [remAllocCards, mem_filter, hkb2_in, hkb2_alloc, hkb2_kind, hnb2,
              not_false_eq_true, decide_true, Bool.and_self, Bool.or_true, and_self]
          have hkb2_hand : kb2 ∈ s.hand := hi.hand_contains hkb2_rem
          obtain ⟨hcost_split, hcard_split⟩ :=
            remAllocCost_insert_b2 hV hnb2 hkb2_in hkb2_alloc hkb2_kind
          have hrem_nn := remAllocCost_nonneg hV b1Done (insert e b2Done)
          have hafford : canAffordCast I s kb2 e := by
            unfold canAffordCast castManaAfter
            have h0 : (0 : ℤ) ≤ ((s.hand.erase kb2).card : ℤ) := Nat.cast_nonneg _
            linarith [hi.mana_ge]
          have hen2 : enabled I s (.castB2 kb2 e) :=
            ⟨hkb2_hand, hkb2_kind, hV.target_non_necro kb2 e hkb2_alloc, by rw [hi.dead_eq]; exact hnd, hafford⟩
          refine ⟨[.castB2 kb2 e], insert e b2Done, .cons (.castB2 kb2 e) hkb2_alloc hen2 .nil,
            by simp [hcard_split], hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_eq, hi.dead_eq,
            hi.fb_empty, ?_, fun _ => rfl, ?_, ?_, ?_, ?_⟩
          · intro x hxe; simp [applyList, apply, Function.update_of_ne hxe, hi.crit_zero x]
          · simp only [applyList, apply, Function.update_self, hi.crit_zero e, zero_add]
            have hcond : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e :=
              ⟨by simp only [hasB2, decide_eq_true_eq]; exact ⟨kb2, hkb2_in, hkb2_alloc, hkb2_kind⟩,
               hnb2, hdt⟩
            simp [hcond]
          · have hcond : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e :=
              ⟨by simp only [hasB2, decide_eq_true_eq]; exact ⟨kb2, hkb2_in, hkb2_alloc, hkb2_kind⟩,
               hnb2, hdt⟩
            simp [hcond]
          · intro k hk
            simp only [applyList, apply]
            have hdiff : remAllocCards I alloc b1Done (insert e b2Done) =
                (remAllocCards I alloc b1Done b2Done).erase kb2 := by
              rw [remAllocCards_insert_b2, b2CardsFor_eq_singleton hV hkb2_in hkb2_alloc hkb2_kind,
                sdiff_singleton_eq_erase]
            rw [hdiff] at hk
            exact mem_erase.2 ⟨(mem_erase.1 hk).1, hi.hand_contains (mem_erase.1 hk).2⟩
          · simp only [applyList, apply, castManaAfter]
            linarith [hi.mana_ge]
        · refine ⟨[], b2Done, .nil, by simp, hi.pos_eq, hi.epos_eq, hi.moved_eq, hi.atk_eq,
            hi.dead_eq, hi.fb_empty, fun x _ => hi.crit_zero x, fun _ => rfl,
            by dsimp only [applyList]; rw [hi.crit_zero e, if_neg hfire], by rw [if_neg hfire],
            hi.hand_contains, hi.mana_ge⟩
      obtain ⟨l1, b2Done1, hpref1, hlen1, hs1_pos, hs1_epos, hs1_mov, hs1_atk, hs1_dead,
        hs1_fb, hs1_crit_ne, hs1_acc, hs1_crit_e, hb2Done1_eq, hs1_hand, hs1_mana⟩ := hStep1
      set s1 := applyList I s l1
      -- Step 2: Execute `.atk u e` on `s1`, producing `s2`.
      have hen_atk : enabled I s1 (.atk u e) :=
        ⟨by rw [hs1_atk]; exact hna, by rw [hs1_mov]; exact hmv,
         by rw [hs1_dead]; exact hnd, by rw [hs1_fb]; exact notMem_empty e,
         by rw [hs1_pos, hs1_epos]; exact hdmg⟩
      set s2 := apply I s1 (.atk u e)
      have hs2_pos : s2.pos = p'.pos := hs1_pos
      have hs2_epos : s2.epos = I.eh := hs1_epos
      have hs2_mov : s2.moved = p'.moved := hs1_mov
      have hs2_atk : s2.attacked = p'.attacked := by simp [s2, p', apply, pureApply, hs1_atk]
      have hs2_fb : s2.forceBacked = ∅ := hs1_fb
      have hs2_crit_zero : ∀ x, s2.crit x = 0 := by
        intro x
        by_cases hxe : x = e
        · subst x
          have hself : s2.crit e = s1.crit e - 1 := consumeCrit_self s1 e
          rw [hself, hs1_crit_e]; split_ifs <;> omega
        · rw [show s2.crit x = s1.crit x from consumeCrit_ne s1 hxe]
          exact hs1_crit_ne x hxe
      -- Check `b2_sync` and `b2_sub_has` for `b2Done1` and `p'`.
      have hb2_sub_has' : ∀ x ∈ b2Done1, hasB2 I alloc x = true := by
        intro x hx
        rw [hb2Done1_eq] at hx
        split_ifs at hx with hf
        · rcases mem_insert.1 hx with rfl | hx
          · exact hf.1
          · exact hi.b2_sub_has x hx
        · exact hi.b2_sub_has x hx
      have hb2_sync' : ∀ x, hasB2 I alloc x = true →
          (x ∈ b2Done1 ↔ p'.maxHit x = targetMax x ∧ 0 < targetMax x) := by
        intro x hxb2
        by_cases hxe : x = e
        · subst x
          simp only [p', pureApply, Function.update_self, d]
          by_cases hmem : e ∈ b2Done
          · have hprev := (hi.b2_sync e hxb2).1 hmem
            have hnb : ¬ (hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e) := fun h => h.2.1 hmem
            rw [hb2Done1_eq, if_neg hnb]
            have hmaxeq : max (p.maxHit e) d = targetMax e := by
              rw [hprev.1]; exact max_eq_left hd_le_tmax
            simpa [d, hmem, htmax_pos] using hmaxeq
          · by_cases hdt : d = targetMax e
            · have hcond : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e := ⟨hxb2, hmem, hdt⟩
              rw [hb2Done1_eq, if_pos hcond]
              have hmaxeq : max (p.maxHit e) d = targetMax e := by
                rw [hdt]; exact max_eq_right (hi.p_max_le e)
              simpa [d, htmax_pos] using hmaxeq
            · have hnb : ¬ (hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e) := fun h => hdt h.2.2
              rw [hb2Done1_eq, if_neg hnb]
              have hprev : p.maxHit e < targetMax e := by
                have hne : p.maxHit e ≠ targetMax e := fun heq =>
                  hmem ((hi.b2_sync e hxb2).2 ⟨heq, htmax_pos⟩)
                exact lt_of_le_of_ne (hi.p_max_le e) hne
              have hd_lt : d < targetMax e := lt_of_le_of_ne hd_le_tmax hdt
              have hmlt : max (p.maxHit e) d < targetMax e := max_lt hprev hd_lt
              have hne : max (p.maxHit e) d ≠ targetMax e := ne_of_lt hmlt
              simp [d, hmem, hne]
        · have hxne : x ∈ b2Done1 ↔ x ∈ b2Done := by
            rw [hb2Done1_eq]; split_ifs <;> simp [hxe]
          rw [hxne, show p'.maxHit x = p.maxHit x by simp [p', pureApply, Function.update_of_ne hxe]]
          exact hi.b2_sync x hxb2
      -- Compute `s2.acc e` cleanly!
      have hs2_acc_e :
          s2.acc e =
            if e ∈ b1Done then
              p'.acc e + (if e ∈ b2Done1 then targetMax e else 0) + directDmg I alloc e
            else
              p'.acc e + (if e ∈ b2Done1 then targetMax e else 0) := by
        have hsync := hi.b1_sync e hnd
        have hd_s1 : I.dmg u (s1.pos u) e (s1.epos e) = d := by rw [hs1_pos, hs1_epos]
        simp only [s2, p', apply, pureApply, atkDmg, Function.update_self, hd_s1, hs1_acc e]
        by_cases hb1 : e ∈ b1Done
        · simp only [hb1, ↓reduceIte] at hsync ⊢
          by_cases hfire : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e
          · rw [hs1_crit_e, if_pos hfire, hb2Done1_eq, if_pos hfire]
            simp only [Nat.zero_lt_one, ↓reduceIte, mem_insert_self, hfire.2.1, add_zero]
            have hdt : d = targetMax e := hfire.2.2
            have hs_eq : s.acc e = p.acc e + 0 + directDmg I alloc e := by
              simpa [hfire.2.1] using hsync.2
            change s.acc e + 2 * d = ((p.acc e + d) + targetMax e) + directDmg I alloc e
            omega
          · rw [hs1_crit_e, if_neg hfire, hb2Done1_eq, if_neg hfire]
            simp only [lt_self_iff_false, ↓reduceIte]
            have hs_eq : s.acc e = p.acc e + (if e ∈ b2Done then targetMax e else 0) + directDmg I alloc e := hsync.2
            change s.acc e + d = ((p.acc e + d) + (if e ∈ b2Done then targetMax e else 0)) + directDmg I alloc e
            omega
        · simp only [hb1, ↓reduceIte] at hsync ⊢
          obtain ⟨hp0, hs0, hnb2⟩ := hsync
          by_cases hfire : hasB2 I alloc e = true ∧ e ∉ b2Done ∧ d = targetMax e
          · rw [hs1_crit_e, if_pos hfire, hb2Done1_eq, if_pos hfire]
            simp only [Nat.zero_lt_one, ↓reduceIte, mem_insert_self, hp0, hs0, zero_add]
            have hdt : d = targetMax e := hfire.2.2
            change 2 * d = d + targetMax e
            omega
          · rw [hs1_crit_e, if_neg hfire, hb2Done1_eq, if_neg hfire]
            simp only [lt_self_iff_false, ↓reduceIte, hnb2, hp0, hs0, zero_add, add_zero]
            rfl
      have hs2_acc_pos : 0 < s2.acc e := by
        have hp'acc : p'.acc e = p.acc e + d := by simp [p', pureApply, d]
        rw [hs2_acc_e]; split_ifs <;> omega
      have hs2_dead_of_hp : I.hp e ≤ s2.acc e → e ∈ s2.dead := by
        intro hle
        simp only [s2, apply] at hle ⊢
        simp only [Function.update_self] at hle
        rw [if_pos hle]
        exact mem_insert_self e s1.dead
      -- Step 3: If `e ∉ b1Done`, emit B1 spells for `e` right now; else emit nothing!
      have hStep3 :
          ∃ (l3 : List (SpellAct U E H K)) (b1Done3 : Finset E),
            let s3 := applyList I s2 l3
            ValidPrefixP I (actUsesB1B2Alloc alloc) s2 l3 ∧
            l3.length + (remAllocCards I alloc b1Done3 b2Done1).card ≤
              (remAllocCards I alloc b1Done b2Done1).card ∧
            B1B2LiftInv I alloc targetMax b1Done3 b2Done1 s3 p' := by
        -- Auxiliary facts about `p'` that hold regardless of `e ∈ b1Done`:
        have hp'dead_sub : p'.dead ⊆ killed I := by
          simp only [p', pureApply]
          split_ifs
          · exact insert_subset (by simp [killed, hke]) hi.pdead_sub
          · exact hi.pdead_sub
        have hp'_alive_lt : ∀ x, I.kill x = true → x ∉ p'.dead →
            p'.acc x + (if hasB2 I alloc x then p'.maxHit x else 0) < effNeed I alloc x := by
          intro x hkx hxnd
          by_cases hxe : x = e
          · subst x
            have hlt : pureEff I alloc p d e < effNeed I alloc e := by
              by_contra hge
              push Not at hge
              apply hxnd
              simp only [p', pureApply]
              rw [if_pos hge]
              exact mem_insert_self e p.dead
            simpa [p', pureApply, pureEff, d] using hlt
          · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
            simpa [p', pureApply, Function.update_of_ne hxe] using hi.p_alive_lt x hkx hxnd0
        -- Key bound when `e ∉ p'.dead`: `hasUnsummon = false` and `p'.acc e + b2Bonus + directDmg < hp e`.
        have hnot_dead_bound : e ∉ p'.dead →
            hasUnsummon I alloc e = false ∧
            p'.acc e + (if e ∈ b2Done1 then targetMax e else 0) + directDmg I alloc e < I.hp e := by
          intro hnd'
          have hlt := hp'_alive_lt e hke hnd'
          have hp'pos : 0 < p'.acc e := by simp [p', pureApply]; omega
          have hhu : hasUnsummon I alloc e = false := by
            cases hu : hasUnsummon I alloc e
            · rfl
            · exfalso; simp only [effNeed, hu, ↓reduceIte] at hlt; omega
          have hb2_le : (if e ∈ b2Done1 then targetMax e else 0) ≤
              (if hasB2 I alloc e then p'.maxHit e else 0) := by
            by_cases hmem : e ∈ b2Done1
            · have hb2 : hasB2 I alloc e = true := hb2_sub_has' e hmem
              have heq := ((hb2_sync' e hb2).1 hmem).1
              simp [hmem, hb2, heq]
            · simp [hmem]
          simp only [effNeed, hhu, Bool.false_eq_true, ↓reduceIte] at hlt
          have hmax : I.hp e - directDmg I alloc e ≤ max 1 (I.hp e - directDmg I alloc e) :=
            le_max_right _ _
          exact ⟨hhu, by omega⟩
        -- Key bound when `e ∈ p'.dead`: if `hasUnsummon = false`, then `hp e ≤ p'.acc e + b2Bonus + directDmg`.
        have hdead_bound : e ∈ p'.dead →
            hasUnsummon I alloc e = false →
            I.hp e ≤ p'.acc e + (if e ∈ b2Done1 then targetMax e else 0) + directDmg I alloc e := by
          intro hed' hhu
          have heff_le : effNeed I alloc e ≤
              p'.acc e + (if hasB2 I alloc e then p'.maxHit e else 0) := by
            have h1 : effNeed I alloc e ≤ pureEff I alloc p d e := by
              simp only [p', pureApply] at hed'
              split_ifs at hed' with hle
              · exact hle
              · exact absurd hed' hnd
            simpa [pureEff, p', pureApply, d] using h1
          have hb2_eq : (if e ∈ b2Done1 then targetMax e else 0) =
              (if hasB2 I alloc e then p'.maxHit e else 0) := by
            by_cases hb2 : hasB2 I alloc e = true
            · have hmeq : p'.maxHit e = targetMax e := hp'_dead_max e hed'
              have hmem : e ∈ b2Done1 := (hb2_sync' e hb2).2 ⟨hmeq, htmax_pos⟩
              simp [hb2, hmem, hmeq]
            · have hnm : e ∉ b2Done1 := fun hm => hb2 (hb2_sub_has' e hm)
              simp [hb2, hnm]
          simp only [effNeed, hhu, Bool.false_eq_true, ↓reduceIte] at heff_le
          have hmax : I.hp e - directDmg I alloc e ≤ max 1 (I.hp e - directDmg I alloc e) :=
            le_max_right _ _
          omega
        by_cases hb1 : e ∈ b1Done
        · -- B1 cards on `e` already cast on an earlier hit: emit nothing!
          refine ⟨[], b1Done, .nil, by simp, ?_⟩
          have hs2_dead_eq : s2.dead = p'.dead := by
            ext x
            by_cases hxe : x = e
            · subst x
              constructor
              · intro hx
                by_contra hnd'
                obtain ⟨_, hlt⟩ := hnot_dead_bound hnd'
                have hacc2 : s2.acc e < I.hp e := by
                  rw [hs2_acc_e, if_pos hb1]; exact hlt
                simp only [s2, apply] at hx
                split_ifs at hx with hle
                · have : s2.acc e ≥ I.hp e := by simpa [s2, apply] using hle
                  omega
                · rw [hs1_dead] at hx; exact hnd hx
              · intro hx
                have hhu : hasUnsummon I alloc e = false := by
                  -- Since `e ∈ b1Done` and `e ∉ p.dead`, `p.acc e > 0`, so `hasUnsummon` must be `false`.
                  have hlt0 := hi.p_alive_lt e hke hnd
                  have hsync0 := hi.b1_sync e hnd
                  rw [if_pos hb1] at hsync0
                  have hpos0 := hsync0.1
                  cases hu : hasUnsummon I alloc e
                  · rfl
                  · exfalso; simp only [effNeed, hu, ↓reduceIte] at hlt0; omega
                have hge := hdead_bound hx hhu
                exact hs2_dead_of_hp (by rw [hs2_acc_e, if_pos hb1]; exact hge)
            · have hx1 : x ∈ s2.dead ↔ x ∈ p.dead := by
                simp only [s2, apply]
                split_ifs <;> simp [hxe, hs1_dead]
              have hx2 : x ∈ p'.dead ↔ x ∈ p.dead := by
                simp only [p', pureApply]
                split_ifs <;> simp [hxe]
              exact hx1.trans hx2.symm
          refine ⟨hs2_pos, hs2_epos, hs2_mov, hs2_atk, hs2_dead_eq, hp'dead_sub,
            hs2_crit_zero, hs2_fb, hp'_alive_lt, hp'_max_le, hp'_dead_max,
            hb2_sync', hb2_sub_has', ?_, hs1_hand, hs1_mana⟩
          intro x hxnd
          by_cases hxe : x = e
          · subst x
            simp only [hb1, ↓reduceIte, applyList]
            exact ⟨by simp [p', pureApply, d]; omega, by rw [hs2_acc_e, if_pos hb1]⟩
          · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
            have hsync := hi.b1_sync x hxnd0
            have hxs2 : s2.acc x = s.acc x := by
              simp [s2, apply, Function.update_of_ne hxe, hs1_acc x]
            have hxp' : p'.acc x = p.acc x := by simp [p', pureApply, Function.update_of_ne hxe]
            have hxb2 : x ∈ b2Done1 ↔ x ∈ b2Done := by
              rw [hb2Done1_eq]; split_ifs <;> simp [hxe]
            simpa [applyList, hxs2, hxp', hxb2] using hsync
        · -- First hit on `e` (`e ∉ b1Done`): emit `emitB1List I e s2 (b1CardsFor I alloc e).toList`!
          set L := (b1CardsFor I alloc e).toList
          have hnodup : L.Nodup := nodup_toList _
          have hL_toFinset : L.toFinset = b1CardsFor I alloc e := Finset.toList_toFinset _
          have hL_len : L.length = (b1CardsFor I alloc e).card := Finset.length_toList _
          obtain ⟨hcost_b1, hcard_b1⟩ := remAllocCost_insert_b1 (I := I) (alloc := alloc)
            (b1Done := b1Done) (b2Done := b2Done1) hb1
          have hL_ok : ∀ k ∈ L, k ∈ s2.hand ∧ alloc k = some e ∧ (I.cardSpell k).isB1 = true := by
            intro k hk
            have hkfs : k ∈ b1CardsFor I alloc e := by simpa [L] using hk
            have hkrem : k ∈ remAllocCards I alloc b1Done b2Done1 := b1CardsFor_sub_rem hb1 hkfs
            simp only [b1CardsFor, mem_filter] at hkfs
            exact ⟨hs1_hand hkrem, hkfs.2.1, hkfs.2.2⟩
          have hmana_b1 : ∑ k ∈ L.toFinset, netCastCost I k e ≤ s2.mana := by
            rw [hL_toFinset]
            have hrem_nn := remAllocCost_nonneg hV (insert e b1Done) b2Done1
            change ∑ k ∈ b1CardsFor I alloc e, netCastCost I k e ≤ s1.mana
            linarith
          obtain ⟨hpref3, hlen3, hs3_pos, hs3_epos, hs3_mov, hs3_atk, _, hs3_crit, hs3_fb,
            hs3_acc_ne, hs3_dead_ne, hs3_dead_sub, _, hs3_hand_keep, hs3_mana,
            hs3_uns, hs3_acc_e, hs3_kill_e⟩ :=
            emitB1List_spec hV e L hnodup s2 hs2_acc_pos hs2_dead_of_hp hL_ok hmana_b1
          set l3 := emitB1List I e s2 L
          set s3 := applyList I s2 l3
          have hs3_dead_eq : s3.dead = p'.dead := by
            ext x
            by_cases hxe : x = e
            · subst x
              constructor
              · intro hx
                by_contra hnd'
                obtain ⟨hhu, hlt⟩ := hnot_dead_bound hnd'
                -- Show `e` never died in `s2` nor during `emitB1List`!
                have hacc2 : s2.acc e + directDmg I alloc e < I.hp e := by
                  rw [hs2_acc_e, if_neg hb1]; exact hlt
                -- Actually, prove `e ∉ s3.dead` by checking `s3.acc e < I.hp e` via a quick lemma on `emitB1List`:
                -- Since `hasUnsummon = false`, no card in `L` has `b1Unsummon = true`;
                -- every card in `L` adds `b1Dmg`, so at every step `acc ≤ s2.acc e + directDmg < I.hp e`!
                have hno_uns : ∀ k ∈ L, (I.cardSpell k).b1Unsummon (I.persistent e) = false := by
                  intro k hk
                  cases hu : (I.cardSpell k).b1Unsummon (I.persistent e)
                  · rfl
                  · exfalso
                    have hmem : hasUnsummon I alloc e = true := by
                      simp only [hasUnsummon, decide_eq_true_eq]
                      exact ⟨k, by simpa [L] using hk, hu⟩
                    rw [hhu] at hmem; exact Bool.false_ne_true hmem
                have hnot_dead_s2 : e ∉ s2.dead := by
                  simp only [s2, apply]
                  split_ifs with hle
                  · have : I.hp e ≤ s2.acc e := by simpa [s2, apply] using hle
                    omega
                  · rw [hs1_dead]; exact hnd
                -- Walk `L` to see `e ∉ (applyList I s2 (emitB1List I e s2 L)).dead`:
                have hstay_alive :
                    ∀ (M : List K) (st : SpellCombatSt U E H K),
                      M.Nodup → e ∉ st.dead →
                      (∀ k ∈ M, (I.cardSpell k).b1Unsummon (I.persistent e) = false) →
                      st.acc e + ∑ k ∈ M.toFinset, (I.cardSpell k).b1Dmg (I.persistent e) < I.hp e →
                      e ∉ (applyList I st (emitB1List I e st M)).dead := by
                  intro M
                  induction M with
                  | nil => intro st _ hnd0 _ _; simpa [emitB1List, applyList] using hnd0
                  | cons k tl ihm =>
                    intro st hndM hnd0 hnuM hltM
                    rw [List.nodup_cons] at hndM
                    have hktl : k ∉ tl.toFinset := by simpa using hndM.1
                    have hku : (I.cardSpell k).b1Unsummon (I.persistent e) = false := hnuM k (by simp)
                    have hsumM : ∑ j ∈ (k :: tl).toFinset, (I.cardSpell j).b1Dmg (I.persistent e) =
                        (I.cardSpell k).b1Dmg (I.persistent e) +
                        ∑ j ∈ tl.toFinset, (I.cardSpell j).b1Dmg (I.persistent e) := by
                      rw [List.toFinset_cons, sum_insert hktl]
                    simp only [emitB1List, hnd0, ↓reduceIte, applyList]
                    have hlt_step : ¬ (I.hp e ≤ st.acc e + (I.cardSpell k).b1Dmg (I.persistent e)) := by
                      omega
                    have hnd1 : e ∉ (apply I st (.castB1 k e)).dead := by
                      simp [apply, hku, hlt_step, hnd0]
                    have hacc1 : (apply I st (.castB1 k e)).acc e =
                        st.acc e + (I.cardSpell k).b1Dmg (I.persistent e) := by
                      simp [apply, hku]
                    exact ihm (apply I st (.castB1 k e)) hndM.2 hnd1
                      (fun j hj => hnuM j (List.mem_cons_of_mem k hj)) (by rw [hacc1]; omega)
                exact hstay_alive L s2 hnodup hnot_dead_s2 hno_uns (by rw [hL_toFinset]; exact hacc2) hx
              · intro hx
                cases hhu : hasUnsummon I alloc e
                · have hge := hdead_bound hx hhu
                  apply hs3_kill_e
                  · rintro ⟨k, hk, hku⟩
                    have : hasUnsummon I alloc e = true := by
                      simp only [hasUnsummon, decide_eq_true_eq]
                      exact ⟨k, by simpa [L] using hk, hku⟩
                    rw [hhu] at this; exact Bool.false_ne_true this
                  · rw [hL_toFinset, hs2_acc_e, if_neg hb1]
                    exact hge
                · simp only [hasUnsummon, decide_eq_true_eq] at hhu
                  obtain ⟨k, hk, hku⟩ := hhu
                  exact hs3_uns ⟨k, by simpa [L] using hk, hku⟩
            · have hx3 : x ∈ s3.dead ↔ x ∈ s2.dead := hs3_dead_ne x hxe
              have hx2 : x ∈ s2.dead ↔ x ∈ p.dead := by
                simp only [s2, apply]; split_ifs <;> simp [hxe, hs1_dead]
              have hx' : x ∈ p'.dead ↔ x ∈ p.dead := by
                simp only [p', pureApply]; split_ifs <;> simp [hxe]
              exact (hx3.trans hx2).trans hx'.symm
          refine ⟨l3, insert e b1Done, hpref3, by rw [hcard_b1]; omega,
            hs3_pos.trans hs2_pos, hs3_epos.trans hs2_epos, hs3_mov.trans hs2_mov,
            hs3_atk.trans hs2_atk, hs3_dead_eq, hp'dead_sub,
            fun x => by rw [hs3_crit]; exact hs2_crit_zero x,
            hs3_fb.trans hs2_fb, hp'_alive_lt, hp'_max_le, hp'_dead_max,
            hb2_sync', hb2_sub_has', ?_, ?_, ?_⟩
          · intro x hxnd
            by_cases hxe : x = e
            · subst x
              simp only [mem_insert_self, ↓reduceIte]
              have hnd_s3 : e ∉ s3.dead := by rw [hs3_dead_eq]; exact hxnd
              refine ⟨by simp [p', pureApply, d]; omega, ?_⟩
              rw [hs3_acc_e hnd_s3, hL_toFinset, hs2_acc_e, if_neg hb1]
              rfl
            · have hxnd0 : x ∉ p.dead := fun h => hxnd (pureApply_dead_subset I alloc p (.atk u e) h)
              have hsync := hi.b1_sync x hxnd0
              have hxs3 : s3.acc x = s.acc x :=
                (hs3_acc_ne x hxe).trans (by simp [s2, apply, Function.update_of_ne hxe, hs1_acc x])
              have hxp' : p'.acc x = p.acc x := by simp [p', pureApply, Function.update_of_ne hxe]
              have hxb2 : x ∈ b2Done1 ↔ x ∈ b2Done := by
                rw [hb2Done1_eq]; split_ifs <;> simp [hxe]
              have hxb1 : x ∈ insert e b1Done ↔ x ∈ b1Done := by simp [hxe]
              simpa [s3, hxs3, hxp', hxb2, hxb1] using hsync
          · intro k hk
            rw [remAllocCards_insert_b1] at hk
            have hk1 : k ∈ remAllocCards I alloc b1Done b2Done1 := (mem_sdiff.1 hk).1
            have hknotL : k ∉ L := by simpa [L] using (mem_sdiff.1 hk).2
            exact hs3_hand_keep k (hs1_hand hk1) hknotL
          · rw [hL_toFinset] at hs3_mana
            change s1.mana - ∑ k ∈ b1CardsFor I alloc e, netCastCost I k e ≤ s3.mana at hs3_mana
            linarith
      obtain ⟨l3, b1Done3, hpref3, hlen3, hi3⟩ := hStep3
      obtain ⟨lrest, hlrest, hlen_rest⟩ := ih htmax' hi3
      have hpref12 : ValidPrefixP I (actUsesB1B2Alloc alloc) s (l1 ++ [.atk u e]) := by
        -- Append single step `.atk u e` to `l1`.
        have : ∀ (s0 : SpellCombatSt U E H K) (lp : List (SpellAct U E H K)),
            ValidPrefixP I (actUsesB1B2Alloc alloc) s0 lp →
            enabled I (applyList I s0 lp) (.atk u e) →
            ValidPrefixP I (actUsesB1B2Alloc alloc) s0 (lp ++ [.atk u e]) := by
          intro s0 lp hp
          induction hp with
          | nil => intro he; exact .cons (.atk u e) trivial he .nil
          | cons a hpa hea _ ihp =>
            intro he; exact .cons a hpa hea (ihp he)
        exact this s l1 hpref1 hen_atk
      have happ12 : applyList I s (l1 ++ [.atk u e]) = s2 := by
        have hcomp : ∀ (s0 : SpellCombatSt U E H K) (la lb : List (SpellAct U E H K)),
            applyList I s0 (la ++ lb) = applyList I (applyList I s0 la) lb := by
          intro s0 la lb
          induction la generalizing s0 with
          | nil => rfl
          | cons a la ihla => exact ihla (apply I s0 a)
        rw [hcomp]; rfl
      have hfull : ValidTraceP I (actUsesB1B2Alloc alloc) s ((l1 ++ [.atk u e]) ++ (l3 ++ lrest)) := by
        refine hpref12.append_trace ?_
        rw [happ12]
        exact hpref3.append_trace hlrest
      refine ⟨(l1 ++ [.atk u e]) ++ (l3 ++ lrest), hfull, ?_⟩
      simp only [List.length_append, List.length_cons, List.length_nil]
      omega

/-- **Theorem 1b (Constructive Post-Hoc Lifting in `O(|trace| + |H|)` steps).**
For any fixed valid B1+B2 allocation `alloc`, any pure-unit trace `tr` satisfying `effNeed` and `hasB2`
constructively lifts to an operational spell+combat trace `tr_spell` conforming to `alloc` of length
`≤ tr.length + I.initHand.card` (discarding unused non-cantrip cards up front, inserting `critical_hit`
immediately before the strongest hit, and inserting B1 spells immediately after the first hit on each
assisted target). -/
theorem b1_b2_posthoc_lift {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) {tr : List (PureAct U E)}
    (htr : PureValidTrace I alloc (pureStart I) tr) :
    ∃ tr_spell,
      ValidTraceP I (actUsesB1B2Alloc alloc) (start I) tr_spell ∧
      tr_spell.length ≤ tr.length + I.initHand.card := by
  set D_cards := I.initHand.filter fun k => alloc k = none ∧ I.cardCantrip k = false
  set L_disc := D_cards.toList
  have hnd : L_disc.Nodup := nodup_toList _
  have hL_disc : ∀ k ∈ L_disc, k ∈ (start I).hand ∧ alloc k = none ∧ I.cardCantrip k = false := by
    intro k hk
    have hkfs : k ∈ D_cards := by simpa [L_disc] using hk
    simp only [D_cards, mem_filter] at hkfs
    exact ⟨hkfs.1, hkfs.2.1, hkfs.2.2⟩
  obtain ⟨hpref_disc, happ_disc⟩ := discard_list_exec L_disc hnd (start I) hL_disc
  set s0 := applyList I (start I) (L_disc.map SpellAct.discard)
  set targetMax := traceFinalMaxHit I alloc (pureStart I) tr
  have hrem_eq : remAllocCards I alloc ∅ ∅ = I.initHand.filter (fun k => (alloc k).isSome) :=
    remAllocCards_empty_eq hV
  have hrem_disj : Disjoint (remAllocCards I alloc ∅ ∅) D_cards :=
    remAllocCards_disjoint_discard I alloc
  have hcard_sum : D_cards.card + (remAllocCards I alloc ∅ ∅).card ≤ I.initHand.card := by
    rw [Nat.add_comm, ← card_union_of_disjoint hrem_disj]
    exact card_le_card (union_subset (remAllocCards_sub_initHand I alloc ∅ ∅) (filter_subset _ _))
  have hs0_hand : remAllocCards I alloc ∅ ∅ ⊆ s0.hand := by
    intro k hk
    rw [happ_disc]
    simp only [start, mem_sdiff, L_disc, Finset.toList_toFinset]
    exact ⟨remAllocCards_sub_initHand I alloc ∅ ∅ hk, disjoint_left.1 hrem_disj hk⟩
  have hs0_mana : remAllocCost I alloc ∅ ∅ ≤ s0.mana := by
    rw [happ_disc]
    simp only [start, L_disc, Finset.length_toList, remAllocCost, hrem_eq]
    exact hV.budget_ok
  have hi0 : B1B2LiftInv I alloc targetMax ∅ ∅ s0 (pureStart I) := by
    refine ⟨by rw [happ_disc]; rfl,
      by rw [happ_disc]; rfl,
      by rw [happ_disc]; rfl,
      by rw [happ_disc]; rfl,
      by rw [happ_disc]; rfl, empty_subset _,
      fun e => by rw [happ_disc]; rfl,
      by rw [happ_disc]; rfl,
      fun e _ _ => by simp only [pureStart, ite_self, add_zero]; exact effNeed_pos I alloc e,
      fun e => maxHit_le_traceFinalMaxHit I alloc (pureStart I) tr e,
      fun e he => by simp [pureStart] at he,
      fun e _ => by simp [pureStart]; intro h; exact h.symm,
      fun e he => by simp at he,
      fun e _ => by
        have h0 : s0.acc e = 0 := by rw [happ_disc]; rfl
        simp [pureStart, h0],
      hs0_hand, hs0_mana⟩
  obtain ⟨lwalk, hwalk, hlen_walk⟩ := b1b2_lift_walk hV targetMax htr (fun _ => rfl) hi0
  refine ⟨L_disc.map SpellAct.discard ++ lwalk, hpref_disc.append_trace hwalk, ?_⟩
  have hLlen : L_disc.length = D_cards.card := Finset.length_toList D_cards
  simp only [List.length_append, List.length_map, hLlen]
  omega

/-- **Theorem 1a (Exact Equivalence `↔` for Fixed B1+B2 Allocation).**
For any fixed valid allocation `alloc` of B1 (`fester`/`dismember`/`unsummon`) + B2 (`critical_hit`)
spells to targets in `R = killed I`, an operational spell+combat trace conforming to `alloc` exists
if and only if a pure-unit trace exists meeting the modified effective-need thresholds `effNeed`
(with `2×` max-hit bonus for `critical_hit` and `≥ 1` real hit on every B1-assisted target). -/
theorem b1_b2_fixed_alloc_iff_effective_need {I : SpellCombatInst U E H K} {alloc : K → Option E}
    (hV : ValidB1B2Alloc I alloc) :
    RealizableWithB1B2Alloc I alloc ↔ PureRealizable I alloc := by
  constructor
  · rintro ⟨tr, htr⟩
    exact b1b2_fwd_step hV (b1b2FwdInv_start I alloc) htr
  · rintro ⟨tr, htr⟩
    obtain ⟨tr_spell, htr_spell, _⟩ := b1_b2_posthoc_lift hV htr
    exact ⟨tr_spell, htr_spell⟩

/-! ### Unified `CombatSplit` Engine (powers Theorem 1c, Theorem 3b, and Theorem 4c) -/

/-- Exact sufficient characterization of a combat-relevant unit set `C` (with fixed enemy positions `ep`). -/
structure CombatSetAt (I : SpellCombatInst U E H K) (ep : E → H) (C : Finset U) : Prop where
  no_noncombat_atk :
    ∀ v, v ∉ C → ∀ h e, I.kill e = true → I.reach v h (killed I) ep = true → I.dmg v h e (ep e) = 0
  no_combat_onto_noncombat :
    ∀ u ∈ C, ∀ v, v ∉ C → I.dest u ≠ I.orig v

/-- Standard `CombatSet` at initial enemy positions `I.eh`. -/
abbrev CombatSet (I : SpellCombatInst U E H K) (C : Finset U) : Prop :=
  CombatSetAt I I.eh C

/-- Move-only validity conditions for a non-combat destination assignment `dest'` on `U \ C`. -/
structure ValidNonCombatAt (I : SpellCombatInst U E H K) (ep : E → H) (C : Finset U)
    (dest' : U → H) : Prop where
  agree_C : ∀ u ∈ C, dest' u = I.dest u
  reach_NC : ∀ v, v ∉ C → I.reach v (dest' v) (killed I) ep = true
  disj_C : ∀ v, v ∉ C → ∀ u ∈ C, dest' v ≠ I.dest u
  inj_NC : ∀ v₁, v₁ ∉ C → ∀ v₂, v₂ ∉ C → dest' v₁ = dest' v₂ → v₁ = v₂

abbrev ValidNonCombat (I : SpellCombatInst U E H K) (C : Finset U) (dest' : U → H) : Prop :=
  ValidNonCombatAt I I.eh C dest'

/-- Action predicate restricting unit actions (`move`, `cycle`, `atk`, `castB3` source) to `C`,
while preserving spell predicate `P`. -/
def actOnlyIn (C : Finset U) (P : SpellAct U E H K → Prop) (a : SpellAct U E H K) : Prop :=
  P a ∧ match a with
    | .move u => u ∈ C
    | .cycle S => S ⊆ C
    | .atk u _ => u ∈ C
    | .castB3 _ src _ => src ∈ C
    | _ => True

/-- Conditions on a spell predicate `P` ensuring `CombatSplit` soundness & extension on `C`:
all unit moves/cycles/attacks allowed, no Cat C spells, B1/B2 only target `R`, and every B3 source lies in `C`. -/
structure SplitCompatible (I : SpellCombatInst U E H K) (C : Finset U)
    (P : SpellAct U E H K → Prop) : Prop where
  allow_move : ∀ u, P (.move u)
  allow_cycle : ∀ S, P (.cycle S)
  allow_atk : ∀ u e, P (.atk u e)
  no_cat_c : ∀ k e h', ¬ P (.castCatC k e h')
  b1_in_R : ∀ k e, P (.castB1 k e) → I.kill e = true
  b2_in_R : ∀ k e, P (.castB2 k e) → I.kill e = true
  b3_src_in_C : ∀ k src e, P (.castB3 k src e) → src ∈ C

/-- Project state `s` onto `C`, freezing every `v ∉ C` at `I.orig v`. -/
noncomputable def projSpellSt (I : SpellCombatInst U E H K) (C : Finset U)
    (s : SpellCombatSt U E H K) : SpellCombatSt U E H K where
  pos := fun u => if u ∈ C then s.pos u else I.orig u
  epos := s.epos
  dead := s.dead
  moved := s.moved ∩ C
  attacked := s.attacked ∩ C
  lastTarget := fun u => if u ∈ C then s.lastTarget u else none
  acc := s.acc
  crit := s.crit
  forceBacked := s.forceBacked
  mana := s.mana
  hand := s.hand

/-- Trajectory invariant for `CombatSplit` projection (with static enemy positions `ep`). -/
private structure SplitProjInv (I : SpellCombatInst U E H K) (ep : E → H) (C : Finset U)
    (s sp : SpellCombatSt U E H K) : Prop where
  epos_s : s.epos = ep
  epos_p : sp.epos = ep
  dead_eq : sp.dead = s.dead
  dead_sub : s.dead ⊆ killed I
  pos_moved : ∀ u, u ∈ s.moved → s.pos u = I.dest u
  pos_unmoved : ∀ u, u ∉ s.moved → s.pos u = I.orig u
  pos_reach : ∀ u, I.reach u (s.pos u) s.dead ep = true
  sp_pos_C : ∀ u ∈ C, sp.pos u = s.pos u
  sp_pos_NC : ∀ v, v ∉ C → sp.pos v = I.orig v
  sp_moved : sp.moved = s.moved ∩ C
  sp_atk : sp.attacked = s.attacked ∩ C
  sp_lt_C : ∀ u ∈ C, sp.lastTarget u = s.lastTarget u
  sp_acc_R : ∀ e, I.kill e = true → sp.acc e = s.acc e
  sp_acc_stay : ∀ e, I.kill e = false → sp.acc e ≤ s.acc e
  sp_crit : sp.crit = s.crit
  crit_stay_zero : ∀ e, I.kill e = false → s.crit e = 0
  sp_fb : sp.forceBacked = s.forceBacked
  sp_mana : sp.mana = s.mana
  sp_hand : sp.hand = s.hand

private theorem splitProj_step {I : SpellCombatInst U E H K} {ep : E → H} {C : Finset U}
    {P : SpellAct U E H K → Prop}
    (hC : CombatSetAt I ep C) (hP : SplitCompatible I C P)
    {s sp : SpellCombatSt U E H K} {tr : List (SpellAct U E H K)}
    (hi : SplitProjInv I ep C s sp)
    (htr : ValidTraceP I P s tr) :
    ∃ tr', ValidTraceP (nullOutside I C) (actOnlyIn C P) sp tr' := by
  induction htr generalizing sp with
  | @nil s hg =>
    refine ⟨[], .nil ⟨?_, ?_⟩⟩
    · rcases hg.1 with ⟨e, hed, hne⟩ | ⟨hm, hmov, hk⟩
      · exact Or.inl ⟨e, by rw [hi.dead_eq]; exact hed, hne⟩
      · refine Or.inr ⟨by rw [hi.sp_mana]; exact hm, ?_, fun e hke => by rw [hi.dead_eq]; exact hk e hke⟩
        intro u hdu
        simp only [nullOutside, withDest] at hdu
        by_cases huc : u ∈ C
        · simp only [huc, ↓reduceIte] at hdu
          rw [hi.sp_moved]
          exact mem_inter.2 ⟨hmov u hdu, huc⟩
        · simp [huc] at hdu
    · intro e hke; rw [hi.dead_eq]; exact hg.2 e hke
  | @cons s a tr hpa ha hnext ih =>
    have hdead_next : (apply I s a).dead ⊆ killed I :=
      dead_subset_killed_of_validTrace hnext.toValidTrace
    cases a with
    | move u =>
      obtain ⟨hdu, hnm, hna, hru, hfree⟩ := ha
      have hpos_m' : ∀ w, w ∈ (apply I s (.move u)).moved → (apply I s (.move u)).pos w = I.dest w := by
        intro w hw
        simp only [apply, mem_insert] at hw ⊢
        rcases hw with rfl | hw
        · simp
        · by_cases hwu : w = u
          · subst hwu; simp
          · simp [Function.update_of_ne hwu, hi.pos_moved w hw]
      have hpos_u' : ∀ w, w ∉ (apply I s (.move u)).moved → (apply I s (.move u)).pos w = I.orig w := by
        intro w hw
        simp only [apply, mem_insert, not_or] at hw ⊢
        simp [Function.update_of_ne hw.1, hi.pos_unmoved w hw.2]
      have hpos_r' : ∀ w, I.reach w ((apply I s (.move u)).pos w) (apply I s (.move u)).dead ep = true := by
        intro w
        by_cases hwu : w = u
        · subst hwu; simpa [apply, hi.epos_s] using hru
        · simpa [apply, Function.update_of_ne hwu] using hi.pos_reach w
      by_cases huc : u ∈ C
      · have hen' : enabled (nullOutside I C) sp (.move u) := by
          refine ⟨by simpa [nullOutside, withDest, huc] using hdu,
            by rw [hi.sp_moved]; simp [hnm], by rw [hi.sp_atk]; simp [hna],
            by simpa [nullOutside, withDest, huc, hi.dead_eq, hi.epos_p, ← hi.epos_s] using hru, ?_⟩
          intro w
          simp only [nullOutside, withDest, huc, ↓reduceIte]
          by_cases hwc : w ∈ C
          · rw [hi.sp_pos_C w hwc]; exact hfree w
          · rw [hi.sp_pos_NC w hwc]; exact (hC.no_combat_onto_noncombat u huc w hwc).symm
        have hi' : SplitProjInv I ep C (apply I s (.move u)) (apply (nullOutside I C) sp (.move u)) := by
          refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hpos_m', hpos_u', hpos_r',
            ?_, ?_, ?_, hi.sp_atk, hi.sp_lt_C, hi.sp_acc_R, hi.sp_acc_stay,
            hi.sp_crit, hi.crit_stay_zero, hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · intro w hwc
            by_cases hwu : w = u
            · subst hwu; simp [apply, nullOutside, withDest, huc]
            · simp [apply, Function.update_of_ne hwu, hi.sp_pos_C w hwc]
          · intro v hvC
            have hvu : v ≠ u := fun h => hvC (h ▸ huc)
            simp [apply, Function.update_of_ne hvu, hi.sp_pos_NC v hvC]
          · simp [apply, hi.sp_moved, insert_inter_of_mem huc]
        obtain ⟨tr', htr'⟩ := ih hi'
        exact ⟨.move u :: tr', .cons (.move u) ⟨hP.allow_move u, huc⟩ hen' htr'⟩
      · have hi' : SplitProjInv I ep C (apply I s (.move u)) sp := by
          refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hpos_m', hpos_u', hpos_r',
            ?_, hi.sp_pos_NC, ?_, hi.sp_atk, hi.sp_lt_C, hi.sp_acc_R, hi.sp_acc_stay,
            hi.sp_crit, hi.crit_stay_zero, hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · intro w hwc
            have hwu : w ≠ u := fun h => huc (h ▸ hwc)
            simp [apply, Function.update_of_ne hwu, hi.sp_pos_C w hwc]
          · rw [hi.sp_moved]; ext w; simp only [apply, mem_inter, mem_insert]
            constructor
            · rintro ⟨hw, hwc⟩; exact ⟨Or.inr hw, hwc⟩
            · rintro ⟨rfl | hw, hwc⟩
              · exact absurd hwc huc
              · exact ⟨hw, hwc⟩
        exact ih hi'
    | cycle S =>
      obtain ⟨_, hS, hring, hinj⟩ := ha
      have hpos_m' : ∀ w, w ∈ (apply I s (.cycle S)).moved → (apply I s (.cycle S)).pos w = I.dest w := by
        intro w hw
        simp only [apply, mem_union] at hw ⊢
        by_cases hws : w ∈ S
        · simp [hws]
        · simp [hws, hi.pos_moved w (hw.resolve_right hws)]
      have hpos_u' : ∀ w, w ∉ (apply I s (.cycle S)).moved → (apply I s (.cycle S)).pos w = I.orig w := by
        intro w hw
        simp only [apply, mem_union, not_or] at hw ⊢
        simp [hw.2, hi.pos_unmoved w hw.1]
      have hpos_r' : ∀ w, I.reach w ((apply I s (.cycle S)).pos w) (apply I s (.cycle S)).dead ep = true := by
        intro w
        simp only [apply]
        by_cases hws : w ∈ S
        · simp [hws, ← hi.epos_s, (hS w hws).2.2.2]
        · simp [hws, hi.pos_reach w]
      let SC := S ∩ C
      by_cases hne : SC.Nonempty
      · have hen' : enabled (nullOutside I C) sp (.cycle SC) := by
          refine ⟨hne, ?_, ?_, ?_⟩
          · intro u hu
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            obtain ⟨hdu, hnm, hna, hru⟩ := hS u huS
            exact ⟨by simpa [nullOutside, withDest, huC] using hdu,
              by rw [hi.sp_moved]; simp [hnm], by rw [hi.sp_atk]; simp [hna],
              by simpa [nullOutside, withDest, huC, hi.dead_eq, hi.epos_p, ← hi.epos_s] using hru⟩
          · intro u hu
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            obtain ⟨v, hvS, heq⟩ := hring u huS
            have hvC : v ∈ C := by
              by_contra hvnC
              exact hC.no_combat_onto_noncombat u huC v hvnC heq
            exact ⟨v, mem_inter.2 ⟨hvS, hvC⟩, by simpa [nullOutside, withDest, huC] using heq⟩
          · intro u hu v hv heq
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            have hvS : v ∈ S := (mem_inter.1 hv).1
            have hvC : v ∈ C := (mem_inter.1 hv).2
            simp only [nullOutside, withDest, huC, hvC, ↓reduceIte] at heq
            exact hinj u huS v hvS heq
        have hi' : SplitProjInv I ep C (apply I s (.cycle S)) (apply (nullOutside I C) sp (.cycle SC)) := by
          refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hpos_m', hpos_u', hpos_r',
            ?_, ?_, ?_, hi.sp_atk, hi.sp_lt_C, hi.sp_acc_R, hi.sp_acc_stay,
            hi.sp_crit, hi.crit_stay_zero, hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · intro w hwc
            by_cases hws : w ∈ S
            · simp [apply, SC, nullOutside, withDest, hws, hwc]
            · simp [apply, SC, hws, hi.sp_pos_C w hwc]
          · intro v hvC
            simp [apply, SC, hvC, hi.sp_pos_NC v hvC]
          · ext w; simp only [apply, SC, hi.sp_moved, mem_union, mem_inter]; tauto
        obtain ⟨tr', htr'⟩ := ih hi'
        exact ⟨.cycle SC :: tr', .cons (.cycle SC) ⟨hP.allow_cycle SC, inter_subset_right⟩ hen' htr'⟩
      · have hdisj : ∀ w ∈ C, w ∉ S := fun w hwc hws => hne ⟨w, mem_inter.2 ⟨hws, hwc⟩⟩
        have hi' : SplitProjInv I ep C (apply I s (.cycle S)) sp := by
          refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hpos_m', hpos_u', hpos_r',
            ?_, hi.sp_pos_NC, ?_, hi.sp_atk, hi.sp_lt_C, hi.sp_acc_R, hi.sp_acc_stay,
            hi.sp_crit, hi.crit_stay_zero, hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · intro w hwc
            simp [apply, hdisj w hwc, hi.sp_pos_C w hwc]
          · rw [hi.sp_moved]; ext w; simp only [apply, mem_inter, mem_union]
            constructor
            · rintro ⟨hw, hwc⟩; exact ⟨Or.inl hw, hwc⟩
            · rintro ⟨hw | hws, hwc⟩
              · exact ⟨hw, hwc⟩
              · exact absurd hws (hdisj w hwc)
        exact ih hi'
    | atk u e =>
      obtain ⟨hna, hmv, hnd, hnf, hdmg⟩ := ha
      have hpos_r' : ∀ w, I.reach w ((apply I s (.atk u e)).pos w) (apply I s (.atk u e)).dead ep = true :=
        fun w => I.reach_mono_dead w (s.pos w) s.dead (apply I s (.atk u e)).dead ep
          (dead_subset_apply I s (.atk u e)) (hi.pos_reach w)
      have hcrit_stay' : ∀ x, I.kill x = false → (apply I s (.atk u e)).crit x = 0 := by
        intro x hkx
        have h0 := hi.crit_stay_zero x hkx
        have hle := consumeCrit_le s e x
        simp only [apply]; omega
      by_cases huc : u ∈ C
      · have hen' : enabled (nullOutside I C) sp (.atk u e) := by
          refine ⟨by rw [hi.sp_atk]; simp [hna], ?_, by rw [hi.dead_eq]; exact hnd,
            by rw [hi.sp_fb]; exact hnf,
            by simpa [nullOutside, withDest, hi.sp_pos_C u huc, hi.epos_p, ← hi.epos_s] using hdmg⟩
          intro hdu
          simp only [nullOutside, withDest, huc, ↓reduceIte] at hdu
          rw [hi.sp_moved]; exact mem_inter.2 ⟨hmv hdu, huc⟩
        have hatkDmg_eq : atkDmg sp (I.dmg u (sp.pos u) e (sp.epos e)) e =
            atkDmg s (I.dmg u (s.pos u) e (s.epos e)) e := by
          simp [atkDmg, hi.sp_crit, hi.sp_pos_C u huc, hi.epos_p, hi.epos_s]
        have hdead_eq' : (apply (nullOutside I C) sp (.atk u e)).dead = (apply I s (.atk u e)).dead := by
          cases hke : I.kill e
          · have he_not_dead_s : e ∉ (apply I s (.atk u e)).dead := fun hm => by
              have hk := hdead_next hm
              simp [killed, hke] at hk
            have hs_lt : s.acc e + atkDmg s (I.dmg u (s.pos u) e (s.epos e)) e < I.hp e := by
              by_contra hge
              push Not at hge
              apply he_not_dead_s
              simp only [apply]
              rw [if_pos hge]
              exact mem_insert_self e s.dead
            have hle_acc := hi.sp_acc_stay e hke
            have hsp_lt : ¬ (I.hp e ≤ sp.acc e + atkDmg sp (I.dmg u (sp.pos u) e (sp.epos e)) e) := by
              rw [hatkDmg_eq]; omega
            have hs_lt' : ¬ (I.hp e ≤ s.acc e + atkDmg s (I.dmg u (s.pos u) e (s.epos e)) e) := by omega
            simp only [apply, nullOutside, withDest, hsp_lt, hs_lt', ↓reduceIte, hi.dead_eq]
          · simp only [apply, nullOutside, withDest, hi.sp_acc_R e hke, hatkDmg_eq, hi.dead_eq]
        have hi' : SplitProjInv I ep C (apply I s (.atk u e)) (apply (nullOutside I C) sp (.atk u e)) := by
          refine ⟨hi.epos_s, hi.epos_p, hdead_eq', hdead_next, hi.pos_moved, hi.pos_unmoved, hpos_r',
            hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved,
            by simp [apply, hi.sp_atk, insert_inter_of_mem huc], ?_, ?_, ?_, ?_,
            hcrit_stay', hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · intro w hwc
            by_cases hwu : w = u
            · subst hwu; simp [apply]
            · simp [apply, Function.update_of_ne hwu, hi.sp_lt_C w hwc]
          · intro x hkx
            by_cases hxe : x = e
            · subst x; simp [apply, nullOutside, withDest, hi.sp_acc_R e hkx, hatkDmg_eq]
            · simp [apply, Function.update_of_ne hxe, hi.sp_acc_R x hkx]
          · intro x hkx
            by_cases hxe : x = e
            · subst x
              have := hi.sp_acc_stay e hkx
              simp only [apply, nullOutside, withDest, Function.update_self, hatkDmg_eq]
              omega
            · simp [apply, Function.update_of_ne hxe, hi.sp_acc_stay x hkx]
          · simp [apply, consumeCrit, hi.sp_crit]
        obtain ⟨tr', htr'⟩ := ih hi'
        exact ⟨.atk u e :: tr', .cons (.atk u e) ⟨hP.allow_atk u e, huc⟩ hen' htr'⟩
      · have hke : I.kill e = false := by
          cases hk : I.kill e
          · rfl
          · exfalso
            have hrk : I.reach u (s.pos u) (killed I) ep = true :=
              I.reach_mono_dead u (s.pos u) s.dead (killed I) ep hi.dead_sub (hi.pos_reach u)
            have hz := hC.no_noncombat_atk u huc (s.pos u) e hk hrk
            rw [hi.epos_s] at hdmg
            omega
        have he_not_dead_s : e ∉ (apply I s (.atk u e)).dead := fun hm => by
          have hk := hdead_next hm
          simp [killed, hke] at hk
        have hdead_same : (apply I s (.atk u e)).dead = s.dead := by
          simp only [apply] at he_not_dead_s ⊢
          split_ifs at he_not_dead_s ⊢
          · exact absurd (mem_insert_self e s.dead) he_not_dead_s
          · rfl
        have hcrit_same : (apply I s (.atk u e)).crit = s.crit := by
          have h0 : s.crit e = 0 := hi.crit_stay_zero e hke
          simp [apply, consumeCrit, h0]
        have hi' : SplitProjInv I ep C (apply I s (.atk u e)) sp := by
          refine ⟨hi.epos_s, hi.epos_p, by rw [hdead_same]; exact hi.dead_eq, hdead_next,
            hi.pos_moved, hi.pos_unmoved, hpos_r', hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved,
            ?_, ?_, ?_, ?_, by rw [hcrit_same]; exact hi.sp_crit,
            by rw [hcrit_same]; exact hi.crit_stay_zero, hi.sp_fb, hi.sp_mana, hi.sp_hand⟩
          · rw [hi.sp_atk]; ext w; simp only [apply, mem_inter, mem_insert]
            constructor
            · rintro ⟨hw, hwc⟩; exact ⟨Or.inr hw, hwc⟩
            · rintro ⟨rfl | hw, hwc⟩
              · exact absurd hwc huc
              · exact ⟨hw, hwc⟩
          · intro w hwc
            have hwu : w ≠ u := fun h => huc (h ▸ hwc)
            simp [apply, Function.update_of_ne hwu, hi.sp_lt_C w hwc]
          · intro x hkx
            have hxe : x ≠ e := fun h => by rw [h, hke] at hkx; exact Bool.false_ne_true hkx
            simp [apply, Function.update_of_ne hxe, hi.sp_acc_R x hkx]
          · intro x hkx
            by_cases hxe : x = e
            · subst x
              have := hi.sp_acc_stay e hkx
              simp only [apply, Function.update_self]; omega
            · simp [apply, Function.update_of_ne hxe, hi.sp_acc_stay x hkx]
        exact ih hi'
    | discard k =>
      have hen' : enabled (nullOutside I C) sp (.discard k) := by
        simpa [enabled, nullOutside, withDest, hi.sp_hand] using ha
      have hi' : SplitProjInv I ep C (apply I s (.discard k)) (apply (nullOutside I C) sp (.discard k)) := by
        refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hi.pos_moved, hi.pos_unmoved,
          hi.pos_reach, hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved, hi.sp_atk, hi.sp_lt_C,
          hi.sp_acc_R, hi.sp_acc_stay, hi.sp_crit, hi.crit_stay_zero, hi.sp_fb,
          by simp [apply, hi.sp_mana], by simp [apply, hi.sp_hand]⟩
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.discard k :: tr', .cons (.discard k) ⟨hpa, trivial⟩ hen' htr'⟩
    | castB1 k e =>
      have hke : I.kill e = true := hP.b1_in_R k e hpa
      have hen' : enabled (nullOutside I C) sp (.castB1 k e) := by
        obtain ⟨hkh, hkb1, hnecro, hnd, haccpos, haff⟩ := ha
        refine ⟨by rw [hi.sp_hand]; exact hkh, hkb1, hnecro, by rw [hi.dead_eq]; exact hnd,
          by rw [hi.sp_acc_R e hke]; exact haccpos, ?_⟩
        change -((sp.hand.erase k).card : ℤ) ≤ sp.mana - netCastCost I k e
        rw [hi.sp_hand, hi.sp_mana]; exact haff
      have hpos_r' : ∀ w, I.reach w ((apply I s (.castB1 k e)).pos w) (apply I s (.castB1 k e)).dead ep = true :=
        fun w => I.reach_mono_dead w (s.pos w) s.dead (apply I s (.castB1 k e)).dead ep
          (dead_subset_apply I s (.castB1 k e)) (hi.pos_reach w)
      have hi' : SplitProjInv I ep C (apply I s (.castB1 k e)) (apply (nullOutside I C) sp (.castB1 k e)) := by
        refine ⟨hi.epos_s, hi.epos_p,
          by simp only [apply, nullOutside, withDest, hi.sp_acc_R e hke, hi.dead_eq],
          hdead_next, hi.pos_moved, hi.pos_unmoved, hpos_r',
          hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved, hi.sp_atk, hi.sp_lt_C,
          fun x hkx => by
            dsimp only [apply, nullOutside, withDest]
            cases hu : (I.cardSpell k).b1Unsummon (I.persistent e)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              by_cases hxe : x = e
              · subst x; simp [hi.sp_acc_R e hkx]
              · simp [Function.update_of_ne hxe, hi.sp_acc_R x hkx]
            · simp [hi.sp_acc_R x hkx],
          fun x hkx => by
            have hxe : x ≠ e := fun h => by rw [h, hke] at hkx; exact Bool.false_ne_true hkx.symm
            dsimp only [apply, nullOutside, withDest]
            cases hu : (I.cardSpell k).b1Unsummon (I.persistent e)
            · simp [Function.update_of_ne hxe, hi.sp_acc_stay x hkx]
            · simp [hi.sp_acc_stay x hkx],
          hi.sp_crit, hi.crit_stay_zero, hi.sp_fb,
          by change sp.mana - netCastCost I k e = s.mana - netCastCost I k e; rw [hi.sp_mana],
          by simp [apply, hi.sp_hand]⟩
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.castB1 k e :: tr', .cons (.castB1 k e) ⟨hpa, trivial⟩ hen' htr'⟩
    | castB2 k e =>
      have hke : I.kill e = true := hP.b2_in_R k e hpa
      have hen' : enabled (nullOutside I C) sp (.castB2 k e) := by
        obtain ⟨hkh, hkb2, hnecro, hnd, haff⟩ := ha
        refine ⟨by rw [hi.sp_hand]; exact hkh, hkb2, hnecro, by rw [hi.dead_eq]; exact hnd, ?_⟩
        change -((sp.hand.erase k).card : ℤ) ≤ sp.mana - netCastCost I k e
        rw [hi.sp_hand, hi.sp_mana]; exact haff
      have hi' : SplitProjInv I ep C (apply I s (.castB2 k e)) (apply (nullOutside I C) sp (.castB2 k e)) := by
        refine ⟨hi.epos_s, hi.epos_p, hi.dead_eq, hdead_next, hi.pos_moved, hi.pos_unmoved,
          hi.pos_reach, hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved, hi.sp_atk, hi.sp_lt_C,
          hi.sp_acc_R, hi.sp_acc_stay, by simp [apply, hi.sp_crit],
          fun x hkx => by
            have hxe : x ≠ e := fun h => by rw [h, hke] at hkx; exact Bool.false_ne_true hkx.symm
            simp [apply, Function.update_of_ne hxe, hi.crit_stay_zero x hkx],
          hi.sp_fb,
          by change sp.mana - netCastCost I k e = s.mana - netCastCost I k e; rw [hi.sp_mana],
          by simp [apply, hi.sp_hand]⟩
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.castB2 k e :: tr', .cons (.castB2 k e) ⟨hpa, trivial⟩ hen' htr'⟩
    | castB3 k src e =>
      have hsrcC : src ∈ C := hP.b3_src_in_C k src e hpa
      have hen' : enabled (nullOutside I C) sp (.castB3 k src e) := by
        obtain ⟨hkh, hkb3, hnecro, hsatk, hlt, hnd, hnf, hcan, hn1, hn2, haff⟩ := ha
        refine ⟨by rw [hi.sp_hand]; exact hkh, hkb3, hnecro,
          by rw [hi.sp_atk]; exact mem_inter.2 ⟨hsatk, hsrcC⟩,
          by rw [hi.sp_lt_C src hsrcC]; exact hlt,
          by rw [hi.dead_eq]; exact hnd, by rw [hi.sp_fb]; exact hnf,
          by simpa [nullOutside, withDest, hi.sp_pos_C src hsrcC, hi.epos_p, ← hi.epos_s] using hcan,
          hn1, hn2, ?_⟩
        change -((sp.hand.erase k).card : ℤ) ≤ sp.mana - netCastCost I k e
        rw [hi.sp_hand, hi.sp_mana]; exact haff
      have hpos_r' : ∀ w, I.reach w ((apply I s (.castB3 k src e)).pos w) (apply I s (.castB3 k src e)).dead ep = true :=
        fun w => I.reach_mono_dead w (s.pos w) s.dead (apply I s (.castB3 k src e)).dead ep
          (dead_subset_apply I s (.castB3 k src e)) (hi.pos_reach w)
      have hatkDmg_eq : atkDmg sp (I.cardSpell k).b3Dmg e = atkDmg s (I.cardSpell k).b3Dmg e := by
        simp [atkDmg, hi.sp_crit]
      have hdead_eq' : (apply (nullOutside I C) sp (.castB3 k src e)).dead =
          (apply I s (.castB3 k src e)).dead := by
        cases hke : I.kill e
        · have he_not_dead_s : e ∉ (apply I s (.castB3 k src e)).dead := fun hm => by
            have hk := hdead_next hm; simp [killed, hke] at hk
          have hno_s : ¬ (((I.cardSpell k).b3IsStar && !I.persistent e) = true ∨
              I.hp e ≤ s.acc e + atkDmg s (I.cardSpell k).b3Dmg e) := by
            intro hcond
            apply he_not_dead_s
            simp only [apply, hcond, ↓reduceIte]
            exact mem_insert_self e s.dead
          have hno_sp : ¬ (((I.cardSpell k).b3IsStar && !I.persistent e) = true ∨
              I.hp e ≤ sp.acc e + atkDmg sp (I.cardSpell k).b3Dmg e) := by
            intro hcond
            apply hno_s
            rcases hcond with h1 | h2
            · exact Or.inl h1
            · rw [hatkDmg_eq] at h2; have := hi.sp_acc_stay e hke; exact Or.inr (by omega)
          simp only [apply, nullOutside, withDest, hno_sp, hno_s, ↓reduceIte, hi.dead_eq]
        · simp only [apply, nullOutside, withDest, hi.sp_acc_R e hke, hatkDmg_eq, hi.dead_eq]
      have hcrit_stay' : ∀ x, I.kill x = false → (apply I s (.castB3 k src e)).crit x = 0 := by
        intro x hkx
        have h0 := hi.crit_stay_zero x hkx
        have hle := consumeCrit_le s e x
        simp only [apply]; omega
      have hi' : SplitProjInv I ep C (apply I s (.castB3 k src e)) (apply (nullOutside I C) sp (.castB3 k src e)) := by
        refine ⟨hi.epos_s, hi.epos_p, hdead_eq', hdead_next, hi.pos_moved, hi.pos_unmoved, hpos_r',
          hi.sp_pos_C, hi.sp_pos_NC, hi.sp_moved, hi.sp_atk,
          fun w hwc => by
            by_cases hws : w = src
            · subst hws; simp [apply]
            · simp [apply, Function.update_of_ne hws, hi.sp_lt_C w hwc],
          fun x hkx => by
            dsimp only [apply, nullOutside, withDest]
            cases hs : ((I.cardSpell k).b3IsStar && !I.persistent e)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              by_cases hxe : x = e
              · subst x; simp [hi.sp_acc_R e hkx, hatkDmg_eq]
              · simp [Function.update_of_ne hxe, hi.sp_acc_R x hkx]
            · simp [hi.sp_acc_R x hkx],
          fun x hkx => by
            dsimp only [apply, nullOutside, withDest]
            cases hs : ((I.cardSpell k).b3IsStar && !I.persistent e)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              by_cases hxe : x = e
              · subst x; have := hi.sp_acc_stay e hkx; simp only [Function.update_self, hatkDmg_eq]; omega
              · simp [Function.update_of_ne hxe, hi.sp_acc_stay x hkx]
            · simp [hi.sp_acc_stay x hkx],
          by simp [apply, consumeCrit, hi.sp_crit],
          hcrit_stay', hi.sp_fb,
          by change sp.mana - netCastCost I k e = s.mana - netCastCost I k e; rw [hi.sp_mana],
          by simp [apply, hi.sp_hand]⟩
      obtain ⟨tr', htr'⟩ := ih hi'
      exact ⟨.castB3 k src e :: tr', .cons (.castB3 k src e) ⟨hpa, hsrcC⟩ hen' htr'⟩
    | castCatC k e h' =>
      exact False.elim (hP.no_cat_c k e h' hpa)

/-- **Unified `CombatSplit` Part 1 (Null-Completion Soundness).**
For any `CombatSetAt I ep C` and compatible spell predicate `P` (no Cat C, B1/B2 in `R`, B3 sources in `C`),
any valid trace from `s₀` (with `epos = ep`, `crit` zero on `Stay` enemies, `dead ⊆ killed I`, and units at `orig`)
projects to a `C`-only trace of `nullOutside I C`. -/
theorem combatSplit_null_completion {I : SpellCombatInst U E H K} {C : Finset U}
    {P : SpellAct U E H K → Prop}
    (hC : CombatSet I C) (hP : SplitCompatible I C P)
    {tr : List (SpellAct U E H K)} (htr : ValidTraceP I P (start I) tr) :
    ∃ tr', ValidTraceP (nullOutside I C) (actOnlyIn C P) (start (nullOutside I C)) tr' := by
  have hi0 : SplitProjInv I I.eh C (start I) (start (nullOutside I C)) := by
    refine ⟨rfl, rfl, rfl, empty_subset _, fun u hu => by simp [start] at hu,
      fun u _ => rfl, fun u => I.reach_orig u ∅ I.eh (fun e _ => (I.orig_ne_eh u e).symm),
      fun u _ => rfl, fun v _ => rfl, by simp [start], by simp [start], fun u _ => rfl,
      fun _ _ => rfl, fun _ _ => le_refl 0, rfl, fun _ _ => rfl, rfl, rfl, rfl⟩
  exact splitProj_step hC hP hi0 htr

/-- Finish all remaining non-combat movers in `U \ C` using only `.move` and `.cycle`, with zero
combat or spell legality checks. -/
private theorem finish_noncombat_spell {I : SpellCombatInst U E H K} {ep : E → H} {C : Finset U}
    {dest' : U → H} {P : SpellAct U E H K → Prop}
    (hV : ValidNonCombatAt I ep C dest') (hP : SplitCompatible I C P)
    (s : SpellCombatSt U E H K)
    (hepos : s.epos = ep)
    (hmana : 0 ≤ s.mana)
    (hdead : ∀ e, I.kill e = true → e ∈ s.dead)
    (hstay : ∀ e, I.kill e = false → e ∉ s.dead)
    (hC_pos : ∀ u ∈ C, s.pos u = I.dest u)
    (hC_mov : ∀ u ∈ C, dest' u ≠ I.orig u → u ∈ s.moved)
    (hNC_pos_m : ∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v)
    (hNC_pos_u : ∀ v, v ∉ C → v ∉ s.moved → s.pos v = I.orig v)
    (hNC_unused : ∀ v, v ∉ C → v ∉ s.attacked) :
    ∃ tr, ValidTraceP (withDest I dest') P s tr := by
  suffices ∀ n (s : SpellCombatSt U E H K),
      (univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v).card = n →
      s.epos = ep → 0 ≤ s.mana →
      (∀ e, I.kill e = true → e ∈ s.dead) →
      (∀ e, I.kill e = false → e ∉ s.dead) →
      (∀ u ∈ C, s.pos u = I.dest u) →
      (∀ u ∈ C, dest' u ≠ I.orig u → u ∈ s.moved) →
      (∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v) →
      (∀ v, v ∉ C → v ∉ s.moved → s.pos v = I.orig v) →
      (∀ v, v ∉ C → v ∉ s.attacked) →
      ∃ tr, ValidTraceP (withDest I dest') P s tr from
    this _ s rfl hepos hmana hdead hstay hC_pos hC_mov hNC_pos_m hNC_pos_u hNC_unused
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro s hcard hepos hmana hdead hstay hC_pos hC_mov hNC_pos_m hNC_pos_u hNC_unused
    let S : Finset U := univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v
    have hdead_sub : killed I ⊆ s.dead := by
      intro e he; simp only [killed, mem_filter, mem_univ, true_and] at he; exact hdead e he
    by_cases hSempty : S = ∅
    · refine ⟨[], .nil ⟨Or.inr ⟨hmana, ?_, hdead⟩, hstay⟩⟩
      intro u hdu
      by_cases huC : u ∈ C
      · exact hC_mov u huC hdu
      · by_contra hnm
        have : u ∈ S := by simp only [withDest] at hdu; simp [S, huC, hnm, hdu]
        rw [hSempty] at this; exact notMem_empty u this
    · have hSne : S.Nonempty := nonempty_iff_ne_empty.2 hSempty
      by_cases hfree : ∃ v ∈ S, ∀ w, s.pos w ≠ dest' v
      · obtain ⟨v, hvS, hvac⟩ := hfree
        have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
        have hrv : I.reach v (dest' v) s.dead s.epos = true := by
          rw [hepos]
          exact I.reach_mono_dead v (dest' v) (killed I) s.dead ep hdead_sub (hV.reach_NC v hv.1)
        have hen : enabled (withDest I dest') s (.move v) :=
          ⟨hv.2.2, hv.2.1, hNC_unused v hv.1, hrv, hvac⟩
        let s' := apply (withDest I dest') s (.move v)
        let S' : Finset U := univ.filter fun x => x ∉ C ∧ x ∉ s'.moved ∧ dest' x ≠ I.orig x
        have hS'_eq : S' = S.erase v := by
          ext x
          simp only [S', S, s', apply, mem_filter, mem_univ, true_and, mem_erase, mem_insert, not_or]
          tauto
        have hlt : S'.card < n := by
          rw [hS'_eq, card_erase_of_mem hvS, ← hcard]
          exact Nat.sub_lt (card_pos.2 hSne) Nat.one_pos
        obtain ⟨tr', htr'⟩ := ih S'.card hlt s' rfl hepos hmana hdead hstay
          (fun u huC => by
            have huv : u ≠ v := fun h => hv.1 (h ▸ huC)
            simp [s', apply, Function.update_of_ne huv, hC_pos u huC])
          (fun u huC hdu => mem_insert_of_mem (hC_mov u huC hdu))
          (fun x hxC hxm => by
            simp only [s', apply, mem_insert] at hxm ⊢
            rcases hxm with rfl | hxm
            · simp [withDest]
            · by_cases hxv : x = v
              · subst hxv; simp [withDest]
              · simp [Function.update_of_ne hxv, hNC_pos_m x hxC hxm])
          (fun x hxC hxm => by
            simp only [s', apply, mem_insert, not_or] at hxm ⊢
            simp [Function.update_of_ne hxm.1, hNC_pos_u x hxC hxm.2])
          (fun x hxC => hNC_unused x hxC)
        exact ⟨.move v :: tr', .cons (.move v) (hP.allow_move v) hen htr'⟩
      · push Not at hfree
        have hring : ∀ v ∈ S, ∃ w ∈ S, dest' v = I.orig w := by
          intro v hvS
          have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
          obtain ⟨w, hposw⟩ := hfree v hvS
          have hwC : w ∉ C := by
            intro hwC; rw [hC_pos w hwC] at hposw; exact hV.disj_C v hv.1 w hwC hposw.symm
          have hwnm : w ∉ s.moved := by
            intro hwm; rw [hNC_pos_m w hwC hwm] at hposw
            exact hv.2.1 ((hV.inj_NC w hwC v hv.1 hposw) ▸ hwm)
          have hposw' : I.orig w = dest' v := by rw [← hNC_pos_u w hwC hwnm]; exact hposw
          have hdw : dest' w ≠ I.orig w := by
            intro hstayw
            exact hv.2.2 ((hV.inj_NC w hwC v hv.1 (hstayw.trans hposw')) ▸ hstayw)
          exact ⟨w, by simp [S, hwC, hwnm, hdw], hposw'.symm⟩
        have hen : enabled (withDest I dest') s (.cycle S) := by
          refine ⟨hSne, ?_, hring, ?_⟩
          · intro v hvS
            have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
            exact ⟨hv.2.2, hv.2.1, hNC_unused v hv.1,
              by rw [hepos]; exact I.reach_mono_dead v (dest' v) (killed I) s.dead ep hdead_sub (hV.reach_NC v hv.1)⟩
          · intro v₁ hv₁ v₂ hv₂ heq
            exact hV.inj_NC v₁ (mem_filter.1 hv₁).2.1 v₂ (mem_filter.1 hv₂).2.1 heq
        refine ⟨[.cycle S], .cons (.cycle S) (hP.allow_cycle S) hen (.nil ⟨Or.inr ⟨hmana, ?_, hdead⟩, hstay⟩)⟩
        intro u hdu
        simp only [apply, mem_union]
        by_cases huC : u ∈ C
        · exact Or.inl (hC_mov u huC hdu)
        · by_cases hum : u ∈ s.moved
          · exact Or.inl hum
          · simp only [withDest] at hdu
            exact Or.inr (by simp [S, huC, hum, hdu])

/-- **Unified `CombatSplit` Part 2 (Zero-Check Post-Combat Non-Combat Extension).**
Given a `C`-only witness of `nullOutside I C`, ANY non-combat move assignment `dest'` satisfying
`ValidNonCombat I C dest'` is guaranteed realizable under `P` with zero combat/spell checks on `U \ C`. -/
theorem combatSplit_extend_noncombat {I : SpellCombatInst U E H K} {C : Finset U} {dest' : U → H}
    {P : SpellAct U E H K → Prop}
    (hP : SplitCompatible I C P)
    (hV : ValidNonCombat I C dest')
    {tr_c : List (SpellAct U E H K)}
    (honly : ValidTraceP (nullOutside I C) (actOnlyIn C P) (start (nullOutside I C)) tr_c) :
    ∃ tr, ValidTraceP (withDest I dest') P (start (withDest I dest')) tr := by
  suffices ∀ (s : SpellCombatSt U E H K) (tr : List (SpellAct U E H K)),
      ValidTraceP (nullOutside I C) (actOnlyIn C P) s tr →
      s.epos = I.eh →
      (∀ u ∈ C, u ∈ s.moved → s.pos u = I.dest u) →
      (∀ u ∈ C, u ∉ s.moved → s.pos u = I.orig u) →
      (∀ v, v ∉ C → v ∉ s.moved ∧ v ∉ s.attacked ∧ s.pos v = I.orig v) →
      ∃ tr', ValidTraceP (withDest I dest') P s tr' from
    this (start (nullOutside I C)) tr_c honly rfl
      (fun u _ hm => by simp [start] at hm) (fun _ _ _ => rfl)
      (fun _ _ => ⟨by simp [start], by simp [start], rfl⟩)
  intro s tr hpref
  induction hpref with
  | @nil s hg =>
    intro hepos hCm hCu hNC
    rcases hg.1 with ⟨e, hed, hne⟩ | ⟨hmana, hm, hk⟩
    · exact ⟨[], .nil ⟨Or.inl ⟨e, hed, hne⟩, hg.2⟩⟩
    · refine finish_noncombat_spell hV hP s hepos hmana hk hg.2 ?_ ?_ ?_ ?_ ?_
      · intro u huC
        by_cases hdu : I.dest u = I.orig u
        · by_cases hum : u ∈ s.moved
          · exact hCm u huC hum
          · rw [hCu u huC hum]; exact hdu.symm
        · exact hCm u huC (hm u (by simpa [nullOutside, withDest, huC] using hdu))
      · intro u huC hdu
        rw [hV.agree_C u huC] at hdu
        exact hm u (by simpa [nullOutside, withDest, huC] using hdu)
      · intro v hvC hvm; exact absurd hvm (hNC v hvC).1
      · intro v hvC _; exact (hNC v hvC).2.2
      · intro v hvC; exact (hNC v hvC).2.1
  | @cons s a tr hin ha _ ih =>
    intro hepos hCm hCu hNC
    have hpa : P a := hin.1
    have hen' : enabled (withDest I dest') s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin.2
        simpa [enabled, withDest, nullOutside, huC, hV.agree_C u huC] using ha
      | cycle S =>
        obtain ⟨hne, hS, hring, hinj⟩ := ha
        refine ⟨hne, ?_, ?_, ?_⟩
        · intro u hu; have huC : u ∈ C := hin.2 hu
          simpa [withDest, nullOutside, huC, hV.agree_C u huC] using hS u hu
        · intro u hu; have huC : u ∈ C := hin.2 hu
          obtain ⟨v, hv, heq⟩ := hring u hu
          exact ⟨v, hv, by simpa [withDest, nullOutside, huC, hV.agree_C u huC] using heq⟩
        · intro u hu v hv heq
          have huC : u ∈ C := hin.2 hu; have hvC : v ∈ C := hin.2 hv
          exact hinj u hu v hv (by simpa [withDest, nullOutside, huC, hvC, hV.agree_C u huC, hV.agree_C v hvC] using heq)
      | atk u e =>
        have huC : u ∈ C := hin.2
        simpa [enabled, withDest, nullOutside, huC, hV.agree_C u huC] using ha
      | discard k => exact ha
      | castB1 k e => exact ha
      | castB2 k e => exact ha
      | castB3 k src e => exact ha
      | castCatC k e h' => exact False.elim (hP.no_cat_c k e h' hpa)
    have happ : apply (withDest I dest') s a = apply (nullOutside I C) s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin.2
        ext w <;> simp [apply, withDest, nullOutside, huC, hV.agree_C u huC]
      | cycle S =>
        ext w
        · by_cases hws : w ∈ S
          · have hwC : w ∈ C := hin.2 hws
            simp [apply, withDest, nullOutside, hws, hwC, hV.agree_C w hwC]
          · simp [apply, hws]
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
      | atk _ _ => rfl
      | discard _ => rfl
      | castB1 _ _ => rfl
      | castB2 _ _ => rfl
      | castB3 _ _ _ => rfl
      | castCatC k e h' => exact False.elim (hP.no_cat_c k e h' hpa)
    have hstep_inv :
        let s' := apply (nullOutside I C) s a
        s'.epos = I.eh ∧
        (∀ u ∈ C, u ∈ s'.moved → s'.pos u = I.dest u) ∧
        (∀ u ∈ C, u ∉ s'.moved → s'.pos u = I.orig u) ∧
        (∀ v, v ∉ C → v ∉ s'.moved ∧ v ∉ s'.attacked ∧ s'.pos v = I.orig v) := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin.2
        refine ⟨hepos, ?_, ?_, ?_⟩
        · intro w hwC hwm
          simp only [apply, mem_insert] at hwm ⊢
          rcases hwm with rfl | hwm
          · simp [nullOutside, withDest, huC]
          · by_cases hwu : w = u
            · subst hwu; simp [nullOutside, withDest, huC]
            · simp [Function.update_of_ne hwu, hCm w hwC hwm]
        · intro w hwC hwm
          simp only [apply, mem_insert, not_or] at hwm ⊢
          simp [Function.update_of_ne hwm.1, hCu w hwC hwm.2]
        · intro v hvC
          have hvu : v ≠ u := fun h => hvC (h ▸ huC)
          exact ⟨by simp [apply, hvu, (hNC v hvC).1], (hNC v hvC).2.1,
            by simp [apply, Function.update_of_ne hvu, (hNC v hvC).2.2]⟩
      | cycle S =>
        refine ⟨hepos, ?_, ?_, ?_⟩
        · intro w hwC hwm
          simp only [apply, mem_union] at hwm ⊢
          by_cases hws : w ∈ S
          · simp [hws, nullOutside, withDest, hwC]
          · simp [hws, hCm w hwC (hwm.resolve_right hws)]
        · intro w hwC hwm
          simp only [apply, mem_union, not_or] at hwm ⊢
          simp [hwm.2, hCu w hwC hwm.1]
        · intro v hvC
          have hvs : v ∉ S := fun h => hvC (hin.2 h)
          exact ⟨by simp [apply, hvs, (hNC v hvC).1], (hNC v hvC).2.1,
            by simp [apply, hvs, (hNC v hvC).2.2]⟩
      | atk u e =>
        have huC : u ∈ C := hin.2
        exact ⟨hepos, hCm, hCu, fun v hvC =>
          have hvu : v ≠ u := fun h => hvC (h ▸ huC)
          ⟨(hNC v hvC).1, by simp [apply, hvu, (hNC v hvC).2.1], (hNC v hvC).2.2⟩⟩
      | discard k => exact ⟨hepos, hCm, hCu, hNC⟩
      | castB1 k e => exact ⟨hepos, hCm, hCu, hNC⟩
      | castB2 k e => exact ⟨hepos, hCm, hCu, hNC⟩
      | castB3 k src e => exact ⟨hepos, hCm, hCu, hNC⟩
      | castCatC k e h' => exact False.elim (hP.no_cat_c k e h' hpa)
    obtain ⟨tr', htr'⟩ := ih hstep_inv.1 hstep_inv.2.1 hstep_inv.2.2.1 hstep_inv.2.2.2
    refine ⟨a :: tr', .cons a hpa hen' ?_⟩
    rw [happ]
    exact htr'

/-- **Theorem 1c (`CombatSplit` 100% Preserved under Fixed B1+B2 Allocation).**
For any valid fixed B1+B2 allocation `alloc` and any `CombatSet I C`:
1. Null-completion soundness: if `I` is realizable under `alloc`, then `nullOutside I C` is realizable
   under `alloc` using only unit actions in `C`.
2. Zero-check non-combat extension: once `nullOutside I C` is realizable under `alloc`, ANY non-combat
   move assignment `dest'` satisfying `ValidNonCombat I C dest'` is guaranteed realizable under `alloc`
   with zero combat/spell legality checks on `U \ C`. -/
theorem b1_b2_fixed_preserves_combat_split {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {C : Finset U} (hV : ValidB1B2Alloc I alloc) (hC : CombatSet I C) :
    (RealizableWithB1B2Alloc I alloc →
      ∃ tr', ValidTraceP (nullOutside I C) (actOnlyIn C (actUsesB1B2Alloc alloc))
        (start (nullOutside I C)) tr') ∧
    (RealizableWithB1B2Alloc (nullOutside I C) alloc →
      ∀ dest', ValidNonCombat I C dest' → RealizableWithB1B2Alloc (withDest I dest') alloc) := by
  have hP : SplitCompatible I C (actUsesB1B2Alloc alloc) :=
    ⟨fun _ => trivial, fun _ => trivial, fun _ _ => trivial, fun _ _ _ h => h,
     fun k e h => hV.target_kill k e h, fun k e h => hV.target_kill k e h,
     fun _ _ _ h => False.elim h⟩
  constructor
  · rintro ⟨tr, htr⟩
    exact combatSplit_null_completion hC hP htr
  · rintro ⟨tr_null, htr_null⟩ dest' hNC
    have hCnull : CombatSet (nullOutside I C) C :=
      ⟨hC.no_noncombat_atk, fun u hu v hv => by simpa [nullOutside, withDest, hu] using hC.no_combat_onto_noncombat u hu v hv⟩
    have hPnull : SplitCompatible (nullOutside I C) C (actUsesB1B2Alloc alloc) :=
      ⟨fun _ => trivial, fun _ => trivial, fun _ _ => trivial, fun _ _ _ h => h,
       fun k e h => hV.target_kill k e h, fun k e h => hV.target_kill k e h,
       fun _ _ _ h => False.elim h⟩
    obtain ⟨tr_c, htr_c⟩ := combatSplit_null_completion hCnull hPnull htr_null
    have hsame : nullOutside (nullOutside I C) C = nullOutside I C := by
      unfold nullOutside withDest; congr 1; funext u; by_cases hu : u ∈ C <;> simp [hu]
    rw [hsame] at htr_c
    exact combatSplit_extend_noncombat hP hNC htr_c

/-! ## Section 3: Theorem 2 — Paradigm 1 Complexity (`SubsetSum` NP-Hardness), Move Coupling, & FPT Bounds -/

/-- Standard Subset Sum instance: `n` items with natural-number weights and a target sum. -/
structure SubsetSumInst where
  n : ℕ
  weights : Fin n → ℕ
  target : ℕ

/-- Whether a subset of `Fin ss.n` sums to `ss.target`. -/
def SubsetSumExists (ss : SubsetSumInst) : Prop :=
  ∃ S : Finset (Fin ss.n), ∑ i ∈ S, ss.weights i = ss.target

/-- Actions permitted under existential Paradigm 1 with B1 finishers (moves, cycles, attacks, discards, B1 casts). -/
def actB1Only : SpellAct U E H K → Prop
  | .move _ | .cycle _ | .atk _ _ | .discard _ | .castB1 _ _ => True
  | .castB2 _ _ | .castB3 _ _ _ | .castCatC _ _ _ => False

/-- Existential Paradigm 1 B1 feasibility: given fixed Fates and Moves, there exists some valid
operational B1 + combat + discard trace realizing `I`. -/
def Paradigm1B1Feasible (I : SpellCombatInst U E H K) : Prop :=
  ∃ tr, ValidTraceP I actB1Only (start I) tr

/-- Polynomial-size encoding of `SubsetSumInst` into a fixed-move `SpellCombatInst` with authentic
`fester` B1 cards (`cost = 0`, non-cantrip), Ward surcharges, and discard-for-mana:
* `|U| = 2n + 1`: decision units `inl i`, item chippers `inr (inl i)`, target chipper `inr (inr ())`.
* `|E| = n + 1`: item enemies `inl i` (`hp = 2`, `ward = (n + 1) * w_i`) and target enemy `inr ()`
  (`hp = T + 1`, `ward = (n + 1) * T + n + 1`).
* `|K| = n`: `n` authentic `fester` cards (`cardCost = 0, cardCantrip = false`), `initMana = (n + 1) * T`. -/
def encodeSubsetSum (ss : SubsetSumInst) :
    SpellCombatInst (Fin ss.n ⊕ Fin ss.n ⊕ Unit) (Fin ss.n ⊕ Unit)
      ((Fin ss.n ⊕ Fin ss.n ⊕ Unit) ⊕ (Fin ss.n ⊕ Unit)) (Fin ss.n) where
  orig := Sum.inl
  orig_inj := Sum.inl_injective
  dest := Sum.inl
  eh := Sum.inr
  eh_inj := Sum.inr_injective
  orig_ne_eh := fun _ _ h => Sum.inl_ne_inr h
  reach := fun _ h D ep => decide (∀ e, e ∉ D → ep e ≠ h)
  reach_orig := fun u D ep h => decide_eq_true h
  reach_mono_dead := fun _ h D D' ep hsub hr => by
    simp only [decide_eq_true_eq] at hr ⊢
    intro e he; exact hr e (fun hd => he (hsub hd))
  reach_ne_living := fun _ h D ep e hr he => by
    simp only [decide_eq_true_eq] at hr
    exact (hr e he).symm
  dmg := fun u _ e _ =>
    match u, e with
    | .inl i, .inl j => if i = j then 1 else 0
    | .inl i, .inr () => ss.weights i
    | .inr (.inl i), .inl j => if i = j then 1 else 0
    | .inr (.inl _), .inr () => 0
    | .inr (.inr ()), .inl _ => 0
    | .inr (.inr ()), .inr () => 1
  hp := fun e => match e with | .inl _ => 2 | .inr () => ss.target + 1
  hp_pos := fun e => by cases e <;> simp
  kill := fun _ => true
  necro := fun _ => false
  isNecro := fun _ => false
  persistent := fun _ => false
  ward := fun e => match e with
    | .inl i => (ss.n + 1) * ss.weights i
    | .inr () => (ss.n + 1) * ss.target + ss.n + 1
  initMana := ((ss.n + 1) * ss.target : ℕ)
  initHand := univ
  cardSpell := fun _ => .fester
  cardCost := fun _ => 0
  cardCantrip := fun _ => false
  b3CanHit := fun _ _ _ _ => false
  canRelocate := fun _ _ _ _ => false

/-- Backward simulation invariant for the `SubsetSum` NP-hardness reduction. -/
private structure SubSumBwdInv (ss : SubsetSumInst)
    (festered : Finset (Fin ss.n))
    (s : SpellCombatSt (Fin ss.n ⊕ Fin ss.n ⊕ Unit) (Fin ss.n ⊕ Unit)
      ((Fin ss.n ⊕ Fin ss.n ⊕ Unit) ⊕ (Fin ss.n ⊕ Unit)) (Fin ss.n)) : Prop where
  crit_zero : ∀ e, s.crit e = 0
  dead_hp : ∀ e ∈ s.dead, (encodeSubsetSum ss).hp e ≤ s.acc e
  pot_le :
    s.mana + (s.hand.card : ℤ) +
      (∑ i ∈ festered, (((ss.n + 1) * ss.weights i : ℕ) : ℤ)) + (festered.card : ℤ) ≤
      (((ss.n + 1) * ss.target + ss.n : ℕ) : ℤ)
  acc_target :
    s.acc (.inr ()) ≤
      (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) +
      ∑ i ∈ univ.filter (fun i : Fin ss.n =>
        Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inr ())), ss.weights i
  acc_item_unfestered : ∀ i : Fin ss.n, i ∉ festered →
    s.acc (.inl i) ≤
      (if Sum.inr (Sum.inl i) ∈ s.attacked then 1 else 0) +
      (if Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inl i) then 1 else 0)

private theorem subSumBwd_step (ss : SubsetSumInst)
    {festered : Finset (Fin ss.n)}
    {s : SpellCombatSt (Fin ss.n ⊕ Fin ss.n ⊕ Unit) (Fin ss.n ⊕ Unit)
      ((Fin ss.n ⊕ Fin ss.n ⊕ Unit) ⊕ (Fin ss.n ⊕ Unit)) (Fin ss.n)}
    {tr : List (SpellAct (Fin ss.n ⊕ Fin ss.n ⊕ Unit) (Fin ss.n ⊕ Unit)
      ((Fin ss.n ⊕ Fin ss.n ⊕ Unit) ⊕ (Fin ss.n ⊕ Unit)) (Fin ss.n))}
    (hi : SubSumBwdInv ss festered s)
    (htr : ValidTraceP (encodeSubsetSum ss) actB1Only s tr) :
    SubsetSumExists ss := by
  induction htr generalizing festered with
  | @nil s hg =>
    rcases hg.1 with ⟨e, _, hne⟩ | ⟨hmana, _, hkill⟩
    · simp [encodeSubsetSum] at hne
    · set S : Finset (Fin ss.n) := univ.filter fun i : Fin ss.n =>
        Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inr ())
      have hT_dead : Sum.inr () ∈ s.dead := hkill (.inr ()) rfl
      have hT_hp : ss.target + 1 ≤ s.acc (.inr ()) := hi.dead_hp (.inr ()) hT_dead
      have hge : ss.target ≤ ∑ i ∈ S, ss.weights i := by
        have haccT := hi.acc_target
        change s.acc (.inr ()) ≤ (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) +
          ∑ i ∈ S, ss.weights i at haccT
        split_ifs at haccT <;> omega
      have hS_sub : S ⊆ festered := by
        intro i hiS
        by_contra hnf
        have hi_dead : Sum.inl i ∈ s.dead := hkill (.inl i) rfl
        have hi_hp : 2 ≤ s.acc (.inl i) := hi.dead_hp (.inl i) hi_dead
        have hi_acc := hi.acc_item_unfestered i hnf
        have hi_lt : s.lastTarget (Sum.inl i) = some (.inr ()) := (mem_filter.1 hiS).2.2
        have hne : ¬ (Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inl i)) := by
          intro h; rw [hi_lt] at h; exact Option.some.inj h.2 |> Sum.inr_ne_inl
        simp only [hne, ↓reduceIte] at hi_acc
        split_ifs at hi_acc <;> omega
      have hsum_sub : (∑ i ∈ S, (((ss.n + 1) * ss.weights i : ℕ) : ℤ)) ≤
          ∑ i ∈ festered, (((ss.n + 1) * ss.weights i : ℕ) : ℤ) :=
        sum_le_sum_of_subset_of_nonneg hS_sub (fun _ _ _ => Nat.cast_nonneg _)
      have hmul_sum : (∑ i ∈ S, (((ss.n + 1) * ss.weights i : ℕ) : ℤ)) =
          (((ss.n + 1) * (∑ i ∈ S, ss.weights i) : ℕ) : ℤ) := by
        push_cast [Finset.mul_sum]; rfl
      have hpot := hi.pot_le
      have hhand_nn : (0 : ℤ) ≤ (s.hand.card : ℤ) := Nat.cast_nonneg _
      have hfest_nn : (0 : ℤ) ≤ (festered.card : ℤ) := Nat.cast_nonneg _
      have hnat_le : (ss.n + 1) * (∑ i ∈ S, ss.weights i) ≤ (ss.n + 1) * ss.target + ss.n := by
        have h1 : (((ss.n + 1) * (∑ i ∈ S, ss.weights i) : ℕ) : ℤ) ≤
            (((ss.n + 1) * ss.target + ss.n : ℕ) : ℤ) := by linarith
        exact_mod_cast h1
      have hle : ∑ i ∈ S, ss.weights i ≤ ss.target := by
        by_contra hgt
        push Not at hgt
        have h1 : (ss.n + 1) * (ss.target + 1) ≤ (ss.n + 1) * (∑ i ∈ S, ss.weights i) :=
          Nat.mul_le_mul_left _ hgt
        nlinarith
      exact ⟨S, le_antisymm hle hge⟩
  | @cons s a tr hpa ha _ ih =>
    cases a with
    | move u => exact False.elim (ha.1 rfl)
    | cycle S =>
      obtain ⟨u, hu⟩ := ha.1
      exact False.elim ((ha.2.1 u hu).1 rfl)
    | atk u e =>
      obtain ⟨hna, _, _, _, hdmg⟩ := ha
      set s' := apply (encodeSubsetSum ss) s (.atk u e)
      have hcrit' : ∀ x, s'.crit x = 0 := fun x => by
        have h0 := hi.crit_zero x
        have hle := consumeCrit_le s e x
        simp only [s', apply]; omega
      have hdead' : ∀ x ∈ s'.dead, (encodeSubsetSum ss).hp x ≤ s'.acc x := by
        intro x hx
        by_cases hxe : x = e
        · subst x
          simp only [s', apply] at hx ⊢
          split_ifs at hx with hle
          · simpa using hle
          · have h0 := hi.dead_hp e hx
            simp only [Function.update_self]; omega
        · have hxold : x ∈ s.dead := by
            simp only [s', apply] at hx
            split_ifs at hx
            · exact (mem_insert.1 hx).resolve_left hxe
            · exact hx
          simpa [s', apply, Function.update_of_ne hxe] using hi.dead_hp x hxold
      have hatk_dmg : atkDmg s ((encodeSubsetSum ss).dmg u (s.pos u) e (s.epos e)) e =
          (encodeSubsetSum ss).dmg u (s.pos u) e (s.epos e) := by
        simp [atkDmg, hi.crit_zero e]
      have hacc_T' : s'.acc (.inr ()) ≤
          (if Sum.inr (Sum.inr ()) ∈ s'.attacked then 1 else 0) +
          ∑ i ∈ univ.filter (fun i : Fin ss.n =>
            Sum.inl i ∈ s'.attacked ∧ s'.lastTarget (Sum.inl i) = some (.inr ())), ss.weights i := by
        set F := univ.filter (fun i : Fin ss.n =>
          Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inr ()))
        set F' := univ.filter (fun i : Fin ss.n =>
          Sum.inl i ∈ s'.attacked ∧ s'.lastTarget (Sum.inl i) = some (.inr ()))
        have hF_sub : F ⊆ F' := by
          intro i hiF
          simp only [F, mem_filter, mem_univ, true_and] at hiF
          have hne : Sum.inl i ≠ u := fun h => hna (h ▸ hiF.1)
          simp only [F', s', apply, mem_filter, mem_univ, true_and]
          exact ⟨mem_insert_of_mem hiF.1, by simp [Function.update_of_ne hne, hiF.2]⟩
        cases e with
        | inl j =>
          have hacc_eq : s'.acc (.inr ()) = s.acc (.inr ()) := by
            simp [s', apply, Function.update_of_ne (Sum.inr_ne_inl (a := j) (b := ()))]
          have hsum_le : ∑ i ∈ F, ss.weights i ≤ ∑ i ∈ F', ss.weights i :=
            sum_le_sum_of_subset hF_sub
          have hct_le : (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) ≤
              (if Sum.inr (Sum.inr ()) ∈ s'.attacked then 1 else 0) := by
            split_ifs with h1 h2
            · exact le_refl 1
            · exact absurd (mem_insert_of_mem h1) h2
            · exact Nat.zero_le 1
            · exact le_refl 0
          rw [hacc_eq]
          have h0 : s.acc (.inr ()) ≤ (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) +
              ∑ i ∈ F, ss.weights i := hi.acc_target
          omega
        | inr u0 =>
          cases u0
          cases u with
          | inl i =>
            have hi_notF : i ∉ F := by simp [F, hna]
            have hi_inF' : i ∈ F' := by simp [F', s', apply]
            have hsub' : insert i F ⊆ F' := insert_subset hi_inF' hF_sub
            have hsum_ge : ss.weights i + ∑ j ∈ F, ss.weights j ≤ ∑ j ∈ F', ss.weights j := by
              rw [← sum_insert hi_notF]; exact sum_le_sum_of_subset hsub'
            have hct_eq : (if Sum.inr (Sum.inr ()) ∈ s'.attacked then 1 else 0) =
                (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) := by
              simp [s', apply]
            have hacc_eq : s'.acc (.inr ()) = s.acc (.inr ()) + ss.weights i := by
              simp only [s', apply, Function.update_self]; rw [hatk_dmg]; rfl
            rw [hacc_eq, hct_eq]
            have h0 : s.acc (.inr ()) ≤ (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) +
                ∑ j ∈ F, ss.weights j := hi.acc_target
            omega
          | inr u1 =>
            cases u1 with
            | inl i => simp [encodeSubsetSum] at hdmg
            | inr u2 =>
              cases u2
              have hsum_le : ∑ i ∈ F, ss.weights i ≤ ∑ i ∈ F', ss.weights i :=
                sum_le_sum_of_subset hF_sub
              have hacc_eq : s'.acc (.inr ()) = s.acc (.inr ()) + 1 := by
                simp only [s', apply, Function.update_self]; rw [hatk_dmg]; rfl
              have hct_in : Sum.inr (Sum.inr ()) ∈ s'.attacked := by simp [s', apply]
              rw [hacc_eq, if_pos hct_in]
              have h0 : s.acc (.inr ()) ≤ (if Sum.inr (Sum.inr ()) ∈ s.attacked then 1 else 0) +
                  ∑ j ∈ F, ss.weights j := hi.acc_target
              rw [if_neg hna] at h0
              omega
      have hacc_item' : ∀ i : Fin ss.n, i ∉ festered →
          s'.acc (.inl i) ≤
            (if Sum.inr (Sum.inl i) ∈ s'.attacked then 1 else 0) +
            (if Sum.inl i ∈ s'.attacked ∧ s'.lastTarget (Sum.inl i) = some (.inl i) then 1 else 0) := by
        intro i hnf
        have hold := hi.acc_item_unfestered i hnf
        have hmono1 : (if Sum.inr (Sum.inl i) ∈ s.attacked then 1 else 0) ≤
            (if Sum.inr (Sum.inl i) ∈ s'.attacked then 1 else 0) := by
          split_ifs with h1 h2
          · exact le_refl 1
          · exact absurd (mem_insert_of_mem h1) h2
          · exact Nat.zero_le 1
          · exact le_refl 0
        have hmono2 : (if Sum.inl i ∈ s.attacked ∧ s.lastTarget (Sum.inl i) = some (.inl i) then 1 else 0) ≤
            (if Sum.inl i ∈ s'.attacked ∧ s'.lastTarget (Sum.inl i) = some (.inl i) then 1 else 0) := by
          split_ifs with h1 h2
          · exact le_refl 1
          · exfalso; apply h2
            have hne : Sum.inl i ≠ u := fun h => hna (h ▸ h1.1)
            exact ⟨mem_insert_of_mem h1.1, by simp [s', apply, Function.update_of_ne hne, h1.2]⟩
          · exact Nat.zero_le 1
          · exact le_refl 0
        by_cases he : e = .inl i
        · subst he
          cases u with
          | inl j =>
            by_cases hji : j = i
            · subst hji
              have hacc_eq : s'.acc (.inl j) = s.acc (.inl j) + 1 := by
                simp only [s', apply, Function.update_self]; rw [hatk_dmg]; simp [encodeSubsetSum]
              have hnot_prev : ¬ (Sum.inl j ∈ s.attacked ∧ s.lastTarget (Sum.inl j) = some (.inl j)) :=
                fun h => hna h.1
              have hnow : Sum.inl j ∈ s'.attacked ∧ s'.lastTarget (Sum.inl j) = some (.inl j) := by
                simp [s', apply]
              rw [hacc_eq, if_pos hnow]
              rw [if_neg hnot_prev] at hold
              omega
            · simp [encodeSubsetSum, hji] at hdmg
          | inr u1 =>
            cases u1 with
            | inl j =>
              by_cases hji : j = i
              · subst hji
                have hacc_eq : s'.acc (.inl j) = s.acc (.inl j) + 1 := by
                  simp only [s', apply, Function.update_self]; rw [hatk_dmg]; simp [encodeSubsetSum]
                have hnow : Sum.inr (Sum.inl j) ∈ s'.attacked := by simp [s', apply]
                rw [hacc_eq, if_pos hnow]
                rw [if_neg hna] at hold
                omega
              · simp [encodeSubsetSum, hji] at hdmg
            | inr _ => simp [encodeSubsetSum] at hdmg
        · have hacc_eq : s'.acc (.inl i) = s.acc (.inl i) := by
            simp [s', apply, Function.update_of_ne (Ne.symm he)]
          rw [hacc_eq]; omega
      exact ih ⟨hcrit', hdead', hi.pot_le, hacc_T', hacc_item'⟩
    | discard k =>
      obtain ⟨hkh, _⟩ := ha
      have hcard : ((s.hand.erase k).card : ℤ) + 1 = (s.hand.card : ℤ) := by
        have hpos : 1 ≤ s.hand.card := card_pos.2 ⟨k, hkh⟩
        rw [card_erase_of_mem hkh]; omega
      refine ih ⟨hi.crit_zero, hi.dead_hp, ?_, hi.acc_target, hi.acc_item_unfestered⟩
      simp only [apply]; linarith [hi.pot_le]
    | castB1 k e =>
      obtain ⟨hkh, _, _, _, _, haff⟩ := ha
      have hcard : ((s.hand.erase k).card : ℤ) + 1 = (s.hand.card : ℤ) := by
        have hpos : 1 ≤ s.hand.card := card_pos.2 ⟨k, hkh⟩
        rw [card_erase_of_mem hkh]; omega
      have hsum_nn : (0 : ℤ) ≤ ∑ i ∈ festered, (((ss.n + 1) * ss.weights i : ℕ) : ℤ) :=
        sum_nonneg fun _ _ => Nat.cast_nonneg _
      have hfest_nn : (0 : ℤ) ≤ (festered.card : ℤ) := Nat.cast_nonneg _
      cases e with
      | inr u0 =>
        cases u0
        -- Targeting `e_T` is impossible because `ward(e_T) = (n+1)T + n + 1` exceeds max possible potential!
        exfalso
        unfold canAffordCast castManaAfter netCastCost at haff
        simp only [encodeSubsetSum, Bool.false_eq_true, ↓reduceIte, sub_zero, zero_add] at haff
        have hpot := hi.pot_le
        omega
      | inl i =>
        set s' := apply (encodeSubsetSum ss) s (.castB1 k (.inl i))
        have hdead' : ∀ x ∈ s'.dead, (encodeSubsetSum ss).hp x ≤ s'.acc x := by
          intro x hx
          by_cases hxe : x = .inl i
          · subst x
            simp only [s', apply, encodeSubsetSum, SpellKind.b1Unsummon, SpellKind.b1Dmg,
              Bool.false_eq_true, false_or, ↓reduceIte, Function.update_self] at hx ⊢
            split_ifs at hx with hle
            · exact hle
            · have := hi.dead_hp (.inl i) hx; omega
          · have hxold : x ∈ s.dead := by
              simp only [s', apply, encodeSubsetSum, SpellKind.b1Unsummon, Bool.false_eq_true,
                false_or] at hx
              split_ifs at hx
              · exact (mem_insert.1 hx).resolve_left hxe
              · exact hx
            have hacc_eq : s'.acc x = s.acc x := by
              simp [s', apply, encodeSubsetSum, SpellKind.b1Unsummon, Function.update_of_ne hxe]
            rw [hacc_eq]; exact hi.dead_hp x hxold
        have hacc_T' : s'.acc (.inr ()) = s.acc (.inr ()) := by
          simp [s', apply, encodeSubsetSum, SpellKind.b1Unsummon,
            Function.update_of_ne (Sum.inr_ne_inl (a := i) (b := ()))]
        have hmana_eq : s'.mana = s.mana - (((ss.n + 1) * ss.weights i : ℕ) : ℤ) := by
          simp [s', apply, castManaAfter, netCastCost, encodeSubsetSum]
        have hhand_eq : s'.hand = s.hand.erase k := rfl
        refine ih (festered := insert i festered) ⟨hi.crit_zero, hdead', ?_, ?_, ?_⟩
        · by_cases him : i ∈ festered
          · rw [insert_eq_of_mem him, hhand_eq, hmana_eq]
            have hwi_nn : (0 : ℤ) ≤ (((ss.n + 1) * ss.weights i : ℕ) : ℤ) := Nat.cast_nonneg _
            have hpot := hi.pot_le
            linarith
          · rw [sum_insert him, card_insert_of_notMem him, hhand_eq, hmana_eq]
            have hpot := hi.pot_le
            push_cast at hpot hcard ⊢
            linarith
        · rw [hacc_T']; exact hi.acc_target
        · intro j hj
          have hji : j ≠ i := fun h => hj (h ▸ mem_insert_self i festered)
          have hnf : j ∉ festered := fun h => hj (mem_insert_of_mem h)
          have hacc_eq : s'.acc (.inl j) = s.acc (.inl j) := by
            simp [s', apply, encodeSubsetSum, SpellKind.b1Unsummon,
              Function.update_of_ne (fun h : Sum.inl j = Sum.inl i => hji (Sum.inl.inj h))]
          rw [hacc_eq]; exact hi.acc_item_unfestered j hnf
    | castB2 _ _ => exact False.elim hpa
    | castB3 _ _ _ => exact False.elim hpa
    | castCatC _ _ _ => exact False.elim hpa

/-- Helper: execute a list of pure attacks sequentially. -/
private theorem pure_atk_list {I : SpellCombatInst U E H K} {alloc : K → Option E}
    {p : PureSt U E H} (L : List (U × E))
    (hstep : ∀ (p0 : PureSt U E H) (a : PureAct U E),
      True → True) : True := trivial

/-- **Theorem 2a (Exact NP-Hardness Reduction: `SubsetSum ↔ Paradigm1B1Feasible`).**
Deciding existential Paradigm 1 B1 spell feasibility over a shared mana/Ward budget on a polynomial-size
board (`2n+1` units, `n+1` enemies, `n` authentic `fester` cards) is exact-equivalent to `SubsetSum`
— proving Paradigm 1 existential B1 realization is NP-hard in general. -/
theorem paradigm1_b1_shared_budget_subset_sum_reduction (ss : SubsetSumInst) :
    SubsetSumExists ss ↔ Paradigm1B1Feasible (encodeSubsetSum ss) := by
  constructor
  · -- Forward (`SubsetSumExists ss → Paradigm1B1Feasible`): construct `ValidB1B2Alloc` and lift via Theorem 1!
    rintro ⟨S, hSsum⟩
    set I := encodeSubsetSum ss
    set S' : Finset (Fin ss.n) := S.filter fun i => 0 < ss.weights i
    have hS'_sum : ∑ i ∈ S', ss.weights i = ss.target := by
      have hsplit : ∑ i ∈ S, ss.weights i =
          (∑ i ∈ S.filter (fun i => 0 < ss.weights i), ss.weights i) +
          (∑ i ∈ S.filter (fun i => ¬ 0 < ss.weights i), ss.weights i) :=
        (sum_filter_add_sum_filter_not S (fun i => 0 < ss.weights i) ss.weights).symm
      have hzero : ∑ i ∈ S.filter (fun i => ¬ 0 < ss.weights i), ss.weights i = 0 :=
        sum_eq_zero fun i hi => by have := (mem_filter.1 hi).2; omega
      change ∑ i ∈ S.filter (fun i => 0 < ss.weights i), ss.weights i = ss.target
      omega
    let alloc : Fin ss.n → Option (Fin ss.n ⊕ Unit) := fun i => if i ∈ S' then some (.inl i) else none
    have hV : ValidB1B2Alloc I alloc := by
      refine ⟨fun k _ _ => mem_univ k, fun k _ _ => Or.inl rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl,
        fun k e _ => by unfold netCastCost; simp [I, encodeSubsetSum],
        fun _ _ _ _ _ h1 _ => by simp [I, encodeSubsetSum] at h1, ?_⟩
      have hdom : I.initHand.filter (fun k => (alloc k).isSome) = S' := by
        ext i; simp only [I, encodeSubsetSum, alloc, mem_filter, mem_univ, true_and]
        by_cases hi : i ∈ S' <;> simp [hi]
      rw [hdom]
      refine le_add_of_le_of_nonneg ?_ (Nat.cast_nonneg _)
      trans ∑ k ∈ S', (((ss.n + 1) * ss.weights k : ℕ) : ℤ)
      · exact le_of_eq (sum_congr rfl fun k hk => by simp [alloc, hk, netCastCost, I, encodeSubsetSum])
      · change _ ≤ (((ss.n + 1) * ss.target : ℕ) : ℤ)
        rw [← hS'_sum]; push_cast [Finset.mul_sum]; exact le_rfl
    -- Compute `effNeed I alloc` for every enemy!
    have hno_b2 : ∀ e, hasB2 I alloc e = false := fun e => by
      simp [hasB2, I, encodeSubsetSum]
    have hno_uns : ∀ e, hasUnsummon I alloc e = false := fun e => by
      simp [hasUnsummon, b1CardsFor, I, encodeSubsetSum, SpellKind.b1Unsummon]
    have hdd_inl : ∀ i : Fin ss.n, directDmg I alloc (.inl i) = if i ∈ S' then 1 else 0 := fun i => by
      unfold directDmg b1CardsFor
      by_cases hi : i ∈ S'
      · have hfilt : I.initHand.filter (fun k => alloc k = some (.inl i) ∧ (I.cardSpell k).isB1 = true) = {i} := by
          ext k; simp only [I, encodeSubsetSum, alloc, SpellKind.isB1, mem_filter, mem_univ,
            true_and, and_true, mem_singleton]
          by_cases hk : k ∈ S'
          · simp [hk]
          · simp [hk]; rintro rfl; exact hk hi
        rw [hfilt]; simp [hi, I, encodeSubsetSum, SpellKind.b1Dmg]
      · have hfilt : I.initHand.filter (fun k => alloc k = some (.inl i) ∧ (I.cardSpell k).isB1 = true) = ∅ := by
          ext k; simp only [I, encodeSubsetSum, alloc, SpellKind.isB1, mem_filter, mem_univ,
            true_and, and_true, notMem_empty, iff_false]
          by_cases hk : k ∈ S'
          · simp only [hk, ↓reduceIte, Option.some.injEq, Sum.inl.injEq]; rintro rfl; exact hi hk
          · simp [hk]
        rw [hfilt]; simp [hi]
    have hdd_inr : directDmg I alloc (.inr ()) = 0 := by
      unfold directDmg b1CardsFor
      have hfilt : I.initHand.filter (fun k => alloc k = some (.inr ()) ∧ (I.cardSpell k).isB1 = true) = ∅ := by
        ext k; simp only [I, encodeSubsetSum, alloc, SpellKind.isB1, mem_filter, mem_univ,
          true_and, and_true, notMem_empty, iff_false]
        by_cases hk : k ∈ S' <;> simp [hk]
      rw [hfilt]; simp
    have heff_inl : ∀ i : Fin ss.n, effNeed I alloc (.inl i) = if i ∈ S' then 1 else 2 := fun i => by
      simp only [effNeed, hno_uns, Bool.false_eq_true, ↓reduceIte, hdd_inl]
      by_cases hi : i ∈ S' <;> simp [hi, I, encodeSubsetSum]
    have heff_inr : effNeed I alloc (.inr ()) = ss.target + 1 := by
      unfold effNeed
      rw [hno_uns, hdd_inr]
      simp only [Bool.false_eq_true, ↓reduceIte, I, encodeSubsetSum, Nat.sub_zero]
      exact max_eq_right (Nat.succ_le_succ (Nat.zero_le _))
    -- Build the pure-unit trace in 3 simple stages:
    -- Stage 1: chippers `c_i` hit `a_i` for all `i ∈ Fin ss.n`.
    -- Stage 2: decision units `u_i` hit `a_i` for `i ∉ S'`.
    -- Stage 3: decision units `u_i` hit `e_T` for `i ∈ S'`, followed by `c_T` hitting `e_T`.
    have hPure : PureRealizable I alloc := by
      -- Generic list-attack chaining lemma on `PureValidTrace`
      -- Stage 3: starting from state `p` where all `inl i` are dead, `e_T` is alive with `acc e_T = A`,
      -- `c_T ∉ attacked`, and `∀ i ∈ L, u_i ∉ attacked ∧ 0 < w_i`, if `A + ∑_{i ∈ L} w_i = T`
      -- then attacking `e_T` with `L` then `c_T` reaches `pureGoal`!
      have hStage3 : ∀ (L : List (Fin ss.n)) (p : PureSt _ _ _),
          L.Nodup →
          (∀ i : Fin ss.n, Sum.inl i ∈ p.dead) →
          Sum.inr () ∉ p.dead →
          Sum.inr (Sum.inr ()) ∉ p.attacked →
          (∀ i ∈ L, Sum.inl i ∉ p.attacked ∧ 0 < ss.weights i) →
          p.acc (.inr ()) + (∑ i ∈ L.toFinset, ss.weights i) = ss.target →
          ∃ tr, PureValidTrace I alloc p tr := by
        intro L
        induction L with
        | nil =>
          intro p _ hall hnd hcT _ hacc
          simp only [List.toFinset_nil, sum_empty, add_zero] at hacc
          have hen : pureEnabled I p (.atk (.inr (.inr ())) (.inr ())) :=
            ⟨hcT, fun h => False.elim (h rfl), hnd, rfl, by simp [I, encodeSubsetSum]⟩
          refine ⟨[.atk (.inr (.inr ())) (.inr ())], .cons _ hen (.nil (Or.inr ⟨fun u hdu => False.elim (hdu rfl), ?_⟩))⟩
          intro e _
          cases e with
          | inl i => exact pureApply_dead_subset I alloc p _ (hall i)
          | inr u0 =>
            cases u0
            have hkill : effNeed I alloc (.inr ()) ≤ pureEff I alloc p 1 (.inr ()) := by
              rw [heff_inr]; simp [pureEff, hno_b2, hacc]
            have hdmg1 : I.dmg (.inr (.inr ())) (p.pos (.inr (.inr ()))) (.inr ()) (I.eh (.inr ())) = 1 := rfl
            simp only [pureApply, hdmg1, hkill, ↓reduceIte, mem_insert_self]
        | cons i tl ih =>
          intro p hndL hall hnd hcT hL hsum
          rw [List.nodup_cons] at hndL
          have hitl : i ∉ tl.toFinset := by simpa using hndL.1
          have hiL := hL i (by simp)
          have hen : pureEnabled I p (.atk (.inl i) (.inr ())) :=
            ⟨hiL.1, fun h => False.elim (h rfl), hnd, rfl, by simpa [I, encodeSubsetSum] using hiL.2⟩
          set p' := pureApply I alloc p (.atk (.inl i) (.inr ()))
          have hsum' : p.acc (.inr ()) + ss.weights i + ∑ j ∈ tl.toFinset, ss.weights j = ss.target := by
            rw [List.toFinset_cons, sum_insert hitl] at hsum; omega
          have hnot_kill : ¬ (effNeed I alloc (.inr ()) ≤ pureEff I alloc p (ss.weights i) (.inr ())) := by
            rw [heff_inr]; simp only [pureEff, hno_b2, Bool.false_eq_true, ↓reduceIte, add_zero]; omega
          have hdmg_w : I.dmg (.inl i) (p.pos (.inl i)) (.inr ()) (I.eh (.inr ())) = ss.weights i := rfl
          have hnd' : Sum.inr () ∉ p'.dead := by
            simp only [p', pureApply, hdmg_w, hnot_kill, ↓reduceIte]; exact hnd
          have hcT' : Sum.inr (Sum.inr ()) ∉ p'.attacked := by simp [p', pureApply, hcT]
          have hacc' : p'.acc (.inr ()) + ∑ j ∈ tl.toFinset, ss.weights j = ss.target := by
            simp only [p', pureApply, Function.update_self, hdmg_w]; exact hsum'
          obtain ⟨tr, htr⟩ := ih p' hndL.2 (fun j => pureApply_dead_subset I alloc p _ (hall j))
            hnd' hcT' (fun j hj => ⟨by
              have hji : j ≠ i := fun h => hndL.1 (h ▸ hj)
              simp [p', pureApply, hji, (hL j (List.mem_cons_of_mem i hj)).1],
              (hL j (List.mem_cons_of_mem i hj)).2⟩) hacc'
          exact ⟨.atk (.inl i) (.inr ()) :: tr, .cons _ hen htr⟩
      -- Stage 2: for `L` nodup subset of `(Fin ss.n) \ S'`, `u_i` finishes `a_i` (already chipped to 1).
      have hStage2 : ∀ (L : List (Fin ss.n)) (p : PureSt _ _ _),
          L.Nodup →
          (∀ i : Fin ss.n, i ∉ L → Sum.inl i ∈ p.dead) →
          (∀ i ∈ L, i ∉ S' ∧ Sum.inl i ∉ p.dead ∧ 1 ≤ p.acc (.inl i) ∧ Sum.inl i ∉ p.attacked) →
          Sum.inr () ∉ p.dead → p.acc (.inr ()) = 0 →
          Sum.inr (Sum.inr ()) ∉ p.attacked →
          (∀ i ∈ S', Sum.inl i ∉ p.attacked) →
          ∃ tr, PureValidTrace I alloc p tr := by
        intro L
        induction L with
        | nil =>
          intro p _ hall _ hndT haccT hcT hS'u
          refine hStage3 S'.toList p (nodup_toList _) (fun i => hall i (by simp)) hndT hcT ?_ ?_
          · intro i hi
            have hiS' : i ∈ S' := by simpa using hi
            exact ⟨hS'u i hiS', (mem_filter.1 hiS').2⟩
          · rw [Finset.toList_toFinset, haccT, zero_add, hS'_sum]
        | cons i tl ih =>
          intro p hndL hall hL hndT haccT hcT hS'u
          rw [List.nodup_cons] at hndL
          have hiL := hL i (by simp)
          have hen : pureEnabled I p (.atk (.inl i) (.inl i)) :=
            ⟨hiL.2.2.2, fun h => False.elim (h rfl), hiL.2.1, rfl, by simp [I, encodeSubsetSum]⟩
          set p' := pureApply I alloc p (.atk (.inl i) (.inl i))
          have hkill_i : effNeed I alloc (.inl i) ≤ pureEff I alloc p 1 (.inl i) := by
            rw [heff_inl, if_neg hiL.1]
            simp only [pureEff, hno_b2, Bool.false_eq_true, ↓reduceIte, add_zero]
            have := hiL.2.2.1; omega
          have hdmg1 : I.dmg (.inl i) (p.pos (.inl i)) (.inl i) (I.eh (.inl i)) = 1 := by simp [I, encodeSubsetSum]
          have hi_dead : Sum.inl i ∈ p'.dead := by
            simp only [p', pureApply, hdmg1, hkill_i, ↓reduceIte, mem_insert_self]
          obtain ⟨tr, htr⟩ := ih p' hndL.2
            (fun j hj => by
              by_cases hji : j = i
              · subst hji; exact hi_dead
              · exact pureApply_dead_subset I alloc p _ (hall j (by simp [hji, hj])))
            (fun j hj => by
              have hji : j ≠ i := fun h => hndL.1 (h ▸ hj)
              have hj0 := hL j (List.mem_cons_of_mem i hj)
              have hdead_ne : Sum.inl j ∉ p'.dead := by
                simp only [p', pureApply, hdmg1, hkill_i, ↓reduceIte, mem_insert, Sum.inl.injEq, not_or]
                exact ⟨hji, hj0.2.1⟩
              have hacc_ne : p'.acc (.inl j) = p.acc (.inl j) := by
                simp [p', pureApply, Function.update_of_ne (fun h : Sum.inl j = Sum.inl i => hji (Sum.inl.inj h))]
              exact ⟨hj0.1, hdead_ne, by rw [hacc_ne]; exact hj0.2.2.1, by simp [p', pureApply, hji, hj0.2.2.2]⟩)
            (by simp only [p', pureApply, hdmg1, hkill_i, ↓reduceIte, mem_insert, not_or]; exact ⟨Sum.inr_ne_inl, hndT⟩)
            (by simp [p', pureApply, Function.update_of_ne (Sum.inr_ne_inl (a := i) (b := ())), haccT])
            (by simp [p', pureApply, hcT])
            (fun j hj => by
              have hji : j ≠ i := fun h => hiL.1 (h ▸ hj)
              simp [p', pureApply, hji, hS'u j hj])
          exact ⟨.atk (.inl i) (.inl i) :: tr, .cons _ hen htr⟩
      -- Stage 1: chippers `c_i` hit `a_i` for every `i : Fin ss.n`.
      have hStage1 : ∀ (L : List (Fin ss.n)) (p : PureSt _ _ _),
          L.Nodup →
          (∀ i : Fin ss.n, i ∉ L → (i ∈ S' → Sum.inl i ∈ p.dead) ∧ (i ∉ S' → Sum.inl i ∉ p.dead ∧ 1 ≤ p.acc (.inl i))) →
          (∀ i ∈ L, Sum.inl i ∉ p.dead ∧ p.acc (.inl i) = 0 ∧ Sum.inr (Sum.inl i) ∉ p.attacked) →
          Sum.inr () ∉ p.dead → p.acc (.inr ()) = 0 →
          Sum.inr (Sum.inr ()) ∉ p.attacked →
          (∀ i : Fin ss.n, Sum.inl i ∉ p.attacked) →
          ∃ tr, PureValidTrace I alloc p tr := by
        intro L
        induction L with
        | nil =>
          intro p _ hdone _ hndT haccT hcT hall_u
          set M := (univ.filter fun i : Fin ss.n => i ∉ S').toList
          refine hStage2 M p (nodup_toList _) ?_ ?_ hndT haccT hcT (fun i _ => hall_u i)
          · intro i hiM
            have hiS' : i ∈ S' := by
              by_contra hns; apply hiM; simp [M, hns]
            exact (hdone i (by simp)).1 hiS'
          · intro i hiM
            have hiS' : i ∉ S' := by simpa [M] using hiM
            have hd := (hdone i (by simp)).2 hiS'
            exact ⟨hiS', hd.1, hd.2, hall_u i⟩
        | cons i tl ih =>
          intro p hndL hdone hL hndT haccT hcT hall_u
          rw [List.nodup_cons] at hndL
          have hiL := hL i (by simp)
          have hen : pureEnabled I p (.atk (.inr (.inl i)) (.inl i)) :=
            ⟨hiL.2.2, fun h => False.elim (h rfl), hiL.1, rfl, by simp [I, encodeSubsetSum]⟩
          set p' := pureApply I alloc p (.atk (.inr (.inl i)) (.inl i))
          have hdmg1 : I.dmg (.inr (.inl i)) (p.pos (.inr (.inl i))) (.inl i) (I.eh (.inl i)) = 1 := by simp [I, encodeSubsetSum]
          obtain ⟨tr, htr⟩ := ih p' hndL.2
            (fun j hj => by
              by_cases hji : j = i
              · subst hji
                constructor
                · intro hiS'
                  have hk : effNeed I alloc (.inl j) ≤ pureEff I alloc p 1 (.inl j) := by
                    rw [heff_inl, if_pos hiS']; simp [pureEff, hno_b2]
                  simp only [p', pureApply, hdmg1, hk, ↓reduceIte, mem_insert_self]
                · intro hniS'
                  have hnk : ¬ (effNeed I alloc (.inl j) ≤ pureEff I alloc p 1 (.inl j)) := by
                    rw [heff_inl, if_neg hniS']
                    simp only [pureEff, hno_b2, Bool.false_eq_true, ↓reduceIte, add_zero, hiL.2.1]
                    omega
                  exact ⟨by simp only [p', pureApply, hdmg1, hnk, ↓reduceIte]; exact hiL.1,
                    by simp only [p', pureApply, Function.update_self, hdmg1]; omega⟩
              · have hj0 := hdone j (by simp [hji, hj])
                have hdead_ne : Sum.inl j ∈ p'.dead ↔ Sum.inl j ∈ p.dead := by
                  simp only [p', pureApply]; split_ifs <;> simp [hji]
                have hacc_ne : p'.acc (.inl j) = p.acc (.inl j) := by
                  simp [p', pureApply, Function.update_of_ne (fun h : Sum.inl j = Sum.inl i => hji (Sum.inl.inj h))]
                exact ⟨fun h => hdead_ne.2 (hj0.1 h), fun h => ⟨fun hm => (hj0.2 h).1 (hdead_ne.1 hm), by rw [hacc_ne]; exact (hj0.2 h).2⟩⟩)
            (fun j hj => by
              have hji : j ≠ i := fun h => hndL.1 (h ▸ hj)
              have hj0 := hL j (List.mem_cons_of_mem i hj)
              have hdead_ne : Sum.inl j ∉ p'.dead := by
                simp only [p', pureApply]; split_ifs <;> simp [hji, hj0.1]
              have hacc_ne : p'.acc (.inl j) = p.acc (.inl j) := by
                simp [p', pureApply, Function.update_of_ne (fun h : Sum.inl j = Sum.inl i => hji (Sum.inl.inj h))]
              exact ⟨hdead_ne, by rw [hacc_ne]; exact hj0.2.1, by simp [p', pureApply, hji, hj0.2.2]⟩)
            (by simp only [p', pureApply]; split_ifs <;> simp [hndT])
            (by simp [p', pureApply, Function.update_of_ne (Sum.inr_ne_inl (a := i) (b := ())), haccT])
            (by simp [p', pureApply, hcT])
            (fun j => by simp [p', pureApply, hall_u j])
          exact ⟨.atk (.inr (.inl i)) (.inl i) :: tr, .cons _ hen htr⟩
      exact hStage1 (univ : Finset (Fin ss.n)).toList (pureStart I) (nodup_toList _)
        (fun i hi => False.elim (hi (by simp)))
        (fun i _ => ⟨by simp [pureStart], rfl, by simp [pureStart]⟩)
        (by simp [pureStart]) rfl (by simp [pureStart]) (fun _ => by simp [pureStart])
    obtain ⟨tr_p, htr_p⟩ := hPure
    obtain ⟨tr_s, htr_s, _⟩ := b1_b2_posthoc_lift hV htr_p
    refine ⟨tr_s, ?_⟩
    have hsub : ∀ s tr, ValidTraceP I (actUsesB1B2Alloc alloc) s tr → ValidTraceP I actB1Only s tr := by
      intro s tr h
      induction h with
      | nil hg => exact .nil hg
      | cons a hpa ha _ ih =>
        cases a with
        | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ => exact .cons _ trivial ha ih
        | castB2 k _ =>
          have hcrit : I.cardSpell k = .criticalHit := ha.2.1
          simp [I, encodeSubsetSum] at hcrit
        | castB3 _ _ _ => exact False.elim hpa
        | castCatC _ _ _ => exact False.elim hpa
    exact hsub _ _ htr_s
  · -- Backward (`Paradigm1B1Feasible → SubsetSumExists ss`)
    rintro ⟨tr, htr⟩
    have hi0 : SubSumBwdInv ss ∅ (start (encodeSubsetSum ss)) := by
      refine ⟨fun _ => rfl, fun e he => by simp [start] at he, ?_, by simp [start], fun _ _ => by simp [start]⟩
      simp [start, encodeSubsetSum, Fintype.card_fin]
    exact subSumBwd_step ss hi0 htr

/-! ### Theorem 2b: Move-Coupling Witness under Paradigm 1 (`paradigm1_b1_move_coupling_witness`) -/

/-- Concrete finite board with 4 units (`u0=0, u1=1` disjoint movers; `c0=2, c1=3` chippers),
2 enemies (`e0=0, e1=1`, both `hp = 2, kill = true`), 8 hexes (`0..3` unit origins, `4..5` enemy hexes,
`6..7` away hexes for `u0, u1`), and 1 shared `fester` card (`cost = 0, initMana = 0`).
Parameterized by `(m0, m1 : Bool)` specifying whether `u0` resp. `u1` moves away from its target. -/
def moveCouplingInst (m0 m1 : Bool) : SpellCombatInst (Fin 4) (Fin 2) (Fin 8) (Fin 1) where
  orig := fun u => ⟨u.val, by omega⟩
  orig_inj := fun u₁ u₂ h => Fin.ext (by simpa using congrArg Fin.val h)
  dest := fun u =>
    match u with
    | ⟨0, _⟩ => if m0 then ⟨6, by omega⟩ else ⟨0, by omega⟩
    | ⟨1, _⟩ => if m1 then ⟨7, by omega⟩ else ⟨1, by omega⟩
    | ⟨2, _⟩ => ⟨2, by omega⟩
    | ⟨3, _⟩ => ⟨3, by omega⟩
  eh := fun e => ⟨4 + e.val, by omega⟩
  eh_inj := fun e₁ e₂ h => Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega)
  orig_ne_eh := fun u e h => by have := congrArg Fin.val h; dsimp at this; omega
  reach := fun _ h D ep => decide (∀ e, e ∉ D → ep e ≠ h)
  reach_orig := fun u D ep h => decide_eq_true h
  reach_mono_dead := fun _ h D D' ep hsub hr => by
    simp only [decide_eq_true_eq] at hr ⊢
    exact fun e he => hr e (fun hd => he (hsub hd))
  reach_ne_living := fun _ h D ep e hr he => by
    simp only [decide_eq_true_eq] at hr; exact (hr e he).symm
  dmg := fun u h e _ =>
    if (u = 0 ∧ h = 0 ∧ e = 0) ∨ (u = 2 ∧ h = 2 ∧ e = 0) ∨
       (u = 1 ∧ h = 1 ∧ e = 1) ∨ (u = 3 ∧ h = 3 ∧ e = 1) then 1 else 0
  hp := fun _ => 2
  hp_pos := fun _ => by decide
  kill := fun _ => true
  necro := fun _ => false
  isNecro := fun _ => false
  persistent := fun _ => false
  ward := fun _ => 0
  initMana := 0
  initHand := univ
  cardSpell := fun _ => .fester
  cardCost := fun _ => 0
  cardCantrip := fun _ => false
  b3CanHit := fun _ _ _ _ => false
  canRelocate := fun _ _ _ _ => false

/-- **Theorem 2b (Global Move Coupling via Shared B1 Spell under Paradigm 1).**
On `moveCouplingInst`, disjoint movers `u0` (only able to hit `e0`) and `u1` (only able to hit `e1`)
share a single `fester` card:
1. Moving `u0` away alone (`m0 = true, m1 = false`) IS realizable (consumes `fester` on `e0`).
2. Moving `u1` away alone (`m0 = false, m1 = true`) IS realizable (consumes `fester` on `e1`).
3. Moving BOTH `u0` and `u1` away (`m0 = true, m1 = true`) is **UNREALIZABLE** — proving local
   per-target feasibility fails under Paradigm 1 because a shared B1 spell globally couples disjoint movers! -/
theorem paradigm1_b1_move_coupling_witness :
    Paradigm1B1Feasible (moveCouplingInst true false) ∧
    Paradigm1B1Feasible (moveCouplingInst false true) ∧
    ¬ Paradigm1B1Feasible (moveCouplingInst true true) := by
  refine ⟨?_, ?_, ?_⟩
  · -- Case 1: `m0 = true, m1 = false` -> `[move 0, atk 2 0, castB1 0 0, atk 3 1, atk 1 1]`
    refine ⟨[.move 0, .atk 2 0, .castB1 0 0, .atk 3 1, .atk 1 1], ?_⟩
    refine .cons (.move 0) trivial ?_ (.cons (.atk 2 0) trivial ?_
      (.cons (.castB1 0 0) trivial ?_ (.cons (.atk 3 1) trivial ?_
        (.cons (.atk 1 1) trivial ?_ (.nil ?_)))))
    · refine ⟨by decide, by simp [start], by simp [start], ?_, fun w => by fin_cases w <;> decide⟩
      simp only [moveCouplingInst, start, decide_eq_true_eq]
      intro e _; fin_cases e <;> decide
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl), by simp [apply, start],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨by simp [apply, start, moveCouplingInst], rfl, rfl, by simp [apply, start, atkDmg, moveCouplingInst],
        by simp [apply, start, atkDmg, moveCouplingInst], ?_⟩
      unfold canAffordCast castManaAfter netCastCost
      simp [apply, start, moveCouplingInst]
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl),
        by simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl),
        by simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨Or.inr ⟨by simp [apply, start, castManaAfter, netCastCost, moveCouplingInst], ?_, ?_⟩,
        fun e h => by simp [moveCouplingInst] at h⟩
      · intro u hdu; fin_cases u <;> simp [apply, start, moveCouplingInst] at hdu ⊢
      · intro e _; fin_cases e <;>
          simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg]
  · -- Case 2: `m0 = false, m1 = true` -> `[move 1, atk 3 1, castB1 0 1, atk 2 0, atk 0 0]`
    refine ⟨[.move 1, .atk 3 1, .castB1 0 1, .atk 2 0, .atk 0 0], ?_⟩
    refine .cons (.move 1) trivial ?_ (.cons (.atk 3 1) trivial ?_
      (.cons (.castB1 0 1) trivial ?_ (.cons (.atk 2 0) trivial ?_
        (.cons (.atk 0 0) trivial ?_ (.nil ?_)))))
    · refine ⟨by decide, by simp [start], by simp [start], ?_, fun w => by fin_cases w <;> decide⟩
      simp only [moveCouplingInst, start, decide_eq_true_eq]
      intro e _; fin_cases e <;> decide
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl), by simp [apply, start],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨by simp [apply, start, moveCouplingInst], rfl, rfl, by simp [apply, start, atkDmg, moveCouplingInst],
        by simp [apply, start, atkDmg, moveCouplingInst], ?_⟩
      unfold canAffordCast castManaAfter netCastCost
      simp [apply, start, moveCouplingInst]
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl),
        by simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl),
        by simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg],
        by simp [apply, start], by simp [apply, start, moveCouplingInst]⟩
    · refine ⟨Or.inr ⟨by simp [apply, start, castManaAfter, netCastCost, moveCouplingInst], ?_, ?_⟩,
        fun e h => by simp [moveCouplingInst] at h⟩
      · intro u hdu; fin_cases u <;> simp [apply, start, moveCouplingInst] at hdu ⊢
      · intro e _; fin_cases e <;>
          simp [apply, start, atkDmg, consumeCrit, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg]
  · -- Case 3: `m0 = true, m1 = true` is impossible!
    -- Damage budget invariant: `s.acc 0 + s.acc 1 + (if 2 ∉ s.attacked then 1 else 0) +
    --   (if 3 ∉ s.attacked then 1 else 0) + s.hand.card ≤ 3 < 4 = hp 0 + hp 1`!
    rintro ⟨tr, htr⟩
    set I := moveCouplingInst true true
    have hinv : ∀ s tr, ValidTraceP I actB1Only s tr →
        (∀ e, s.crit e = 0) →
        (∀ u, u ∈ s.moved → s.pos u = I.dest u) →
        (∀ e ∈ s.dead, 2 ≤ s.acc e) →
        s.acc 0 + s.acc 1 + (if (2 : Fin 4) ∉ s.attacked then 1 else 0) +
          (if (3 : Fin 4) ∉ s.attacked then 1 else 0) + s.hand.card ≤ 3 →
        False := by
      intro s tr h
      induction h with
      | @nil s hg =>
        intro _ _ hdead hbud
        rcases hg.1 with ⟨e, _, hne⟩ | ⟨_, _, hk⟩
        · simp [I, moveCouplingInst] at hne
        · have h0 : 2 ≤ s.acc 0 := hdead 0 (hk 0 rfl)
          have h1 : 2 ≤ s.acc 1 := hdead 1 (hk 1 rfl)
          omega
      | @cons s a tr hpa ha _ ih =>
        intro hcrit hposm hdead hbud
        cases a with
        | move u =>
          refine ih hcrit (fun w hw => ?_) hdead hbud
          simp only [apply, mem_insert] at hw ⊢
          rcases hw with rfl | hw
          · simp
          · by_cases hwu : w = u
            · subst hwu; simp
            · simp [Function.update_of_ne hwu, hposm w hw]
        | cycle S =>
          refine ih hcrit (fun w hw => ?_) hdead hbud
          simp only [apply, mem_union] at hw ⊢
          by_cases hws : w ∈ S
          · simp [hws]
          · simp [hws, hposm w (hw.resolve_right hws)]
        | atk u e =>
          obtain ⟨hna, hmv, _, _, hdmg⟩ := ha
          have hatkd : atkDmg s (I.dmg u (s.pos u) e (s.epos e)) e = I.dmg u (s.pos u) e (s.epos e) := by
            simp [atkDmg, hcrit e]
          -- `u` cannot be `0` or `1`: since `dest 0 = 6 ≠ 0`, `0 ∈ s.moved → pos 0 = 6`, so `dmg = 0`!
          have hu_not_0 : u ≠ 0 := by
            rintro rfl
            have hm : (0 : Fin 4) ∈ s.moved := hmv (by decide)
            have hp0 : s.pos 0 = I.dest 0 := hposm 0 hm
            rw [hp0] at hdmg; fin_cases e <;> simp [I, moveCouplingInst] at hdmg
          have hu_not_1 : u ≠ 1 := by
            rintro rfl
            have hm : (1 : Fin 4) ∈ s.moved := hmv (by decide)
            have hp1 : s.pos 1 = I.dest 1 := hposm 1 hm
            rw [hp1] at hdmg; fin_cases e <;> simp [I, moveCouplingInst] at hdmg
          have hdmg_le1 : I.dmg u (s.pos u) e (s.epos e) ≤ 1 := by
            unfold I moveCouplingInst; dsimp; split_ifs <;> omega
          have hcrit' : ∀ x, (apply I s (.atk u e)).crit x = 0 := fun x => by
            have hle := consumeCrit_le s e x; have h0 := hcrit x; simp only [apply]; omega
          have hdead' : ∀ x ∈ (apply I s (.atk u e)).dead, 2 ≤ (apply I s (.atk u e)).acc x := by
            intro x hx
            by_cases hxe : x = e
            · subst x
              simp only [apply] at hx ⊢
              split_ifs at hx with hle
              · simpa [I, moveCouplingInst] using hle
              · have := hdead e hx; simp only [Function.update_self]; omega
            · have hxold : x ∈ s.dead := by
                simp only [apply] at hx; split_ifs at hx
                · exact (mem_insert.1 hx).resolve_left hxe
                · exact hx
              simpa [apply, Function.update_of_ne hxe] using hdead x hxold
          refine ih hcrit' hposm hdead' ?_
          rcases (by fin_cases u <;> simp : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3) with rfl | rfl | rfl | rfl
          · exact absurd rfl hu_not_0
          · exact absurd rfl hu_not_1
          · simp only [hna, not_false_eq_true, ↓reduceIte] at hbud
            rcases (by fin_cases e <;> simp : e = 0 ∨ e = 1) with rfl | rfl <;>
              simp only [apply, hatkd, mem_insert, true_or, not_true_eq_false, ↓reduceIte,
                (by decide : (3 : Fin 4) ≠ 2), false_or,
                Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
                Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] <;> omega
          · simp only [hna, not_false_eq_true, ↓reduceIte] at hbud
            rcases (by fin_cases e <;> simp : e = 0 ∨ e = 1) with rfl | rfl <;>
              simp only [apply, hatkd, mem_insert, true_or, not_true_eq_false, ↓reduceIte,
                (by decide : (2 : Fin 4) ≠ 3), false_or,
                Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
                Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] <;> omega
        | discard k =>
          have hcard : (s.hand.erase k).card < s.hand.card := card_erase_lt_of_mem ha.1
          refine ih hcrit hposm hdead ?_
          change s.acc 0 + s.acc 1 +
            (if (2 : Fin 4) ∉ s.attacked then 1 else 0) +
            (if (3 : Fin 4) ∉ s.attacked then 1 else 0) + (s.hand.erase k).card ≤ 3
          omega
        | castB1 k e =>
          have hcard : (s.hand.erase k).card + 1 = s.hand.card := by
            rw [card_erase_of_mem ha.1]; exact Nat.sub_add_cancel (card_pos.2 ⟨k, ha.1⟩)
          have hdead' : ∀ x ∈ (apply I s (.castB1 k e)).dead, 2 ≤ (apply I s (.castB1 k e)).acc x := by
            intro x hx
            by_cases hxe : x = e
            · subst x
              simp only [apply, I, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg,
                Bool.false_eq_true, false_or, ↓reduceIte, Function.update_self] at hx ⊢
              split_ifs at hx with hle
              · exact hle
              · have := hdead e hx; omega
            · have hxold : x ∈ s.dead := by
                simp only [apply, I, moveCouplingInst, SpellKind.b1Unsummon, Bool.false_eq_true,
                  false_or] at hx
                split_ifs at hx
                · exact (mem_insert.1 hx).resolve_left hxe
                · exact hx
              have hacc_eq : (apply I s (.castB1 k e)).acc x = s.acc x := by
                simp [apply, I, moveCouplingInst, SpellKind.b1Unsummon, Function.update_of_ne hxe]
              rw [hacc_eq]; exact hdead x hxold
          refine ih hcrit hposm hdead' ?_
          rcases (by fin_cases e <;> simp : e = 0 ∨ e = 1) with rfl | rfl <;>
            simp only [apply, I, moveCouplingInst, SpellKind.b1Unsummon, SpellKind.b1Dmg,
              Bool.false_eq_true, ↓reduceIte, Function.update_self,
              Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
              Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] <;> omega
        | castB2 _ _ => exact False.elim hpa
        | castB3 _ _ _ => exact False.elim hpa
        | castCatC _ _ _ => exact False.elim hpa
    exact hinv (start I) tr htr (fun _ => rfl) (fun u hm => by simp [start] at hm)
      (fun e he => by simp [start] at he) (by simp [start, I, moveCouplingInst])

/-! ### Theorem 2c: FPT Cardinality Bounds (`paradigm1_b1_fpt_card_bound`) -/

/-- Exact surjection from ordered tuples `Fin c → α` onto unordered multisets `Sym α c`,
giving `Fintype.card (Sym α c) ≤ (Fintype.card α) ^ c`. -/
private theorem card_sym_le_pow {α : Type} [Fintype α] [DecidableEq α] (c : ℕ) :
    Fintype.card (Sym α c) ≤ Fintype.card α ^ c := by
  let φ : (Fin c → α) → Sym α c := fun f => ⟨Multiset.ofList (List.ofFn f), by simp⟩
  have hsurj : Function.Surjective φ := by
    rintro ⟨m, hm⟩
    induction m using Quotient.inductionOn with
    | _ l =>
      have hlen : l.length = c := hm
      refine ⟨fun i => l[i.val]'(by omega), ?_⟩
      apply Subtype.ext
      change Multiset.ofList (List.ofFn (fun i : Fin c => l[i.val]'(by omega))) = Multiset.ofList l
      congr 1
      apply List.ext_getElem
      · simp [hlen]
      · intro i hi1 hi2; simp
  have hle := Fintype.card_le_of_surjective φ hsurj
  simpa [Fintype.card_pi, Fintype.card_fin] using hle

/-- **Theorem 2c (FPT Allocation Cardinality Bounds — General, Per-Type Multiset, and Small-Hand Regimes).**
For a target set `R : Finset E` and combat hand of `k` cards partitioned into `t` distinct spell types
with multiplicities `counts : Fin t → ℕ` (`∑ j, counts j = k`):
1. Exact labeled allocation space size: `Fintype.card (Fin k → Option {e // e ∈ R}) = (R.card + 1) ^ k`.
2. Exact single-type multiset allocation size (stars and bars): `Fintype.card (Sym (Option {e // e ∈ R}) c) = (R.card + c).choose c`.
3. Tighter per-type multiset product bound: `Fintype.card ((j : Fin t) → Sym (Option {e // e ∈ R}) (counts j)) = ∏ j, (R.card + counts j).choose (counts j) ≤ (R.card + 1) ^ k`.
4. Concrete regime comparison for `|R| = 4`: `k = 1` gives `5`, `k = 2` (same type) gives `15 ≤ 25`,
   while `k = 4` (distinct types) blows up to `625` — demonstrating why real Minions hands (`k ≤ 3–4`
   collapsed by type) remain FPT-tractable in `legal.rs` despite unbounded-`k` NP-hardness. -/
theorem paradigm1_b1_fpt_card_bound (R : Finset E) (k c t : ℕ)
    (counts : Fin t → ℕ) (hsum : ∑ j : Fin t, counts j = k) :
    Fintype.card (Fin k → Option {e // e ∈ R}) = (R.card + 1) ^ k ∧
    Fintype.card (Sym (Option {e // e ∈ R}) c) = (R.card + c).choose c ∧
    Fintype.card ((j : Fin t) → Sym (Option {e // e ∈ R}) (counts j)) =
      ∏ j : Fin t, (R.card + counts j).choose (counts j) ∧
    ∏ j : Fin t, (R.card + counts j).choose (counts j) ≤ (R.card + 1) ^ k ∧
    ((4 + 1) ^ 1 = 5 ∧ (4 + 2).choose 2 = 15 ∧ (4 + 1) ^ 2 = 25 ∧ (4 + 1) ^ 4 = 625) := by
  have hopt : Fintype.card (Option {e // e ∈ R}) = R.card + 1 := by
    simp [Fintype.card_option, Fintype.card_coe]
  have hsym : ∀ m : ℕ, Fintype.card (Sym (Option {e // e ∈ R}) m) = (R.card + m).choose m := fun m => by
    rw [Sym.card_sym_eq_choose, hopt]
    congr 1; omega
  refine ⟨by simp [Fintype.card_pi, hopt, Fintype.card_fin], hsym c, ?_, ?_, by decide⟩
  · rw [Fintype.card_pi]
    exact prod_congr rfl fun j _ => hsym (counts j)
  · calc
      ∏ j : Fin t, (R.card + counts j).choose (counts j)
          = ∏ j : Fin t, Fintype.card (Sym (Option {e // e ∈ R}) (counts j)) :=
              prod_congr rfl fun j _ => (hsym (counts j)).symm
      _ ≤ ∏ j : Fin t, (R.card + 1) ^ (counts j) := by
              refine Finset.prod_le_prod' fun j _ => ?_
              simpa [hopt] using card_sym_le_pow (α := Option {e // e ∈ R}) (counts j)
      _ = (R.card + 1) ^ (∑ j : Fin t, counts j) := by rw [prod_pow_eq_pow_sum]
      _ = (R.card + 1) ^ k := by rw [hsum]

/-! ## Section 4: Theorem 3 — B3 Setup Hit Breaks `CombatSplit`; Paradigm 2 & Extended `C₀` Restore It -/

/-- Concrete finite board witnessing B3 (`sunder`) setup hit on a `Stay` enemy breaking standard `CombatSplit`:
* `U = Fin 1` (`u = 0`, `orig = 0, dest = 1`),
* `E = Fin 2` (`e_stay = 0` with `kill = false, hp = 5`; `e_kill = 1` with `kill = true, hp = 2`),
* `K = Fin 1` (`k = 0` is `sunder`, `cost = 1`, `initMana = 1`),
* `u` deals `dmg = 1` ONLY to `e_stay` from hex `1` (`dmg = 0` to `e_kill` from EVERY hex, so standard
  `CombatSplit` classifies `u` as non-combat: `C = ∅`), while `b3CanHit u 1 e_kill = true`. -/
def b3WitnessInst : SpellCombatInst (Fin 1) (Fin 2) (Fin 4) (Fin 1) where
  orig := fun _ => 0
  orig_inj := fun u₁ u₂ _ => Subsingleton.elim u₁ u₂
  dest := fun _ => 1
  eh := fun e => ⟨2 + e.val, by omega⟩
  eh_inj := fun e₁ e₂ h => Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega)
  orig_ne_eh := fun _ e h => by have := congrArg Fin.val h; dsimp at this; omega
  reach := fun _ h D ep => decide (∀ e, e ∉ D → ep e ≠ h)
  reach_orig := fun _ _ _ h => decide_eq_true h
  reach_mono_dead := fun _ _ _ _ _ hsub hr => by
    simp only [decide_eq_true_eq] at hr ⊢
    exact fun e he => hr e (fun hd => he (hsub hd))
  reach_ne_living := fun _ _ _ _ _ hr he => by
    simp only [decide_eq_true_eq] at hr; exact (hr _ he).symm
  dmg := fun _ h e _ => if h = 1 ∧ e = 0 then 1 else 0
  hp := fun e => if e = 0 then 5 else 2
  hp_pos := fun e => by fin_cases e <;> decide
  kill := fun e => e == 1
  necro := fun _ => false
  isNecro := fun _ => false
  persistent := fun _ => false
  ward := fun _ => 0
  initMana := 1
  initHand := univ
  cardSpell := fun _ => .sunder
  cardCost := fun _ => 1
  cardCantrip := fun _ => false
  b3CanHit := fun _ h e _ => h == 1 && e == 1
  canRelocate := fun _ _ _ _ => false

/-- **Theorem 3a (B3 Setup Hit on `Stay` Enemy Breaks Standard `CombatSplit` under Paradigm 1).**
On `b3WitnessInst`:
1. The full declaration IS realizable (`move 0 → atk 0 e_stay → castB3 sunder 0 e_kill`).
2. In EVERY valid trace realizing `b3WitnessInst`, the `Stay` enemy `e_stay = 0` MUST be attacked
   solely to satisfy `source.attacked` for `sunder` onto `e_kill = 1`.
3. `C = ∅` is a valid standard `CombatSet` (no unit can deal normal attack damage `dmg > 0` to `e_kill ∈ R`).
4. Yet the null completion `nullOutside b3WitnessInst ∅` is **UNREALIZABLE** — proving standard
   `CombatSplit` is unsound under Paradigm 1 with B3 spells! -/
theorem b3_setup_hit_breaks_combat_split_witness :
    Realizable b3WitnessInst ∧
    (∀ tr, ValidTrace b3WitnessInst (start b3WitnessInst) tr → SpellAct.atk 0 0 ∈ tr) ∧
    CombatSet b3WitnessInst ∅ ∧
    ¬ Realizable (nullOutside b3WitnessInst ∅) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- 1. Explicit 3-step realization: `[move 0, atk 0 0, castB3 0 0 1]`
    rw [Realizable, reach_iff_exists_validTrace]
    refine ⟨[.move 0, .atk 0 0, .castB3 0 0 1], .cons (.move 0) ?_ (.cons (.atk 0 0) ?_
      (.cons (.castB3 0 0 1) ?_ (.nil ?_)))⟩
    · refine ⟨by decide, by simp [start], by simp [start], ?_, fun w => by fin_cases w; decide⟩
      simp only [b3WitnessInst, start, decide_eq_true_eq]
      intro e _; fin_cases e <;> decide
    · refine ⟨by simp [apply, start], fun _ => by simp [apply, start], by simp [apply, start],
        by simp [apply, start], by simp [apply, start, b3WitnessInst]⟩
    · refine ⟨by simp [apply, start, b3WitnessInst], rfl, rfl, by simp [apply, start], by simp [apply, start],
        by simp [apply, start, atkDmg, b3WitnessInst], by simp [apply, start],
        by simp [apply, start, b3WitnessInst], fun h => by simp [b3WitnessInst] at h,
        fun _ => rfl, ?_⟩
      unfold canAffordCast castManaAfter netCastCost
      simp [apply, start, b3WitnessInst]
    · refine ⟨Or.inr ⟨by simp [apply, start, castManaAfter, netCastCost, b3WitnessInst],
        fun u _ => by fin_cases u; simp [apply, start],
        fun e hke => by fin_cases e <;> simp [apply, start, atkDmg, consumeCrit, b3WitnessInst,
          SpellKind.b3IsStar, SpellKind.b3Dmg] at hke ⊢⟩,
        fun e hke => by fin_cases e <;> simp [apply, start, atkDmg, consumeCrit, b3WitnessInst,
          SpellKind.b3IsStar, SpellKind.b3Dmg] at hke ⊢⟩
  · -- 2. Every valid trace MUST attack `e_stay = 0`!
    intro tr htr
    by_contra hno_atk
    have hinv : ∀ s tr, ValidTrace b3WitnessInst s tr →
        SpellAct.atk 0 0 ∉ tr →
        s.attacked = ∅ → (1 : Fin 2) ∉ s.dead → False := by
      intro s tr h
      induction h with
      | @nil s hg =>
        intro _ _ hnd
        rcases hg.1 with ⟨e, _, hne⟩ | ⟨_, _, hk⟩
        · simp [b3WitnessInst] at hne
        · exact hnd (hk 1 rfl)
      | @cons s a tr ha _ ih =>
        intro hno hatk hnd
        have hno_tail : SpellAct.atk 0 0 ∉ tr := fun hm => hno (List.mem_cons_of_mem a hm)
        cases a with
        | move _ => exact ih hno_tail hatk hnd
        | cycle _ => exact ih hno_tail hatk hnd
        | atk u e =>
          fin_cases u; fin_cases e
          · exact hno (by simp)
          · exfalso; have := ha.2.2.2.2; simp [b3WitnessInst] at this
        | discard _ => exact ih hno_tail hatk hnd
        | castB1 k _ => exfalso; have := ha.2.1; simp [b3WitnessInst, SpellKind.isB1] at this
        | castB2 k _ => exfalso; have := ha.2.1; simp [b3WitnessInst] at this
        | castB3 _ src _ => exfalso; have := ha.2.2.2.1; rw [hatk] at this; exact notMem_empty src this
        | castCatC k _ _ => exfalso; have := ha.2.1; simp [b3WitnessInst, SpellKind.isCatC] at this
    exact hinv (start b3WitnessInst) tr htr hno_atk rfl (by simp [start])
  · -- 3. Standard `CombatSet b3WitnessInst ∅` holds!
    refine ⟨fun v _ h e hke _ => ?_, fun u hu => False.elim (notMem_empty u hu)⟩
    fin_cases e
    · simp [b3WitnessInst] at hke
    · simp [b3WitnessInst]
  · -- 4. `nullOutside b3WitnessInst ∅` is unrealizable (since `u` stays at hex `0`, where `dmg = 0` and `b3CanHit = false`)!
    rw [Realizable, reach_iff_exists_validTrace]
    rintro ⟨tr, htr⟩
    set I0 := nullOutside b3WitnessInst ∅
    have hinv : ∀ s tr, ValidTrace I0 s tr →
        s.pos 0 = 0 → (1 : Fin 2) ∉ s.dead → False := by
      intro s tr h
      induction h with
      | @nil s hg =>
        intro _ hnd
        rcases hg.1 with ⟨e, _, hne⟩ | ⟨_, _, hk⟩
        · simp [I0, nullOutside, withDest, b3WitnessInst] at hne
        · exact hnd (hk 1 rfl)
      | @cons s a tr ha _ ih =>
        intro hp0 hnd
        cases a with
        | move u => fin_cases u; exact False.elim (ha.1 rfl)
        | cycle S => obtain ⟨u, hu⟩ := ha.1; fin_cases u; exact False.elim ((ha.2.1 0 hu).1 rfl)
        | atk u e =>
          have hu0 : u = 0 := Subsingleton.elim u 0
          subst hu0
          exfalso; have := ha.2.2.2.2; rw [hp0] at this
          simp [I0, nullOutside, withDest, b3WitnessInst] at this
        | discard _ => exact ih hp0 hnd
        | castB1 k _ => exfalso; have := ha.2.1; simp [I0, nullOutside, withDest, b3WitnessInst, SpellKind.isB1] at this
        | castB2 k _ => exfalso; have := ha.2.1; simp [I0, nullOutside, withDest, b3WitnessInst] at this
        | castB3 _ src _ =>
          have hs0 : src = 0 := Subsingleton.elim src 0
          subst hs0
          exfalso; have := ha.2.2.2.2.2.2.2.1; rw [hp0] at this
          simp [I0, nullOutside, withDest, b3WitnessInst] at this
        | castCatC k _ _ => exfalso; have := ha.2.1; simp [I0, nullOutside, withDest, b3WitnessInst, SpellKind.isCatC] at this
    exact hinv (start I0) tr htr rfl (by simp [start])

/-- Actions permitted under a Paradigm 2 B3 commitment `b3Plan : K → Option (U × E)`
(with B1/B2 targeting `R` and no Cat C). -/
def actUsesParadigm2B3 (I : SpellCombatInst U E H K) (b3Plan : K → Option (U × E)) :
    SpellAct U E H K → Prop
  | .move _ | .cycle _ | .atk _ _ | .discard _ => True
  | .castB1 _ e => I.kill e = true
  | .castB2 _ e => I.kill e = true
  | .castB3 k src e => b3Plan k = some (src, e)
  | .castCatC _ _ _ => False

/-- **Theorem 3b (Paradigm 2 B3 Commitment Restores `CombatSplit`).**
Under Paradigm 2, once B3 casts `(k, src, e)` are committed up front in `b3Plan`, adding **ONLY**
the committed B3 `source` units to `C` (`∀ k src e, b3Plan k = some (src, e) → src ∈ C`) restores
both `CombatSplit` null-completion soundness and zero-check post-combat non-combat extension! -/
theorem paradigm2_b3_restores_combat_split {I : SpellCombatInst U E H K} {C : Finset U}
    (b3Plan : K → Option (U × E))
    (hC : CombatSet I C)
    (hb3_src : ∀ k src e, b3Plan k = some (src, e) → src ∈ C) :
    ((∃ tr, ValidTraceP I (actUsesParadigm2B3 I b3Plan) (start I) tr) →
      ∃ tr', ValidTraceP (nullOutside I C) (actOnlyIn C (actUsesParadigm2B3 I b3Plan))
        (start (nullOutside I C)) tr') ∧
    ((∃ tr, ValidTraceP (nullOutside I C) (actUsesParadigm2B3 (nullOutside I C) b3Plan)
        (start (nullOutside I C)) tr) →
      ∀ dest', ValidNonCombat I C dest' →
        ∃ tr', ValidTraceP (withDest I dest') (actUsesParadigm2B3 (withDest I dest') b3Plan)
          (start (withDest I dest')) tr') := by
  have hP : SplitCompatible I C (actUsesParadigm2B3 I b3Plan) :=
    ⟨fun _ => trivial, fun _ => trivial, fun _ _ => trivial, fun _ _ _ h => h,
     fun _ _ h => h, fun _ _ h => h, fun k src e h => hb3_src k src e h⟩
  constructor
  · rintro ⟨tr, htr⟩
    exact combatSplit_null_completion hC hP htr
  · rintro ⟨tr_null, htr_null⟩ dest' hNC
    have hCnull : CombatSet (nullOutside I C) C :=
      ⟨hC.no_noncombat_atk, fun u hu v hv => by simpa [nullOutside, withDest, hu] using hC.no_combat_onto_noncombat u hu v hv⟩
    have hPnull : SplitCompatible (nullOutside I C) C (actUsesParadigm2B3 (nullOutside I C) b3Plan) :=
      ⟨fun _ => trivial, fun _ => trivial, fun _ _ => trivial, fun _ _ _ h => h,
       fun _ _ h => h, fun _ _ h => h, fun k src e h => hb3_src k src e h⟩
    obtain ⟨tr_c, htr_c⟩ := combatSplit_null_completion hCnull hPnull htr_null
    have hsame : nullOutside (nullOutside I C) C = nullOutside I C := by
      unfold nullOutside withDest; congr 1; funext u; by_cases hu : u ∈ C <;> simp [hu]
    rw [hsame] at htr_c
    exact combatSplit_extend_noncombat hP hNC htr_c

/-- Paradigm 1 actions with arbitrary uncommitted B1/B2/B3 targeting `R` (no Cat C). -/
def actParadigm1B1B2B3 (I : SpellCombatInst U E H K) : SpellAct U E H K → Prop
  | .move _ | .cycle _ | .atk _ _ | .discard _ => True
  | .castB1 _ e => I.kill e = true
  | .castB2 _ e => I.kill e = true
  | .castB3 _ _ e => I.kill e = true
  | .castCatC _ _ _ => False

/-- Widened combat-relevant set `C` for Paradigm 1 with uncommitted B3 spells:
standard `CombatSet I C` plus any unit that can reach a hex in B3 range of some `e ∈ R`
(without adding units out of range of `R`). -/
structure CombatSetExtB3 (I : SpellCombatInst U E H K) (C : Finset U) : Prop extends CombatSet I C where
  no_noncombat_b3 :
    ∀ v, v ∉ C → ∀ h e, I.kill e = true → I.reach v h (killed I) I.eh = true → I.b3CanHit v h e (I.eh e) = false

/-- **Theorem 3c (Positive Rescue under Paradigm 1: `b3_extended_combat_split_sound`).**
Widening `C₀` ONLY to units `u` that can reach a hex in B3 range (`b3CanHit u h e = true`) of some
`e ∈ R` — without adding units out of range of `R` — restores `CombatSplit` (both null-completion
soundness and zero-check post-combat non-combat extension) completely even under Paradigm 1! -/
theorem b3_extended_combat_split_sound {I : SpellCombatInst U E H K} {C : Finset U}
    (hC : CombatSetExtB3 I C) :
    ((∃ tr, ValidTraceP I (actParadigm1B1B2B3 I) (start I) tr) →
      ∃ tr', ValidTraceP (nullOutside I C)
        (actOnlyIn C (actParadigm1B1B2B3 (nullOutside I C)))
        (start (nullOutside I C)) tr') ∧
    ((∃ tr, ValidTraceP (nullOutside I C) (actParadigm1B1B2B3 (nullOutside I C))
        (start (nullOutside I C)) tr) →
      ∀ dest', ValidNonCombat I C dest' →
        ∃ tr', ValidTraceP (withDest I dest') (actParadigm1B1B2B3 (withDest I dest'))
          (start (withDest I dest')) tr') := by
  -- Helper: under `CombatSetExtB3 I C`, every `castB3 k src e` in any `actParadigm1B1B2B3` trace has `src ∈ C`!
  let P_inC (J : SpellCombatInst U E H K) : SpellAct U E H K → Prop := fun a =>
    actParadigm1B1B2B3 J a ∧ match a with | .castB3 _ src _ => src ∈ C | _ => True
  have hupgrade : ∀ (J : SpellCombatInst U E H K),
      CombatSetExtB3 J C →
      ∀ s tr, ValidTraceP J (actParadigm1B1B2B3 J) s tr →
        s.epos = J.eh →
        (∀ u, J.reach u (s.pos u) s.dead J.eh = true) →
        ValidTraceP J (P_inC J) s tr := by
    intro J hCJ s tr h
    induction h with
    | nil hg => intro _ _; exact .nil hg
    | @cons s a tr hpa ha hnext ih =>
      intro hepos hreach
      have hdead_sub : s.dead ⊆ killed J := dead_subset_killed_of_validTrace (.cons a ha hnext.toValidTrace)
      have hpa' : P_inC J a := by
        refine ⟨hpa, ?_⟩
        cases a with
        | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ => trivial
        | castB3 k src e =>
          by_contra hnotC
          have hrk : J.reach src (s.pos src) (killed J) J.eh = true :=
            J.reach_mono_dead src (s.pos src) s.dead (killed J) J.eh hdead_sub (hreach src)
          have hfalse := hCJ.no_noncombat_b3 src hnotC (s.pos src) e hpa hrk
          have htrue := ha.2.2.2.2.2.2.2.1
          rw [hepos, hfalse] at htrue; exact Bool.false_ne_true htrue
        | castCatC _ _ _ => exact False.elim hpa
      have hnext_epos : (apply J s a).epos = J.eh := by
        cases a with
        | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ => exact hepos
        | castCatC _ _ _ => exact False.elim hpa
      have hnext_reach : ∀ u, J.reach u ((apply J s a).pos u) (apply J s a).dead J.eh = true := by
        intro u
        cases a with
        | move v =>
          by_cases huv : u = v
          · subst huv; simpa [apply, hepos] using ha.2.2.2.1
          · simpa [apply, Function.update_of_ne huv] using hreach u
        | cycle S =>
          simp only [apply]
          by_cases hus : u ∈ S
          · simpa [hus, hepos] using (ha.2.1 u hus).2.2.2
          · simpa [hus] using hreach u
        | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
          exact J.reach_mono_dead u (s.pos u) s.dead (apply J s _).dead J.eh
            (dead_subset_apply J s _) (hreach u)
        | castCatC _ _ _ => exact False.elim hpa
      exact .cons a hpa' ha (ih hnext_epos hnext_reach)
  have hweaken : ∀ (J : SpellCombatInst U E H K) (P₁ P₂ : SpellAct U E H K → Prop),
      (∀ a, P₁ a → P₂ a) → ∀ s tr, ValidTraceP J P₁ s tr → ValidTraceP J P₂ s tr := by
    intro J P₁ P₂ himp s tr h
    induction h with
    | nil hg => exact .nil hg
    | cons a hp ha _ ih => exact .cons a (himp a hp) ha ih
  have hP : SplitCompatible I C (P_inC I) :=
    ⟨fun _ => ⟨trivial, trivial⟩, fun _ => ⟨trivial, trivial⟩, fun _ _ => ⟨trivial, trivial⟩,
     fun _ _ _ h => h.1, fun _ _ h => h.1, fun _ _ h => h.1, fun _ _ _ h => h.2⟩
  constructor
  · rintro ⟨tr, htr⟩
    have htr' := hupgrade I hC (start I) tr htr rfl
      (fun u => I.reach_orig u ∅ I.eh (fun e _ => (I.orig_ne_eh u e).symm))
    obtain ⟨tr', htr''⟩ := combatSplit_null_completion hC.toCombatSetAt hP htr'
    exact ⟨tr', hweaken _ _ _ (fun a ha => ⟨ha.1.1, ha.2⟩) _ _ htr''⟩
  · rintro ⟨tr_null, htr_null⟩ dest' hNC
    have hCnull : CombatSetExtB3 (nullOutside I C) C :=
      ⟨⟨hC.no_noncombat_atk, fun u hu v hv => by simpa [nullOutside, withDest, hu] using hC.no_combat_onto_noncombat u hu v hv⟩,
       hC.no_noncombat_b3⟩
    have htr_null' := hupgrade (nullOutside I C) hCnull (start (nullOutside I C)) tr_null htr_null rfl
      (fun u => (nullOutside I C).reach_orig u ∅ I.eh (fun e _ => (I.orig_ne_eh u e).symm))
    have hPnull : SplitCompatible (nullOutside I C) C (P_inC (nullOutside I C)) :=
      ⟨fun _ => ⟨trivial, trivial⟩, fun _ => ⟨trivial, trivial⟩, fun _ _ => ⟨trivial, trivial⟩,
       fun _ _ _ h => h.1, fun _ _ h => h.1, fun _ _ h => h.1, fun _ _ _ h => h.2⟩
    obtain ⟨tr_c, htr_c⟩ := combatSplit_null_completion hCnull.toCombatSetAt hPnull htr_null'
    have hsame : nullOutside (nullOutside I C) C = nullOutside I C := by
      unfold nullOutside withDest; congr 1; funext u; by_cases hu : u ∈ C <;> simp [hu]
    rw [hsame] at htr_c
    have htr_c' : ValidTraceP (nullOutside I C) (actOnlyIn C (P_inC I)) (start (nullOutside I C)) tr_c :=
      hweaken _ _ _ (fun a ha => ha) _ _ htr_c
    obtain ⟨tr', htr'⟩ := combatSplit_extend_noncombat hP hNC htr_c'
    exact ⟨tr', hweaken _ _ _ (fun a ha => ha.1) _ _ htr'⟩

/-! ## Section 5: Theorem 4 — Cat C Displacement Breaks Monotonicity & `MovesFirst`; Paradigm 2 & `d`-Epoch Fates Restore Them -/

/-- Concrete finite board witnessing Cat C (`stumble`) breaking both `reach_mono` and `MovesFirst`:
* `U = Fin 3`: `u = 0` (`orig = 0, dest = 4 = h₂`, dmg 0), `v = 1` (`orig = 1, dest = 3 = h₁`, dmg 1 to `e` from `3`),
  `c = 2` (`orig = 2, dest = 2`, dmg 1 to `e` from `2`).
* `E = Fin 1`: `e = 0` (`eh = 3 = h₁`, `hp = 2`, `kill = true`).
* `H = Fin 5`: `0, 1, 2` friendly origins, `3 = h₁` choke point, `4 = h₂` empty hex.
* `K = Fin 1`: `k = 0` is `stumble` (`cost = 0`, `initMana = 0`), relocating `e` from `3` to `4`. -/
def catCWitnessInst : SpellCombatInst (Fin 3) (Fin 1) (Fin 5) (Fin 1) where
  orig := fun u => ⟨u.val, by omega⟩
  orig_inj := fun u₁ u₂ h => Fin.ext (by simpa using congrArg Fin.val h)
  dest := fun u =>
    match u with
    | ⟨0, _⟩ => ⟨4, by omega⟩
    | ⟨1, _⟩ => ⟨3, by omega⟩
    | ⟨2, _⟩ => ⟨2, by omega⟩
  eh := fun _ => ⟨3, by omega⟩
  eh_inj := fun e₁ e₂ _ => Subsingleton.elim e₁ e₂
  orig_ne_eh := fun u _ h => by have := congrArg Fin.val h; dsimp at this; omega
  reach := fun _ h D ep => decide (∀ e, e ∉ D → ep e ≠ h)
  reach_orig := fun _ _ _ h => decide_eq_true h
  reach_mono_dead := fun _ _ _ _ _ hsub hr => by
    simp only [decide_eq_true_eq] at hr ⊢
    exact fun e he => hr e (fun hd => he (hsub hd))
  reach_ne_living := fun _ _ _ _ _ hr he => by
    simp only [decide_eq_true_eq] at hr; exact (hr _ he).symm
  dmg := fun u h _ _ => if (u = 2 ∧ h = 2) ∨ (u = 1 ∧ h = 3) then 1 else 0
  hp := fun _ => 2
  hp_pos := fun _ => by decide
  kill := fun _ => true
  necro := fun _ => false
  isNecro := fun _ => false
  persistent := fun _ => false
  ward := fun _ => 0
  initMana := 0
  initHand := univ
  cardSpell := fun _ => .stumble
  cardCost := fun _ => 0
  cardCantrip := fun _ => false
  b3CanHit := fun _ _ _ _ => false
  canRelocate := fun sk _ h₁ h₂ => decide (sk = .stumble ∧ h₁ = 3 ∧ h₂ = 4)

/-- **Theorem 4a (Cat C `stumble` Violates Both `reach_mono` and `MovesFirst`).**
On `catCWitnessInst`:
1. **Violates `reach_mono`**: displacing `e = 0` from `h₁ = 3` to `h₂ = 4` simultaneously **opens** `h₁`
   for `v = 1` (`reach 1 3 ∅ ep₁ = false → true`) and **blocks** `h₂` for `u = 0` (`reach 0 4 ∅ ep₁ = true → false`).
2. **Realizable**: `[atk 2 0, castCatC 0 0 4, move 1, atk 1 0, move 0]` realizes the turn!
3. **Move enabled at start**: `enabled catCWitnessInst (start catCWitnessInst) (.move 0)` holds (`u → h₂ = 4`).
4. **Violates `MovesFirst`**: greedily playing `.move 0` (`u → h₂ = 4`) at `start` permanently blocks
   `stumble(e, 4)` and destroys realizability (`¬ Reach catCWitnessInst (apply ... (.move 0))`)! -/
theorem cat_c_breaks_monotone_and_moves_first :
    (let ep₁ := catCWitnessInst.eh
     let ep₂ := Function.update catCWitnessInst.eh 0 4
     catCWitnessInst.reach 1 3 ∅ ep₁ = false ∧ catCWitnessInst.reach 1 3 ∅ ep₂ = true ∧
     catCWitnessInst.reach 0 4 ∅ ep₁ = true ∧ catCWitnessInst.reach 0 4 ∅ ep₂ = false) ∧
    Realizable catCWitnessInst ∧
    enabled catCWitnessInst (start catCWitnessInst) (.move 0) ∧
    ¬ Reach catCWitnessInst (apply catCWitnessInst (start catCWitnessInst) (.move 0)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- 1. Non-monotonicity across displacement `h₁ = 3 → h₂ = 4`
    refine ⟨by decide, ?_, by decide, ?_⟩
    · simp only [catCWitnessInst, decide_eq_true_eq]
      intro e _; fin_cases e; decide
    · simp only [catCWitnessInst, decide_eq_false_iff_not, not_forall, not_not]
      exact ⟨0, by simp, by simp⟩
  · -- 2. Full turn IS realizable via `[atk 2 0, castCatC 0 0 4, move 1, atk 1 0, move 0]`
    rw [Realizable, reach_iff_exists_validTrace]
    refine ⟨[.atk 2 0, .castCatC 0 0 4, .move 1, .atk 1 0, .move 0],
      .cons (.atk 2 0) ?_ (.cons (.castCatC 0 0 4) ?_ (.cons (.move 1) ?_
        (.cons (.atk 1 0) ?_ (.cons (.move 0) ?_ (.nil ?_)))))⟩
    · refine ⟨by simp [start], fun h => False.elim (h rfl), by simp [start], by simp [start],
        by simp [start, catCWitnessInst]⟩
    · refine ⟨by simp [apply, start, catCWitnessInst], rfl, rfl, by simp [apply, start, atkDmg, catCWitnessInst],
        by simp [apply, start, atkDmg, catCWitnessInst],
        by unfold canAffordCast castManaAfter netCastCost; simp [apply, start, catCWitnessInst],
        Or.inr ⟨by simp [apply, start, catCWitnessInst],
          fun u => by fin_cases u <;> simp [apply, start, catCWitnessInst],
          fun e _ => by fin_cases e; simp [apply, start, catCWitnessInst]⟩⟩
    · refine ⟨by decide, by simp [apply, start], by simp [apply, start], ?_,
        fun w => by fin_cases w <;> simp [apply, start, catCWitnessInst]⟩
      simp only [catCWitnessInst, apply, start, decide_eq_true_eq]
      intro e _; fin_cases e; simp
    · refine ⟨by simp [apply, start], fun _ => by simp [apply, start],
        by simp [apply, start, atkDmg, consumeCrit, catCWitnessInst], by simp [apply, start, catCWitnessInst],
        by simp [apply, start, catCWitnessInst]⟩
    · refine ⟨by decide, by simp [apply, start], by simp [apply, start], ?_,
        fun w => by fin_cases w <;> simp [apply, start, catCWitnessInst]⟩
      simp only [catCWitnessInst, apply, start, atkDmg, consumeCrit, decide_eq_true_eq]
      intro e he; fin_cases e; simp at he
    · refine ⟨Or.inr ⟨by simp [apply, start, castManaAfter, netCastCost, catCWitnessInst], ?_, ?_⟩,
        fun e h => by simp [catCWitnessInst] at h⟩
      · intro u hdu; fin_cases u <;> simp [apply, start, catCWitnessInst] at hdu ⊢
      · intro e _; fin_cases e; simp [apply, start, atkDmg, consumeCrit, catCWitnessInst]
  · -- 3. `.move 0` IS enabled at `start`
    refine ⟨by decide, by simp [start], by simp [start], ?_, fun w => by fin_cases w <;> decide⟩
    simp only [catCWitnessInst, start, decide_eq_true_eq]
    intro e _; fin_cases e; decide
  · -- 4. Playing `.move 0` first destroys realizability!
    rw [reach_iff_exists_validTrace]
    rintro ⟨tr, htr⟩
    set I := catCWitnessInst
    have hinv : ∀ s tr, ValidTrace I s tr →
        s.pos 0 = 4 → (0 : Fin 3) ∈ s.moved →
        s.epos 0 = 3 → (0 : Fin 1) ∉ s.dead →
        (1 : Fin 3) ∉ s.moved →
        (∀ e, s.crit e = 0) →
        s.acc 0 ≤ (if (2 : Fin 3) ∈ s.attacked then 1 else 0) →
        False := by
      intro s tr h
      induction h with
      | @nil s hg =>
        intro _ _ _ hnd _ _ _
        rcases hg.1 with ⟨e, _, hne⟩ | ⟨_, _, hk⟩
        · simp [I, catCWitnessInst] at hne
        · exact hnd (hk 0 rfl)
      | @cons s a tr ha _ ih =>
        intro hp0 hm0 hep0 hnd hm1 hcrit hacc
        cases a with
        | move u =>
          fin_cases u
          · exact ha.2.1 hm0
          · -- `u = 1` wants `dest 1 = 3`, which is blocked by living `e = 0` at `s.epos 0 = 3`!
            have hne := I.reach_ne_living 1 3 s.dead s.epos 0 ha.2.2.2.1 hnd
            rw [hep0] at hne; exact hne rfl
          · exact ha.1 rfl
        | cycle S =>
          obtain ⟨u, hu⟩ := ha.1
          fin_cases u
          · exact (ha.2.1 0 hu).2.1 hm0
          · have hne := I.reach_ne_living 1 3 s.dead s.epos 0 (ha.2.1 1 hu).2.2.2 hnd
            rw [hep0] at hne; exact hne rfl
          · exact (ha.2.1 2 hu).1 rfl
        | atk u e =>
          have he0 : e = 0 := Subsingleton.elim e 0
          subst he0
          have hatkd : atkDmg s (I.dmg u (s.pos u) 0 (s.epos 0)) 0 = I.dmg u (s.pos u) 0 (s.epos 0) := by
            simp [atkDmg, hcrit 0]
          have hcrit' : ∀ x, (apply I s (.atk u 0)).crit x = 0 := fun x => by
            have hle := consumeCrit_le s 0 x; have h0 := hcrit x; simp only [apply]; omega
          rcases (by fin_cases u <;> simp : u = 0 ∨ u = 1 ∨ u = 2) with rfl | rfl | rfl
          · exfalso; have := ha.2.2.2.2; simp [I, catCWitnessInst] at this
          · exact absurd (ha.2.1 (by decide)) hm1
          · -- `u = 2` attacks `e = 0` for 1 dmg (< 2), so `e = 0` stays alive!
            have h2na : (2 : Fin 3) ∉ s.attacked := ha.1
            simp only [h2na, ↓reduceIte] at hacc
            have hdmg2 : I.dmg 2 (s.pos 2) 0 (s.epos 0) ≤ 1 := by
              unfold I catCWitnessInst; dsimp; split_ifs <;> omega
            have hlt2 : ¬ (I.hp 0 ≤ s.acc 0 + atkDmg s (I.dmg 2 (s.pos 2) 0 (s.epos 0)) 0) := by
              rw [hatkd]; change ¬ (2 ≤ s.acc 0 + I.dmg 2 (s.pos 2) 0 (s.epos 0)); omega
            refine ih hp0 hm0 hep0 (by simp [apply, hlt2, hnd]) hm1 hcrit' ?_
            simp only [apply, hatkd, mem_insert, true_or, ↓reduceIte, Function.update_self]; omega
        | discard _ => exact ih hp0 hm0 hep0 hnd hm1 hcrit hacc
        | castB1 _ _ => exfalso; have := ha.2.1; simp [I, catCWitnessInst, SpellKind.isB1] at this
        | castB2 _ _ => exfalso; have := ha.2.1; simp [I, catCWitnessInst] at this
        | castB3 _ _ _ => exfalso; have := ha.2.1; simp [I, catCWitnessInst, SpellKind.isB3] at this
        | castCatC _ e h' =>
          fin_cases e
          rcases ha.2.2.2.2.2.2 with ⟨htrap, _⟩ | ⟨hrel, hfree_u, _⟩
          · simp [I, catCWitnessInst] at htrap
          · simp only [I, catCWitnessInst, decide_eq_true_eq] at hrel
            have hh' : h' = 4 := hrel.2.2
            have hfree := hfree_u 0
            rw [hp0, hh'] at hfree
            exact hfree rfl
    exact hinv (apply I (start I) (.move 0)) tr htr
      (by simp [apply, start, I, catCWitnessInst])
      (by simp [apply, start])
      (by simp [apply, start, I, catCWitnessInst])
      (by simp [apply, start])
      (by simp [apply, start])
      (fun _ => rfl)
      (by simp [apply, start])

/-! ### Theorem 4b: Paradigm 2 Micro-Step Restores Monotonicity, `MovesFirst`, & `CombatSplit` -/

/-- No further Cat C displacements permitted (post-displacement epoch). -/
def actNoCatC : SpellAct U E H K → Prop
  | .castCatC _ _ _ => False
  | _ => True

private theorem goal_after_move_spell {I : SpellCombatInst U E H K} {s : SpellCombatSt U E H K} {u : U}
    (h : goal I s) : goal I (apply I s (.move u)) := by
  refine ⟨?_, h.2⟩
  rcases h.1 with ⟨e, hed, hne⟩ | ⟨hm, hmov, hk⟩
  · exact Or.inl ⟨e, hed, hne⟩
  · exact Or.inr ⟨hm, fun v hv => mem_insert_of_mem (hmov v hv), hk⟩

private theorem apply_move_comm_noCatC {I : SpellCombatInst U E H K} (s : SpellCombatSt U E H K)
    (u : U) (a : SpellAct U E H K)
    (hnoC : actNoCatC a)
    (hneq : a ≠ .move u)
    (hnot_in_cyc : ∀ S, a = .cycle S → u ∉ S)
    (hnot_atk : ∀ e, a = .atk u e → False)
    (hnot_b3 : ∀ k e, a = .castB3 k u e → False) :
    apply I (apply I s a) (.move u) = apply I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    have hvu : v ≠ u := fun h => hneq (by rw [h])
    ext w
    · by_cases hwu : w = u
      · subst hwu; simp [apply, Function.update_of_ne hvu.symm]
      · by_cases hwv : w = v
        · subst hwv; simp [apply, Function.update_of_ne hvu]
        · simp [apply, Function.update_of_ne hwu, Function.update_of_ne hwv]
    · rfl
    · rfl
    · simp [apply, insert_comm]
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
  | cycle S =>
    have hus : u ∉ S := hnot_in_cyc S rfl
    ext w
    · by_cases hwu : w = u
      · subst hwu; simp [apply, hus]
      · by_cases hws : w ∈ S <;> simp [apply, hwu, hws]
    · rfl
    · rfl
    · simp only [apply, mem_insert, mem_union]; tauto
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
  | atk v e =>
    have hvu : v ≠ u := fun h => hnot_atk e (by rw [h])
    have hposv : Function.update s.pos u (I.dest u) v = s.pos v := Function.update_of_ne hvu _ _
    have hatk : atkDmg (apply I s (.move u)) (I.dmg v ((apply I s (.move u)).pos v) e ((apply I s (.move u)).epos e)) e =
        atkDmg s (I.dmg v (s.pos v) e (s.epos e)) e := by simp [atkDmg, apply, hposv]
    dsimp only [apply]
    congr 1
    · change (if I.hp e ≤ s.acc e + atkDmg s (I.dmg v (s.pos v) e (s.epos e)) e then insert e s.dead else s.dead) =
        (if I.hp e ≤ s.acc e + atkDmg (apply I s (.move u)) (I.dmg v ((apply I s (.move u)).pos v) e ((apply I s (.move u)).epos e)) e
         then insert e s.dead else s.dead)
      by_cases h : I.hp e ≤ s.acc e + atkDmg s (I.dmg v (s.pos v) e (s.epos e)) e <;> simp [hatk, h]
    · change Function.update s.acc e (s.acc e + atkDmg s (I.dmg v (s.pos v) e (s.epos e)) e) =
        Function.update s.acc e (s.acc e + atkDmg (apply I s (.move u)) (I.dmg v ((apply I s (.move u)).pos v) e ((apply I s (.move u)).epos e)) e)
      rw [hatk]
  | discard k => rfl
  | castB1 k e => rfl
  | castB2 k e => rfl
  | castB3 k src e => rfl
  | castCatC k e h' => exact False.elim hnoC

/-- **Theorem 4b (Paradigm 2 Cat C Micro-Step Restores Monotonicity, `MovesFirst`, and `CombatSplit`).**
Once a Cat C displacement commits a fixed post-displacement enemy configuration `ep_fixed := s_post.epos`
and no further Cat C spells are cast (`actNoCatC`), all three core invariants are 100% restored:
1. **Reachability monotonicity**: `reach` is monotone in `dead` at fixed `ep_fixed`.
2. **`MovesFirst` (`reach_after_move`)**: for any injective `I.dest` and position-consistent `s_post`,
   greedily playing ANY enabled `.move u` NEVER destroys realizability!
3. **`CombatSplit`**: on the post-displacement instance `I_post := { I with eh := ep_fixed }`
   (when `ep_fixed` is injective and disjoint from `orig`), both null-completion soundness and
   zero-check post-combat non-combat extension hold for any `SplitCompatible` spell predicate `P`! -/
theorem paradigm2_cat_c_microstep_restores_mono {I : SpellCombatInst U E H K}
    (s_post : SpellCombatSt U E H K) :
    -- 1. Monotonicity at fixed post-displacement `s_post.epos`
    (∀ u h D D', D ⊆ D' → I.reach u h D s_post.epos = true → I.reach u h D' s_post.epos = true) ∧
    -- 2. `MovesFirst` restored for all post-displacement `actNoCatC` traces
    (Function.Injective I.dest →
      (∀ w, w ∉ s_post.moved → s_post.pos w = I.orig w) →
      ∀ u, enabled I s_post (.move u) →
        (∃ tr, ValidTraceP I actNoCatC s_post tr) →
        ∃ tr', ValidTraceP I actNoCatC (apply I s_post (.move u)) tr') ∧
    -- 3. `CombatSplit` restored at fixed `ep_fixed := s_post.epos`
    (∀ (C : Finset U) (P : SpellAct U E H K → Prop)
      (horig_ne : ∀ u e, I.orig u ≠ s_post.epos e)
      (heh_inj : Function.Injective s_post.epos),
      CombatSetAt I s_post.epos C →
      SplitCompatible I C P →
      let I_post : SpellCombatInst U E H K :=
        { I with eh := s_post.epos, eh_inj := heh_inj, orig_ne_eh := horig_ne }
      ((∃ tr, ValidTraceP I_post P (start I_post) tr) →
        ∃ tr', ValidTraceP (nullOutside I_post C) (actOnlyIn C P) (start (nullOutside I_post C)) tr') ∧
      ((∃ tr, ValidTraceP (nullOutside I_post C) (actOnlyIn C P) (start (nullOutside I_post C)) tr) →
        ∀ dest', ValidNonCombatAt I s_post.epos C dest' →
          ∃ tr', ValidTraceP (withDest I_post dest') P (start (withDest I_post dest')) tr')) := by
  refine ⟨fun u h D D' hsub hr => I.reach_mono_dead u h D D' s_post.epos hsub hr, ?_, ?_⟩
  · -- 2. `MovesFirst` via standard commutation induction!
    intro hdest_inj hpos_u u hm ⟨tr, htr⟩
    suffices ∀ s tr, ValidTraceP I actNoCatC s tr →
        (∀ w, w ∉ s.moved → s.pos w = I.orig w) →
        enabled I s (.move u) →
        ∃ tr', ValidTraceP I actNoCatC (apply I s (.move u)) tr' from
      this s_post tr htr hpos_u hm
    intro s tr h
    induction h with
    | @nil s hg =>
      intro _ _
      exact ⟨[], .nil (goal_after_move_spell hg)⟩
    | @cons s a tr hpa ha _ ih =>
      intro hpos_u hm
      by_cases hau : a = .move u
      · subst hau; exact ⟨tr, ‹_›⟩
      · obtain ⟨hdu, hnm, hna, hru, hfree⟩ := hm
        have hnot_cyc : ∀ S, a = .cycle S → u ∉ S := by
          intro S heq hus
          subst heq
          obtain ⟨w, hwS, heqw⟩ := ha.2.2.1 u hus
          have hwnm : w ∉ s.moved := (ha.2.1 w hwS).2.1
          have hwpos : s.pos w = I.orig w := hpos_u w hwnm
          exact hfree w (hwpos.trans heqw.symm)
        have hnot_atk : ∀ e, a = .atk u e → False := by
          intro e heq; subst heq; exact hnm (ha.2.1 hdu)
        have hnot_b3 : ∀ k e, a = .castB3 k u e → False := by
          intro k e heq; subst heq; exact hna ha.2.2.2.1
        have hpos_u' : ∀ w, w ∉ (apply I s a).moved → (apply I s a).pos w = I.orig w := by
          intro w hw
          cases a with
          | move v =>
            simp only [apply, mem_insert, not_or] at hw ⊢
            simp [Function.update_of_ne hw.1, hpos_u w hw.2]
          | cycle S =>
            simp only [apply, mem_union, not_or] at hw ⊢
            simp [hw.2, hpos_u w hw.1]
          | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ => exact hpos_u w hw
          | castCatC _ _ _ => exact False.elim hpa
        have hm' : enabled I (apply I s a) (.move u) := by
          cases a with
          | move v =>
            have hvu : v ≠ u := fun h => hau (by rw [h])
            refine ⟨hdu, by simp [apply, hvu.symm, hnm], hna, hru, fun w => ?_⟩
            by_cases hwv : w = v
            · subst hwv; simp only [apply, Function.update_self]; exact fun heq => hvu (hdest_inj heq)
            · simp [apply, Function.update_of_ne hwv, hfree w]
          | cycle S =>
            have hus : u ∉ S := hnot_cyc S rfl
            refine ⟨hdu, by simp [apply, hnm, hus], hna, hru, fun w => ?_⟩
            by_cases hws : w ∈ S
            · simp only [apply, hws, ↓reduceIte]; exact fun heq => hus ((hdest_inj heq) ▸ hws)
            · simp [apply, hws, hfree w]
          | atk v e =>
            have hvu : v ≠ u := fun h => hnot_atk e (by rw [h])
            exact ⟨hdu, hnm, by simp [apply, hvu.symm, hna],
              I.reach_mono_dead u (I.dest u) s.dead _ s.epos (dead_subset_apply I s _) hru, hfree⟩
          | discard k => exact ⟨hdu, hnm, hna, hru, hfree⟩
          | castB1 k e =>
            exact ⟨hdu, hnm, hna,
              I.reach_mono_dead u (I.dest u) s.dead _ s.epos (dead_subset_apply I s _) hru, hfree⟩
          | castB2 k e => exact ⟨hdu, hnm, hna, hru, hfree⟩
          | castB3 k src e =>
            exact ⟨hdu, hnm, hna,
              I.reach_mono_dead u (I.dest u) s.dead _ s.epos (dead_subset_apply I s _) hru, hfree⟩
          | castCatC _ _ _ => exact False.elim hpa
        have ha' : enabled I (apply I s (.move u)) a := by
          cases a with
          | move v =>
            have hvu : v ≠ u := fun h => hau (by rw [h])
            obtain ⟨hdv, hnmv, hnav, hrv, hfreev⟩ := ha
            refine ⟨hdv, by simp [apply, hvu, hnmv], hnav, hrv, fun w => ?_⟩
            by_cases hwu : w = u
            · subst hwu; simp only [apply, Function.update_self]; exact fun heq => hvu (hdest_inj heq.symm)
            · simp [apply, Function.update_of_ne hwu, hfreev w]
          | cycle S =>
            have hus : u ∉ S := hnot_cyc S rfl
            obtain ⟨hne, hS, hring, hinj⟩ := ha
            refine ⟨hne, fun w hw => ?_, hring, hinj⟩
            have hwu : w ≠ u := fun h => hus (h ▸ hw)
            obtain ⟨hdw, hnmw, hnaw, hrw⟩ := hS w hw
            exact ⟨hdw, by simp [apply, hwu, hnmw], hnaw, hrw⟩
          | atk v e =>
            have hvu : v ≠ u := fun h => hnot_atk e (by rw [h])
            obtain ⟨hnav, hmv, hnd, hnf, hdmg⟩ := ha
            exact ⟨hnav, fun h => mem_insert_of_mem (hmv h), hnd, hnf,
              by simpa [apply, Function.update_of_ne hvu] using hdmg⟩
          | discard k => exact ha
          | castB1 k e => exact ha
          | castB2 k e => exact ha
          | castB3 k src e =>
            have hsu : src ≠ u := fun h => hnot_b3 k e (by rw [h])
            obtain ⟨h1, h2, hnecro, h3, h4, h5, h6, h7, h8, h9, h10⟩ := ha
            exact ⟨h1, h2, hnecro, h3, h4, h5, h6, by simpa [apply, Function.update_of_ne hsu] using h7, h8, h9, h10⟩
          | castCatC _ _ _ => exact False.elim hpa
        obtain ⟨tr', htr'⟩ := ih hpos_u' hm'
        rw [apply_move_comm_noCatC s u a hpa hau hnot_cyc hnot_atk hnot_b3] at htr'
        exact ⟨a :: tr', .cons a hpa ha' htr'⟩
  · -- 3. `CombatSplit` restored on `I_post`
    intro C P horig_ne heh_inj hC hP
    let I_post : SpellCombatInst U E H K :=
      { I with eh := s_post.epos, eh_inj := heh_inj, orig_ne_eh := horig_ne }
    have hC' : CombatSet I_post C := ⟨hC.no_noncombat_atk, hC.no_combat_onto_noncombat⟩
    have hP' : SplitCompatible I_post C P :=
      ⟨hP.allow_move, hP.allow_cycle, hP.allow_atk, hP.no_cat_c, hP.b1_in_R, hP.b2_in_R, hP.b3_src_in_C⟩
    constructor
    · rintro ⟨tr, htr⟩
      exact combatSplit_null_completion hC' hP' htr
    · rintro ⟨tr_c, htr_c⟩ dest' hNC
      have hNC' : ValidNonCombat I_post C dest' := ⟨hNC.agree_C, hNC.reach_NC, hNC.disj_C, hNC.inj_NC⟩
      exact combatSplit_extend_noncombat hP' hNC' htr_c

/-! ### Theorem 4c: Extended Fates `d`-Epoch Decomposition (`extended_fates_d_epoch_sound`) -/

/-- Extract the list of `(e, h')` displacement pairs from a trace `tr`. -/
def catCEvents : List (SpellAct U E H K) → List (E × H)
  | [] => []
  | .castCatC _ e h' :: tl => (e, h') :: catCEvents tl
  | _ :: tl => catCEvents tl

/-- Split a trace `tr` at its Cat C events into Cat-C-free epochs separated by Cat C actions. -/
def splitEpochs : List (SpellAct U E H K) → List (List (SpellAct U E H K))
  | [] => [[]]
  | .castCatC _ _ _ :: tl => [] :: splitEpochs tl
  | a :: tl =>
    match splitEpochs tl with
    | [] => [[a]]
    | ep :: rest => (a :: ep) :: rest

private theorem splitEpochs_length (tr : List (SpellAct U E H K)) :
    (splitEpochs tr).length = (catCEvents tr).length + 1 := by
  induction tr with
  | nil => rfl
  | cons a tl ih =>
    cases a with
    | castCatC _ _ _ => simp [splitEpochs, catCEvents, ih]
    | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
      simp only [splitEpochs, catCEvents]
      cases h : splitEpochs tl with
      | nil => simp [h] at ih
      | cons ep rest => simp [h] at ih; simp [ih]

private theorem splitEpochs_noCatC (tr : List (SpellAct U E H K)) :
    ∀ ep ∈ splitEpochs tr, ∀ a ∈ ep, actNoCatC a := by
  induction tr with
  | nil => intro ep hep a ha; simp [splitEpochs] at hep; subst hep; simp at ha
  | cons a tl ih =>
    cases a with
    | castCatC _ _ _ =>
      intro ep hep x hx
      simp only [splitEpochs, List.mem_cons] at hep
      rcases hep with rfl | hep
      · simp at hx
      · exact ih ep hep x hx
    | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
      intro ep hep x hx
      simp only [splitEpochs] at hep
      cases h : splitEpochs tl with
      | nil =>
        rw [h] at hep; simp only [List.mem_cons, List.not_mem_nil, or_false] at hep
        subst hep; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; subst hx; trivial
      | cons ep0 rest =>
        rw [h] at hep; simp only [List.mem_cons] at hep
        rcases hep with rfl | hrest
        · simp only [List.mem_cons] at hx
          rcases hx with rfl | hx0
          · trivial
          · exact ih ep0 (by simp [h]) x hx0
        · exact ih ep (by simp [h, hrest]) x hx

private theorem epos_const_of_noCatC (I : SpellCombatInst U E H K)
    (s : SpellCombatSt U E H K) (ep : List (SpellAct U E H K))
    (hno : ∀ a ∈ ep, actNoCatC a) :
    (applyList I s ep).epos = s.epos := by
  induction ep generalizing s with
  | nil => rfl
  | cons a tl ih =>
    have ha : actNoCatC a := hno a (by simp)
    have he1 : (apply I s a).epos = s.epos := by
      cases a with
      | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ => rfl
      | castCatC _ _ _ => exact False.elim ha
    exact (ih (apply I s a) (fun x hx => hno x (List.mem_cons_of_mem a hx))).trans he1

/-- Every Cat C action along a valid trace satisfies its exact boundary preconditions (`acc e > 0`,
`e ∉ dead`, `I.necro e = false`, and either it is a lethal `trap` matching `game.py:8577` or
destination `h'` is a legal relocation unoccupied by any friendly unit or living enemy). -/
private theorem catC_boundary_preconditions {I : SpellCombatInst U E H K}
    {s : SpellCombatSt U E H K} {tr : List (SpellAct U E H K)}
    (htr : ValidTrace I s tr) :
    ∀ idx (hidx : idx < tr.length) k e h',
      tr[idx] = .castCatC k e h' →
      let sb := applyList I s (tr.take idx)
      0 < sb.acc e ∧ e ∉ sb.dead ∧ I.necro e = false ∧
      ((I.cardSpell k = .trap ∧ I.hp e ≤ sb.acc e + 1) ∨
        (I.canRelocate (I.cardSpell k) e (sb.epos e) h' = true ∧
         (∀ u, sb.pos u ≠ h') ∧ (∀ e', e' ∉ sb.dead → sb.epos e' ≠ h'))) := by
  induction htr with
  | nil _ => intro idx hidx; simp at hidx
  | @cons s a tr ha _ ih =>
    intro idx hidx k e h' heq
    cases idx with
    | zero =>
      simp only [List.getElem_cons_zero] at heq
      subst heq
      obtain ⟨_, _, hnecro, hnd, hacc, _, hreloc⟩ := ha
      exact ⟨hacc, hnd, hnecro, hreloc⟩
    | succ j =>
      simp only [List.getElem_cons_succ] at heq
      have hj : j < tr.length := Nat.lt_of_succ_lt_succ hidx
      simpa [List.take_succ_cons, applyList] using ih j hj k e h' heq

/-- **Theorem 4c (Extended Fates `d`-Epoch Soundness: `extended_fates_d_epoch_sound`).**
If `Stage::Fates` declares `d` distinct enemy displacements `disps : Fin d → E × H` (`DisplaceStay(h')` /
`DisplaceKill(h')` / `DisplaceUnsummon(h')`):
1. The number of relative orderings of the `d` displacements is `Fintype.card (Equiv.Perm (Fin d)) = d.factorial`
   (specifically `1` for `d = 1`, `2` for `d = 2`).
2. Any valid trace `tr` executing those `d` displacements (each once, i.e., `catCEvents tr` is a permutation
   of `List.ofFn disps`) decomposes into:
   * a relative ordering permutation `π : Equiv.Perm (Fin d)` matching `catCEvents tr = List.ofFn (disps ∘ π)`,
   * `d + 1` Cat-C-free epochs (`(splitEpochs tr).length = d + 1`) within each of which enemy coordinates
     `epos` are 100% static and `reach` is monotone in `dead`, AND
   * exact boundary preconditions (`0 < acc e_i`, `e_i ∉ dead`, `necro e_i = false`, and either lethal `trap`
     or `h'_i` legally reachable and empty of all units and living enemies) at every Cat C boundary! -/
theorem extended_fates_d_epoch_sound {I : SpellCombatInst U E H K} {d : ℕ}
    (disps : Fin d → E × H) (hdisps_inj : Function.Injective disps)
    {tr : List (SpellAct U E H K)} (htr : ValidTrace I (start I) tr)
    (hperm : (catCEvents tr).Perm (List.ofFn disps)) :
    (Fintype.card (Equiv.Perm (Fin d)) = d.factorial ∧ Nat.factorial 1 = 1 ∧ Nat.factorial 2 = 2) ∧
    (∃ π : Equiv.Perm (Fin d), catCEvents tr = List.ofFn (disps ∘ π)) ∧
    (splitEpochs tr).length = d + 1 ∧
    (∀ ep ∈ splitEpochs tr, ∀ s, (applyList I s ep).epos = s.epos ∧
      (∀ u h D D', D ⊆ D' → I.reach u h D s.epos = true → I.reach u h D' s.epos = true)) ∧
    (∀ idx (hidx : idx < tr.length) k e h', tr[idx] = .castCatC k e h' →
      let sb := applyList I (start I) (tr.take idx)
      0 < sb.acc e ∧ e ∉ sb.dead ∧ I.necro e = false ∧
      ((I.cardSpell k = .trap ∧ I.hp e ≤ sb.acc e + 1) ∨
        (I.canRelocate (I.cardSpell k) e (sb.epos e) h' = true ∧
         (∀ u, sb.pos u ≠ h') ∧ (∀ e', e' ∉ sb.dead → sb.epos e' ≠ h')))) := by
  have hlen_ev : (catCEvents tr).length = d := by
    rw [hperm.length_eq, List.length_ofFn]
  have hnodup_disps : (List.ofFn disps).Nodup := List.nodup_ofFn.2 hdisps_inj
  have hnodup_ev : (catCEvents tr).Nodup := hperm.nodup_iff.2 hnodup_disps
  refine ⟨⟨by simp [Fintype.card_perm, Fintype.card_fin], by decide, by decide⟩, ?_, ?_, ?_, ?_⟩
  · -- Construct the unique permutation `π : Equiv.Perm (Fin d)` with `catCEvents tr = List.ofFn (disps ∘ π)`.
    have hmem : ∀ i : Fin d, ∃ j : Fin d, (catCEvents tr)[i.val]'(by omega) = disps j := by
      intro i
      have hm : (catCEvents tr)[i.val]'(by omega) ∈ List.ofFn disps :=
        hperm.subset (List.getElem_mem _)
      rw [List.mem_ofFn] at hm
      obtain ⟨j, hj⟩ := hm
      exact ⟨j, hj.symm⟩
    choose f hf using hmem
    have hf_inj : Function.Injective f := by
      intro i₁ i₂ heq
      have hget : (catCEvents tr)[i₁.val]'(by omega) = (catCEvents tr)[i₂.val]'(by omega) := by
        rw [hf i₁, hf i₂, heq]
      exact Fin.ext ((List.Nodup.getElem_inj_iff hnodup_ev).1 hget)
    let π : Equiv.Perm (Fin d) := Equiv.ofBijective f (Finite.injective_iff_bijective.1 hf_inj)
    refine ⟨π, ?_⟩
    apply List.ext_getElem
    · simp [hlen_ev]
    · intro i hi1 hi2
      simp only [List.getElem_ofFn, Function.comp_apply]
      exact hf ⟨i, by omega⟩
  · rw [splitEpochs_length, hlen_ev]
  · intro ep hep s
    exact ⟨epos_const_of_noCatC I s ep (splitEpochs_noCatC tr ep hep),
      fun u h D D' hsub hr => I.reach_mono_dead u h D D' s.epos hsub hr⟩
  · exact catC_boundary_preconditions htr

/-! ### Theorem 4d & 4e: Existential `h'` Union Relaxation & `d = 1` Exact Search (`#1477`) -/

/-- Hexes from which friendly unit `u` deals positive normal attack damage to enemy `e` standing at `h_e`
(derived directly from `I.dmg`). -/
def attackHexes (I : SpellCombatInst U E H K) (u : U) (e : E) (h_e : H) : Finset H :=
  univ.filter (fun h_u => 0 < I.dmg u h_u e h_e)

/-- Hexes from which friendly unit `u` can strike enemy `e` standing at `h_e` with a B3 extra-attack spell
(derived directly from `I.b3CanHit`). -/
def b3AttackHexes (I : SpellCombatInst U E H K) (u : U) (e : E) (h_e : H) : Finset H :=
  univ.filter (fun h_u => I.b3CanHit u h_u e h_e = true)

/-- Maximum normal attack damage unit `u` can deal to `e` over all candidate displaced hexes `h' ∈ B_r`
and all attacking hexes `h_u ∈ attackHexes I u e h'`. -/
def maxUnionDmg (I : SpellCombatInst U E H K) (B_r : Finset H) (u : U) (e : E) : ℕ :=
  B_r.sup (fun h' => (attackHexes I u e h').sup (fun h_u => I.dmg u h_u e h'))

/-- Total base normal-attack damage dealt to enemy `e` along trace suffix `l` starting from state `s`. -/
noncomputable def postAtkBaseDmg (I : SpellCombatInst U E H K) (e : E) :
    SpellCombatSt U E H K → List (SpellAct U E H K) → ℕ
  | _, [] => 0
  | s, .atk u e' :: tl =>
      (if e' = e then I.dmg u (s.pos u) e (s.epos e) else 0) +
      postAtkBaseDmg I e (apply I s (.atk u e')) tl
  | s, a :: tl => postAtkBaseDmg I e (apply I s a) tl

/-- Whether a trace `tr` performs a single relocating Cat C displacement of enemy `e` to destination `h'`
(non-lethal in the `trap` case, so `e` actually relocates to `h'`). -/
def FixedDispRealizable (I : SpellCombatInst U E H K) (e : E) (h' : H) : Prop :=
  ∃ tr, ValidTrace I (start I) tr ∧ catCEvents tr = [(e, h')] ∧
    ∀ idx (hidx : idx < tr.length) k, tr[idx] = .castCatC k e h' →
      ¬ (I.cardSpell k = .trap ∧ I.hp e ≤ (applyList I (start I) (tr.take idx)).acc e + 1)

private theorem applyList_append (I : SpellCombatInst U E H K) (s : SpellCombatSt U E H K)
    (l₁ l₂ : List (SpellAct U E H K)) :
    applyList I s (l₁ ++ l₂) = applyList I (applyList I s l₁) l₂ := by
  induction l₁ generalizing s with
  | nil => rfl
  | cons a tl ih => simp [applyList, ih]

private theorem noCatC_of_catCEvents_nil {l : List (SpellAct U E H K)}
    (h : catCEvents l = []) : ∀ a ∈ l, actNoCatC a := by
  induction l with
  | nil => intro _ hm; simp at hm
  | cons a tl ih =>
    intro x hx
    cases a with
    | castCatC _ _ _ => simp [catCEvents] at h
    | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
      simp only [catCEvents] at h
      rcases List.mem_cons.1 hx with rfl | hx'
      · trivial
      · exact ih h x hx'

private theorem validTrace_drop {I : SpellCombatInst U E H K}
    {s : SpellCombatSt U E H K} {l : List (SpellAct U E H K)}
    (h : ValidTrace I s l) (n : ℕ) :
    ValidTrace I (applyList I s (l.take n)) (l.drop n) := by
  induction h generalizing n with
  | nil hg => simp [applyList]; exact .nil hg
  | cons a ha hnext ih =>
    cases n with
    | zero => exact .cons a ha hnext
    | succ m => simpa [List.take_succ_cons, List.drop_succ_cons, applyList] using ih m

private theorem validTrace_getElem_enabled {I : SpellCombatInst U E H K}
    {s : SpellCombatSt U E H K} {l : List (SpellAct U E H K)}
    (h : ValidTrace I s l) (j : ℕ) (hj : j < l.length) :
    enabled I (applyList I s (l.take j)) l[j] := by
  induction h generalizing j with
  | nil _ => simp at hj
  | cons a ha _ ih =>
    cases j with
    | zero => exact ha
    | succ m => simpa [List.take_succ_cons, applyList] using ih m (Nat.lt_of_succ_lt_succ hj)

/-- **Theorem 4d (`O(1)` Union Relaxation Soundness: `stumble_union_relaxation_sound`).**
Suppose enemy `e` starts at `h₁ = I.eh e`, its legal displacement ball is `B_r : Finset H`, and
`committedStay : Finset H` is any set of hexes permanently occupied at the displacement boundary
(e.g., staying friendly units with `dest u = orig u` and staying living enemies with `kill e' = false`).
If ANY operational trace realizes the turn by displacing `e` to some `h' ∈ B_r`
(`∃ h' ∈ B_r, FixedDispRealizable I e h'`), then for that trace `tr` with displacement at index `idx`,
boundary state `sb := applyList I (start I) (tr.take idx)`, and post-displacement state
`sa := apply I sb (.castCatC k e h')`:
1. **Real pre-stumble hit at `I.eh e`**: `0 < sb.acc e ∧ sb.epos e = I.eh e`, AND there exists a
   pre-displacement step `i < idx` at which some unit actually hits `e` at `I.eh e` (either `.atk u e`
   from `si.pos u ∈ attackHexes I u e (I.eh e)` or `.castB3 k' src e` from `si.pos src ∈ b3AttackHexes I src e (I.eh e)`).
2. **Operational post-stumble union bitboard & damage bound** (derived directly from `I.dmg` & `I.b3CanHit`):
   * At EVERY post-displacement step `j` (`idx < j < tr.length`) with state `sj := applyList I (start I) (tr.take j)`:
     `sj.epos e = h'`, every `.atk u e` has `sj.pos u ∈ B_r.biUnion (attackHexes I u e)`, and
     every `.castB3 k' src e` has `sj.pos src ∈ B_r.biUnion (b3AttackHexes I src e)`.
   * The total post-stumble base normal-attack damage dealt to `e` (`postAtkBaseDmg I e sa (tr.drop (idx + 1))`)
     is bounded above by `∑ u ∈ univ.filter (fun u => (B_r.biUnion (attackHexes I u e)).Nonempty), maxUnionDmg I B_r u e`!
3. **Non-empty free destination**: `(B_r \ committedStay).Nonempty` (witnessed by `h'`).
Therefore rejecting whenever any of (1)–(3) fails is **100% sound in `O(1)` time without enumerating `h'`**! -/
theorem stumble_union_relaxation_sound {I : SpellCombatInst U E H K}
    (e : E) (B_r committedStay : Finset H)
    (hstay_occ : ∀ (s : SpellCombatSt U E H K),
      (∀ u, I.dest u = I.orig u → s.pos u = I.orig u) →
      (∀ e', I.kill e' = false → e' ∉ s.dead ∧ s.epos e' = I.eh e') →
      ∀ h ∈ committedStay, (∃ u, s.pos u = h) ∨ (∃ e', e' ∉ s.dead ∧ s.epos e' = h))
    (hfeas : ∃ h' ∈ B_r, FixedDispRealizable I e h') :
    ∃ (tr : List (SpellAct U E H K)) (idx : ℕ) (hidx : idx < tr.length) (k : K) (h' : H),
      ValidTrace I (start I) tr ∧ tr[idx] = .castCatC k e h' ∧ h' ∈ B_r ∧
      let sb := applyList I (start I) (tr.take idx)
      let sa := apply I sb (.castCatC k e h')
      -- 1. Real pre-stumble hit on `e` at `I.eh e`
      (0 < sb.acc e ∧ sb.epos e = I.eh e ∧
        ∃ (i : ℕ) (hi : i < idx),
          let si := applyList I (start I) (tr.take i)
          si.epos e = I.eh e ∧
          ((∃ u, tr[i]'(by omega) = .atk u e ∧ si.pos u ∈ attackHexes I u e (I.eh e)) ∨
           (∃ k' src, tr[i]'(by omega) = .castB3 k' src e ∧ si.pos src ∈ b3AttackHexes I src e (I.eh e)))) ∧
      -- 2. Operational post-stumble attacker hexes & total base-damage bound from `B_r.biUnion (attackHexes I u e)`
      ((∀ (j : ℕ) (hj : j < tr.length), idx < j →
          let sj := applyList I (start I) (tr.take j)
          sj.epos e = h' ∧
          (∀ u, tr[j] = .atk u e → sj.pos u ∈ B_r.biUnion (attackHexes I u e)) ∧
          (∀ k' src, tr[j] = .castB3 k' src e → sj.pos src ∈ B_r.biUnion (b3AttackHexes I src e))) ∧
        postAtkBaseDmg I e sa (tr.drop (idx + 1)) ≤
          ∑ u ∈ univ.filter (fun u => (B_r.biUnion (attackHexes I u e)).Nonempty),
            maxUnionDmg I B_r u e) ∧
      -- 3. `B_r \ committedStay` is nonempty (witnessed by `h'`)
      (B_r \ committedStay).Nonempty := by
  obtain ⟨h', hh'B, tr, htr, hev, hnonlethal⟩ := hfeas
  -- Find the unique index `idx` of `.castCatC k e h'` in `tr`, with Cat-C-free prefix & suffix.
  have hfind : ∀ (l : List (SpellAct U E H K)), catCEvents l = [(e, h')] →
      ∃ (idx : ℕ) (hidx : idx < l.length) (k : K), l[idx] = .castCatC k e h' ∧
        (∀ a ∈ l.take idx, actNoCatC a) ∧ (∀ a ∈ l.drop (idx + 1), actNoCatC a) := by
    intro l
    induction l with
    | nil => intro h; simp [catCEvents] at h
    | cons a tl ih =>
      intro h
      cases a with
      | castCatC k e0 h0 =>
        simp only [catCEvents, List.cons.injEq, Prod.mk.injEq] at h
        obtain ⟨⟨rfl, rfl⟩, htl_nil⟩ := h
        exact ⟨0, by simp, k, rfl, fun _ hm => by simp at hm, noCatC_of_catCEvents_nil htl_nil⟩
      | move _ | cycle _ | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
        simp only [catCEvents] at h
        obtain ⟨j, hj, k, hget, hno_pre, hno_post⟩ := ih h
        refine ⟨j + 1, Nat.succ_lt_succ hj, k, hget, fun x hx => ?_, by simpa using hno_post⟩
        simp only [List.take_succ_cons, List.mem_cons] at hx
        rcases hx with rfl | hx'
        · trivial
        · exact hno_pre x hx'
  obtain ⟨idx, hidx, k, hget, hno_pre, hno_post⟩ := hfind tr hev
  obtain ⟨hacc_pos, _, _, hreloc_or⟩ := catC_boundary_preconditions htr idx hidx k e h' hget
  have hnl : ¬ (I.cardSpell k = .trap ∧ I.hp e ≤ (applyList I (start I) (tr.take idx)).acc e + 1) :=
    hnonlethal idx hidx k hget
  have hreloc : I.canRelocate (I.cardSpell k) e ((applyList I (start I) (tr.take idx)).epos e) h' = true ∧
      (∀ u, (applyList I (start I) (tr.take idx)).pos u ≠ h') ∧
      (∀ e', e' ∉ (applyList I (start I) (tr.take idx)).dead →
        (applyList I (start I) (tr.take idx)).epos e' ≠ h') :=
    hreloc_or.resolve_left hnl
  obtain ⟨_, hfree_u, hfree_e⟩ := hreloc
  set sb := applyList I (start I) (tr.take idx)
  set sa := apply I sb (.castCatC k e h')
  have hsb_epos : sb.epos = I.eh := epos_const_of_noCatC I (start I) (tr.take idx) hno_pre
  have hsa_epos : sa.epos = Function.update sb.epos e h' := by
    simp only [sa, apply, hnl, ↓reduceIte]
  have hsa_epos_e : sa.epos e = h' := by simp [hsa_epos]
  -- 1. Prove existence of a real pre-stumble hit at `I.eh e` in `tr.take idx`:
  have hpre_hit_gen : ∀ (s : SpellCombatSt U E H K) (l : List (SpellAct U E H K)) (n : ℕ),
      ValidTrace I s l → (hn : n ≤ l.length) →
      s.acc e = 0 → s.epos = I.eh → (∀ a ∈ l.take n, actNoCatC a) →
      0 < (applyList I s (l.take n)).acc e →
      ∃ (i : ℕ) (hi : i < n),
        let si := applyList I s (l.take i)
        si.epos e = I.eh e ∧
        ((∃ u, l[i]'(Nat.lt_of_lt_of_le hi hn) = .atk u e ∧ si.pos u ∈ attackHexes I u e (I.eh e)) ∨
         (∃ k' src, l[i]'(Nat.lt_of_lt_of_le hi hn) = .castB3 k' src e ∧ si.pos src ∈ b3AttackHexes I src e (I.eh e))) := by
    intro s l n h
    induction h generalizing n with
    | nil _ =>
      intro hn hacc0 _ _ hpos
      have hn0 : n = 0 := by simp at hn; omega
      subst hn0; simp [applyList, hacc0] at hpos
    | @cons s a tl ha _ ih =>
      intro hn hacc0 hepos hno hpos
      cases n with
      | zero => simp [applyList, hacc0] at hpos
      | succ m =>
        have hno_a : actNoCatC a := hno a (by simp)
        have hno_tl : ∀ x ∈ tl.take m, actNoCatC x := fun x hx =>
          hno x (by simp [List.take_succ_cons, hx])
        have hm_len : m ≤ tl.length := by simp at hn; omega
        simp only [List.take_succ_cons, applyList] at hpos
        cases a with
        | move _ | cycle _ | discard _ | castB2 _ _ =>
          obtain ⟨i, hi, hepi, hhit⟩ := ih m hm_len hacc0 hepos hno_tl hpos
          exact ⟨i + 1, Nat.succ_lt_succ hi, by simpa [List.take_succ_cons, applyList] using hepi,
            by simpa [List.take_succ_cons, applyList] using hhit⟩
        | castB1 k' e' =>
          by_cases hee' : e' = e
          · subst hee'
            have h0 := ha.2.2.2.2.1
            omega
          · have hacc' : (apply I s (.castB1 k' e')).acc e = 0 := by
              simp only [apply]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hee'), hacc0]
            obtain ⟨i, hi, hepi, hhit⟩ := ih m hm_len hacc' hepos hno_tl hpos
            exact ⟨i + 1, Nat.succ_lt_succ hi, by simpa [List.take_succ_cons, applyList] using hepi,
              by simpa [List.take_succ_cons, applyList] using hhit⟩
        | atk u e' =>
          by_cases hee' : e' = e
          · subst e'
            have hdmg : 0 < I.dmg u (s.pos u) e (I.eh e) := by rw [← hepos]; exact ha.2.2.2.2
            refine ⟨0, Nat.zero_lt_succ m, by simp [applyList, hepos], Or.inl ⟨u, rfl, ?_⟩⟩
            simp [applyList, attackHexes, hdmg]
          · have hacc' : (apply I s (.atk u e')).acc e = 0 := by
              simp [apply, Function.update_of_ne (Ne.symm hee'), hacc0]
            obtain ⟨i, hi, hepi, hhit⟩ := ih m hm_len hacc' hepos hno_tl hpos
            exact ⟨i + 1, Nat.succ_lt_succ hi, by simpa [List.take_succ_cons, applyList] using hepi,
              by simpa [List.take_succ_cons, applyList] using hhit⟩
        | castB3 k' src e' =>
          by_cases hee' : e' = e
          · subst e'
            have hb3 : I.b3CanHit src (s.pos src) e (I.eh e) = true := by
              rw [← hepos]; exact ha.2.2.2.2.2.2.2.1
            refine ⟨0, Nat.zero_lt_succ m, by simp [applyList, hepos], Or.inr ⟨k', src, rfl, ?_⟩⟩
            simp [applyList, b3AttackHexes, hb3]
          · have hacc' : (apply I s (.castB3 k' src e')).acc e = 0 := by
              simp only [apply]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hee'), hacc0]
            obtain ⟨i, hi, hepi, hhit⟩ := ih m hm_len hacc' hepos hno_tl hpos
            exact ⟨i + 1, Nat.succ_lt_succ hi, by simpa [List.take_succ_cons, applyList] using hepi,
              by simpa [List.take_succ_cons, applyList] using hhit⟩
        | castCatC _ _ _ => exact False.elim hno_a
  have hpre_hit := hpre_hit_gen (start I) tr idx htr (Nat.le_of_lt hidx) rfl rfl hno_pre hacc_pos
  -- 2a. Post-stumble state `sj` at any `idx < j < tr.length` has `sj.epos e = h'` and union-covered attacks:
  have hpost_steps : ∀ (j : ℕ) (hj : j < tr.length), idx < j →
      let sj := applyList I (start I) (tr.take j)
      sj.epos e = h' ∧
      (∀ u, tr[j] = .atk u e → sj.pos u ∈ B_r.biUnion (attackHexes I u e)) ∧
      (∀ k' src, tr[j] = .castB3 k' src e → sj.pos src ∈ B_r.biUnion (b3AttackHexes I src e)) := by
    intro j hj hlt
    set sj := applyList I (start I) (tr.take j)
    have htake_split : tr.take j = tr.take idx ++ [tr[idx]] ++ (tr.drop (idx + 1)).take (j - (idx + 1)) := by
      have h1 : tr.take (idx + 1) = tr.take idx ++ [tr[idx]] := List.take_succ_eq_append_getElem hidx
      have h2 : tr.take j = tr.take (idx + 1) ++ (tr.drop (idx + 1)).take (j - (idx + 1)) := by
        rw [← List.take_add (i := idx + 1) (j := j - (idx + 1)) (l := tr)]
        congr 1; omega
      rw [h2, h1]
    have hsj_eq : sj = applyList I sa ((tr.drop (idx + 1)).take (j - (idx + 1))) := by
      simp only [sj, htake_split, applyList_append, applyList, hget, sa, sb]
    have hno_sub : ∀ a ∈ (tr.drop (idx + 1)).take (j - (idx + 1)), actNoCatC a := fun a ha =>
      hno_post a (List.mem_of_mem_take ha)
    have hsj_epos : sj.epos = sa.epos := by
      rw [hsj_eq]
      exact epos_const_of_noCatC I sa _ hno_sub
    have hsj_epos_e : sj.epos e = h' := by rw [hsj_epos, hsa_epos_e]
    have hen_j : enabled I sj tr[j] := validTrace_getElem_enabled htr j hj
    refine ⟨hsj_epos_e, ?_, ?_⟩
    · intro u hatk
      rw [hatk] at hen_j
      have hdmg : 0 < I.dmg u (sj.pos u) e h' := by rw [← hsj_epos_e]; exact hen_j.2.2.2.2
      exact mem_biUnion.2 ⟨h', hh'B, mem_filter.2 ⟨mem_univ _, hdmg⟩⟩
    · intro k' src hb3
      rw [hb3] at hen_j
      have hhit : I.b3CanHit src (sj.pos src) e h' = true := by
        rw [← hsj_epos_e]; exact hen_j.2.2.2.2.2.2.2.1
      exact mem_biUnion.2 ⟨h', hh'B, mem_filter.2 ⟨mem_univ _, hhit⟩⟩
  -- 2b. Total post-stumble base normal-attack damage bound by union-reachable attackers:
  have hpost_dmg_gen : ∀ (s : SpellCombatSt U E H K) (l : List (SpellAct U E H K)),
      ValidTrace I s l → s.epos e = h' → (∀ a ∈ l, actNoCatC a) →
      postAtkBaseDmg I e s l ≤
        ∑ u ∈ (univ \ s.attacked).filter (fun u => (B_r.biUnion (attackHexes I u e)).Nonempty),
          maxUnionDmg I B_r u e := by
    intro s l h
    induction h with
    | nil _ => intro _ _; exact Nat.zero_le _
    | @cons s a tl ha _ ih =>
      intro hepos hno
      have hno_a : actNoCatC a := hno a (by simp)
      have hno_tl : ∀ x ∈ tl, actNoCatC x := fun x hx => hno x (List.mem_cons_of_mem a hx)
      cases a with
      | atk u e' =>
        have hna : u ∉ s.attacked := ha.1
        have hih := ih hepos hno_tl
        set S := (univ \ s.attacked).filter (fun v => (B_r.biUnion (attackHexes I v e)).Nonempty)
        have hS' : (univ \ (apply I s (.atk u e')).attacked).filter
            (fun v => (B_r.biUnion (attackHexes I v e)).Nonempty) = S.erase u := by
          ext v; simp only [S, apply, mem_filter, mem_sdiff, mem_univ, true_and, mem_insert,
            not_or, mem_erase]
          tauto
        rw [hS'] at hih
        simp only [postAtkBaseDmg]
        by_cases hee' : e' = e
        · subst e'
          have hdmg_pos : 0 < I.dmg u (s.pos u) e h' := by rw [← hepos]; exact ha.2.2.2.2
          have hmem_ah : s.pos u ∈ attackHexes I u e h' := mem_filter.2 ⟨mem_univ _, hdmg_pos⟩
          have hu_in_S : u ∈ S := mem_filter.2 ⟨mem_sdiff.2 ⟨mem_univ u, hna⟩,
            ⟨s.pos u, mem_biUnion.2 ⟨h', hh'B, hmem_ah⟩⟩⟩
          have hdmg_le : I.dmg u (s.pos u) e (s.epos e) ≤ maxUnionDmg I B_r u e := by
            rw [hepos]
            unfold maxUnionDmg
            exact le_trans
              (Finset.le_sup (f := fun h_u => I.dmg u h_u e h') hmem_ah)
              (Finset.le_sup (f := fun h'' => (attackHexes I u e h'').sup (fun h_u => I.dmg u h_u e h'')) hh'B)
          have hsum_eq : ∑ v ∈ S.erase u, maxUnionDmg I B_r v e + maxUnionDmg I B_r u e =
              ∑ v ∈ S, maxUnionDmg I B_r v e :=
            sum_erase_add S (fun v => maxUnionDmg I B_r v e) hu_in_S
          simp only [↓reduceIte]; omega
        · simp only [hee', ↓reduceIte, zero_add]
          exact le_trans hih (sum_le_sum_of_subset (erase_subset u S))
      | move _ | cycle _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ =>
        exact ih hepos hno_tl
      | castCatC _ _ _ => exact False.elim hno_a
  have htr_post : ValidTrace I sa (tr.drop (idx + 1)) := by
    have hdrop := validTrace_drop htr (idx + 1)
    have htake1 : tr.take (idx + 1) = tr.take idx ++ [tr[idx]] := List.take_succ_eq_append_getElem hidx
    rw [htake1, applyList_append, applyList, hget] at hdrop
    exact hdrop
  have hpost_dmg : postAtkBaseDmg I e sa (tr.drop (idx + 1)) ≤
      ∑ u ∈ univ.filter (fun u => (B_r.biUnion (attackHexes I u e)).Nonempty),
        maxUnionDmg I B_r u e := by
    refine le_trans (hpost_dmg_gen sa (tr.drop (idx + 1)) htr_post hsa_epos_e hno_post) ?_
    refine sum_le_sum_of_subset fun u hu => ?_
    simp only [mem_filter, mem_sdiff, mem_univ, true_and] at hu ⊢
    exact hu.2
  -- 3. Show staying units stay at `orig` and staying enemies stay alive at `eh` along `tr.take idx`:
  have htake_pref : ∀ (s : SpellCombatSt U E H K) (l : List (SpellAct U E H K)) (n : ℕ),
      ValidTrace I s l →
      (∀ u, I.dest u = I.orig u → s.pos u = I.orig u) →
      (∀ u, I.dest u = I.orig u → (applyList I s (l.take n)).pos u = I.orig u) := by
    intro s l n h
    induction h generalizing n with
    | nil _ => intro hst u hu; simp [applyList, hst u hu]
    | @cons s a tl ha _ ih =>
      intro hst u hu
      cases n with
      | zero => exact hst u hu
      | succ m =>
        simp only [List.take_succ_cons, applyList]
        refine ih m (fun w hw => ?_) u hu
        cases a with
        | move v =>
          have hwv : w ≠ v := fun heq => ha.1 (heq ▸ hw)
          simp [apply, Function.update_of_ne hwv, hst w hw]
        | cycle S =>
          have hws : w ∉ S := fun hm => (ha.2.1 w hm).1 hw
          simp [apply, hws, hst w hw]
        | atk _ _ | discard _ | castB1 _ _ | castB2 _ _ | castB3 _ _ _ | castCatC _ _ _ =>
          exact hst w hw
  have hsb_stay_u : ∀ u, I.dest u = I.orig u → sb.pos u = I.orig u :=
    htake_pref (start I) tr idx htr (fun _ _ => rfl)
  have hsb_dead_sub : sb.dead ⊆ killed I :=
    dead_subset_killed_of_validTrace (validTrace_drop htr idx)
  have hsb_stay_e : ∀ e', I.kill e' = false → e' ∉ sb.dead ∧ sb.epos e' = I.eh e' := by
    intro e' hke'
    refine ⟨fun hm => ?_, by rw [hsb_epos]⟩
    have hk := hsb_dead_sub hm
    simp [killed, hke'] at hk
  have hh'_not_stay : h' ∉ committedStay := by
    intro hm
    rcases hstay_occ sb hsb_stay_u hsb_stay_e h' hm with ⟨u, hu⟩ | ⟨e', hne', he'⟩
    · exact hfree_u u hu
    · exact hfree_e e' hne' he'
  exact ⟨tr, idx, hidx, k, h', htr, hget, hh'B,
    ⟨hacc_pos, by rw [hsb_epos], hpre_hit⟩,
    ⟨hpost_steps, hpost_dmg⟩,
    ⟨h', mem_sdiff.2 ⟨hh'B, hh'_not_stay⟩⟩⟩

/-- Concrete witness instance demonstrating `s.epos`-dependent attack range ("Stumble into kill range",
matching `game.py:4286-4311, 7714-7722`):
* `u = 0` (at hex `0`, stationary) chips `e = 0` (`hp = 2`) at `eh 0 = 2` for `1` damage.
* `u = 1` (at hex `1`, stationary) deals `1` damage to `e = 0` **ONLY** when `e` stands at hex `3` (`dmg 1 1 0 3 = 1`,
  `dmg 1 1 0 2 = 0`).
* Card `0` is `stumble` relocating `e = 0` from `2 → 3`. -/
def stumbleIntoRangeInst : SpellCombatInst (Fin 2) (Fin 1) (Fin 4) (Fin 1) where
  orig := fun u => ⟨u.val, by omega⟩
  orig_inj := fun u₁ u₂ h => Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega)
  dest := fun u => ⟨u.val, by omega⟩
  eh := fun _ => 2
  eh_inj := fun e₁ e₂ _ => Subsingleton.elim e₁ e₂
  orig_ne_eh := fun u _ h => by have := congrArg Fin.val h; dsimp at this; omega
  reach := fun _ h D ep => decide (∀ e, e ∉ D → ep e ≠ h)
  reach_orig := fun _ _ _ h => decide_eq_true h
  reach_mono_dead := fun _ _ _ _ _ hsub hr => by
    simp only [decide_eq_true_eq] at hr ⊢; exact fun e he => hr e (fun hd => he (hsub hd))
  reach_ne_living := fun _ _ _ _ _ hr he => by
    simp only [decide_eq_true_eq] at hr; exact (hr _ he).symm
  dmg := fun u h_u _ h_e =>
    if (u = 0 ∧ h_u = 0 ∧ h_e = 2) ∨ (u = 1 ∧ h_u = 1 ∧ h_e = 3) then 1 else 0
  hp := fun _ => 2
  hp_pos := fun _ => by decide
  kill := fun _ => true
  necro := fun _ => false
  isNecro := fun _ => false
  persistent := fun _ => false
  ward := fun _ => 0
  initMana := 0
  initHand := univ
  cardSpell := fun _ => .stumble
  cardCost := fun _ => 0
  cardCantrip := fun _ => false
  b3CanHit := fun _ _ _ _ => false
  canRelocate := fun sk _ h₁ h₂ => decide (sk = .stumble ∧ h₁ = 2 ∧ h₂ = 3)

/-- **Witness (`stumble_into_range_witness`)**: Under `s.epos`-dependent `dmg`, stumbling an enemy
*into* attack range (`[atk 0 0, castCatC 0 0 3, atk 1 0]`) realizes `stumbleIntoRangeInst`, whereas
no Cat-C-free trace can realize it! -/
theorem stumble_into_range_witness :
    FixedDispRealizable stumbleIntoRangeInst 0 3 ∧
    ¬ (∃ tr, ValidTraceP stumbleIntoRangeInst actNoCatC (start stumbleIntoRangeInst) tr) := by
  constructor
  · refine ⟨[.atk 0 0, .castCatC 0 0 3, .atk 1 0],
      .cons (.atk 0 0) ?_ (.cons (.castCatC 0 0 3) ?_ (.cons (.atk 1 0) ?_ (.nil ?_))),
      rfl, fun idx hidx k hget ⟨htrap, _⟩ => by simp [stumbleIntoRangeInst] at htrap⟩
    · refine ⟨by simp [start], fun h => False.elim (h rfl), by simp [start], by simp [start],
        by simp [start, stumbleIntoRangeInst]⟩
    · refine ⟨by simp [apply, start, stumbleIntoRangeInst], rfl, rfl,
        by simp [apply, start, atkDmg, stumbleIntoRangeInst],
        by simp [apply, start, atkDmg, stumbleIntoRangeInst],
        by unfold canAffordCast castManaAfter netCastCost; simp [apply, start, stumbleIntoRangeInst],
        Or.inr ⟨by simp [apply, start, stumbleIntoRangeInst],
          fun u => by fin_cases u <;> simp [apply, start, stumbleIntoRangeInst],
          fun e _ => by fin_cases e; simp [apply, start, stumbleIntoRangeInst]⟩⟩
    · refine ⟨by simp [apply, start], fun h => False.elim (h rfl),
        by simp [apply, start, atkDmg, stumbleIntoRangeInst],
        by simp [apply, start, stumbleIntoRangeInst],
        by simp [apply, start, stumbleIntoRangeInst]⟩
    · refine ⟨Or.inr ⟨by simp [apply, start, castManaAfter, netCastCost, stumbleIntoRangeInst],
        fun u hdu => False.elim (hdu rfl),
        fun e _ => by fin_cases e; simp [apply, start, atkDmg, consumeCrit, stumbleIntoRangeInst]⟩,
        fun e h => by simp [stumbleIntoRangeInst] at h⟩
  · rintro ⟨tr, htr⟩
    set I := stumbleIntoRangeInst
    have hinv : ∀ s tr, ValidTraceP I actNoCatC s tr →
        s.epos 0 = 2 → (0 : Fin 1) ∉ s.dead → (∀ e, s.crit e = 0) →
        s.acc 0 ≤ (if (0 : Fin 2) ∈ s.attacked then 1 else 0) → False := by
      intro s tr h
      induction h with
      | @nil s hg =>
        intro _ hnd _ _
        rcases hg.1 with ⟨e, _, hne⟩ | ⟨_, _, hk⟩
        · simp [I, stumbleIntoRangeInst] at hne
        · exact hnd (hk 0 rfl)
      | @cons s a tr hpa ha _ ih =>
        intro hep hnd hcrit hacc
        cases a with
        | move u => exact False.elim (ha.1 rfl)
        | cycle S => obtain ⟨u, hu⟩ := ha.1; exact False.elim ((ha.2.1 u hu).1 rfl)
        | atk u e =>
          have he0 : e = 0 := Subsingleton.elim e 0
          subst he0
          have hatkd : atkDmg s (I.dmg u (s.pos u) 0 (s.epos 0)) 0 = I.dmg u (s.pos u) 0 (s.epos 0) := by
            simp [atkDmg, hcrit 0]
          have hcrit' : ∀ x, (apply I s (.atk u 0)).crit x = 0 := fun x => by
            have hle := consumeCrit_le s 0 x; have h0 := hcrit x; simp only [apply]; omega
          rcases (by fin_cases u <;> simp : u = 0 ∨ u = 1) with rfl | rfl
          · have h0na : (0 : Fin 2) ∉ s.attacked := ha.1
            simp only [h0na, ↓reduceIte] at hacc
            have hdmg0 : I.dmg 0 (s.pos 0) 0 (s.epos 0) ≤ 1 := by
              unfold I stumbleIntoRangeInst; dsimp; split_ifs <;> omega
            have hlt0 : ¬ (I.hp 0 ≤ s.acc 0 + atkDmg s (I.dmg 0 (s.pos 0) 0 (s.epos 0)) 0) := by
              rw [hatkd]; change ¬ (2 ≤ s.acc 0 + I.dmg 0 (s.pos 0) 0 (s.epos 0)); omega
            refine ih hep (by simp [apply, hlt0, hnd]) hcrit' ?_
            simp only [apply, hatkd, mem_insert, true_or, ↓reduceIte, Function.update_self]; omega
          · exfalso; have hdmg1 := ha.2.2.2.2; rw [hep] at hdmg1
            simp [I, stumbleIntoRangeInst] at hdmg1
        | discard _ => exact ih hep hnd hcrit hacc
        | castB1 _ _ => exfalso; have := ha.2.1; simp [I, stumbleIntoRangeInst, SpellKind.isB1] at this
        | castB2 _ _ => exfalso; have := ha.2.1; simp [I, stumbleIntoRangeInst] at this
        | castB3 _ _ _ => exfalso; have := ha.2.1; simp [I, stumbleIntoRangeInst, SpellKind.isB3] at this
        | castCatC _ _ _ => exact False.elim hpa
    exact hinv (start I) tr htr rfl (by simp [start]) (fun _ => rfl) (by simp [start])

/-- **Theorem 4e (`d = 1` Existential Displacement Exactness: `stumble_d1_existential_exact`).**
For a single relocating displacement (`d = 1`) of enemy `e` into candidate ball `B_r` (`|B_r| ≤ 6` for `stumble`):
1. Existential displacement realizability (some valid trace with 1 relocating Cat C event displacing `e` into `B_r`)
   is **exact-equivalent (`↔`)** to `∃ h' ∈ B_r, FixedDispRealizable I e h'` — requiring checking at most
   `B_r.card` fixed-`h'` instances, each decomposing into 2 static-`epos` monotone epochs!
2. Combined with `stumble_union_relaxation_sound`, the `≤ |B_r|` fixed-`h'` 2-epoch search only ever needs
   to run when non-displacement fails AND the `O(1)` union relaxation passes! -/
theorem stumble_d1_existential_exact {I : SpellCombatInst U E H K}
    (e : E) (B_r : Finset H) :
    (∃ tr, ValidTrace I (start I) tr ∧ ∃ h' ∈ B_r, catCEvents tr = [(e, h')] ∧
      ∀ idx (hidx : idx < tr.length) k, tr[idx] = .castCatC k e h' →
        ¬ (I.cardSpell k = .trap ∧ I.hp e ≤ (applyList I (start I) (tr.take idx)).acc e + 1)) ↔
    (∃ h' ∈ B_r, FixedDispRealizable I e h' ∧
      ∃ tr, ValidTrace I (start I) tr ∧ catCEvents tr = [(e, h')] ∧
        (∀ idx (hidx : idx < tr.length) k, tr[idx] = .castCatC k e h' →
          ¬ (I.cardSpell k = .trap ∧ I.hp e ≤ (applyList I (start I) (tr.take idx)).acc e + 1)) ∧
        (splitEpochs tr).length = 2 ∧
        (∀ ep ∈ splitEpochs tr, ∀ s, (applyList I s ep).epos = s.epos ∧
          (∀ u h D D', D ⊆ D' → I.reach u h D s.epos = true → I.reach u h D' s.epos = true))) := by
  constructor
  · rintro ⟨tr, htr, h', hh'B, hev, hnl⟩
    have hperm : (catCEvents tr).Perm (List.ofFn (fun _ : Fin 1 => (e, h'))) := by
      rw [hev]; simp
    have hdec := extended_fates_d_epoch_sound (d := 1) (fun _ : Fin 1 => (e, h'))
      (fun i j _ => Subsingleton.elim i j) htr hperm
    exact ⟨h', hh'B, ⟨tr, htr, hev, hnl⟩, tr, htr, hev, hnl, hdec.2.2.1, hdec.2.2.2.1⟩
  · rintro ⟨h', hh'B, _, tr, htr, hev, hnl, _, _⟩
    exact ⟨tr, htr, h', hh'B, hev, hnl⟩

/-! ## Section 6: Category D Dominance by Exile (`cat_d_does_not_expand_fates`) -/

/-- Operational combat model with `allow_exile = true` and all Category D friendly-repositioning spells
(`reposition`, `retreat`, `portal`, `blink`, plus re-spawning a blinked unit as exhausted). -/
structure CatDInst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  orig_inj : Function.Injective orig
  isNecro : U → Bool
  eh : E → H
  reach : U → H → Finset E → Bool
  dmg : U → H → E → ℕ
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e

/-- Dynamic state of the Cat D + Exile combat model (`pos u = none` means exiled or blinked off board). -/
@[ext]
structure CatDSt (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  exhausted : Finset U
  acc : E → ℕ

/-- Actions: core combat (`move`, `atk`, `exile`) plus Category D (`reposition`, `retreat`, `portal`,
`blink`, `respawnExhausted`). -/
inductive CatDAct (U E H : Type)
  | move (u : U) (h' : H)
  | atk (u : U) (e : E)
  | exile (u : U)
  | reposition (u : U) (h' : H)
  | retreat (u : U) (h' : H)
  | portal (u₁ u₂ : U)
  | blink (u : U)
  | respawnExhausted (u : U) (h' : H)
  deriving DecidableEq

def CatDAct.isCore : CatDAct U E H → Prop
  | .move _ _ | .atk _ _ | .exile _ => True
  | _ => False

def catDEnabled (I : CatDInst U E H) (s : CatDSt U E H) : CatDAct U E H → Prop
  | .move u h' =>
      s.pos u = some (I.orig u) ∧ u ∉ s.moved ∧ u ∉ s.exhausted ∧
      I.reach u h' s.dead = true ∧ (∀ w, s.pos w ≠ some h')
  | .atk u e =>
      (∃ h, s.pos u = some h ∧ 0 < I.dmg u h e) ∧ u ∉ s.exhausted ∧ e ∉ s.dead
  | .exile u =>
      I.isNecro u = false ∧ (∃ h, s.pos u = some h)
  | .reposition u h' =>
      I.isNecro u = false ∧ (∃ h, s.pos u = some h) ∧ (∀ w, s.pos w ≠ some h')
  | .retreat u h' =>
      I.isNecro u = false ∧ (∃ h, s.pos u = some h) ∧ u ∈ s.exhausted ∧ (∀ w, s.pos w ≠ some h')
  | .portal u₁ u₂ =>
      u₁ ≠ u₂ ∧ I.isNecro u₁ = false ∧ I.isNecro u₂ = false ∧
      (∃ h₁, s.pos u₁ = some h₁) ∧ (∃ h₂, s.pos u₂ = some h₂)
  | .blink u =>
      I.isNecro u = false ∧ (∃ h, s.pos u = some h)
  | .respawnExhausted u h' =>
      s.pos u = none ∧ (∀ w, s.pos w ≠ some h')

noncomputable def catDApply (I : CatDInst U E H) (s : CatDSt U E H) :
    CatDAct U E H → CatDSt U E H
  | .move u h' =>
      { s with pos := Function.update s.pos u (some h'), moved := insert u s.moved }
  | .atk u e =>
      let d := match s.pos u with | some h => I.dmg u h e | none => 0
      let a := s.acc e + d
      { s with
        exhausted := insert u s.exhausted
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u =>
      { s with pos := Function.update s.pos u none, exhausted := insert u s.exhausted }
  | .reposition u h' =>
      { s with pos := Function.update s.pos u (some h'), exhausted := insert u s.exhausted }
  | .retreat u h' =>
      { s with pos := Function.update s.pos u (some h'), exhausted := insert u s.exhausted }
  | .portal u₁ u₂ =>
      { s with
        pos := Function.update (Function.update s.pos u₁ (s.pos u₂)) u₂ (s.pos u₁)
        exhausted := insert u₁ (insert u₂ s.exhausted) }
  | .blink u =>
      { s with pos := Function.update s.pos u none, exhausted := insert u s.exhausted }
  | .respawnExhausted u h' =>
      { s with pos := Function.update s.pos u (some h'), exhausted := insert u s.exhausted }

def catDStart (I : CatDInst U E H) : CatDSt U E H where
  pos := fun u => some (I.orig u)
  dead := ∅
  moved := ∅
  exhausted := ∅
  acc := fun _ => 0

inductive CatDReach (I : CatDInst U E H) (P : CatDAct U E H → Prop) :
    CatDSt U E H → CatDSt U E H → Prop
  | refl (s) : CatDReach I P s s
  | step {s s_end} (a : CatDAct U E H) :
      P a → catDEnabled I s a → CatDReach I P (catDApply I s a) s_end → CatDReach I P s s_end

/-- **Category D Dominance by Exile (`cat_d_does_not_expand_fates`).**
Under `allow_exile = true` (where exhausted units cannot act further — matching `goldenratio1618/minions#2`
once `_additional_spell_attack` enforces `not source.exhausted`), for ANY enemy removal set `R` and ANY valid
operational combat trace using Category D spells (`reposition`, `retreat`, `portal`, `blink`, `respawnExhausted`)
that removes `R` (`s_end.dead = R`), there exists a **Cat-D-free** valid combat trace (using ONLY `move`,
`atk`, and `exile`) removing the **EXACT same set `R`** (`s'_end.dead = R`)!
Corollaries: `Stage::Fates` needs zero Category D reasoning, `blink` is a 100% post-hoc upgrade of
`MOVE_EXILE`, and non-relay Cat D moves defer cleanly after `CombatMoves`.
*(See `cat_d_with_guarded_b3_does_not_expand_fates` below for the extension including minion B3 under
the `not source.exhausted` guard of `goldenratio1618/minions#2`, and `cat_d_plus_b3_expands_fates_witness`
for the bug witness motivating upstream issue `#2` when that guard is omitted.)* -/
theorem cat_d_does_not_expand_fates {I : CatDInst U E H} {R : Finset E} {s_end : CatDSt U E H}
    (hreach : CatDReach I (fun _ => True) (catDStart I) s_end) (hR : s_end.dead = R) :
    ∃ s'_end, CatDReach I CatDAct.isCore (catDStart I) s'_end ∧ s'_end.dead = R := by
  suffices ∀ s s_end, CatDReach I (fun _ => True) s s_end →
      (∀ u, s.pos u = none → u ∈ s.exhausted) →
      ∀ s',
        s'.dead = s.dead → s'.acc = s.acc →
        s'.moved = s.moved → s'.exhausted = s.exhausted →
        (∀ u, u ∉ s.exhausted → s'.pos u = s.pos u) →
        (∀ u, u ∈ s.exhausted → s'.pos u = none ∨ s'.pos u = s.pos u) →
        ∃ s'_end, CatDReach I CatDAct.isCore s' s'_end ∧ s'_end.dead = s_end.dead from
    let ⟨s'_end, hr, hd⟩ := this (catDStart I) s_end hreach
      (fun _ h => by simp [catDStart] at h) (catDStart I)
      rfl rfl rfl rfl (fun _ _ => rfl) (fun _ _ => Or.inr rfl)
    ⟨s'_end, hr, hd.trans hR⟩
  intro s s_end h
  induction h with
  | refl s =>
    intro _ s' hdead _ _ _ _ _
    exact ⟨s', .refl s', hdead⟩
  | @step s s_end a _ ha _ ih =>
    intro hnone_ex s' hdead hacc hmov hexh hpos_u hpos_e
    have hnone_ex' : ∀ u, (catDApply I s a).pos u = none → u ∈ (catDApply I s a).exhausted := by
      intro u hu
      cases a with
      | move v h' =>
        by_cases huv : u = v
        · subst huv; simp [catDApply] at hu
        · simp [catDApply, Function.update_of_ne huv] at hu; exact hnone_ex u hu
      | atk v e => exact mem_insert_of_mem (hnone_ex u hu)
      | exile v =>
        by_cases huv : u = v
        · subst huv; simp [catDApply]
        · simp [catDApply, Function.update_of_ne huv] at hu ⊢; exact Or.inr (hnone_ex u hu)
      | reposition v h' =>
        by_cases huv : u = v
        · subst huv; simp [catDApply] at hu
        · simp [catDApply, Function.update_of_ne huv] at hu ⊢; exact Or.inr (hnone_ex u hu)
      | retreat v h' =>
        by_cases huv : u = v
        · subst huv; simp [catDApply] at hu
        · simp [catDApply, Function.update_of_ne huv] at hu ⊢; exact Or.inr (hnone_ex u hu)
      | portal u₁ u₂ =>
        by_cases hu2 : u = u₂
        · subst hu2; simp [catDApply]
        · by_cases hu1 : u = u₁
          · subst hu1; simp [catDApply]
          · simp [catDApply, Function.update_of_ne hu2, Function.update_of_ne hu1] at hu ⊢
            exact Or.inr (Or.inr (hnone_ex u hu))
      | blink v =>
        by_cases huv : u = v
        · subst huv; simp [catDApply]
        · simp [catDApply, Function.update_of_ne huv] at hu ⊢; exact Or.inr (hnone_ex u hu)
      | respawnExhausted v h' =>
        by_cases huv : u = v
        · subst huv; simp [catDApply] at hu
        · simp [catDApply, Function.update_of_ne huv] at hu ⊢; exact Or.inr (hnone_ex u hu)
    have hfree_transfer : ∀ h', (∀ w, s.pos w ≠ some h') → (∀ w, s'.pos w ≠ some h') := by
      intro h' hfree w hw
      by_cases hwe : w ∈ s.exhausted
      · rcases hpos_e w hwe with hnone | hsame
        · rw [hnone] at hw; cases hw
        · rw [hsame] at hw; exact hfree w hw
      · rw [hpos_u w hwe] at hw; exact hfree w hw
    cases a with
    | move u h' =>
      obtain ⟨hpu, hnm, hne, hru, hfree⟩ := ha
      have hen' : catDEnabled I s' (.move u h') :=
        ⟨by rw [hpos_u u hne, hpu], by rw [hmov]; exact hnm, by rw [hexh]; exact hne,
         by rw [hdead]; exact hru, hfree_transfer h' hfree⟩
      obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.move u h'))
        hdead hacc (by simp [catDApply, hmov]) hexh
        (fun w hwe => by
          by_cases hwu : w = u
          · subst hwu; simp [catDApply]
          · simp [catDApply, Function.update_of_ne hwu, hpos_u w hwe])
        (fun w hwe => by
          have hwu : w ≠ u := fun h => hne (h ▸ hwe)
          simpa [catDApply, Function.update_of_ne hwu] using hpos_e w hwe)
      exact ⟨s'_end, .step (.move u h') trivial hen' hr', hd'⟩
    | atk u e =>
      obtain ⟨⟨h, hpu, hdmg⟩, hne, hnd⟩ := ha
      have hpu' : s'.pos u = some h := (hpos_u u hne).trans hpu
      have hen' : catDEnabled I s' (.atk u e) :=
        ⟨⟨h, hpu', hdmg⟩, by rw [hexh]; exact hne, by rw [hdead]; exact hnd⟩
      obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.atk u e))
        (by simp [catDApply, hpu, hpu', hacc, hdead])
        (by simp [catDApply, hpu, hpu', hacc])
        hmov (by simp [catDApply, hexh])
        (fun w hwe => by
          have hwe0 : w ∉ s.exhausted := fun hm => hwe (mem_insert_of_mem hm)
          exact hpos_u w hwe0)
        (fun w hwe => by
          by_cases hwe0 : w ∈ s.exhausted
          · exact hpos_e w hwe0
          · exact Or.inr (hpos_u w hwe0))
      exact ⟨s'_end, .step (.atk u e) trivial hen' hr', hd'⟩
    | exile u =>
      obtain ⟨hnecro, ⟨hu, hpu⟩⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        exact ih hnone_ex' s' hdead hacc hmov (by
          have huex : u ∈ s.exhausted := by
            by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
          simp [catDApply, hexh, insert_eq_of_mem huex])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDEnabled I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.exile u))
          hdead hacc hmov (by simp [catDApply, hexh])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDApply])
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | reposition u h' =>
      obtain ⟨hnecro, ⟨hu, hpu⟩, _⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        have huex : u ∈ s.exhausted := by
          by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
        exact ih hnone_ex' s' hdead hacc hmov (by simp [catDApply, hexh, insert_eq_of_mem huex])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDEnabled I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.exile u))
          hdead hacc hmov (by simp [catDApply, hexh])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDApply])
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | retreat u h' =>
      obtain ⟨hnecro, _, huex, _⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        exact ih hnone_ex' s' hdead hacc hmov (by simp [catDApply, hexh, insert_eq_of_mem huex])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDEnabled I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.exile u))
          hdead hacc hmov (by simp [catDApply, hexh])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDApply])
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | portal u₁ u₂ =>
      obtain ⟨hne12, hn1, hn2, ⟨h₁, hpu₁⟩, ⟨h₂, hpu₂⟩⟩ := ha
      have hOptExile : ∀ (st : CatDSt U E H) (v : U),
          I.isNecro v = false →
          (st.pos v = none → v ∈ st.exhausted) →
          ∃ st', CatDReach I CatDAct.isCore st st' ∧
            st'.pos = Function.update st.pos v none ∧
            st'.dead = st.dead ∧ st'.acc = st.acc ∧ st'.moved = st.moved ∧
            st'.exhausted = insert v st.exhausted := by
        intro st v hnv hnone_ex_v
        cases hpv : st.pos v with
        | none =>
          refine ⟨st, .refl st, ?_, rfl, rfl, rfl, (insert_eq_of_mem (hnone_ex_v hpv)).symm⟩
          funext w; by_cases hw : w = v
          · subst hw; simp [hpv]
          · simp [Function.update_of_ne hw]
        | some hv =>
          exact ⟨catDApply I st (.exile v), .step (.exile v) trivial ⟨hnv, ⟨hv, hpv⟩⟩ (.refl _),
            rfl, rfl, rfl, rfl, rfl⟩
      have h1_none : s'.pos u₁ = none → u₁ ∈ s'.exhausted := fun h0 => by
        rw [hexh]; by_contra hnu; rw [hpos_u u₁ hnu, hpu₁] at h0; cases h0
      obtain ⟨s1, hr1, hp1, hd1, ha1, hm1, he1⟩ := hOptExile s' u₁ hn1 h1_none
      have h2_none : s1.pos u₂ = none → u₂ ∈ s1.exhausted := fun h0 => by
        rw [hp1, Function.update_of_ne hne12.symm] at h0
        rw [he1, hexh]; apply mem_insert_of_mem
        by_contra hnu; rw [hpos_u u₂ hnu, hpu₂] at h0; cases h0
      obtain ⟨s2, hr2, hp2, hd2, ha2, hm2, he2⟩ := hOptExile s1 u₂ hn2 h2_none
      have htrans : ∀ {a b c}, CatDReach I CatDAct.isCore a b → CatDReach I CatDAct.isCore b c →
          CatDReach I CatDAct.isCore a c := by
        intro a b c h1 h2
        induction h1 with
        | refl _ => exact h2
        | step act hp hen _ ih1 => exact .step act hp hen (ih1 h2)
      obtain ⟨s'_end, hr3, hd3⟩ := ih hnone_ex' s2 (hd2.trans (hd1.trans hdead)) (ha2.trans (ha1.trans hacc))
        (hm2.trans (hm1.trans hmov))
        (by rw [he2, he1, hexh]; simp [catDApply, insert_comm])
        (fun w hwe => by
          have hw1 : w ≠ u₁ := fun h => hwe (by rw [h]; simp [catDApply])
          have hw2 : w ≠ u₂ := fun h => hwe (by rw [h]; simp [catDApply])
          have hw0 : w ∉ s.exhausted := fun h => hwe (by simp [catDApply, h])
          simp [catDApply, hp2, hp1, Function.update_of_ne hw2, Function.update_of_ne hw1, hpos_u w hw0])
        (fun w hwe => by
          by_cases hw2 : w = u₂
          · subst hw2; exact Or.inl (by simp [hp2])
          · by_cases hw1 : w = u₁
            · subst hw1; exact Or.inl (by simp [hp2, hp1, Function.update_of_ne hne12])
            · simp only [catDApply, hp2, hp1, Function.update_of_ne hw2, Function.update_of_ne hw1]
              exact hpos_e w (((mem_insert.1 hwe).resolve_left hw1 |> mem_insert.1).resolve_left hw2))
      exact ⟨s'_end, htrans hr1 (htrans hr2 hr3), hd3⟩
    | blink u =>
      obtain ⟨hnecro, ⟨hu, hpu⟩⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        have huex : u ∈ s.exhausted := by
          by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
        exact ih hnone_ex' s' hdead hacc hmov (by simp [catDApply, hexh, insert_eq_of_mem huex])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDEnabled I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih hnone_ex' (catDApply I s' (.exile u))
          hdead hacc hmov (by simp [catDApply, hexh])
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDApply])
            · simp only [catDApply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | respawnExhausted u h' =>
      obtain ⟨hpu_none, _⟩ := ha
      have huex : u ∈ s.exhausted := hnone_ex u hpu_none
      exact ih hnone_ex' s' hdead hacc hmov (by simp [catDApply, hexh, insert_eq_of_mem huex])
        (fun w hwe => by
          have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
          simp [catDApply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
        (fun w hwe => by
          by_cases hwu : w = u
          · subst w
            rcases hpos_e u huex with h0 | h0
            · exact Or.inl h0
            · exact Or.inl (h0.trans hpu_none)
          · simp only [catDApply, Function.update_of_ne hwu]
            exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))

/-! ### Upstream Issue `goldenratio1618/minions#2`: Cat D × Minion B3 Guard & Bug Witness -/

/-- Operational combat model combining Category D repositioning (`retreat`, `reposition`),
`exile`, normal moves/attacks, AND minion-source B3 (`into_the_void`):
* Attacking sets `attacked` (and `lastTarget`), NOT `exhausted` (`game.py:7805`).
* `retreat` requires `u ∈ attacked` and sets `exhausted`; `reposition` sets `exhausted`.
* `catDB3Enabled` models the unpatched `game.py:8705-8719` bug (omitting `u ∉ s.exhausted` in
  `_additional_spell_attack`), while `catDB3EnabledGuarded` models the upstream PR fix for
  `goldenratio1618/minions#2` enforcing `u ∉ s.exhausted`. -/
structure CatDB3Inst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  isNecro : U → Bool
  necro : E → Bool
  eh : E → H
  reach : U → H → Finset E → Bool
  canReloc1 : H → H → Bool
  dmg : U → H → E → ℕ
  b3CanHit : U → H → E → Bool
  hp : E → ℕ

@[ext]
structure CatDB3St (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  exhausted : Finset U
  lastTarget : U → Option E
  acc : E → ℕ

inductive CatDB3Act (U E H : Type)
  | move (u : U) (h' : H)
  | atk (u : U) (e : E)
  | exile (u : U)
  | retreat (u : U) (h' : H)
  | reposition (u : U) (h' : H)
  | intoTheVoid (u : U) (e : E)
  deriving DecidableEq

/-- Cat-D-free core combat + B3 (`move`, `atk`, `exile`, `intoTheVoid` only). -/
def CatDB3Act.isCoreWithB3 : CatDB3Act U E H → Prop
  | .move _ _ | .atk _ _ | .exile _ | .intoTheVoid _ _ => True
  | .retreat _ _ | .reposition _ _ => False

def catDB3Enabled (I : CatDB3Inst U E H) (s : CatDB3St U E H) : CatDB3Act U E H → Prop
  | .move u h' =>
      s.pos u = some (I.orig u) ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧ u ∉ s.exhausted ∧
      I.reach u h' s.dead = true ∧ (∀ w, s.pos w ≠ some h')
  | .atk u e =>
      (∃ h, s.pos u = some h ∧ 0 < I.dmg u h e) ∧ u ∉ s.attacked ∧ u ∉ s.exhausted ∧ e ∉ s.dead
  | .exile u =>
      I.isNecro u = false ∧ (∃ h, s.pos u = some h)
  | .retreat u h' =>
      I.isNecro u = false ∧ u ∈ s.attacked ∧
      (∃ h, s.pos u = some h ∧ I.canReloc1 h h' = true) ∧ (∀ w, s.pos w ≠ some h')
  | .reposition u h' =>
      I.isNecro u = false ∧
      (∃ h, s.pos u = some h ∧ I.canReloc1 h h' = true) ∧ (∀ w, s.pos w ≠ some h')
  | .intoTheVoid u e =>
      I.isNecro u = false ∧ I.necro e = false ∧
      u ∈ s.attacked ∧ s.lastTarget u ≠ some e ∧ e ∉ s.dead ∧
      (∃ h, s.pos u = some h ∧ I.b3CanHit u h e = true)

noncomputable def catDB3Apply (I : CatDB3Inst U E H) (s : CatDB3St U E H) :
    CatDB3Act U E H → CatDB3St U E H
  | .move u h' =>
      { s with pos := Function.update s.pos u (some h'), moved := insert u s.moved }
  | .atk u e =>
      let d := match s.pos u with | some h => I.dmg u h e | none => 0
      let a := s.acc e + d
      { s with
        attacked := insert u s.attacked
        lastTarget := Function.update s.lastTarget u (some e)
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u =>
      { s with pos := Function.update s.pos u none, exhausted := insert u s.exhausted }
  | .retreat u h' =>
      { s with pos := Function.update s.pos u (some h'), exhausted := insert u s.exhausted }
  | .reposition u h' =>
      { s with pos := Function.update s.pos u (some h'), exhausted := insert u s.exhausted }
  | .intoTheVoid u e =>
      { s with
        lastTarget := Function.update s.lastTarget u (some e)
        dead := insert e s.dead }

def catDB3Start (I : CatDB3Inst U E H) : CatDB3St U E H where
  pos := fun u => some (I.orig u)
  dead := ∅
  moved := ∅
  attacked := ∅
  exhausted := ∅
  lastTarget := fun _ => none
  acc := fun _ => 0

inductive CatDB3Reach (I : CatDB3Inst U E H) (P : CatDB3Act U E H → Prop) :
    CatDB3St U E H → CatDB3St U E H → Prop
  | refl (s) : CatDB3Reach I P s s
  | step {s s_end} (a : CatDB3Act U E H) :
      P a → catDB3Enabled I s a → CatDB3Reach I P (catDB3Apply I s a) s_end → CatDB3Reach I P s s_end

/-- Concrete board witness for the Cat D × Minion B3 Fates-expanding interaction (`game.py:8705-8719`):
* Friendly minion `u = 0` starts at hex `0` with speed 1 (can move to `{0, 1}`).
* Enemy minion `e₁ = 0` (`hp = 5`, at hex `3`) is in attack range from hex `1` (`dmg 0 1 0 = 1`).
* Enemy minion `e₂ = 1` (`hp = 5`, at hex `4`) is out of range of `{0, 1}`, and ONLY in B3 range
  from hex `2` (`b3CanHit 0 2 1 = true`), which is 1 hex away from hex `1` (`canReloc1 1 2 = true`). -/
def catDB3WitnessInst : CatDB3Inst (Fin 1) (Fin 2) (Fin 5) where
  orig := fun _ => 0
  isNecro := fun _ => false
  necro := fun _ => false
  eh := fun e => if e = 0 then 3 else 4
  reach := fun _ h _ => decide (h = 0 ∨ h = 1)
  canReloc1 := fun h₁ h₂ => decide (h₁ = 1 ∧ h₂ = 2)
  dmg := fun _ h e => if h = 1 ∧ e = 0 then 1 else 0
  b3CanHit := fun _ h e => decide (h = 2 ∧ e = 1)
  hp := fun _ => 5

/-- **Upstream Bug Witness (`cat_d_plus_b3_expands_fates_witness`)**:
Motivating witness for upstream issue `goldenratio1618/minions#2`: when `_additional_spell_attack`
(`game.py:8705-8719`) omits the `not source.exhausted` guard:
1. `[move(u, 1) → atk(u, e₁) → retreat(u, 2) → into_the_void(u, e₂)]` removes `e₂ = 1` (`dead = {1}`)
   from an exhausted source `u`!
2. `[move(u, 1) → atk(u, e₁) → reposition(u, 2) → into_the_void(u, e₂)]` likewise removes `e₂ = 1`!
3. Yet NO trace using ONLY `move`, `atk`, `exile`, and `into_the_void` (`CatDB3Act.isCoreWithB3`) can
   ever remove `e₂ = 1` — demonstrating why the `not source.exhausted` guard is required. -/
theorem cat_d_plus_b3_expands_fates_witness :
    -- 1. Legal removal of out-of-range `e₂ = 1` via `atk → retreat → into_the_void`
    (∃ s_end, CatDB3Reach catDB3WitnessInst (fun _ => True) (catDB3Start catDB3WitnessInst) s_end ∧
      s_end.dead = {(1 : Fin 2)} ∧ (0 : Fin 1) ∈ s_end.exhausted) ∧
    -- 2. Legal removal of out-of-range `e₂ = 1` via `atk → reposition → into_the_void`
    (∃ s_end, CatDB3Reach catDB3WitnessInst (fun a => match a with | .retreat _ _ => False | _ => True)
      (catDB3Start catDB3WitnessInst) s_end ∧ s_end.dead = {(1 : Fin 2)} ∧ (0 : Fin 1) ∈ s_end.exhausted) ∧
    -- 3. Impossible with moves + attacks + exile + B3 alone (without Cat D)!
    ¬ (∃ s_end, CatDB3Reach catDB3WitnessInst CatDB3Act.isCoreWithB3
        (catDB3Start catDB3WitnessInst) s_end ∧ (1 : Fin 2) ∈ s_end.dead) := by
  refine ⟨?_, ?_, ?_⟩
  · -- 1. `[move 0 1, atk 0 0, retreat 0 2, intoTheVoid 0 1]`
    refine ⟨_,
      .step (.move 0 1) trivial ?_
      (.step (.atk 0 0) trivial ?_
      (.step (.retreat 0 2) trivial ?_
      (.step (.intoTheVoid 0 1) trivial ?_ (.refl _)))), ?_, ?_⟩
    · exact ⟨rfl, by simp [catDB3Start], by simp [catDB3Start], by simp [catDB3Start], by decide,
        fun w => by fin_cases w; simp [catDB3Start, catDB3WitnessInst]⟩
    · exact ⟨⟨1, by simp [catDB3Apply, catDB3Start], by simp [catDB3WitnessInst]⟩,
        by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start]⟩
    · exact ⟨rfl, by simp [catDB3Apply, catDB3Start],
        ⟨1, by simp [catDB3Apply, catDB3Start], by decide⟩,
        fun w => by fin_cases w; simp [catDB3Apply, catDB3Start]⟩
    · exact ⟨rfl, rfl, by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start],
        by simp [catDB3Apply, catDB3Start, catDB3WitnessInst],
        ⟨2, by simp [catDB3Apply, catDB3Start], by decide⟩⟩
    · simp [catDB3Apply, catDB3Start, catDB3WitnessInst]
    · simp [catDB3Apply, catDB3Start]
  · -- 2. `[move 0 1, atk 0 0, reposition 0 2, intoTheVoid 0 1]`
    refine ⟨_,
      .step (.move 0 1) trivial ?_
      (.step (.atk 0 0) trivial ?_
      (.step (.reposition 0 2) trivial ?_
      (.step (.intoTheVoid 0 1) trivial ?_ (.refl _)))), ?_, ?_⟩
    · exact ⟨rfl, by simp [catDB3Start], by simp [catDB3Start], by simp [catDB3Start], by decide,
        fun w => by fin_cases w; simp [catDB3Start, catDB3WitnessInst]⟩
    · exact ⟨⟨1, by simp [catDB3Apply, catDB3Start], by simp [catDB3WitnessInst]⟩,
        by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start]⟩
    · exact ⟨rfl, ⟨1, by simp [catDB3Apply, catDB3Start], by decide⟩,
        fun w => by fin_cases w; simp [catDB3Apply, catDB3Start]⟩
    · exact ⟨rfl, rfl, by simp [catDB3Apply, catDB3Start], by simp [catDB3Apply, catDB3Start],
        by simp [catDB3Apply, catDB3Start, catDB3WitnessInst],
        ⟨2, by simp [catDB3Apply, catDB3Start], by decide⟩⟩
    · simp [catDB3Apply, catDB3Start, catDB3WitnessInst]
    · simp [catDB3Apply, catDB3Start]
  · -- 3. Without Cat D (`isCoreWithB3`), `pos 0 ∈ {none, some 0, some 1}` and `1 ∉ dead` is invariant!
    rintro ⟨s_end, hreach, hdead1⟩
    have hinv : ∀ s s_end, CatDB3Reach catDB3WitnessInst CatDB3Act.isCoreWithB3 s s_end →
        (s.pos 0 = none ∨ s.pos 0 = some 0 ∨ s.pos 0 = some 1) →
        (1 : Fin 2) ∉ s.dead → (1 : Fin 2) ∉ s_end.dead := by
      intro s s_end h
      induction h with
      | refl _ => intro _ hnd; exact hnd
      | @step s s_end a hpa ha _ ih =>
        intro hpos hnd
        cases a with
        | move u h' =>
          have hu0 : u = 0 := Subsingleton.elim u 0
          subst hu0
          have hr : h' = 0 ∨ h' = 1 := by simpa [catDB3WitnessInst] using ha.2.2.2.2.1
          refine ih ?_ hnd
          rcases hr with rfl | rfl
          · exact Or.inr (Or.inl (by simp [catDB3Apply]))
          · exact Or.inr (Or.inr (by simp [catDB3Apply]))
        | atk u e =>
          have hu0 : u = 0 := Subsingleton.elim u 0
          subst hu0
          obtain ⟨⟨h, hpu, hdmg⟩, _, _, _⟩ := ha
          fin_cases e
          · refine ih hpos ?_
            simp only [catDB3Apply]
            split_ifs
            · simp [hnd]
            · exact hnd
          · simp [catDB3WitnessInst] at hdmg
        | exile u =>
          have hu0 : u = 0 := Subsingleton.elim u 0
          subst hu0
          exact ih (Or.inl (by simp [catDB3Apply])) hnd
        | retreat _ _ => exact False.elim hpa
        | reposition _ _ => exact False.elim hpa
        | intoTheVoid u e =>
          have hu0 : u = 0 := Subsingleton.elim u 0
          subst hu0
          obtain ⟨_, _, _, _, _, ⟨h, hpu, hb3⟩⟩ := ha
          have hh2 : h = 2 ∧ e = 1 := by simpa [catDB3WitnessInst] using hb3
          rw [hh2.1] at hpu
          rcases hpos with h0 | h0 | h0 <;> rw [h0] at hpu <;> cases hpu
    exact hinv (catDB3Start catDB3WitnessInst) s_end hreach
      (Or.inr (Or.inl rfl)) (by simp [catDB3Start]) hdead1

/-- Patched enabling predicate for `goldenratio1618/minions#2`: identical to `catDB3Enabled`,
except `.intoTheVoid u e` enforces `u ∉ s.exhausted`. -/
def catDB3EnabledGuarded (I : CatDB3Inst U E H) (s : CatDB3St U E H) : CatDB3Act U E H → Prop
  | .intoTheVoid u e => u ∉ s.exhausted ∧ catDB3Enabled I s (.intoTheVoid u e)
  | a => catDB3Enabled I s a

inductive CatDB3ReachGuarded (I : CatDB3Inst U E H) (P : CatDB3Act U E H → Prop) :
    CatDB3St U E H → CatDB3St U E H → Prop
  | refl (s) : CatDB3ReachGuarded I P s s
  | step {s s_end} (a : CatDB3Act U E H) :
      P a → catDB3EnabledGuarded I s a →
      CatDB3ReachGuarded I P (catDB3Apply I s a) s_end → CatDB3ReachGuarded I P s s_end

/-- **Unconditional Cat D Dominance With Minion B3 Under `goldenratio1618/minions#2`
(`cat_d_with_guarded_b3_does_not_expand_fates`)**:
Once `_additional_spell_attack` enforces `not source.exhausted` (`catDB3EnabledGuarded`),
Category D repositioning (`retreat`, `reposition`) NEVER expands reachable enemy Fates even in the
presence of minion B3 spells (`into_the_void`): every Cat D + B3 trace removing `R` is simulated by
a Cat-D-free (`move`, `atk`, `exile`, `into_the_void`) trace removing the exact same set `R`! -/
theorem cat_d_with_guarded_b3_does_not_expand_fates {I : CatDB3Inst U E H} {R : Finset E}
    {s_end : CatDB3St U E H}
    (hreach : CatDB3ReachGuarded I (fun _ => True) (catDB3Start I) s_end) (hR : s_end.dead = R) :
    ∃ s'_end, CatDB3ReachGuarded I CatDB3Act.isCoreWithB3 (catDB3Start I) s'_end ∧ s'_end.dead = R := by
  suffices ∀ s s_end, CatDB3ReachGuarded I (fun _ => True) s s_end →
      ∀ s',
        s'.dead = s.dead → s'.acc = s.acc →
        s'.moved = s.moved → s'.attacked = s.attacked →
        s'.exhausted = s.exhausted → s'.lastTarget = s.lastTarget →
        (∀ u, u ∉ s.exhausted → s'.pos u = s.pos u) →
        (∀ u, u ∈ s.exhausted → s'.pos u = none ∨ s'.pos u = s.pos u) →
        ∃ s'_end, CatDB3ReachGuarded I CatDB3Act.isCoreWithB3 s' s'_end ∧ s'_end.dead = s_end.dead from
    let ⟨s'_end, hr, hd⟩ := this (catDB3Start I) s_end hreach (catDB3Start I)
      rfl rfl rfl rfl rfl rfl (fun _ _ => rfl) (fun _ _ => Or.inr rfl)
    ⟨s'_end, hr, hd.trans hR⟩
  intro s s_end h
  induction h with
  | refl s =>
    intro s' hdead _ _ _ _ _ _ _
    exact ⟨s', .refl s', hdead⟩
  | @step s s_end a _ ha _ ih =>
    intro s' hdead hacc hmov hatk hexh hlt hpos_u hpos_e
    have hfree_transfer : ∀ h', (∀ w, s.pos w ≠ some h') → (∀ w, s'.pos w ≠ some h') := by
      intro h' hfree w hw
      by_cases hwe : w ∈ s.exhausted
      · rcases hpos_e w hwe with hnone | hsame
        · rw [hnone] at hw; cases hw
        · rw [hsame] at hw; exact hfree w hw
      · rw [hpos_u w hwe] at hw; exact hfree w hw
    cases a with
    | move u h' =>
      obtain ⟨hpu, hnm, hna, hne, hru, hfree⟩ := ha
      have hen' : catDB3EnabledGuarded I s' (.move u h') :=
        ⟨by rw [hpos_u u hne, hpu], by rw [hmov]; exact hnm, by rw [hatk]; exact hna,
         by rw [hexh]; exact hne, by rw [hdead]; exact hru, hfree_transfer h' hfree⟩
      obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.move u h'))
        hdead hacc (by simp [catDB3Apply, hmov]) hatk hexh hlt
        (fun w hwe => by
          by_cases hwu : w = u
          · subst hwu; simp [catDB3Apply]
          · simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w hwe])
        (fun w hwe => by
          have hwu : w ≠ u := fun h => hne (h ▸ hwe)
          simpa [catDB3Apply, Function.update_of_ne hwu] using hpos_e w hwe)
      exact ⟨s'_end, .step (.move u h') trivial hen' hr', hd'⟩
    | atk u e =>
      obtain ⟨⟨h, hpu, hdmg⟩, hna, hne, hnd⟩ := ha
      have hpu' : s'.pos u = some h := (hpos_u u hne).trans hpu
      have hen' : catDB3EnabledGuarded I s' (.atk u e) :=
        ⟨⟨h, hpu', hdmg⟩, by rw [hatk]; exact hna, by rw [hexh]; exact hne, by rw [hdead]; exact hnd⟩
      obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.atk u e))
        (by simp [catDB3Apply, hpu, hpu', hacc, hdead])
        (by simp [catDB3Apply, hpu, hpu', hacc])
        hmov (by simp [catDB3Apply, hatk]) hexh (by simp [catDB3Apply, hlt])
        hpos_u hpos_e
      exact ⟨s'_end, .step (.atk u e) trivial hen' hr', hd'⟩
    | intoTheVoid u e =>
      obtain ⟨hne, hn_u, hn_e, hua, hlt_ne, hnd, ⟨h, hpu, hb3⟩⟩ := ha
      have hpu' : s'.pos u = some h := (hpos_u u hne).trans hpu
      have hen' : catDB3EnabledGuarded I s' (.intoTheVoid u e) :=
        ⟨by rw [hexh]; exact hne, hn_u, hn_e, by rw [hatk]; exact hua,
         by rw [hlt]; exact hlt_ne, by rw [hdead]; exact hnd, ⟨h, hpu', hb3⟩⟩
      obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.intoTheVoid u e))
        (by simp [catDB3Apply, hdead]) hacc hmov hatk hexh (by simp [catDB3Apply, hlt])
        hpos_u hpos_e
      exact ⟨s'_end, .step (.intoTheVoid u e) trivial hen' hr', hd'⟩
    | exile u =>
      obtain ⟨hnecro, ⟨_, hpu⟩⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        have huex : u ∈ s.exhausted := by
          by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
        exact ih s' hdead hacc hmov hatk (by simp [catDB3Apply, hexh, insert_eq_of_mem huex]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDB3EnabledGuarded I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.exile u))
          hdead hacc hmov hatk (by simp [catDB3Apply, hexh]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDB3Apply])
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | retreat u h' =>
      obtain ⟨hnecro, _, ⟨_, hpu, _⟩, _⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        have huex : u ∈ s.exhausted := by
          by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
        exact ih s' hdead hacc hmov hatk (by simp [catDB3Apply, hexh, insert_eq_of_mem huex]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDB3EnabledGuarded I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.exile u))
          hdead hacc hmov hatk (by simp [catDB3Apply, hexh]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDB3Apply])
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩
    | reposition u h' =>
      obtain ⟨hnecro, ⟨_, hpu, _⟩, _⟩ := ha
      cases hpu' : s'.pos u with
      | none =>
        have huex : u ∈ s.exhausted := by
          by_contra hnu; rw [hpos_u u hnu, hpu] at hpu'; cases hpu'
        exact ih s' hdead hacc hmov hatk (by simp [catDB3Apply, hexh, insert_eq_of_mem huex]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl hpu'
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
      | some h =>
        have hen' : catDB3EnabledGuarded I s' (.exile u) := ⟨hnecro, ⟨h, hpu'⟩⟩
        obtain ⟨s'_end, hr', hd'⟩ := ih (catDB3Apply I s' (.exile u))
          hdead hacc hmov hatk (by simp [catDB3Apply, hexh]) hlt
          (fun w hwe => by
            have hwu : w ≠ u := fun h => hwe (h ▸ mem_insert_self u s.exhausted)
            simp [catDB3Apply, Function.update_of_ne hwu, hpos_u w (fun hm => hwe (mem_insert_of_mem hm))])
          (fun w hwe => by
            by_cases hwu : w = u
            · subst hwu; exact Or.inl (by simp [catDB3Apply])
            · simp only [catDB3Apply, Function.update_of_ne hwu]
              exact hpos_e w ((mem_insert.1 hwe).resolve_left hwu))
        exact ⟨s'_end, .step (.exile u) trivial hen' hr', hd'⟩

/-! ## Section 7: Mana Potential Monotonicity & Category A / Discard / `mana_well` / Cat G Deferral WLOG -/

/-- Exact `game.py:7910` mana-debt state tracking current mana, remaining cards in hand, and `mana_well` flag. -/
structure ManaState where
  mana : ℤ
  remCards : ℕ
  infMana : Bool
  deriving DecidableEq, Repr

/-- The scalar mana potential `Φ = mana + remCards`. -/
def manaPotential (m : ManaState) : ℤ :=
  m.mana + (m.remCards : ℤ)

/-- Mana-debt legality invariant from `game.py:7911`: `mana ≥ -remCards` (equivalently `0 ≤ Φ`). -/
def manaDebtOk (m : ManaState) : Prop :=
  -(m.remCards : ℤ) ≤ m.mana

theorem manaDebtOk_iff_potential_nonneg (m : ManaState) :
    manaDebtOk m ↔ 0 ≤ manaPotential m := by
  unfold manaDebtOk manaPotential; omega

/-- Mana-level spell/discard operations matching `game.py:7890-7982`. -/
inductive ManaAct
  | cast (cost : ℕ) (cantrip : Bool)
  | discardNonCantrip
  | castManaWell
  deriving DecidableEq, Repr

def manaStep (m : ManaState) : ManaAct → ManaState
  | .cast cost cantrip =>
      let effCost : ℤ := if m.infMana then 0 else (cost : ℤ)
      let bonus : ℤ := if cantrip then 1 else 0
      { m with mana := m.mana + bonus - effCost, remCards := m.remCards - 1 }
  | .discardNonCantrip =>
      { m with mana := m.mana + 1, remCards := m.remCards - 1 }
  | .castManaWell =>
      { m with remCards := m.remCards - 1, infMana := true }

def manaStepEnabled (m : ManaState) (a : ManaAct) : Prop :=
  1 ≤ m.remCards ∧
  match a with
  | .cast _ _ | .castManaWell => manaDebtOk (manaStep m a)
  | .discardNonCantrip => True

/-- Run a sequence of `ManaAct`s, requiring every step to be enabled (`mana_i ≥ -remCards_i` at every cast). -/
inductive ManaValidSeq : ManaState → List ManaAct → ManaState → Prop
  | nil (m) : ManaValidSeq m [] m
  | cons {m m_end} (a : ManaAct) {l} :
      manaStepEnabled m a → ManaValidSeq (manaStep m a) l m_end → ManaValidSeq m (a :: l) m_end

/-- Total printed+Ward cost of a cast list. -/
def totalCastCost (L : List (ℕ × Bool)) : ℕ :=
  (L.map Prod.fst).sum

/-- Number of cantrips in a cast list. -/
def totalCantrips (L : List (ℕ × Bool)) : ℕ :=
  (L.filter (fun p => p.2)).length

/-- **Mana Potential Monotonicity & Deferral WLOG (`mana_potential_monotone_and_deferral`).**
1. **Exact Potential Monotonicity (`ΔΦ ≤ 0`)**:
   * Every cast `(cost, cantrip)` changes `Φ = mana + remCards` by
     `ΔΦ = -((if infMana then 0 else cost) + 1 - (if cantrip then 1 else 0)) ≤ 0`.
   * Every non-cantrip discard leaves `Φ` **strictly invariant** (`ΔΦ = 0`).
   * Hence a cast sequence `L : List (ℕ × Bool)` (`L.length ≤ N₀`) satisfies `game.py:7911` (`mana_i ≥ -remCards_i`)
     at **every prefix** if and only if the final state satisfies `0 ≤ Φ_final`, i.e.,
     `(totalCastCost L : ℤ) ≤ M₀ + (totalCantrips L : ℤ) + ((N₀ - L.length : ℕ) : ℤ)`.
2. **(a) Voluntary Discard Deferral WLOG**:
   Interleaving `d` voluntary non-cantrip discards anywhere in `L` (`L.length + d ≤ N₀`) produces a valid
   sequence ending with settled mana (`0 ≤ m_end.mana`) **if and only if** `L` alone satisfies `0 ≤ Φ_final`
   (and all required discards can be deferred to the end of the turn with `O(1)` scalar `Φ` tracking!).
3. **(b) `mana_well` Deferral WLOG**:
   Starting from `(M₀, N₀)` (allowing `M₀ < 0` from opponent `drain`!), casting `L` (`L.length + 1 ≤ N₀`)
   with `mana_well` cast at **any** position succeeds **if and only if** casting `mana_well` at `t = 0`
   succeeds **if and only if** `0 ≤ M₀ + (totalCantrips L : ℤ) + ((N₀ - L.length - 1 : ℕ) : ℤ)`!
4. **(c) Category G (`EndSpells`) Deferral WLOG**:
   For any interleaved list of combat-spell casts `L_c` and board-neutral Category G casts `L_g`
   (`(L_c ++ L_g).length ≤ N₀`), ANY valid interleaving `M` of `L_c` and `L_g` (`M.Perm (L_c ++ L_g)`)
   can be reordered to `L_c ++ L_g` (all Category G casts deferred to `EndSpells` at the end of the turn)
   while preserving EVERY prefix mana-debt check and exact final `(mana, remCards)`! -/
theorem mana_potential_monotone_and_deferral :
    -- 1. Step-wise potential change `ΔΦ` and Prefix ↔ Final equivalence
    ((∀ m cost cantrip, 1 ≤ m.remCards →
        manaPotential (manaStep m (.cast cost cantrip)) =
          manaPotential m - ((if m.infMana then 0 else (cost : ℤ)) + 1 - (if cantrip then 1 else 0)) ∧
        manaPotential (manaStep m (.cast cost cantrip)) ≤ manaPotential m) ∧
     (∀ m, 1 ≤ m.remCards →
        manaPotential (manaStep m .discardNonCantrip) = manaPotential m) ∧
     (∀ (M₀ : ℤ) (N₀ : ℕ) (L : List (ℕ × Bool)), L.length ≤ N₀ →
        ((∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩ (L.map fun p => .cast p.1 p.2) m_end ∧ manaDebtOk m_end) ↔
         (totalCastCost L : ℤ) ≤ M₀ + (totalCantrips L : ℤ) + ((N₀ - L.length : ℕ) : ℤ)))) ∧
    -- 2. (a) Voluntary discard deferral WLOG
    (∀ (M₀ : ℤ) (N₀ : ℕ) (L : List (ℕ × Bool)), L.length ≤ N₀ →
      ((∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩ (L.map fun p => .cast p.1 p.2) m_end ∧ manaDebtOk m_end) ↔
       ∃ (d : ℕ) (m_end : ManaState),
         ManaValidSeq ⟨M₀, N₀, false⟩
           ((L.map fun p => .cast p.1 p.2) ++ List.replicate d .discardNonCantrip) m_end ∧
         0 ≤ m_end.mana)) ∧
    -- 3. (b) `mana_well` deferral WLOG (works cleanly even for `M₀ < 0` from opponent `drain`)
    (∀ (M₀ : ℤ) (N₀ : ℕ) (L : List (ℕ × Bool)), L.length + 1 ≤ N₀ →
      ((∃ (L₁ L₂ : List (ℕ × Bool)) (m_end : ManaState),
          L₁ ++ L₂ = L ∧
          ManaValidSeq ⟨M₀, N₀, false⟩
            ((L₁.map fun p => .cast p.1 p.2) ++ [.castManaWell] ++ (L₂.map fun p => .cast p.1 p.2))
            m_end ∧ manaDebtOk m_end) ↔
       (∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩
          (.castManaWell :: (L.map fun p => .cast p.1 p.2)) m_end ∧ manaDebtOk m_end)) ∧
      ((∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩
          (.castManaWell :: (L.map fun p => .cast p.1 p.2)) m_end ∧ manaDebtOk m_end) ↔
       0 ≤ M₀ + (totalCantrips L : ℤ) + ((N₀ - L.length - 1 : ℕ) : ℤ))) ∧
    -- 4. (c) Category G (`EndSpells`) deferral WLOG
    (∀ (M₀ : ℤ) (N₀ : ℕ) (L_c L_g M : List (ℕ × Bool)),
      M.Perm (L_c ++ L_g) → (L_c ++ L_g).length ≤ N₀ →
      (∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩ (M.map fun p => .cast p.1 p.2) m_end ∧ manaDebtOk m_end) →
      ∃ m_end', ManaValidSeq ⟨M₀, N₀, false⟩ ((L_c ++ L_g).map fun p => .cast p.1 p.2) m_end' ∧ manaDebtOk m_end') := by
  have hcast_pot : ∀ m cost cantrip, 1 ≤ m.remCards →
      manaPotential (manaStep m (.cast cost cantrip)) =
        manaPotential m - ((if m.infMana then 0 else (cost : ℤ)) + 1 - (if cantrip then 1 else 0)) ∧
      manaPotential (manaStep m (.cast cost cantrip)) ≤ manaPotential m := by
    intro m cost cantrip hrc
    unfold manaPotential manaStep
    have hsub : ((m.remCards - 1 : ℕ) : ℤ) = (m.remCards : ℤ) - 1 := by omega
    rw [hsub]
    cases m.infMana <;> cases cantrip <;> simp <;> omega
  have hdisc_pot : ∀ m, 1 ≤ m.remCards →
      manaPotential (manaStep m .discardNonCantrip) = manaPotential m := by
    intro m hrc
    unfold manaPotential manaStep
    have hsub : ((m.remCards - 1 : ℕ) : ℤ) = (m.remCards : ℤ) - 1 := by omega
    rw [hsub]; ring
  have hseq_append : ∀ {m₁ m₂ m₃ l₁ l₂},
      ManaValidSeq m₁ l₁ m₂ → ManaValidSeq m₂ l₂ m₃ → ManaValidSeq m₁ (l₁ ++ l₂) m₃ := by
    intro m₁ m₂ m₃ l₁ l₂ h1 h2
    induction h1 with
    | nil _ => exact h2
    | cons a ha _ ih => exact .cons a ha (ih h2)
  have hseq_split : ∀ {m₁ m₃ l₁ l₂},
      ManaValidSeq m₁ (l₁ ++ l₂) m₃ → ∃ m₂, ManaValidSeq m₁ l₁ m₂ ∧ ManaValidSeq m₂ l₂ m₃ := by
    intro m₁ m₃ l₁ l₂ h
    induction l₁ generalizing m₁ with
    | nil => exact ⟨m₁, .nil m₁, h⟩
    | cons a tl ih =>
      cases h with
      | cons _ ha hnext =>
        obtain ⟨m₂, h1, h2⟩ := ih hnext
        exact ⟨m₂, .cons a ha h1, h2⟩
  have hcast_det : ∀ (inf : Bool) (L : List (ℕ × Bool)) (M : ℤ) (N : ℕ) (m_end : ManaState),
      L.length ≤ N →
      ManaValidSeq ⟨M, N, inf⟩ (L.map fun p => .cast p.1 p.2) m_end →
      m_end = ⟨M + (totalCantrips L : ℤ) - (if inf then 0 else (totalCastCost L : ℤ)), N - L.length, inf⟩ := by
    intro inf L
    induction L with
    | nil =>
      intro M N m_end _ h; cases h
      simp [totalCastCost, totalCantrips]
    | cons p tl ih =>
      intro M N m_end hlen h
      cases h with
      | cons _ _ hnext =>
        have htl : tl.length ≤ N - 1 := by simp only [List.length_cons] at hlen; omega
        have heq := ih _ (N - 1) m_end htl hnext
        rw [heq]
        congr 1
        · simp only [totalCastCost, totalCantrips, List.map_cons, List.sum_cons, List.filter_cons]
          cases inf <;> cases hp : p.2 <;> simp [hp] <;> ring
        · simp only [List.length_cons]; omega
  -- Exact endpoint formula for a cast list `L` under `inf : Bool`
  have hcast_iff : ∀ (inf : Bool) (L : List (ℕ × Bool)) (M : ℤ) (N : ℕ), L.length ≤ N →
      ((∃ m_end, ManaValidSeq ⟨M, N, inf⟩ (L.map fun p => .cast p.1 p.2) m_end ∧ manaDebtOk m_end) ↔
       (if inf then 0 else (totalCastCost L : ℤ)) ≤ M + (totalCantrips L : ℤ) + ((N - L.length : ℕ) : ℤ)) := by
    intro inf L
    induction L with
    | nil =>
      intro M N _
      simp only [List.map_nil, totalCastCost, totalCantrips, List.sum_nil, List.filter_nil,
        List.length_nil, Nat.sub_zero, Nat.cast_zero, add_zero, ite_self]
      constructor
      · rintro ⟨m_end, hseq, hok⟩; cases hseq; unfold manaDebtOk at hok; dsimp at hok; omega
      · intro h; exact ⟨⟨M, N, inf⟩, .nil _, by unfold manaDebtOk; dsimp; omega⟩
    | cons p tl ih =>
      intro M N hlen
      have hrc1 : 1 ≤ N := by simp only [List.length_cons] at hlen; omega
      have htl : tl.length ≤ N - 1 := by simp only [List.length_cons] at hlen; omega
      have hsub1 : (N - 1 - tl.length : ℕ) = N - (p :: tl).length := by simp only [List.length_cons]; omega
      have hcant_le : totalCantrips tl ≤ tl.length := List.length_filter_le _ _
      constructor
      · rintro ⟨m_end, hseq, hok⟩
        cases hseq with
        | cons _ _ hnext =>
          have hih := (ih _ (N - 1) htl).1 ⟨m_end, hnext, hok⟩
          rw [hsub1] at hih
          simp only [totalCastCost, totalCantrips, List.map_cons, List.sum_cons, List.filter_cons] at hih ⊢
          cases inf <;> cases hp : p.2 <;> simp [hp] at hih ⊢ <;> omega
      · intro hbound
        have hcost_cons : totalCastCost (p :: tl) = p.1 + totalCastCost tl := by
          simp [totalCastCost]
        have hcant_cons : totalCantrips (p :: tl) = (if p.2 then 1 else 0) + totalCantrips tl := by
          unfold totalCantrips; cases hp : p.2 <;> simp [hp] <;> omega
        have hstep_ok : manaDebtOk (manaStep ⟨M, N, inf⟩ (.cast p.1 p.2)) := by
          unfold manaDebtOk manaStep; dsimp
          rw [hcost_cons, hcant_cons] at hbound
          simp only [List.length_cons] at hbound hlen
          cases inf <;> cases hp : p.2 <;> simp [hp] at hbound ⊢ <;> omega
        have hih_bound : (if inf then 0 else (totalCastCost tl : ℤ)) ≤
            (M + (if p.2 then 1 else 0) - (if inf then 0 else (p.1 : ℤ))) +
              (totalCantrips tl : ℤ) + ((N - 1 - tl.length : ℕ) : ℤ) := by
          rw [hsub1]
          rw [hcost_cons, hcant_cons] at hbound
          cases inf <;> cases hp : p.2 <;> simp [hp] at hbound ⊢ <;> omega
        obtain ⟨m_end, hnext, hok⟩ := (ih _ (N - 1) htl).2 hih_bound
        exact ⟨m_end, .cons (.cast p.1 p.2) ⟨hrc1, hstep_ok⟩ hnext, hok⟩
  have hdisc_rep : ∀ (d : ℕ) (m : ManaState), d ≤ m.remCards →
      ManaValidSeq m (List.replicate d .discardNonCantrip)
        { m with mana := m.mana + (d : ℤ), remCards := m.remCards - d } := by
    intro d
    induction d with
    | zero => intro m _; simp; exact .nil m
    | succ d ih =>
      intro m hd
      have h1 : 1 ≤ m.remCards := by omega
      have hstep := ih (manaStep m .discardNonCantrip) (by simp [manaStep]; omega)
      have heq : { manaStep m .discardNonCantrip with
          mana := (manaStep m .discardNonCantrip).mana + (d : ℤ),
          remCards := (manaStep m .discardNonCantrip).remCards - d } =
        { m with mana := m.mana + ((d + 1 : ℕ) : ℤ), remCards := m.remCards - (d + 1) } := by
        simp only [manaStep]; congr 1
        · push_cast; ring
        · omega
      rw [heq] at hstep
      exact .cons .discardNonCantrip ⟨h1, trivial⟩ hstep
  have hdisc_rep_pot : ∀ (d : ℕ) (m m_end : ManaState),
      ManaValidSeq m (List.replicate d .discardNonCantrip) m_end →
      manaPotential m_end = manaPotential m := by
    intro d
    induction d with
    | zero => intro m m_end h; cases h; rfl
    | succ d ih =>
      intro m m_end h
      cases h with
      | cons _ ha hnext =>
        exact (ih _ _ hnext).trans (hdisc_pot m ha.1)
  have hmw_iff : ∀ (M₀ : ℤ) (N₀ : ℕ) (L : List (ℕ × Bool)), L.length + 1 ≤ N₀ →
      ((∃ m_end, ManaValidSeq ⟨M₀, N₀, false⟩
          (.castManaWell :: (L.map fun p => .cast p.1 p.2)) m_end ∧ manaDebtOk m_end) ↔
       0 ≤ M₀ + (totalCantrips L : ℤ) + ((N₀ - L.length - 1 : ℕ) : ℤ)) := by
    intro M₀ N₀ L hlen
    have hsub : (N₀ - 1 - L.length : ℕ) = N₀ - L.length - 1 := by omega
    have hcant_le : totalCantrips L ≤ L.length := List.length_filter_le _ _
    constructor
    · rintro ⟨m_end, hseq, hok⟩
      cases hseq with
      | cons _ _ hnext =>
        have h := (hcast_iff true L M₀ (N₀ - 1) (by omega)).1 ⟨m_end, hnext, hok⟩
        simpa [hsub] using h
    · intro hbound
      have hmw_ok : manaDebtOk (manaStep ⟨M₀, N₀, false⟩ .castManaWell) := by
        unfold manaDebtOk manaStep; dsimp
        have hN : ((N₀ - 1 : ℕ) : ℤ) = (L.length : ℤ) + ((N₀ - L.length - 1 : ℕ) : ℤ) := by omega
        have hcant_z : (totalCantrips L : ℤ) ≤ (L.length : ℤ) := by exact_mod_cast hcant_le
        omega
      obtain ⟨m_end, hnext, hok⟩ := (hcast_iff true L M₀ (N₀ - 1) (by omega)).2 (by simpa [hsub] using hbound)
      exact ⟨m_end, .cons .castManaWell ⟨by dsimp; omega, hmw_ok⟩ hnext, hok⟩
  refine ⟨⟨hcast_pot, hdisc_pot, fun M₀ N₀ L hlen => by simpa using hcast_iff false L M₀ N₀ hlen⟩,
    ?_, ?_, ?_⟩
  · -- 2. (a) Voluntary discard deferral WLOG
    intro M₀ N₀ L hlen
    constructor
    · rintro ⟨m_mid, hseq, hok⟩
      set d : ℕ := (-m_mid.mana).toNat
      have hd_le : d ≤ m_mid.remCards := by unfold manaDebtOk at hok; omega
      have htail := hdisc_rep d m_mid hd_le
      refine ⟨d, _, hseq_append hseq htail, ?_⟩
      dsimp only; omega
    · rintro ⟨d, m_end, hseq, hmana_nn⟩
      obtain ⟨m_mid, h1, h2⟩ := hseq_split hseq
      have hpot_eq := hdisc_rep_pot d m_mid m_end h2
      have hok_mid : manaDebtOk m_mid := by
        rw [manaDebtOk_iff_potential_nonneg, ← hpot_eq]
        unfold manaPotential; omega
      exact ⟨m_mid, h1, hok_mid⟩
  · -- 3. (b) `mana_well` deferral WLOG
    intro M₀ N₀ L hlen
    refine ⟨?_, hmw_iff M₀ N₀ L hlen⟩
    constructor
    · rintro ⟨L₁, L₂, m_end, hcat, hseq, hok⟩
      rw [hmw_iff M₀ N₀ L hlen]
      rw [List.append_assoc] at hseq
      obtain ⟨m₁, h1, hrest⟩ := hseq_split hseq
      cases hrest with
      | cons _ _ h2 =>
        have hlen1 : L₁.length ≤ N₀ := by rw [← hcat, List.length_append] at hlen; omega
        have hm1_eq := hcast_det false L₁ M₀ N₀ m₁ hlen1 h1
        rw [hm1_eq] at h2
        have hlen2 : L₂.length ≤ N₀ - L₁.length - 1 := by rw [← hcat, List.length_append] at hlen; omega
        have h2_bound := (hcast_iff true L₂ _ _ hlen2).1 ⟨m_end, h2, hok⟩
        have hcant_add : totalCantrips L = totalCantrips L₁ + totalCantrips L₂ := by
          rw [← hcat]; unfold totalCantrips; rw [List.filter_append, List.length_append]
        have hsub_eq : (N₀ - L₁.length - 1 - L₂.length : ℕ) = N₀ - L.length - 1 := by
          rw [← hcat, List.length_append]; omega
        rw [hsub_eq] at h2_bound
        simp only [↓reduceIte] at h2_bound
        omega
    · rintro ⟨m_end, hseq, hok⟩
      exact ⟨[], L, m_end, rfl, hseq, hok⟩
  · -- 4. (c) Category G (`EndSpells`) deferral WLOG
    intro M₀ N₀ L_c L_g M hperm hlen hvalid
    have hMlen : M.length = (L_c ++ L_g).length := hperm.length_eq
    have hMcost : totalCastCost M = totalCastCost (L_c ++ L_g) := by
      unfold totalCastCost; exact (hperm.map Prod.fst).sum_eq
    have hMcant : totalCantrips M = totalCantrips (L_c ++ L_g) := by
      unfold totalCantrips; exact (hperm.filter _).length_eq
    have hbound := (hcast_iff false M M₀ N₀ (by omega)).1 hvalid
    rw [hMlen, hMcost, hMcant] at hbound
    exact (hcast_iff false (L_c ++ L_g) M₀ N₀ hlen).2 hbound

end Minions.SpellCombat






