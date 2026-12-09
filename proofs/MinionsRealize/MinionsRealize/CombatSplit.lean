import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto

/-!
# Splitting the Moves phase into combat-relevant vs non-combat-relevant units

After the Fates phase fixes the set `R` of enemies to be removed (`kill e = true`), we want to split the
Moves phase into two sub-phases:

1. **Combat-relevant moves (`C ⊆ U`)**: units whose moves can affect whether `R` is realizable.
2. **Non-combat-relevant moves (`U \ C`)**: units whose moves need **no** further combat/SAT legality checks
   once Phase 1 succeeds, because the null turn (`dest v = orig v`) is guaranteed legal and any subsequent
   valid non-combat move assignment extends the combat realization by appending moves/cycles after it.

## Exact sufficient (and tight) characterization of `CombatSet I C`

A subset `C : Finset U` is a valid combat-relevant set for a declaration `I` (with removed enemies
`killed I := univ.filter (fun e => I.kill e = true)`) when two conditions hold:

1. **`no_noncombat_atk`**: no unit `v ∉ C` can deal positive damage to (or unsummon) any enemy `e ∈ killed I`
   from any hex reachable by `v` once `killed I` are gone:
   `∀ v ∉ C, ∀ h e, I.kill e = true → I.reach v h (killed I) = true → I.dmg v h e = 0`.
2. **`no_combat_onto_noncombat`**: no combat-relevant unit `u ∈ C` ends on the starting hex of a
   non-combat unit `v ∉ C`:
   `∀ u ∈ C, ∀ v ∉ C, I.dest u ≠ I.orig v`.

Why condition (2) is **necessary** (not just (1)): if `u ∈ C` moves onto `orig v` for a non-combat unit `v ∉ C`,
then `v` cannot take the null move (stay at `orig v`), and if `v` is boxed in by surviving enemies, `u`'s move
is not even realizable. Two ways to guarantee (2) in the engine:

* **Static closure (`staticCombatClosure`)**: start from `C₀` (all units that can hit some `e ∈ killed I`
  from some `killed I`-reachable hex) and close under `u ∈ C ∧ reach u (orig v) (killed I) → v ∈ C`.
* **Dynamic promotion**: start from `C₀` and, whenever a committed `u ∈ C` picks `dest u = orig v` for an
  uncommitted `v ∉ C`, promote `v` into `C` (still strictly inside Phase 1).

## Main theorems proved below (zero `sorry`)

1. **`null_completion_of_realizable`**: Under `CombatSet I C`, if a full declaration `I` is realizable
   (even with arbitrary moves of `U \ C`), then the **null completion** (`dest v := orig v` for `v ∉ C`) is
   also realizable, and admits a realization using **only** actions on units in `C` (`ReachOnlyIn`).
2. **`extend_noncombat_realizable`**: Once the null completion on `C` is realizable, **any** assignment
   `dest_NC` on `U \ C` that agrees with `I.dest` on `C` and satisfies only the trivial post-combat
   move-only conditions (each `v ∉ C` can reach `dest_NC v` with `killed I` dead, pairwise distinct,
   disjoint from `{I.dest u | u ∈ C}` and surviving enemies) is **guaranteed realizable** — zero combat/SAT
   legality checks needed in Phase 2!
3. **`partial_noncombat_null_safe`**: At any partial state during Phase 2 where committed non-combat units
   `M_done ⊆ U \ C` satisfy the move-only conditions and avoid `orig w` of uncommitted `w ∈ (U \ C) \ M_done`,
   completing the remaining uncommitted units with the null move (`dest w = orig w`) is guaranteed legal.
-/

namespace Minions.CombatSplit

open Finset

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- Complete attack-phase declaration with explicit hex occupancy and simultaneous move cycles
(`MinionsMove::Cycle`). Friends never block paths; only living enemies block paths and occupy enemy hexes. -/
structure BoardInst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  /-- Starting hex of each friendly unit (pairwise distinct). -/
  orig : U → H
  orig_inj : Function.Injective orig
  /-- Declared final hex of each friendly unit (`dest u = orig u` means `u` stays). -/
  dest : U → H
  /-- Starting hex of each enemy unit (disjoint from friendly starting hexes). -/
  eh : E → H
  orig_ne_eh : ∀ u e, orig u ≠ eh e
  /-- `u` can walk/fly from `orig u` to `h` once the enemies `D` are removed. -/
  reach : U → H → Finset E → Bool
  reach_orig : ∀ u D, reach u (orig u) D = true
  reach_mono : ∀ u h D D', D ⊆ D' → reach u h D = true → reach u h D' = true
  reach_ne_living : ∀ u h D e, reach u h D = true → e ∉ D → h ≠ eh e
  /-- Damage `u` deals `e` attacking from hex `h` (0 if out of range, wrong fate, or lumbering after moving). -/
  dmg : U → H → E → ℕ
  /-- Damage required to remove `e`. -/
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  /-- Whether `e` is declared to be removed (`Fates` phase). -/
  kill : E → Bool
  /-- Whether `e` is the enemy necromancer (removing it wins immediately). -/
  necro : E → Bool

/-- The set of enemies declared to be removed. -/
def killed (I : BoardInst U E H) : Finset E :=
  univ.filter fun e => I.kill e = true

/-- Concrete state of the attack phase, tracking each friendly unit's current hex `pos`. -/
@[ext]
structure BoardSt (U E H : Type) where
  pos : U → H
  dead : Finset E
  moved : Finset U
  used : Finset U
  acc : E → ℕ

/-- Actions of the attack phase: single move, simultaneous cycle (`MinionsMove::Cycle`), or attack.
A cycle action is given by a nonempty finset `S` of distinct movers whose destinations permute their
starting hexes (equivalently a disjoint union of simultaneous `MinionsMove::Cycle` rings). -/
inductive Act (U E : Type)
  | move (u : U)
  | cycle (S : Finset U)
  | atk (u : U) (e : E)

/-- Whether an action is enabled in concrete state `s`. -/
def enabled (I : BoardInst U E H) (s : BoardSt U E H) : Act U E → Prop
  | .move u =>
      I.dest u ≠ I.orig u ∧
      u ∉ s.moved ∧ u ∉ s.used ∧
      I.reach u (I.dest u) s.dead = true ∧
      (∀ w, s.pos w ≠ I.dest u)
  | .cycle S =>
      S.Nonempty ∧
      (∀ u ∈ S, I.dest u ≠ I.orig u ∧ u ∉ s.moved ∧ u ∉ s.used ∧ I.reach u (I.dest u) s.dead = true) ∧
      (∀ u ∈ S, ∃ v ∈ S, I.dest u = I.orig v) ∧
      (∀ u ∈ S, ∀ v ∈ S, I.dest u = I.dest v → u = v)
  | .atk u e =>
      u ∉ s.used ∧
      (I.dest u ≠ I.orig u → u ∈ s.moved) ∧
      e ∉ s.dead ∧ I.kill e = true ∧
      0 < I.dmg u (s.pos u) e

/-- State after applying an action. -/
noncomputable def apply (I : BoardInst U E H) (s : BoardSt U E H) : Act U E → BoardSt U E H
  | .move u =>
      { s with
        pos := Function.update s.pos u (I.dest u)
        moved := insert u s.moved }
  | .cycle S =>
      { s with
        pos := fun u => if u ∈ S then I.dest u else s.pos u
        moved := s.moved ∪ S }
  | .atk u e =>
      let a := s.acc e + I.dmg u (s.pos u) e
      { s with
        used := insert u s.used
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }

/-- Attack-phase goal: enemy necromancer removed, or all declared moves and removals completed. -/
def goal (I : BoardInst U E H) (s : BoardSt U E H) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.dest u ≠ I.orig u → u ∈ s.moved) ∧ (∀ e, I.kill e = true → e ∈ s.dead))

/-- Initial state of the attack phase. -/
def start (I : BoardInst U E H) : BoardSt U E H :=
  ⟨I.orig, ∅, ∅, ∅, fun _ => 0⟩

/-- Reachability of `goal` from state `s`. -/
inductive Reach (I : BoardInst U E H) : BoardSt U E H → Prop
  | done {s} : goal I s → Reach I s
  | step {s} (a : Act U E) : enabled I s a → Reach I (apply I s a) → Reach I s

/-- Reachability using only actions on units inside `C`. -/
def actIn (C : Finset U) : Act U E → Prop
  | .move u => u ∈ C
  | .cycle S => S ⊆ C
  | .atk u _ => u ∈ C

inductive ReachOnlyIn (I : BoardInst U E H) (C : Finset U) : BoardSt U E H → Prop
  | done {s} : goal I s → ReachOnlyIn I C s
  | step {s} (a : Act U E) : actIn C a → enabled I s a → ReachOnlyIn I C (apply I s a) → ReachOnlyIn I C s

theorem ReachOnlyIn.toReach {I : BoardInst U E H} {C : Finset U} {s : BoardSt U E H}
    (h : ReachOnlyIn I C s) : Reach I s := by
  induction h with
  | done hg => exact .done hg
  | step a _ ha _ ih => exact .step a ha ih

/-- A declaration is realizable if `goal` is reachable from `start`. -/
def Realizable (I : BoardInst U E H) : Prop := Reach I (start I)

/-- Replace `dest` with `dest'` (keeping all board/fate data identical). -/
def withDest (I : BoardInst U E H) (dest' : U → H) : BoardInst U E H :=
  { I with dest := dest' }

/-- The null completion outside `C`: keep `I.dest` on `C`, stay put (`orig`) on `U \ C`. -/
noncomputable def nullOutside (I : BoardInst U E H) (C : Finset U) : BoardInst U E H :=
  withDest I (fun u => if u ∈ C then I.dest u else I.orig u)

/-! ## Combat-relevant sets -/

/-- Exact sufficient characterization of a combat-relevant unit set `C`:
1. No unit outside `C` can damage any target in `killed I` from any `killed I`-reachable hex.
2. No unit inside `C` ends on the starting hex of any unit outside `C`. -/
structure CombatSet (I : BoardInst U E H) (C : Finset U) : Prop where
  no_noncombat_atk :
    ∀ v, v ∉ C → ∀ h e, I.kill e = true → I.reach v h (killed I) = true → I.dmg v h e = 0
  no_combat_onto_noncombat :
    ∀ u ∈ C, ∀ v, v ∉ C → I.dest u ≠ I.orig v

/-- Seed `C₀`: units that can deal positive damage to at least one removed enemy from some reachable hex. -/
def combatSeed (I : BoardInst U E H) : Finset U :=
  univ.filter fun u => ∃ e ∈ killed I, ∃ h, I.reach u h (killed I) = true ∧ 0 < I.dmg u h e

/-- One step of static displacement closure: add any unit whose `orig` is reachable by a unit already in `C`. -/
def closeStep (I : BoardInst U E H) (C : Finset U) : Finset U :=
  C ∪ univ.filter fun v => ∃ u ∈ C, I.reach u (I.orig v) (killed I) = true

def closeIter (I : BoardInst U E H) : ℕ → Finset U
  | 0 => combatSeed I
  | k + 1 => closeStep I (closeIter I k)

/-- Static combat-relevant set (known immediately after Fates, before Moves begins). -/
def staticCombatClosure (I : BoardInst U E H) : Finset U :=
  closeIter I (Fintype.card U)

private theorem closeIter_mono (I : BoardInst U E H) {j k : ℕ} (h : j ≤ k) :
    closeIter I j ⊆ closeIter I k := by
  induction h with
  | refl => exact Subset.rfl
  | step _ ih => exact ih.trans subset_union_left

private theorem closeIter_card_ge (I : BoardInst U E H) (m : ℕ)
    (h : ∀ k < m, closeIter I (k + 1) ≠ closeIter I k) : m ≤ (closeIter I m).card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hss : closeIter I m ⊂ closeIter I (m + 1) :=
      ssubset_of_subset_of_ne subset_union_left (fun he => h m (Nat.lt_succ_self m) he.symm)
    have := card_lt_card hss
    omega

private theorem closeIter_fixed (I : BoardInst U E H) :
    closeStep I (staticCombatClosure I) = staticCombatClosure I := by
  by_contra hne
  have hdiff : ∀ k < Fintype.card U + 1, closeIter I (k + 1) ≠ closeIter I k := by
    intro k hk heq
    have hstab : ∀ j, k ≤ j → closeIter I j = closeIter I k := by
      intro j hj
      induction hj with
      | refl => rfl
      | step _ ih => show closeStep I (closeIter I _) = _; rw [ih]; exact heq
    have h1 := hstab (Fintype.card U + 1) (by omega)
    have h2 := hstab (Fintype.card U) (by omega)
    exact hne (by show closeIter I (Fintype.card U + 1) = closeIter I (Fintype.card U); rw [h1, h2])
  have h1 := closeIter_card_ge I (Fintype.card U + 1) hdiff
  have h2 := card_le_univ (closeIter I (Fintype.card U + 1))
  omega

/-- Any declaration whose combat-unit moves are `killed I`-reachable satisfies `CombatSet` on `staticCombatClosure`. -/
theorem staticCombatClosure_is_combatSet (I : BoardInst U E H)
    (hreach : ∀ u ∈ staticCombatClosure I, I.reach u (I.dest u) (killed I) = true) :
    CombatSet I (staticCombatClosure I) where
  no_noncombat_atk := by
    intro v hv h e hke hr
    by_contra hpos
    have hgt : 0 < I.dmg v h e := Nat.pos_of_ne_zero hpos
    have hseed : v ∈ combatSeed I := by
      simp only [combatSeed, killed, mem_filter, mem_univ, true_and]
      exact ⟨e, hke, h, hr, hgt⟩
    exact hv (closeIter_mono I (Nat.zero_le _) hseed)
  no_combat_onto_noncombat := by
    intro u hu v hv heq
    have hru : I.reach u (I.orig v) (killed I) = true := by rw [← heq]; exact hreach u hu
    have hmem : v ∈ closeStep I (staticCombatClosure I) := by
      apply mem_union_right
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨u, hu, hru⟩
    rw [closeIter_fixed] at hmem
    exact hv hmem

/-! ## State invariants along reachable trajectories -/

/-- Invariant maintained by every valid state reached from `start I`. -/
structure Inv (I : BoardInst U E H) (s : BoardSt U E H) : Prop where
  dead_sub : s.dead ⊆ killed I
  pos_moved : ∀ u, u ∈ s.moved → s.pos u = I.dest u
  pos_unmoved : ∀ u, u ∉ s.moved → s.pos u = I.orig u
  pos_reach : ∀ u, I.reach u (s.pos u) s.dead = true

private theorem inv_start (I : BoardInst U E H) : Inv I (start I) where
  dead_sub := empty_subset _
  pos_moved := by intro u hu; simp [start] at hu
  pos_unmoved := by intro u _; rfl
  pos_reach := by intro u; exact I.reach_orig u ∅

private theorem inv_apply {I : BoardInst U E H} {s : BoardSt U E H} {a : Act U E}
    (hi : Inv I s) (ha : enabled I s a) : Inv I (apply I s a) := by
  cases a with
  | move u =>
    obtain ⟨_, _, _, hru, _⟩ := ha
    refine ⟨hi.dead_sub, ?_, ?_, ?_⟩
    · intro w hw
      simp only [apply, mem_insert] at hw ⊢
      rcases hw with rfl | hw
      · simp
      · by_cases hwu : w = u
        · subst hwu; simp
        · simp [Function.update_of_ne hwu, hi.pos_moved w hw]
    · intro w hw
      simp only [apply, mem_insert, not_or] at hw ⊢
      simp [Function.update_of_ne hw.1, hi.pos_unmoved w hw.2]
    · intro w
      simp only [apply]
      by_cases hwu : w = u
      · subst hwu; simpa using hru
      · simpa [Function.update_of_ne hwu] using hi.pos_reach w
  | cycle S =>
    obtain ⟨_, hS, _, _⟩ := ha
    refine ⟨hi.dead_sub, ?_, ?_, ?_⟩
    · intro w hw
      simp only [apply, mem_union] at hw ⊢
      by_cases hws : w ∈ S
      · simp [hws]
      · simp [hws, hi.pos_moved w (hw.resolve_right hws)]
    · intro w hw
      simp only [apply, mem_union, not_or] at hw ⊢
      simp [hw.2, hi.pos_unmoved w hw.1]
    · intro w
      simp only [apply]
      by_cases hws : w ∈ S
      · simp [hws, (hS w hws).2.2.2]
      · simp [hws, hi.pos_reach w]
  | atk u e =>
    obtain ⟨_, _, _, hke, _⟩ := ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [apply]
      split_ifs
      · exact insert_subset (by simp [killed, hke]) hi.dead_sub
      · exact hi.dead_sub
    · intro w hw; exact hi.pos_moved w hw
    · intro w hw; exact hi.pos_unmoved w hw
    · intro w
      simp only [apply]
      split_ifs
      · exact I.reach_mono w (s.pos w) s.dead (insert e s.dead) (subset_insert _ _) (hi.pos_reach w)
      · exact hi.pos_reach w

/-! ## Theorem 1: Null completion outside `C` is realizable (using only units in `C`) -/

/-- Project a full-turn state `s` onto the combat-relevant subset `C`, freezing every `v ∉ C` at `I.orig v`. -/
noncomputable def projSt (I : BoardInst U E H) (C : Finset U) (s : BoardSt U E H) : BoardSt U E H where
  pos := fun u => if u ∈ C then s.pos u else I.orig u
  dead := s.dead
  moved := s.moved ∩ C
  used := s.used ∩ C
  acc := s.acc

private theorem projSt_start (I : BoardInst U E H) (C : Finset U) :
    projSt I C (start I) = start (nullOutside I C) := by
  ext u
  · simp [projSt, start, nullOutside, withDest]
  · rfl
  · simp [projSt, start]
  · simp [projSt, start]
  · rfl

private theorem projSt_goal {I : BoardInst U E H} {C : Finset U} {s : BoardSt U E H}
    (hg : goal I s) : goal (nullOutside I C) (projSt I C s) := by
  rcases hg with ⟨e, hed, hne⟩ | ⟨hm, hk⟩
  · exact Or.inl ⟨e, hed, hne⟩
  · refine Or.inr ⟨?_, hk⟩
    intro u hdu
    simp only [nullOutside, withDest] at hdu
    by_cases huc : u ∈ C
    · simp only [huc, ↓reduceIte] at hdu
      exact mem_inter.2 ⟨hm u hdu, huc⟩
    · simp [huc] at hdu

private theorem proj_reach_step {I : BoardInst U E H} {C : Finset U} (hC : CombatSet I C)
    {s : BoardSt U E H} (hi : Inv I s) (hr : Reach I s) :
    ReachOnlyIn (nullOutside I C) C (projSt I C s) := by
  induction hr with
  | done hg => exact .done (projSt_goal hg)
  | @step s a ha _ ih =>
    have hi' := inv_apply hi ha
    have ih' := ih hi'
    cases a with
    | move u =>
      by_cases huc : u ∈ C
      · -- Keep the move of `u ∈ C`.
        obtain ⟨hdu, hnm, hnu, hru, hfree⟩ := ha
        have hen : enabled (nullOutside I C) (projSt I C s) (.move u) := by
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · simpa [nullOutside, withDest, huc] using hdu
          · simp [projSt, hnm]
          · simp [projSt, hnu]
          · simpa [nullOutside, withDest, projSt, huc] using hru
          · intro w
            simp only [projSt, nullOutside, withDest, huc, ↓reduceIte]
            by_cases hwc : w ∈ C
            · simp [hwc, hfree w]
            · simp only [hwc, ↓reduceIte]
              exact (hC.no_combat_onto_noncombat u huc w hwc).symm
        have happ : apply (nullOutside I C) (projSt I C s) (.move u) = projSt I C (apply I s (.move u)) := by
          ext w
          · by_cases hwu : w = u
            · subst hwu; simp [apply, projSt, nullOutside, withDest, huc]
            · by_cases hwc : w ∈ C <;> simp [apply, projSt, hwu, hwc]
          · rfl
          · simp [apply, projSt, insert_inter_of_mem huc]
          · rfl
          · rfl
        rw [← happ] at ih'
        exact .step (.move u) huc hen ih'
      · -- Drop the move of `u ∉ C`: `projSt` does not change.
        have hsame : projSt I C (apply I s (.move u)) = projSt I C s := by
          ext w
          · by_cases hwc : w ∈ C
            · have hwu : w ≠ u := fun h => huc (h ▸ hwc)
              simp [projSt, apply, hwc, hwu]
            · simp [projSt, hwc]
          · rfl
          · simp only [projSt, apply, mem_inter, mem_insert]
            constructor
            · rintro ⟨rfl | hw, hwc⟩
              · exact absurd hwc huc
              · exact ⟨hw, hwc⟩
            · rintro ⟨hw, hwc⟩
              exact ⟨Or.inr hw, hwc⟩
          · rfl
          · rfl
        rw [hsame] at ih'
        exact ih'
    | cycle S =>
      obtain ⟨_, hS, hring, hinj⟩ := ha
      let SC := S ∩ C
      by_cases hne : SC.Nonempty
      · -- Keep the sub-cycle `S ∩ C` (closed by `no_combat_onto_noncombat`).
        have hen : enabled (nullOutside I C) (projSt I C s) (.cycle SC) := by
          refine ⟨hne, ?_, ?_, ?_⟩
          · intro u hu
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            obtain ⟨hdu, hnm, hnu, hru⟩ := hS u huS
            refine ⟨?_, ?_, ?_, ?_⟩
            · simpa [nullOutside, withDest, huC] using hdu
            · simp [projSt, hnm]
            · simp [projSt, hnu]
            · simpa [nullOutside, withDest, projSt, huC] using hru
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
        have happ : apply (nullOutside I C) (projSt I C s) (.cycle SC) = projSt I C (apply I s (.cycle S)) := by
          ext w
          · by_cases hwc : w ∈ C
            · by_cases hws : w ∈ S
              · simp [apply, projSt, nullOutside, withDest, SC, hwc, hws]
              · simp [apply, projSt, SC, hwc, hws]
            · simp [apply, projSt, SC, hwc]
          · rfl
          · simp only [apply, projSt, SC, mem_union, mem_inter]
            tauto
          · rfl
          · rfl
        rw [← happ] at ih'
        exact .step (.cycle SC) inter_subset_right hen ih'
      · -- No unit of `S` is in `C`: drop the entire cycle.
        have hdisj : ∀ w ∈ C, w ∉ S := fun w hwc hws => hne ⟨w, mem_inter.2 ⟨hws, hwc⟩⟩
        have hsame : projSt I C (apply I s (.cycle S)) = projSt I C s := by
          ext w
          · by_cases hwc : w ∈ C
            · simp [projSt, apply, hwc, hdisj w hwc]
            · simp [projSt, hwc]
          · rfl
          · simp only [projSt, apply, mem_inter, mem_union]
            constructor
            · rintro ⟨hw | hws, hwc⟩
              · exact ⟨hw, hwc⟩
              · exact absurd hws (hdisj w hwc)
            · rintro ⟨hw, hwc⟩
              exact ⟨Or.inl hw, hwc⟩
          · rfl
          · rfl
        rw [hsame] at ih'
        exact ih'
    | atk u e =>
      obtain ⟨hnu, hmv, hnd, hke, hdmg⟩ := ha
      -- `u` must belong to `C`, otherwise `I.dmg u (s.pos u) e = 0`.
      have huc : u ∈ C := by
        by_contra hunC
        have hrk : I.reach u (s.pos u) (killed I) = true :=
          I.reach_mono u (s.pos u) s.dead (killed I) hi.dead_sub (hi.pos_reach u)
        have hz := hC.no_noncombat_atk u hunC (s.pos u) e hke hrk
        omega
      have hen : enabled (nullOutside I C) (projSt I C s) (.atk u e) := by
        refine ⟨?_, ?_, hnd, hke, ?_⟩
        · simp [projSt, hnu]
        · intro hdu
          simp only [nullOutside, withDest, huc, ↓reduceIte] at hdu
          exact mem_inter.2 ⟨hmv hdu, huc⟩
        · simpa [nullOutside, withDest, projSt, huc] using hdmg
      have happ : apply (nullOutside I C) (projSt I C s) (.atk u e) = projSt I C (apply I s (.atk u e)) := by
        ext w
        · rfl
        · simp [apply, projSt, nullOutside, withDest, huc]
        · rfl
        · simp [apply, projSt, insert_inter_of_mem huc]
        · simp [apply, projSt, nullOutside, withDest, huc]
      rw [← happ] at ih'
      exact .step (.atk u e) huc hen ih'

/-- **Theorem 1 (Null-completion soundness & combat-only witness).**
Under `CombatSet I C`, if the full declaration `I` is realizable at all, then its null completion outside `C`
is realizable using **only** actions on units in `C`. -/
theorem null_completion_of_realizable {I : BoardInst U E H} {C : Finset U}
    (hC : CombatSet I C) (hr : Realizable I) :
    ReachOnlyIn (nullOutside I C) C (start (nullOutside I C)) := by
  rw [← projSt_start I C]
  exact proj_reach_step hC (inv_start I) hr

/-! ## Theorem 2: Post-combat non-combat moves need zero combat legality checks -/

/-- Move-only conditions for a non-combat destination assignment `dest'` on `U \ C` after Phase 1. -/
structure ValidNonCombat (I : BoardInst U E H) (C : Finset U) (dest' : U → H) : Prop where
  agree_C : ∀ u ∈ C, dest' u = I.dest u
  reach_NC : ∀ v, v ∉ C → I.reach v (dest' v) (killed I) = true
  disj_C : ∀ v, v ∉ C → ∀ u ∈ C, dest' v ≠ I.dest u
  inj_NC : ∀ v₁, v₁ ∉ C → ∀ v₂, v₂ ∉ C → dest' v₁ = dest' v₂ → v₁ = v₂

/-- Lift an `OnlyIn C` combat prefix from `nullOutside I C` into `withDest I dest'`:
since `dest'` agrees with `I.dest` on `C` and units outside `C` never act during the prefix,
every action in the prefix remains enabled and reaches a state where either the necromancer is dead
or all combat goals (`killed I` dead and all movers in `C` moved) hold while `U \ C` is untouched. -/
private theorem lift_combat_prefix {I : BoardInst U E H} {C : Finset U} {dest' : U → H}
    (hagree : ∀ u ∈ C, dest' u = I.dest u)
    {s : BoardSt U E H}
    (hpref : ReachOnlyIn (nullOutside I C) C s)
    (hunm : ∀ v, v ∉ C → v ∉ s.moved ∧ v ∉ s.used)
    (hcont : ∀ s', goal (nullOutside I C) s' → (∀ v, v ∉ C → v ∉ s'.moved ∧ v ∉ s'.used) →
      Reach (withDest I dest') s') :
    Reach (withDest I dest') s := by
  induction hpref with
  | @done s hg => exact hcont s hg hunm
  | @step s a hin ha _ ih =>
    have hen' : enabled (withDest I dest') s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin
        simpa [enabled, withDest, nullOutside, huC, hagree u huC] using ha
      | cycle S =>
        obtain ⟨hne, hS, hring, hinj⟩ := ha
        refine ⟨hne, ?_, ?_, ?_⟩
        · intro u hu
          have huC : u ∈ C := hin hu
          simpa [withDest, nullOutside, huC, hagree u huC] using hS u hu
        · intro u hu
          have huC : u ∈ C := hin hu
          obtain ⟨v, hv, heq⟩ := hring u hu
          exact ⟨v, hv, by simpa [withDest, nullOutside, huC, hagree u huC] using heq⟩
        · intro u hu v hv heq
          have huC : u ∈ C := hin hu
          have hvC : v ∈ C := hin hv
          apply hinj u hu v hv
          simpa [withDest, nullOutside, huC, hvC, hagree u huC, hagree v hvC] using heq
      | atk u e =>
        have huC : u ∈ C := hin
        simpa [enabled, withDest, nullOutside, huC, hagree u huC] using ha
    have happ : apply (withDest I dest') s a = apply (nullOutside I C) s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin
        ext w <;> simp [apply, withDest, nullOutside, huC, hagree u huC]
      | cycle S =>
        ext w
        · by_cases hws : w ∈ S
          · have hwC : w ∈ C := hin hws
            simp [apply, withDest, nullOutside, hws, hwC, hagree w hwC]
          · simp [apply, hws]
        · rfl
        · rfl
        · rfl
        · rfl
      | atk u e => rfl
    have hunm' : ∀ v, v ∉ C → v ∉ (apply (nullOutside I C) s a).moved ∧ v ∉ (apply (nullOutside I C) s a).used := by
      intro v hvnC
      obtain ⟨hnm, hnu⟩ := hunm v hvnC
      cases a with
      | move u =>
        have hvu : v ≠ u := fun h => hvnC (h ▸ hin)
        exact ⟨by simp [apply, hvu, hnm], hnu⟩
      | cycle S =>
        have hvs : v ∉ S := fun h => hvnC (hin h)
        exact ⟨by simp [apply, hnm, hvs], hnu⟩
      | atk u e =>
        have hvu : v ≠ u := fun h => hvnC (h ▸ hin)
        exact ⟨hnm, by simp [apply, hvu, hnu]⟩
    refine .step a hen' ?_
    rw [happ]
    exact ih hunm'

/-- Finish all remaining non-combat movers in `U \ C` after combat (`killed I` dead, all `C` at `I.dest`,
all remaining `U \ C` unused) using only single moves and simultaneous cycles. -/
private theorem finish_noncombat {I : BoardInst U E H} {C : Finset U} {dest' : U → H}
    (hV : ValidNonCombat I C dest')
    (s : BoardSt U E H)
    (hdead : ∀ e, I.kill e = true → e ∈ s.dead)
    (hC_pos : ∀ u ∈ C, s.pos u = I.dest u)
    (hC_mov : ∀ u ∈ C, dest' u ≠ I.orig u → u ∈ s.moved)
    (hNC_pos_m : ∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v)
    (hNC_pos_u : ∀ v, v ∉ C → v ∉ s.moved → s.pos v = I.orig v)
    (hNC_unused : ∀ v, v ∉ C → v ∉ s.used) :
    Reach (withDest I dest') s := by
  let S : Finset U := univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v
  -- Strong induction on the number of remaining non-combat movers `S.card`.
  suffices ∀ n (s : BoardSt U E H),
      (univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v).card = n →
      (∀ e, I.kill e = true → e ∈ s.dead) →
      (∀ u ∈ C, s.pos u = I.dest u) →
      (∀ u ∈ C, dest' u ≠ I.orig u → u ∈ s.moved) →
      (∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v) →
      (∀ v, v ∉ C → v ∉ s.moved → s.pos v = I.orig v) →
      (∀ v, v ∉ C → v ∉ s.used) →
      Reach (withDest I dest') s from
    this S.card s rfl hdead hC_pos hC_mov hNC_pos_m hNC_pos_u hNC_unused
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro s hcard hdead hC_pos hC_mov hNC_pos_m hNC_pos_u hNC_unused
    let S : Finset U := univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v
    have hdead_sub : killed I ⊆ s.dead := by
      intro e he
      simp only [killed, mem_filter, mem_univ, true_and] at he
      exact hdead e he
    by_cases hSempty : S = ∅
    · -- All non-combat movers have moved: goal reached!
      apply Reach.done
      refine Or.inr ⟨?_, hdead⟩
      intro u hdu
      by_cases huC : u ∈ C
      · exact hC_mov u huC hdu
      · by_contra hnm
        have : u ∈ S := by
          simp only [withDest] at hdu
          simp [S, huC, hnm, hdu]
        rw [hSempty] at this
        exact notMem_empty u this
    · have hSne : S.Nonempty := nonempty_iff_ne_empty.2 hSempty
      by_cases hfree : ∃ v ∈ S, ∀ w, s.pos w ≠ dest' v
      · -- Case 1: some `v ∈ S` has an unoccupied destination -> play `.move v`.
        obtain ⟨v, hvS, hvac⟩ := hfree
        have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
        have hrv : I.reach v (dest' v) s.dead = true :=
          I.reach_mono v (dest' v) (killed I) s.dead hdead_sub (hV.reach_NC v hv.1)
        have hen : enabled (withDest I dest') s (.move v) :=
          ⟨hv.2.2, hv.2.1, hNC_unused v hv.1, hrv, hvac⟩
        refine .step (.move v) hen ?_
        let s' := apply (withDest I dest') s (.move v)
        let S' : Finset U := univ.filter fun x => x ∉ C ∧ x ∉ s'.moved ∧ dest' x ≠ I.orig x
        have hS'_eq : S' = S.erase v := by
          ext x
          simp only [S', S, s', apply, mem_filter, mem_univ, true_and, mem_erase, mem_insert, not_or]
          tauto
        have hlt : S'.card < n := by
          rw [hS'_eq, card_erase_of_mem hvS, ← hcard]
          exact Nat.sub_lt (card_pos.2 hSne) Nat.one_pos
        refine ih S'.card hlt s' rfl hdead ?_ ?_ ?_ ?_ ?_
        · intro u huC
          have huv : u ≠ v := fun h => hv.1 (h ▸ huC)
          simp [s', apply, Function.update_of_ne huv, hC_pos u huC]
        · intro u huC hdu
          exact mem_insert_of_mem (hC_mov u huC hdu)
        · intro x hxC hxm
          simp only [s', apply, mem_insert] at hxm ⊢
          rcases hxm with rfl | hxm
          · simp [withDest]
          · by_cases hxv : x = v
            · subst hxv; simp [withDest]
            · simp [Function.update_of_ne hxv, hNC_pos_m x hxC hxm]
        · intro x hxC hxm
          simp only [s', apply, mem_insert, not_or] at hxm ⊢
          simp [Function.update_of_ne hxm.1, hNC_pos_u x hxC hxm.2]
        · intro x hxC; exact hNC_unused x hxC
      · -- Case 2: every `v ∈ S` has `dest' v` occupied by some `w` — prove `w ∈ S` and play `.cycle S`!
        push Not at hfree
        have hring : ∀ v ∈ S, ∃ w ∈ S, dest' v = I.orig w := by
          intro v hvS
          have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
          obtain ⟨w, hposw⟩ := hfree v hvS
          have hwC : w ∉ C := by
            intro hwC
            rw [hC_pos w hwC] at hposw
            exact hV.disj_C v hv.1 w hwC hposw.symm
          have hwnm : w ∉ s.moved := by
            intro hwm
            rw [hNC_pos_m w hwC hwm] at hposw
            have heq : w = v := hV.inj_NC w hwC v hv.1 hposw
            exact hv.2.1 (heq ▸ hwm)
          have hposw' : I.orig w = dest' v := by rw [← hNC_pos_u w hwC hwnm]; exact hposw
          have hdw : dest' w ≠ I.orig w := by
            intro hstay
            have heq : w = v := hV.inj_NC w hwC v hv.1 (hstay.trans hposw')
            exact hv.2.2 (heq ▸ hstay)
          exact ⟨w, by simp [S, hwC, hwnm, hdw], hposw'.symm⟩
        have hen : enabled (withDest I dest') s (.cycle S) := by
          refine ⟨hSne, ?_, hring, ?_⟩
          · intro v hvS
            have hv : v ∉ C ∧ v ∉ s.moved ∧ dest' v ≠ I.orig v := by simpa [S] using hvS
            exact ⟨hv.2.2, hv.2.1, hNC_unused v hv.1,
              I.reach_mono v (dest' v) (killed I) s.dead hdead_sub (hV.reach_NC v hv.1)⟩
          · intro v₁ hv₁ v₂ hv₂ heq
            have hv₁C : v₁ ∉ C := (mem_filter.1 hv₁).2.1
            have hv₂C : v₂ ∉ C := (mem_filter.1 hv₂).2.1
            exact hV.inj_NC v₁ hv₁C v₂ hv₂C heq
        refine .step (.cycle S) hen ?_
        -- After `.cycle S`, every unit in `S` has moved -> goal reached immediately!
        apply Reach.done
        refine Or.inr ⟨?_, hdead⟩
        intro u hdu
        simp only [apply, mem_union]
        by_cases huC : u ∈ C
        · exact Or.inl (hC_mov u huC hdu)
        · by_cases hum : u ∈ s.moved
          · exact Or.inl hum
          · simp only [withDest] at hdu
            exact Or.inr (by simp [S, huC, hum, hdu])

/-- **Theorem 2 (Post-combat extension with zero combat legality checks).**
Once the combat-relevant part `(R, dest|_C)` has a legal null-completion (equivalently any legal completion,
by Theorem 1), **every** non-combat move assignment `dest'` satisfying only `ValidNonCombat I C dest'`
(per-unit reachability on the post-`R`-dead board, pairwise distinct, disjoint from `{I.dest u | u ∈ C}`)
is guaranteed realizable. -/
theorem extend_noncombat_realizable {I : BoardInst U E H} {C : Finset U} {dest' : U → H}
    (hC : CombatSet I C)
    (hnull : Realizable (nullOutside I C))
    (hV : ValidNonCombat I C dest') :
    Realizable (withDest I dest') := by
  -- First obtain a combat-only witness for `nullOutside I C` using Theorem 1.
  have hCnull : CombatSet (nullOutside I C) C := by
    refine ⟨?_, ?_⟩
    · intro v hv h e hke hr
      exact hC.no_noncombat_atk v hv h e hke hr
    · intro u hu v hv
      simpa [nullOutside, withDest, hu] using hC.no_combat_onto_noncombat u hu v hv
  have honly : ReachOnlyIn (nullOutside I C) C (start (nullOutside I C)) := by
    have h0 := null_completion_of_realizable hCnull hnull
    have hsame : nullOutside (nullOutside I C) C = nullOutside I C := by
      unfold nullOutside withDest
      congr 1
      funext u
      by_cases hu : u ∈ C <;> simp [hu]
    simpa [hsame] using h0
  -- Note `start (withDest I dest') = start (nullOutside I C)`.
  have hstart : start (withDest I dest') = start (nullOutside I C) := rfl
  rw [Realizable, hstart]
  -- Track `Inv (nullOutside I C)` along the combat-only prefix.
  suffices ∀ s,
      Inv (nullOutside I C) s →
      ReachOnlyIn (nullOutside I C) C s →
      (∀ v, v ∉ C → v ∉ s.moved ∧ v ∉ s.used) →
      Reach (withDest I dest') s from
    this (start (nullOutside I C)) (inv_start _) honly (fun _ _ => ⟨by simp [start], by simp [start]⟩)
  intro s hi hpref hunm
  induction hpref with
  | @done s hg =>
    rcases hg with ⟨e, hed, hne⟩ | ⟨hm, hk⟩
    · exact .done (Or.inl ⟨e, hed, hne⟩)
    · refine finish_noncombat hV s hk ?_ ?_ ?_ ?_ ?_
      · intro u huC
        by_cases hdu : I.dest u = I.orig u
        · by_cases hum : u ∈ s.moved
          · simpa [nullOutside, withDest, huC] using hi.pos_moved u hum
          · rw [hi.pos_unmoved u hum]; exact hdu.symm
        · have hum : u ∈ s.moved := hm u (by simpa [nullOutside, withDest, huC] using hdu)
          simpa [nullOutside, withDest, huC] using hi.pos_moved u hum
      · intro u huC hdu
        rw [hV.agree_C u huC] at hdu
        exact hm u (by simpa [nullOutside, withDest, huC] using hdu)
      · intro v hvC hvm
        exact absurd hvm (hunm v hvC).1
      · intro v hvC hvm
        exact hi.pos_unmoved v hvm
      · intro v hvC
        exact (hunm v hvC).2
  | @step s a hin ha hnext ih =>
    have hi' := inv_apply hi ha
    have hen' : enabled (withDest I dest') s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin
        simpa [enabled, withDest, nullOutside, huC, hV.agree_C u huC] using ha
      | cycle S =>
        obtain ⟨hne, hS, hring, hinj⟩ := ha
        refine ⟨hne, ?_, ?_, ?_⟩
        · intro u hu
          have huC : u ∈ C := hin hu
          simpa [withDest, nullOutside, huC, hV.agree_C u huC] using hS u hu
        · intro u hu
          have huC : u ∈ C := hin hu
          obtain ⟨v, hv, heq⟩ := hring u hu
          exact ⟨v, hv, by simpa [withDest, nullOutside, huC, hV.agree_C u huC] using heq⟩
        · intro u hu v hv heq
          have huC : u ∈ C := hin hu
          have hvC : v ∈ C := hin hv
          apply hinj u hu v hv
          simpa [withDest, nullOutside, huC, hvC, hV.agree_C u huC, hV.agree_C v hvC] using heq
      | atk u e =>
        have huC : u ∈ C := hin
        simpa [enabled, withDest, nullOutside, huC, hV.agree_C u huC] using ha
    have happ : apply (withDest I dest') s a = apply (nullOutside I C) s a := by
      cases a with
      | move u =>
        have huC : u ∈ C := hin
        ext w <;> simp [apply, withDest, nullOutside, huC, hV.agree_C u huC]
      | cycle S =>
        ext w
        · by_cases hws : w ∈ S
          · have hwC : w ∈ C := hin hws
            simp [apply, withDest, nullOutside, hws, hwC, hV.agree_C w hwC]
          · simp [apply, hws]
        · rfl
        · rfl
        · rfl
        · rfl
      | atk u e => rfl
    have hunm' : ∀ v, v ∉ C → v ∉ (apply (nullOutside I C) s a).moved ∧ v ∉ (apply (nullOutside I C) s a).used := by
      intro v hvnC
      obtain ⟨hnm, hnu⟩ := hunm v hvnC
      cases a with
      | move u =>
        have hvu : v ≠ u := fun h => hvnC (h ▸ hin)
        exact ⟨by simp [apply, hvu, hnm], hnu⟩
      | cycle S =>
        have hvs : v ∉ S := fun h => hvnC (hin h)
        exact ⟨by simp [apply, hnm, hvs], hnu⟩
      | atk u e =>
        have hvu : v ≠ u := fun h => hvnC (h ▸ hin)
        exact ⟨hnm, by simp [apply, hvu, hnu]⟩
    refine .step a hen' ?_
    rw [happ]
    exact ih hi' hunm'

/-- **Corollary (Partial Phase 2 null-turn legality).**
During Phase 2 (`NonCombatMoves`), if the committed non-combat units `M ⊆ U \ C` have valid destinations
that do not land on `orig w` of any uncommitted non-combat unit `w ∈ (U \ C) \ M`, then extending all
uncommitted units with the null move (`orig w`) is immediately realizable — zero legality checks needed. -/
theorem partial_noncombat_null_safe {I : BoardInst U E H} {C M : Finset U} {destM : U → H}
    (hC : CombatSet I C)
    (hnull : Realizable (nullOutside I C))
    (_hMC : Disjoint M C)
    (hreachM : ∀ v ∈ M, I.reach v (destM v) (killed I) = true)
    (hdisjC : ∀ v ∈ M, ∀ u ∈ C, destM v ≠ I.dest u)
    (hinjM : ∀ v₁ ∈ M, ∀ v₂ ∈ M, destM v₁ = destM v₂ → v₁ = v₂)
    (hno_uncomm : ∀ v ∈ M, ∀ w, w ∉ C → w ∉ M → destM v ≠ I.orig w) :
    Realizable (withDest I (fun u => if u ∈ C then I.dest u else if u ∈ M then destM u else I.orig u)) := by
  apply extend_noncombat_realizable hC hnull
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro u huC; simp [huC]
  · intro v hvC
    simp only [hvC, ↓reduceIte]
    by_cases hvM : v ∈ M
    · simp [hvM, hreachM v hvM]
    · simp [hvM, I.reach_orig]
  · intro v hvC u huC
    simp only [hvC, ↓reduceIte]
    by_cases hvM : v ∈ M
    · simp [hvM, hdisjC v hvM u huC]
    · simp only [hvM, ↓reduceIte]
      exact (hC.no_combat_onto_noncombat u huC v hvC).symm
  · intro v₁ hv₁C v₂ hv₂C heq
    simp only [hv₁C, hv₂C, ↓reduceIte] at heq
    by_cases h1 : v₁ ∈ M <;> by_cases h2 : v₂ ∈ M
    · simp only [h1, h2, ↓reduceIte] at heq
      exact hinjM v₁ h1 v₂ h2 heq
    · simp only [h1, h2, ↓reduceIte] at heq
      exact absurd heq (hno_uncomm v₁ h1 v₂ hv₂C h2)
    · simp only [h1, h2, ↓reduceIte] at heq
      exact absurd heq.symm (hno_uncomm v₂ h2 v₁ hv₁C h1)
    · simp only [h1, h2, ↓reduceIte] at heq
      exact I.orig_inj heq

/-! ## Generalized Combat Split for `range >= 2` + `MOVE_EXILE` + Multi-Attackers (`#1377` Root Cause #1)

When `allow_exile = true` and `max_range >= 2`, the original `move_dest_opt`-only dynamic displacement closure
fails: a ranged unit `u ∈ C₀` (`dest u = none`, i.e. `MOVE_EXILE`) can require a non-combat friend `v ∉ C₀`
(e.g. a `range = 1` or `lumbering` unit sitting on a range-2 attack hex `h ∈ atk_hexes(u)`) to vacate `h`
before `u` moves to `h`, attacks, and exiles. Because `dest u = none` has no board destination, the old closure
never promoted `v` into `C`, allowing Phase 2b to overwrite `v` to stay at `orig v = h` and corrupting a
realizable turn into an UNSAT declaration.

The exact generalized closure promotes, for every decided `u ∈ C`:
* if `dest u = some d`: any friend `v` with `orig v = d` (as before);
* if `dest u = none` (`MOVE_EXILE`): any friend `v` with `orig v ∈ atkHexes I u` (`atk_from(u) ∩ zone(u)`).
  Note that for `u ∉ C₀`, `atkHexes I u = ∅`, so promoted non-attackers incur zero extra promotions.

Below we prove:
1. `dynCombatClosureE_is_combatSet`: the generalized dynamic closure satisfies `CombatSetE`.
2. `null_completion_of_realizable_exile`: under `CombatSetE`, every realizable declaration remains realizable
   under null completion outside `C`, using **only** actions on `C` (and if an exiled `u ∈ C` moved to a
   non-attack hex, it is replaced by an in-place `.exile u`).
3. `extend_noncombat_realizable_exile` & `partial_noncombat_null_safe_exile`: once the combat core on `C` is
   realizable, non-combat moves (including non-combat exiles!) can be deferred after combat with zero combat
   legality checks, and any witness with non-combat stays is valid iff the combat core is realizable.
4. `range2_exile_old_closure_unsound`: exact minimal counterexample (`Lich rng=2 + Zombie lumb rng=1 + Enemy`)
   proving the old `move_dest_opt`-only closure is unsound while the generalized `atkHexes` closure is sound.
-/

section ExileCombatSplit

/-- Complete attack-phase declaration generalized with `MOVE_EXILE` (`dest u = none`), arbitrary `range >= 2`
(encoded in `dmg u h e`), and multi-attackers (`initCap u`). -/
structure ExileBoardInst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  orig_inj : Function.Injective orig
  /-- `some d`: non-exiled final hex (`d = orig u` stays); `none`: declared `MOVE_EXILE`. -/
  dest : U → Option H
  allowExile : Bool
  isNecro : U → Bool
  eh : E → H
  orig_ne_eh : ∀ u e, orig u ≠ eh e
  reach : U → H → Finset E → Bool
  reach_orig : ∀ u D, reach u (orig u) D = true
  reach_mono : ∀ u h D D', D ⊆ D' → reach u h D = true → reach u h D' = true
  reach_ne_living : ∀ u h D e, reach u h D = true → e ∉ D → h ≠ eh e
  /-- Per-hit damage `u` deals `e` attacking from hex `h` (0 if out of range / lumbering / wrong fate). -/
  dmg : U → H → E → ℕ
  /-- Initial attack capacity (`1` for single-shot, `dmg` for flurry, `k` for `Unsummon(k)`). -/
  initCap : U → ℕ := fun _ => 1
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  kill : E → Bool
  necro : E → Bool

/-- The set of enemies declared to be removed. -/
def killedE (I : ExileBoardInst U E H) : Finset E :=
  univ.filter fun e => I.kill e = true

/-- Attack hexes of `u`: `atk_from(u) ∩ zone(u)`, i.e. hexes `h` reachable by `u` once `killedE I` are gone
from which `u` can deal positive damage to at least one removed enemy. Empty whenever `u ∉ combatSeedE I`. -/
def atkHexes (I : ExileBoardInst U E H) (u : U) : Finset H :=
  univ.filter fun h =>
    I.reach u h (killedE I) = true ∧ ∃ e ∈ killedE I, 0 < I.dmg u h e

/-- Seed `C₀`: units with nonempty `atkHexes`. -/
def combatSeedE (I : ExileBoardInst U E H) : Finset U :=
  univ.filter fun u => (atkHexes I u).Nonempty

theorem atkHexes_eq_empty_of_not_mem_seed (I : ExileBoardInst U E H) {u : U}
    (hu : u ∉ combatSeedE I) : atkHexes I u = ∅ := by
  by_contra hne
  exact hu (by simp [combatSeedE, nonempty_iff_ne_empty.2 hne])

/-- Concrete state of the generalized attack phase (`pos u = none` means exiled). -/
@[ext]
structure ExileBoardSt (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  remCap : U → ℕ
  acc : E → ℕ

/-- Generalized attack-phase actions: single move, simultaneous non-exiled cycle, attack, or exile. -/
inductive ExileAct (U E H : Type)
  | move (u : U) (h : H)
  | cycle (S : Finset U)
  | atk (u : U) (e : E)
  | exile (u : U)

/-- Whether an action is enabled in concrete state `s`. -/
def enabledE (I : ExileBoardInst U E H) (s : ExileBoardSt U E H) : ExileAct U E H → Prop
  | .move u h =>
      (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      u ∉ s.moved ∧ u ∉ s.attacked ∧
      I.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      (∀ d, I.dest u = some d → h = d)
  | .cycle S =>
      S.Nonempty ∧
      (∀ u ∈ S, ∃ d, I.dest u = some d ∧ d ≠ I.orig u ∧
        u ∉ s.moved ∧ u ∉ s.attacked ∧ I.reach u d s.dead = true) ∧
      (∀ u ∈ S, ∀ d, I.dest u = some d → ∃ v ∈ S, d = I.orig v) ∧
      (∀ u ∈ S, ∀ v ∈ S, I.dest u = I.dest v → u = v)
  | .atk u e =>
      ∃ h, s.pos u = some h ∧ 0 < s.remCap u ∧
        (∀ d, I.dest u = some d → d ≠ I.orig u → u ∈ s.moved) ∧
        e ∉ s.dead ∧ I.kill e = true ∧ 0 < I.dmg u h e
  | .exile u =>
      I.allowExile = true ∧ I.isNecro u = false ∧ I.dest u = none ∧ (s.pos u).isSome

/-- State after applying a generalized action. -/
noncomputable def applyE (I : ExileBoardInst U E H) (s : ExileBoardSt U E H) :
    ExileAct U E H → ExileBoardSt U E H
  | .move u h =>
      { s with
        pos := Function.update s.pos u (some h)
        moved := insert u s.moved }
  | .cycle S =>
      { s with
        pos := fun u => if u ∈ S then I.dest u else s.pos u
        moved := s.moved ∪ S }
  | .atk u e =>
      let d := match s.pos u with | some h => I.dmg u h e | none => 0
      let a := s.acc e + d
      { s with
        attacked := insert u s.attacked
        remCap := Function.update s.remCap u (s.remCap u - 1)
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u =>
      { s with pos := Function.update s.pos u none }

/-- Goal of a complete declaration with `MOVE_EXILE`. -/
def goalE (I : ExileBoardInst U E H) (s : ExileBoardSt U E H) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, s.pos u = I.dest u) ∧ (∀ e, I.kill e = true → e ∈ s.dead))

/-- Initial state of the generalized attack phase. -/
def startE (I : ExileBoardInst U E H) : ExileBoardSt U E H :=
  ⟨fun u => some (I.orig u), ∅, ∅, ∅, I.initCap, fun _ => 0⟩

/-- Reachability of `goalE`. -/
inductive ReachE (I : ExileBoardInst U E H) : ExileBoardSt U E H → Prop
  | done {s} : goalE I s → ReachE I s
  | step {s} (a : ExileAct U E H) : enabledE I s a → ReachE I (applyE I s a) → ReachE I s

/-- Whether an action touches only units inside `C`. -/
def actInE (C : Finset U) : ExileAct U E H → Prop
  | .move u _ => u ∈ C
  | .cycle S => S ⊆ C
  | .atk u _ => u ∈ C
  | .exile u => u ∈ C

/-- Reachability using only actions on units inside `C`. -/
inductive ReachOnlyInE (I : ExileBoardInst U E H) (C : Finset U) : ExileBoardSt U E H → Prop
  | done {s} : goalE I s → ReachOnlyInE I C s
  | step {s} (a : ExileAct U E H) :
      actInE C a → enabledE I s a → ReachOnlyInE I C (applyE I s a) → ReachOnlyInE I C s

theorem ReachOnlyInE.toReachE {I : ExileBoardInst U E H} {C : Finset U} {s : ExileBoardSt U E H}
    (h : ReachOnlyInE I C s) : ReachE I s := by
  induction h with
  | done hg => exact .done hg
  | step a _ ha _ ih => exact .step a ha ih

def RealizableE (I : ExileBoardInst U E H) : Prop := ReachE I (startE I)

def withDestE (I : ExileBoardInst U E H) (dest' : U → Option H) : ExileBoardInst U E H :=
  { I with dest := dest' }

/-- Null completion outside `C`: keep `I.dest` on `C`, stay put (`some (I.orig v)`) on `U \ C`. -/
noncomputable def nullOutsideE (I : ExileBoardInst U E H) (C : Finset U) : ExileBoardInst U E H :=
  withDestE I (fun u => if u ∈ C then I.dest u else some (I.orig u))

/-! ### Generalized `CombatSetE` and Dynamic Displacement Closure -/

/-- Exact sufficient characterization of a combat-relevant unit set `C` with `MOVE_EXILE` and `range >= 2`:
1. `no_noncombat_atk`: no unit outside `C` can damage any removed target from any `killedE I`-reachable hex.
2. `no_combat_dest_onto_noncombat`: no non-exiled unit `u ∈ C` ends on `orig v` for `v ∉ C`.
3. `no_combat_exile_atk_onto_noncombat`: no exiled unit `u ∈ C` has an attack hex `h ∈ atkHexes I u` equal to
   `orig v` for `v ∉ C`.
4. `exile_legal`: every `u ∈ C` declared `MOVE_EXILE` is legally exilable (`allowExile = true ∧ !isNecro u`). -/
structure CombatSetE (I : ExileBoardInst U E H) (C : Finset U) : Prop where
  no_noncombat_atk :
    ∀ v, v ∉ C → ∀ h e, I.kill e = true → I.reach v h (killedE I) = true → I.dmg v h e = 0
  no_combat_dest_onto_noncombat :
    ∀ u ∈ C, ∀ d, I.dest u = some d → ∀ v, v ∉ C → d ≠ I.orig v
  no_combat_exile_atk_onto_noncombat :
    ∀ u ∈ C, I.dest u = none → ∀ h ∈ atkHexes I u, ∀ v, v ∉ C → h ≠ I.orig v
  exile_legal :
    ∀ u ∈ C, I.dest u = none → I.allowExile = true ∧ I.isNecro u = false

/-- One step of the generalized dynamic displacement closure (`#1377` Root Cause #1 fix):
* if `u ∈ C` has `I.dest u = some d`, promote any `v` with `I.orig v = d`;
* if `u ∈ C` has `I.dest u = none` (`MOVE_EXILE`), promote any `v` with `I.orig v ∈ atkHexes I u`. -/
def dynCloseStepE (I : ExileBoardInst U E H) (C : Finset U) : Finset U :=
  C ∪ univ.filter fun v =>
    ∃ u ∈ C, I.dest u = some (I.orig v) ∨ (I.dest u = none ∧ I.orig v ∈ atkHexes I u)

def dynCloseIterE (I : ExileBoardInst U E H) : ℕ → Finset U
  | 0 => combatSeedE I
  | k + 1 => dynCloseStepE I (dynCloseIterE I k)

/-- Generalized dynamic displacement closure (reaches its fixed point in at most `|U|` iterations). -/
def dynCombatClosureE (I : ExileBoardInst U E H) : Finset U :=
  dynCloseIterE I (Fintype.card U)

private theorem dynCloseIterE_mono (I : ExileBoardInst U E H) {j k : ℕ} (h : j ≤ k) :
    dynCloseIterE I j ⊆ dynCloseIterE I k := by
  induction h with
  | refl => exact Subset.rfl
  | step _ ih => exact ih.trans subset_union_left

private theorem dynCloseIterE_card_ge (I : ExileBoardInst U E H) (m : ℕ)
    (h : ∀ k < m, dynCloseIterE I (k + 1) ≠ dynCloseIterE I k) :
    m ≤ (dynCloseIterE I m).card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hss : dynCloseIterE I m ⊂ dynCloseIterE I (m + 1) :=
      ssubset_of_subset_of_ne subset_union_left (fun he => h m (Nat.lt_succ_self m) he.symm)
    have := card_lt_card hss
    omega

private theorem dynCloseIterE_fixed (I : ExileBoardInst U E H) :
    dynCloseStepE I (dynCombatClosureE I) = dynCombatClosureE I := by
  by_contra hne
  have hdiff : ∀ k < Fintype.card U + 1, dynCloseIterE I (k + 1) ≠ dynCloseIterE I k := by
    intro k hk heq
    have hstab : ∀ j, k ≤ j → dynCloseIterE I j = dynCloseIterE I k := by
      intro j hj
      induction hj with
      | refl => rfl
      | step _ ih => show dynCloseStepE I (dynCloseIterE I _) = _; rw [ih]; exact heq
    have h1 := hstab (Fintype.card U + 1) (by omega)
    have h2 := hstab (Fintype.card U) (by omega)
    exact hne (by show dynCloseIterE I (Fintype.card U + 1) = dynCloseIterE I (Fintype.card U); rw [h1, h2])
  have h1 := dynCloseIterE_card_ge I (Fintype.card U + 1) hdiff
  have h2 := card_le_univ (dynCloseIterE I (Fintype.card U + 1))
  omega

/-- The generalized `atkHexes` displacement closure ALWAYS satisfies `CombatSetE` whenever declared exiles
are legal (`allowExile = true ∧ !isNecro u`). -/
theorem dynCombatClosureE_is_combatSet (I : ExileBoardInst U E H)
    (hex : ∀ u ∈ dynCombatClosureE I, I.dest u = none → I.allowExile = true ∧ I.isNecro u = false) :
    CombatSetE I (dynCombatClosureE I) where
  no_noncombat_atk := by
    intro v hv h e hke hr
    by_contra hpos
    have hgt : 0 < I.dmg v h e := Nat.pos_of_ne_zero hpos
    have hseed : v ∈ combatSeedE I := by
      simp only [combatSeedE, mem_filter, mem_univ, true_and]
      refine ⟨h, ?_⟩
      simp only [atkHexes, killedE, mem_filter, mem_univ, true_and]
      exact ⟨hr, e, hke, hgt⟩
    exact hv (dynCloseIterE_mono I (Nat.zero_le _) hseed)
  no_combat_dest_onto_noncombat := by
    intro u hu d hd v hv heq
    have hmem : v ∈ dynCloseStepE I (dynCombatClosureE I) := by
      apply mem_union_right
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨u, hu, Or.inl (heq ▸ hd)⟩
    rw [dynCloseIterE_fixed] at hmem
    exact hv hmem
  no_combat_exile_atk_onto_noncombat := by
    intro u hu hd h hh v hv heq
    have hmem : v ∈ dynCloseStepE I (dynCombatClosureE I) := by
      apply mem_union_right
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨u, hu, Or.inr ⟨hd, heq ▸ hh⟩⟩
    rw [dynCloseIterE_fixed] at hmem
    exact hv hmem
  exile_legal := hex

/-! ### State invariants and projection relation for `ExileBoardInst` -/

structure InvE (I : ExileBoardInst U E H) (s : ExileBoardSt U E H) : Prop where
  dead_sub : s.dead ⊆ killedE I
  pos_moved_some : ∀ u d, I.dest u = some d → u ∈ s.moved → s.pos u = some d
  pos_unmoved : ∀ u, u ∉ s.moved → s.pos u = some (I.orig u) ∨ (I.dest u = none ∧ s.pos u = none)
  pos_exiled_only_none : ∀ u, s.pos u = none → I.dest u = none
  pos_reach : ∀ u h, s.pos u = some h → I.reach u h s.dead = true

private theorem invE_start (I : ExileBoardInst U E H) : InvE I (startE I) where
  dead_sub := empty_subset _
  pos_moved_some := by intro u d _ hm; simp [startE] at hm
  pos_unmoved := by intro u _; exact Or.inl rfl
  pos_exiled_only_none := by intro u hp; simp [startE] at hp
  pos_reach := by
    intro u h hp
    simp only [startE, Option.some.injEq] at hp
    rw [← hp]
    exact I.reach_orig u ∅

private theorem invE_apply {I : ExileBoardInst U E H} {s : ExileBoardSt U E H} {a : ExileAct U E H}
    (hi : InvE I s) (ha : enabledE I s a) : InvE I (applyE I s a) := by
  cases a with
  | move u h =>
    obtain ⟨_, _, _, hru, _, hdest⟩ := ha
    refine ⟨hi.dead_sub, ?_, ?_, ?_, ?_⟩
    · intro w d hwd hwm
      simp only [applyE, mem_insert] at hwm ⊢
      rcases hwm with rfl | hwm
      · simp [hdest d hwd]
      · by_cases hwu : w = u
        · subst hwu; simp [hdest d hwd]
        · simp [Function.update_of_ne hwu, hi.pos_moved_some w d hwd hwm]
    · intro w hwm
      simp only [applyE, mem_insert, not_or] at hwm ⊢
      simpa [Function.update_of_ne hwm.1] using hi.pos_unmoved w hwm.2
    · intro w hp
      simp only [applyE] at hp
      by_cases hwu : w = u
      · subst hwu; simp at hp
      · rw [Function.update_of_ne hwu] at hp
        exact hi.pos_exiled_only_none w hp
    · intro w hw hp
      simp only [applyE] at hp
      by_cases hwu : w = u
      · subst hwu
        simp only [Function.update_self, Option.some.injEq] at hp
        exact hp ▸ hru
      · rw [Function.update_of_ne hwu] at hp
        exact hi.pos_reach w hw hp
  | cycle S =>
    obtain ⟨_, hS, _, _⟩ := ha
    refine ⟨hi.dead_sub, ?_, ?_, ?_, ?_⟩
    · intro w d hwd hwm
      simp only [applyE, mem_union] at hwm ⊢
      by_cases hws : w ∈ S
      · simp [hws, hwd]
      · simp [hws, hi.pos_moved_some w d hwd (hwm.resolve_right hws)]
    · intro w hwm
      simp only [applyE, mem_union, not_or] at hwm ⊢
      simpa [hwm.2] using hi.pos_unmoved w hwm.1
    · intro w hp
      simp only [applyE] at hp
      by_cases hws : w ∈ S
      · simp only [hws, ↓reduceIte] at hp
        exact hp
      · simp only [hws, ↓reduceIte] at hp
        exact hi.pos_exiled_only_none w hp
    · intro w hw hp
      simp only [applyE] at hp
      by_cases hws : w ∈ S
      · simp only [hws, ↓reduceIte] at hp
        obtain ⟨d, hd, _, _, _, hru⟩ := hS w hws
        rw [hd] at hp
        cases hp
        exact hru
      · simp only [hws, ↓reduceIte] at hp
        exact hi.pos_reach w hw hp
  | atk u e =>
    obtain ⟨_, _, _, _, _, hke, _⟩ := ha
    refine ⟨?_, hi.pos_moved_some, hi.pos_unmoved, hi.pos_exiled_only_none, ?_⟩
    · simp only [applyE]
      split_ifs
      · exact insert_subset (by simp [killedE, hke]) hi.dead_sub
      · exact hi.dead_sub
    · intro w hw hp
      simp only [applyE] at hp ⊢
      split_ifs
      · exact I.reach_mono w hw s.dead (insert e s.dead) (subset_insert _ _) (hi.pos_reach w hw hp)
      · exact hi.pos_reach w hw hp
  | exile u =>
    obtain ⟨_, _, hdu, _⟩ := ha
    refine ⟨hi.dead_sub, ?_, ?_, ?_, ?_⟩
    · intro w d hwd hwm
      have hwu : w ≠ u := by rintro rfl; simp [hdu] at hwd
      simp [applyE, Function.update_of_ne hwu, hi.pos_moved_some w d hwd hwm]
    · intro w hwm
      by_cases hwu : w = u
      · subst hwu; right; exact ⟨hdu, by simp [applyE]⟩
      · simpa [applyE, Function.update_of_ne hwu] using hi.pos_unmoved w hwm
    · intro w hp
      by_cases hwu : w = u
      · subst hwu; exact hdu
      · simp only [applyE, Function.update_of_ne hwu] at hp
        exact hi.pos_exiled_only_none w hp
    · intro w hw hp
      by_cases hwu : w = u
      · subst hwu; simp [applyE] at hp
      · simp only [applyE, Function.update_of_ne hwu] at hp
        exact hi.pos_reach w hw hp

/-- Simulation relation between a full-turn state `s` and a combat-only projected state `s'`:
units outside `C` are frozen at `orig`; units in `C` match `s` except that an exiled `u ∈ C` that moved onto
a non-attack hex `h ∉ atkHexes I u` is already exiled (`s'.pos u = none`). -/
structure ProjRelE (I : ExileBoardInst U E H) (C : Finset U)
    (s s' : ExileBoardSt U E H) : Prop where
  nc_frozen : ∀ v, v ∉ C → s'.pos v = some (I.orig v) ∧ v ∉ s'.moved ∧ v ∉ s'.attacked
  c_pos : ∀ u ∈ C,
    s'.pos u = s.pos u ∨
      (I.dest u = none ∧ s'.pos u = none ∧
        (s.pos u = none ∨ (u ∈ s.moved ∧ ∀ h, s.pos u = some h → h ∉ atkHexes I u)))
  dead_eq : s'.dead = s.dead
  acc_eq : s'.acc = s.acc
  moved_eq_some : ∀ u ∈ C, I.dest u ≠ none → (u ∈ s'.moved ↔ u ∈ s.moved)
  moved_eq_live : ∀ u ∈ C, (s'.pos u).isSome → (u ∈ s'.moved ↔ u ∈ s.moved)
  atk_eq_live : ∀ u ∈ C, (s'.pos u).isSome → (u ∈ s'.attacked ↔ u ∈ s.attacked) ∧ s'.remCap u = s.remCap u

private theorem projRelE_start (I : ExileBoardInst U E H) (C : Finset U) :
    ProjRelE I C (startE I) (startE (nullOutsideE I C)) where
  nc_frozen := fun v _ => ⟨rfl, by simp [startE], by simp [startE]⟩
  c_pos := fun _ _ => Or.inl rfl
  dead_eq := rfl
  acc_eq := rfl
  moved_eq_some := fun _ _ _ => Iff.rfl
  moved_eq_live := fun _ _ _ => Iff.rfl
  atk_eq_live := fun _ _ _ => ⟨Iff.rfl, rfl⟩

private theorem projRelE_pos_ne {I : ExileBoardInst U E H} {C : Finset U}
    {s s' : ExileBoardSt U E H} (hR : ProjRelE I C s s')
    {h : H} (hs : ∀ w, s.pos w ≠ some h) (hnc : ∀ v, v ∉ C → h ≠ I.orig v) :
    ∀ w, s'.pos w ≠ some h := by
  intro w
  by_cases hwc : w ∈ C
  · rcases hR.c_pos w hwc with heq | ⟨_, hnone, _⟩
    · rw [heq]; exact hs w
    · rw [hnone]; simp
  · rw [(hR.nc_frozen w hwc).1]
    intro heq
    exact hnc w hwc (Option.some.inj heq).symm

private theorem projRelE_goal {I : ExileBoardInst U E H} {C : Finset U}
    {s s' : ExileBoardSt U E H} (hR : ProjRelE I C s s') (hg : goalE I s) :
    goalE (nullOutsideE I C) s' := by
  rcases hg with ⟨e, hed, hne⟩ | ⟨hpos, hk⟩
  · exact Or.inl ⟨e, hR.dead_eq.symm ▸ hed, hne⟩
  · refine Or.inr ⟨?_, fun e hke => hR.dead_eq.symm ▸ hk e hke⟩
    intro u
    by_cases huc : u ∈ C
    · simp only [nullOutsideE, withDestE, huc, ↓reduceIte]
      rcases hR.c_pos u huc with heq | ⟨hd, hnone, _⟩
      · rw [heq, hpos u]
      · rw [hnone, hd]
    · simp only [nullOutsideE, withDestE, huc, ↓reduceIte]
      exact (hR.nc_frozen u huc).1

private theorem proj_reachE_step {I : ExileBoardInst U E H} {C : Finset U} (hC : CombatSetE I C)
    {s s' : ExileBoardSt U E H} (hi : InvE I s) (hR : ProjRelE I C s s') (hr : ReachE I s) :
    ReachOnlyInE (nullOutsideE I C) C s' := by
  induction hr generalizing s' with
  | done hg => exact .done (projRelE_goal hR hg)
  | @step s a ha _ ih =>
    have hi' := invE_apply hi ha
    cases a with
    | move u h =>
      obtain ⟨⟨c, hposu, hne⟩, hnm, hna, hru, hfree, hdest⟩ := ha
      by_cases huc : u ∈ C
      · -- Since `u ∉ s.moved` and `s.pos u = some c`, `s'.pos u = some c`.
        have hposu' : s'.pos u = some c := by
          rcases hR.c_pos u huc with heq | ⟨_, _, hnone | ⟨hm, _⟩⟩
          · rw [heq, hposu]
          · rw [hposu] at hnone; cases hnone
          · exact absurd hm hnm
        have hliveu' : (s'.pos u).isSome := by simp [hposu']
        have hnm' : u ∉ s'.moved := fun hm => hnm ((hR.moved_eq_live u huc hliveu').1 hm)
        have hna' : u ∉ s'.attacked := fun ha' => hna ((hR.atk_eq_live u huc hliveu').1.1 ha')
        cases hdu : I.dest u with
        | some d =>
          have hhd : h = d := hdest d hdu
          have hfree' : ∀ w, s'.pos w ≠ some h :=
            projRelE_pos_ne hR hfree (fun v hv => hhd ▸ hC.no_combat_dest_onto_noncombat u huc d hdu v hv)
          have hen' : enabledE (nullOutsideE I C) s' (.move u h) := by
            refine ⟨⟨c, hposu', hne⟩, hnm', hna', hR.dead_eq.symm ▸ hru, hfree', ?_⟩
            intro d' hd'
            simp only [nullOutsideE, withDestE, huc, ↓reduceIte, hdu, Option.some.injEq] at hd'
            exact hd' ▸ hhd
          refine .step (.move u h) huc hen' (ih hi' ?_)
          refine ⟨?_, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
          · intro v hv
            have hvu : v ≠ u := fun heq => hv (heq ▸ huc)
            obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
            exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], by simp [applyE, hvu, hm], ha'⟩
          · intro w hw
            by_cases hwu : w = u
            · subst hwu; left; simp [applyE]
            · rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
              · left; simp [applyE, Function.update_of_ne hwu, heq]
              · right
                refine ⟨hwd, by simp [applyE, Function.update_of_ne hwu, hwnone], ?_⟩
                rcases hcases with hnone | ⟨hwm, hnatk⟩
                · left; simp [applyE, Function.update_of_ne hwu, hnone]
                · right
                  refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
                  simp only [applyE, Function.update_of_ne hwu] at hp
                  exact hnatk hh hp
          · intro w hw hwd
            by_cases hwu : w = u
            · subst hwu; simp [applyE]
            · simp only [applyE, mem_insert, hwu, false_or]
              exact hR.moved_eq_some w hw hwd
          · intro w hw hlive
            by_cases hwu : w = u
            · subst hwu; simp [applyE]
            · simp only [applyE, Function.update_of_ne hwu] at hlive
              simp only [applyE, mem_insert, hwu, false_or]
              exact hR.moved_eq_live w hw hlive
          · intro w hw hlive
            by_cases hwu : w = u
            · subst w; exact hR.atk_eq_live u huc hliveu'
            · simp only [applyE, Function.update_of_ne hwu] at hlive
              exact hR.atk_eq_live w hw hlive
        | none =>
          by_cases hhatk : h ∈ atkHexes I u
          · -- Exiled combat attacker moves to an attack hex `h ∈ atkHexes I u`: keep the move!
            have hfree' : ∀ w, s'.pos w ≠ some h :=
              projRelE_pos_ne hR hfree (fun v hv => hC.no_combat_exile_atk_onto_noncombat u huc hdu h hhatk v hv)
            have hen' : enabledE (nullOutsideE I C) s' (.move u h) := by
              refine ⟨⟨c, hposu', hne⟩, hnm', hna', hR.dead_eq.symm ▸ hru, hfree', ?_⟩
              intro d' hd'
              simp [nullOutsideE, withDestE, huc, hdu] at hd'
            refine .step (.move u h) huc hen' (ih hi' ?_)
            refine ⟨?_, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
            · intro v hv
              have hvu : v ≠ u := fun heq => hv (heq ▸ huc)
              obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
              exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], by simp [applyE, hvu, hm], ha'⟩
            · intro w hw
              by_cases hwu : w = u
              · subst hwu; left; simp [applyE]
              · rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
                · left; simp [applyE, Function.update_of_ne hwu, heq]
                · right
                  refine ⟨hwd, by simp [applyE, Function.update_of_ne hwu, hwnone], ?_⟩
                  rcases hcases with hnone | ⟨hwm, hnatk⟩
                  · left; simp [applyE, Function.update_of_ne hwu, hnone]
                  · right
                    refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
                    simp only [applyE, Function.update_of_ne hwu] at hp
                    exact hnatk hh hp
            · intro w hw hwd
              by_cases hwu : w = u
              · subst hwu; exact absurd hdu hwd
              · simp only [applyE, mem_insert, hwu, false_or]
                exact hR.moved_eq_some w hw hwd
            · intro w hw hlive
              by_cases hwu : w = u
              · subst hwu; simp [applyE]
              · simp only [applyE, Function.update_of_ne hwu] at hlive
                simp only [applyE, mem_insert, hwu, false_or]
                exact hR.moved_eq_live w hw hlive
            · intro w hw hlive
              by_cases hwu : w = u
              · subst w; exact hR.atk_eq_live u huc hliveu'
              · simp only [applyE, Function.update_of_ne hwu] at hlive
                exact hR.atk_eq_live w hw hlive
          · -- Exiled combat unit moves to a NON-attack hex `h ∉ atkHexes I u`: replace by `.exile u` in place!
            obtain ⟨hall, hnec⟩ := hC.exile_legal u huc hdu
            have hen' : enabledE (nullOutsideE I C) s' (.exile u) :=
              ⟨hall, hnec, by simp [nullOutsideE, withDestE, huc, hdu], hliveu'⟩
            refine .step (.exile u) huc hen' (ih hi' ?_)
            refine ⟨?_, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
            · intro v hv
              have hvu : v ≠ u := fun heq => hv (heq ▸ huc)
              obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
              exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], hm, ha'⟩
            · intro w hw
              by_cases hwu : w = u
              · subst hwu
                right
                refine ⟨hdu, by simp [applyE], Or.inr ⟨by simp [applyE], fun hh hp => ?_⟩⟩
                simp only [applyE, Function.update_self, Option.some.injEq] at hp
                exact hp ▸ hhatk
              · rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
                · left; simp [applyE, Function.update_of_ne hwu, heq]
                · right
                  refine ⟨hwd, by simp [applyE, Function.update_of_ne hwu, hwnone], ?_⟩
                  rcases hcases with hnone | ⟨hwm, hnatk⟩
                  · left; simp [applyE, Function.update_of_ne hwu, hnone]
                  · right
                    refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
                    simp only [applyE, Function.update_of_ne hwu] at hp
                    exact hnatk hh hp
            · intro w hw hwd
              by_cases hwu : w = u
              · subst hwu; exact absurd hdu hwd
              · simp only [applyE, mem_insert, hwu, false_or]
                exact hR.moved_eq_some w hw hwd
            · intro w hw hlive
              by_cases hwu : w = u
              · subst hwu; simp [applyE] at hlive
              · simp only [applyE, Function.update_of_ne hwu] at hlive
                simp only [applyE, mem_insert, hwu, false_or]
                exact hR.moved_eq_live w hw hlive
            · intro w hw hlive
              by_cases hwu : w = u
              · subst hwu; simp [applyE] at hlive
              · simp only [applyE, Function.update_of_ne hwu] at hlive
                exact hR.atk_eq_live w hw hlive
      · -- Drop move of `u ∉ C`.
        refine ih hi' ⟨hR.nc_frozen, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
        · intro w hw
          have hwu : w ≠ u := fun heq => huc (heq ▸ hw)
          rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
          · left; simp [applyE, Function.update_of_ne hwu, heq]
          · right
            refine ⟨hwd, hwnone, ?_⟩
            rcases hcases with hnone | ⟨hwm, hnatk⟩
            · left; simp [applyE, Function.update_of_ne hwu, hnone]
            · right
              refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
              simp only [applyE, Function.update_of_ne hwu] at hp
              exact hnatk hh hp
        · intro w hw hwd
          have hwu : w ≠ u := fun heq => huc (heq ▸ hw)
          simp only [applyE, mem_insert, hwu, false_or]
          exact hR.moved_eq_some w hw hwd
        · intro w hw hlive
          have hwu : w ≠ u := fun heq => huc (heq ▸ hw)
          simp only [applyE, mem_insert, hwu, false_or]
          exact hR.moved_eq_live w hw hlive
        · intro w hw hlive
          exact hR.atk_eq_live w hw hlive
    | cycle S =>
      obtain ⟨_, hS, hring, hinj⟩ := ha
      let SC := S ∩ C
      by_cases hne : SC.Nonempty
      · have hen' : enabledE (nullOutsideE I C) s' (.cycle SC) := by
          refine ⟨hne, ?_, ?_, ?_⟩
          · intro u hu
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            obtain ⟨d, hdu, hne', hnm, hna, hru⟩ := hS u huS
            have hliveu : (s'.pos u).isSome := by
              rcases hR.c_pos u huC with heq | ⟨hdn, _, _⟩
              · rcases hi.pos_unmoved u hnm with hp | ⟨hdn, _⟩
                · rw [heq, hp]; simp
                · simp [hdu] at hdn
              · simp [hdu] at hdn
            refine ⟨d, by simp [nullOutsideE, withDestE, huC, hdu], hne',
              fun hm => hnm ((hR.moved_eq_live u huC hliveu).1 hm),
              fun ha' => hna ((hR.atk_eq_live u huC hliveu).1.1 ha'),
              hR.dead_eq.symm ▸ hru⟩
          · intro u hu d hd
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            simp only [nullOutsideE, withDestE, huC, ↓reduceIte] at hd
            obtain ⟨v, hvS, heq⟩ := hring u huS d hd
            have hvC : v ∈ C := by
              by_contra hvnC
              exact hC.no_combat_dest_onto_noncombat u huC d hd v hvnC heq
            exact ⟨v, mem_inter.2 ⟨hvS, hvC⟩, heq⟩
          · intro u hu v hv heq
            have huS : u ∈ S := (mem_inter.1 hu).1
            have huC : u ∈ C := (mem_inter.1 hu).2
            have hvS : v ∈ S := (mem_inter.1 hv).1
            have hvC : v ∈ C := (mem_inter.1 hv).2
            simp only [nullOutsideE, withDestE, huC, hvC, ↓reduceIte] at heq
            exact hinj u huS v hvS heq
        refine .step (.cycle SC) inter_subset_right hen' (ih hi' ?_)
        refine ⟨?_, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
        · intro v hv
          have hvSC : v ∉ SC := fun h => hv (mem_inter.1 h).2
          obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
          exact ⟨by simp [applyE, hvSC, hp], by simp [applyE, hvSC, hm], ha'⟩
        · intro w hw
          by_cases hws : w ∈ S
          · have hwSC : w ∈ SC := mem_inter.2 ⟨hws, hw⟩
            left; simp [applyE, hwSC, hws, nullOutsideE, withDestE, hw]
          · have hwSC : w ∉ SC := fun h => hws (mem_inter.1 h).1
            rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
            · left; simp [applyE, hwSC, hws, heq]
            · right
              refine ⟨hwd, by simp [applyE, hwSC, hwnone], ?_⟩
              rcases hcases with hnone | ⟨hwm, hnatk⟩
              · left; simp [applyE, hws, hnone]
              · right; refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
                simp only [applyE, hws, ↓reduceIte] at hp
                exact hnatk hh hp
        · intro w hw hwd
          simp only [applyE, SC, mem_union, mem_inter]
          have := hR.moved_eq_some w hw hwd
          tauto
        · intro w hw hlive
          by_cases hws : w ∈ S
          · have hwSC : w ∈ SC := mem_inter.2 ⟨hws, hw⟩
            simp [applyE, hwSC, hws]
          · have hwSC : w ∉ SC := fun h => hws (mem_inter.1 h).1
            simp only [applyE, hwSC, ↓reduceIte] at hlive
            simp only [applyE, hwSC, hws, mem_union, or_false]
            exact hR.moved_eq_live w hw hlive
        · intro w hw hlive
          by_cases hws : w ∈ S
          · obtain ⟨d, hdu, _, hnm, _, _⟩ := hS w hws
            have hlive0 : (s'.pos w).isSome := by
              rcases hR.c_pos w hw with heq | ⟨hdn, _, _⟩
              · rcases hi.pos_unmoved w hnm with hp | ⟨hdn, _⟩
                · rw [heq, hp]; simp
                · simp [hdu] at hdn
              · simp [hdu] at hdn
            exact hR.atk_eq_live w hw hlive0
          · have hwSC : w ∉ SC := fun h => hws (mem_inter.1 h).1
            simp only [applyE, hwSC, ↓reduceIte] at hlive
            exact hR.atk_eq_live w hw hlive
      · have hdisj : ∀ w ∈ C, w ∉ S := fun w hwc hws => hne ⟨w, mem_inter.2 ⟨hws, hwc⟩⟩
        refine ih hi' ⟨hR.nc_frozen, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
        · intro w hw
          have hws : w ∉ S := hdisj w hw
          rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
          · left; simp [applyE, hws, heq]
          · right
            refine ⟨hwd, hwnone, ?_⟩
            rcases hcases with hnone | ⟨hwm, hnatk⟩
            · left; simp [applyE, hws, hnone]
            · right; refine ⟨by simp [applyE, hwm], fun hh hp => ?_⟩
              simp only [applyE, hws, ↓reduceIte] at hp
              exact hnatk hh hp
        · intro w hw hwd
          simp only [applyE, mem_union, hdisj w hw, or_false]
          exact hR.moved_eq_some w hw hwd
        · intro w hw hlive
          simp only [applyE, mem_union, hdisj w hw, or_false]
          exact hR.moved_eq_live w hw hlive
        · intro w hw hlive
          exact hR.atk_eq_live w hw hlive
    | atk u e =>
      obtain ⟨h, hposu, hcap, hmv, hnd, hke, hdmg⟩ := ha
      have hrk : I.reach u h (killedE I) = true :=
        I.reach_mono u h s.dead (killedE I) hi.dead_sub (hi.pos_reach u h hposu)
      have huc : u ∈ C := by
        by_contra hunC
        have hz := hC.no_noncombat_atk u hunC h e hke hrk
        omega
      have hhatk : h ∈ atkHexes I u := by
        simp only [atkHexes, killedE, mem_filter, mem_univ, true_and]
        exact ⟨hrk, e, hke, hdmg⟩
      have hposu' : s'.pos u = some h := by
        rcases hR.c_pos u huc with heq | ⟨_, _, hnone | ⟨_, hnatk⟩⟩
        · rw [heq, hposu]
        · rw [hposu] at hnone; cases hnone
        · exact absurd hhatk (hnatk h hposu)
      have hliveu' : (s'.pos u).isSome := by simp [hposu']
      have hen' : enabledE (nullOutsideE I C) s' (.atk u e) := by
        refine ⟨h, hposu', (hR.atk_eq_live u huc hliveu').2.symm ▸ hcap, ?_,
          hR.dead_eq.symm ▸ hnd, hke, hdmg⟩
        intro d hd hne'
        simp only [nullOutsideE, withDestE, huc, ↓reduceIte] at hd
        exact (hR.moved_eq_some u huc (by simp [hd])).2 (hmv d hd hne')
      refine .step (.atk u e) huc hen' (ih hi' ?_)
      refine ⟨?_, hR.c_pos, ?_, ?_, hR.moved_eq_some, hR.moved_eq_live, ?_⟩
      · intro v hv
        have hvu : v ≠ u := fun heq => hv (heq ▸ huc)
        obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
        exact ⟨hp, hm, by simp [applyE, hvu, ha']⟩
      · simp [applyE, nullOutsideE, withDestE, hposu, hposu', hR.dead_eq, hR.acc_eq]
      · simp [applyE, nullOutsideE, withDestE, hposu, hposu', hR.acc_eq]
      · intro w hw hlive
        by_cases hwu : w = u
        · subst w
          have hcapEq := (hR.atk_eq_live u huc hliveu').2
          simp [applyE, hcapEq]
        · obtain ⟨haEq, hcapEq⟩ := hR.atk_eq_live w hw hlive
          simp [applyE, hwu, haEq, hcapEq]
    | exile u =>
      obtain ⟨hall, hnec, hdu, hsome⟩ := ha
      by_cases huc : u ∈ C
      · cases hposu' : s'.pos u with
        | none =>
          -- Already exiled in `s'` (from an earlier replaced non-attack move): drop!
          refine ih hi' ⟨hR.nc_frozen, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
          · intro w hw
            by_cases hwu : w = u
            · subst hwu; right; exact ⟨hdu, hposu', Or.inl (by simp [applyE])⟩
            · rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
              · left; simp [applyE, Function.update_of_ne hwu, heq]
              · right
                refine ⟨hwd, hwnone, ?_⟩
                rcases hcases with hnone | ⟨hwm, hnatk⟩
                · left; simp [applyE, Function.update_of_ne hwu, hnone]
                · right; refine ⟨hwm, fun hh hp => ?_⟩
                  simp only [applyE, Function.update_of_ne hwu] at hp
                  exact hnatk hh hp
          · exact hR.moved_eq_some
          · exact hR.moved_eq_live
          · exact hR.atk_eq_live
        | some c =>
          have hen' : enabledE (nullOutsideE I C) s' (.exile u) :=
            ⟨hall, hnec, by simp [nullOutsideE, withDestE, huc, hdu], by simp [hposu']⟩
          refine .step (.exile u) huc hen' (ih hi' ?_)
          refine ⟨?_, ?_, hR.dead_eq, hR.acc_eq, ?_, ?_, ?_⟩
          · intro v hv
            have hvu : v ≠ u := fun heq => hv (heq ▸ huc)
            obtain ⟨hp, hm, ha'⟩ := hR.nc_frozen v hv
            exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], hm, ha'⟩
          · intro w hw
            by_cases hwu : w = u
            · subst hwu; left; simp [applyE]
            · rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
              · left; simp [applyE, Function.update_of_ne hwu, heq]
              · right
                refine ⟨hwd, by simp [applyE, Function.update_of_ne hwu, hwnone], ?_⟩
                rcases hcases with hnone | ⟨hwm, hnatk⟩
                · left; simp [applyE, Function.update_of_ne hwu, hnone]
                · right; refine ⟨hwm, fun hh hp => ?_⟩
                  simp only [applyE, Function.update_of_ne hwu] at hp
                  exact hnatk hh hp
          · exact hR.moved_eq_some
          · intro w hw hlive
            by_cases hwu : w = u
            · subst hwu; simp [applyE] at hlive
            · simp only [applyE, Function.update_of_ne hwu] at hlive
              exact hR.moved_eq_live w hw hlive
          · intro w hw hlive
            by_cases hwu : w = u
            · subst hwu; simp [applyE] at hlive
            · simp only [applyE, Function.update_of_ne hwu] at hlive
              exact hR.atk_eq_live w hw hlive
      · -- Drop exile of `u ∉ C`.
        refine ih hi' ⟨hR.nc_frozen, ?_, hR.dead_eq, hR.acc_eq, hR.moved_eq_some, hR.moved_eq_live, hR.atk_eq_live⟩
        intro w hw
        have hwu : w ≠ u := fun heq => huc (heq ▸ hw)
        rcases hR.c_pos w hw with heq | ⟨hwd, hwnone, hcases⟩
        · left; simp [applyE, Function.update_of_ne hwu, heq]
        · right
          refine ⟨hwd, hwnone, ?_⟩
          rcases hcases with hnone | ⟨hwm, hnatk⟩
          · left; simp [applyE, Function.update_of_ne hwu, hnone]
          · right; refine ⟨hwm, fun hh hp => ?_⟩
            simp only [applyE, Function.update_of_ne hwu] at hp
            exact hnatk hh hp

/-- **Generalized Theorem 1 (Null-completion soundness with `MOVE_EXILE`, `range >= 2`, and multi-attackers).**
Under `CombatSetE I C`, if the full declaration `I` is realizable at all, then its null completion outside `C`
is realizable using **only** actions on units in `C`. -/
theorem null_completion_of_realizable_exile {I : ExileBoardInst U E H} {C : Finset U}
    (hC : CombatSetE I C) (hr : RealizableE I) :
    ReachOnlyInE (nullOutsideE I C) C (startE (nullOutsideE I C)) :=
  proj_reachE_step hC (invE_start I) (projRelE_start I C) hr

/-! ### Generalized Theorem 2: Post-combat non-combat suffix (including non-combat exiles!) -/

/-- Move-only conditions for a non-combat destination/exile assignment `dest'` on `U \ C` after Phase 1.
Notice that exiled combat units (`u ∈ C, I.dest u = none`) leave the board before Phase 2b, so non-combat units
need only stay disjoint from **non-exiled** combat destinations `{d | ∃ u ∈ C, I.dest u = some d}`! -/
structure ValidNonCombatE (I : ExileBoardInst U E H) (C : Finset U) (dest' : U → Option H) : Prop where
  agree_C : ∀ u ∈ C, dest' u = I.dest u
  reach_NC : ∀ v, v ∉ C → ∀ d, dest' v = some d → I.reach v d (killedE I) = true
  exile_NC : ∀ v, v ∉ C → dest' v = none → I.allowExile = true ∧ I.isNecro v = false
  disj_C : ∀ v, v ∉ C → ∀ d, dest' v = some d → ∀ u ∈ C, I.dest u ≠ some d
  inj_NC : ∀ v₁, v₁ ∉ C → ∀ v₂, v₂ ∉ C → ∀ d, dest' v₁ = some d → dest' v₂ = some d → v₁ = v₂

private theorem finish_noncombatE_moves {I : ExileBoardInst U E H} {C : Finset U} {dest' : U → Option H}
    (hV : ValidNonCombatE I C dest')
    (s : ExileBoardSt U E H)
    (hdead : ∀ e, I.kill e = true → e ∈ s.dead)
    (hC_pos : ∀ u ∈ C, s.pos u = I.dest u)
    (hNC_exiled : ∀ v, v ∉ C → dest' v = none → s.pos v = none)
    (hNC_pos_m : ∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v)
    (hNC_pos_u : ∀ v, v ∉ C → v ∉ s.moved → ∀ d, dest' v = some d → s.pos v = some (I.orig v))
    (hNC_unatk : ∀ v, v ∉ C → v ∉ s.attacked) :
    ReachE (withDestE I dest') s := by
  let S : Finset U := univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ ∃ d, dest' v = some d ∧ d ≠ I.orig v
  suffices ∀ n (s : ExileBoardSt U E H),
      (univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ ∃ d, dest' v = some d ∧ d ≠ I.orig v).card = n →
      (∀ e, I.kill e = true → e ∈ s.dead) →
      (∀ u ∈ C, s.pos u = I.dest u) →
      (∀ v, v ∉ C → dest' v = none → s.pos v = none) →
      (∀ v, v ∉ C → v ∈ s.moved → s.pos v = dest' v) →
      (∀ v, v ∉ C → v ∉ s.moved → ∀ d, dest' v = some d → s.pos v = some (I.orig v)) →
      (∀ v, v ∉ C → v ∉ s.attacked) →
      ReachE (withDestE I dest') s from
    this S.card s rfl hdead hC_pos hNC_exiled hNC_pos_m hNC_pos_u hNC_unatk
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro s hcard hdead hC_pos hNC_exiled hNC_pos_m hNC_pos_u hNC_unatk
    let S : Finset U := univ.filter fun v => v ∉ C ∧ v ∉ s.moved ∧ ∃ d, dest' v = some d ∧ d ≠ I.orig v
    have hdead_sub : killedE I ⊆ s.dead := by
      intro e he
      simp only [killedE, mem_filter, mem_univ, true_and] at he
      exact hdead e he
    by_cases hSempty : S = ∅
    · apply ReachE.done
      refine Or.inr ⟨?_, hdead⟩
      intro u
      by_cases huC : u ∈ C
      · simp [withDestE, hV.agree_C u huC, hC_pos u huC]
      · cases hdu : dest' u with
        | none => simp [withDestE, hdu, hNC_exiled u huC hdu]
        | some d =>
          by_cases hum : u ∈ s.moved
          · simp [withDestE, hdu, hNC_pos_m u huC hum]
          · have hstay : d = I.orig u := by
              by_contra hne
              have : u ∈ S := by simp [S, huC, hum, hdu, hne]
              rw [hSempty] at this
              exact notMem_empty u this
            simp [withDestE, hdu, hstay, hNC_pos_u u huC hum d hdu]
    · have hSne : S.Nonempty := nonempty_iff_ne_empty.2 hSempty
      by_cases hfree : ∃ v ∈ S, ∃ d, dest' v = some d ∧ ∀ w, s.pos w ≠ some d
      · obtain ⟨v, hvS, d, hdv, hvac⟩ := hfree
        obtain ⟨hvC, hvnm, d', hdv', hne⟩ := by simpa [S] using hvS
        rw [hdv] at hdv'; cases hdv'
        have hposv : s.pos v = some (I.orig v) := hNC_pos_u v hvC hvnm d hdv
        have hrv : I.reach v d s.dead = true :=
          I.reach_mono v d (killedE I) s.dead hdead_sub (hV.reach_NC v hvC d hdv)
        have hen : enabledE (withDestE I dest') s (.move v d) :=
          ⟨⟨I.orig v, hposv, hne⟩, hvnm, hNC_unatk v hvC, hrv, hvac,
            fun d'' hd'' => by simp [withDestE, hdv] at hd''; exact hd''⟩
        refine .step (.move v d) hen ?_
        let s' := applyE (withDestE I dest') s (.move v d)
        let S' : Finset U := univ.filter fun x => x ∉ C ∧ x ∉ s'.moved ∧ ∃ dx, dest' x = some dx ∧ dx ≠ I.orig x
        have hS'_eq : S' = S.erase v := by
          ext x
          simp only [S', S, s', applyE, mem_filter, mem_univ, true_and, mem_erase, mem_insert, not_or]
          tauto
        have hlt : S'.card < n := by
          rw [hS'_eq, card_erase_of_mem hvS, ← hcard]
          exact Nat.sub_lt (card_pos.2 hSne) Nat.one_pos
        refine ih S'.card hlt s' rfl hdead ?_ ?_ ?_ ?_ ?_
        · intro u huC
          have huv : u ≠ v := fun h => hvC (h ▸ huC)
          simp [s', applyE, Function.update_of_ne huv, hC_pos u huC]
        · intro x hxC hdx
          have hxv : x ≠ v := fun h => by subst h; simp [hdv] at hdx
          simp [s', applyE, Function.update_of_ne hxv, hNC_exiled x hxC hdx]
        · intro x hxC hxm
          simp only [s', applyE, mem_insert] at hxm ⊢
          rcases hxm with rfl | hxm
          · simp [hdv]
          · by_cases hxv : x = v
            · subst hxv; simp [hdv]
            · simp [Function.update_of_ne hxv, hNC_pos_m x hxC hxm]
        · intro x hxC hxm dx hdx
          simp only [s', applyE, mem_insert, not_or] at hxm ⊢
          simp [Function.update_of_ne hxm.1, hNC_pos_u x hxC hxm.2 dx hdx]
        · exact hNC_unatk
      · -- Every `v ∈ S` has its destination occupied by some `w` -> prove `w ∈ S` and play `.cycle S`!
        push Not at hfree
        have hring : ∀ v ∈ S, ∀ d, dest' v = some d → ∃ w ∈ S, d = I.orig w := by
          intro v hvS d hdv
          obtain ⟨hvC, hvnm, d', hdv', hne⟩ := by simpa [S] using hvS
          rw [hdv] at hdv'; cases hdv'
          obtain ⟨w, hposw⟩ := hfree v hvS d hdv
          have hwC : w ∉ C := by
            intro hwC
            rw [hC_pos w hwC] at hposw
            exact hV.disj_C v hvC d hdv w hwC hposw
          cases hdw : dest' w with
          | none =>
            rw [hNC_exiled w hwC hdw] at hposw
            cases hposw
          | some dw =>
            have hwnm : w ∉ s.moved := by
              intro hwm
              rw [hNC_pos_m w hwC hwm, hdw] at hposw
              cases hposw
              have heq : w = v := hV.inj_NC w hwC v hvC d hdw hdv
              exact hvnm (heq ▸ hwm)
            have hposw' : I.orig w = d := by
              rw [hNC_pos_u w hwC hwnm dw hdw] at hposw
              exact Option.some.inj hposw
            have hdwne : dw ≠ I.orig w := by
              intro hstay
              have heq : w = v := hV.inj_NC w hwC v hvC d (by rw [hdw, hstay, hposw']) hdv
              exact hne (by rw [← hposw', heq])
            exact ⟨w, by simp [S, hwC, hwnm, hdw, hdwne], hposw'.symm⟩
        have hen : enabledE (withDestE I dest') s (.cycle S) := by
          refine ⟨hSne, ?_, hring, ?_⟩
          · intro v hvS
            obtain ⟨hvC, hvnm, d, hdv, hne⟩ := by simpa [S] using hvS
            exact ⟨d, hdv, hne, hvnm, hNC_unatk v hvC,
              I.reach_mono v d (killedE I) s.dead hdead_sub (hV.reach_NC v hvC d hdv)⟩
          · intro v₁ hv₁ v₂ hv₂ heq
            obtain ⟨hv₁C, _, d₁, hd₁, _⟩ := by simpa [S] using hv₁
            obtain ⟨hv₂C, _, d₂, hd₂, _⟩ := by simpa [S] using hv₂
            simp only [withDestE, hd₁, hd₂, Option.some.injEq] at heq
            exact hV.inj_NC v₁ hv₁C v₂ hv₂C d₁ hd₁ (heq ▸ hd₂)
        refine .step (.cycle S) hen ?_
        apply ReachE.done
        refine Or.inr ⟨?_, hdead⟩
        intro u
        by_cases huC : u ∈ C
        · have huS : u ∉ S := fun h => (by simpa [S] using h : u ∉ C ∧ _).1 huC
          simp [applyE, huS, withDestE, hV.agree_C u huC, hC_pos u huC]
        · cases hdu : dest' u with
          | none =>
            have huS : u ∉ S := fun h => by
              obtain ⟨_, _, d, hd, _⟩ := by simpa [S] using h
              simp [hdu] at hd
            simp [applyE, huS, withDestE, hdu, hNC_exiled u huC hdu]
          | some d =>
            by_cases hum : u ∈ s.moved
            · have huS : u ∉ S := fun h => (by simpa [S] using h : _ ∧ u ∉ s.moved ∧ _).2.1 hum
              simp [applyE, huS, withDestE, hdu, hNC_pos_m u huC hum]
            · by_cases hstay : d = I.orig u
              · have huS : u ∉ S := fun h => by
                  obtain ⟨_, _, d', hd', hne'⟩ := by simpa [S] using h
                  rw [hdu] at hd'; cases hd'; exact hne' hstay
                simp [applyE, huS, withDestE, hdu, hstay, hNC_pos_u u huC hum d hdu]
              · have huS : u ∈ S := by simp [S, huC, hum, hdu, hstay]
                simp [applyE, huS, withDestE, hdu]

/-- First exile all non-combat units declared `MOVE_EXILE`, then run all non-combat moves/cycles. -/
private theorem finish_noncombatE {I : ExileBoardInst U E H} {C : Finset U} {dest' : U → Option H}
    (hV : ValidNonCombatE I C dest')
    (s : ExileBoardSt U E H)
    (hdead : ∀ e, I.kill e = true → e ∈ s.dead)
    (hC_pos : ∀ u ∈ C, s.pos u = I.dest u)
    (hNC_orig : ∀ v, v ∉ C → s.pos v = some (I.orig v) ∧ v ∉ s.moved ∧ v ∉ s.attacked) :
    ReachE (withDestE I dest') s := by
  let X : Finset U := univ.filter fun v => v ∉ C ∧ dest' v = none ∧ (s.pos v).isSome
  suffices ∀ n (s : ExileBoardSt U E H),
      (univ.filter fun v => v ∉ C ∧ dest' v = none ∧ (s.pos v).isSome).card = n →
      (∀ e, I.kill e = true → e ∈ s.dead) →
      (∀ u ∈ C, s.pos u = I.dest u) →
      (∀ v, v ∉ C → dest' v = none → s.pos v = some (I.orig v) ∨ s.pos v = none) →
      (∀ v, v ∉ C → ∀ d, dest' v = some d → s.pos v = some (I.orig v)) →
      (∀ v, v ∉ C → v ∉ s.moved ∧ v ∉ s.attacked) →
      ReachE (withDestE I dest') s from
    this X.card s rfl hdead hC_pos
      (fun v hv _ => Or.inl (hNC_orig v hv).1)
      (fun v hv _ _ => (hNC_orig v hv).1)
      (fun v hv => ⟨(hNC_orig v hv).2.1, (hNC_orig v hv).2.2⟩)
  intro n
  induction n with
  | zero =>
    intro s hcard hdead hC_pos _ hNC_some hNC_un
    have hXempty : (univ.filter fun v => v ∉ C ∧ dest' v = none ∧ (s.pos v).isSome) = ∅ :=
      card_eq_zero.1 hcard
    refine finish_noncombatE_moves hV s hdead hC_pos ?_
      (fun v hv hm => absurd hm (hNC_un v hv).1)
      (fun v hv _ d hd => hNC_some v hv d hd)
      (fun v hv => (hNC_un v hv).2)
    intro v hv hdv
    cases hpos : s.pos v with
    | none => rfl
    | some h =>
      have : v ∈ univ.filter fun v => v ∉ C ∧ dest' v = none ∧ (s.pos v).isSome := by
        simp [hv, hdv, hpos]
      rw [hXempty] at this
      exact absurd this (notMem_empty v)
  | succ n ih =>
    intro s hcard hdead hC_pos hNC_ex hNC_some hNC_un
    have hne : (univ.filter fun v => v ∉ C ∧ dest' v = none ∧ (s.pos v).isSome).Nonempty :=
      card_pos.1 (by omega)
    obtain ⟨v, hvX⟩ := hne
    obtain ⟨hvC, hdv, hsome⟩ := by simpa using hvX
    obtain ⟨hall, hnec⟩ := hV.exile_NC v hvC hdv
    have hen : enabledE (withDestE I dest') s (.exile v) := ⟨hall, hnec, hdv, hsome⟩
    refine .step (.exile v) hen ?_
    let s' := applyE (withDestE I dest') s (.exile v)
    have hX' : (univ.filter fun x => x ∉ C ∧ dest' x = none ∧ (s'.pos x).isSome) =
        (univ.filter fun x => x ∉ C ∧ dest' x = none ∧ (s.pos x).isSome).erase v := by
      ext x
      by_cases hxv : x = v
      · subst hxv; simp [s', applyE]
      · simp [s', applyE, hxv]
    refine ih s' (by rw [hX', card_erase_of_mem hvX, hcard]; omega) hdead ?_ ?_ ?_ hNC_un
    · intro u huC
      have huv : u ≠ v := fun h => hvC (h ▸ huC)
      simp [s', applyE, Function.update_of_ne huv, hC_pos u huC]
    · intro x hxC hdx
      by_cases hxv : x = v
      · subst hxv; right; simp [s', applyE]
      · simpa [s', applyE, Function.update_of_ne hxv] using hNC_ex x hxC hdx
    · intro x hxC d hdx
      have hxv : x ≠ v := fun h => by subst h; simp [hdv] at hdx
      simp [s', applyE, Function.update_of_ne hxv, hNC_some x hxC d hdx]

/-- **Generalized Theorem 2 (Post-combat non-combat suffix with `MOVE_EXILE` and `range >= 2`).**
Once the combat core (`nullOutsideE I C`) is realizable, **every** non-combat move/exile assignment `dest'`
satisfying only `ValidNonCombatE I C dest'` is guaranteed realizable — zero combat legality checks needed! -/
theorem extend_noncombat_realizable_exile {I : ExileBoardInst U E H} {C : Finset U}
    {dest' : U → Option H}
    (hC : CombatSetE I C)
    (hnull : RealizableE (nullOutsideE I C))
    (hV : ValidNonCombatE I C dest') :
    RealizableE (withDestE I dest') := by
  have hCnull : CombatSetE (nullOutsideE I C) C := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro v hv h e hke hr; exact hC.no_noncombat_atk v hv h e hke hr
    · intro u hu d hd v hv
      simp only [nullOutsideE, withDestE, hu, ↓reduceIte] at hd
      exact hC.no_combat_dest_onto_noncombat u hu d hd v hv
    · intro u hu hd h hh v hv
      simp only [nullOutsideE, withDestE, hu, ↓reduceIte] at hd
      exact hC.no_combat_exile_atk_onto_noncombat u hu hd h hh v hv
    · intro u hu hd
      simp only [nullOutsideE, withDestE, hu, ↓reduceIte] at hd
      exact hC.exile_legal u hu hd
  have honly : ReachOnlyInE (nullOutsideE I C) C (startE (nullOutsideE I C)) := by
    have h0 := null_completion_of_realizable_exile hCnull hnull
    have hsame : nullOutsideE (nullOutsideE I C) C = nullOutsideE I C := by
      unfold nullOutsideE withDestE
      congr 1
      funext u
      by_cases hu : u ∈ C <;> simp [hu]
    simpa [hsame] using h0
  have hstart : startE (withDestE I dest') = startE (nullOutsideE I C) := rfl
  rw [RealizableE, hstart]
  suffices ∀ s,
      ReachOnlyInE (nullOutsideE I C) C s →
      (∀ v, v ∉ C → s.pos v = some (I.orig v) ∧ v ∉ s.moved ∧ v ∉ s.attacked) →
      ReachE (withDestE I dest') s from
    this (startE (nullOutsideE I C)) honly (fun _ _ => ⟨rfl, by simp [startE], by simp [startE]⟩)
  intro s hpref hunm
  induction hpref with
  | @done s hg =>
    rcases hg with ⟨e, hed, hne⟩ | ⟨hpos, hk⟩
    · exact .done (Or.inl ⟨e, hed, hne⟩)
    · refine finish_noncombatE hV s hk ?_ hunm
      intro u huC
      simpa [nullOutsideE, withDestE, huC] using hpos u
  | @step s a hin ha _ ih =>
    have hen' : enabledE (withDestE I dest') s a := by
      cases a with
      | move u h =>
        have huC : u ∈ C := hin
        simpa [enabledE, withDestE, nullOutsideE, huC, hV.agree_C u huC] using ha
      | cycle S =>
        obtain ⟨hne, hS, hring, hinj⟩ := ha
        refine ⟨hne, ?_, ?_, ?_⟩
        · intro u hu
          have huC : u ∈ C := hin hu
          simpa [withDestE, nullOutsideE, huC, hV.agree_C u huC] using hS u hu
        · intro u hu d hd
          have huC : u ∈ C := hin hu
          exact hring u hu d (by simpa [withDestE, nullOutsideE, huC, hV.agree_C u huC] using hd)
        · intro u hu v hv heq
          have huC : u ∈ C := hin hu
          have hvC : v ∈ C := hin hv
          exact hinj u hu v hv (by simpa [withDestE, nullOutsideE, huC, hvC, hV.agree_C u huC, hV.agree_C v hvC] using heq)
      | atk u e =>
        have huC : u ∈ C := hin
        simpa [enabledE, withDestE, nullOutsideE, huC, hV.agree_C u huC] using ha
      | exile u =>
        have huC : u ∈ C := hin
        simpa [enabledE, withDestE, nullOutsideE, huC, hV.agree_C u huC] using ha
    have happ : applyE (withDestE I dest') s a = applyE (nullOutsideE I C) s a := by
      cases a with
      | move _ _ => rfl
      | cycle S =>
        ext w
        · by_cases hws : w ∈ S
          · have hwC : w ∈ C := hin hws
            simp [applyE, withDestE, nullOutsideE, hws, hwC, hV.agree_C w hwC]
          · simp [applyE, hws]
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
      | atk _ _ => rfl
      | exile _ => rfl
    have hunm' : ∀ v, v ∉ C →
        (applyE (nullOutsideE I C) s a).pos v = some (I.orig v) ∧
        v ∉ (applyE (nullOutsideE I C) s a).moved ∧
        v ∉ (applyE (nullOutsideE I C) s a).attacked := by
      intro v hvC
      obtain ⟨hp, hm, ha'⟩ := hunm v hvC
      cases a with
      | move u _ =>
        have hvu : v ≠ u := fun h => hvC (h ▸ hin)
        exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], by simp [applyE, hvu, hm], ha'⟩
      | cycle S =>
        have hvs : v ∉ S := fun h => hvC (hin h)
        exact ⟨by simp [applyE, hvs, hp], by simp [applyE, hvs, hm], ha'⟩
      | atk u _ =>
        have hvu : v ≠ u := fun h => hvC (h ▸ hin)
        exact ⟨hp, hm, by simp [applyE, hvu, ha']⟩
      | exile u =>
        have hvu : v ≠ u := fun h => hvC (h ▸ hin)
        exact ⟨by simp [applyE, Function.update_of_ne hvu, hp], hm, ha'⟩
    refine .step a hen' ?_
    rw [happ]
    exact ih hunm'

/-- **Exact equivalence (combat core iff full turn with valid non-combat moves/stays):**
Under `CombatSetE I C` and `ValidNonCombatE I C dest'`, `withDestE I dest'` is realizable **iff** the combat
core (`nullOutsideE I C`) is realizable! -/
theorem combat_split_iff_exile {I : ExileBoardInst U E H} {C : Finset U} {dest' : U → Option H}
    (hC : CombatSetE I C) (hV : ValidNonCombatE I C dest') :
    RealizableE (withDestE I dest') ↔ RealizableE (nullOutsideE I C) := by
  constructor
  · intro hr
    have hC' : CombatSetE (withDestE I dest') C := by
      refine ⟨hC.no_noncombat_atk, ?_, ?_, ?_⟩
      · intro u hu d hd v hv
        simp only [withDestE] at hd; rw [hV.agree_C u hu] at hd
        exact hC.no_combat_dest_onto_noncombat u hu d hd v hv
      · intro u hu hd h hh v hv
        simp only [withDestE] at hd; rw [hV.agree_C u hu] at hd
        exact hC.no_combat_exile_atk_onto_noncombat u hu hd h hh v hv
      · intro u hu hd
        simp only [withDestE] at hd; rw [hV.agree_C u hu] at hd
        exact hC.exile_legal u hu hd
    have hsame : nullOutsideE (withDestE I dest') C = nullOutsideE I C := by
      unfold nullOutsideE withDestE
      congr 1
      funext u
      by_cases hu : u ∈ C
      · simp [hu, hV.agree_C u hu]
      · simp [hu]
    have h0 := (null_completion_of_realizable_exile hC' hr).toReachE
    rw [hsame] at h0
    exact h0
  · exact fun hnull => extend_noncombat_realizable_exile hC hnull hV

/-- **Generalized Corollary (Partial Phase 2b null-turn legality with `MOVE_EXILE`).** -/
theorem partial_noncombat_null_safe_exile {I : ExileBoardInst U E H} {C M : Finset U}
    {destM : U → Option H}
    (hC : CombatSetE I C)
    (hnull : RealizableE (nullOutsideE I C))
    (hreachM : ∀ v ∈ M, ∀ d, destM v = some d → I.reach v d (killedE I) = true)
    (hexileM : ∀ v ∈ M, destM v = none → I.allowExile = true ∧ I.isNecro v = false)
    (hdisjC : ∀ v ∈ M, ∀ d, destM v = some d → ∀ u ∈ C, I.dest u ≠ some d)
    (hinjM : ∀ v₁ ∈ M, ∀ v₂ ∈ M, ∀ d, destM v₁ = some d → destM v₂ = some d → v₁ = v₂)
    (hno_uncomm : ∀ v ∈ M, ∀ d, destM v = some d → ∀ w, w ∉ C → w ∉ M → d ≠ I.orig w) :
    RealizableE (withDestE I (fun u =>
      if u ∈ C then I.dest u else if u ∈ M then destM u else some (I.orig u))) := by
  apply extend_noncombat_realizable_exile hC hnull
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro u huC; simp [huC]
  · intro v hvC d hd
    simp only [hvC, ↓reduceIte] at hd
    by_cases hvM : v ∈ M
    · simp only [hvM, ↓reduceIte] at hd; exact hreachM v hvM d hd
    · simp only [hvM, ↓reduceIte, Option.some.injEq] at hd; exact hd ▸ I.reach_orig v _
  · intro v hvC hd
    simp only [hvC, ↓reduceIte] at hd
    by_cases hvM : v ∈ M
    · simp only [hvM, ↓reduceIte] at hd; exact hexileM v hvM hd
    · simp [hvM] at hd
  · intro v hvC d hd u huC hdu
    simp only [hvC, ↓reduceIte] at hd
    by_cases hvM : v ∈ M
    · simp only [hvM, ↓reduceIte] at hd; exact hdisjC v hvM d hd u huC hdu
    · simp only [hvM, ↓reduceIte, Option.some.injEq] at hd
      exact hC.no_combat_dest_onto_noncombat u huC d hdu v hvC hd.symm
  · intro v₁ hv₁C v₂ hv₂C d hd₁ hd₂
    simp only [hv₁C, ↓reduceIte] at hd₁
    simp only [hv₂C, ↓reduceIte] at hd₂
    by_cases h1 : v₁ ∈ M <;> by_cases h2 : v₂ ∈ M
    · simp only [h1, ↓reduceIte] at hd₁; simp only [h2, ↓reduceIte] at hd₂
      exact hinjM v₁ h1 v₂ h2 d hd₁ hd₂
    · simp only [h1, ↓reduceIte] at hd₁; simp only [h2, ↓reduceIte, Option.some.injEq] at hd₂
      exact absurd hd₂.symm (hno_uncomm v₁ h1 d hd₁ v₂ hv₂C h2)
    · simp only [h1, ↓reduceIte, Option.some.injEq] at hd₁; simp only [h2, ↓reduceIte] at hd₂
      exact absurd hd₁.symm (hno_uncomm v₂ h2 d hd₂ v₁ hv₁C h1)
    · simp only [h1, ↓reduceIte, Option.some.injEq] at hd₁
      simp only [h2, ↓reduceIte, Option.some.injEq] at hd₂
      exact I.orig_inj (hd₁.trans hd₂.symm)

/-! ### Exact Counterexample: Why the old `move_dest_opt`-only closure was UNSOUND for `range >= 2` + `MOVE_EXILE` -/

/-- The old (buggy) displacement closure step: only follows `I.dest u = some d`, ignoring `MOVE_EXILE` (`none`). -/
def oldDynCloseStepE (I : ExileBoardInst U E H) (C : Finset U) : Finset U :=
  C ∪ univ.filter fun v => ∃ u ∈ C, I.dest u = some (I.orig v)

def oldDynCloseIterE (I : ExileBoardInst U E H) : ℕ → Finset U
  | 0 => combatSeedE I
  | k + 1 => oldDynCloseStepE I (oldDynCloseIterE I k)

def oldDynCombatClosureE (I : ExileBoardInst U E H) : Finset U :=
  oldDynCloseIterE I (Fintype.card U)

/-- Exact minimal reproducer from `gen619/games/w00.jsonl:4` (`#1377` Root Cause #1):
* Hexes `Fin 4`: `0 = c6` (Lich orig), `1 = d6` (Zombie orig, range 2 from `f6`), `2 = b6` (free hex), `3 = f6` (Enemy).
* Unit `0` (`Lich`, `rng=2`, `spd=1`): starts at `0`, `dest = none` (`MOVE_EXILE`), reaches `{0, 1}`, deals `1` to `E` ONLY from `1`.
* Unit `1` (`Zombie`, `lumb=true`, `rng=1`, `spd=1`): starts at `1`, `dest = some 2` (vacates `1`), deals `0` to `E` from every hex.
* Enemy `0` (`E`): at `3`, `hp = 1`, `kill = true`, `necro = false`. -/
def range2ExileBoard : ExileBoardInst (Fin 2) (Fin 1) (Fin 4) where
  orig u := if u = 0 then 0 else 1
  orig_inj := by intro u v h; fin_cases u <;> fin_cases v <;> simp_all
  dest u := if u = 0 then none else some 2
  allowExile := true
  isNecro _ := false
  eh _ := 3
  orig_ne_eh := by intro u e; fin_cases u <;> fin_cases e <;> decide
  reach u h _ := if u = 0 then (h == 0 || h == 1) else (h == 1 || h == 2)
  reach_orig := by intro u D; fin_cases u <;> decide
  reach_mono := by intro u h D D' _ hr; exact hr
  reach_ne_living := by intro u h D e hr _; fin_cases u <;> fin_cases h <;> fin_cases e <;> simp_all
  dmg u h _ := if u = 0 ∧ h = 1 then 1 else 0
  initCap _ := 1
  hp _ := 1
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

/-- On `range2ExileBoard`, the full declaration (`L -> EXILE, Z -> 2, E -> KILL`) IS legally realizable:
`Z: 1 -> 2`, then `L: 0 -> 1`, `L atk E`, `L exile`. -/
theorem range2ExileBoard_realizable : RealizableE range2ExileBoard := by
  -- Step 1: Z (1) vacates hex 1 to hex 2
  have h1 : enabledE range2ExileBoard (startE range2ExileBoard) (.move 1 2) := by
    refine ⟨⟨1, rfl, by decide⟩, by simp [startE], by simp [startE], rfl, ?_, ?_⟩
    · intro w; fin_cases w <;> simp [startE, range2ExileBoard]
    · intro d hd; simp [range2ExileBoard] at hd; exact hd
  refine .step (.move 1 2) h1 ?_
  let s1 := applyE range2ExileBoard (startE range2ExileBoard) (.move 1 2)
  -- Step 2: L (0) moves to now-empty range-2 attack hex 1
  have h2 : enabledE range2ExileBoard s1 (.move 0 1) := by
    refine ⟨⟨0, by simp [s1, applyE, startE, range2ExileBoard], by decide⟩,
      by simp [s1, applyE, startE], by simp [s1, applyE, startE], rfl, ?_, ?_⟩
    · intro w; fin_cases w <;> simp [s1, applyE, startE, range2ExileBoard]
    · intro d hd; simp [range2ExileBoard] at hd
  refine .step (.move 0 1) h2 ?_
  let s2 := applyE range2ExileBoard s1 (.move 0 1)
  -- Step 3: L (0) attacks E (0) from hex 1 (kills E)
  have h3 : enabledE range2ExileBoard s2 (.atk 0 0) := by
    refine ⟨1, by simp [s2, applyE], by simp [s2, s1, applyE, startE, range2ExileBoard], ?_,
      by simp [s2, s1, applyE, startE], rfl, by simp [range2ExileBoard]⟩
    intro d hd; simp [range2ExileBoard] at hd
  refine .step (.atk 0 0) h3 ?_
  let s3 := applyE range2ExileBoard s2 (.atk 0 0)
  -- Step 4: L (0) exiles from hex 1
  have h4 : enabledE range2ExileBoard s3 (.exile 0) :=
    ⟨rfl, rfl, rfl, by simp [s3, s2, applyE]⟩
  refine .step (.exile 0) h4 ?_
  refine .done (Or.inr ⟨?_, ?_⟩)
  · intro u; fin_cases u <;> simp [applyE, startE, range2ExileBoard]
  · intro e _; fin_cases e; simp [applyE, startE, range2ExileBoard]

/-- The old `move_dest_opt`-only closure computes `C_old = {0}` (omitting `Z = 1`!). -/
theorem range2ExileBoard_old_closure :
    oldDynCombatClosureE range2ExileBoard = {(0 : Fin 2)} := by
  decide

/-- The generalized `atkHexes` closure promotes `Z = 1` into `C_new = {0, 1}`! -/
theorem range2ExileBoard_new_closure :
    dynCombatClosureE range2ExileBoard = {(0 : Fin 2), (1 : Fin 2)} := by
  decide

/-- Invariant proving `nullOutsideE range2ExileBoard {0}` (which forces `Z` to stay at `1`) is UNREALIZABLE:
`Z` stays permanently at `1`, `L` can never move to `1`, and `E` remains alive forever. -/
private def range2BlockedInv (s : ExileBoardSt (Fin 2) (Fin 1) (Fin 4)) : Prop :=
  s.pos 1 = some 1 ∧ s.pos 0 ≠ some 1 ∧ (0 : Fin 1) ∉ s.dead

private theorem range2BlockedInv_step {s : ExileBoardSt (Fin 2) (Fin 1) (Fin 4)}
    (hinv : range2BlockedInv s) {a : ExileAct (Fin 2) (Fin 1) (Fin 4)}
    (ha : enabledE (nullOutsideE range2ExileBoard {(0 : Fin 2)}) s a) :
    range2BlockedInv (applyE (nullOutsideE range2ExileBoard {(0 : Fin 2)}) s a) := by
  obtain ⟨hp1, hp0, hnd⟩ := hinv
  cases a with
  | move u h =>
    obtain ⟨⟨c, hpos, hne⟩, _, _, hru, hfree, hdest⟩ := ha
    fin_cases u
    · -- L (0) tries to move to `h`: reach allows only `0` or `1`; `1` is occupied by Z; `0` is `c`
      have hh : h = 0 ∨ h = 1 := by
        fin_cases h <;> simp_all [nullOutsideE, withDestE, range2ExileBoard]
      rcases hh with rfl | rfl
      · -- Could L have moved to 0? Only if `c ≠ 0` — wait: `s.pos 0 = some c`, if `c = 0` then `hne` fails;
        -- if `c ≠ 0`, since `pos 0` is `0` or `none`, we'd need `pos 0 = some 0` or `none`.
        -- Wait: we didn't include `pos 0 ≠ some 2 ∧ pos 0 ≠ some 3`, so even simpler: `h = 0` still has `pos 0 ≠ some 1`!
        refine ⟨by simp [applyE, hp1], by simp [applyE], hnd⟩
      · exact absurd hp1 (hfree 1)
    · -- Z (1) has `dest = some 1` and `s.pos 1 = some 1`, so `h = 1 = c`, contradicting `h ≠ c`!
      have hd1 : h = 1 := hdest 1 (by simp [nullOutsideE, withDestE, range2ExileBoard])
      have hpos1 : s.pos 1 = some c := hpos
      rw [hp1] at hpos1; cases hpos1
      exact absurd hd1 hne
  | cycle S =>
    obtain ⟨⟨u, huS⟩, hS, _, _⟩ := ha
    obtain ⟨d, hdu, hne, _, _, _⟩ := hS u huS
    fin_cases u
    · simp [nullOutsideE, withDestE, range2ExileBoard] at hdu
    · simp [nullOutsideE, withDestE, range2ExileBoard] at hdu
      exact absurd hdu.symm hne
  | atk u e =>
    obtain ⟨h, hpos, _, _, _, _, hdmg⟩ := ha
    fin_cases u
    · have hh1 : h = 1 := by
        by_contra hne
        simp [nullOutsideE, withDestE, range2ExileBoard, hne] at hdmg
      exact absurd (hh1 ▸ hpos) hp0
    · simp [nullOutsideE, withDestE, range2ExileBoard] at hdmg
  | exile u =>
    obtain ⟨_, _, hdu, _⟩ := ha
    fin_cases u
    · exact ⟨by simp [applyE, hp1], by simp [applyE], hnd⟩
    · simp [nullOutsideE, withDestE, range2ExileBoard] at hdu

private theorem range2_null_old_not_realizable :
    ¬ RealizableE (nullOutsideE range2ExileBoard {(0 : Fin 2)}) := by
  intro hr
  have hinv0 : range2BlockedInv (startE (nullOutsideE range2ExileBoard {(0 : Fin 2)})) :=
    ⟨by simp [startE, nullOutsideE, withDestE, range2ExileBoard],
     by simp [startE, nullOutsideE, withDestE, range2ExileBoard],
     by simp [startE]⟩
  suffices ∀ s, ReachE (nullOutsideE range2ExileBoard {(0 : Fin 2)}) s → range2BlockedInv s → False from
    this _ hr hinv0
  intro s h
  induction h with
  | done hg =>
    intro hinv
    rcases hg with ⟨e, _, hne⟩ | ⟨_, hk⟩
    · simp [nullOutsideE, withDestE, range2ExileBoard] at hne
    · exact hinv.2.2 (hk 0 rfl)
  | step a ha _ ih =>
    intro hinv
    exact ih (range2BlockedInv_step hinv ha)

/-- **Counterexample Theorem (`#1377` Root Cause #1):**
For `range >= 2` with `MOVE_EXILE`, the old `move_dest_opt`-only dynamic closure is **unsound**:
1. `range2ExileBoard` IS legally realizable.
2. Under the old closure (`C_old = {L}`), `nullOutsideE` (forcing `Z` to stay) is **UNREALIZABLE**!
3. Under the generalized `atkHexes` closure (`C_new = {L, Z}`), `CombatSetE` holds and `nullOutsideE` IS realizable! -/
theorem range2_exile_old_closure_unsound :
    RealizableE range2ExileBoard ∧
    ¬ RealizableE (nullOutsideE range2ExileBoard (oldDynCombatClosureE range2ExileBoard)) ∧
    CombatSetE range2ExileBoard (dynCombatClosureE range2ExileBoard) ∧
    RealizableE (nullOutsideE range2ExileBoard (dynCombatClosureE range2ExileBoard)) := by
  refine ⟨range2ExileBoard_realizable, ?_, ?_, ?_⟩
  · rw [range2ExileBoard_old_closure]
    exact range2_null_old_not_realizable
  · exact dynCombatClosureE_is_combatSet range2ExileBoard (fun _ _ _ => ⟨rfl, rfl⟩)
  · have hC := dynCombatClosureE_is_combatSet range2ExileBoard (fun _ _ _ => ⟨rfl, rfl⟩)
    exact (null_completion_of_realizable_exile hC range2ExileBoard_realizable).toReachE

end ExileCombatSplit

end Minions.CombatSplit
