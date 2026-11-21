import Mathlib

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

end Minions.CombatSplit
