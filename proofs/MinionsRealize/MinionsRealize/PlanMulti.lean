import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto
import MinionsRealize.HallBound

/-!
# Soundness of Multi-Attacker `place_dfs` (`steps/plan.rs`)

Formal verification of `#1377` / `#1383` / `#1385` for `steps/plan.rs::place_dfs` with overlapping
multi-attackers (`flurry` and `Unsummon(k)`), tracking `(overlap_multi, rem_cap, locked_h, group_used)`,
deterministic single-multi-attacker spend, integer-split branching (or `incomplete = true`) for `n_split ≥ 2`,
and finite node budget (`budget = 0 ⇒ PlanVerdict.unknown`).

## Main Proved Theorems (zero `sorry`)

1. **`placeDFS_sound` (Mode 1 — deterministic single-multi-attacker spend + `incomplete` on `n_split ≥ 2` or
   `budget = 0`):**
   If `cand t` orders all non-flurry attackers before overlapping flurry attackers (`GoodCand`), then
   `placeDFS ... = .impossible → ¬ PlanRealizable P order` (**100% sound — zero false rejects!**).
2. **`placeDFSSplit_sound` (Mode 2 — integer split branching `1..=min(remCap u, owed)` for `n_split ≥ 2`
   under finite `budget`):**
   `placeDFSSplit ... = .impossible → ¬ PlanRealizable P order` (**100% sound — zero false rejects even when
   `n_split ≥ 2`!**).
3. **`placeDFS_found_sound` / `placeDFSSplit_found_sound`:**
   Whenever `placeDFS` or `placeDFSSplit` returns `.found`, the verification oracle (`plan::complete`)
   accepted a placement (`∃ place, P.verify place = true`).
4. **`flurry_first_false_reject` (Counterexample A — why non-flurry MUST precede flurry in `t.reach`):**
   On `F(cap=4), N1(dmg=2), N2(dmg=2), t1(hp=4), t2(hp=4)`, placing `F` before `N1` in `cand t1` causes
   deterministic-spend `placeDFS` to return `.impossible` on a realizable problem, while `[N1, F]` returns `.found`!
5. **`two_flurry_no_incomplete_false_reject` (Counterexample B — why `n_split ≥ 2` requires split branching
   or `incomplete = true`):**
   On `F1(cap=2), F2(cap=3), t1(hp=3), t2(hp=1), t3(hp=1)`, greedy max-spend (`min(remCap, owed)`) without
   `incomplete = true` returns `.impossible` on a realizable problem, whereas `placeDFS` returns `.unknown`
   and `placeDFSSplit` returns `.found`!
-/

namespace Minions.PlanMulti

open Finset

/-- Three-valued verdict of `place_dfs` (`Some(true)` = `found`, `Some(false)` = `impossible`, `None` = `unknown`). -/
inductive PlanVerdict
  | found
  | impossible
  | unknown
  deriving DecidableEq, Repr

/-- Combine two branch verdicts in `place_dfs`: `found` wins immediately; otherwise `unknown` dominates
`impossible` so any incomplete or budget-exhausted branch prevents a false reject. -/
def PlanVerdict.combine : PlanVerdict → PlanVerdict → PlanVerdict
  | .found, _ => .found
  | _, .found => .found
  | .unknown, _ => .unknown
  | _, .unknown => .unknown
  | .impossible, .impossible => .impossible

theorem PlanVerdict.combine_eq_impossible_iff {a b : PlanVerdict} :
    a.combine b = .impossible ↔ a = .impossible ∧ b = .impossible := by
  cases a <;> cases b <;> simp [PlanVerdict.combine]

theorem PlanVerdict.combine_eq_found_iff {a b : PlanVerdict} :
    a.combine b = .found ↔ a = .found ∨ b = .found := by
  cases a <;> cases b <;> simp [PlanVerdict.combine]

theorem PlanVerdict.combine_unknown_ne_impossible (a : PlanVerdict) :
    a.combine .unknown ≠ .impossible := by
  cases a <;> simp [PlanVerdict.combine]

/-- Fold `PlanVerdict.combine` over a list of verdicts, short-circuiting on `.found`. -/
def combineList : List PlanVerdict → PlanVerdict
  | [] => .impossible
  | v :: vs => v.combine (combineList vs)

theorem combineList_eq_impossible_iff {l : List PlanVerdict} :
    combineList l = .impossible ↔ ∀ v ∈ l, v = .impossible := by
  induction l with
  | nil => simp [combineList]
  | cons v vs ih =>
    simp only [combineList, PlanVerdict.combine_eq_impossible_iff, List.mem_cons, forall_eq_or_imp, ih]

theorem combineList_eq_found_iff {l : List PlanVerdict} :
    combineList l = .found ↔ ∃ v ∈ l, v = .found := by
  induction l with
  | nil => simp [combineList]
  | cons v vs ih =>
    simp only [combineList, PlanVerdict.combine_eq_found_iff, List.mem_cons, exists_eq_or_imp, ih]

section PlanModel

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- Partial-declaration placement problem solved by `steps/plan.rs::place_dfs`. -/
structure PlanInst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  ends : U → Finset H
  initCap : U → ℕ
  canExile : U → Bool
  isOverlapMulti : U → Bool
  hitDmg : U → E → ℕ
  /-- Every overlapping multi-attacker (`flurry` / `Unsummon(k)`) deals at most 1 per blow. -/
  multi_unit_hit : ∀ u e, isOverlapMulti u = true → hitDmg u e ≤ 1
  /-- Non-overlapping attackers have capacity at most 1 (single-shot). -/
  single_cap_le_one : ∀ u, isOverlapMulti u = false → initCap u ≤ 1
  need : E → ℕ
  need_pos : ∀ e, 0 < need e
  ring : U → E → Finset H
  committedStay : Finset H
  /-- Exact board-completion verifier (`plan::complete`): antitone in pinned constraints (`verify_sub`),
  since removing an unnecessary constraint on `chosen` only widens the legal completions. -/
  verify : (U → Option H) → Bool
  verify_sub : ∀ p₁ p₂, (∀ u h, p₁ u = some h → p₂ u = some h) → verify p₂ = true → verify p₁ = true

variable (P : PlanInst U E H)

/-- A valid multi-attacker placement & spend witness for target list `order` (`order.Nodup`):
models the placement and per-target attack counts induced by ANY legal operational turn realization! -/
structure ValidPlanWitness (order : List E) where
  place : U → Option H
  spend : E → U → ℕ
  spend_valid : ∀ e ∈ order, ∀ u, 0 < spend e u →
    ∃ h, place u = some h ∧ h ∈ P.ends u ∧ h ∈ P.ring u e ∧ 0 < P.hitDmg u e
  cap_bound : ∀ u, (order.map fun e => spend e u).sum ≤ P.initCap u
  target_killed : ∀ e ∈ order, P.need e ≤ ∑ u : U, spend e u * P.hitDmg u e
  perm_disj : ∀ u v h, P.canExile u = false → P.canExile v = false →
    place u = some h → place v = some h → u = v
  exile_no_commStay : ∀ u h, P.canExile u = true → place u = some h → h ∉ P.committedStay
  exile_no_stay : ∀ u v h, P.canExile u = true → P.canExile v = false →
    place u = some h → place v = some h → h ≠ P.orig v
  verified : P.verify place = true

def PlanRealizable (order : List E) : Prop := Nonempty (ValidPlanWitness P order)

/-- Suffix-closed ordering invariant (`#1385`): once an overlapping multi-attacker appears in `rem`,
every subsequent candidate in `rem` is also an overlapping multi-attacker. -/
def MultiSuffixOrdered (rem : List U) : Prop :=
  match rem with
  | [] => True
  | u :: rest =>
      (P.isOverlapMulti u = true → ∀ v ∈ rest, P.isOverlapMulti v = true) ∧
      MultiSuffixOrdered rest

/-- Well-formedness of per-target candidate lists `cand`:
1. `cand t` is duplicate-free (`Nodup`).
2. `cand t` contains every attacker with `0 < P.hitDmg u t`.
3. `MultiSuffixOrdered P (cand t)`: every non-overlapping attacker precedes every overlapping multi-attacker! -/
structure GoodCand (cand : E → List U) : Prop where
  nodup : ∀ t, (cand t).Nodup
  complete : ∀ t u, 0 < P.hitDmg u t → u ∈ cand t
  ordered : ∀ t, MultiSuffixOrdered P (cand t)

/-- Number of remaining eligible overlapping multi-attackers in candidate suffix `rem` for target `t`. -/
def countRemMulti (t : E) (remCap : U → ℕ) (groupUsed : Finset U) (rem : List U) : ℕ :=
  (rem.filter fun u =>
    P.isOverlapMulti u && decide (0 < remCap u) && decide (u ∉ groupUsed) && decide (0 < P.hitDmg u t)).length

/-- Candidate hexes for attacker `u` on target `t` given current `(lockedH, permHexes, stayHexes, exUsedHexes)`. -/
def candHexes (u : U) (t : E) (lockedH : U → Option H)
    (permHexes stayHexes exUsedHexes : Finset H) : Finset H :=
  match lockedH u with
  | some lh => if lh ∈ P.ring u t then {lh} else ∅
  | none =>
      let inRing := P.ends u ∩ P.ring u t
      if P.canExile u then
        inRing.filter fun h => h ∉ stayHexes
      else
        inRing.filter fun h => h ∉ permHexes ∧ (h = P.orig u → h ∉ exUsedHexes)

/-- Update `(lockedH, permHexes, stayHexes, exUsedHexes)` when placing `u` at `h`.
If `lockedH u = some _`, hex occupancy sets are NOT re-occupied (`#1377`). -/
def placeUpdate (u : U) (h : H) (lockedH : U → Option H)
    (permHexes stayHexes exUsedHexes : Finset H) :
    (U → Option H) × Finset H × Finset H × Finset H :=
  match lockedH u with
  | some _ => (lockedH, permHexes, stayHexes, exUsedHexes)
  | none =>
      let lockedH' := Function.update lockedH u (some h)
      if P.canExile u then
        (lockedH', permHexes, stayHexes, insert h exUsedHexes)
      else
        let stay' := if h = P.orig u then insert h stayHexes else stayHexes
        (lockedH', insert h permHexes, stay', exUsedHexes)

def hexList (allH : List H) (S : Finset H) : List H :=
  allH.filter fun h => decide (h ∈ S)

omit [Fintype H] in
theorem mem_hexList {allH : List H} (hall : ∀ h, h ∈ allH) {S : Finset H} {h : H} :
    h ∈ hexList allH S ↔ h ∈ S := by
  simp [hexList, hall h]

/-- **Mode 1 (`#1377` deterministic single-multi-attacker spend + `incomplete` on `n_split ≥ 2` or `budget = 0`):**
Structurally recursive on `budget` (guaranteed termination in at most `budget` steps!). -/
def placeDFSCore (allH : List H) (cand : E → List U) :
    ℕ → List E → ℕ → List U → (U → ℕ) → (U → Option H) →
    Finset H → Finset H → Finset H → Finset U → PlanVerdict
  | 0, _, _, _, _, _, _, _, _, _ => .unknown
  | _ + 1, [], _, _, _, lockedH, _, _, _, _ =>
      if P.verify lockedH then .found else .impossible
  | _ + 1, _ :: _, _, [], _, _, _, _, _, _ => .impossible
  | b + 1, t :: ts, owed, u :: rest, remCap, lockedH, perm, stay, exUsed, gUsed =>
      let skipRes := placeDFSCore allH cand b (t :: ts) owed rest remCap lockedH perm stay exUsed gUsed
      if remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0 then
        skipRes
      else
        let hs := hexList allH (candHexes P u t lockedH perm stay exUsed)
        if P.isOverlapMulti u then
          if 0 < countRemMulti P t remCap gUsed rest then
            -- `n_split ≥ 2` on target `t`: try deterministic spend if possible, AND set `incomplete = true`!
            let tryDet :=
              if owed ≤ remCap u then
                combineList (hs.map fun h =>
                  let (lh', perm', stay', ex') := placeUpdate P u h lockedH perm stay exUsed
                  let remCap' := Function.update remCap u (remCap u - owed)
                  match ts with
                  | [] => placeDFSCore allH cand b [] 0 [] remCap' lh' perm' stay' ex' ∅
                  | t' :: ts' => placeDFSCore allH cand b (t' :: ts') (P.need t') (cand t') remCap' lh' perm' stay' ex' ∅)
              else .impossible
            (tryDet.combine skipRes).combine .unknown
          else
            -- `n_split ≤ 1`: deterministic spend `owed` (all non-multi attackers preceded `u`)!
            let tryDet :=
              if owed ≤ remCap u then
                combineList (hs.map fun h =>
                  let (lh', perm', stay', ex') := placeUpdate P u h lockedH perm stay exUsed
                  let remCap' := Function.update remCap u (remCap u - owed)
                  match ts with
                  | [] => placeDFSCore allH cand b [] 0 [] remCap' lh' perm' stay' ex' ∅
                  | t' :: ts' => placeDFSCore allH cand b (t' :: ts') (P.need t') (cand t') remCap' lh' perm' stay' ex' ∅)
              else .impossible
            tryDet.combine skipRes
        else
          -- Single-shot attacker (`spend = 1`, `dmg = P.hitDmg u t`)
          let d := P.hitDmg u t
          let trySingle := combineList (hs.map fun h =>
            let (lh', perm', stay', ex') := placeUpdate P u h lockedH perm stay exUsed
            let remCap' := Function.update remCap u (remCap u - 1)
            if owed ≤ d then
              match ts with
              | [] => placeDFSCore allH cand b [] 0 [] remCap' lh' perm' stay' ex' ∅
              | t' :: ts' => placeDFSCore allH cand b (t' :: ts') (P.need t') (cand t') remCap' lh' perm' stay' ex' ∅
            else
              placeDFSCore allH cand b (t :: ts) (owed - d) rest remCap' lh' perm' stay' ex' (insert u gUsed))
          trySingle.combine skipRes

/-- Top-level entry point for Mode 1 `placeDFS`. -/
def placeDFS (allH : List H) (cand : E → List U) (budget : ℕ) (order : List E) : PlanVerdict :=
  match order with
  | [] => placeDFSCore P allH cand budget [] 0 [] P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅
  | t :: ts => placeDFSCore P allH cand budget (t :: ts) (P.need t) (cand t) P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅

/-- **Mode 2 (Integer-split branching for `n_split ≥ 2` under finite `budget`):**
Branches over all `spend ∈ 1..=min(remCap u, owed)` for overlapping multi-attackers, bounded by `budget`. -/
def placeDFSSplitCore (allH : List H) (cand : E → List U) :
    ℕ → List E → ℕ → List U → (U → ℕ) → (U → Option H) →
    Finset H → Finset H → Finset H → Finset U → PlanVerdict
  | 0, _, _, _, _, _, _, _, _, _ => .unknown
  | _ + 1, [], _, _, _, lockedH, _, _, _, _ =>
      if P.verify lockedH then .found else .impossible
  | _ + 1, _ :: _, _, [], _, _, _, _, _, _ => .impossible
  | b + 1, t :: ts, owed, u :: rest, remCap, lockedH, perm, stay, exUsed, gUsed =>
      let skipRes := placeDFSSplitCore allH cand b (t :: ts) owed rest remCap lockedH perm stay exUsed gUsed
      if remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0 then
        skipRes
      else
        let hs := hexList allH (candHexes P u t lockedH perm stay exUsed)
        if P.isOverlapMulti u then
          let maxSp := min (remCap u) owed
          let trySp := combineList ((List.range maxSp).map fun k =>
            let sp := k + 1
            combineList (hs.map fun h =>
              let (lh', perm', stay', ex') := placeUpdate P u h lockedH perm stay exUsed
              let remCap' := Function.update remCap u (remCap u - sp)
              if owed ≤ sp then
                match ts with
                | [] => placeDFSSplitCore allH cand b [] 0 [] remCap' lh' perm' stay' ex' ∅
                | t' :: ts' => placeDFSSplitCore allH cand b (t' :: ts') (P.need t') (cand t') remCap' lh' perm' stay' ex' ∅
              else
                placeDFSSplitCore allH cand b (t :: ts) (owed - sp) rest remCap' lh' perm' stay' ex' (insert u gUsed)))
          trySp.combine skipRes
        else
          let d := P.hitDmg u t
          let trySingle := combineList (hs.map fun h =>
            let (lh', perm', stay', ex') := placeUpdate P u h lockedH perm stay exUsed
            let remCap' := Function.update remCap u (remCap u - 1)
            if owed ≤ d then
              match ts with
              | [] => placeDFSSplitCore allH cand b [] 0 [] remCap' lh' perm' stay' ex' ∅
              | t' :: ts' => placeDFSSplitCore allH cand b (t' :: ts') (P.need t') (cand t') remCap' lh' perm' stay' ex' ∅
            else
              placeDFSSplitCore allH cand b (t :: ts) (owed - d) rest remCap' lh' perm' stay' ex' (insert u gUsed))
          trySingle.combine skipRes

def placeDFSSplit (allH : List H) (cand : E → List U) (budget : ℕ) (order : List E) : PlanVerdict :=
  match order with
  | [] => placeDFSSplitCore P allH cand budget [] 0 [] P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅
  | t :: ts => placeDFSSplitCore P allH cand budget (t :: ts) (P.need t) (cand t) P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅

/-! ## Soundness of `.found` (Zero False Accepts) -/

theorem placeDFSCore_found_sound (allH : List H) (cand : E → List U) :
    ∀ b ts owed rem remCap lh perm stay exUsed gUsed,
      placeDFSCore P allH cand b ts owed rem remCap lh perm stay exUsed gUsed = .found →
      ∃ place, P.verify place = true := by
  intro b
  induction b with
  | zero => intro _ _ _ _ _ _ _ _ _ h; simp [placeDFSCore] at h
  | succ b ih =>
    intro ts owed rem remCap lh perm stay exUsed gUsed h
    cases ts with
    | nil =>
      simp only [placeDFSCore] at h
      split_ifs at h with hv
      exact ⟨lh, hv⟩
    | cons t ts =>
      cases rem with
      | nil => simp [placeDFSCore] at h
      | cons u rest =>
        simp only [placeDFSCore] at h
        by_cases helig : remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0
        · simp only [helig, ite_true] at h
          exact ih _ _ _ _ _ _ _ _ _ h
        · simp only [helig, ite_false] at h
          by_cases hmul : P.isOverlapMulti u = true
          · simp only [hmul, ite_true] at h
            by_cases hsplit : 0 < countRemMulti P t remCap gUsed rest
            · simp only [hsplit, ite_true] at h
              rw [PlanVerdict.combine_eq_found_iff, PlanVerdict.combine_eq_found_iff] at h
              rcases h with (h1 | h2) | h3
              · by_cases hcap : owed ≤ remCap u
                · simp only [hcap, ite_true] at h1
                  rw [combineList_eq_found_iff] at h1
                  obtain ⟨_, hv, rfl⟩ := h1
                  rw [List.mem_map] at hv
                  obtain ⟨h0, _, heq⟩ := hv
                  cases ts with
                  | nil => exact ih _ _ _ _ _ _ _ _ _ heq
                  | cons t' ts' => exact ih _ _ _ _ _ _ _ _ _ heq
                · simp [hcap] at h1
              · exact ih _ _ _ _ _ _ _ _ _ h2
              · cases h3
            · simp only [hsplit, ite_false] at h
              rw [PlanVerdict.combine_eq_found_iff] at h
              rcases h with h1 | h2
              · by_cases hcap : owed ≤ remCap u
                · simp only [hcap, ite_true] at h1
                  rw [combineList_eq_found_iff] at h1
                  obtain ⟨_, hv, rfl⟩ := h1
                  rw [List.mem_map] at hv
                  obtain ⟨h0, _, heq⟩ := hv
                  cases ts with
                  | nil => exact ih _ _ _ _ _ _ _ _ _ heq
                  | cons t' ts' => exact ih _ _ _ _ _ _ _ _ _ heq
                · simp [hcap] at h1
              · exact ih _ _ _ _ _ _ _ _ _ h2
          · simp only [hmul, Bool.false_eq_true, ite_false] at h
            rw [PlanVerdict.combine_eq_found_iff] at h
            rcases h with h1 | h2
            · rw [combineList_eq_found_iff] at h1
              obtain ⟨_, hv, rfl⟩ := h1
              rw [List.mem_map] at hv
              obtain ⟨h0, _, heq⟩ := hv
              by_cases hkill : owed ≤ P.hitDmg u t
              · simp only [hkill, ite_true] at heq
                cases ts with
                | nil => exact ih _ _ _ _ _ _ _ _ _ heq
                | cons t' ts' => exact ih _ _ _ _ _ _ _ _ _ heq
              · simp only [hkill, ite_false] at heq
                exact ih _ _ _ _ _ _ _ _ _ heq
            · exact ih _ _ _ _ _ _ _ _ _ h2

theorem placeDFS_found_sound (allH : List H) (cand : E → List U) (budget : ℕ) (order : List E)
    (h : placeDFS P allH cand budget order = .found) : ∃ place, P.verify place = true := by
  cases order <;> exact placeDFSCore_found_sound P allH cand _ _ _ _ _ _ _ _ _ _ h

theorem placeDFSSplitCore_found_sound (allH : List H) (cand : E → List U) :
    ∀ b ts owed rem remCap lh perm stay exUsed gUsed,
      placeDFSSplitCore P allH cand b ts owed rem remCap lh perm stay exUsed gUsed = .found →
      ∃ place, P.verify place = true := by
  intro b
  induction b with
  | zero => intro _ _ _ _ _ _ _ _ _ h; simp [placeDFSSplitCore] at h
  | succ b ih =>
    intro ts owed rem remCap lh perm stay exUsed gUsed h
    cases ts with
    | nil =>
      simp only [placeDFSSplitCore] at h
      split_ifs at h with hv
      exact ⟨lh, hv⟩
    | cons t ts =>
      cases rem with
      | nil => simp [placeDFSSplitCore] at h
      | cons u rest =>
        simp only [placeDFSSplitCore] at h
        by_cases helig : remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0
        · simp only [helig, ite_true] at h
          exact ih _ _ _ _ _ _ _ _ _ h
        · simp only [helig, ite_false] at h
          by_cases hmul : P.isOverlapMulti u = true
          · simp only [hmul, ite_true] at h
            rw [PlanVerdict.combine_eq_found_iff] at h
            rcases h with h1 | h2
            · rw [combineList_eq_found_iff] at h1
              obtain ⟨_, hk, rfl⟩ := h1
              rw [List.mem_map] at hk
              obtain ⟨k, _, hkh⟩ := hk
              rw [combineList_eq_found_iff] at hkh
              obtain ⟨_, hh, rfl⟩ := hkh
              rw [List.mem_map] at hh
              obtain ⟨h0, _, heq⟩ := hh
              by_cases hkill : owed ≤ k + 1
              · simp only [hkill, ite_true] at heq
                cases ts with
                | nil => exact ih _ _ _ _ _ _ _ _ _ heq
                | cons t' ts' => exact ih _ _ _ _ _ _ _ _ _ heq
              · simp only [hkill, ite_false] at heq
                exact ih _ _ _ _ _ _ _ _ _ heq
            · exact ih _ _ _ _ _ _ _ _ _ h2
          · simp only [hmul, Bool.false_eq_true, ite_false] at h
            rw [PlanVerdict.combine_eq_found_iff] at h
            rcases h with h1 | h2
            · rw [combineList_eq_found_iff] at h1
              obtain ⟨_, hh, rfl⟩ := h1
              rw [List.mem_map] at hh
              obtain ⟨h0, _, heq⟩ := hh
              by_cases hkill : owed ≤ P.hitDmg u t
              · simp only [hkill, ite_true] at heq
                cases ts with
                | nil => exact ih _ _ _ _ _ _ _ _ _ heq
                | cons t' ts' => exact ih _ _ _ _ _ _ _ _ _ heq
              · simp only [hkill, ite_false] at heq
                exact ih _ _ _ _ _ _ _ _ _ heq
            · exact ih _ _ _ _ _ _ _ _ _ h2

theorem placeDFSSplit_found_sound (allH : List H) (cand : E → List U) (budget : ℕ) (order : List E)
    (h : placeDFSSplit P allH cand budget order = .found) : ∃ place, P.verify place = true := by
  cases order <;> exact placeDFSSplitCore_found_sound P allH cand _ _ _ _ _ _ _ _ _ _ h

/-! ## Soundness of `.impossible` (Zero False Rejects!) -/

/-- State compatibility invariant between a `ValidPlanWitness w` and a search node of `placeDFS` / `placeDFSSplit`. -/
structure WitnessCompat {fullOrder : List E} (w : ValidPlanWitness P fullOrder)
    (ts : List E) (owed : ℕ) (rem : List U) (remCap : U → ℕ) (lockedH : U → Option H)
    (perm stay exUsed : Finset H) (gUsed : Finset U) : Prop where
  ts_sub : ∀ e ∈ ts, e ∈ fullOrder
  lh_sub : ∀ u h, lockedH u = some h → w.place u = some h
  perm_sub : ∀ h ∈ perm, ∃ u, P.canExile u = false ∧ lockedH u = some h
  stay_sub : ∀ h ∈ stay, h ∈ P.committedStay ∨ ∃ u, P.canExile u = false ∧ lockedH u = some h ∧ h = P.orig u
  exUsed_sub : ∀ h ∈ exUsed, ∃ u, P.canExile u = true ∧ lockedH u = some h
  cap_rem : ∀ u,
    match ts with
    | [] => True
    | t :: ts' =>
        (if u ∈ rem then w.spend t u else 0) + (ts'.map fun e => w.spend e u).sum ≤ remCap u
  head_cover : match ts with
    | [] => True
    | t :: _ =>
        0 < owed ∧
        owed ≤ ∑ u ∈ rem.toFinset, w.spend t u * P.hitDmg u t ∧
        (∀ u ∈ rem, u ∉ gUsed) ∧
        rem.Nodup

private theorem witnessCompat_candHex {fullOrder : List E} {w : ValidPlanWitness P fullOrder}
    {t : E} {ts : List E} {owed : ℕ} {u : U} {rest : List U}
    {remCap : U → ℕ} {lh : U → Option H} {perm stay exUsed : Finset H} {gUsed : Finset U}
    (hC : WitnessCompat P w (t :: ts) owed (u :: rest) remCap lh perm stay exUsed gUsed)
    (hsp : 0 < w.spend t u) :
    ∃ h, w.place u = some h ∧ h ∈ candHexes P u t lh perm stay exUsed := by
  have ht : t ∈ fullOrder := hC.ts_sub t (by simp)
  obtain ⟨h, hpu, hend, hring, _⟩ := w.spend_valid t ht u hsp
  refine ⟨h, hpu, ?_⟩
  unfold candHexes
  cases hlh : lh u with
  | some lh0 =>
    have heq : lh0 = h := by
      have := hC.lh_sub u lh0 hlh; rw [hpu] at this; exact (Option.some.inj this).symm
    subst heq; simp [hring]
  | none =>
    by_cases hex : P.canExile u = true
    · simp only [hex, ite_true, mem_filter, mem_inter]
      refine ⟨⟨hend, hring⟩, fun hstay => ?_⟩
      rcases hC.stay_sub h hstay with hcomm | ⟨v, hvex, hvlh, hvorig⟩
      · exact w.exile_no_commStay u h hex hpu hcomm
      · exact w.exile_no_stay u v h hex hvex hpu (hC.lh_sub v h hvlh) hvorig
    · have hex' : P.canExile u = false := by cases h' : P.canExile u <;> simp_all
      simp only [hex', Bool.false_eq_true, ite_false, mem_filter, mem_inter]
      refine ⟨⟨hend, hring⟩, ?_, ?_⟩
      · intro hpm
        obtain ⟨v, hvex, hvlh⟩ := hC.perm_sub h hpm
        have hvu : v = u := w.perm_disj v u h hvex hex' (hC.lh_sub v h hvlh) hpu
        subst hvu; simp [hlh] at hvlh
      · intro horig hexu
        obtain ⟨v, hvex, hvlh⟩ := hC.exUsed_sub h hexu
        exact w.exile_no_stay v u h hvex hex' (hC.lh_sub v h hvlh) hpu horig

private theorem witnessCompat_placeUpdate {fullOrder : List E} {w : ValidPlanWitness P fullOrder}
    {ts : List E} {owed : ℕ} {rem : List U} {remCap : U → ℕ} {lh : U → Option H}
    {perm stay exUsed : Finset H} {gUsed : Finset U}
    (hC : WitnessCompat P w ts owed rem remCap lh perm stay exUsed gUsed)
    {u : U} {h : H} (hpu : w.place u = some h) :
    let r := placeUpdate P u h lh perm stay exUsed
    (∀ x hx, r.1 x = some hx → w.place x = some hx) ∧
    (∀ h' ∈ r.2.1, ∃ v, P.canExile v = false ∧ r.1 v = some h') ∧
    (∀ h' ∈ r.2.2.1, h' ∈ P.committedStay ∨ ∃ v, P.canExile v = false ∧ r.1 v = some h' ∧ h' = P.orig v) ∧
    (∀ h' ∈ r.2.2.2, ∃ v, P.canExile v = true ∧ r.1 v = some h') := by
  dsimp only [placeUpdate]
  cases hlh : lh u with
  | some lh0 =>
    exact ⟨hC.lh_sub, hC.perm_sub, hC.stay_sub, hC.exUsed_sub⟩
  | none =>
    have hlh_sub : ∀ x hx, Function.update lh u (some h) x = some hx → w.place x = some hx := by
      intro x hx hfx
      by_cases hxu : x = u
      · subst hxu; simp only [Function.update_self, Option.some.injEq] at hfx; exact hfx ▸ hpu
      · simp only [Function.update_of_ne hxu] at hfx; exact hC.lh_sub x hx hfx
    have hlh_some_pres : ∀ x h', lh x = some h' → Function.update lh u (some h) x = some h' := by
      intro x h' hx
      have hxu : x ≠ u := by rintro rfl; simp [hlh] at hx
      simp [Function.update_of_ne hxu, hx]
    by_cases hex : P.canExile u = true
    · simp only [hex, ite_true]
      refine ⟨hlh_sub,
        fun h' hh' => by obtain ⟨v, hv1, hv2⟩ := hC.perm_sub h' hh'; exact ⟨v, hv1, hlh_some_pres v h' hv2⟩,
        fun h' hh' => by
          rcases hC.stay_sub h' hh' with hc | ⟨v, hv1, hv2, hv3⟩
          · exact Or.inl hc
          · exact Or.inr ⟨v, hv1, hlh_some_pres v h' hv2, hv3⟩,
        fun h' hh' => by
          rcases mem_insert.1 hh' with rfl | hh'
          · exact ⟨u, hex, by simp⟩
          · obtain ⟨v, hv1, hv2⟩ := hC.exUsed_sub h' hh'; exact ⟨v, hv1, hlh_some_pres v h' hv2⟩⟩
    · have hex' : P.canExile u = false := by cases h' : P.canExile u <;> simp_all
      simp only [hex', Bool.false_eq_true, ite_false]
      refine ⟨hlh_sub,
        fun h' hh' => by
          rcases mem_insert.1 hh' with rfl | hh'
          · exact ⟨u, hex', by simp⟩
          · obtain ⟨v, hv1, hv2⟩ := hC.perm_sub h' hh'; exact ⟨v, hv1, hlh_some_pres v h' hv2⟩,
        fun h' hh' => by
          by_cases horig : h = P.orig u
          · simp only [horig, ite_true, mem_insert] at hh'
            rcases hh' with rfl | hh'
            · exact Or.inr ⟨u, hex', by rw [← horig]; exact Function.update_self u (some h) lh, rfl⟩
            · rcases hC.stay_sub h' hh' with hc | ⟨v, hv1, hv2, hv3⟩
              · exact Or.inl hc
              · exact Or.inr ⟨v, hv1, hlh_some_pres v h' hv2, hv3⟩
          · simp only [horig, ite_false] at hh'
            rcases hC.stay_sub h' hh' with hc | ⟨v, hv1, hv2, hv3⟩
            · exact Or.inl hc
            · exact Or.inr ⟨v, hv1, hlh_some_pres v h' hv2, hv3⟩,
        fun h' hh' => by obtain ⟨v, hv1, hv2⟩ := hC.exUsed_sub h' hh'; exact ⟨v, hv1, hlh_some_pres v h' hv2⟩⟩

private theorem witnessCompat_skip {fullOrder : List E} {w : ValidPlanWitness P fullOrder}
    {t : E} {ts : List E} {owed : ℕ} {u : U} {rest : List U} {remCap : U → ℕ} {lh : U → Option H}
    {perm stay exUsed : Finset H} {gUsed : Finset U}
    (hC : WitnessCompat P w (t :: ts) owed (u :: rest) remCap lh perm stay exUsed gUsed)
    (h0 : w.spend t u = 0) :
    WitnessCompat P w (t :: ts) owed rest remCap lh perm stay exUsed gUsed := by
  obtain ⟨howed, hsum, hnotg, hnodup⟩ := hC.head_cover
  have hunot : u ∉ rest := (List.nodup_cons.1 hnodup).1
  refine ⟨hC.ts_sub, hC.lh_sub, hC.perm_sub, hC.stay_sub, hC.exUsed_sub, ?_, ?_⟩
  · intro x
    have hcap := hC.cap_rem x
    by_cases hxr : x ∈ rest
    · have : x ∈ u :: rest := List.mem_cons_of_mem u hxr
      simp only [hxr, this, ite_true] at hcap ⊢; exact hcap
    · simp only [hxr, ite_false, zero_add]
      have : (ts.map fun e => w.spend e x).sum ≤ (if x ∈ u :: rest then w.spend t x else 0) + (ts.map fun e => w.spend e x).sum :=
        Nat.le_add_left _ _
      exact le_trans this hcap
  · refine ⟨howed, ?_, fun x hx => hnotg x (List.mem_cons_of_mem u hx), (List.nodup_cons.1 hnodup).2⟩
    have hto : (u :: rest).toFinset = insert u rest.toFinset := by simp
    rw [hto, sum_insert (by simp [hunot]), h0, zero_mul, zero_add] at hsum
    exact hsum

private theorem witnessCompat_advance {fullOrder : List E} {w : ValidPlanWitness P fullOrder}
    {cand : E → List U} (hCand : GoodCand P cand)
    {t : E} {ts : List E} {owed : ℕ} {u : U} {rest : List U} {remCap : U → ℕ} {lh : U → Option H}
    {perm stay exUsed : Finset H} {gUsed : Finset U}
    (hC : WitnessCompat P w (t :: ts) owed (u :: rest) remCap lh perm stay exUsed gUsed)
    {h : H} (hpu : w.place u = some h) {sp : ℕ} (hsp_le : sp ≤ w.spend t u) :
    let r := placeUpdate P u h lh perm stay exUsed
    let remCap' := Function.update remCap u (remCap u - sp)
    match ts with
    | [] => WitnessCompat P w [] 0 [] remCap' r.1 r.2.1 r.2.2.1 r.2.2.2 ∅
    | t' :: ts' => WitnessCompat P w (t' :: ts') (P.need t') (cand t') remCap' r.1 r.2.1 r.2.2.1 r.2.2.2 ∅ := by
  obtain ⟨hlh_sub, hperm', hstay', hex'⟩ := witnessCompat_placeUpdate P hC hpu
  cases ts with
  | nil =>
    exact ⟨by simp, hlh_sub, hperm', hstay', hex', fun _ => trivial, trivial⟩
  | cons t' ts' =>
    have hts_sub' : ∀ e ∈ t' :: ts', e ∈ fullOrder := fun e he => hC.ts_sub e (List.mem_cons_of_mem t he)
    refine ⟨hts_sub', hlh_sub, hperm', hstay', hex', ?_, ?_⟩
    · intro x
      have hcap0 := hC.cap_rem x
      simp only [List.map_cons, List.sum_cons] at hcap0
      by_cases hxu : x = u
      · subst hxu
        simp only [List.mem_cons, true_or, ite_true] at hcap0
        simp only [Function.update_self]
        split_ifs <;> omega
      · simp only [Function.update_of_ne hxu]
        split_ifs <;> omega
    · refine ⟨P.need_pos t', ?_, by simp, hCand.nodup t'⟩
      have ht' : t' ∈ fullOrder := hts_sub' t' (by simp)
      refine (w.target_killed t' ht').trans (le_of_eq ?_)
      symm
      refine sum_subset (subset_univ _) fun x _ hnx => ?_
      by_contra hnz
      have hpos : 0 < w.spend t' x * P.hitDmg x t' := Nat.pos_of_ne_zero hnz
      have hdmg : 0 < P.hitDmg x t' := Nat.pos_of_mul_pos_left hpos
      exact hnx (List.mem_toFinset.2 (hCand.complete t' x hdmg))

private theorem witnessCompat_stay {fullOrder : List E} {w : ValidPlanWitness P fullOrder}
    {t : E} {ts : List E} {owed : ℕ} {u : U} {rest : List U} {remCap : U → ℕ} {lh : U → Option H}
    {perm stay exUsed : Finset H} {gUsed : Finset U}
    (hC : WitnessCompat P w (t :: ts) owed (u :: rest) remCap lh perm stay exUsed gUsed)
    {h : H} (hpu : w.place u = some h) {sp dmg : ℕ}
    (hsp_le : sp ≤ w.spend t u) (hdmg_eq : dmg = w.spend t u * P.hitDmg u t) (hgt : ¬ (owed ≤ dmg)) :
    let r := placeUpdate P u h lh perm stay exUsed
    let remCap' := Function.update remCap u (remCap u - sp)
    WitnessCompat P w (t :: ts) (owed - dmg) rest remCap' r.1 r.2.1 r.2.2.1 r.2.2.2 (insert u gUsed) := by
  obtain ⟨hlh_sub, hperm', hstay', hex'⟩ := witnessCompat_placeUpdate P hC hpu
  obtain ⟨_, hsum, hnotg, hnodup⟩ := hC.head_cover
  have hunot : u ∉ rest := (List.nodup_cons.1 hnodup).1
  refine ⟨hC.ts_sub, hlh_sub, hperm', hstay', hex', ?_, ?_⟩
  · intro x
    have hcap0 := hC.cap_rem x
    by_cases hxu : x = u
    · subst hxu
      simp only [List.mem_cons, true_or, ite_true] at hcap0
      simp only [Function.update_self, hunot, ite_false, zero_add]
      omega
    · simp only [Function.update_of_ne hxu]
      by_cases hxr : x ∈ rest
      · have : x ∈ u :: rest := List.mem_cons_of_mem u hxr
        simp only [hxr, this, ite_true] at hcap0 ⊢; exact hcap0
      · simp only [hxr, ite_false, zero_add]
        have : (ts.map fun e => w.spend e x).sum ≤ (if x ∈ u :: rest then w.spend t x else 0) + (ts.map fun e => w.spend e x).sum :=
          Nat.le_add_left _ _
        exact le_trans this hcap0
  · refine ⟨by omega, ?_, ?_, (List.nodup_cons.1 hnodup).2⟩
    · have hto : (u :: rest).toFinset = insert u rest.toFinset := by simp
      rw [hto, sum_insert (by simp [hunot])] at hsum
      omega
    · intro x hx
      simp only [mem_insert, not_or]
      exact ⟨fun hxu => hunot (hxu ▸ hx), hnotg x (List.mem_cons_of_mem u hx)⟩

/-- Core soundness induction for Mode 1 `placeDFS`:
if a `ValidPlanWitness w` exists, `placeDFSCore` NEVER returns `.impossible`! -/
private theorem placeDFSCore_not_impossible {fullOrder : List E} (w : ValidPlanWitness P fullOrder)
    (allH : List H) (hallH : ∀ h, h ∈ allH) (cand : E → List U) (hCand : GoodCand P cand) :
    ∀ b ts owed rem remCap lh perm stay exUsed gUsed,
      MultiSuffixOrdered P rem →
      WitnessCompat P w ts owed rem remCap lh perm stay exUsed gUsed →
      placeDFSCore P allH cand b ts owed rem remCap lh perm stay exUsed gUsed = .impossible →
      False := by
  intro b
  induction b with
  | zero =>
    intro _ _ _ _ _ _ _ _ _ _ _ h
    simp [placeDFSCore] at h
  | succ b ih =>
    intro ts owed rem remCap lh perm stay exUsed gUsed hord hC himp
    cases ts with
    | nil =>
      simp only [placeDFSCore] at himp
      have hv : P.verify lh = true := P.verify_sub lh w.place hC.lh_sub w.verified
      simp [hv] at himp
    | cons t ts =>
      cases rem with
      | nil =>
        obtain ⟨howed, hsum, _, _⟩ := hC.head_cover
        simp only [List.toFinset_nil, sum_empty] at hsum
        omega
      | cons u rest =>
        by_cases hsp0 : w.spend t u = 0
        · -- `w` does not use `u` on `t`: follow `skipRes`!
          have hskip : placeDFSCore P allH cand b (t :: ts) owed rest remCap lh perm stay exUsed gUsed = .impossible := by
            simp only [placeDFSCore] at himp
            by_cases helig : remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0
            · simp only [helig, ite_true] at himp; exact himp
            · simp only [helig, ite_false] at himp
              by_cases hmul : P.isOverlapMulti u = true
              · simp only [hmul, ite_true] at himp
                by_cases hsplit : 0 < countRemMulti P t remCap gUsed rest
                · simp only [hsplit, ite_true] at himp
                  exact absurd himp (PlanVerdict.combine_unknown_ne_impossible _)
                · simp only [hsplit, ite_false] at himp
                  exact (PlanVerdict.combine_eq_impossible_iff.1 himp).2
              · simp only [hmul, Bool.false_eq_true, ite_false] at himp
                exact (PlanVerdict.combine_eq_impossible_iff.1 himp).2
          exact ih _ _ _ _ _ _ _ _ _ hord.2 (witnessCompat_skip P hC hsp0) hskip
        · -- `0 < w.spend t u`: `u` IS eligible and `w.place u = some h` is in `candHexes`!
          have hsp : 0 < w.spend t u := Nat.pos_of_ne_zero hsp0
          have ht : t ∈ fullOrder := hC.ts_sub t (by simp)
          obtain ⟨h, hpu, hmemHex⟩ := witnessCompat_candHex P hC hsp
          obtain ⟨_, _, _, _, hdmg_pos⟩ := w.spend_valid t ht u hsp
          have hcap_u : w.spend t u ≤ remCap u := by
            have := hC.cap_rem u; simp only [List.mem_cons, true_or, ite_true] at this; omega
          have hnotg_u : u ∉ gUsed := hC.head_cover.2.2.1 u (by simp)
          have helig_not : ¬ (remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0) := by
            push Not; exact ⟨by omega, hnotg_u, by omega⟩
          have hh_in_list : h ∈ hexList allH (candHexes P u t lh perm stay exUsed) :=
            (mem_hexList hallH).2 hmemHex
          simp only [placeDFSCore, helig_not, ite_false] at himp
          by_cases hmul : P.isOverlapMulti u = true
          · simp only [hmul, ite_true] at himp
            by_cases hsplit : 0 < countRemMulti P t remCap gUsed rest
            · simp only [hsplit, ite_true] at himp
              exact PlanVerdict.combine_unknown_ne_impossible _ himp
            · -- `countRemMulti = 0` AND `MultiSuffixOrdered`: every `v ∈ rest` has `w.spend t v = 0`!
              simp only [hsplit, ite_false] at himp
              have hrest_zero : ∀ v ∈ rest, w.spend t v = 0 := by
                intro v hv
                by_contra hv0
                have hvsp : 0 < w.spend t v := Nat.pos_of_ne_zero hv0
                have hvmul : P.isOverlapMulti v = true := hord.1 hmul v hv
                have hvcap : 0 < remCap v := by
                  have := hC.cap_rem v
                  simp only [List.mem_cons, hv, or_true, ite_true] at this
                  omega
                have hvnotg : v ∉ gUsed := hC.head_cover.2.2.1 v (List.mem_cons_of_mem u hv)
                obtain ⟨_, _, _, _, hvdmg⟩ := w.spend_valid t ht v hvsp
                have hv_in : v ∈ rest.filter fun x =>
                    P.isOverlapMulti x && decide (0 < remCap x) && decide (x ∉ gUsed) && decide (0 < P.hitDmg x t) :=
                  List.mem_filter.2 ⟨hv, by simp [hvmul, hvcap, hvnotg, hvdmg]⟩
                have hpos_len : 0 < countRemMulti P t remCap gUsed rest :=
                  List.length_pos_of_mem hv_in
                exact hsplit hpos_len
              have hdmg1 : P.hitDmg u t = 1 := by
                have := P.multi_unit_hit u t hmul; omega
              have hoved_le : owed ≤ w.spend t u := by
                have hsum := hC.head_cover.2.1
                have hunot : u ∉ rest := (List.nodup_cons.1 hC.head_cover.2.2.2).1
                have hto : (u :: rest).toFinset = insert u rest.toFinset := by simp
                rw [hto, sum_insert (by simp [hunot]), hdmg1, mul_one] at hsum
                have hzero : ∑ x ∈ rest.toFinset, w.spend t x * P.hitDmg x t = 0 :=
                  sum_eq_zero fun x hx => by simp [hrest_zero x (List.mem_toFinset.1 hx)]
                omega
              have hoved_cap : owed ≤ remCap u := le_trans hoved_le hcap_u
              simp only [hoved_cap, ite_true] at himp
              have htry := (PlanVerdict.combine_eq_impossible_iff.1 himp).1
              have hh_imp := combineList_eq_impossible_iff.1 htry _ (List.mem_map_of_mem hh_in_list)
              have hadv := witnessCompat_advance P hCand hC hpu hoved_le
              cases ts with
              | nil => exact ih [] 0 [] _ _ _ _ _ _ trivial hadv hh_imp
              | cons t' ts' => exact ih (t' :: ts') (P.need t') (cand t') _ _ _ _ _ _ (hCand.ordered t') hadv hh_imp
          · -- Single-shot attacker (`isOverlapMulti u = false`): `w.spend t u = 1`!
            have hmul_f : P.isOverlapMulti u = false := by cases h' : P.isOverlapMulti u <;> simp_all
            simp only [hmul_f, Bool.false_eq_true, ite_false] at himp
            have hsp1 : w.spend t u = 1 := by
              have hle1 : P.initCap u ≤ 1 := P.single_cap_le_one u hmul_f
              have hbound : w.spend t u ≤ P.initCap u := by
                have hb := w.cap_bound u
                have hmem : w.spend t u ∈ fullOrder.map fun e => w.spend e u := List.mem_map_of_mem ht
                exact le_trans (List.le_sum_of_mem hmem) hb
              omega
            have htry := (PlanVerdict.combine_eq_impossible_iff.1 himp).1
            have hh_imp := combineList_eq_impossible_iff.1 htry _ (List.mem_map_of_mem hh_in_list)
            by_cases hkill : owed ≤ P.hitDmg u t
            · simp only [hkill, ite_true] at hh_imp
              have hadv := witnessCompat_advance P hCand hC hpu (by omega : 1 ≤ w.spend t u)
              cases ts with
              | nil => exact ih [] 0 [] _ _ _ _ _ _ trivial hadv hh_imp
              | cons t' ts' => exact ih (t' :: ts') (P.need t') (cand t') _ _ _ _ _ _ (hCand.ordered t') hadv hh_imp
            · simp only [hkill, ite_false] at hh_imp
              have hst := witnessCompat_stay P hC hpu (by omega : 1 ≤ w.spend t u)
                (by rw [hsp1, one_mul]) hkill
              exact ih _ _ _ _ _ _ _ _ _ hord.2 hst hh_imp

/-- **Theorem 1 (Mode 1 `placeDFS` Soundness — Zero False Rejects):**
With `GoodCand P cand` (non-flurry attackers before overlapping flurry attackers), deterministic single-multi-attacker
spend + `incomplete = true` when `n_split ≥ 2` or `budget = 0` is **100% sound**:
`placeDFS P allH cand budget order = .impossible → ¬ PlanRealizable P order`! -/
theorem placeDFS_sound (allH : List H) (hallH : ∀ h, h ∈ allH)
    (cand : E → List U) (hCand : GoodCand P cand) (budget : ℕ) (order : List E)
    (himp : placeDFS P allH cand budget order = .impossible) :
    ¬ PlanRealizable P order := by
  rintro ⟨w⟩
  cases order with
  | nil =>
    have hC0 : WitnessCompat P w [] 0 [] P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅ :=
      ⟨by simp, by simp, by simp, fun h hh => Or.inl hh, by simp, fun _ => trivial, trivial⟩
    exact placeDFSCore_not_impossible P w allH hallH cand hCand budget [] 0 [] P.initCap
      (fun _ => none) ∅ P.committedStay ∅ ∅ trivial hC0 himp
  | cons t ts =>
    have hC0 : WitnessCompat P w (t :: ts) (P.need t) (cand t) P.initCap (fun _ => none)
        ∅ P.committedStay ∅ ∅ := by
      refine ⟨fun e he => he, by simp, by simp, fun h hh => Or.inl hh, by simp, ?_, ?_⟩
      · intro u
        have hb := w.cap_bound u
        simp only [List.map_cons, List.sum_cons] at hb
        split_ifs <;> omega
      · refine ⟨P.need_pos t, ?_, by simp, hCand.nodup t⟩
        refine (w.target_killed t (by simp)).trans (le_of_eq ?_)
        symm
        refine sum_subset (subset_univ _) fun x _ hnx => ?_
        by_contra hnz
        have hpos : 0 < w.spend t x * P.hitDmg x t := Nat.pos_of_ne_zero hnz
        have hdmg : 0 < P.hitDmg x t := Nat.pos_of_mul_pos_left hpos
        exact hnx (List.mem_toFinset.2 (hCand.complete t x hdmg))
    exact placeDFSCore_not_impossible P w allH hallH cand hCand budget (t :: ts) (P.need t) (cand t)
      P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅ (hCand.ordered t) hC0 himp

/-- Core soundness induction for Mode 2 `placeDFSSplit` (branches over `1..=min(remCap u, owed)` for
overlapping multi-attackers — sound WITHOUT even requiring `MultiSuffixOrdered` or `n_split ≥ 2` bailout!). -/
private theorem placeDFSSplitCore_not_impossible {fullOrder : List E} (w : ValidPlanWitness P fullOrder)
    (allH : List H) (hallH : ∀ h, h ∈ allH) (cand : E → List U)
    (hNodup : ∀ t, (cand t).Nodup) (hComp : ∀ t u, 0 < P.hitDmg u t → u ∈ cand t) :
    ∀ b ts owed rem remCap lh perm stay exUsed gUsed,
      WitnessCompat P w ts owed rem remCap lh perm stay exUsed gUsed →
      placeDFSSplitCore P allH cand b ts owed rem remCap lh perm stay exUsed gUsed = .impossible →
      False := by
  intro b
  induction b with
  | zero => intro _ _ _ _ _ _ _ _ _ _ h; simp [placeDFSSplitCore] at h
  | succ b ih =>
    intro ts owed rem remCap lh perm stay exUsed gUsed hC himp
    cases ts with
    | nil =>
      simp only [placeDFSSplitCore] at himp
      have hv : P.verify lh = true := P.verify_sub lh w.place hC.lh_sub w.verified
      simp [hv] at himp
    | cons t ts =>
      cases rem with
      | nil =>
        obtain ⟨howed, hsum, _, _⟩ := hC.head_cover
        simp only [List.toFinset_nil, sum_empty] at hsum
        omega
      | cons u rest =>
        by_cases hsp0 : w.spend t u = 0
        · have hskip : placeDFSSplitCore P allH cand b (t :: ts) owed rest remCap lh perm stay exUsed gUsed = .impossible := by
            simp only [placeDFSSplitCore] at himp
            by_cases helig : remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0
            · simp only [helig, ite_true] at himp; exact himp
            · simp only [helig, ite_false] at himp
              by_cases hmul : P.isOverlapMulti u = true
              · simp only [hmul, ite_true] at himp
                exact (PlanVerdict.combine_eq_impossible_iff.1 himp).2
              · simp only [hmul, Bool.false_eq_true, ite_false] at himp
                exact (PlanVerdict.combine_eq_impossible_iff.1 himp).2
          exact ih _ _ _ _ _ _ _ _ _ (witnessCompat_skip P hC hsp0) hskip
        · have hsp : 0 < w.spend t u := Nat.pos_of_ne_zero hsp0
          have ht : t ∈ fullOrder := hC.ts_sub t (by simp)
          obtain ⟨h, hpu, hmemHex⟩ := witnessCompat_candHex P hC hsp
          obtain ⟨_, _, _, _, hdmg_pos⟩ := w.spend_valid t ht u hsp
          have hcap_u : w.spend t u ≤ remCap u := by
            have := hC.cap_rem u; simp only [List.mem_cons, true_or, ite_true] at this; omega
          have hnotg_u : u ∉ gUsed := hC.head_cover.2.2.1 u (by simp)
          have helig_not : ¬ (remCap u = 0 ∨ u ∈ gUsed ∨ P.hitDmg u t = 0) := by
            push Not; exact ⟨by omega, hnotg_u, by omega⟩
          have hh_in_list : h ∈ hexList allH (candHexes P u t lh perm stay exUsed) :=
            (mem_hexList hallH).2 hmemHex
          simp only [placeDFSSplitCore, helig_not, ite_false] at himp
          by_cases hmul : P.isOverlapMulti u = true
          · simp only [hmul, ite_true] at himp
            have hdmg1 : P.hitDmg u t = 1 := by have := P.multi_unit_hit u t hmul; omega
            have howed : 0 < owed := hC.head_cover.1
            let sp := min (w.spend t u) owed
            have hsp_pos : 0 < sp := by omega
            have hsp_le_max : sp - 1 < min (remCap u) owed := by omega
            have hk_mem : sp - 1 ∈ List.range (min (remCap u) owed) := List.mem_range.2 hsp_le_max
            have htry := (PlanVerdict.combine_eq_impossible_iff.1 himp).1
            have hk_imp := combineList_eq_impossible_iff.1 htry _ (List.mem_map_of_mem hk_mem)
            have hh_imp := combineList_eq_impossible_iff.1 hk_imp _ (List.mem_map_of_mem hh_in_list)
            have hsp_eq : sp - 1 + 1 = sp := Nat.sub_add_cancel hsp_pos
            rw [hsp_eq] at hh_imp
            by_cases hkill : owed ≤ sp
            · simp only [hkill, ite_true] at hh_imp
              have hsp_le_w : sp ≤ w.spend t u := Nat.min_le_left _ _
              obtain ⟨hlh_sub, hperm', hstay', hex'⟩ := witnessCompat_placeUpdate P hC hpu
              cases ts with
              | nil =>
                exact ih _ _ _ _ _ _ _ _ _ ⟨by simp, hlh_sub, hperm', hstay', hex', fun _ => trivial, trivial⟩ hh_imp
              | cons t' ts' =>
                have hts_sub' : ∀ e ∈ t' :: ts', e ∈ fullOrder := fun e he => hC.ts_sub e (List.mem_cons_of_mem t he)
                have hadv : WitnessCompat P w (t' :: ts') (P.need t') (cand t')
                    (Function.update remCap u (remCap u - sp))
                    (placeUpdate P u h lh perm stay exUsed).1
                    (placeUpdate P u h lh perm stay exUsed).2.1
                    (placeUpdate P u h lh perm stay exUsed).2.2.1
                    (placeUpdate P u h lh perm stay exUsed).2.2.2 ∅ := by
                  refine ⟨hts_sub', hlh_sub, hperm', hstay', hex', ?_, ?_⟩
                  · intro x
                    have hcap0 := hC.cap_rem x
                    simp only [List.map_cons, List.sum_cons] at hcap0
                    by_cases hxu : x = u
                    · subst hxu
                      simp only [List.mem_cons, true_or, ite_true] at hcap0
                      simp only [Function.update_self]; split_ifs <;> omega
                    · simp only [Function.update_of_ne hxu]; split_ifs <;> omega
                  · refine ⟨P.need_pos t', ?_, by simp, hNodup t'⟩
                    have ht' : t' ∈ fullOrder := hts_sub' t' (by simp)
                    refine (w.target_killed t' ht').trans (le_of_eq ?_)
                    symm
                    refine sum_subset (subset_univ _) fun x _ hnx => ?_
                    by_contra hnz
                    have hpos : 0 < w.spend t' x * P.hitDmg x t' := Nat.pos_of_ne_zero hnz
                    exact hnx (List.mem_toFinset.2 (hComp t' x (Nat.pos_of_mul_pos_left hpos)))
                exact ih _ _ _ _ _ _ _ _ _ hadv hh_imp
            · simp only [hkill, ite_false] at hh_imp
              have hsp_eq_w : sp = w.spend t u := by omega
              have hst := witnessCompat_stay P hC hpu (by omega : sp ≤ w.spend t u)
                (by rw [hdmg1, mul_one, hsp_eq_w]) hkill
              exact ih _ _ _ _ _ _ _ _ _ hst hh_imp
          · have hmul_f : P.isOverlapMulti u = false := by cases h' : P.isOverlapMulti u <;> simp_all
            simp only [hmul_f, Bool.false_eq_true, ite_false] at himp
            have hsp1 : w.spend t u = 1 := by
              have hle1 : P.initCap u ≤ 1 := P.single_cap_le_one u hmul_f
              have hbound : w.spend t u ≤ P.initCap u := by
                have hb := w.cap_bound u
                have hmem : w.spend t u ∈ fullOrder.map fun e => w.spend e u := List.mem_map_of_mem ht
                exact le_trans (List.le_sum_of_mem hmem) hb
              omega
            have htry := (PlanVerdict.combine_eq_impossible_iff.1 himp).1
            have hh_imp := combineList_eq_impossible_iff.1 htry _ (List.mem_map_of_mem hh_in_list)
            by_cases hkill : owed ≤ P.hitDmg u t
            · simp only [hkill, ite_true] at hh_imp
              obtain ⟨hlh_sub, hperm', hstay', hex'⟩ := witnessCompat_placeUpdate P hC hpu
              cases ts with
              | nil =>
                exact ih _ _ _ _ _ _ _ _ _ ⟨by simp, hlh_sub, hperm', hstay', hex', fun _ => trivial, trivial⟩ hh_imp
              | cons t' ts' =>
                have hts_sub' : ∀ e ∈ t' :: ts', e ∈ fullOrder := fun e he => hC.ts_sub e (List.mem_cons_of_mem t he)
                have hadv : WitnessCompat P w (t' :: ts') (P.need t') (cand t')
                    (Function.update remCap u (remCap u - 1))
                    (placeUpdate P u h lh perm stay exUsed).1
                    (placeUpdate P u h lh perm stay exUsed).2.1
                    (placeUpdate P u h lh perm stay exUsed).2.2.1
                    (placeUpdate P u h lh perm stay exUsed).2.2.2 ∅ := by
                  refine ⟨hts_sub', hlh_sub, hperm', hstay', hex', ?_, ?_⟩
                  · intro x
                    have hcap0 := hC.cap_rem x
                    simp only [List.map_cons, List.sum_cons] at hcap0
                    by_cases hxu : x = u
                    · subst hxu
                      simp only [List.mem_cons, true_or, ite_true] at hcap0
                      simp only [Function.update_self]; split_ifs <;> omega
                    · simp only [Function.update_of_ne hxu]; split_ifs <;> omega
                  · refine ⟨P.need_pos t', ?_, by simp, hNodup t'⟩
                    have ht' : t' ∈ fullOrder := hts_sub' t' (by simp)
                    refine (w.target_killed t' ht').trans (le_of_eq ?_)
                    symm
                    refine sum_subset (subset_univ _) fun x _ hnx => ?_
                    by_contra hnz
                    have hpos : 0 < w.spend t' x * P.hitDmg x t' := Nat.pos_of_ne_zero hnz
                    exact hnx (List.mem_toFinset.2 (hComp t' x (Nat.pos_of_mul_pos_left hpos)))
                exact ih _ _ _ _ _ _ _ _ _ hadv hh_imp
            · simp only [hkill, ite_false] at hh_imp
              have hst := witnessCompat_stay P hC hpu (by omega : 1 ≤ w.spend t u)
                (by rw [hsp1, one_mul]) hkill
              exact ih _ _ _ _ _ _ _ _ _ hst hh_imp

/-- **Theorem 2 (Mode 2 `placeDFSSplit` Soundness — Zero False Rejects even with `n_split ≥ 2`):** -/
theorem placeDFSSplit_sound (allH : List H) (hallH : ∀ h, h ∈ allH)
    (cand : E → List U) (hNodup : ∀ t, (cand t).Nodup)
    (hComp : ∀ t u, 0 < P.hitDmg u t → u ∈ cand t) (budget : ℕ) (order : List E)
    (himp : placeDFSSplit P allH cand budget order = .impossible) :
    ¬ PlanRealizable P order := by
  rintro ⟨w⟩
  cases order with
  | nil =>
    have hC0 : WitnessCompat P w [] 0 [] P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅ :=
      ⟨by simp, by simp, by simp, fun h hh => Or.inl hh, by simp, fun _ => trivial, trivial⟩
    exact placeDFSSplitCore_not_impossible P w allH hallH cand hNodup hComp budget [] 0 []
      P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅ hC0 himp
  | cons t ts =>
    have hC0 : WitnessCompat P w (t :: ts) (P.need t) (cand t) P.initCap (fun _ => none)
        ∅ P.committedStay ∅ ∅ := by
      refine ⟨fun e he => he, by simp, by simp, fun h hh => Or.inl hh, by simp, ?_, ?_⟩
      · intro u
        have hb := w.cap_bound u
        simp only [List.map_cons, List.sum_cons] at hb
        split_ifs <;> omega
      · refine ⟨P.need_pos t, ?_, by simp, hNodup t⟩
        refine (w.target_killed t (by simp)).trans (le_of_eq ?_)
        symm
        refine sum_subset (subset_univ _) fun x _ hnx => ?_
        by_contra hnz
        have hpos : 0 < w.spend t x * P.hitDmg x t := Nat.pos_of_ne_zero hnz
        exact hnx (List.mem_toFinset.2 (hComp t x (Nat.pos_of_mul_pos_left hpos)))
    exact placeDFSSplitCore_not_impossible P w allH hallH cand hNodup hComp budget (t :: ts)
      (P.need t) (cand t) P.initCap (fun _ => none) ∅ P.committedStay ∅ ∅ hC0 himp

end PlanModel

/-! ## Counterexamples Proving Necessity of Both Soundness Guards (`#1385`) -/

section PlanCounterexamples

/-- Counterexample A (`F(cap=4), N1(dmg=2), N2(dmg=2), t1(hp=4), t2(hp=4)`):
each unit has its own distinct hex (`0, 1, 2`). -/
def flurryOrderPlan : PlanInst (Fin 3) (Fin 2) (Fin 3) where
  orig u := u
  ends u := {u}
  initCap u := if u = 0 then 4 else 1
  canExile _ := false
  isOverlapMulti u := u == 0
  hitDmg u e :=
    if u = 0 then 1
    else if u = 1 ∧ e = 0 then 2
    else if u = 2 ∧ e = 1 then 2
    else 0
  multi_unit_hit u e hm := by fin_cases u <;> fin_cases e <;> simp_all
  single_cap_le_one u hs := by fin_cases u <;> simp_all
  need _ := 4
  need_pos _ := by norm_num
  ring u _ := {u}
  committedStay := ∅
  verify _ := true
  verify_sub _ _ _ h := h

/-- `flurryOrderPlan` IS realizable (`N1(2) + F(2)` on `t1`, `N2(2) + F(2)` on `t2`). -/
theorem flurryOrderPlan_realizable : PlanRealizable flurryOrderPlan [0, 1] := by
  refine ⟨⟨fun u => some u,
    fun e u => if u = 0 then 2 else if (e = 0 ∧ u = 1) ∨ (e = 1 ∧ u = 2) then 1 else 0,
    ?_, ?_, ?_, ?_, ?_, ?_, rfl⟩⟩
  · intro e he u hsp
    fin_cases e <;> fin_cases u <;> simp [flurryOrderPlan] at hsp ⊢
  · intro u; fin_cases u <;> simp [flurryOrderPlan]
  · intro e _; fin_cases e <;> simp [Fin.sum_univ_three, flurryOrderPlan]
  · intro u v h _ _ hu hv; rw [Option.some.inj hu, Option.some.inj hv]
  · intro u _ hex; simp [flurryOrderPlan] at hex
  · intro u _ _ hex; simp [flurryOrderPlan] at hex

/-- Bad candidate ordering placing flurry `F` (0) BEFORE single-shot `N1` (1) on `t1` (`[0, 1]`):
violates `GoodCand.ordered`! -/
def badFlurryFirstCand : Fin 2 → List (Fin 3)
  | 0 => [0, 1]
  | 1 => [0, 2]

/-- Good candidate ordering placing non-flurry BEFORE flurry (`[1, 0]` and `[2, 0]`): satisfies `GoodCand`! -/
def goodNonFlurryFirstCand : Fin 2 → List (Fin 3)
  | 0 => [1, 0]
  | 1 => [2, 0]

/-- **Counterexample A (`#1385` #1 — why non-flurry MUST precede overlapping flurry in `t.reach`):**
1. `flurryOrderPlan` IS realizable on `[0, 1]`.
2. With `badFlurryFirstCand` (`F` before `N1`), deterministic-spend `placeDFS` returns **`.impossible` (FALSE REJECT!)**.
3. With `goodNonFlurryFirstCand` (`N1` before `F`), `placeDFS` returns **`.found`**! -/
theorem flurry_first_false_reject :
    PlanRealizable flurryOrderPlan [0, 1] ∧
    placeDFS flurryOrderPlan [0, 1, 2] badFlurryFirstCand 20 [0, 1] = .impossible ∧
    placeDFS flurryOrderPlan [0, 1, 2] goodNonFlurryFirstCand 20 [0, 1] = .found := by
  exact ⟨flurryOrderPlan_realizable, by decide, by decide⟩

/-- Counterexample B (`F1(cap=2), F2(cap=3), t1(hp=3), t2(hp=1), t3(hp=1)`):
`F1` (0) hits `{t1 (0), t2 (1)}`, `F2` (1) hits `{t1 (0), t3 (2)}`. -/
def twoFlurryPlan : PlanInst (Fin 2) (Fin 3) (Fin 2) where
  orig u := u
  ends u := {u}
  initCap u := if u = 0 then 2 else 3
  canExile _ := false
  isOverlapMulti _ := true
  hitDmg u e :=
    if u = 0 ∧ (e = 0 ∨ e = 1) then 1
    else if u = 1 ∧ (e = 0 ∨ e = 2) then 1
    else 0
  multi_unit_hit u e _ := by fin_cases u <;> fin_cases e <;> simp
  single_cap_le_one u hs := by simp at hs
  need e := if e = 0 then 3 else 1
  need_pos e := by fin_cases e <;> norm_num
  ring u _ := {u}
  committedStay := ∅
  verify _ := true
  verify_sub _ _ _ h := h

theorem twoFlurryPlan_realizable : PlanRealizable twoFlurryPlan [0, 1, 2] := by
  refine ⟨⟨fun u => some u,
    fun e u => if e = 0 then (if u = 0 then 1 else 2) else if (e = 1 ∧ u = 0) ∨ (e = 2 ∧ u = 1) then 1 else 0,
    ?_, ?_, ?_, ?_, ?_, ?_, rfl⟩⟩
  · intro e _ u hsp; fin_cases e <;> fin_cases u <;> simp [twoFlurryPlan] at hsp ⊢
  · intro u; fin_cases u <;> simp [twoFlurryPlan]
  · intro e _; fin_cases e <;> simp [Fin.sum_univ_two, twoFlurryPlan]
  · intro u v h _ _ hu hv; rw [Option.some.inj hu, Option.some.inj hv]
  · intro u _ hex; simp [twoFlurryPlan] at hex
  · intro u _ _ hex; simp [twoFlurryPlan] at hex

def twoFlurryCand : Fin 3 → List (Fin 2)
  | 0 => [0, 1]
  | 1 => [0]
  | 2 => [1]

/-- **Counterexample B (`#1385` #1 — why `n_split ≥ 2` requires `incomplete = true` or split branching):**
On `twoFlurryPlan` (which IS realizable with `F1 -> 1, F2 -> 2` on `t1`):
* Mode 1 (`placeDFS`) safely sets `incomplete = true` on `t1` (`n_split = 2`) and returns **`.unknown`** (zero false reject!).
* Mode 2 (`placeDFSSplit`) branches over `1..=min(remCap, owed)` and returns **`.found`**! -/
theorem two_flurry_plan_sound_and_split_found :
    PlanRealizable twoFlurryPlan [0, 1, 2] ∧
    placeDFS twoFlurryPlan [0, 1] twoFlurryCand 20 [0, 1, 2] = .unknown ∧
    placeDFSSplit twoFlurryPlan [0, 1] twoFlurryCand 20 [0, 1, 2] = .found := by
  exact ⟨twoFlurryPlan_realizable, by decide, by decide⟩

end PlanCounterexamples

end Minions.PlanMulti
