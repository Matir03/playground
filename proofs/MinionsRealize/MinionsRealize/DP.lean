import MinionsRealize.MovesFirst
import MinionsRealize.Groups

/-!
# The search `dp_realize` performs is complete

`dp_realize` (steps.rs) plays every possible move, then branches over a declared target and a *minimal* group of
attackers that removes it, and repeats. `reach_iff_dpReach` shows that this restricted search finds a realization
whenever one exists (and only then). Since the state it reaches is determined by which targets are dead and which
units have attacked (all possible moves are always made, and no living target carries partial damage), it can
memoize failures by that pair.

Exceptions, outside the model: declared cycles (handled in the engine by `declared_cycles` during the move
closure) and won games where a unit waiting to move attacks from its origin (`dp_win_log`). Both are checked
against the exact search on the corpus (`greedy_completeness_on_corpus`).
-/

namespace Minions

open Finset

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]
variable (I : Inst U E)

/-- No member of the group can be left out. -/
def minimalGroup (s : St U E) (t : E) (G : Finset U) : Prop :=
  ∀ u ∈ G, s.acc t + ∑ v ∈ G.erase u, I.dmg v t < I.hp t

/-- Every killing group contains a minimal killing group (for a target not yet worn down to zero). -/
theorem exists_minimal {s : St U E} {t : E} {G : Finset U} (hG : groupOK I s t G)
    (halive : s.acc t < I.hp t) :
    ∃ G0 ⊆ G, groupOK I s t G0 ∧ minimalGroup I s t G0 := by
  induction G using Finset.strongInduction with
  | H G ih =>
    by_cases hmin : minimalGroup I s t G
    · exact ⟨G, subset_refl _, hG, hmin⟩
    · simp only [minimalGroup, not_forall, not_lt] at hmin
      obtain ⟨u, hu, hle⟩ := hmin
      have hne : (G.erase u).Nonempty := by
        by_contra h0
        rw [not_nonempty_iff_eq_empty] at h0
        rw [h0, sum_empty] at hle
        omega
      obtain ⟨G0, hsub, hok, hm⟩ := ih (G.erase u) (erase_ssubset hu)
        ⟨hne, fun v hv => hG.2.1 v (mem_of_mem_erase hv), hle⟩
      exact ⟨G0, hsub.trans (erase_subset _ _), hok, hm⟩

/-- A smaller killing group leaves a better position. -/
theorem better_group {s : St U E} {t : E} {G0 G : Finset U} (hsub : G0 ⊆ G) (h0 : groupOK I s t G0) :
    Better (groupApply I s t G0) (groupApply I s t G) := by
  have hle : ∑ u ∈ G0, I.dmg u t ≤ ∑ u ∈ G, I.dmg u t := sum_le_sum_of_subset hsub
  have k0 : I.hp t ≤ s.acc t + ∑ u ∈ G0, I.dmg u t := h0.2.2
  have k1 : I.hp t ≤ s.acc t + ∑ u ∈ G, I.dmg u t := by omega
  refine ⟨?_, rfl, union_subset_union (subset_refl _) hsub, ?_⟩
  · simp [groupApply, k0, k1]
  · intro x hx
    simp only [groupApply, k0, if_true] at hx ⊢
    have : x ≠ t := by rintro rfl; simp at hx
    simp [Function.update, this]

/-- The search `dp_realize` performs: all possible moves first, then one minimal killing group. -/
inductive DPReach : St U E → Prop
  | done {s} : goal I s → DPReach s
  | move {s} (u : U) : enabled I s (.move u) → DPReach (apply I s (.move u)) → DPReach s
  | group {s} (t : E) (G : Finset U) : (∀ u, ¬ enabled I s (.move u)) → groupOK I s t G →
      minimalGroup I s t G → DPReach (groupApply I s t G) → DPReach s

/-- Units still to move plus declared targets still alive: each move or kill lowers it. -/
def measure (s : St U E) : ℕ :=
  (univ.filter fun u => I.mover u = true ∧ u ∉ s.moved).card +
    (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead).card

theorem measure_move {s : St U E} {u : U} (h : enabled I s (.move u)) :
    measure I (apply I s (.move u)) < measure I s := by
  obtain ⟨hm, hnm, _, _⟩ := h
  unfold measure
  simp only [apply]
  have : (univ.filter fun v => I.mover v = true ∧ v ∉ insert u s.moved) ⊂
      (univ.filter fun v => I.mover v = true ∧ v ∉ s.moved) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨?_, ?_⟩
    · intro v; simp only [mem_filter, mem_univ, true_and, mem_insert, not_or]; exact fun h => ⟨h.1, h.2.2⟩
    · intro heq
      have : u ∈ univ.filter fun v => I.mover v = true ∧ v ∉ s.moved := by simp [hm, hnm]
      rw [← heq] at this
      simp at this
  exact Nat.add_lt_add_right (card_lt_card this) _

theorem measure_group {s : St U E} {t : E} {G : Finset U} (h : groupOK I s t G) :
    measure I (groupApply I s t G) < measure I s := by
  obtain ⟨⟨v, hv⟩, hen, hsum⟩ := h
  obtain ⟨_, _, htd, hk, _⟩ := hen v hv
  unfold measure
  simp only [groupApply, hsum, if_true]
  have : (univ.filter fun e => I.kill e = true ∧ e ∉ insert t s.dead) ⊂
      (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨?_, ?_⟩
    · intro x; simp only [mem_filter, mem_univ, true_and, mem_insert, not_or]; exact fun h => ⟨h.1, h.2.2⟩
    · intro heq
      have : t ∈ univ.filter fun e => I.kill e = true ∧ e ∉ s.dead := by simp [hk, htd]
      rw [← heq] at this
      simp at this
  exact Nat.add_lt_add_left (card_lt_card this) _

/-- **The DP search is complete**: whatever can be realized, the restricted search realizes. Needs only that no
living target has already taken lethal damage (`acc < hp` on living targets), which every reachable state from
the start satisfies. -/
theorem dpReach_of_reach (s : St U E) (hinv : ∀ e, e ∉ s.dead → s.acc e < I.hp e)
    (h : Reach I s) : DPReach I s := by
  induction hm : measure I s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases hmv : ∃ u, enabled I s (.move u)
    · obtain ⟨u, hu⟩ := hmv
      refine DPReach.move u hu (ih _ (hm ▸ measure_move I hu) _ ?_ (reach_after_move I hu h) rfl)
      intro e he; exact hinv e (by simpa [apply] using he)
    · push_neg at hmv
      rcases nreach_of_reach I h with hg | ⟨u, hu, _⟩ | ⟨t, G, hG, hr⟩
      · exact DPReach.done hg
      · exact absurd hu (hmv u)
      · have halive : s.acc t < I.hp t := hinv t (hG.2.1 _ hG.1.choose_spec).2.2.1
        obtain ⟨G0, hsub, hok, hmin⟩ := exists_minimal I hG halive
        have hr0 : Reach I (groupApply I s t G0) :=
          reach_of_better I (better_group I hsub hok) (reach_of_nreach I hr)
        refine DPReach.group t G0 hmv hok hmin (ih _ (hm ▸ measure_group I hok) _ ?_ hr0 rfl)
        intro e he
        simp only [groupApply] at he ⊢
        have het : e ≠ t := by rintro rfl; simp [hok.2.2] at he
        simp only [hok.2.2, if_true, mem_insert, not_or] at he
        simp [Function.update, het, hinv e he.2]

/-- And sound: whatever it realizes is realizable. -/
theorem reach_of_dpReach {s : St U E} (h : DPReach I s) : Reach I s := by
  induction h with
  | done hg => exact Reach.done hg
  | move u hu _ ih => exact Reach.step _ hu ih
  | group t G _ hok _ _ ih => exact reach_of_group I hok ih

/-- **`dp_realize` decides realizability** (in the model): from the start of the attack phase, a declaration is
realizable exactly when the moves-first, minimal-group search finds a realization. -/
theorem realizable_iff_dpReach : Realizable I ↔ DPReach I (start (U := U) (E := E)) :=
  ⟨fun h => dpReach_of_reach I _ (fun e _ => I.hp_pos e) h,
   reach_of_dpReach I⟩

end Minions
