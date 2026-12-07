import MinionsRealize.MovesFirst

/-!
# Kills as groups (generalized for `allow_exile` with pure non-combat exiles)

A realization with no combat exiles (`NoCombatExiles I`: no `MOVE_EXILE` unit can attack a declared target —
covering both `allowExile = false` and `allowExile = true` with `combat_exiles = 0`) can always be rearranged so
that each declared target is removed by one *group* of attacks played together, with no partial damage left on a
living target in between (`reach_iff_nreach`). Partial attacks only matter once their target falls, so each can
be postponed into its target's killing group.

Soundness (`reach_of_nreach`) holds unconditionally, even with combat exiles.
-/

namespace Minions

open Finset

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]
variable (I : Inst U E)

/-- All of `G` attack `t` at once. -/
def groupApply (s : St U E) (t : E) (G : Finset U) : St U E :=
  let a := s.acc t + ∑ u ∈ G, I.dmg u t
  { s with used := s.used ∪ G
           acc := Function.update s.acc t a
           dead := if I.hp t ≤ a then insert t s.dead else s.dead }

/-- `G` can attack `t` now, and together they remove it. -/
def groupOK (s : St U E) (t : E) (G : Finset U) : Prop :=
  G.Nonempty ∧ (∀ u ∈ G, enabled I s (.atk u t)) ∧ I.hp t ≤ s.acc t + ∑ u ∈ G, I.dmg u t

/-- Realizations made of moves, exiles, and killing groups only. -/
inductive NReach : St U E → Prop
  | done {s} : goal I s → NReach s
  | move {s} (u : U) : enabled I s (.move u) → NReach (apply I s (.move u)) → NReach s
  | exile {s} (u : U) : enabled I s (.exile u) → NReach (apply I s (.exile u)) → NReach s
  | group {s} (t : E) (G : Finset U) : groupOK I s t G → NReach (groupApply I s t G) → NReach s

/-! ## Soundness: a group can be played one attack at a time -/

/-- `r` is at least as good as `r'`: same dead, moved, and exiled; fewer units used; same damage on living targets. -/
structure Better (r r' : St U E) : Prop where
  dead : r.dead = r'.dead
  moved : r.moved = r'.moved
  exiled : r.exiled = r'.exiled
  used : r.used ⊆ r'.used
  acc : ∀ e, e ∉ r.dead → r.acc e = r'.acc e

theorem enabled_of_better {r r' : St U E} (h : Better r r') {a : Act U E} (ha : enabled I r' a) :
    enabled I r a := by
  cases a with
  | move u =>
    obtain ⟨h1, hnx, h2, h3, h4, h5⟩ := ha
    exact ⟨h1, hnx, h.moved ▸ h2, fun hu => h3 (h.used hu), h.exiled ▸ h4,
      h.dead ▸ h.moved ▸ h.exiled ▸ h5⟩
  | atk u e =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ha
    exact ⟨fun hu => h1 (h.used hu), h.exiled ▸ h2, fun hm hnx => h.moved ▸ h3 hm hnx,
      h.dead ▸ h4, h5, h6⟩
  | exile u =>
    obtain ⟨h1, h2, h3, h4⟩ := ha
    exact ⟨h1, h2, h3, h.exiled ▸ h4⟩

theorem better_apply {r r' : St U E} (h : Better r r') (a : Act U E) (ha : enabled I r' a) :
    Better (apply I r a) (apply I r' a) := by
  cases a with
  | move u =>
    exact ⟨h.dead, by simp [apply, h.moved], h.exiled, by simpa [apply] using h.used,
      fun e he => h.acc e (by simpa [apply] using he)⟩
  | exile u =>
    exact ⟨h.dead, h.moved, by simp [apply, h.exiled], by simpa [apply] using h.used,
      fun e he => h.acc e (by simpa [apply] using he)⟩
  | atk u e =>
    have he : e ∉ r.dead := h.dead ▸ ha.2.2.2.1
    have hacc := h.acc e he
    refine ⟨?_, by simp [apply, h.moved], by simp [apply, h.exiled], ?_, ?_⟩
    · simp only [apply, hacc, h.dead]
    · simp only [apply]
      exact insert_subset_insert _ h.used
    · intro x hx
      simp only [apply] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp [hacc]
      · have hx' : x ∉ r.dead := by
          intro hm; apply hx; split_ifs <;> simp [hm]
        simp [Function.update, hxe, h.acc x hx']

theorem goal_of_better {r r' : St U E} (h : Better r r') (hg : goal I r') : goal I r := by
  unfold goal at *
  rw [h.dead, h.moved, h.exiled]
  exact hg

/-- Using fewer units never hurts. -/
theorem reach_of_better {r r' : St U E} (h : Better r r') (hr : Reach I r') : Reach I r := by
  induction hr generalizing r with
  | done hg => exact Reach.done (goal_of_better I h hg)
  | step a ha _ ih => exact Reach.step a (enabled_of_better I h ha) (ih (better_apply I h a ha))

/-- A killing group can be played as single attacks. -/
theorem reach_of_group {s : St U E} {t : E} {G : Finset U} (hG : groupOK I s t G)
    (hr : Reach I (groupApply I s t G)) : Reach I s := by
  induction G using Finset.strongInduction generalizing s with
  | H G ih =>
    obtain ⟨⟨v, hv⟩, hen, hsum⟩ := hG
    have hvt := hen v hv
    by_cases hk : I.hp t ≤ s.acc t + I.dmg v t
    · -- `v` alone removes `t`: the rest of the group is not needed
      refine Reach.step (.atk v t) hvt (reach_of_better I ?_ hr)
      refine ⟨?_, rfl, rfl, ?_, ?_⟩
      · simp [apply, groupApply, hk, show I.hp t ≤ s.acc t + ∑ u ∈ G, I.dmg u t from hsum]
      · simp only [apply, groupApply]
        intro x hx
        rcases mem_insert.1 hx with rfl | hx
        · exact mem_union_right _ hv
        · exact mem_union_left _ hx
      · intro x hx
        simp only [apply, groupApply] at hx ⊢
        have : x ≠ t := by rintro rfl; simp [hk] at hx
        simp [Function.update, this]
    · -- `v` hits first; the rest of the group finishes `t`
      have hne : (G.erase v).Nonempty := by
        by_contra h0
        rw [not_nonempty_iff_eq_empty] at h0
        have : G = {v} := by
          ext x; constructor
          · intro hx; by_contra hxv
            have : x ∈ G.erase v := mem_erase.2 ⟨by simpa using hxv, hx⟩
            simp [h0] at this
          · intro hx; simpa [mem_singleton.1 hx] using hv
        subst this
        simp at hsum
        exact hk hsum
      have hsum' : ∑ u ∈ G, I.dmg u t = I.dmg v t + ∑ u ∈ G.erase v, I.dmg u t :=
        (add_sum_erase G (fun u => I.dmg u t) hv).symm
      refine Reach.step (.atk v t) hvt (ih (G.erase v) (erase_ssubset hv) ?_ ?_)
      · refine ⟨hne, ?_, ?_⟩
        · intro x hx
          obtain ⟨hxv, hxG⟩ := mem_erase.1 hx
          obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hen x hxG
          refine ⟨?_, h2, h3, ?_, h5, h6⟩
          · simp only [apply, mem_insert, not_or]; exact ⟨hxv, h1⟩
          · simp only [apply]; rw [ite_eq_right_iff.2 fun h => absurd h hk]; exact h4
        · simp only [apply, Function.update_self]
          omega
      · convert hr using 1
        have hd : ¬ I.hp t ≤ s.acc t + I.dmg v t := hk
        refine St.ext ?_ ?_ ?_ ?_ ?_
        · simp only [apply, groupApply, hd, ite_false, Function.update_self]
          have : s.acc t + I.dmg v t + ∑ u ∈ G.erase v, I.dmg u t = s.acc t + ∑ u ∈ G, I.dmg u t := by
            rw [hsum']; ring
          rw [this]
        · rfl
        · simp only [apply, groupApply]
          ext x; simp only [mem_union, mem_insert]
          constructor
          · rintro ((rfl | hx) | hx)
            · exact Or.inr hv
            · exact Or.inl hx
            · exact Or.inr (mem_of_mem_erase hx)
          · rintro (hx | hx)
            · exact Or.inl (Or.inr hx)
            · by_cases hxv : x = v
              · exact Or.inl (Or.inl hxv)
              · exact Or.inr (mem_erase.2 ⟨hxv, hx⟩)
        · rfl
        · simp only [apply, groupApply, Function.update_self, Function.update_idem]
          have : s.acc t + I.dmg v t + ∑ u ∈ G.erase v, I.dmg u t = s.acc t + ∑ u ∈ G, I.dmg u t := by
            rw [hsum']; ring
          rw [this]

theorem reach_of_nreach {s : St U E} (h : NReach I s) : Reach I s := by
  induction h with
  | done hg => exact Reach.done hg
  | move u hu _ ih => exact Reach.step _ hu ih
  | exile u hu _ ih => exact Reach.step _ hu ih
  | group t G hG _ ih => exact reach_of_group I hG ih

/-! ## Completeness: partial attacks join their target's killing group (when `NoCombatExiles I`) -/

/-- `s'` is `s` after a partial (non-killing) attack of `u` on `e`. -/
structure Partial (u : U) (e : E) (s s' : St U E) : Prop where
  en : enabled I s (.atk u e)
  used : s'.used = insert u s.used
  moved : s'.moved = s.moved
  exiled : s'.exiled = s.exiled
  dead : s'.dead = s.dead
  acc : s'.acc = Function.update s.acc e (s.acc e + I.dmg u e)

theorem nreach_of_partial (hnc : NoCombatExiles I) {u : U} {e : E} {s s' : St U E}
    (hp : Partial I u e s s') (h : NReach I s') : NReach I s := by
  induction h generalizing s with
  | done hg =>
    refine NReach.done ?_
    unfold goal at *; rw [← hp.dead, ← hp.moved, ← hp.exiled]; exact hg
  | @move s' v hv _ ih =>
    obtain ⟨h1, hnx, h2, h3, h4, h5⟩ := hv
    refine NReach.move v ⟨h1, hnx, hp.moved ▸ h2, ?_, hp.exiled ▸ h4,
      hp.dead ▸ hp.moved ▸ hp.exiled ▸ h5⟩ (ih ?_)
    · intro hm; apply h3; rw [hp.used]; exact mem_insert_of_mem hm
    · exact ⟨enabled_after_move I (.atk u e) hp.en (by simp), by simp [apply, hp.used],
        by simp [apply, hp.moved], by simp [apply, hp.exiled], by simp [apply, hp.dead],
        by simp [apply, hp.acc]⟩
  | @exile s' v hv _ ih =>
    obtain ⟨h1, h2, h3, h4⟩ := hv
    have hvu : v ≠ u := by
      rintro rfl
      have h0 := hnc v e h3 hp.en.2.2.2.2.1
      have hpos := hp.en.2.2.2.2.2
      omega
    refine NReach.exile v ⟨h1, h2, h3, hp.exiled ▸ h4⟩ (ih ?_)
    refine ⟨?_, by simp [apply, hp.used], by simp [apply, hp.moved],
      by simp [apply, hp.exiled], by simp [apply, hp.dead], by simp [apply, hp.acc]⟩
    obtain ⟨p1, p2, p3, p4, p5, p6⟩ := hp.en
    exact ⟨p1, by simp [apply, Ne.symm hvu, p2], p3, p4, p5, p6⟩
  | @group s' t G hG hr ih =>
    obtain ⟨hne, hen, hsum⟩ := hG
    have huG : u ∉ G := fun hu => (hen u hu).1 (by rw [hp.used]; exact mem_insert_self _ _)
    have hen' : ∀ x ∈ G, enabled I s (.atk x t) := by
      intro x hx
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hen x hx
      refine ⟨fun hm => h1 (by rw [hp.used]; exact mem_insert_of_mem hm), hp.exiled ▸ h2,
        fun hm hnx => hp.moved ▸ h3 hm hnx, hp.dead ▸ h4, h5, h6⟩
    by_cases hte : t = e
    · -- the partial attack joins this group
      subst hte
      refine NReach.group t (insert u G) ⟨insert_nonempty _ _, ?_, ?_⟩ ?_
      · intro x hx
        rcases mem_insert.1 hx with rfl | hx
        · exact hp.en
        · exact hen' x hx
      · rw [sum_insert huG]
        have : s'.acc t = s.acc t + I.dmg u t := by rw [hp.acc]; simp
        omega
      · convert hr using 1
        have hacc : s'.acc t = s.acc t + I.dmg u t := by rw [hp.acc]; simp
        have hs : s.acc t + (I.dmg u t + ∑ x ∈ G, I.dmg x t) = s'.acc t + ∑ x ∈ G, I.dmg x t := by
          rw [hacc]; ring
        refine St.ext ?_ ?_ ?_ ?_ ?_
        · simp only [groupApply, sum_insert huG, hs, hp.dead]
        · simp only [groupApply, hp.moved]
        · simp only [groupApply, hp.used]
          ext x; simp only [mem_union, mem_insert]; tauto
        · simp only [groupApply, hp.exiled]
        · simp only [groupApply, sum_insert huG, hs, hp.acc, Function.update_idem]
    · -- another target: the partial attack stays pending
      have hacct : s'.acc t = s.acc t := by rw [hp.acc]; simp [Function.update, hte]
      refine NReach.group t G ⟨hne, hen', by rw [← hacct]; exact hsum⟩ (ih ⟨?_, ?_, ?_, ?_, ?_, ?_⟩)
      · obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hp.en
        refine ⟨fun hm => ?_, h2, h3, ?_, h5, h6⟩
        · simp only [groupApply, mem_union] at hm
          rcases hm with hm | hm
          · exact h1 hm
          · exact huG hm
        · simp only [groupApply]; split_ifs
          · simp only [mem_insert, not_or]; exact ⟨fun h => hte h.symm, h4⟩
          · exact h4
      · simp only [groupApply, hp.used]; ext x; simp
      · simp [groupApply, hp.moved]
      · simp [groupApply, hp.exiled]
      · simp only [groupApply, hp.dead, hacct]
      · simp only [groupApply, hacct, hp.acc]
        ext x
        by_cases hx : x = t
        · subst hx; simp [Function.update, hte]
        · by_cases hxe : x = e
          · subst hxe; simp [Function.update, hx]
          · simp [Function.update, hx, hxe]

/-- **Kills as groups.** Under `NoCombatExiles I` (including `allowExile = false` and `allowExile = true` with
`combat_exiles = 0`), every realization can be played as moves, exiles, and killing groups. -/
theorem nreach_of_reach (hnc : NoCombatExiles I) {s : St U E} (h : Reach I s) : NReach I s := by
  induction h with
  | done hg => exact NReach.done hg
  | @step s a ha _ ih =>
    cases a with
    | move u => exact NReach.move u ha ih
    | exile u => exact NReach.exile u ha ih
    | atk u e =>
      by_cases hk : I.hp e ≤ s.acc e + I.dmg u e
      · refine NReach.group e {u} ⟨singleton_nonempty u, by simpa using ha, by simpa using hk⟩ ?_
        convert ih using 1
        simp only [groupApply, apply, sum_singleton]
        congr 1
        ext x; simp
      · exact nreach_of_partial I hnc ⟨ha, by simp [apply], by simp [apply], by simp [apply],
          by simp [apply, hk], by simp [apply]⟩ ih

theorem reach_iff_nreach (hnc : NoCombatExiles I) (s : St U E) : Reach I s ↔ NReach I s :=
  ⟨nreach_of_reach I hnc, reach_of_nreach I⟩

end Minions
