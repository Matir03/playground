import MinionsRealize.Model

/-!
# Moves first (and pure non-combat exiles first)

Playing a possible move never loses a realization: a move only adds its unit to `moved`, which can only enable
other moves (`canMove_mono` on `moved ∪ exiled`) and the unit's own attacks, and it disables nothing. So a
realizer may play every possible move as soon as it is possible (`reach_after_move`).

Similarly, when `allowExile = true`, playing a *pure non-combat exile* (`I.exile u = true` and `∀ e, I.dmg u e = 0`,
matching `steps.rs::dp_realize_log_bounded`'s up-front `noncombat_exiles` pass) never loses a realization
(`reach_after_noncombat_exile`): `u` can never attack or move, so exiling `u` up front only grows `moved ∪ exiled`
and satisfies `u ∈ exiled` in `goal`.
-/

namespace Minions

open Finset

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]
variable (I : Inst U E)

theorem goal_after_move {s : St U E} {u : U} (h : goal I s) : goal I (apply I s (.move u)) := by
  rcases h with ⟨e, he, hn⟩ | ⟨hm, hx, hk⟩
  · exact Or.inl ⟨e, he, hn⟩
  · exact Or.inr ⟨fun v hv hnx => Finset.mem_insert_of_mem (hm v hv hnx), hx, hk⟩

/-- A move stays possible after any other action. -/
theorem move_enabled_after {s : St U E} {u : U} (hm : enabled I s (.move u)) (a : Act U E)
    (ha : enabled I s a) (hne : a ≠ .move u) : enabled I (apply I s a) (.move u) := by
  obtain ⟨hmov, hnx, hnm, hnu, hne', hcan⟩ := hm
  cases a with
  | move v =>
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, hnx, ?_, hnu, hne', ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨fun h => hv h.symm, hnm⟩
    · refine I.canMove_mono u _ _ _ _ (subset_refl _) ?_ hcan
      intro x hx
      simp only [apply, Finset.mem_union, Finset.mem_insert] at hx ⊢
      rcases hx with hx | hx
      · exact Or.inl (Or.inr hx)
      · exact Or.inr hx
  | atk v e =>
    obtain ⟨_, _, hmv, _, _, _⟩ := ha
    have hv : v ≠ u := by
      rintro rfl
      exact hnm (hmv hmov hnx)
    refine ⟨hmov, hnx, hnm, ?_, hne', ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨fun h => hv h.symm, hnu⟩
    · simp only [apply]
      split_ifs
      · exact I.canMove_mono u _ _ _ _ (Finset.subset_insert _ _) (subset_refl _) hcan
      · exact hcan
  | exile v =>
    obtain ⟨_, _, hvx, _⟩ := ha
    have hv : v ≠ u := by
      rintro rfl
      simp [hnx] at hvx
    refine ⟨hmov, hnx, hnm, hnu, ?_, ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨fun h => hv h.symm, hne'⟩
    · refine I.canMove_mono u _ _ _ _ (subset_refl _) ?_ hcan
      intro x hx
      simp only [apply, Finset.mem_union, Finset.mem_insert] at hx ⊢
      rcases hx with hx | hx
      · exact Or.inl hx
      · exact Or.inr (Or.inr hx)

/-- Any other action stays possible after a move. -/
theorem enabled_after_move {s : St U E} {u : U} (a : Act U E) (ha : enabled I s a)
    (hne : a ≠ .move u) : enabled I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    obtain ⟨hmov, hnx, hnm, hnu, hne', hcan⟩ := ha
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, hnx, ?_, hnu, hne', ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨hv, hnm⟩
    · refine I.canMove_mono v _ _ _ _ (subset_refl _) ?_ hcan
      intro x hx
      simp only [apply, Finset.mem_union, Finset.mem_insert] at hx ⊢
      rcases hx with hx | hx
      · exact Or.inl (Or.inr hx)
      · exact Or.inr hx
  | atk v e =>
    obtain ⟨hnu, hne', hmv, hnd, hk, hd⟩ := ha
    exact ⟨hnu, hne', fun h1 h2 => Finset.mem_insert_of_mem (hmv h1 h2), hnd, hk, hd⟩
  | exile v =>
    exact ha

/-- A move commutes with any other action. -/
theorem apply_move_comm (s : St U E) (u : U) (a : Act U E) :
    apply I (apply I s a) (.move u) = apply I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    ext <;> simp [apply, Finset.insert_comm]
  | atk v e => rfl
  | exile v => rfl

/-- **Moves first.** If the declaration can still be realized and a move is possible, it can still be realized
after playing that move. -/
theorem reach_after_move {s : St U E} {u : U} (hm : enabled I s (.move u)) (h : Reach I s) :
    Reach I (apply I s (.move u)) := by
  induction h with
  | done hg => exact Reach.done (goal_after_move I hg)
  | @step s a ha _ ih =>
    by_cases hau : a = .move u
    · subst hau
      assumption
    · have hm' := move_enabled_after I hm a ha hau
      have := ih hm'
      rw [apply_move_comm] at this
      exact Reach.step a (enabled_after_move I a ha hau) this

/-! ## Pure non-combat exiles first (`steps.rs::dp_realize_log_bounded` up-front pass) -/

theorem goal_after_exile {s : St U E} {u : U} (h : goal I s) : goal I (apply I s (.exile u)) := by
  rcases h with ⟨e, he, hn⟩ | ⟨hm, hx, hk⟩
  · exact Or.inl ⟨e, he, hn⟩
  · exact Or.inr ⟨hm, fun v hv => Finset.mem_insert_of_mem (hx v hv), hk⟩

theorem exile_enabled_after {s : St U E} {u : U} (hx : enabled I s (.exile u)) (a : Act U E)
    (hne : a ≠ .exile u) : enabled I (apply I s a) (.exile u) := by
  obtain ⟨ha, hn, hu, hne'⟩ := hx
  cases a with
  | move v => exact ⟨ha, hn, hu, hne'⟩
  | atk v e => exact ⟨ha, hn, hu, hne'⟩
  | exile v =>
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨ha, hn, hu, ?_⟩
    simp only [apply, Finset.mem_insert, not_or]
    exact ⟨fun h => hv h.symm, hne'⟩

theorem enabled_after_noncombat_exile {s : St U E} {u : U}
    (hx : I.exile u = true) (hnc : ∀ e, I.kill e = true → I.dmg u e = 0)
    (a : Act U E) (ha : enabled I s a) (hne : a ≠ .exile u) :
    enabled I (apply I s (.exile u)) a := by
  cases a with
  | move v =>
    obtain ⟨hmov, hnx, hnm, hnu, hne', hcan⟩ := ha
    have hv : v ≠ u := by
      rintro rfl
      simp [hx] at hnx
    refine ⟨hmov, hnx, hnm, hnu, ?_, ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨hv, hne'⟩
    · refine I.canMove_mono v _ _ _ _ (subset_refl _) ?_ hcan
      intro x hx'
      simp only [apply, Finset.mem_union, Finset.mem_insert] at hx' ⊢
      rcases hx' with hx' | hx'
      · exact Or.inl hx'
      · exact Or.inr (Or.inr hx')
  | atk v e =>
    obtain ⟨hnu, hne', hmv, hnd, hk, hd⟩ := ha
    have hv : v ≠ u := by
      rintro rfl
      have := hnc e hk
      omega
    refine ⟨hnu, ?_, hmv, hnd, hk, hd⟩
    simp only [apply, Finset.mem_insert, not_or]
    exact ⟨hv, hne'⟩
  | exile v =>
    obtain ⟨h1, h2, h3, h4⟩ := ha
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨h1, h2, h3, ?_⟩
    simp only [apply, Finset.mem_insert, not_or]
    exact ⟨hv, h4⟩

theorem apply_exile_comm (s : St U E) (u : U) (a : Act U E) :
    apply I (apply I s a) (.exile u) = apply I (apply I s (.exile u)) a := by
  cases a with
  | move v => rfl
  | atk v e => rfl
  | exile v =>
    ext <;> simp [apply, Finset.insert_comm]

/-- **Non-combat exiles first.** Applying a pure non-combat exile (`I.exile u = true` with zero damage to every
declared target) up front never loses a realization. Justifies `dp_realize_log_bounded`'s up-front
`noncombat_exiles` reduction in `steps.rs`. -/
theorem reach_after_noncombat_exile {s : St U E} {u : U}
    (hx : enabled I s (.exile u)) (hnc : ∀ e, I.kill e = true → I.dmg u e = 0)
    (h : Reach I s) : Reach I (apply I s (.exile u)) := by
  induction h with
  | done hg => exact Reach.done (goal_after_exile I hg)
  | @step s a ha _ ih =>
    by_cases hau : a = .exile u
    · subst hau
      assumption
    · have hx' := exile_enabled_after I hx a hau
      have := ih hx'
      rw [apply_exile_comm] at this
      exact Reach.step a (enabled_after_noncombat_exile I hx.2.2.1 hnc a ha hau) this

end Minions
