import MinionsRealize.Model

/-!
# Moves first

Playing a possible move never loses a realization: a move only adds its unit to `moved`, which can only enable
other moves (`canMove_mono`) and the unit's own attacks, and it disables nothing. So a realizer may play every
possible move as soon as it is possible (as `realize_sequential` does), and the only real choices are the
attacks: who attacks which target, and in which order the targets fall.
-/

namespace Minions

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]
variable (I : Inst U E)

theorem goal_after_move {s : St U E} {u : U} (h : goal I s) : goal I (apply I s (.move u)) := by
  rcases h with ⟨e, he, hn⟩ | ⟨hm, hk⟩
  · exact Or.inl ⟨e, he, hn⟩
  · exact Or.inr ⟨fun v hv => Finset.mem_insert_of_mem (hm v hv), hk⟩

/-- A move stays possible after any other action. -/
theorem move_enabled_after {s : St U E} {u : U} (hm : enabled I s (.move u)) (a : Act U E)
    (ha : enabled I s a) (hne : a ≠ .move u) : enabled I (apply I s a) (.move u) := by
  obtain ⟨hmov, hnm, hnu, hcan⟩ := hm
  cases a with
  | move v =>
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, ?_, hnu, ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨fun h => hv h.symm, hnm⟩
    · exact I.canMove_mono u _ _ _ _ (subset_refl _) (Finset.subset_insert _ _) hcan
  | atk v e =>
    obtain ⟨_, hmv, _, _, _⟩ := ha
    have hv : v ≠ u := by
      rintro rfl
      exact hnm (hmv hmov)
    refine ⟨hmov, hnm, ?_, ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨fun h => hv h.symm, hnu⟩
    · simp only [apply]
      split_ifs
      · exact I.canMove_mono u _ _ _ _ (Finset.subset_insert _ _) (subset_refl _) hcan
      · exact hcan

/-- Any other action stays possible after a move. -/
theorem enabled_after_move {s : St U E} {u : U} (a : Act U E) (ha : enabled I s a)
    (hne : a ≠ .move u) : enabled I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    obtain ⟨hmov, hnm, hnu, hcan⟩ := ha
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, ?_, hnu, ?_⟩
    · simp only [apply, Finset.mem_insert, not_or]
      exact ⟨hv, hnm⟩
    · exact I.canMove_mono v _ _ _ _ (subset_refl _) (Finset.subset_insert _ _) hcan
  | atk v e =>
    obtain ⟨hnu, hmv, hnd, hk, hd⟩ := ha
    exact ⟨hnu, fun h => Finset.mem_insert_of_mem (hmv h), hnd, hk, hd⟩

/-- A move commutes with any other action. -/
theorem apply_move_comm (s : St U E) (u : U) (a : Act U E) :
    apply I (apply I s a) (.move u) = apply I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    ext <;> simp [apply, Finset.insert_comm]
  | atk v e => rfl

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

end Minions
