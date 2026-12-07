import MinionsRealize.Model

/-!
# The cheap illegality check is sound: the Hall (deficiency) bound (with `allow_exile`)

`relaxed_feasible` (steps.rs) rejects a declaration when some set `S` of declared targets needs more damage than
the units able to hit `S` can deal, each unit counted once at its best damage into `S` (`assign::hall_violation`
checks singletons and connected components). `hall_bound` shows that every realizable declaration — whether
`allowExile = false` or `allowExile = true` — satisfies the bound for *every* set `S`, because `Act.exile`
neither deals damage nor resets `used`, so the check never rejects a realizable declaration —

**exception**: a declaration that removes the enemy necromancer, where the game ends at once and the other declared
removals need not happen (`hall_bound` assumes no declared target is the necromancer).

For a partial declaration the check runs on the most generous damage any completion could give
(`attackers`/`kill_targets`: every hex a unit could end on); the bound is monotone in the damage (`hall_mono`), so
soundness carries over to every completion.
-/

namespace Minions

open Finset

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]
variable (I : Inst U E)

/-- Units able to damage some target in `S`. -/
def able (S : Finset E) : Finset U := univ.filter fun u => ∃ e ∈ S, 0 < I.dmg u e

/-- A unit's best damage into `S`. -/
def best (S : Finset E) (u : U) : ℕ := S.sup fun e => I.dmg u e

/-- Damage still owed to the living targets of `S`. -/
def owed (S : Finset E) (s : St U E) : ℕ := ∑ e ∈ S, if e ∈ s.dead then 0 else I.hp e - s.acc e

/-- Damage the unused able units can still deal into `S`, at best. -/
def supply (S : Finset E) (s : St U E) : ℕ := ∑ u ∈ able I S, if u ∈ s.used then 0 else best I S u

theorem dmg_le_best {S : Finset E} {u : U} {e : E} (he : e ∈ S) : I.dmg u e ≤ best I S u :=
  le_sup (f := fun e => I.dmg u e) he

/-- An attack changes the supply only by its attacker's best damage. -/
theorem supply_atk (S : Finset E) {s : St U E} {u : U} {e' : E} (hnu : u ∉ s.used) :
    supply I S s = supply I S (apply I s (.atk u e')) + (if u ∈ able I S then best I S u else 0) := by
  have hrest : ∀ v, v ≠ u → ((if v ∈ s.used then 0 else best I S v) =
      (if v ∈ (apply I s (.atk u e')).used then 0 else best I S v)) := by
    intro v hv
    simp [apply, hv]
  by_cases hu : u ∈ able I S
  · unfold supply
    rw [← add_sum_erase _ _ hu, ← add_sum_erase _ _ hu,
      sum_congr rfl fun v hv => hrest v (ne_of_mem_erase hv)]
    simp [apply, hnu, hu]
    omega
  · unfold supply
    rw [sum_congr rfl fun v hv => hrest v (fun h => hu (h ▸ hv))]
    simp [hu]

/-- An attack lowers what is owed by at most its damage into `S`. -/
theorem owed_atk (S : Finset E) {s : St U E} {u : U} {e' : E} (hnd : e' ∉ s.dead) (hd : 0 < I.dmg u e') :
    owed I S s ≤ owed I S (apply I s (.atk u e')) + (if u ∈ able I S then best I S u else 0) := by
  have hrest : ∀ x, x ≠ e' → ((if x ∈ s.dead then 0 else I.hp x - s.acc x) =
      (if x ∈ (apply I s (.atk u e')).dead then 0 else I.hp x - (apply I s (.atk u e')).acc x)) := by
    intro x hx
    have hmem : x ∈ (apply I s (.atk u e')).dead ↔ x ∈ s.dead := by
      simp only [apply]; split_ifs <;> simp [hx]
    have hacc : (apply I s (.atk u e')).acc x = s.acc x := by
      simp only [apply]; exact Function.update_of_ne hx _ _
    by_cases h1 : x ∈ s.dead
    · simp [h1, hmem.2 h1]
    · simp [h1, (not_congr hmem).2 h1, hacc]
  by_cases he : e' ∈ S
  · have hu : u ∈ able I S := by simp only [able, mem_filter, mem_univ, true_and]; exact ⟨e', he, hd⟩
    have hb : I.dmg u e' ≤ best I S u := dmg_le_best I he
    unfold owed
    rw [← add_sum_erase _ _ he, ← add_sum_erase _ _ he,
      sum_congr rfl fun x hx => hrest x (ne_of_mem_erase hx), ite_eq_left_iff.2 fun h => absurd hu h]
    simp only [apply, hnd, ite_false, Function.update_self]
    split_ifs with hk hk2
    · omega
    · simp at hk2
    · omega
  · have : owed I S s = owed I S (apply I s (.atk u e')) :=
      sum_congr rfl fun x hx => hrest x (fun h => he (h ▸ hx))
    rw [this]; exact Nat.le_add_right _ _

/-- The invariant: along any realization (with or without `allowExile`, and without a necromancer win),
what is owed never exceeds the supply. -/
theorem owed_le_supply (hn : ∀ e, I.kill e = true → I.necro e = false) (S : Finset E)
    (hS : ∀ e ∈ S, I.kill e = true) {s : St U E} (h : Reach I s) :
    (∀ e ∈ s.dead, I.kill e = true) → owed I S s ≤ supply I S s := by
  induction h with
  | @done s hg =>
    intro hdead
    rcases hg with ⟨e, he, hne⟩ | ⟨_, _, hk⟩
    · -- a necromancer cannot die: only declared targets die, and none of them is the necromancer
      have := hn e (hdead e he)
      simp [this] at hne
    · have h0 : owed I S s = 0 := sum_eq_zero fun e he => by simp [hk e (hS e he)]
      rw [h0]; exact Nat.zero_le _
  | @step s a ha _ ih =>
    intro hdead
    cases a with
    | move u => exact ih hdead
    | exile u => exact ih hdead
    | atk u e' =>
      obtain ⟨hnu, _, _, hnd, hk, hd⟩ := ha
      have hdead' : ∀ e ∈ (apply I s (.atk u e')).dead, I.kill e = true := by
        intro e he
        simp only [apply] at he
        split_ifs at he
        · rcases mem_insert.1 he with rfl | he
          · exact hk
          · exact hdead e he
        · exact hdead e he
      have h1 := ih hdead'
      have h2 := supply_atk I S (e' := e') hnu
      have h3 := owed_atk I S hnd hd
      generalize (if u ∈ able I S then best I S u else 0) = c at h2 h3
      omega

/-- **The Hall bound (both `allowExile = false` and `allowExile = true`)**: a realizable declaration that does
not remove the necromancer satisfies, for every set `S` of declared targets,
`∑ hp ≤ ∑ best damage of the units able to hit S`. -/
theorem hall_bound (hn : ∀ e, I.kill e = true → I.necro e = false) (h : Realizable I) (S : Finset E)
    (hS : ∀ e ∈ S, I.kill e = true) : ∑ e ∈ S, I.hp e ≤ ∑ u ∈ able I S, best I S u := by
  have := owed_le_supply I hn S hS h (by simp [start])
  simpa [owed, supply, start] using this

/-- Monotone in the damage: the check computed on damage at least as generous as the declaration's real one
(a partial declaration's relaxation) passes whenever the real one does. -/
theorem hall_mono {S : Finset E} (D : U → E → ℕ) (hD : ∀ u e, I.dmg u e ≤ D u e)
    (h : ∑ e ∈ S, I.hp e ≤ ∑ u ∈ able I S, best I S u) :
    ∑ e ∈ S, I.hp e ≤ ∑ u ∈ univ.filter (fun u => ∃ e ∈ S, 0 < D u e), S.sup (fun e => D u e) := by
  refine h.trans ?_
  calc ∑ u ∈ able I S, best I S u
      ≤ ∑ u ∈ able I S, S.sup (fun e => D u e) :=
        sum_le_sum fun u _ => Finset.sup_mono_fun fun e _ => hD u e
    _ ≤ _ := by
        apply sum_le_sum_of_subset
        intro u hu
        simp only [able, mem_filter, mem_univ, true_and] at hu ⊢
        obtain ⟨e, he, hd⟩ := hu
        exact ⟨e, he, lt_of_lt_of_le hd (hD u e)⟩

end Minions
