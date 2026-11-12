import MinionsRealize.Model
import MinionsRealize.HallBound

/-!
# The contract of the cheap legality check: three verdicts

The search asks, of a complete declaration, "can it be realized?" many times, and wants a cheap answer. The cheap
check (`steps.rs`: `known_realizable` / `attack_part_fast`, the relaxed Hall test, the budgeted `exact_realize`)
may answer three ways, and the contract (user, 2026-11-11) is:

* `accept` only what is realizable,
* `reject` only what is not,
* `unknown` for everything else -- and `unknown` decides nothing.

`Check.Sound` states it. This file proves that

* a replayed action list is a sound reason to accept (`certCheck_sound`: what the fast realizers and the SAT witness
  replay do),
* a violated Hall bound is a sound reason to reject (`hallCheck_sound`, from `hall_bound`),
* sound checks chained "first decided verdict wins" stay sound (`Check.Sound.orElse`), so the whole cascade is sound
  as soon as each stage is,
* and that turning `unknown` into `reject` is **not** sound for any check that is ever undecided on a realizable
  declaration (`collapse_not_sound`). That was the bug of 2026-11-11: `resolve_witness` treated the exact search
  running out of budget (`Exact::Unknown`) like `Exact::Impossible`.
-/

namespace Minions

open Finset

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]

/-- What a legality check may say. -/
inductive Verdict
  | accept
  | reject
  | unknown
  deriving DecidableEq, Repr

/-- A check on complete declarations. -/
abbrev Check (U E : Type) [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E] := Inst U E → Verdict

/-- **The contract**: accepted declarations are realizable, rejected ones are not. Nothing is asked of `unknown`. -/
def Check.Sound (c : Check U E) : Prop :=
  ∀ I, (c I = .accept → Realizable I) ∧ (c I = .reject → ¬ Realizable I)

/-! ## Accepting: a replayed certificate -/

/-- Replay an action list: every action enabled when played, the goal reached at the end. -/
def run (I : Inst U E) : St U E → List (Act U E) → Bool
  | s, [] => decide (goal I s)
  | s, a :: l => decide (enabled I s a) && run I (apply I s a) l

theorem reach_of_run (I : Inst U E) {s : St U E} {l : List (Act U E)} (h : run I s l = true) : Reach I s := by
  induction l generalizing s with
  | nil => exact .done (by simpa [run] using h)
  | cons a l ih =>
    simp only [run, Bool.and_eq_true, decide_eq_true_eq] at h
    exact .step a h.1 (ih h.2)

/-- Accept iff the proposed action list (from any source: a fast realizer, a SAT model, a guess) replays. -/
def certCheck (cert : Inst U E → Option (List (Act U E))) : Check U E := fun I =>
  match cert I with
  | some l => if run I (start (U := U) (E := E)) l = true then .accept else .unknown
  | none => .unknown

/-- Whatever produced the action list, accepting on a successful replay is sound, and it never rejects. -/
theorem certCheck_sound (cert : Inst U E → Option (List (Act U E))) : (certCheck cert).Sound := by
  intro I
  cases hc : cert I with
  | none => simp [certCheck, hc]
  | some l =>
    by_cases hr : run I (start (U := U) (E := E)) l = true
    · have : certCheck cert I = .accept := by simp [certCheck, hc, hr]
      rw [this]
      exact ⟨fun _ => reach_of_run I hr, (fun h => nomatch h)⟩
    · simp [certCheck, hc, hr]

/-! ## Rejecting: the Hall bound -/

open Classical in
/-- Reject iff the proposed target set violates the Hall bound (and no declared target is the necromancer, whose
removal ends the game at once). -/
noncomputable def hallCheck (pick : Inst U E → Option (Finset E)) : Check U E := fun I =>
  match pick I with
  | some S =>
    if (∀ e, I.kill e = true → I.necro e = false) ∧ (∀ e ∈ S, I.kill e = true) ∧
        ∑ u ∈ able I S, best I S u < ∑ e ∈ S, I.hp e
    then .reject else .unknown
  | none => .unknown

/-- Whatever set is proposed, rejecting on a violated Hall bound is sound, and it never accepts. -/
theorem hallCheck_sound (pick : Inst U E → Option (Finset E)) : (hallCheck pick).Sound := by
  intro I
  cases hp : pick I with
  | none => simp [hallCheck, hp]
  | some S =>
    by_cases hv : (∀ e, I.kill e = true → I.necro e = false) ∧ (∀ e ∈ S, I.kill e = true) ∧
        ∑ u ∈ able I S, best I S u < ∑ e ∈ S, I.hp e
    · have : hallCheck pick I = .reject := by
        unfold hallCheck
        rw [hp]
        exact if_pos hv
      rw [this]
      refine ⟨(fun h => nomatch h), fun _ hr => ?_⟩
      have := hall_bound I hv.1 hr S hv.2.1
      omega
    · have : hallCheck pick I = .unknown := by
        unfold hallCheck
        rw [hp]
        exact if_neg hv
      rw [this]
      exact ⟨(fun h => nomatch h), (fun h => nomatch h)⟩

/-! ## Chaining checks -/

/-- The first decided verdict wins. -/
def Check.orElse (c d : Check U E) : Check U E := fun I =>
  match c I with
  | .unknown => d I
  | v => v

/-- A cascade of sound checks is sound. -/
theorem Check.Sound.orElse {c d : Check U E} (hc : c.Sound) (hd : d.Sound) : (c.orElse d).Sound := by
  intro I
  unfold Check.orElse
  cases h : c I with
  | accept => exact ⟨fun _ => (hc I).1 h, (fun h' => nomatch h')⟩
  | reject => exact ⟨(fun h' => nomatch h'), fun _ => (hc I).2 h⟩
  | unknown => exact hd I

/-- The cheap cascade -- replay a certificate, else try the Hall bound -- is sound. -/
theorem cheap_sound (cert : Inst U E → Option (List (Act U E))) (pick : Inst U E → Option (Finset E)) :
    ((certCheck cert).orElse (hallCheck pick)).Sound :=
  (certCheck_sound cert).orElse (hallCheck_sound pick)

/-- A sound check that always decides is exact. -/
theorem Check.Sound.exact {c : Check U E} (hc : c.Sound) (hd : ∀ I, c I ≠ .unknown) (I : Inst U E) :
    c I = .accept ↔ Realizable I := by
  refine ⟨(hc I).1, fun hr => ?_⟩
  cases h : c I with
  | accept => rfl
  | reject => exact absurd hr ((hc I).2 h)
  | unknown => exact absurd h (hd I)

/-! ## `unknown` is not `reject` -/

/-- The bug: treat an undecided declaration as impossible. -/
def Check.collapse (c : Check U E) : Check U E := fun I =>
  match c I with
  | .unknown => .reject
  | v => v

/-- Collapsing `unknown` into `reject` breaks the contract as soon as the check is undecided on one realizable
declaration -- e.g. a budgeted exact search that runs out on a legal turn. -/
theorem collapse_not_sound (c : Check U E) (I : Inst U E) (hu : c I = .unknown) (hr : Realizable I) :
    ¬ c.collapse.Sound := fun h =>
  (h I).2 (by simp [Check.collapse, hu]) hr

/-- Conversely the collapse is harmless exactly where the check was already exact: if it is sound after collapsing,
every declaration it left undecided is unrealizable. -/
theorem unknown_unrealizable_of_collapse_sound (c : Check U E) (h : c.collapse.Sound) (I : Inst U E)
    (hu : c I = .unknown) : ¬ Realizable I :=
  (h I).2 (by simp [Check.collapse, hu])

end Minions
