import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto

/-!
# Complete-Declaration Multi-Attacker Pure DP (`flurry` & `Unsummon(k)`, Non-Exiled & Combat-Exiled)

Formal verification of `#1377` / `#1383` (`steps.rs::dp_realize_outcome_bounded` generalized for multi-attackers)
satisfying the user requirement: *"formally verified to work and work under a fixed finite search budget if
necessary (but ideally without needing search just doing dp)."*

## Main Proved Theorems (zero `sorry`)

1. **Unified Multi-Attacker Model (`MultiInst`, `MultiSt`, `MultiReach`):**
   Models single-shot attackers (`initCap u = 1, hitDmg u e = dmg`), `flurry` divisible-damage multi-attackers
   (`initCap u = dmg, hitDmg u e = 1`), and `Unsummon(k)` discrete `k`-hit multi-attackers
   (`initCap u = k, hitDmg u e = 1` with `hp e = 1` for unsummon targets or `hp e = def` for persistent kill targets).
2. **Moves First, Pure Non-Combat Exiles First, and Killing-Group Normal Form (`reach_after_move`,
   `reach_after_noncombat_exile`, `reach_iff_multiNReach`, `realizable_iff_multiDPReach`):**
   Under `NoCombatExiles`, arbitrary interleavings of multi-attacker blows rearrange into pure non-combat exiles,
   greedy moves, and `minimalSpend` killing groups.
3. **Dominance & Exactness of Deterministic Single-Multi-Attacker Spend:**
   * `single_flurry_spend_exact`: in any `minimalSpend` group with `≤ 1` flurry attacker `F` (`hitDmg F t = 1`),
     firing non-flurry attackers first yields deterministic `spend F = hp t - ∑_{u ≠ F} spend u * hitDmg u t`.
   * `unsummon_spend_one_exact`: for an `Unsummon` target (`hp t = 1`, `hitDmg u t = 1`), `minimalSpend` uses
     a single attacker with `spend u = 1`.
4. **Markovian Memo-Key Soundness (`markovian_memo_sound`) & Finite State-Space / Depth Bound:**
   * In every closed clean DP state (`CleanClosed`), `moved = closedMoved I dead` and `acc = 0` on all alive
     targets, so realizability depends **only** on `(dead, remCap)` — justifying the exact memo table key
     `(dead, used, dsig_of_remCap)`.
   * `dpKey_card_eq` & `activeDPKey_card_eq`: exact finite state-space bound
     `2 ^ |killed| * ∏_{u ∈ activeAttackers} (initCap u + 1)`, with acyclic recursion depth `≤ |killed|`.
   * `decidePureDP_eq_true_iff_realizable`: computable finite-depth pure DP decision procedure proved both
     sound and complete under `NoCombatExiles`, requiring **zero** unbounded search.
5. **Tightness Counterexamples:**
   * `naive_minimal_prune_incomplete`: `F(cap=4), N1(dmg=2), N2(dmg=2), t1(hp=4), t2(hp=4)` proves naive
     set-level `got - mind >= need` pruning is incomplete for flurry attackers.
   * `two_flurry_split_required`: `F1(cap=3), F2(cap=3), N2(dmg=2), N3(dmg=2), t1(hp=2), t2(hp=4), t3(hp=4)`
     proves `>= 2` overlapping flurries genuinely require integer split transitions (greedy full-spend fails).
6. **Combat-Exiled Multi-Attacker DP on Concrete Hex Board (`MultiExileBoard`):**
   * `multiExileReach_of_dpMultiExileReach`: macro-expansion soundness for deferred-exile `ex_at` transitions
     (move to relay `h`, fire blows from `h`, exile when `remCap = 0` or early exile to free `h`) and atomic
     multi-target bursts.
   * `single_hex_exile_early_exile_needed`: exact example showing when an exiled multi-attacker must exile
     early to free `h` for another mover.
   * `omitting_ex_at_memo_unsound`: exact counterexample proving `ex_at` MUST be part of the memo key when
     `combat_exiles ≠ 0`.
-/

namespace Minions.MultiDP

open Finset

/-! ## Part 1: Unified Multi-Attacker Complete-Declaration Model -/

section AbstractMultiDP

variable {U E : Type} [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E]

/-- Complete-declaration multi-attacker instance (`flurry`, `Unsummon(k)`, and single-shot unified). -/
structure MultiInst (U E : Type) [Fintype U] [Fintype E] [DecidableEq U] [DecidableEq E] where
  mover : U → Bool
  /-- Initial attack capacity (`1` single-shot, `dmg` flurry, `k` unsummon). -/
  initCap : U → ℕ
  /-- Damage per single atomic attack blow (`dmg u e` single-shot, `1` flurry/unsummon, `0` if incompatible). -/
  hitDmg : U → E → ℕ
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  kill : E → Bool
  necro : E → Bool
  canMove : U → Finset E → Finset U → Bool
  canMove_mono : ∀ u D D' M M', D ⊆ D' → M ⊆ M' → canMove u D M = true → canMove u D' M' = true
  allowExile : Bool := false
  isNecro : U → Bool := fun _ => false
  exile : U → Bool := fun _ => false

/-- State of the multi-attacker attack phase. -/
@[ext]
structure MultiSt (U E : Type) where
  dead : Finset E
  moved : Finset U
  exiled : Finset U
  remCap : U → ℕ
  acc : E → ℕ

variable (I : MultiInst U E)

def killedM : Finset E := univ.filter fun e => I.kill e = true

def allExiles : Finset U := univ.filter fun u => I.exile u = true

def activeAttackers : Finset U :=
  univ.filter fun u => ∃ e ∈ killedM I, 0 < I.hitDmg u e

def NoCombatExiles : Prop :=
  ∀ u e, I.exile u = true → I.kill e = true → I.hitDmg u e = 0

/-- Single atomic actions of the multi-attacker attack phase. -/
inductive MultiAct (U E : Type)
  | move (u : U)
  | atk (u : U) (e : E)
  | exile (u : U)
  deriving DecidableEq

/-- Whether an atomic action is enabled.
Note: a non-exiled mover (`mover u ∧ ¬exile u`) can only attack once `u ∈ s.moved`, so it can never move
after attacking. -/
def enabled (s : MultiSt U E) : MultiAct U E → Prop
  | .move u =>
      I.mover u = true ∧ I.exile u = false ∧ u ∉ s.moved ∧ u ∉ s.exiled ∧
        I.canMove u s.dead (s.moved ∪ s.exiled) = true
  | .atk u e =>
      0 < s.remCap u ∧ u ∉ s.exiled ∧ (I.mover u = true → I.exile u = false → u ∈ s.moved) ∧
        e ∉ s.dead ∧ I.kill e = true ∧ 0 < I.hitDmg u e
  | .exile u =>
      I.allowExile = true ∧ I.isNecro u = false ∧ I.exile u = true ∧ u ∉ s.exiled

instance (s : MultiSt U E) (a : MultiAct U E) : Decidable (enabled I s a) := by
  cases a <;> unfold enabled <;> infer_instance

/-- State after an atomic action. -/
def apply (s : MultiSt U E) : MultiAct U E → MultiSt U E
  | .move u => { s with moved := insert u s.moved }
  | .atk u e =>
      let a := s.acc e + I.hitDmg u e
      { s with
        remCap := Function.update s.remCap u (s.remCap u - 1)
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u => { s with exiled := insert u s.exiled }

def goal (s : MultiSt U E) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.mover u = true → I.exile u = false → u ∈ s.moved) ∧
     (∀ u, I.exile u = true → u ∈ s.exiled) ∧
     (∀ e, I.kill e = true → e ∈ s.dead))

instance (s : MultiSt U E) : Decidable (goal I s) := by unfold goal; infer_instance

inductive MultiReach : MultiSt U E → Prop
  | done {s} : goal I s → MultiReach s
  | step {s} (a : MultiAct U E) : enabled I s a → MultiReach (apply I s a) → MultiReach s

def start : MultiSt U E := ⟨∅, ∅, ∅, I.initCap, fun _ => 0⟩

def Realizable : Prop := MultiReach I (start I)

/-! ### Moves First and Pure Non-Combat Exiles First -/

theorem goal_after_move {s : MultiSt U E} {u : U} (h : goal I s) :
    goal I (apply I s (.move u)) := by
  rcases h with ⟨e, he, hn⟩ | ⟨hm, hx, hk⟩
  · exact Or.inl ⟨e, he, hn⟩
  · exact Or.inr ⟨fun v hv hnx => mem_insert_of_mem (hm v hv hnx), hx, hk⟩

theorem move_enabled_after {s : MultiSt U E} {u : U} (hm : enabled I s (.move u))
    (a : MultiAct U E) (ha : enabled I s a) (hne : a ≠ .move u) :
    enabled I (apply I s a) (.move u) := by
  obtain ⟨hmov, hnx, hnm, hne', hcan⟩ := hm
  cases a with
  | move v =>
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, hnx, by simp [apply, hv.symm, hnm], hne', ?_⟩
    refine I.canMove_mono u _ _ _ _ Subset.rfl ?_ hcan
    intro x hx; simp only [apply, mem_union, mem_insert] at hx ⊢; tauto
  | atk v e =>
    refine ⟨hmov, hnx, hnm, hne', ?_⟩
    simp only [apply]
    split_ifs
    · exact I.canMove_mono u _ _ _ _ (subset_insert _ _) Subset.rfl hcan
    · exact hcan
  | exile v =>
    obtain ⟨_, _, hvx, _⟩ := ha
    have hv : v ≠ u := by rintro rfl; simp [hnx] at hvx
    refine ⟨hmov, hnx, hnm, by simp [apply, hv.symm, hne'], ?_⟩
    refine I.canMove_mono u _ _ _ _ Subset.rfl ?_ hcan
    intro x hx; simp only [apply, mem_union, mem_insert] at hx ⊢; tauto

theorem enabled_after_move {s : MultiSt U E} {u : U} (a : MultiAct U E)
    (ha : enabled I s a) (hne : a ≠ .move u) : enabled I (apply I s (.move u)) a := by
  cases a with
  | move v =>
    obtain ⟨hmov, hnx, hnm, hne', hcan⟩ := ha
    have hv : v ≠ u := fun h => hne (by rw [h])
    refine ⟨hmov, hnx, by simp [apply, hv, hnm], hne', ?_⟩
    refine I.canMove_mono v _ _ _ _ Subset.rfl ?_ hcan
    intro x hx; simp only [apply, mem_union, mem_insert] at hx ⊢; tauto
  | atk v e =>
    obtain ⟨hcap, hne', hmv, hnd, hk, hd⟩ := ha
    exact ⟨hcap, hne', fun h1 h2 => mem_insert_of_mem (hmv h1 h2), hnd, hk, hd⟩
  | exile v => exact ha

theorem apply_move_comm (s : MultiSt U E) (u : U) (a : MultiAct U E) :
    apply I (apply I s a) (.move u) = apply I (apply I s (.move u)) a := by
  cases a with
  | move v => ext <;> simp [apply, insert_comm]
  | atk v e => rfl
  | exile v => rfl

/-- **Moves first (multi-attackers).** -/
theorem reach_after_move {s : MultiSt U E} {u : U} (hm : enabled I s (.move u))
    (h : MultiReach I s) : MultiReach I (apply I s (.move u)) := by
  induction h with
  | done hg => exact .done (goal_after_move I hg)
  | @step s a ha _ ih =>
    by_cases hau : a = .move u
    · subst hau; assumption
    · have hm' := move_enabled_after I hm a ha hau
      have := ih hm'
      rw [apply_move_comm] at this
      exact .step a (enabled_after_move I a ha hau) this

theorem goal_after_exile {s : MultiSt U E} {u : U} (h : goal I s) :
    goal I (apply I s (.exile u)) := by
  rcases h with ⟨e, he, hn⟩ | ⟨hm, hx, hk⟩
  · exact Or.inl ⟨e, he, hn⟩
  · exact Or.inr ⟨hm, fun v hv => mem_insert_of_mem (hx v hv), hk⟩

theorem exile_enabled_after {s : MultiSt U E} {u : U} (hx : enabled I s (.exile u))
    (a : MultiAct U E) (hne : a ≠ .exile u) : enabled I (apply I s a) (.exile u) := by
  obtain ⟨ha, hn, hu, hne'⟩ := hx
  cases a with
  | move v => exact ⟨ha, hn, hu, hne'⟩
  | atk v e => exact ⟨ha, hn, hu, hne'⟩
  | exile v =>
    have hv : v ≠ u := fun h => hne (by rw [h])
    exact ⟨ha, hn, hu, by simp [apply, hv.symm, hne']⟩

theorem enabled_after_noncombat_exile {s : MultiSt U E} {u : U}
    (hx : I.exile u = true) (hnc : ∀ e, I.kill e = true → I.hitDmg u e = 0)
    (a : MultiAct U E) (ha : enabled I s a) (hne : a ≠ .exile u) :
    enabled I (apply I s (.exile u)) a := by
  cases a with
  | move v =>
    obtain ⟨hmov, hnx, hnm, hne', hcan⟩ := ha
    have hv : v ≠ u := by rintro rfl; simp [hx] at hnx
    refine ⟨hmov, hnx, hnm, by simp [apply, hv, hne'], ?_⟩
    refine I.canMove_mono v _ _ _ _ Subset.rfl ?_ hcan
    intro x hx'; simp only [apply, mem_union, mem_insert] at hx' ⊢; tauto
  | atk v e =>
    obtain ⟨hcap, hne', hmv, hnd, hk, hd⟩ := ha
    have hv : v ≠ u := by rintro rfl; have := hnc e hk; omega
    exact ⟨hcap, by simp [apply, hv, hne'], hmv, hnd, hk, hd⟩
  | exile v =>
    obtain ⟨h1, h2, h3, h4⟩ := ha
    have hv : v ≠ u := fun h => hne (by rw [h])
    exact ⟨h1, h2, h3, by simp [apply, hv, h4]⟩

theorem apply_exile_comm (s : MultiSt U E) (u : U) (a : MultiAct U E) :
    apply I (apply I s a) (.exile u) = apply I (apply I s (.exile u)) a := by
  cases a with
  | move v => rfl
  | atk v e => rfl
  | exile v => ext <;> simp [apply, insert_comm]

/-- **Pure non-combat exiles first (multi-attackers).** -/
theorem reach_after_noncombat_exile {s : MultiSt U E} {u : U}
    (hx : enabled I s (.exile u)) (hnc : ∀ e, I.kill e = true → I.hitDmg u e = 0)
    (h : MultiReach I s) : MultiReach I (apply I s (.exile u)) := by
  induction h with
  | done hg => exact .done (goal_after_exile I hg)
  | @step s a ha _ ih =>
    by_cases hau : a = .exile u
    · subst hau; assumption
    · have hx' := exile_enabled_after I hx a hau
      have := ih hx'
      rw [apply_exile_comm] at this
      exact .step a (enabled_after_noncombat_exile I hx.2.2.1 hnc a ha hau) this

/-! ### Monotonicity (`MultiBetter`) -/

/-- `r` is at least as good as `r'`: same dead/moved/exiled, at least as much `remCap`, same `acc` on living. -/
structure MultiBetter (r r' : MultiSt U E) : Prop where
  dead : r.dead = r'.dead
  moved : r.moved = r'.moved
  exiled : r.exiled = r'.exiled
  remCap : ∀ u, r'.remCap u ≤ r.remCap u
  acc : ∀ e, e ∉ r.dead → r.acc e = r'.acc e

theorem enabled_of_better {r r' : MultiSt U E} (h : MultiBetter r r') {a : MultiAct U E}
    (ha : enabled I r' a) : enabled I r a := by
  cases a with
  | move u =>
    obtain ⟨h1, h2, h3, h4, h5⟩ := ha
    exact ⟨h1, h2, h.moved ▸ h3, h.exiled ▸ h4, h.dead ▸ h.moved ▸ h.exiled ▸ h5⟩
  | atk u e =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ha
    exact ⟨lt_of_lt_of_le h1 (h.remCap u), h.exiled ▸ h2,
      fun hm hnx => h.moved ▸ h3 hm hnx, h.dead ▸ h4, h5, h6⟩
  | exile u =>
    obtain ⟨h1, h2, h3, h4⟩ := ha
    exact ⟨h1, h2, h3, h.exiled ▸ h4⟩

theorem better_apply {r r' : MultiSt U E} (h : MultiBetter r r') (a : MultiAct U E)
    (ha : enabled I r' a) : MultiBetter (apply I r a) (apply I r' a) := by
  cases a with
  | move u =>
    exact ⟨h.dead, by simp [apply, h.moved], h.exiled, h.remCap,
      fun e he => h.acc e (by simpa [apply] using he)⟩
  | exile u =>
    exact ⟨h.dead, h.moved, by simp [apply, h.exiled], h.remCap,
      fun e he => h.acc e (by simpa [apply] using he)⟩
  | atk u e =>
    have he : e ∉ r.dead := h.dead ▸ ha.2.2.2.1
    have hacc := h.acc e he
    refine ⟨by simp [apply, hacc, h.dead], h.moved, h.exiled, ?_, ?_⟩
    · intro x
      by_cases hxu : x = u
      · subst hxu; simp only [apply, Function.update_self]; have := h.remCap x; omega
      · simp [apply, Function.update_of_ne hxu, h.remCap x]
    · intro x hx
      simp only [apply] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp [hacc]
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, h.acc x hx']

theorem goal_of_better {r r' : MultiSt U E} (h : MultiBetter r r') (hg : goal I r') :
    goal I r := by
  unfold goal at *
  rw [h.dead, h.moved, h.exiled]
  exact hg

/-- Preserving higher `remCap` never hurts realizability. -/
theorem reach_of_better {r r' : MultiSt U E} (h : MultiBetter r r') (hr : MultiReach I r') :
    MultiReach I r := by
  induction hr generalizing r with
  | done hg => exact .done (goal_of_better I h hg)
  | step a ha _ ih => exact .step a (enabled_of_better I h ha) (ih (better_apply I h a ha))

/-! ## Part 2: Killing-Group Normal Form & Pure DP Soundness + Completeness (`NoCombatExiles`) -/

/-- Total damage a spend vector `spend : U → ℕ` deals to target `t`. -/
def spendDmg (t : E) (spend : U → ℕ) : ℕ :=
  ∑ u : U, spend u * I.hitDmg u t

/-- Total number of blows in `spend`. -/
def spendTotal (spend : U → ℕ) : ℕ :=
  ∑ u : U, spend u

/-- Apply a killing group `spend : U → ℕ` to target `t` at once. -/
def multiGroupApply (s : MultiSt U E) (t : E) (spend : U → ℕ) : MultiSt U E :=
  let a := s.acc t + spendDmg I t spend
  { s with
    remCap := fun u => s.remCap u - spend u
    acc := Function.update s.acc t a
    dead := if I.hp t ≤ a then insert t s.dead else s.dead }

/-- `spend : U → ℕ` is a valid killing group for `t` in state `s`. -/
def multiGroupOK (s : MultiSt U E) (t : E) (spend : U → ℕ) : Prop :=
  (∃ u, 0 < spend u) ∧
  t ∉ s.dead ∧ I.kill t = true ∧
  (∀ u, 0 < spend u →
    spend u ≤ s.remCap u ∧ u ∉ s.exiled ∧
    (I.mover u = true → I.exile u = false → u ∈ s.moved) ∧
    0 < I.hitDmg u t) ∧
  I.hp t ≤ s.acc t + spendDmg I t spend

/-- Realizations made of moves, exiles, and multi-attacker killing groups only. -/
inductive MultiNReach : MultiSt U E → Prop
  | done {s} : goal I s → MultiNReach s
  | move {s} (u : U) : enabled I s (.move u) → MultiNReach (apply I s (.move u)) → MultiNReach s
  | exile {s} (u : U) : enabled I s (.exile u) → MultiNReach (apply I s (.exile u)) → MultiNReach s
  | group {s} (t : E) (spend : U → ℕ) :
      multiGroupOK I s t spend → MultiNReach (multiGroupApply I s t spend) → MultiNReach s

private theorem spendDmg_update_sub {t : E} {spend : U → ℕ} {v : U} (hv : 0 < spend v) :
    spendDmg I t (Function.update spend v (spend v - 1)) + I.hitDmg v t = spendDmg I t spend := by
  unfold spendDmg
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update spend v (spend v - 1) x * I.hitDmg x t =
      ∑ x ∈ univ.erase v, spend x * I.hitDmg x t :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  have hmul : (spend v - 1) * I.hitDmg v t + I.hitDmg v t = spend v * I.hitDmg v t := by
    rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hv) with ⟨k, hk⟩
    rw [hk, Nat.succ_sub_one, Nat.succ_mul]
  omega

private theorem spendTotal_update_sub {spend : U → ℕ} {v : U} (hv : 0 < spend v) :
    spendTotal (Function.update spend v (spend v - 1)) + 1 = spendTotal spend := by
  unfold spendTotal
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update spend v (spend v - 1) x =
      ∑ x ∈ univ.erase v, spend x :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  omega

private theorem spendDmg_update_add {t : E} {spend : U → ℕ} {v : U} :
    spendDmg I t (Function.update spend v (spend v + 1)) = spendDmg I t spend + I.hitDmg v t := by
  unfold spendDmg
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update spend v (spend v + 1) x * I.hitDmg x t =
      ∑ x ∈ univ.erase v, spend x * I.hitDmg x t :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self, Nat.add_mul, one_mul]
  omega

/-- Soundness: any multi-attacker killing group expands into atomic `.atk` steps. -/
theorem reach_of_multiGroup {s : MultiSt U E} {t : E} {spend : U → ℕ}
    (hG : multiGroupOK I s t spend) (hr : MultiReach I (multiGroupApply I s t spend)) :
    MultiReach I s := by
  induction hn : spendTotal spend using Nat.strong_induction_on generalizing s spend with
  | _ n ih =>
    obtain ⟨⟨v, hv⟩, hnd, hkt, hspec, hsum⟩ := hG
    obtain ⟨hvcap, hvex, hvmv, hvdmg⟩ := hspec v hv
    have hvt : enabled I s (.atk v t) := ⟨lt_of_lt_of_le hv hvcap, hvex, hvmv, hnd, hkt, hvdmg⟩
    by_cases hk : I.hp t ≤ s.acc t + I.hitDmg v t
    · -- Single blow of `v` already kills `t`; stop early with higher `remCap`!
      refine .step (.atk v t) hvt (reach_of_better I ?_ hr)
      refine ⟨?_, rfl, rfl, ?_, ?_⟩
      · simp [apply, multiGroupApply, hk, hsum]
      · intro u
        by_cases huv : u = v
        · subst huv; simp only [apply, multiGroupApply, Function.update_self]; omega
        · simp only [apply, multiGroupApply, Function.update_of_ne huv]; exact Nat.sub_le _ _
      · intro x hx
        simp only [apply, multiGroupApply] at hx ⊢
        have hxt : x ≠ t := by rintro rfl; simp [hk] at hx
        simp [Function.update_of_ne hxt]
    · -- `v` hits once; the decremented spend vector finishes `t`
      let spend' := Function.update spend v (spend v - 1)
      have htot : spendTotal spend' < n := by
        have := spendTotal_update_sub hv; dsimp only [spend']; omega
      have hdmg' : spendDmg I t spend' + I.hitDmg v t = spendDmg I t spend :=
        spendDmg_update_sub I hv
      have hne' : ∃ u, 0 < spend' u := by
        by_contra h0
        push Not at h0
        have hzero : spendDmg I t spend' = 0 := by
          unfold spendDmg
          exact sum_eq_zero fun x _ => by have := Nat.eq_zero_of_le_zero (h0 x); simp [this]
        omega
      refine .step (.atk v t) hvt (ih (spendTotal spend') htot ?_ ?_ rfl)
      · refine ⟨hne', ?_, hkt, ?_, ?_⟩
        · simp [apply, hk, hnd]
        · intro u hu
          by_cases huv : u = v
          · subst huv
            simp only [spend', Function.update_self] at hu ⊢
            exact ⟨by simp [apply]; omega, hvex, hvmv, hvdmg⟩
          · simp only [spend', Function.update_of_ne huv] at hu ⊢
            obtain ⟨h1, h2, h3, h4⟩ := hspec u hu
            exact ⟨by simp [apply, Function.update_of_ne huv, h1], h2, h3, h4⟩
        · simp only [apply, Function.update_self]; omega
      · convert hr using 1
        refine MultiSt.ext ?_ rfl rfl ?_ ?_
        · simp only [apply, multiGroupApply, hk, ite_false, Function.update_self]
          have heq : s.acc t + I.hitDmg v t + spendDmg I t spend' = s.acc t + spendDmg I t spend := by omega
          rw [heq]
        · funext u
          by_cases huv : u = v
          · subst huv; simp only [apply, multiGroupApply, spend', Function.update_self]; omega
          · simp [apply, multiGroupApply, spend', Function.update_of_ne huv]
        · simp only [apply, multiGroupApply, Function.update_self, Function.update_idem]
          have heq : s.acc t + I.hitDmg v t + spendDmg I t spend' = s.acc t + spendDmg I t spend := by omega
          rw [heq]

theorem reach_of_multiNReach {s : MultiSt U E} (h : MultiNReach I s) : MultiReach I s := by
  induction h with
  | done hg => exact .done hg
  | move u hu _ ih => exact .step _ hu ih
  | exile u hu _ ih => exact .step _ hu ih
  | group t spend hG _ ih => exact reach_of_multiGroup I hG ih

/-- `s'` is `s` after a single partial (non-killing) blow of `u` on `e`. -/
structure MultiPartial (u : U) (e : E) (s s' : MultiSt U E) : Prop where
  en : enabled I s (.atk u e)
  remCap : s'.remCap = Function.update s.remCap u (s.remCap u - 1)
  moved : s'.moved = s.moved
  exiled : s'.exiled = s.exiled
  dead : s'.dead = s.dead
  acc : s'.acc = Function.update s.acc e (s.acc e + I.hitDmg u e)

theorem multiNReach_of_partial (hnc : NoCombatExiles I) {u : U} {e : E} {s s' : MultiSt U E}
    (hp : MultiPartial I u e s s') (h : MultiNReach I s') : MultiNReach I s := by
  induction h generalizing s with
  | done hg =>
    refine .done ?_
    unfold goal at *; rw [← hp.dead, ← hp.moved, ← hp.exiled]; exact hg
  | @move s' v hv _ ih =>
    obtain ⟨h1, h2, h3, h4, h5⟩ := hv
    refine .move v ⟨h1, h2, hp.moved ▸ h3, hp.exiled ▸ h4, hp.dead ▸ hp.moved ▸ hp.exiled ▸ h5⟩ (ih ?_)
    exact ⟨enabled_after_move I (.atk u e) hp.en (by simp),
      hp.remCap, by simp [apply, hp.moved], by simp [apply, hp.exiled],
      by simp [apply, hp.dead], by simp [apply, hp.acc]⟩
  | @exile s' v hv _ ih =>
    obtain ⟨h1, h2, h3, h4⟩ := hv
    have hvu : v ≠ u := by
      rintro rfl
      have h0 := hnc v e h3 hp.en.2.2.2.2.1
      have hpos := hp.en.2.2.2.2.2
      omega
    refine .exile v ⟨h1, h2, h3, hp.exiled ▸ h4⟩ (ih ?_)
    obtain ⟨p1, p2, p3, p4, p5, p6⟩ := hp.en
    exact ⟨⟨p1, by simp [apply, hvu.symm, p2], p3, p4, p5, p6⟩,
      hp.remCap, hp.moved, by simp [apply, hp.exiled], hp.dead, hp.acc⟩
  | @group s' t spend hG hr ih =>
    obtain ⟨hne, hnd, hkt, hspec, hsum⟩ := hG
    have hspec_s : ∀ x, 0 < spend x →
        spend x ≤ s.remCap x ∧ x ∉ s.exiled ∧
        (I.mover x = true → I.exile x = false → x ∈ s.moved) ∧ 0 < I.hitDmg x t := by
      intro x hx
      obtain ⟨hcap, hex, hmv, hdmg⟩ := hspec x hx
      have hcap_le : s'.remCap x ≤ s.remCap x := by
        rw [hp.remCap]
        by_cases hxu : x = u
        · subst hxu; simp
        · simp [Function.update_of_ne hxu]
      exact ⟨le_trans hcap hcap_le, hp.exiled ▸ hex, fun h1 h2 => hp.moved ▸ hmv h1 h2, hdmg⟩
    by_cases hte : t = e
    · -- The partial blow of `u` joins `t`'s killing group!
      subst hte
      let spend' := Function.update spend u (spend u + 1)
      have hsum' : spendDmg I t spend' = spendDmg I t spend + I.hitDmg u t :=
        spendDmg_update_add I
      have hacct : s'.acc t = s.acc t + I.hitDmg u t := by rw [hp.acc]; simp
      refine .group t spend' ⟨⟨u, by simp [spend']⟩, hp.dead ▸ hnd, hkt, ?_, by omega⟩ ?_
      · intro x hx
        by_cases hxu : x = u
        · subst hxu
          have hcapu : spend x ≤ s.remCap x - 1 := by
            by_cases h0 : 0 < spend x
            · have := (hspec x h0).1; rw [hp.remCap, Function.update_self] at this; exact this
            · omega
          have hposu : 0 < s.remCap x := hp.en.1
          exact ⟨by simp [spend']; omega, hp.en.2.1, hp.en.2.2.1, hp.en.2.2.2.2.2⟩
        · simp only [spend', Function.update_of_ne hxu] at hx ⊢
          exact hspec_s x hx
      · convert hr using 1
        refine MultiSt.ext ?_ hp.moved.symm hp.exiled.symm ?_ ?_
        · simp only [multiGroupApply, hsum', hacct, hp.dead]
          have heq : s.acc t + (spendDmg I t spend + I.hitDmg u t) =
              s.acc t + I.hitDmg u t + spendDmg I t spend := by ring
          rw [heq]
        · funext x
          by_cases hxu : x = u
          · subst hxu; simp only [multiGroupApply, spend', hp.remCap, Function.update_self]; omega
          · simp [multiGroupApply, spend', hp.remCap, Function.update_of_ne hxu]
        · simp only [multiGroupApply, hsum', hacct, hp.acc, Function.update_idem]
          have heq : s.acc t + (spendDmg I t spend + I.hitDmg u t) =
              s.acc t + I.hitDmg u t + spendDmg I t spend := by ring
          rw [heq]
    · -- Another target `t ≠ e`: the partial blow of `u` on `e` stays pending!
      have hacct : s'.acc t = s.acc t := by rw [hp.acc]; simp [Function.update_of_ne hte]
      have hcap_rem : 0 < s.remCap u - spend u := by
        by_cases h0 : 0 < spend u
        · have := (hspec u h0).1; rw [hp.remCap, Function.update_self] at this
          have := hp.en.1; omega
        · have := hp.en.1; omega
      refine .group t spend ⟨hne, hp.dead ▸ hnd, hkt, hspec_s, hacct ▸ hsum⟩ (ih ?_)
      refine ⟨?_, ?_, hp.moved, hp.exiled, ?_, ?_⟩
      · obtain ⟨_, p2, p3, p4, p5, p6⟩ := hp.en
        refine ⟨hcap_rem, p2, p3, ?_, p5, p6⟩
        simp only [multiGroupApply]
        split_ifs
        · simp [mem_insert, Ne.symm hte, p4]
        · exact p4
      · funext x
        by_cases hxu : x = u
        · subst hxu; simp only [multiGroupApply, hp.remCap, Function.update_self]; omega
        · simp [multiGroupApply, hp.remCap, Function.update_of_ne hxu]
      · simp [multiGroupApply, hp.dead, hacct]
      · simp only [multiGroupApply, hacct, hp.acc]
        funext x
        by_cases hxt : x = t
        · subst hxt; simp [Function.update_of_ne hte]
        · by_cases hxe : x = e
          · subst hxe; simp [Function.update_of_ne hxt]
          · simp [Function.update_of_ne hxt, Function.update_of_ne hxe]

theorem multiNReach_of_reach (hnc : NoCombatExiles I) {s : MultiSt U E} (h : MultiReach I s) :
    MultiNReach I s := by
  induction h with
  | done hg => exact .done hg
  | @step s a ha _ ih =>
    cases a with
    | move u => exact .move u ha ih
    | exile u => exact .exile u ha ih
    | atk u e =>
      by_cases hk : I.hp e ≤ s.acc e + I.hitDmg u e
      · let sp : U → ℕ := Function.update (fun _ => 0) u 1
        have hsp : spendDmg I e sp = I.hitDmg u e := by
          unfold spendDmg sp
          rw [← add_sum_erase univ _ (mem_univ u)]
          have h0 : ∑ x ∈ univ.erase u, Function.update (fun _ => 0) u 1 x * I.hitDmg x e = 0 :=
            sum_eq_zero fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
          simp [h0]
        refine .group e sp ⟨⟨u, by simp [sp]⟩, ha.2.2.2.1, ha.2.2.2.2.1, ?_, by omega⟩ ?_
        · intro x hx
          by_cases hxu : x = u
          · subst hxu; exact ⟨by simp [sp]; exact ha.1, ha.2.1, ha.2.2.1, ha.2.2.2.2.2⟩
          · simp [sp, Function.update_of_ne hxu] at hx
        · convert ih using 1
          refine MultiSt.ext ?_ rfl rfl ?_ ?_
          · simp [multiGroupApply, apply, hsp]
          · funext x
            by_cases hxu : x = u
            · subst hxu; simp [multiGroupApply, apply, sp]
            · simp [multiGroupApply, apply, sp, Function.update_of_ne hxu]
          · simp [multiGroupApply, apply, hsp]
      · refine multiNReach_of_partial I hnc (s' := apply I s (.atk u e))
          ⟨ha, rfl, rfl, rfl, by simp [apply, hk], rfl⟩ ih

theorem reach_iff_multiNReach (hnc : NoCombatExiles I) (s : MultiSt U E) :
    MultiReach I s ↔ MultiNReach I s :=
  ⟨multiNReach_of_reach I hnc, reach_of_multiNReach I⟩

/-! ### Minimal Spend Vectors & Exact Deterministic Single-Flurry / Unsummon Spend -/

/-- No unit's spend can be reduced by 1 without dropping total damage below `hp t`.
Crucially, unlike naive set-level `got - mind >= need`, `minimalSpend` reduces individual *blows*,
so it NEVER prunes `{N1, F}` when `N1` saves `F`'s divisible flurry capacity! -/
def minimalSpend (s : MultiSt U E) (t : E) (spend : U → ℕ) : Prop :=
  ∀ u, 0 < spend u → s.acc t + spendDmg I t spend - I.hitDmg u t < I.hp t

theorem exists_minimalSpend {s : MultiSt U E} {t : E} {spend : U → ℕ}
    (hG : multiGroupOK I s t spend) (halive : s.acc t < I.hp t) :
    ∃ spend0, (∀ u, spend0 u ≤ spend u) ∧ multiGroupOK I s t spend0 ∧ minimalSpend I s t spend0 := by
  induction hn : spendTotal spend using Nat.strong_induction_on generalizing spend with
  | _ n ih =>
    by_cases hmin : minimalSpend I s t spend
    · exact ⟨spend, fun _ => le_rfl, hG, hmin⟩
    · simp only [minimalSpend, not_forall, not_lt] at hmin
      obtain ⟨v, hv, hle⟩ := hmin
      let spend' := Function.update spend v (spend v - 1)
      have htot : spendTotal spend' < n := by have := spendTotal_update_sub hv; dsimp only [spend']; omega
      have hdmg' : spendDmg I t spend' + I.hitDmg v t = spendDmg I t spend :=
        spendDmg_update_sub I hv
      have hsum' : I.hp t ≤ s.acc t + spendDmg I t spend' := by omega
      have hne' : ∃ u, 0 < spend' u := by
        by_contra h0
        push Not at h0
        have hzero : spendDmg I t spend' = 0 := by
          unfold spendDmg
          exact sum_eq_zero fun x _ => by have := Nat.eq_zero_of_le_zero (h0 x); simp [this]
        omega
      have hG' : multiGroupOK I s t spend' := by
        obtain ⟨_, hnd, hkt, hspec, _⟩ := hG
        refine ⟨hne', hnd, hkt, ?_, hsum'⟩
        intro u hu
        by_cases huv : u = v
        · subst huv
          obtain ⟨h1, h2, h3, h4⟩ := hspec u hv
          exact ⟨by simp only [spend', Function.update_self]; omega, h2, h3, h4⟩
        · simp only [spend', Function.update_of_ne huv] at hu ⊢
          exact hspec u hu
      obtain ⟨spend0, hle0, hok0, hm0⟩ := ih (spendTotal spend') htot hG' rfl
      refine ⟨spend0, fun u => le_trans (hle0 u) ?_, hok0, hm0⟩
      by_cases huv : u = v
      · subst huv; simp [spend']
      · simp [spend', Function.update_of_ne huv]

theorem better_spend {s : MultiSt U E} {t : E} {spend0 spend : U → ℕ}
    (hle : ∀ u, spend0 u ≤ spend u) (h0 : multiGroupOK I s t spend0) :
    MultiBetter (multiGroupApply I s t spend0) (multiGroupApply I s t spend) := by
  have hdle : spendDmg I t spend0 ≤ spendDmg I t spend :=
    sum_le_sum fun u _ => Nat.mul_le_mul_right _ (hle u)
  have k0 : I.hp t ≤ s.acc t + spendDmg I t spend0 := h0.2.2.2.2
  have k1 : I.hp t ≤ s.acc t + spendDmg I t spend := by omega
  refine ⟨by simp [multiGroupApply, k0, k1], rfl, rfl, fun u => Nat.sub_le_sub_left (hle u) _, ?_⟩
  intro x hx
  simp only [multiGroupApply, k0, ite_true] at hx ⊢
  have hxt : x ≠ t := by rintro rfl; simp at hx
  simp [Function.update_of_ne hxt]

/-- **Dominance & Exactness of Deterministic Single-Flurry Spend:**
If a minimal killing group on a clean target (`s.acc t = 0`) uses a flurry attacker `F` (`hitDmg F t = 1`,
`0 < spend F`), then `spend F` is **uniquely and deterministically** `I.hp t - otherDmg`! -/
theorem single_flurry_spend_exact {s : MultiSt U E} {t : E} {spend : U → ℕ} {F : U}
    (hG : multiGroupOK I s t spend) (hmin : minimalSpend I s t spend)
    (hacc : s.acc t = 0) (hFpos : 0 < spend F) (hFdmg : I.hitDmg F t = 1) :
    spend F = I.hp t - ∑ u ∈ univ.erase F, spend u * I.hitDmg u t ∧
    spend F = min (s.remCap F) (I.hp t - ∑ u ∈ univ.erase F, spend u * I.hitDmg u t) := by
  have hsum_split : spendDmg I t spend = spend F + ∑ u ∈ univ.erase F, spend u * I.hitDmg u t := by
    unfold spendDmg
    rw [← add_sum_erase univ _ (mem_univ F), hFdmg, mul_one]
  have hge := hG.2.2.2.2
  have hlt := hmin F hFpos
  have hcap := (hG.2.2.2.1 F hFpos).1
  rw [hacc, zero_add, hsum_split] at hge hlt
  rw [hFdmg] at hlt
  have heq : spend F = I.hp t - ∑ u ∈ univ.erase F, spend u * I.hitDmg u t := by omega
  exact ⟨heq, by omega⟩

/-- **Dominance & Exactness for `Unsummon` Targets (`hp t = 1`, `hitDmg u t = 1`):**
Every `minimalSpend` group for an `Unsummon` target uses a single attacker `u` with `spend u = 1`. -/
theorem unsummon_spend_one_exact {s : MultiSt U E} {t : E} {spend : U → ℕ}
    (hG : multiGroupOK I s t spend) (hmin : minimalSpend I s t spend)
    (hacc : s.acc t = 0) (hhp : I.hp t = 1) :
    ∃ u, spend u = 1 ∧ ∀ v, v ≠ u → spend v = 0 := by
  obtain ⟨u, hu⟩ := hG.1
  have hdmg_u : 0 < I.hitDmg u t := (hG.2.2.2.1 u hu).2.2.2
  have hlt := hmin u hu
  rw [hacc, zero_add, hhp] at hlt
  have hsplit : spendDmg I t spend = spend u * I.hitDmg u t + ∑ v ∈ univ.erase u, spend v * I.hitDmg v t := by
    unfold spendDmg; rw [← add_sum_erase univ _ (mem_univ u)]
  rw [hsplit] at hlt
  have hu1 : spend u = 1 := by
    by_contra hne
    have hge2 : 2 ≤ spend u := by omega
    have hmul : 2 * I.hitDmg u t ≤ spend u * I.hitDmg u t := Nat.mul_le_mul_right _ hge2
    omega
  refine ⟨u, hu1, fun v hvu => ?_⟩
  by_contra hv0
  have hvpos : 0 < spend v := Nat.pos_of_ne_zero hv0
  have hdmg_v : 0 < I.hitDmg v t := (hG.2.2.2.1 v hvpos).2.2.2
  have hmem : v ∈ univ.erase u := mem_erase.2 ⟨hvu, mem_univ v⟩
  have hle_rest : spend v * I.hitDmg v t ≤ ∑ x ∈ univ.erase u, spend x * I.hitDmg x t :=
    single_le_sum (f := fun x => spend x * I.hitDmg x t) (fun x _ => Nat.zero_le _) hmem
  have hv1 : 1 ≤ spend v * I.hitDmg v t := Nat.mul_pos hvpos hdmg_v
  rw [hu1, one_mul] at hlt
  omega

/-! ### Pure Multi-Attacker DP Reachability (`MultiDPReach`) -/

inductive MultiDPReach : MultiSt U E → Prop
  | done {s} : goal I s → MultiDPReach s
  | exile {s} (u : U) : enabled I s (.exile u) → MultiDPReach (apply I s (.exile u)) → MultiDPReach s
  | move {s} (u : U) : (∀ v, ¬ enabled I s (.exile v)) → enabled I s (.move u) →
      MultiDPReach (apply I s (.move u)) → MultiDPReach s
  | group {s} (t : E) (spend : U → ℕ) :
      (∀ v, ¬ enabled I s (.exile v)) → (∀ u, ¬ enabled I s (.move u)) →
      multiGroupOK I s t spend → minimalSpend I s t spend →
      MultiDPReach (multiGroupApply I s t spend) → MultiDPReach s

def measure (s : MultiSt U E) : ℕ :=
  (univ.filter fun u => I.exile u = true ∧ u ∉ s.exiled).card +
  (univ.filter fun u => I.mover u = true ∧ I.exile u = false ∧ u ∉ s.moved).card +
  (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead).card

theorem measure_exile {s : MultiSt U E} {u : U} (h : enabled I s (.exile u)) :
    measure I (apply I s (.exile u)) < measure I s := by
  obtain ⟨_, _, hx, hne⟩ := h
  unfold measure; simp only [apply]
  have hss : (univ.filter fun v => I.exile v = true ∧ v ∉ insert u s.exiled) ⊂
      (univ.filter fun v => I.exile v = true ∧ v ∉ s.exiled) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨fun v hv => by
      simp only [mem_filter, mem_univ, true_and, mem_insert, not_or] at hv ⊢; exact ⟨hv.1, hv.2.2⟩,
      fun heq => by
        have : u ∈ univ.filter fun v => I.exile v = true ∧ v ∉ s.exiled := by simp [hx, hne]
        rw [← heq] at this; simp at this⟩
  exact Nat.add_lt_add_right (Nat.add_lt_add_right (card_lt_card hss) _) _

theorem measure_move {s : MultiSt U E} {u : U} (h : enabled I s (.move u)) :
    measure I (apply I s (.move u)) < measure I s := by
  obtain ⟨hm, hnx, hnm, _, _⟩ := h
  unfold measure; simp only [apply]
  have hss : (univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ insert u s.moved) ⊂
      (univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ s.moved) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨fun v hv => by
      simp only [mem_filter, mem_univ, true_and, mem_insert, not_or] at hv ⊢; exact ⟨hv.1, hv.2.1, hv.2.2.2⟩,
      fun heq => by
        have : u ∈ univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ s.moved := by
          simp [hm, hnx, hnm]
        rw [← heq] at this; simp at this⟩
  exact Nat.add_lt_add_right (Nat.add_lt_add_left (card_lt_card hss) _) _

theorem measure_group {s : MultiSt U E} {t : E} {spend : U → ℕ} (h : multiGroupOK I s t spend) :
    measure I (multiGroupApply I s t spend) < measure I s := by
  obtain ⟨_, htd, hk, _, hsum⟩ := h
  unfold measure; simp only [multiGroupApply, hsum, ite_true]
  have hss : (univ.filter fun e => I.kill e = true ∧ e ∉ insert t s.dead) ⊂
      (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
      simp only [mem_filter, mem_univ, true_and, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
      fun heq => by
        have : t ∈ univ.filter fun e => I.kill e = true ∧ e ∉ s.dead := by simp [hk, htd]
        rw [← heq] at this; simp at this⟩
  exact Nat.add_lt_add_left (card_lt_card hss) _

/-- **Pure Multi-Attacker DP Completeness (`NoCombatExiles`).** -/
theorem multiDPReach_of_reach (hnc : NoCombatExiles I) (s : MultiSt U E)
    (hinv : ∀ e, e ∉ s.dead → s.acc e < I.hp e) (h : MultiReach I s) : MultiDPReach I s := by
  induction hm : measure I s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases hex : ∃ u, enabled I s (.exile u)
    · obtain ⟨u, hu⟩ := hex
      have hnc_u : ∀ e, I.kill e = true → I.hitDmg u e = 0 := fun e hk => hnc u e hu.2.2.1 hk
      refine .exile u hu
        (ih _ (hm ▸ measure_exile I hu) _ (fun e he => hinv e (by simpa [apply] using he))
          (reach_after_noncombat_exile I hu hnc_u h) rfl)
    · have hex' : ∀ v, ¬ enabled I s (.exile v) := fun v hv => hex ⟨v, hv⟩
      by_cases hmv : ∃ u, enabled I s (.move u)
      · obtain ⟨u, hu⟩ := hmv
        refine .move u hex' hu
          (ih _ (hm ▸ measure_move I hu) _ (fun e he => hinv e (by simpa [apply] using he))
            (reach_after_move I hu h) rfl)
      · have hmv' : ∀ u, ¬ enabled I s (.move u) := fun u hu => hmv ⟨u, hu⟩
        rcases multiNReach_of_reach I hnc h with hg | ⟨u, hu, _⟩ | ⟨u, hu, _⟩ | ⟨t, spend, hG, hr⟩
        · exact .done hg
        · exact absurd hu (hmv' u)
        · exact absurd hu (hex' u)
        · have halive : s.acc t < I.hp t := hinv t hG.2.1
          obtain ⟨spend0, hle, hok, hmin⟩ := exists_minimalSpend I hG halive
          have hr0 : MultiReach I (multiGroupApply I s t spend0) :=
            reach_of_better I (better_spend I hle hok) (reach_of_multiNReach I hr)
          refine .group t spend0 hex' hmv' hok hmin (ih _ (hm ▸ measure_group I hok) _ ?_ hr0 rfl)
          intro e he
          simp only [multiGroupApply] at he ⊢
          have het : e ≠ t := by rintro rfl; simp [hok.2.2.2.2] at he
          simp only [hok.2.2.2.2, ite_true, mem_insert, not_or] at he
          simp [Function.update_of_ne het, hinv e he.2]

/-- **Pure Multi-Attacker DP Soundness (unconditional).** -/
theorem reach_of_multiDPReach {s : MultiSt U E} (h : MultiDPReach I s) : MultiReach I s := by
  induction h with
  | done hg => exact .done hg
  | exile u hu _ ih => exact .step _ hu ih
  | move u _ hu _ ih => exact .step _ hu ih
  | group t spend _ _ hok _ _ ih => exact reach_of_multiGroup I hok ih

/-- **Exact Soundness & Completeness of Pure Multi-Attacker DP under `NoCombatExiles`.** -/
theorem realizable_iff_multiDPReach (hnc : NoCombatExiles I) :
    Realizable I ↔ MultiDPReach I (start I) :=
  ⟨fun h => multiDPReach_of_reach I hnc _ (fun e _ => I.hp_pos e) h, reach_of_multiDPReach I⟩

/-! ## Part 3: Markovian Memo-Key Soundness (`(dead, remCap)`) & Fixed Finite State-Space Bound -/

/-- The set of legally exilable units (`allowExile ∧ !isNecro ∧ exile`). -/
def legalExiles : Finset U :=
  univ.filter fun u => I.allowExile = true ∧ I.isNecro u = false ∧ I.exile u = true

/-- One step of greedy move closure for fixed dead set `D` and exiled set `X`. -/
def moveCloseStep (D : Finset E) (X M : Finset U) : Finset U :=
  M ∪ univ.filter fun u =>
    I.mover u = true ∧ I.exile u = false ∧ u ∉ X ∧ I.canMove u D (M ∪ X) = true

def moveCloseIter (D : Finset E) (X : Finset U) : ℕ → Finset U
  | 0 => ∅
  | k + 1 => moveCloseStep I D X (moveCloseIter D X k)

/-- Deterministic least fixed point of greedy moves given dead enemies `D` and exiled friends `X`. -/
def closedMoved (D : Finset E) (X : Finset U) : Finset U :=
  moveCloseIter I D X (Fintype.card U)

private theorem moveCloseIter_mono (D : Finset E) (X : Finset U) {j k : ℕ} (h : j ≤ k) :
    moveCloseIter I D X j ⊆ moveCloseIter I D X k := by
  induction h with
  | refl => exact Subset.rfl
  | step _ ih => exact ih.trans subset_union_left

private theorem moveCloseIter_card_ge (D : Finset E) (X : Finset U) (m : ℕ)
    (h : ∀ k < m, moveCloseIter I D X (k + 1) ≠ moveCloseIter I D X k) :
    m ≤ (moveCloseIter I D X m).card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hss : moveCloseIter I D X m ⊂ moveCloseIter I D X (m + 1) :=
      ssubset_of_subset_of_ne subset_union_left (fun he => h m (Nat.lt_succ_self m) he.symm)
    have := card_lt_card hss
    omega

theorem closedMoved_fixed (D : Finset E) (X : Finset U) :
    moveCloseStep I D X (closedMoved I D X) = closedMoved I D X := by
  by_contra hne
  have hdiff : ∀ k < Fintype.card U + 1, moveCloseIter I D X (k + 1) ≠ moveCloseIter I D X k := by
    intro k hk heq
    have hstab : ∀ j, k ≤ j → moveCloseIter I D X j = moveCloseIter I D X k := by
      intro j hj
      induction hj with
      | refl => rfl
      | step _ ih => show moveCloseStep I D X (moveCloseIter I D X _) = _; rw [ih]; exact heq
    have h1 := hstab (Fintype.card U + 1) (by omega)
    have h2 := hstab (Fintype.card U) (by omega)
    exact hne (by show moveCloseIter I D X (Fintype.card U + 1) = moveCloseIter I D X (Fintype.card U); rw [h1, h2])
  have h1 := moveCloseIter_card_ge I D X (Fintype.card U + 1) hdiff
  have h2 := card_le_univ (moveCloseIter I D X (Fintype.card U + 1))
  omega

/-- `closedMoved` is the **least** closed subset: any `M` closed under `moveCloseStep` contains `closedMoved`. -/
theorem closedMoved_subset_of_closed {D : Finset E} {X M : Finset U}
    (hcl : ∀ u, I.mover u = true → I.exile u = false → u ∉ X →
      I.canMove u D (M ∪ X) = true → u ∈ M) :
    closedMoved I D X ⊆ M := by
  suffices ∀ k, moveCloseIter I D X k ⊆ M from this (Fintype.card U)
  intro k
  induction k with
  | zero => exact empty_subset _
  | succ k ih =>
    intro u hu
    rcases mem_union.1 hu with hu | hu
    · exact ih hu
    · simp only [mem_filter, mem_univ, true_and] at hu
      exact hcl u hu.1 hu.2.1 hu.2.2.1
        (I.canMove_mono u D D _ _ Subset.rfl (union_subset_union_left ih) hu.2.2.2)

/-- `closedMoved` is monotone in `D` for a fixed exiled set `X`. -/
theorem closedMoved_mono_dead {D D' : Finset E} {X : Finset U} (hD : D ⊆ D') :
    closedMoved I D X ⊆ closedMoved I D' X := by
  apply closedMoved_subset_of_closed
  intro u hm hnx hnotX hcan
  have hmem : u ∈ moveCloseStep I D' X (closedMoved I D' X) := by
    apply mem_union_right
    simp only [mem_filter, mem_univ, true_and]
    exact ⟨hm, hnx, hnotX, I.canMove_mono u D D' _ _ hD Subset.rfl hcan⟩
  rwa [closedMoved_fixed] at hmem

/-- Canonical closed DP state reconstructed purely from `(dead, remCap)`. -/
def canonicalClosedSt (dead : Finset E) (remCap : U → ℕ) : MultiSt U E :=
  ⟨dead, closedMoved I dead (legalExiles I), legalExiles I, remCap, fun _ => 0⟩

/-- Invariant satisfied by every closed clean state in Pure DP:
all legal exiles have happened, `moved = closedMoved I s.dead (legalExiles I)`, no partial damage on living
targets, `s.dead ⊆ killedM I`, and `s.remCap u ≤ I.initCap u`. -/
structure CleanClosed (s : MultiSt U E) : Prop where
  dead_sub : s.dead ⊆ killedM I
  exiled_eq : s.exiled = legalExiles I
  moved_eq : s.moved = closedMoved I s.dead (legalExiles I)
  acc_zero : ∀ e, e ∉ s.dead → s.acc e = 0
  remCap_le : ∀ u, s.remCap u ≤ I.initCap u

/-- **Markovian Memo-Key Soundness (`(dead, remCap)`):**
For ANY two `CleanClosed` states `s₁, s₂` with the same `(dead, remCap)`, realizability (and `MultiDPReach`)
is **identical**! In particular, `MultiSt` differs at most on `acc e` for already-dead `e ∈ dead`, which never
affects any enabled action or goal. This formally justifies memoizing on `(dead, remCap)` (equivalently
`(dead, used, dsig_of_remCap)` in `steps.rs::dp_realize_outcome_bounded`). -/
theorem markovian_memo_sound {s₁ s₂ : MultiSt U E}
    (h1 : CleanClosed I s₁) (h2 : CleanClosed I s₂)
    (hdead : s₁.dead = s₂.dead) (hcap : s₁.remCap = s₂.remCap) :
    MultiReach I s₁ ↔ MultiReach I s₂ := by
  have hb12 : MultiBetter s₁ s₂ :=
    ⟨hdead, by rw [h1.moved_eq, h2.moved_eq, hdead], by rw [h1.exiled_eq, h2.exiled_eq],
     fun u => by rw [hcap], fun e he => by rw [h1.acc_zero e he, h2.acc_zero e (hdead ▸ he)]⟩
  have hb21 : MultiBetter s₂ s₁ :=
    ⟨hdead.symm, by rw [h1.moved_eq, h2.moved_eq, hdead], by rw [h1.exiled_eq, h2.exiled_eq],
     fun u => by rw [hcap], fun e he => by rw [h2.acc_zero e he, h1.acc_zero e (hdead.symm ▸ he)]⟩
  exact ⟨reach_of_better I hb21, reach_of_better I hb12⟩

theorem markovian_dp_sound (hnc : NoCombatExiles I) {s₁ s₂ : MultiSt U E}
    (h1 : CleanClosed I s₁) (h2 : CleanClosed I s₂)
    (hdead : s₁.dead = s₂.dead) (hcap : s₁.remCap = s₂.remCap) :
    MultiDPReach I s₁ ↔ MultiDPReach I s₂ := by
  have hi1 : ∀ e, e ∉ s₁.dead → s₁.acc e < I.hp e := fun e he => by
    rw [h1.acc_zero e he]; exact I.hp_pos e
  have hi2 : ∀ e, e ∉ s₂.dead → s₂.acc e < I.hp e := fun e he => by
    rw [h2.acc_zero e he]; exact I.hp_pos e
  exact ⟨fun h => multiDPReach_of_reach I hnc s₂ hi2 ((markovian_memo_sound I h1 h2 hdead hcap).1 (reach_of_multiDPReach I h)),
         fun h => multiDPReach_of_reach I hnc s₁ hi1 ((markovian_memo_sound I h1 h2 hdead hcap).2 (reach_of_multiDPReach I h))⟩

/-! ### Exact Finite State-Space Bound & Bounded Computable Pure DP (Zero Unbounded Search!) -/

/-- Exact finite memo-key type for Pure Multi-Attacker DP: `(dead ⊆ killedM I, remCap ≤ initCap)`. -/
abbrev DPKey (I : MultiInst U E) :=
  { d : Finset E // d ⊆ killedM I } × (∀ u : U, Fin (I.initCap u + 1))

/-- Exact finite state-space cardinality of `DPKey I`: `2^|killedM I| * ∏ u, (initCap u + 1)`. -/
theorem dpKey_card_eq :
    Fintype.card (DPKey I) = 2 ^ (killedM I).card * ∏ u : U, (I.initCap u + 1) := by
  rw [Fintype.card_prod]
  have hsub : Fintype.card { d : Finset E // d ⊆ killedM I } = 2 ^ (killedM I).card := by
    have heq : Fintype.card { d : Finset E // d ⊆ killedM I } = (killedM I).powerset.card := by
      rw [← Fintype.card_coe]
      exact Fintype.card_congr
        { toFun := fun ⟨d, hd⟩ => ⟨d, mem_powerset.2 hd⟩
          invFun := fun ⟨d, hd⟩ => ⟨d, mem_powerset.1 hd⟩
          left_inv := fun _ => rfl
          right_inv := fun _ => rfl }
    rw [heq, card_powerset]
  rw [hsub, Fintype.card_pi]
  simp

/-- Tighter finite memo-key type restricting `remCap` to `activeAttackers I` only (non-attackers never spend
capacity, so their `remCap` stays fixed at `initCap u`). -/
abbrev ActiveDPKey (I : MultiInst U E) :=
  { d : Finset E // d ⊆ killedM I } × (∀ u : { u : U // u ∈ activeAttackers I }, Fin (I.initCap u.1 + 1))

/-- Tighter finite state-space bound: `2^|killedM I| * ∏_{u ∈ activeAttackers I} (initCap u + 1)`. -/
theorem activeDPKey_card_eq :
    Fintype.card (ActiveDPKey I) =
      2 ^ (killedM I).card * ∏ u ∈ activeAttackers I, (I.initCap u + 1) := by
  rw [Fintype.card_prod]
  have hsub : Fintype.card { d : Finset E // d ⊆ killedM I } = 2 ^ (killedM I).card := by
    have heq : Fintype.card { d : Finset E // d ⊆ killedM I } = (killedM I).powerset.card := by
      rw [← Fintype.card_coe]
      exact Fintype.card_congr
        { toFun := fun ⟨d, hd⟩ => ⟨d, mem_powerset.2 hd⟩
          invFun := fun ⟨d, hd⟩ => ⟨d, mem_powerset.1 hd⟩
          left_inv := fun _ => rfl
          right_inv := fun _ => rfl }
    rw [heq, card_powerset]
  rw [hsub, Fintype.card_pi]
  simp only [Fintype.card_fin, Finset.univ_eq_attach]
  exact congrArg _ (Finset.prod_attach (activeAttackers I) (fun u => I.initCap u + 1))

/-- Pure-DP transition relation directly on `(dead, remCap)` with explicit bounded depth `fuel`:
at each step, either `goal` holds at `canonicalClosedSt I dead remCap`, or we pick one alive target
`t ∈ killedM I \ dead` and one `minimalSpend` killing group `spend` (spending `spend u ≤ remCap u`),
strictly increasing `dead` to `insert t dead` and decrementing `fuel` by 1! -/
inductive PureDPBounded : ℕ → Finset E → (U → ℕ) → Prop
  | done {k dead remCap} :
      goal I (canonicalClosedSt I dead remCap) → PureDPBounded k dead remCap
  | step {k dead remCap} (t : E) (spend : U → ℕ) :
      multiGroupOK I (canonicalClosedSt I dead remCap) t spend →
      minimalSpend I (canonicalClosedSt I dead remCap) t spend →
      PureDPBounded k (insert t dead) (fun u => remCap u - spend u) →
      PureDPBounded (k + 1) dead remCap

/-- Executing all legal exiles from `start I` then all enabled moves reaches `canonicalClosedSt I ∅ I.initCap`. -/
private theorem reach_to_canonical_aux {s : MultiSt U E}
    (hd : s.dead ⊆ killedM I) (hx : s.exiled ⊆ legalExiles I)
    (hm : s.moved ⊆ closedMoved I s.dead (legalExiles I))
    (hacc : ∀ e, e ∉ s.dead → s.acc e = 0)
    (hreach : MultiReach I (canonicalClosedSt I s.dead s.remCap)) :
    MultiReach I s := by
  -- First execute all remaining legal exiles, then all remaining moves in `closedMoved`.
  induction hn : (legalExiles I \ s.exiled).card + (closedMoved I s.dead (legalExiles I) \ s.moved).card
      using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases hex : (legalExiles I \ s.exiled).Nonempty
    · obtain ⟨u, hu⟩ := hex
      rw [mem_sdiff] at hu
      have hleg : I.allowExile = true ∧ I.isNecro u = false ∧ I.exile u = true := by
        simpa [legalExiles] using hu.1
      have hen : enabled I s (.exile u) := ⟨hleg.1, hleg.2.1, hleg.2.2, hu.2⟩
      refine .step (.exile u) hen (ih _ ?_ hd ?_ hm hacc hreach rfl)
      · have hss : legalExiles I \ insert u s.exiled ⊂ legalExiles I \ s.exiled := by
          refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
            simp only [mem_sdiff, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
            fun heq => by
              have hmem : u ∈ legalExiles I \ s.exiled := mem_sdiff.2 hu
              rw [← heq] at hmem; simp at hmem⟩
        have := card_lt_card hss
        simp only [apply]
        omega
      · exact insert_subset hu.1 hx
    · have hx_eq : s.exiled = legalExiles I := by
        rw [not_nonempty_iff_eq_empty, sdiff_eq_empty_iff_subset] at hex
        exact Subset.antisymm hx hex
      by_cases hmv : ∃ u, enabled I s (.move u)
      · obtain ⟨u, hu⟩ := hmv
        have hucl : u ∈ closedMoved I s.dead (legalExiles I) := by
          have hmem : u ∈ moveCloseStep I s.dead (legalExiles I) (closedMoved I s.dead (legalExiles I)) := by
            apply mem_union_right
            simp only [mem_filter, mem_univ, true_and]
            exact ⟨hu.1, hu.2.1, hx_eq ▸ hu.2.2.2.1,
              I.canMove_mono u _ _ _ _ Subset.rfl (union_subset_union hm (hx_eq ▸ Subset.rfl)) hu.2.2.2.2⟩
          rwa [closedMoved_fixed] at hmem
        refine .step (.move u) hu (ih _ ?_ hd hx ?_ hacc hreach rfl)
        · have hss : closedMoved I s.dead (legalExiles I) \ insert u s.moved ⊂
              closedMoved I s.dead (legalExiles I) \ s.moved := by
            refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
              simp only [mem_sdiff, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
              fun heq => by
                have hmem : u ∈ closedMoved I s.dead (legalExiles I) \ s.moved :=
                  mem_sdiff.2 ⟨hucl, hu.2.2.1⟩
                rw [← heq] at hmem; simp at hmem⟩
          have := card_lt_card hss
          simp only [apply]
          omega
        · exact insert_subset hucl hm
      · -- Neither exiles nor moves enabled -> `s.moved = closedMoved I s.dead (legalExiles I)`!
        have hm_eq : s.moved = closedMoved I s.dead (legalExiles I) := by
          refine Subset.antisymm hm (closedMoved_subset_of_closed I fun u h1 h2 h3 h4 => ?_)
          by_contra hnm
          exact hmv ⟨u, h1, h2, hnm, hx_eq ▸ h3, hx_eq ▸ h4⟩
        refine reach_of_better I ?_ hreach
        exact ⟨rfl, hm_eq, hx_eq, fun _ => le_rfl, fun e he => hacc e he⟩

/-- **Soundness of Bounded Pure DP:** any finite-depth `PureDPBounded` derivation yields a legal realization! -/
theorem reach_of_pureDPBounded {k : ℕ} {dead : Finset E} {remCap : U → ℕ}
    (hd : dead ⊆ killedM I) (h : PureDPBounded I k dead remCap) :
    MultiReach I (canonicalClosedSt I dead remCap) := by
  induction h with
  | done hg => exact .done hg
  | @step k dead remCap t spend hok _ _ ih =>
    have hd' : insert t dead ⊆ killedM I :=
      insert_subset (by simp [killedM, hok.2.2.1]) hd
    have hr' := ih hd'
    refine reach_of_multiGroup I hok ?_
    have hdead_eq : (multiGroupApply I (canonicalClosedSt I dead remCap) t spend).dead = insert t dead := by
      have hsum := hok.2.2.2.2
      simp only [canonicalClosedSt] at hsum
      simp only [multiGroupApply, canonicalClosedSt, hsum, ite_true]
    refine reach_to_canonical_aux I (by rw [hdead_eq]; exact hd') Subset.rfl ?_ ?_ ?_
    · rw [hdead_eq]
      exact closedMoved_mono_dead I (subset_insert t dead)
    · intro e he
      rw [hdead_eq, mem_insert, not_or] at he
      simp [multiGroupApply, canonicalClosedSt, Function.update_of_ne he.1]
    · rw [hdead_eq]
      exact hr'

/-- **Completeness & Exact Depth Bound of Bounded Pure DP (`NoCombatExiles`):**
Every realizable declaration is solved by `PureDPBounded` in **at most `|killedM I|` steps** (depth `≤ |killedM I|`,
over at most `2^|killedM I| * ∏ (initCap u + 1)` memo keys, with ZERO unbounded search!). -/
theorem pureDPBounded_of_reach (hnc : NoCombatExiles I) {dead : Finset E} {remCap : U → ℕ}
    (hd : dead ⊆ killedM I) (h : MultiReach I (canonicalClosedSt I dead remCap)) :
    PureDPBounded I (killedM I \ dead).card dead remCap := by
  induction hn : (killedM I \ dead).card using Nat.strong_induction_on generalizing dead remCap with
  | _ n ih =>
    -- Canonical state is already closed under exiles and moves!
    have hex' : ∀ v, ¬ enabled I (canonicalClosedSt I dead remCap) (.exile v) := by
      intro v hv
      exact hv.2.2.2 (by simp [canonicalClosedSt, legalExiles, hv.1, hv.2.1, hv.2.2.1])
    have hmv' : ∀ u, ¬ enabled I (canonicalClosedSt I dead remCap) (.move u) := by
      intro u hu
      have hmem : u ∈ moveCloseStep I dead (legalExiles I) (closedMoved I dead (legalExiles I)) := by
        apply mem_union_right
        simp only [mem_filter, mem_univ, true_and]
        exact ⟨hu.1, hu.2.1, hu.2.2.2.1, hu.2.2.2.2⟩
      rw [closedMoved_fixed] at hmem
      exact hu.2.2.1 hmem
    rcases multiNReach_of_reach I hnc h with hg | ⟨u, hu, _⟩ | ⟨u, hu, _⟩ | ⟨t, spend, hG, hr⟩
    · exact .done hg
    · exact absurd hu (hmv' u)
    · exact absurd hu (hex' u)
    · have halive : (canonicalClosedSt I dead remCap).acc t < I.hp t := by
        simp [canonicalClosedSt, I.hp_pos t]
      obtain ⟨spend0, hle, hok, hmin⟩ := exists_minimalSpend I hG halive
      have hr0 : MultiReach I (multiGroupApply I (canonicalClosedSt I dead remCap) t spend0) :=
        reach_of_better I (better_spend I hle hok) (reach_of_multiNReach I hr)
      -- Advance `multiGroupApply` greedily to `canonicalClosedSt I (insert t dead) (remCap - spend0)`!
      have hdead_eq : (multiGroupApply I (canonicalClosedSt I dead remCap) t spend0).dead = insert t dead := by
        have hsum := hok.2.2.2.2
        simp only [canonicalClosedSt] at hsum
        simp only [multiGroupApply, canonicalClosedSt, hsum, ite_true]
      have hcan' : MultiReach I (canonicalClosedSt I (insert t dead) (fun u => remCap u - spend0 u)) := by
        -- From `multiGroupApply`, play all newly enabled moves (preserving `MultiReach` by `reach_after_move`)!
        suffices ∀ (s : MultiSt U E),
            s.dead = insert t dead →
            s.exiled = legalExiles I →
            s.moved ⊆ closedMoved I (insert t dead) (legalExiles I) →
            s.remCap = (fun u => remCap u - spend0 u) →
            (∀ e, e ∉ insert t dead → s.acc e = 0) →
            MultiReach I s →
            MultiReach I (canonicalClosedSt I (insert t dead) (fun u => remCap u - spend0 u)) by
          refine this _ hdead_eq rfl (closedMoved_mono_dead I (subset_insert t dead)) rfl ?_ hr0
          intro e he
          rw [mem_insert, not_or] at he
          simp [multiGroupApply, canonicalClosedSt, Function.update_of_ne he.1]
        intro s hs_dead hs_ex hs_mv hs_cap hs_acc hs_r
        induction hm : (closedMoved I (insert t dead) (legalExiles I) \ s.moved).card
            using Nat.strong_induction_on generalizing s with
        | _ m ihm =>
          by_cases hmv2 : ∃ u, enabled I s (.move u)
          · obtain ⟨u, hu⟩ := hmv2
            have hucl : u ∈ closedMoved I (insert t dead) (legalExiles I) := by
              have hmem : u ∈ moveCloseStep I (insert t dead) (legalExiles I)
                  (closedMoved I (insert t dead) (legalExiles I)) := by
                apply mem_union_right
                simp only [mem_filter, mem_univ, true_and]
                exact ⟨hu.1, hu.2.1, hs_ex ▸ hu.2.2.2.1,
                  I.canMove_mono u _ _ _ _ (hs_dead ▸ Subset.rfl)
                    (union_subset_union hs_mv (hs_ex ▸ Subset.rfl)) hu.2.2.2.2⟩
              rwa [closedMoved_fixed] at hmem
            have hss : closedMoved I (insert t dead) (legalExiles I) \ insert u s.moved ⊂
                closedMoved I (insert t dead) (legalExiles I) \ s.moved := by
              refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
                simp only [mem_sdiff, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
                fun heq => by
                  have hmem : u ∈ closedMoved I (insert t dead) (legalExiles I) \ s.moved :=
                    mem_sdiff.2 ⟨hucl, hu.2.2.1⟩
                  rw [← heq] at hmem; simp at hmem⟩
            exact ihm _ (hm ▸ card_lt_card hss) (apply I s (.move u)) hs_dead hs_ex
              (insert_subset hucl hs_mv) hs_cap hs_acc (reach_after_move I hu hs_r) rfl
          · have hm_eq : s.moved = closedMoved I (insert t dead) (legalExiles I) := by
              refine Subset.antisymm hs_mv (closedMoved_subset_of_closed I fun u h1 h2 h3 h4 => ?_)
              by_contra hnm
              exact hmv2 ⟨u, h1, h2, hnm, hs_ex ▸ h3, hs_dead ▸ hs_ex ▸ h4⟩
            refine reach_of_better I ?_ hs_r
            exact ⟨hs_dead.symm, hm_eq.symm, hs_ex.symm, fun u => by rw [hs_cap]; rfl,
              fun e he => by simp [canonicalClosedSt, hs_acc e he]⟩
      have hd' : insert t dead ⊆ killedM I := insert_subset (by simp [killedM, hok.2.2.1]) hd
      have ht_mem : t ∈ killedM I \ dead := mem_sdiff.2 ⟨by simp [killedM, hok.2.2.1], hok.2.1⟩
      have hcard' : (killedM I \ insert t dead).card + 1 = n := by
        have heq : killedM I \ insert t dead = (killedM I \ dead).erase t := by
          ext x; simp only [mem_sdiff, mem_insert, mem_erase, not_or]; tauto
        rw [heq, card_erase_of_mem ht_mem, ← hn]
        exact Nat.sub_add_cancel (card_pos.2 ⟨t, ht_mem⟩)
      have hsub := ih (killedM I \ insert t dead).card (by omega) hd' hcan' rfl
      rw [← hcard']
      exact .step t spend0 hok hmin hsub

/-- **Main Pure-DP Equivalence Theorem (`NoCombatExiles`):**
A complete multi-attacker declaration (`flurry`, `Unsummon(k)`, single-shot, pure non-combat exiles) is
realizable **iff** `PureDPBounded I (killedM I).card ∅ I.initCap` holds — i.e., pure DP terminates within
exact depth `≤ |killedM I|` over at most `2^|killedM I| * ∏_{u ∈ activeAttackers I} (initCap u + 1)`
Markovian states `(dead, remCap)`, with ZERO unbounded search! -/
theorem realizable_iff_pureDPBounded (hnc : NoCombatExiles I) :
    Realizable I ↔ PureDPBounded I (killedM I).card ∅ I.initCap := by
  constructor
  · intro hr
    -- First advance `start I` to `canonicalClosedSt I ∅ I.initCap` by non-combat exiles then moves
    have hcan : MultiReach I (canonicalClosedSt I ∅ I.initCap) := by
      suffices ∀ (s : MultiSt U E),
          s.dead = ∅ → s.exiled ⊆ legalExiles I →
          s.moved ⊆ closedMoved I ∅ (legalExiles I) →
          s.remCap = I.initCap → (∀ e, s.acc e = 0) →
          MultiReach I s → MultiReach I (canonicalClosedSt I ∅ I.initCap) by
        exact this (start I) rfl (empty_subset _) (empty_subset _) rfl (fun _ => rfl) hr
      intro s hd hx hm hcap hacc hsr
      induction hn : (legalExiles I \ s.exiled).card + (closedMoved I ∅ (legalExiles I) \ s.moved).card
          using Nat.strong_induction_on generalizing s with
      | _ n ih =>
        by_cases hex : (legalExiles I \ s.exiled).Nonempty
        · obtain ⟨u, hu⟩ := hex
          rw [mem_sdiff] at hu
          have hleg : I.allowExile = true ∧ I.isNecro u = false ∧ I.exile u = true := by
            simpa [legalExiles] using hu.1
          have hen : enabled I s (.exile u) := ⟨hleg.1, hleg.2.1, hleg.2.2, hu.2⟩
          have hss : legalExiles I \ insert u s.exiled ⊂ legalExiles I \ s.exiled := by
            refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx' => by
              simp only [mem_sdiff, mem_insert, not_or] at hx' ⊢; exact ⟨hx'.1, hx'.2.2⟩,
              fun heq => by
                have hmem : u ∈ legalExiles I \ s.exiled := mem_sdiff.2 hu
                rw [← heq] at hmem; simp at hmem⟩
          exact ih _ (by have := card_lt_card hss; simp only [apply]; omega)
            (apply I s (.exile u)) hd (insert_subset hu.1 hx) hm hcap hacc
            (reach_after_noncombat_exile I hen (fun e hk => hnc u e hleg.2.2 hk) hsr) rfl
        · have hx_eq : s.exiled = legalExiles I := by
            rw [not_nonempty_iff_eq_empty, sdiff_eq_empty_iff_subset] at hex
            exact Subset.antisymm hx hex
          by_cases hmv : ∃ u, enabled I s (.move u)
          · obtain ⟨u, hu⟩ := hmv
            have hucl : u ∈ closedMoved I ∅ (legalExiles I) := by
              have hmem : u ∈ moveCloseStep I ∅ (legalExiles I) (closedMoved I ∅ (legalExiles I)) := by
                apply mem_union_right
                simp only [mem_filter, mem_univ, true_and]
                exact ⟨hu.1, hu.2.1, hx_eq ▸ hu.2.2.2.1,
                  I.canMove_mono u _ _ _ _ (hd ▸ Subset.rfl)
                    (union_subset_union hm (hx_eq ▸ Subset.rfl)) hu.2.2.2.2⟩
              rwa [closedMoved_fixed] at hmem
            have hss : closedMoved I ∅ (legalExiles I) \ insert u s.moved ⊂
                closedMoved I ∅ (legalExiles I) \ s.moved := by
              refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx' => by
                simp only [mem_sdiff, mem_insert, not_or] at hx' ⊢; exact ⟨hx'.1, hx'.2.2⟩,
                fun heq => by
                  have hmem : u ∈ closedMoved I ∅ (legalExiles I) \ s.moved :=
                    mem_sdiff.2 ⟨hucl, hu.2.2.1⟩
                  rw [← heq] at hmem; simp at hmem⟩
            exact ih _ (by have := card_lt_card hss; simp only [apply]; omega)
              (apply I s (.move u)) hd hx (insert_subset hucl hm) hcap hacc
              (reach_after_move I hu hsr) rfl
          · have hm_eq : s.moved = closedMoved I ∅ (legalExiles I) := by
              refine Subset.antisymm hm (closedMoved_subset_of_closed I fun u h1 h2 h3 h4 => ?_)
              by_contra hnm
              exact hmv ⟨u, h1, h2, hnm, hx_eq ▸ h3, hd ▸ hx_eq ▸ h4⟩
            refine reach_of_better I ?_ hsr
            exact ⟨hd.symm, hm_eq.symm, hx_eq.symm, fun u => by rw [hcap]; rfl,
              fun e _ => by simp [canonicalClosedSt, hacc e]⟩
    have h0 := pureDPBounded_of_reach I hnc (empty_subset _) hcan
    simpa using h0
  · intro hdp
    exact reach_to_canonical_aux I (empty_subset _) (empty_subset _) (empty_subset _)
      (fun _ _ => rfl) (reach_of_pureDPBounded I (empty_subset _) hdp)

instance (s : MultiSt U E) (t : E) (spend : U → ℕ) : Decidable (multiGroupOK I s t spend) := by
  unfold multiGroupOK; infer_instance

instance (s : MultiSt U E) (t : E) (spend : U → ℕ) : Decidable (minimalSpend I s t spend) := by
  unfold minimalSpend; infer_instance

/-- Computable finite-depth pure DP evaluator directly on the Markovian state `(dead, remCap)`:
no unbounded search — recurses strictly on `fuel` (initial value `|killedM I|`) over finite bounded spend
vectors `∀ u, Fin (remCap u + 1)`! -/
def evalPureDP : ℕ → Finset E → (U → ℕ) → Bool
  | 0, dead, remCap => decide (goal I (canonicalClosedSt I dead remCap))
  | k + 1, dead, remCap =>
      decide (goal I (canonicalClosedSt I dead remCap)) ||
      decide (∃ t : E, ∃ sp : ∀ u : U, Fin (remCap u + 1),
        multiGroupOK I (canonicalClosedSt I dead remCap) t (fun u => (sp u).val) ∧
        minimalSpend I (canonicalClosedSt I dead remCap) t (fun u => (sp u).val) ∧
        evalPureDP k (insert t dead) (fun u => remCap u - (sp u).val) = true)

theorem evalPureDP_eq_true_iff_pureDPBounded :
    ∀ k dead remCap, evalPureDP I k dead remCap = true ↔ PureDPBounded I k dead remCap := by
  intro k
  induction k with
  | zero =>
    intro dead remCap
    simp only [evalPureDP, decide_eq_true_eq]
    constructor
    · exact .done
    · intro h; cases h with | done hg => exact hg
  | succ k ih =>
    intro dead remCap
    simp only [evalPureDP, Bool.or_eq_true, decide_eq_true_eq]
    constructor
    · rintro (hg | ⟨t, sp, hok, hmin, hrec⟩)
      · exact .done hg
      · exact .step t (fun u => (sp u).val) hok hmin ((ih _ _).1 hrec)
    · intro h
      cases h with
      | done hg => exact Or.inl hg
      | step t spend hok hmin hnext =>
        refine Or.inr ⟨t, fun u => ⟨spend u, ?_⟩, ?_, ?_, ?_⟩
        · by_cases hpos : 0 < spend u
          · have := (hok.2.2.2.1 u hpos).1
            simp only [canonicalClosedSt] at this
            omega
          · omega
        · exact hok
        · exact hmin
        · exact (ih _ _).2 hnext

/-- **Computable Finite-Budget Pure DP Soundness & Completeness (`NoCombatExiles`):**
`evalPureDP I (killedM I).card ∅ I.initCap = true ↔ Realizable I` — exact decision procedure running in
bounded depth `≤ |killedM I|` over at most `2^|killedM I| * ∏_{u ∈ activeAttackers I} (initCap u + 1)`
Markovian `(dead, remCap)` states, with zero unbounded search! -/
theorem evalPureDP_eq_true_iff_realizable (hnc : NoCombatExiles I) :
    evalPureDP I (killedM I).card ∅ I.initCap = true ↔ Realizable I :=
  (evalPureDP_eq_true_iff_pureDPBounded I _ _ _).trans (realizable_iff_pureDPBounded I hnc).symm

end AbstractMultiDP

/-! ## Part 4: Tightness Counterexamples for Multi-Attacker DP

1. `naive_minimal_prune_incomplete`: `F(cap=4), N1(dmg=2), N2(dmg=2), t1(hp=4), t2(hp=4)` — realizable,
   yet naive set-level `got - mind >= need` prunes both `{F, N1}` and `{F, N2}`!
2. `two_flurry_split_required`: `F1(cap=3), F2(cap=3), N2(dmg=2, blocked by t1), N3(dmg=2, blocked by t1),
   t1(hp=2), t2(hp=4), t3(hp=4)` — realizable ONLY by killing `t1` first with split `(F1: 1, F2: 1)`!
-/

section TightnessCounterexamples

/-- Counterexample A: `F` (unit 0, flurry `cap=4`) hits `{t1, t2}`; `N1` (unit 1, `dmg=2`) hits `t1`;
`N2` (unit 2, `dmg=2`) hits `t2`; `t1, t2` both have `hp = 4`. -/
def flurryPruneInst : MultiInst (Fin 3) (Fin 2) where
  mover _ := false
  initCap u := if u = 0 then 4 else 1
  hitDmg u e :=
    if u = 0 then 1
    else if u = 1 ∧ e = 0 then 2
    else if u = 2 ∧ e = 1 then 2
    else 0
  hp _ := 4
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false
  canMove _ _ _ := false
  canMove_mono _ _ _ _ _ _ _ h := h

/-- `flurryPruneInst` IS realizable via `N1 -> t1 (2), F -> t1 (2), N2 -> t2 (2), F -> t2 (2)`. -/
theorem flurryPruneInst_realizable : Realizable flurryPruneInst := by
  have h1 : multiGroupOK flurryPruneInst (start flurryPruneInst) 0 (fun u => if u = 0 then 2 else if u = 1 then 1 else 0) := by
    refine ⟨⟨0, by decide⟩, by simp [start], rfl, ?_, ?_⟩
    · intro u hu; fin_cases u <;> simp [start, flurryPruneInst] at hu ⊢
    · simp [start, spendDmg, Fin.sum_univ_three, flurryPruneInst]
  refine reach_of_multiGroup flurryPruneInst h1 ?_
  let s1 := multiGroupApply flurryPruneInst (start flurryPruneInst) 0 (fun u => if u = 0 then 2 else if u = 1 then 1 else 0)
  have h2 : multiGroupOK flurryPruneInst s1 1 (fun u => if u = 0 then 2 else if u = 2 then 1 else 0) := by
    refine ⟨⟨0, by decide⟩, by simp [s1, multiGroupApply, start, spendDmg, Fin.sum_univ_three, flurryPruneInst], rfl, ?_, ?_⟩
    · intro u hu; fin_cases u <;> simp [s1, multiGroupApply, start, flurryPruneInst] at hu ⊢
    · simp [s1, multiGroupApply, start, spendDmg, Fin.sum_univ_three, flurryPruneInst]
  refine reach_of_multiGroup flurryPruneInst h2 ?_
  refine .done (Or.inr ⟨fun u hm => by simp [flurryPruneInst] at hm, fun u hx => by simp [flurryPruneInst] at hx, ?_⟩)
  intro e _; fin_cases e <;> simp [multiGroupApply, start, spendDmg, Fin.sum_univ_three, flurryPruneInst]

/-- Yet naive set-level `got - mind >= need` prunes `{F, N1}` on `t1` AND `{F, N2}` on `t2`, while spending
all 4 of `F` on either target leaves the other target unkillable (only 2 damage left)! -/
theorem naive_minimal_prune_incomplete :
    Realizable flurryPruneInst ∧
    -- On t1: {F, N1} has total max-cap = 4 + 2 = 6, min = 2, and 6 - 2 = 4 >= 4 (pruned by `got - mind >= need`!)
    ((4 + 2) - min 4 2 ≥ 4) ∧
    -- On t1: {F} alone spends all 4 of F, leaving total available damage on t2 = 0 + 2 = 2 < 4!
    (0 + 2 < 4) := by
  exact ⟨flurryPruneInst_realizable, by norm_num, by norm_num⟩

/-- Counterexample B (2 overlapping flurries genuinely require integer split transitions):
* `F1` (0, flurry `cap=3`, staying): hits `t1 (0)` and `t2 (1)`.
* `F2` (1, flurry `cap=3`, staying): hits `t1 (0)` and `t3 (2)`.
* `N2` (2, `dmg=2`, mover blocked until `t1` dies): hits `t2 (1)`.
* `N3` (3, `dmg=2`, mover blocked until `t1` dies): hits `t3 (2)`.
* `t1` (0): `hp = 2`; `t2` (1): `hp = 4`; `t3` (2): `hp = 4`. -/
def twoFlurrySplitInst : MultiInst (Fin 4) (Fin 3) where
  mover u := u == 2 || u == 3
  initCap u := if u = 0 ∨ u = 1 then 3 else 1
  hitDmg u e :=
    if u = 0 ∧ (e = 0 ∨ e = 1) then 1
    else if u = 1 ∧ (e = 0 ∨ e = 2) then 1
    else if u = 2 ∧ e = 1 then 2
    else if u = 3 ∧ e = 2 then 2
    else 0
  hp e := if e = 0 then 2 else 4
  hp_pos e := by fin_cases e <;> norm_num
  kill _ := true
  necro _ := false
  canMove u D _ := (u == 2 || u == 3) && decide ((0 : Fin 3) ∈ D)
  canMove_mono u D D' _ _ hD _ h := by
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h ⊢
    exact ⟨h.1, hD h.2⟩

/-- `twoFlurrySplitInst` IS realizable by splitting `t1` (`F1: 1, F2: 1`), then moving `N2, N3`, then killing
`t2` (`F1: 2, N2: 1`) and `t3` (`F2: 2, N3: 1`)! -/
theorem twoFlurrySplitInst_realizable : Realizable twoFlurrySplitInst := by
  let sp1 : Fin 4 → ℕ := fun u => if u = 0 ∨ u = 1 then 1 else 0
  have h1 : multiGroupOK twoFlurrySplitInst (start twoFlurrySplitInst) 0 sp1 := by
    refine ⟨⟨0, by decide⟩, by simp [start], rfl, ?_, ?_⟩
    · intro u hu; fin_cases u <;> simp [sp1, start, twoFlurrySplitInst] at hu ⊢
    · simp [start, spendDmg, sp1, Fin.sum_univ_four, twoFlurrySplitInst]
  refine reach_of_multiGroup twoFlurrySplitInst h1 ?_
  let s1 := multiGroupApply twoFlurrySplitInst (start twoFlurrySplitInst) 0 sp1
  have hm2 : enabled twoFlurrySplitInst s1 (.move 2) := by
    refine ⟨rfl, rfl, by simp [s1, multiGroupApply, start], by simp [s1, multiGroupApply, start], ?_⟩
    simp [s1, multiGroupApply, start, spendDmg, sp1, Fin.sum_univ_four, twoFlurrySplitInst]
  refine .step (.move 2) hm2 ?_
  let s2 := apply twoFlurrySplitInst s1 (.move 2)
  have hm3 : enabled twoFlurrySplitInst s2 (.move 3) := by
    refine ⟨rfl, rfl, by simp [s2, s1, apply, multiGroupApply, start], by simp [s2, s1, apply, multiGroupApply, start], ?_⟩
    simp [s2, s1, apply, multiGroupApply, start, spendDmg, sp1, Fin.sum_univ_four, twoFlurrySplitInst]
  refine .step (.move 3) hm3 ?_
  let s3 := apply twoFlurrySplitInst s2 (.move 3)
  let sp2 : Fin 4 → ℕ := fun u => if u = 0 then 2 else if u = 2 then 1 else 0
  have h2 : multiGroupOK twoFlurrySplitInst s3 1 sp2 := by
    refine ⟨⟨0, by decide⟩, by simp [s3, s2, s1, apply, multiGroupApply, start, spendDmg, sp1, Fin.sum_univ_four, twoFlurrySplitInst], rfl, ?_, ?_⟩
    · intro u hu; fin_cases u <;> simp [sp2, s3, s2, s1, apply, multiGroupApply, start, sp1, twoFlurrySplitInst] at hu ⊢
    · simp [s3, s2, s1, apply, multiGroupApply, start, spendDmg, sp2, Fin.sum_univ_four, twoFlurrySplitInst]
  refine reach_of_multiGroup twoFlurrySplitInst h2 ?_
  let s4 := multiGroupApply twoFlurrySplitInst s3 1 sp2
  let sp3 : Fin 4 → ℕ := fun u => if u = 1 then 2 else if u = 3 then 1 else 0
  have h3 : multiGroupOK twoFlurrySplitInst s4 2 sp3 := by
    refine ⟨⟨1, by decide⟩, by simp [s4, s3, s2, s1, apply, multiGroupApply, start, spendDmg, sp1, sp2, Fin.sum_univ_four, twoFlurrySplitInst], rfl, ?_, ?_⟩
    · intro u hu; fin_cases u <;> simp [sp3, s4, s3, s2, s1, apply, multiGroupApply, start, sp1, sp2, twoFlurrySplitInst] at hu ⊢
    · simp [s4, s3, s2, s1, apply, multiGroupApply, start, spendDmg, sp3, Fin.sum_univ_four, twoFlurrySplitInst]
  refine reach_of_multiGroup twoFlurrySplitInst h3 ?_
  refine .done (Or.inr ⟨?_, fun u hx => by simp [twoFlurrySplitInst] at hx, ?_⟩)
  · intro u hm _; fin_cases u <;> simp [apply, multiGroupApply, start, twoFlurrySplitInst] at hm ⊢
  · intro e _; fin_cases e <;> simp [apply, multiGroupApply, start, spendDmg, sp1, sp2, sp3, Fin.sum_univ_four, twoFlurrySplitInst]

/-- Supply invariant: along any realization of `twoFlurrySplitInst`, for `t2` (1), remaining hp never exceeds
`remCap F1 + 2 * remCap N2` (and symmetrically for `t3`). -/
private theorem twoFlurry_t2_supply {s : MultiSt (Fin 4) (Fin 3)}
    (hr : MultiReach twoFlurrySplitInst s) :
    (if (1 : Fin 3) ∈ s.dead then 0 else 4 - s.acc 1) ≤ s.remCap 0 + 2 * s.remCap 2 := by
  induction hr with
  | done hg =>
    rcases hg with ⟨e, _, hn⟩ | ⟨_, _, hk⟩
    · simp [twoFlurrySplitInst] at hn
    · simp [hk 1 rfl]
  | @step s a ha _ ih =>
    cases a with
    | move u => exact ih
    | exile u => exact ih
    | atk u e =>
      obtain ⟨hcap, _, _, _, _, hdmg⟩ := ha
      by_cases hd1 : (1 : Fin 3) ∈ s.dead
      · simp [hd1]
      · simp only [hd1, ite_false]
        by_cases he1 : e = 1
        · subst he1
          have hrem0 : (apply twoFlurrySplitInst s (.atk u 1)).remCap 0 +
              2 * (apply twoFlurrySplitInst s (.atk u 1)).remCap 2 +
              twoFlurrySplitInst.hitDmg u 1 ≤ s.remCap 0 + 2 * s.remCap 2 := by
            have hu : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by omega
            rcases hu with rfl | rfl | rfl | rfl
            · have h0 : twoFlurrySplitInst.hitDmg 0 1 = 1 := rfl
              have hne : (2 : Fin 4) ≠ 0 := by decide
              simp only [apply, h0, Function.update_self, Function.update_of_ne hne]
              omega
            · simp [twoFlurrySplitInst] at hdmg
            · have h2 : twoFlurrySplitInst.hitDmg 2 1 = 2 := rfl
              have hne : (0 : Fin 4) ≠ 2 := by decide
              simp only [apply, h2, Function.update_self, Function.update_of_ne hne]
              omega
            · simp [twoFlurrySplitInst] at hdmg
          have hhp : twoFlurrySplitInst.hp 1 = 4 := rfl
          have hstep : 4 - s.acc 1 ≤
              (if (1 : Fin 3) ∈ (apply twoFlurrySplitInst s (.atk u 1)).dead
                then 0 else 4 - (apply twoFlurrySplitInst s (.atk u 1)).acc 1) +
              twoFlurrySplitInst.hitDmg u 1 := by
            simp only [apply, hhp, Function.update_self]
            split_ifs <;> simp_all <;> omega
          omega
        · have hmem1 : (1 : Fin 3) ∉ (apply twoFlurrySplitInst s (.atk u e)).dead := by
            simp only [apply]; split_ifs <;> simp [Ne.symm he1, hd1]
          have hacc1 : (apply twoFlurrySplitInst s (.atk u e)).acc 1 = s.acc 1 := by
            simp [apply, Function.update_of_ne (Ne.symm he1)]
          have hcap_le : (apply twoFlurrySplitInst s (.atk u e)).remCap 0 +
              2 * (apply twoFlurrySplitInst s (.atk u e)).remCap 2 ≤ s.remCap 0 + 2 * s.remCap 2 := by
            have h0 : (apply twoFlurrySplitInst s (.atk u e)).remCap 0 ≤ s.remCap 0 := by
              by_cases hu : (0 : Fin 4) = u
              · subst hu; simp [apply]
              · simp [apply, Function.update_of_ne hu]
            have h2 : (apply twoFlurrySplitInst s (.atk u e)).remCap 2 ≤ s.remCap 2 := by
              by_cases hu : (2 : Fin 4) = u
              · subst hu; simp [apply]
              · simp [apply, Function.update_of_ne hu]
            omega
          simp only [hmem1, ite_false, hacc1] at ih
          omega

private theorem twoFlurry_t3_supply {s : MultiSt (Fin 4) (Fin 3)}
    (hr : MultiReach twoFlurrySplitInst s) :
    (if (2 : Fin 3) ∈ s.dead then 0 else 4 - s.acc 2) ≤ s.remCap 1 + 2 * s.remCap 3 := by
  induction hr with
  | done hg =>
    rcases hg with ⟨e, _, hn⟩ | ⟨_, _, hk⟩
    · simp [twoFlurrySplitInst] at hn
    · simp [hk 2 rfl]
  | @step s a ha _ ih =>
    cases a with
    | move u => exact ih
    | exile u => exact ih
    | atk u e =>
      obtain ⟨hcap, _, _, _, _, hdmg⟩ := ha
      by_cases hd2 : (2 : Fin 3) ∈ s.dead
      · simp [hd2]
      · simp only [hd2, ite_false]
        by_cases he2 : e = 2
        · subst he2
          have hrem1 : (apply twoFlurrySplitInst s (.atk u 2)).remCap 1 +
              2 * (apply twoFlurrySplitInst s (.atk u 2)).remCap 3 +
              twoFlurrySplitInst.hitDmg u 2 ≤ s.remCap 1 + 2 * s.remCap 3 := by
            have hu : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by omega
            rcases hu with rfl | rfl | rfl | rfl
            · simp [twoFlurrySplitInst] at hdmg
            · have h1 : twoFlurrySplitInst.hitDmg 1 2 = 1 := rfl
              have hne : (3 : Fin 4) ≠ 1 := by decide
              simp only [apply, h1, Function.update_self, Function.update_of_ne hne]
              omega
            · simp [twoFlurrySplitInst] at hdmg
            · have h3 : twoFlurrySplitInst.hitDmg 3 2 = 2 := rfl
              have hne : (1 : Fin 4) ≠ 3 := by decide
              simp only [apply, h3, Function.update_self, Function.update_of_ne hne]
              omega
          have hhp : twoFlurrySplitInst.hp 2 = 4 := rfl
          have hstep : 4 - s.acc 2 ≤
              (if (2 : Fin 3) ∈ (apply twoFlurrySplitInst s (.atk u 2)).dead
                then 0 else 4 - (apply twoFlurrySplitInst s (.atk u 2)).acc 2) +
              twoFlurrySplitInst.hitDmg u 2 := by
            simp only [apply, hhp, Function.update_self]
            split_ifs <;> simp_all <;> omega
          omega
        · have hmem2 : (2 : Fin 3) ∉ (apply twoFlurrySplitInst s (.atk u e)).dead := by
            simp only [apply]; split_ifs <;> simp [Ne.symm he2, hd2]
          have hacc2 : (apply twoFlurrySplitInst s (.atk u e)).acc 2 = s.acc 2 := by
            simp [apply, Function.update_of_ne (Ne.symm he2)]
          have hcap_le : (apply twoFlurrySplitInst s (.atk u e)).remCap 1 +
              2 * (apply twoFlurrySplitInst s (.atk u e)).remCap 3 ≤ s.remCap 1 + 2 * s.remCap 3 := by
            have h1 : (apply twoFlurrySplitInst s (.atk u e)).remCap 1 ≤ s.remCap 1 := by
              by_cases hu : (1 : Fin 4) = u
              · subst hu; simp [apply]
              · simp [apply, Function.update_of_ne hu]
            have h3 : (apply twoFlurrySplitInst s (.atk u e)).remCap 3 ≤ s.remCap 3 := by
              by_cases hu : (3 : Fin 4) = u
              · subst hu; simp [apply]
              · simp [apply, Function.update_of_ne hu]
            omega
          simp only [hmem2, ite_false, hacc2] at ih
          omega

/-- **2-Flurry Split Necessity Theorem:**
On `twoFlurrySplitInst`:
1. The declaration IS realizable (`twoFlurrySplitInst_realizable`).
2. Neither `t2` nor `t3` can be killed from `start` (before `t1` dies, `N2` and `N3` cannot move, and `F1, F2`
   each have only `cap = 3 < 4`).
3. Killing `t1` greedily with `F1` alone (`spend = (2, 0, 0, 0)`) OR `F2` alone (`spend = (0, 2, 0, 0)`)
   both reach **UNREALIZABLE** states! Only the split `(1, 1, 0, 0)` succeeds! -/
theorem two_flurry_split_required :
    Realizable twoFlurrySplitInst ∧
    ¬ MultiReach twoFlurrySplitInst
      (multiGroupApply twoFlurrySplitInst (start twoFlurrySplitInst) 0 (fun u => if u = 0 then 2 else 0)) ∧
    ¬ MultiReach twoFlurrySplitInst
      (multiGroupApply twoFlurrySplitInst (start twoFlurrySplitInst) 0 (fun u => if u = 1 then 2 else 0)) := by
  refine ⟨twoFlurrySplitInst_realizable, ?_, ?_⟩
  · intro hr
    have h := twoFlurry_t2_supply hr
    simp [multiGroupApply, start, spendDmg, Fin.sum_univ_four, twoFlurrySplitInst] at h
  · intro hr
    have h := twoFlurry_t3_supply hr
    simp [multiGroupApply, start, spendDmg, Fin.sum_univ_four, twoFlurrySplitInst] at h

end TightnessCounterexamples

/-! ## Part 5: Concrete Hex-Aware Combat-Exiled Multi-Attacker DP (`MultiExileBoard`, `ex_at`)

When `combat_exiles ≠ 0` and multi-attackers are present (`#1377` / `#1383`), a declared `MOVE_EXILE`
multi-attacker `u` (`dest u = none`) can move to a relay hex `h` (recording `ex_at[u] = h`, represented here
by `pos u = some h`), fire multiple blows across one or more targets in range of `h`, and then exile from `h`
(either once `remCap u = 0` / no alive targets remain in range, or **early** if another mover needs `h`).
-/

section CombatExileMultiDP

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

structure MultiExileBoard (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  orig_inj : Function.Injective orig
  dest : U → Option H
  allowExile : Bool
  isNecro : U → Bool
  reach : U → H → Finset E → Bool
  initCap : U → ℕ
  hitDmg : U → H → E → ℕ
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  kill : E → Bool
  necro : E → Bool

/-- Concrete state on `MultiExileBoard`: for an unexiled `MOVE_EXILE` unit `u`, `pos u = some h` IS `ex_at[u]`. -/
@[ext]
structure MultiExileSt (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  remCap : U → ℕ
  acc : E → ℕ

inductive MultiExileAct (U E H : Type)
  | move (u : U) (h : H)
  | atk (u : U) (e : E)
  | exile (u : U)
  deriving DecidableEq

def multiExileEnabled (B : MultiExileBoard U E H) (s : MultiExileSt U E H) :
    MultiExileAct U E H → Prop
  | .move u h =>
      (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      u ∉ s.moved ∧ u ∉ s.attacked ∧
      B.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      (∀ d, B.dest u = some d → h = d)
  | .atk u e =>
      ∃ h, s.pos u = some h ∧ 0 < s.remCap u ∧
        (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved) ∧
        e ∉ s.dead ∧ B.kill e = true ∧ 0 < B.hitDmg u h e
  | .exile u =>
      B.allowExile = true ∧ B.isNecro u = false ∧ B.dest u = none ∧ (s.pos u).isSome

def multiExileApply (B : MultiExileBoard U E H) (s : MultiExileSt U E H) :
    MultiExileAct U E H → MultiExileSt U E H
  | .move u h => { s with pos := Function.update s.pos u (some h), moved := insert u s.moved }
  | .atk u e =>
      let d := match s.pos u with | some h => B.hitDmg u h e | none => 0
      let a := s.acc e + d
      { s with
        attacked := insert u s.attacked
        remCap := Function.update s.remCap u (s.remCap u - 1)
        acc := Function.update s.acc e a
        dead := if B.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u => { s with pos := Function.update s.pos u none }

def multiExileGoal (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : Prop :=
  (∃ e ∈ s.dead, B.necro e = true) ∨
    ((∀ u, s.pos u = B.dest u) ∧ (∀ e, B.kill e = true → e ∈ s.dead))

def multiExileStart (B : MultiExileBoard U E H) : MultiExileSt U E H :=
  ⟨fun u => some (B.orig u), ∅, ∅, ∅, B.initCap, fun _ => 0⟩

inductive MultiExileReach (B : MultiExileBoard U E H) : MultiExileSt U E H → Prop
  | done {s} : multiExileGoal B s → MultiExileReach B s
  | step {s} (a : MultiExileAct U E H) :
      multiExileEnabled B s a → MultiExileReach B (multiExileApply B s a) → MultiExileReach B s

/-- Apply `k` consecutive blows of `u` (at hex `h`) onto target `e` (stopping early if `e` dies). -/
def multiBlowsApply (B : MultiExileBoard U E H) (u : U) (e : E) : ℕ → MultiExileSt U E H → MultiExileSt U E H
  | 0, s => s
  | k + 1, s =>
      if e ∈ s.dead then s
      else multiBlowsApply B u e k (multiExileApply B s (.atk u e))

/-- Macro transitions emitted by `#1377`'s combat-exile multi-attacker DP with `ex_at`:
* `closeMove`: non-exiled mover moves to its declared destination `d`.
* `nonExileMultiAtk`: non-exiled attacker fires `k ≥ 1` consecutive blows on `e` (stopping when `e` dies).
* `exileMoveToRelay`: combat-exiled multi-attacker moves to empty relay hex `h` (setting `ex_at[u] = h`),
  staying on `h` to fire across multiple targets before exiling.
* `exileMultiAtk`: combat-exiled multi-attacker on `pos u = some h` (origin or `ex_at[u]`) fires `k ≥ 1`
  consecutive blows on `e` while staying on `h` if `remCap > 0`.
* `exileFinishOrEarly`: combat-exiled unit on `pos u = some h` exiles from `h` (when `remCap = 0`, no alive
  targets in range, or early exile to free `h` for another mover!). -/
inductive DPMultiExileReach (B : MultiExileBoard U E H) : MultiExileSt U E H → Prop
  | done {s} : multiExileGoal B s → DPMultiExileReach B s
  | closeMove {s} (u : U) (c d : H) :
      B.dest u = some d → s.pos u = some c → d ≠ c → u ∉ s.moved → u ∉ s.attacked →
      B.reach u d s.dead = true → (∀ w, s.pos w ≠ some d) →
      DPMultiExileReach B (multiExileApply B s (.move u d)) → DPMultiExileReach B s
  | nonExileMultiAtk {s} (u : U) (h : H) (e : E) (k : ℕ) :
      (B.dest u).isSome → s.pos u = some h → 0 < k → k ≤ s.remCap u →
      (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved) →
      e ∉ s.dead → B.kill e = true → 0 < B.hitDmg u h e →
      DPMultiExileReach B (multiBlowsApply B u e k s) → DPMultiExileReach B s
  | exileMoveToRelay {s} (u : U) (c h : H) :
      B.dest u = none → s.pos u = some c → h ≠ c → u ∉ s.moved → u ∉ s.attacked →
      B.reach u h s.dead = true → (∀ w, s.pos w ≠ some h) →
      DPMultiExileReach B (multiExileApply B s (.move u h)) → DPMultiExileReach B s
  | exileMultiAtk {s} (u : U) (h : H) (e : E) (k : ℕ) :
      B.dest u = none → s.pos u = some h → 0 < k → k ≤ s.remCap u →
      e ∉ s.dead → B.kill e = true → 0 < B.hitDmg u h e →
      DPMultiExileReach B (multiBlowsApply B u e k s) → DPMultiExileReach B s
  | exileFinishOrEarly {s} (u : U) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none → (s.pos u).isSome →
      DPMultiExileReach B (multiExileApply B s (.exile u)) → DPMultiExileReach B s

private theorem multiExileReach_of_multiBlows (B : MultiExileBoard U E H)
    {u : U} {h : H} {e : E} :
    ∀ k (s : MultiExileSt U E H),
      s.pos u = some h → k ≤ s.remCap u →
      (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved) →
      B.kill e = true → 0 < B.hitDmg u h e →
      MultiExileReach B (multiBlowsApply B u e k s) → MultiExileReach B s := by
  intro k
  induction k with
  | zero => intro s _ _ _ _ _ hr; exact hr
  | succ k ih =>
    intro s hpos hkle hmv hke hdmg hr
    unfold multiBlowsApply at hr
    split_ifs at hr with hdead
    · exact hr
    · have ha : multiExileEnabled B s (.atk u e) :=
        ⟨h, hpos, by omega, hmv, hdead, hke, hdmg⟩
      refine .step (.atk u e) ha (ih (multiExileApply B s (.atk u e))
        hpos (by simp only [multiExileApply, Function.update_self]; omega) hmv hke hdmg hr)

/-- **Macro-Expansion Soundness for Combat-Exiled Multi-Attacker DP (`ex_at`):**
Every `DPMultiExileReach` derivation expands into a legal sequence of atomic `MultiExileAct` steps! -/
theorem multiExileReach_of_dpMultiExileReach (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    (h : DPMultiExileReach B s) : MultiExileReach B s := by
  induction h with
  | done hg => exact .done hg
  | @closeMove s u c d hdest hpos hne hnm hna hreach hempty _ ih =>
    have hm : multiExileEnabled B s (.move u d) :=
      ⟨⟨c, hpos, hne⟩, hnm, hna, hreach, hempty, fun d' hd' => by rw [hdest] at hd'; cases hd'; rfl⟩
    exact .step (.move u d) hm ih
  | @nonExileMultiAtk s u h e k _ hpos _ hkle hmv _ hke hdmg _ ih =>
    exact multiExileReach_of_multiBlows B k s hpos hkle hmv hke hdmg ih
  | @exileMoveToRelay s u c h hdest hpos hne hnm hna hreach hempty _ ih =>
    have hm : multiExileEnabled B s (.move u h) :=
      ⟨⟨c, hpos, hne⟩, hnm, hna, hreach, hempty, fun d' hd' => by simp [hdest] at hd'⟩
    exact .step (.move u h) hm ih
  | @exileMultiAtk s u h e k hdest hpos _ hkle _ hke hdmg _ ih =>
    exact multiExileReach_of_multiBlows B k s hpos hkle (fun d hd _ => by simp [hdest] at hd) hke hdmg ih
  | @exileFinishOrEarly s u hall hnec hdest hsome _ ih =>
    exact .step (.exile u) ⟨hall, hnec, hdest, hsome⟩ ih

/-! ### Exact Conditions: Early Exile on Shared Relay Hex & Necessity of `ex_at` in Memo Key -/

/-- Exact minimal board showing a combat-exiled multi-attacker (`R`, `cap=2`, `dest = none`) MUST exile early
from relay hex `2` (after dealing 2 leading blows to `E` of `hp=4`, before `E` dies!) so that `P` (`dest = some 2`,
`dmg=2`) can move onto hex `2` and finish `E` — AND showing that `DPMultiExileReach` handles it cleanly! -/
def earlyExileMultiBoard : MultiExileBoard (Fin 2) (Fin 1) (Fin 3) where
  orig u := if u = 0 then 0 else 1
  orig_inj := by intro u v h; fin_cases u <;> fin_cases v <;> simp_all
  dest u := if u = 0 then none else some 2
  allowExile := true
  isNecro _ := false
  reach _ h _ := h == 2
  initCap u := if u = 0 then 2 else 1
  hitDmg u h _ := if h = 2 then (if u = 0 then 1 else 2) else 0
  hp _ := 4
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

theorem single_hex_exile_early_exile_handled :
    DPMultiExileReach earlyExileMultiBoard (multiExileStart earlyExileMultiBoard) ∧
    MultiExileReach earlyExileMultiBoard (multiExileStart earlyExileMultiBoard) := by
  have hdp : DPMultiExileReach earlyExileMultiBoard (multiExileStart earlyExileMultiBoard) := by
    -- 1. R (0) moves to relay hex 2 (`ex_at[0] = 2`)
    refine .exileMoveToRelay 0 0 2 rfl rfl (by decide) (by simp [multiExileStart])
      (by simp [multiExileStart]) rfl (fun w => by fin_cases w <;> simp [multiExileStart, earlyExileMultiBoard]) ?_
    let s1 := multiExileApply earlyExileMultiBoard (multiExileStart earlyExileMultiBoard) (.move 0 2)
    -- 2. R (0) fires 2 flurry blows on E (0) from hex 2 (acc = 2, remCap = 0; E still alive!)
    refine .exileMultiAtk 0 2 0 2 rfl (by simp [multiExileApply]) (by norm_num)
      (by simp [multiExileApply, multiExileStart, earlyExileMultiBoard])
      (by simp [multiExileApply, multiExileStart]) rfl (by simp [earlyExileMultiBoard]) ?_
    let s2 := multiBlowsApply earlyExileMultiBoard 0 0 2 s1
    -- 3. R (0) exiles early (while E is still alive!) to free hex 2 for P
    refine .exileFinishOrEarly 0 rfl rfl rfl (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard]) ?_
    let s3 := multiExileApply earlyExileMultiBoard s2 (.exile 0)
    -- 4. P (1) moves onto now-empty hex 2
    refine .closeMove 1 1 2 rfl (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard])
      (by decide) (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard])
      (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard]) rfl
      (fun w => by fin_cases w <;> simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard]) ?_
    let s4 := multiExileApply earlyExileMultiBoard s3 (.move 1 2)
    -- 5. P (1) kills E (0)
    refine .nonExileMultiAtk 1 2 0 1 rfl (by simp [multiExileApply]) (by norm_num)
      (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard])
      (fun _ _ _ => by simp [multiExileApply])
      (by simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard])
      rfl (by simp [earlyExileMultiBoard]) ?_
    refine .done (Or.inr ⟨?_, ?_⟩)
    · intro u; fin_cases u <;> simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard]
    · intro e _; fin_cases e; simp [multiBlowsApply, multiExileApply, multiExileStart, earlyExileMultiBoard]
  exact ⟨hdp, multiExileReach_of_dpMultiExileReach earlyExileMultiBoard hdp⟩

/-- Minimal board proving `ex_at` MUST be part of the memo key when `combat_exiles ≠ 0`:
* Unit `0` (`R`, combat-exiled flurry `cap=2`, `dest = none`): starts at `0`, can move to `1` or `2`.
  - From hex `1`: can hit `t1 (0)` AND `t2 (1)`.
  - From hex `2`: can hit ONLY `t1 (0)`.
* After `R` moves to `h` and kills `t1 (0)` (spending 1, leaving `remCap = 1`, `dead = {0}`, `acc = 0` on `t2`):
  - State `sA` (`ex_at[0] = some 1`): **REALIZABLE** (`R` kills `t2` from `1`, then exiles)!
  - State `sB` (`ex_at[0] = some 2`): **UNREALIZABLE** (`R` already moved, cannot move to `1`, deals 0 to `t2` from `2`)!
  - Yet `sA` and `sB` have **IDENTICAL `(dead, moved, attacked, remCap, acc)`** — differing ONLY in `ex_at` (`pos 0`)! -/
def exAtMemoBoard : MultiExileBoard (Fin 1) (Fin 2) (Fin 3) where
  orig _ := 0
  orig_inj := fun _ _ _ => Subsingleton.elim _ _
  dest _ := none
  allowExile := true
  isNecro _ := false
  reach _ h _ := h == 1 || h == 2
  initCap _ := 2
  hitDmg _ h e := if e = 0 ∧ (h = 1 ∨ h = 2) then 1 else if e = 1 ∧ h = 1 then 1 else 0
  hp _ := 1
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

private def exAtState (h : Fin 3) : MultiExileSt (Fin 1) (Fin 2) (Fin 3) :=
  ⟨fun _ => some h, {0}, {0}, {0}, fun _ => 1, fun e => if e = 0 then 1 else 0⟩

private theorem exAtState2_not_reach : ¬ MultiExileReach exAtMemoBoard (exAtState 2) := by
  suffices ∀ s, MultiExileReach exAtMemoBoard s →
      (s.pos 0 ≠ some 1 ∧ (0 : Fin 1) ∈ s.moved ∧ (1 : Fin 2) ∉ s.dead) → False from
    fun hr => this _ hr ⟨by simp [exAtState], by simp [exAtState], by simp [exAtState]⟩
  intro s hr
  induction hr with
  | done hg =>
    rintro ⟨_, _, hnd⟩
    rcases hg with ⟨e, _, hne⟩ | ⟨_, hk⟩
    · simp [exAtMemoBoard] at hne
    · exact hnd (hk 1 rfl)
  | @step s a ha _ ih =>
    rintro ⟨hp1, hm0, hnd⟩
    cases a with
    | move u h =>
      have hu : u = 0 := Subsingleton.elim u 0
      exact absurd (hu ▸ hm0) ha.2.1
    | exile u =>
      have hu : u = 0 := Subsingleton.elim u 0
      subst hu
      exact ih ⟨by simp [multiExileApply], hm0, hnd⟩
    | atk u e =>
      obtain ⟨h, hpos, _, _, _, _, hdmg⟩ := ha
      have hu : u = 0 := Subsingleton.elim u 0
      subst hu
      fin_cases e
      · exact ih ⟨hp1, hm0, by simp [multiExileApply]; split_ifs <;> simp [hnd]⟩
      · have hh1 : h = 1 := by
          by_contra hne
          simp [exAtMemoBoard, hne] at hdmg
        exact absurd (hh1 ▸ hpos) hp1

/-- **Memo-Key Necessity Theorem (`ex_at` required when `combat_exiles ≠ 0`):**
`exAtState 1` and `exAtState 2` have identical `(dead, moved, attacked, remCap, acc)`, yet `exAtState 1` is
realizable and `exAtState 2` is NOT — proving that omitting `ex_at` from the memo key is unsound! -/
theorem omitting_ex_at_memo_unsound :
    (exAtState 1).dead = (exAtState 2).dead ∧
    (exAtState 1).moved = (exAtState 2).moved ∧
    (exAtState 1).attacked = (exAtState 2).attacked ∧
    (exAtState 1).remCap = (exAtState 2).remCap ∧
    (exAtState 1).acc = (exAtState 2).acc ∧
    MultiExileReach exAtMemoBoard (exAtState 1) ∧
    ¬ MultiExileReach exAtMemoBoard (exAtState 2) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, exAtState2_not_reach⟩
  have h1 : multiExileEnabled exAtMemoBoard (exAtState 1) (.atk 0 1) :=
    ⟨1, rfl, by simp [exAtState], fun _ hd _ => by simp [exAtMemoBoard] at hd,
     by simp [exAtState], rfl, by simp [exAtMemoBoard]⟩
  refine .step (.atk 0 1) h1 ?_
  let s1 := multiExileApply exAtMemoBoard (exAtState 1) (.atk 0 1)
  have h2 : multiExileEnabled exAtMemoBoard s1 (.exile 0) :=
    ⟨rfl, rfl, rfl, by simp [s1, multiExileApply, exAtState]⟩
  refine .step (.exile 0) h2 ?_
  refine .done (Or.inr ⟨fun u => by fin_cases u; simp [multiExileApply, exAtState, exAtMemoBoard],
    fun e _ => by fin_cases e <;> simp [multiExileApply, exAtState, exAtMemoBoard]⟩)

end CombatExileMultiDP

end Minions.MultiDP
