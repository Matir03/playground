import MinionsRealize.MovesFirst
import MinionsRealize.Groups

/-!
# The DP search (`dp_realize_log_bounded`) with `allow_exile` and `combat_exiles`

This file proves three results matching `crates/games/minions/src/steps.rs::dp_realize_log_bounded`:

1. **Completeness & Soundness when `combat_exiles = 0` (`realizable_iff_dpReach`):**
   When no unit declared `MOVE_EXILE` can attack any declared target (`NoCombatExiles I`, covering both
   `allowExile = false` and `allowExile = true` with pure non-combat exiles applied up front), the DP search
   (pure non-combat exiles up front, then all possible moves first, then minimal killing groups) is BOTH sound
   and complete: `Realizable I ↔ DPReach I start`. Hence `can_prove_impossible` is sound when `combat_exiles = 0`.

2. **Soundness when `combat_exiles ≠ 0` (`exileReach_of_dpExileReach`):**
   On a hex-aware board (`ExileBoard`), whenever `dp_realize_log_bounded` returns `Found` — using greedy
   move closure, atomic `Move -> Attack -> Exile` relays (including leading blows), origin `Attack -> Exile`,
   and early origin exiles — the emitted action sequence is a valid legal turn realization (`ExileReach`).

3. **Incompleteness with `combat_exiles ≠ 0` — exact B2 counterexample (`b2_can_prove_impossible_requires_zero_combat_exiles`):**
   With even 1 combat exile (`R`, `MOVE_EXILE`, dmg 2) sharing an initially empty relay hex `h` with a declared
   non-exiled mover (`P -> h`, dmg 2) against a single target (`E`, hp 4, only attackable from `h`):
   - The declaration IS legally realizable: `R -> h, R atk E, R exile, P -> h, P atk E`.
   - Yet greedy `close()` moves `P -> h` immediately before any combat-exile strike, permanently occupying `h`
     and reaching an unrealizable state (`¬ ExileReach b2Board s_closed`).
   - Therefore `can_prove_impossible` in `dp_realize_log_bounded` MUST require `combat_exiles == 0`!
-/

namespace Minions

open Finset

/-! ## Part 1: Soundness and completeness when `combat_exiles = 0` (`NoCombatExiles`) -/

section AbstractDP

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
  refine ⟨?_, rfl, rfl, union_subset_union (subset_refl _) hsub, ?_⟩
  · simp [groupApply, k0, k1]
  · intro x hx
    simp only [groupApply, k0, ite_true] at hx ⊢
    have : x ≠ t := by rintro rfl; simp at hx
    simp [Function.update, this]

/-- The search `dp_realize` performs when `combat_exiles = 0`: pure non-combat exiles first, then all possible
moves first, then one minimal killing group. -/
inductive DPReach : St U E → Prop
  | done {s} : goal I s → DPReach s
  | exile {s} (u : U) : enabled I s (.exile u) → DPReach (apply I s (.exile u)) → DPReach s
  | move {s} (u : U) : (∀ v, ¬ enabled I s (.exile v)) → enabled I s (.move u) →
      DPReach (apply I s (.move u)) → DPReach s
  | group {s} (t : E) (G : Finset U) :
      (∀ v, ¬ enabled I s (.exile v)) → (∀ u, ¬ enabled I s (.move u)) →
      groupOK I s t G → minimalGroup I s t G → DPReach (groupApply I s t G) → DPReach s

/-- Remaining exiles + remaining non-exiled moves + remaining declared targets: each step lowers it. -/
def measure (s : St U E) : ℕ :=
  (univ.filter fun u => I.exile u = true ∧ u ∉ s.exiled).card +
  (univ.filter fun u => I.mover u = true ∧ I.exile u = false ∧ u ∉ s.moved).card +
  (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead).card

theorem measure_exile {s : St U E} {u : U} (h : enabled I s (.exile u)) :
    measure I (apply I s (.exile u)) < measure I s := by
  obtain ⟨_, _, hx, hne⟩ := h
  unfold measure
  simp only [apply]
  have hss : (univ.filter fun v => I.exile v = true ∧ v ∉ insert u s.exiled) ⊂
      (univ.filter fun v => I.exile v = true ∧ v ∉ s.exiled) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨?_, ?_⟩
    · intro v; simp only [mem_filter, mem_univ, true_and, mem_insert, not_or]; exact fun h => ⟨h.1, h.2.2⟩
    · intro heq
      have : u ∈ univ.filter fun v => I.exile v = true ∧ v ∉ s.exiled := by simp [hx, hne]
      rw [← heq] at this
      simp at this
  exact Nat.add_lt_add_right (Nat.add_lt_add_right (card_lt_card hss) _) _

theorem measure_move {s : St U E} {u : U} (h : enabled I s (.move u)) :
    measure I (apply I s (.move u)) < measure I s := by
  obtain ⟨hm, hnx, hnm, _, _, _⟩ := h
  unfold measure
  simp only [apply]
  have hss : (univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ insert u s.moved) ⊂
      (univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ s.moved) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨?_, ?_⟩
    · intro v; simp only [mem_filter, mem_univ, true_and, mem_insert, not_or]; exact fun h => ⟨h.1, h.2.1, h.2.2.2⟩
    · intro heq
      have : u ∈ univ.filter fun v => I.mover v = true ∧ I.exile v = false ∧ v ∉ s.moved := by
        simp [hm, hnx, hnm]
      rw [← heq] at this
      simp at this
  exact Nat.add_lt_add_right (Nat.add_lt_add_left (card_lt_card hss) _) _

theorem measure_group {s : St U E} {t : E} {G : Finset U} (h : groupOK I s t G) :
    measure I (groupApply I s t G) < measure I s := by
  obtain ⟨⟨v, hv⟩, hen, hsum⟩ := h
  obtain ⟨_, _, _, htd, hk, _⟩ := hen v hv
  unfold measure
  simp only [groupApply, hsum, ite_true]
  have hss : (univ.filter fun e => I.kill e = true ∧ e ∉ insert t s.dead) ⊂
      (univ.filter fun e => I.kill e = true ∧ e ∉ s.dead) := by
    refine Finset.ssubset_iff_subset_ne.2 ⟨?_, ?_⟩
    · intro x; simp only [mem_filter, mem_univ, true_and, mem_insert, not_or]; exact fun h => ⟨h.1, h.2.2⟩
    · intro heq
      have : t ∈ univ.filter fun e => I.kill e = true ∧ e ∉ s.dead := by simp [hk, htd]
      rw [← heq] at this
      simp at this
  exact Nat.add_lt_add_left (card_lt_card hss) _

/-- **The DP search is complete whenever `NoCombatExiles I` (`combat_exiles = 0`)**: whatever can be realized,
the restricted search (non-combat exiles up front, moves first, minimal killing groups) realizes. -/
theorem dpReach_of_reach (hnc : NoCombatExiles I) (s : St U E)
    (hinv : ∀ e, e ∉ s.dead → s.acc e < I.hp e) (h : Reach I s) : DPReach I s := by
  induction hm : measure I s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases hex : ∃ u, enabled I s (.exile u)
    · obtain ⟨u, hu⟩ := hex
      have hnc_u : ∀ e, I.kill e = true → I.dmg u e = 0 := fun e hk => hnc u e hu.2.2.1 hk
      refine DPReach.exile u hu
        (ih _ (hm ▸ measure_exile I hu) _ ?_ (reach_after_noncombat_exile I hu hnc_u h) rfl)
      intro e he; exact hinv e (by simpa [apply] using he)
    · have hex' : ∀ v, ¬ enabled I s (.exile v) := fun v hv => hex ⟨v, hv⟩
      by_cases hmv : ∃ u, enabled I s (.move u)
      · obtain ⟨u, hu⟩ := hmv
        refine DPReach.move u hex' hu
          (ih _ (hm ▸ measure_move I hu) _ ?_ (reach_after_move I hu h) rfl)
        intro e he; exact hinv e (by simpa [apply] using he)
      · have hmv' : ∀ u, ¬ enabled I s (.move u) := fun u hu => hmv ⟨u, hu⟩
        rcases nreach_of_reach I hnc h with hg | ⟨u, hu, _⟩ | ⟨u, hu, _⟩ | ⟨t, G, hG, hr⟩
        · exact DPReach.done hg
        · exact absurd hu (hmv' u)
        · exact absurd hu (hex' u)
        · have halive : s.acc t < I.hp t := hinv t (hG.2.1 _ hG.1.choose_spec).2.2.2.1
          obtain ⟨G0, hsub, hok, hmin⟩ := exists_minimal I hG halive
          have hr0 : Reach I (groupApply I s t G0) :=
            reach_of_better I (better_group I hsub hok) (reach_of_nreach I hr)
          refine DPReach.group t G0 hex' hmv' hok hmin (ih _ (hm ▸ measure_group I hok) _ ?_ hr0 rfl)
          intro e he
          simp only [groupApply] at he ⊢
          have het : e ≠ t := by rintro rfl; simp [hok.2.2] at he
          simp only [hok.2.2, ite_true, mem_insert, not_or] at he
          simp [Function.update, het, hinv e he.2]

/-- Sound unconditionally: whatever `DPReach` realizes is realizable. -/
theorem reach_of_dpReach {s : St U E} (h : DPReach I s) : Reach I s := by
  induction h with
  | done hg => exact Reach.done hg
  | exile u hu _ ih => exact Reach.step _ hu ih
  | move u _ hu _ ih => exact Reach.step _ hu ih
  | group t G _ _ hok _ _ ih => exact reach_of_group I hok ih

/-- **`dp_realize` decides realizability when `combat_exiles = 0`** (covering both `allowExile = false` and
`allowExile = true` with pure non-combat exiles applied up front). -/
theorem realizable_iff_dpReach (hnc : NoCombatExiles I) :
    Realizable I ↔ DPReach I (start (U := U) (E := E)) :=
  ⟨fun h => dpReach_of_reach I hnc _ (fun e _ => I.hp_pos e) h,
   reach_of_dpReach I⟩

/-- Backwards-compatible specialization for declarations without exiles. -/
theorem realizable_iff_dpReach_noExile (h : ∀ u, I.exile u = false) :
    Realizable I ↔ DPReach I (start (U := U) (E := E)) :=
  realizable_iff_dpReach I (noCombatExiles_of_no_exile I h)

end AbstractDP

/-! ## Part 2: Hex-aware combat-exile DP soundness & the B2 greedy-`close()` counterexample

When `allowExile = true` and `combat_exiles ≠ 0`, a declared `MOVE_EXILE` unit (`dest u = none`) has no fixed
destination: it may attack from its origin and exile, move to an empty reachable relay hex `h`, attack, and
exile (`Move -> Attack -> Exile`), or exile early from its origin.

Below we formalize this concrete hex-aware turn model (`ExileBoard`), prove that every `Found` witness from
`dp_realize_log_bounded` with combat exiles is legally realizable (`exileReach_of_dpExileReach`), and then
prove on the exact B2 counterexample (#1197 / #1198) that running greedy `close()` before combat-exile strikes
permanently blocks a legal relay — proving why `can_prove_impossible` MUST require `combat_exiles == 0`.
-/

section CombatExileDP

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- A complete declaration on an explicit hex board with `MOVE_EXILE` (`dest u = none`). -/
structure ExileBoard (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  orig : U → H
  orig_inj : Function.Injective orig
  /-- `some d`: non-exiled declared destination (`d = orig u` stays); `none`: declared `MOVE_EXILE`. -/
  dest : U → Option H
  allowExile : Bool
  isNecro : U → Bool
  /-- `u` can walk/fly from `orig u` to `h` once the enemies `D` are dead. -/
  reach : U → H → Finset E → Bool
  /-- Damage `u` deals `e` attacking from hex `h` (0 if out of range / lumbering off origin / wrong fate). -/
  dmg : U → H → E → ℕ
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  kill : E → Bool
  necro : E → Bool

/-- Board state during the attack phase with explicit positions (`pos u = none` means exiled). -/
@[ext]
structure ExileSt (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  used : Finset U
  acc : E → ℕ

/-- Concrete single actions on `ExileBoard`. -/
inductive ExileAct (U E H : Type)
  | move (u : U) (h : H)
  | atk (u : U) (e : E)
  | exile (u : U)
  deriving DecidableEq

/-- Whether a concrete action is enabled on `ExileBoard`. -/
def exileEnabled (B : ExileBoard U E H) (s : ExileSt U E H) : ExileAct U E H → Prop
  | .move u h =>
      (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      u ∉ s.moved ∧ u ∉ s.used ∧
      B.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      (∀ d, B.dest u = some d → h = d)
  | .atk u e =>
      ∃ h, s.pos u = some h ∧ u ∉ s.used ∧
        (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved) ∧
        e ∉ s.dead ∧ B.kill e = true ∧ 0 < B.dmg u h e
  | .exile u =>
      B.allowExile = true ∧ B.isNecro u = false ∧ B.dest u = none ∧ (s.pos u).isSome

/-- Apply a concrete action on `ExileBoard`. -/
def exileApply (B : ExileBoard U E H) (s : ExileSt U E H) : ExileAct U E H → ExileSt U E H
  | .move u h => { s with pos := Function.update s.pos u (some h), moved := insert u s.moved }
  | .atk u e =>
    let d := match s.pos u with | some h => B.dmg u h e | none => 0
    let a := s.acc e + d
    { s with used := insert u s.used
             acc := Function.update s.acc e a
             dead := if B.hp e ≤ a then insert e s.dead else s.dead }
  | .exile u => { s with pos := Function.update s.pos u none }

/-- Goal of a complete declaration on `ExileBoard`. -/
def exileGoal (B : ExileBoard U E H) (s : ExileSt U E H) : Prop :=
  (∃ e ∈ s.dead, B.necro e = true) ∨
    ((∀ u, s.pos u = B.dest u) ∧ (∀ e, B.kill e = true → e ∈ s.dead))

/-- Initial state of `ExileBoard`. -/
def exileStart (B : ExileBoard U E H) : ExileSt U E H :=
  ⟨fun u => some (B.orig u), ∅, ∅, ∅, fun _ => 0⟩

/-- Concrete legal reachability on `ExileBoard`. -/
inductive ExileReach (B : ExileBoard U E H) : ExileSt U E H → Prop
  | done {s} : exileGoal B s → ExileReach B s
  | step {s} (a : ExileAct U E H) : exileEnabled B s a → ExileReach B (exileApply B s a) → ExileReach B s

/-- Whether `u` is a combat exile (`MOVE_EXILE` able to attack some declared target from some reachable hex). -/
def isCombatExile (B : ExileBoard U E H) (u : U) : Prop :=
  B.dest u = none ∧ ∃ h e, B.kill e = true ∧ B.reach u h (univ.filter fun x => B.kill x = true) = true ∧
    0 < B.dmg u h e

/-- Net state update of an atomic combat-exile origin strike (`Attack -> Exile`) in `dp_realize_log_bounded`. -/
def dpOriginStrikeApply (B : ExileBoard U E H) (s : ExileSt U E H) (u : U) (c : H) (e : E) :
    ExileSt U E H :=
  let a := s.acc e + B.dmg u c e
  { s with
    pos := Function.update s.pos u none
    used := insert u s.used
    acc := Function.update s.acc e a
    dead := if B.hp e ≤ a then insert e s.dead else s.dead }

/-- Net state update of an atomic combat-exile relay strike (`Move -> Attack -> Exile`, vacating relay hex `h`
again) in `dp_realize_log_bounded`. -/
def dpRelayStrikeApply (B : ExileBoard U E H) (s : ExileSt U E H) (u : U) (h : H) (e : E) :
    ExileSt U E H :=
  let a := s.acc e + B.dmg u h e
  { s with
    pos := Function.update s.pos u none
    moved := insert u s.moved
    used := insert u s.used
    acc := Function.update s.acc e a
    dead := if B.hp e ≤ a then insert e s.dead else s.dead }

/-- Macro transitions emitted by `dp_realize_log_bounded` when `combat_exiles ≠ 0`:
each constructor checks ONLY single-state preconditions in `s` (matching the DP's per-step guards) and
advances directly via the net macro update (greedy move closure, non-exile attack, early exile, atomic
origin `Attack -> Exile`, and atomic relay `Move -> Attack -> Exile`). -/
inductive DPExileReach (B : ExileBoard U E H) : ExileSt U E H → Prop
  | done {s} : exileGoal B s → DPExileReach B s
  | closeMove {s} (u : U) (c d : H) :
      B.dest u = some d → s.pos u = some c → d ≠ c → u ∉ s.moved → u ∉ s.used →
      B.reach u d s.dead = true → (∀ w, s.pos w ≠ some d) →
      DPExileReach B (exileApply B s (.move u d)) → DPExileReach B s
  | nonExileAtk {s} (u : U) (h : H) (e : E) :
      (B.dest u).isSome → s.pos u = some h → u ∉ s.used →
      (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved) →
      e ∉ s.dead → B.kill e = true → 0 < B.dmg u h e →
      DPExileReach B (exileApply B s (.atk u e)) → DPExileReach B s
  | earlyExile {s} (u : U) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none → (s.pos u).isSome →
      DPExileReach B (exileApply B s (.exile u)) → DPExileReach B s
  | originStrikeExile {s} (u : U) (c : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.used → e ∉ s.dead → B.kill e = true → 0 < B.dmg u c e →
      DPExileReach B (dpOriginStrikeApply B s u c e) → DPExileReach B s
  | relayStrikeExile {s} (u : U) (c h : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → h ≠ c → u ∉ s.moved → u ∉ s.used →
      B.reach u h s.dead = true → (∀ w, s.pos w ≠ some h) →
      e ∉ s.dead → B.kill e = true → 0 < B.dmg u h e →
      DPExileReach B (dpRelayStrikeApply B s u h e) → DPExileReach B s

/-- **Macro-expansion soundness for combat-exile DP steps (`ExileBoard`)**:
every macro transition in `DPExileReach` expands into a sequence of individually enabled concrete `ExileAct`
steps whose composition equals the macro's net state update (in particular, `relayStrikeExile` expands into
`Move -> Attack -> Exile` and restores relay hex `h` to empty). -/
theorem exileReach_of_dpExileReach (B : ExileBoard U E H) {s : ExileSt U E H}
    (h : DPExileReach B s) : ExileReach B s := by
  induction h with
  | done hg => exact ExileReach.done hg
  | @closeMove s u c d hdest hpos hne hnm hnu hreach hempty _ ih =>
    have hm : exileEnabled B s (.move u d) :=
      ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, fun d' hd' => by rw [hdest] at hd'; cases hd'; rfl⟩
    exact ExileReach.step (.move u d) hm ih
  | @nonExileAtk s u h e _ hpos hnu hmoved hnd hkill hdmg _ ih =>
    have ha : exileEnabled B s (.atk u e) := ⟨h, hpos, hnu, hmoved, hnd, hkill, hdmg⟩
    exact ExileReach.step (.atk u e) ha ih
  | @earlyExile s u hall hnec hdest hsome _ ih =>
    exact ExileReach.step (.exile u) ⟨hall, hnec, hdest, hsome⟩ ih
  | @originStrikeExile s u c e hall hnec hdest hpos hnu hnd hkill hdmg _ ih =>
    have ha : exileEnabled B s (.atk u e) :=
      ⟨c, hpos, hnu, (fun d hd _ => by rw [hdest] at hd; cases hd), hnd, hkill, hdmg⟩
    have hx : exileEnabled B (exileApply B s (.atk u e)) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [exileApply, hpos]⟩
    have hst : exileApply B (exileApply B s (.atk u e)) (.exile u) = dpOriginStrikeApply B s u c e := by
      ext x <;> simp [exileApply, dpOriginStrikeApply, hpos]
    exact ExileReach.step (.atk u e) ha (ExileReach.step (.exile u) hx (hst.symm ▸ ih))
  | @relayStrikeExile s u c h e hall hnec hdest hpos hne hnm hnu hreach hempty hnd hkill hdmg _ ih =>
    have hm : exileEnabled B s (.move u h) :=
      ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, (fun d hd => by rw [hdest] at hd; cases hd)⟩
    have ha : exileEnabled B (exileApply B s (.move u h)) (.atk u e) :=
      ⟨h, by simp [exileApply], hnu, (fun d hd _ => by rw [hdest] at hd; cases hd), hnd, hkill, hdmg⟩
    have hx : exileEnabled B (exileApply B (exileApply B s (.move u h)) (.atk u e)) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [exileApply]⟩
    have hst : exileApply B (exileApply B (exileApply B s (.move u h)) (.atk u e)) (.exile u) =
        dpRelayStrikeApply B s u h e := by
      ext x <;> simp [exileApply, dpRelayStrikeApply, Function.update_idem]
    exact ExileReach.step (.move u h) hm
      (ExileReach.step (.atk u e) ha (ExileReach.step (.exile u) hx (hst.symm ▸ ih)))

/-! ### Exact B2 counterexample (#1197 / #1198): greedy `close()` blocks a combat-exile relay -/

/-- Exact B2 counterexample from #1197 / #1198:
* Unit `0` (`R`): combat exile (`MOVE_EXILE`, `dest 0 = none`), starts at hex `0`, reaches hex `2`, deals 2 to `E`.
* Unit `1` (`P`): non-exiled mover (`dest 1 = some 2`), starts at hex `1`, reaches hex `2`, deals 2 to `E`.
* Enemy `0` (`E`, Ghost): `hp = 4`, non-necromancer, only attackable from hex `2` (initially empty). -/
def b2Board : ExileBoard (Fin 2) (Fin 1) (Fin 3) where
  orig u := if u = 0 then 0 else 1
  orig_inj := by
    intro u v h
    fin_cases u <;> fin_cases v <;> simp_all
  dest u := if u = 0 then none else some 2
  allowExile := true
  isNecro _ := false
  reach _ h _ := h == 2
  dmg _ h _ := if h = 2 then 2 else 0
  hp _ := 4
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

/-- `b2Board` has exactly 1 combat exile (`R = 0`). -/
theorem b2_has_one_combat_exile :
    isCombatExile b2Board 0 ∧ ¬ isCombatExile b2Board 1 := by
  refine ⟨⟨rfl, 2, 0, rfl, rfl, by simp [b2Board]⟩, ?_⟩
  rintro ⟨hd, _⟩
  simp [b2Board] at hd

/-- `b2Board` IS legally realizable via `R -> 2, R atk E, R exile, P -> 2, P atk E`. -/
theorem b2_realizable : ExileReach b2Board (exileStart b2Board) := by
  -- Step 1: R (0) moves to empty relay hex 2
  have h1 : exileEnabled b2Board (exileStart b2Board) (.move 0 2) := by
    refine ⟨⟨0, rfl, by decide⟩, by simp [exileStart], by simp [exileStart], rfl, ?_, ?_⟩
    · intro w; fin_cases w <;> simp [exileStart, b2Board]
    · intro d hd; simp [b2Board] at hd
  refine ExileReach.step (.move 0 2) h1 ?_
  -- Step 2: R (0) attacks E (0) from hex 2 (deals 2, acc = 2)
  let s1 := exileApply b2Board (exileStart b2Board) (.move 0 2)
  have h2 : exileEnabled b2Board s1 (.atk 0 0) := by
    refine ⟨2, by simp [s1, exileApply], by simp [s1, exileApply, exileStart], ?_,
      by simp [s1, exileApply, exileStart], rfl, by simp [b2Board]⟩
    intro d hd; simp [b2Board] at hd
  refine ExileReach.step (.atk 0 0) h2 ?_
  -- Step 3: R (0) exiles from hex 2, freeing hex 2
  let s2 := exileApply b2Board s1 (.atk 0 0)
  have h3 : exileEnabled b2Board s2 (.exile 0) := by
    exact ⟨rfl, rfl, rfl, by simp [s2, s1, exileApply]⟩
  refine ExileReach.step (.exile 0) h3 ?_
  -- Step 4: P (1) moves to now-empty hex 2
  let s3 := exileApply b2Board s2 (.exile 0)
  have h4 : exileEnabled b2Board s3 (.move 1 2) := by
    refine ⟨⟨1, by simp [s3, s2, s1, exileApply, exileStart, b2Board], by decide⟩,
      by simp [s3, s2, s1, exileApply, exileStart],
      by simp [s3, s2, s1, exileApply, exileStart], rfl, ?_, ?_⟩
    · intro w; fin_cases w <;> simp [s3, s2, s1, exileApply, exileStart, b2Board]
    · intro d hd; simp [b2Board] at hd; exact hd
  refine ExileReach.step (.move 1 2) h4 ?_
  -- Step 5: P (1) attacks E (0) from hex 2 (deals 2, acc = 4 >= 4 -> E dies!)
  let s4 := exileApply b2Board s3 (.move 1 2)
  have h5 : exileEnabled b2Board s4 (.atk 1 0) := by
    refine ⟨2, by simp [s4, exileApply],
      by simp [s4, s3, s2, s1, exileApply, exileStart], ?_, ?_, rfl, by simp [b2Board]⟩
    · intro _ _ _; simp [s4, exileApply]
    · simp [s4, s3, s2, s1, exileApply, exileStart, b2Board]
  refine ExileReach.step (.atk 1 0) h5 ?_
  -- Goal reached!
  refine ExileReach.done (Or.inr ⟨?_, ?_⟩)
  · intro u; fin_cases u <;> simp [exileApply, exileStart, b2Board]
  · intro e _; fin_cases e; simp [exileApply, exileStart, b2Board]

/-- At the start of `b2Board`, greedy `close()`'s move `.move 1 2` (`P -> 2`) IS enabled because hex `2` is empty. -/
theorem b2_greedy_close_enabled : exileEnabled b2Board (exileStart b2Board) (.move 1 2) := by
  refine ⟨⟨1, rfl, by decide⟩, by simp [exileStart], by simp [exileStart], rfl, ?_, ?_⟩
  · intro w; fin_cases w <;> simp [exileStart, b2Board]
  · intro d hd; simp [b2Board] at hd; exact hd

/-- Invariant after greedy `close()` executes `P -> 2`:
`P` is permanently at hex `2` (`pos 1 = some 2`, `1 ∈ moved`), `R` can never reach hex `2` (`pos 0 ≠ some 2`),
and `E` never reaches `hp = 4` (`acc 0 + (if 1 ∈ used then 0 else 2) ≤ 2`, `0 ∉ dead`). -/
def b2BlockedInv (s : ExileSt (Fin 2) (Fin 1) (Fin 3)) : Prop :=
  s.pos 1 = some 2 ∧ (1 : Fin 2) ∈ s.moved ∧ s.pos 0 ≠ some 2 ∧ (0 : Fin 1) ∉ s.dead ∧
    s.acc 0 + (if (1 : Fin 2) ∈ s.used then 0 else 2) ≤ 2

theorem b2BlockedInv_step {s : ExileSt (Fin 2) (Fin 1) (Fin 3)} (hinv : b2BlockedInv s)
    {a : ExileAct (Fin 2) (Fin 1) (Fin 3)} (ha : exileEnabled b2Board s a) :
    b2BlockedInv (exileApply b2Board s a) := by
  obtain ⟨hp1, hm1, hp0, hnd, hacc⟩ := hinv
  cases a with
  | move u h =>
    obtain ⟨_, hnm, _, hreach, hempty, _⟩ := ha
    have hh2 : h = 2 := by simpa [b2Board] using hreach
    subst hh2
    exact absurd hp1 (hempty 1)
  | exile u =>
    obtain ⟨_, _, hdest, _⟩ := ha
    have hu0 : u = 0 := by
      fin_cases u
      · rfl
      · simp [b2Board] at hdest
    subst hu0
    refine ⟨by simp [exileApply, hp1], hm1, by simp [exileApply], hnd, hacc⟩
  | atk u e =>
    obtain ⟨h, hpos, hnu, _, _, _, hdmg⟩ := ha
    have he0 : e = 0 := by fin_cases e; rfl
    subst he0
    have hh2 : h = 2 := by
      by_contra hne
      simp [b2Board, hne] at hdmg
    subst hh2
    have hu1 : u = 1 := by
      fin_cases u
      · exact absurd hpos hp0
      · rfl
    subst hu1
    have hacc2 : s.acc 0 + 2 ≤ 2 := by simpa [hnu] using hacc
    have hnotkill : ¬ (4 ≤ s.acc 0 + 2) := by omega
    refine ⟨hp1, hm1, hp0, ?_, ?_⟩
    · simp only [exileApply, hp1, b2Board, ite_true, hnotkill, ite_false]
      exact hnd
    · simp only [exileApply, hp1, b2Board, ite_true, Function.update_self, mem_insert,
        true_or, ite_true, add_zero]
      exact hacc2

theorem b2_not_reach_of_inv {s : ExileSt (Fin 2) (Fin 1) (Fin 3)} (hinv : b2BlockedInv s) :
    ¬ ExileReach b2Board s := by
  intro hr
  induction hr with
  | @done s hg =>
    rcases hg with ⟨e, he, hne⟩ | ⟨_, hk⟩
    · simp [b2Board] at hne
    · exact hinv.2.2.2.1 (hk 0 rfl)
  | step a ha _ ih =>
    exact ih (b2BlockedInv_step hinv ha)

/-- **Exact B2 theorem (`can_prove_impossible` MUST require `combat_exiles == 0`)**:
On `b2Board` (which has 1 combat exile and IS legally realizable), executing greedy `close()`'s enabled move
`P -> 2` before combat-exile strikes produces a state from which NO legal sequence reaches the goal!
Hence `dp_realize_log_bounded` cannot soundly declare `Impossible` whenever `combat_exiles ≠ 0`. -/
theorem b2_can_prove_impossible_requires_zero_combat_exiles :
    ExileReach b2Board (exileStart b2Board) ∧
    isCombatExile b2Board 0 ∧
    exileEnabled b2Board (exileStart b2Board) (.move 1 2) ∧
    ¬ ExileReach b2Board (exileApply b2Board (exileStart b2Board) (.move 1 2)) := by
  refine ⟨b2_realizable, b2_has_one_combat_exile.1, b2_greedy_close_enabled, ?_⟩
  apply b2_not_reach_of_inv
  refine ⟨by simp [exileApply], by simp [exileApply],
    by simp [exileApply, exileStart, b2Board],
    by simp [exileApply, exileStart],
    by simp [exileApply, exileStart]⟩

end CombatExileDP

end Minions
