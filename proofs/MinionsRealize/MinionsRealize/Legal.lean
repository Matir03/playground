import MinionsRealize.Model

/-!
# The three-verdict legality decision on lattice nodes (`legal.rs`, updated for `allow_exile` / zero-SAT)

A lattice node commits some enemies to be removed (`Kill` / `Unsummon`) or to stay (`Stay`), and some friends to
end on given hexes (`DestCommit.at_ h`) or to exile (`DestCommit.exiled`); the rest is open (`DestCommit.open_`).
`legal::decide` accepts (an action list replayed through the game rules), rejects, or leaves the node undecided.

This file proves soundness of BOTH the accept/replay path and EVERY exile-era rejection rule in `legal.rs`,
directly against concrete operational turn traces (`TraceOK ∧ TurnValid`, via `run_of_trace` and
`blockerAssign_of_trace`), for both `allowExile = false` and `allowExile = true`, and for both normal turns
(`winOnly = false`) and mid-turn necromancer-win turns (`winOnly = true`):

1. **Concrete Operational Turn Semantics (`TurnState`, `TurnAct`, `TraceOK`)**:
   - Models single moves, simultaneous swap cycles (`MinionsMove::Cycle`), attacks, exiles (`Action.exile`,
     gated on `canExile`), and mid-turn necromancer wins (`winOnly = true`).
   - Computable step-by-step operational interpreter `replayStep` / `replaySteps` / `replayTurn` and its
     structural soundness & completeness theorem `replayTurn_sound` / `replayTurn_eq_true_iff`.
   - Proves `append_exile_preserves_valid`: appending `.exile u` for any on-board unit with `G.canExile u = true`
     (modeling `exile_bystanders` and dual-exile promotions) preserves `TraceOK ∧ TurnValid`.
   - Proves `committedStay_always_occupied`, `committedStay_never_exilable_occupied`, and
     `committedStay_occupant_dest_or_orig`: committed stayers AND committed non-exiled swap cycles
     (`committed_stay_bb`) are occupied at EVERY step of EVERY legal turn (normal or win).
   - Proves `stay_nonexilable_never_vacates` & `stay_h_exclusive`: a non-exilable friend attacking from its
     origin occupies its origin throughout the entire turn, so NO other attacker (exilable or not) can share it.
   - Proves `relay_hard_order`: if an exilable relay `r` moves onto `h ≠ orig r`, attacks, and exiles while a
     non-exilable mover `p ≠ r` moves onto `h`, then `t_mr < t_ar < t_er < t_mp` (justifying the hard edge
     `move(p) -> move(r)` in `ordered`).
2. **Operational-Trace Bridge (`run_of_trace`), Exile-Aware Layers (`layers_in`), Faithful Occupancy Fixpoint (`occ_view_in`), Cover & Hall Bounds (`deficiency_in`)**:
   - Constructs `Run G winOnly` directly from any concrete operational trace `TraceOK ∧ TurnValid` (`run_of_trace`).
   - Generalizes `layers` to split non-exilable attackers (summed per hex) and exilable attackers (summed per
     friend outside `committedStay`), under both `winOnly = false` and `winOnly = true` (`mem_lfp`).
   - Faithfully formalizes `occ_view_in` (`occStep` / `occLfp`, including `Open`/`Exiled` seeding, committed
     stayer exclusion, simultaneous swap rotations, and `fin_of` exclusion) and proves `occLfp_sound`
     (`r.R ⊆ (occLfp).1 ∧ r.left ⊆ (occLfp).2`) directly from trace timestamps with NO external `hL` hypothesis,
     certifying `Reason::OccupiedTarget`, `Reason::OccupiedMover`, and `win_disproved`'s occupancy check.
   - Generalizes `cover_bound` and `hall_bound` to `allowExile` + `winOnly` with `committedStay`-tightened `slot`
     (matching `legal.rs:891-892`) and occupancy-tightened `occSlot`.
3. **Hard/Soft Event Graph Ordering (`ordered`), Concrete `BlockerAssign` Bridge (`blockerAssign_of_trace`), & `push_target` Soundness**:
   - Proves `no_hard_cycle` and instantiates it on actual trace timestamps in `blockerAssign_of_run` /
     `blockerAssign_of_trace` with `commBlk` defined concretely as the intersection of open blocker sets,
     certifying `Reason::NoBlockerAssignment` and `legal.rs::win_disproved` (`win_disproved_sound`).
   - Proves `ex_dom_sound` and `free_hex_dedup_sound` using `Geo.dmg_uniform` (no external damage hypotheses).
   - Proves `infeasible_of_no_assign` (with `stay_h`, `committedStay`, `winOnly`, and `homes_ok` on non-exilable).
4. **Updated Polynomial Time Bound (`decideCost_le`)**:
   - Reflects the zero-SAT budgets (`ASSIGN_BUDGET = 256`, `GROUP_NODES = 512`, `RELAXED_BUDGET = 16384`,
     up to 8 committed-mover retries, and 3rd pass `exile_bystanders`): still `O(N^5) = O(n^10)`.
-/

namespace Minions.Legal

open Finset

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- A lattice node's commitments, in a fixed turn start (extended for `allow_exile` and `win_only`). -/
structure Geo (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  /-- Starting hex of each friendly unit (pairwise distinct). -/
  orig : U → H
  orig_inj : Function.Injective orig
  /-- Damage friend `u` deals enemy `e` attacking from hex `h` (0 if out of range / wrong mode / lumbering off origin). -/
  dmg : U → H → E → ℕ
  /-- Positive attack damage depends only on the attacker and target, not on which attacking hex is used
  (`legal.rs::kill_dmg` / `can_unsummon`). -/
  dmg_uniform : ∀ u h₁ h₂ e, 0 < dmg u h₁ e → 0 < dmg u h₂ e → dmg u h₁ e = dmg u h₂ e
  /-- What removing `e` takes. -/
  need : E → ℕ
  /-- Friend `u` can stand on hex `h` once the enemies `D` are gone. -/
  opens : U → H → Finset E → Bool
  opens_mono : ∀ u h D D', D ⊆ D' → opens u h D = true → opens u h D' = true
  opens_orig : ∀ u D, opens u (orig u) D = true
  /-- Committed to stay. -/
  stay : E → Bool
  /-- Committed to be removed. -/
  remove : E → Bool
  /-- Whether enemy `e` is the enemy necromancer (removing it wins immediately). -/
  enemyNecro : E → Bool
  /-- Whether exiling is allowed in this game variant (`Query.allow_exile`). -/
  allowExile : Bool
  /-- Whether friendly unit `u` is our necromancer (cannot exile). -/
  isNecro : U → Bool
  /-- A friend's destination commitment (`DestCommit::Open`, `At(h)`, or `Exiled`). -/
  dest : U → Minions.DestCommit H

variable (G : Geo U E H)

/-- Whether friend `u` is permitted to exile (`legal.rs::can_exile_f`). -/
def Geo.canExile (u : U) : Bool :=
  Minions.canExileUnit G.allowExile (G.isNecro u) (G.dest u)

theorem Geo.canExile_eq_true_iff (u : U) :
    G.canExile u = true ↔ G.allowExile = true ∧ G.isNecro u = false ∧ ∀ h, G.dest u ≠ .at_ h :=
  Minions.canExileUnit_eq_true_iff G.allowExile (G.isNecro u) (G.dest u)

/-- Whether friend `u` may attack from hex `h` under query `G` (`legal.rs::attacks_from_in`):
a committed non-exiling friend `At(d)` only from `d`, or also from `orig u` when `winOnly = true`. -/
def Geo.attacksFrom (winOnly : Bool) (u : U) (h : H) : Bool :=
  match G.dest u with
  | .at_ d => decide (d = h ∨ (winOnly = true ∧ h = G.orig u))
  | .open_ | .exiled => true

/-- A committed non-exiled swap cycle (including 1-cycles, i.e., committed stayers `dest u = At(orig u)`). -/
def Geo.IsCommittedCycle (C : Finset U) : Prop :=
  C.Nonempty ∧ ∀ u ∈ C, ∃ v ∈ C, G.dest u = .at_ (G.orig v)

/-- Hexes permanently occupied throughout the turn (`legal.rs::committed_stay_bb`):
committed stayers AND committed non-exiled swap cycles. -/
def Geo.committedStay (h : H) : Prop :=
  ∃ C : Finset U, G.IsCommittedCycle C ∧ ∃ u ∈ C, h = G.orig u

theorem Geo.committedStay_of_stay {u : U} (hd : G.dest u = .at_ (G.orig u)) :
    G.committedStay (G.orig u) :=
  ⟨{u}, ⟨singleton_nonempty u, fun x hx => ⟨u, mem_singleton_self u, by rw [mem_singleton.1 hx]; exact hd⟩⟩,
    u, mem_singleton_self u, rfl⟩

theorem Geo.not_canExile_of_mem_cycle {C : Finset U} (hC : G.IsCommittedCycle C) {u : U} (hu : u ∈ C) :
    G.canExile u = false := by
  obtain ⟨v, _, hv⟩ := hC.2 u hu
  simp [Geo.canExile, Minions.canExileUnit, hv]

/-! ## Section 1: Concrete operational turn semantics & first-principles proofs of exile-era invariants -/

/-- Concrete board state during a turn (`pos u = none` means `u` has been exiled). -/
@[ext]
structure TurnState (U E H : Type) where
  pos : U → Option H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  acc : E → ℕ

/-- Concrete turn actions: single move, simultaneous swap cycle, attack, and exile. -/
inductive TurnAct (U E H : Type)
  | move (u : U) (h : H)
  | cycle (S : Finset U) (f : U → H)
  | atk (u : U) (e : E)
  | exile (u : U)

/-- Initial board state at the start of the turn. -/
def turnStart : TurnState U E H :=
  ⟨fun u => some (G.orig u), ∅, ∅, ∅, fun _ => 0⟩

/-- Whether a concrete action is enabled in state `s` under the query commitments `G`. -/
def turnEnabled (s : TurnState U E H) : TurnAct U E H → Prop
  | .move u h =>
      s.pos u = some (G.orig u) ∧ h ≠ G.orig u ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧
      G.opens u h s.dead = true ∧ (∀ w, s.pos w ≠ some h) ∧
      (∀ d, G.dest u = .at_ d → h = d)
  | .cycle S f =>
      S.Nonempty ∧
      (∀ u ∈ S, s.pos u = some (G.orig u) ∧ f u ≠ G.orig u ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧
        G.opens u (f u) s.dead = true ∧ (∀ d, G.dest u = .at_ d → f u = d)) ∧
      (∀ u ∈ S, ∃ v ∈ S, f u = G.orig v) ∧
      Set.InjOn f S
  | .atk u e =>
      ∃ h, s.pos u = some h ∧ u ∉ s.attacked ∧ G.stay e = false ∧ e ∉ s.dead ∧ 0 < G.dmg u h e
  | .exile u =>
      G.canExile u = true ∧ (s.pos u).isSome

/-- Apply a concrete turn action to `s`. -/
def turnApply (s : TurnState U E H) : TurnAct U E H → TurnState U E H
  | .move u h =>
      { s with pos := Function.update s.pos u (some h), moved := insert u s.moved }
  | .cycle S f =>
      { s with pos := fun u => if u ∈ S then some (f u) else s.pos u, moved := s.moved ∪ S }
  | .atk u e =>
      let d := match s.pos u with | some h => G.dmg u h e | none => 0
      let a := s.acc e + d
      { s with attacked := insert u s.attacked
               acc := Function.update s.acc e a
               dead := if G.need e ≤ a then insert e s.dead else s.dead }
  | .exile u =>
      { s with pos := Function.update s.pos u none }

/-- End-of-turn validity for normal turns (`winOnly = false`) or mid-turn necromancer wins (`winOnly = true`). -/
def TurnValid (winOnly : Bool) (s : TurnState U E H) : Prop :=
  if winOnly = true then
    ∃ n ∈ s.dead, G.enemyNecro n = true
  else
    (∀ e, G.remove e = true → e ∈ s.dead) ∧
    (∀ u d, G.dest u = .at_ d → s.pos u = some d) ∧
    (∀ u, G.dest u = .exiled → s.pos u = none)

/-- State after `k` steps of an action list `l` starting from `s`. -/
def stateAt (s : TurnState U E H) : List (TurnAct U E H) → ℕ → TurnState U E H
  | [], _ => s
  | _ :: _, 0 => s
  | a :: l, k + 1 => stateAt (turnApply G s a) l k

/-- Every action in `l` is enabled when played from `s`. -/
def TraceOK (s : TurnState U E H) : List (TurnAct U E H) → Prop
  | [] => True
  | a :: l => turnEnabled G s a ∧ TraceOK (turnApply G s a) l

theorem stateAt_zero (s : TurnState U E H) (l : List (TurnAct U E H)) :
    stateAt G s l 0 = s := by
  cases l <;> rfl

theorem stateAt_succ_getElem (s : TurnState U E H) (l : List (TurnAct U E H)) {k : ℕ}
    (hk : k < l.length) :
    stateAt G s l (k + 1) = turnApply G (stateAt G s l k) l[k] := by
  induction l generalizing s k with
  | nil => simp at hk
  | cons a l ih =>
    cases k with
    | zero => simp [stateAt, stateAt_zero]
    | succ k =>
      simp only [stateAt, List.getElem_cons_succ]
      exact ih (turnApply G s a) (Nat.lt_of_succ_lt_succ hk)

theorem traceOK_enabled_getElem {s : TurnState U E H} {l : List (TurnAct U E H)}
    (htr : TraceOK G s l) {k : ℕ} (hk : k < l.length) :
    turnEnabled G (stateAt G s l k) l[k] := by
  induction l generalizing s k with
  | nil => simp at hk
  | cons a l ih =>
    cases k with
    | zero => simpa [stateAt] using htr.1
    | succ k =>
      simp only [stateAt, List.getElem_cons_succ]
      exact ih htr.2 (Nat.lt_of_succ_lt_succ hk)

theorem stateAt_ge_length (s : TurnState U E H) (l : List (TurnAct U E H)) {k : ℕ}
    (hk : l.length ≤ k) :
    stateAt G s l k = stateAt G s l l.length := by
  induction l generalizing s k with
  | nil => simp [stateAt]
  | cons a l ih =>
    cases k with
    | zero => simp at hk
    | succ k =>
      simp only [stateAt, List.length_cons]
      exact ih (turnApply G s a) (Nat.le_of_succ_le_succ hk)

/-! ### Computable operational turn interpreter (`replayTurn`) and exile-append safety -/

/-- Computable single-step legality predicate matching `turnEnabled` (`legal::schedule` replay contract). -/
def checkEnabled (s : TurnState U E H) : TurnAct U E H → Bool
  | .move u h =>
      decide (s.pos u = some (G.orig u)) &&
      decide (h ≠ G.orig u) &&
      decide (u ∉ s.moved) &&
      decide (u ∉ s.attacked) &&
      G.opens u h s.dead &&
      decide (∀ w, s.pos w ≠ some h) &&
      (match G.dest u with | .at_ d => decide (h = d) | _ => true)
  | .cycle S f =>
      decide S.Nonempty &&
      decide (∀ u ∈ S, s.pos u = some (G.orig u) ∧ f u ≠ G.orig u ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧
        G.opens u (f u) s.dead = true ∧ (match G.dest u with | .at_ d => decide (f u = d) | _ => true) = true) &&
      decide (∀ u ∈ S, ∃ v ∈ S, f u = G.orig v) &&
      decide (∀ u ∈ S, ∀ v ∈ S, f u = f v → u = v)
  | .atk u e =>
      match s.pos u with
      | some h => decide (u ∉ s.attacked) && !G.stay e && decide (e ∉ s.dead) && decide (0 < G.dmg u h e)
      | none => false
  | .exile u =>
      G.canExile u && (s.pos u).isSome

theorem checkEnabled_eq_true_iff (s : TurnState U E H) (a : TurnAct U E H) :
    checkEnabled G s a = true ↔ turnEnabled G s a := by
  cases a with
  | move u h =>
    simp only [checkEnabled, turnEnabled, Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
      refine ⟨h1, h2, h3, h4, h5, h6, fun d hd => ?_⟩
      simpa [hd] using h7
    · rintro ⟨h1, h2, h3, h4, h5, h6, h7⟩
      refine ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, ?_⟩
      cases hd : G.dest u with
      | open_ => simp
      | exiled => simp
      | at_ d => simpa using h7 d hd
  | cycle S f =>
    simp only [checkEnabled, turnEnabled, Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨hne, hS⟩, hperm⟩, hinj⟩
      refine ⟨hne, fun u hu => ?_, hperm, fun u hu v hv huv => hinj u hu v hv huv⟩
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hS u hu
      refine ⟨h1, h2, h3, h4, h5, fun d hd => ?_⟩
      simpa [hd] using h6
    · rintro ⟨hne, hS, hperm, hinj⟩
      refine ⟨⟨⟨hne, fun u hu => ?_⟩, hperm⟩, fun u hu v hv huv => hinj hu hv huv⟩
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hS u hu
      refine ⟨h1, h2, h3, h4, h5, ?_⟩
      cases hd : G.dest u with
      | open_ => rfl
      | exiled => rfl
      | at_ d => simpa using h6 d hd
  | atk u e =>
    simp only [checkEnabled, turnEnabled]
    cases hp : s.pos u with
    | none => simp
    | some h =>
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq,
        Option.some.injEq, exists_eq_left']
      constructor
      · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; exact ⟨h1, h2, h3, h4⟩
      · rintro ⟨h1, h2, h3, h4⟩; exact ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
  | exile u =>
    simp only [checkEnabled, turnEnabled, Bool.and_eq_true]

/-- Computable single-step operational interpreter. -/
def replayStep (s : TurnState U E H) (a : TurnAct U E H) : Option (TurnState U E H) :=
  if checkEnabled G s a then some (turnApply G s a) else none

/-- Computable multi-step operational interpreter. -/
def replaySteps (s : TurnState U E H) : List (TurnAct U E H) → Option (TurnState U E H)
  | [] => some s
  | a :: l => (replayStep G s a).bind fun s' => replaySteps s' l

/-- Computable end-of-turn validity checker matching `TurnValid`. -/
def checkTurnValid (winOnly : Bool) (s : TurnState U E H) : Bool :=
  if winOnly then
    decide (∃ n ∈ s.dead, G.enemyNecro n = true)
  else
    decide (∀ e, G.remove e = true → e ∈ s.dead) &&
    decide (∀ u, (match G.dest u with
      | .at_ d => decide (s.pos u = some d)
      | .exiled => decide (s.pos u = none)
      | .open_ => true) = true)

theorem checkTurnValid_eq_true_iff (winOnly : Bool) (s : TurnState U E H) :
    checkTurnValid G winOnly s = true ↔ TurnValid G winOnly s := by
  cases winOnly with
  | true =>
    simp [checkTurnValid, TurnValid]
  | false =>
    simp only [checkTurnValid, TurnValid, Bool.false_eq_true, ite_false,
      Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨hrem, hdest⟩
      refine ⟨hrem, fun u d hd => ?_, fun u hd => ?_⟩
      · simpa [hd] using hdest u
      · simpa [hd] using hdest u
    · rintro ⟨hrem, hat, hex⟩
      refine ⟨hrem, fun u => ?_⟩
      cases hd : G.dest u with
      | open_ => rfl
      | at_ d => simpa using hat u d hd
      | exiled => simpa using hex u hd

theorem replaySteps_eq_some_iff (s s' : TurnState U E H) (l : List (TurnAct U E H)) :
    replaySteps G s l = some s' ↔ TraceOK G s l ∧ s' = stateAt G s l l.length := by
  induction l generalizing s with
  | nil =>
    simp [replaySteps, TraceOK, stateAt, eq_comm]
  | cons a l ih =>
    simp only [replaySteps, replayStep, TraceOK, stateAt, List.length_cons]
    cases hc : checkEnabled G s a with
    | false =>
      have hne : ¬ turnEnabled G s a := by
        rw [← checkEnabled_eq_true_iff]; simp [hc]
      simp [hne]
    | true =>
      have hen : turnEnabled G s a := (checkEnabled_eq_true_iff G s a).1 hc
      simp [hen, ih (turnApply G s a)]

/-- Computable operational turn replayer (`legal::schedule` replay contract). -/
def replayTurn (winOnly : Bool) (l : List (TurnAct U E H)) : Bool :=
  match replaySteps G (turnStart G) l with
  | some s' => checkTurnValid G winOnly s'
  | none => false

/-- **Operational replay soundness and completeness**: `replayTurn` (the computable step-by-step
interpreter) accepts `l` iff `l` is a valid operational turn trace (`TraceOK ∧ TurnValid`). -/
theorem replayTurn_eq_true_iff {winOnly : Bool} {l : List (TurnAct U E H)} :
    replayTurn G winOnly l = true ↔
      TraceOK G (turnStart G) l ∧ TurnValid G winOnly (stateAt G (turnStart G) l l.length) := by
  unfold replayTurn
  cases h : replaySteps G (turnStart G) l with
  | none =>
    simp only [Bool.false_eq_true, false_iff, not_and]
    intro htr _
    have hs := (replaySteps_eq_some_iff G (turnStart G) (stateAt G (turnStart G) l l.length) l).2 ⟨htr, rfl⟩
    rw [h] at hs
    cases hs
  | some s' =>
    obtain ⟨htr, rfl⟩ := (replaySteps_eq_some_iff G (turnStart G) s' l).1 h
    simp [htr, checkTurnValid_eq_true_iff]

theorem replayTurn_sound {winOnly : Bool} {l : List (TurnAct U E H)}
    (h : replayTurn G winOnly l = true) :
    TraceOK G (turnStart G) l ∧ TurnValid G winOnly (stateAt G (turnStart G) l l.length) :=
  (replayTurn_eq_true_iff G).1 h

theorem stateAt_append_length (s : TurnState U E H) (l₁ l₂ : List (TurnAct U E H)) :
    stateAt G s (l₁ ++ l₂) (l₁ ++ l₂).length =
      stateAt G (stateAt G s l₁ l₁.length) l₂ l₂.length := by
  induction l₁ generalizing s with
  | nil => simp [stateAt]
  | cons a l₁ ih =>
    simp only [List.cons_append, List.length_cons, stateAt]
    exact ih (turnApply G s a)

theorem traceOK_append {s : TurnState U E H} {l₁ l₂ : List (TurnAct U E H)} :
    TraceOK G s (l₁ ++ l₂) ↔ TraceOK G s l₁ ∧ TraceOK G (stateAt G s l₁ l₁.length) l₂ := by
  induction l₁ generalizing s with
  | nil => simp [TraceOK, stateAt]
  | cons a l₁ ih =>
    simp only [List.cons_append, TraceOK, stateAt, List.length_cons]
    rw [ih (s := turnApply G s a)]
    tauto

/-- **Trace-level safety of `exile_bystanders` and dual-exile promotions**: appending `.exile u` to any
valid trace for an on-board unit with `G.canExile u = true` produces a valid trace (`TraceOK ∧ TurnValid`),
preserving every `DestCommit.at_` commitment and every removed enemy. -/
theorem append_exile_preserves_valid {winOnly : Bool} {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l)
    (hval : TurnValid G winOnly (stateAt G (turnStart G) l l.length))
    {u : U} (hex : G.canExile u = true)
    (hpos : ((stateAt G (turnStart G) l l.length).pos u).isSome) :
    TraceOK G (turnStart G) (l ++ [TurnAct.exile u]) ∧
      TurnValid G winOnly (stateAt G (turnStart G) (l ++ [TurnAct.exile u]) (l ++ [TurnAct.exile u]).length) := by
  set s_end := stateAt G (turnStart G) l l.length
  have htr' : TraceOK G (turnStart G) (l ++ [TurnAct.exile u]) := by
    rw [traceOK_append]
    exact ⟨htr, ⟨⟨hex, hpos⟩, trivial⟩⟩
  have hstate : stateAt G (turnStart G) (l ++ [TurnAct.exile u]) (l ++ [TurnAct.exile u]).length =
      turnApply G s_end (TurnAct.exile u) := by
    rw [stateAt_append_length]
    simp [stateAt, s_end]
  refine ⟨htr', ?_⟩
  rw [hstate]
  cases winOnly with
  | true =>
    simpa [TurnValid, turnApply] using hval
  | false =>
    obtain ⟨hrem, hat, hex_d⟩ := hval
    have hno_at := ((G.canExile_eq_true_iff u).1 hex).2.2
    refine ⟨by simpa [turnApply] using hrem, fun v d hd => ?_, fun v hd => ?_⟩
    · have hvu : v ≠ u := fun h => hno_at d (h ▸ hd)
      simp [turnApply, Function.update_of_ne hvu, hat v d hd]
    · by_cases hvu : v = u
      · subst hvu; simp [turnApply]
      · simp [turnApply, Function.update_of_ne hvu, hex_d v hd]

/-! ### Core invariants along any concrete legal turn trace -/

/-- Core position invariant: positions are pairwise distinct, unmoved on-board units are at their origin,
moved on-board units are off their origin, and non-exilable units remain on board. -/
structure PosInv (s : TurnState U E H) : Prop where
  inj : ∀ u v h, s.pos u = some h → s.pos v = some h → u = v
  unmoved_orig : ∀ u h, u ∉ s.moved → s.pos u = some h → h = G.orig u
  moved_ne_orig : ∀ u h, u ∈ s.moved → s.pos u = some h → h ≠ G.orig u
  nonEx_some : ∀ u, G.canExile u = false → (s.pos u).isSome

theorem posInv_start : PosInv G (turnStart G) where
  inj u v h hu hv := by
    simp only [turnStart, Option.some.injEq] at hu hv
    exact G.orig_inj (hu.trans hv.symm)
  unmoved_orig u h _ hu := by
    simp only [turnStart, Option.some.injEq] at hu
    exact hu.symm
  moved_ne_orig u _ hm _ := by simp [turnStart] at hm
  nonEx_some u _ := by simp [turnStart]

theorem posInv_step {s : TurnState U E H} (hinv : PosInv G s) {a : TurnAct U E H}
    (ha : turnEnabled G s a) : PosInv G (turnApply G s a) := by
  cases a with
  | move u h =>
    obtain ⟨_, hne, hnm, _, _, hempty, _⟩ := ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro x y c hx hy
      simp only [turnApply] at hx hy
      by_cases hxu : x = u <;> by_cases hyu : y = u
      · exact hxu.trans hyu.symm
      · subst hxu
        simp only [Function.update_self, Option.some.injEq] at hx
        simp only [Function.update_of_ne hyu] at hy
        subst hx; exact absurd hy (hempty y)
      · subst hyu
        simp only [Function.update_self, Option.some.injEq] at hy
        simp only [Function.update_of_ne hxu] at hx
        subst hy; exact absurd hx (hempty x)
      · simp only [Function.update_of_ne hxu] at hx
        simp only [Function.update_of_ne hyu] at hy
        exact hinv.inj x y c hx hy
    · intro x c hxm hx
      simp only [turnApply, mem_insert, not_or] at hxm hx
      simp only [Function.update_of_ne hxm.1] at hx
      exact hinv.unmoved_orig x c hxm.2 hx
    · intro x c hxm hx
      simp only [turnApply, mem_insert] at hxm hx
      rcases hxm with rfl | hxm
      · simp only [Function.update_self, Option.some.injEq] at hx
        exact hx ▸ hne
      · by_cases hxu : x = u
        · subst hxu; exact absurd hxm hnm
        · simp only [Function.update_of_ne hxu] at hx
          exact hinv.moved_ne_orig x c hxm hx
    · intro x hnx
      simp only [turnApply]
      by_cases hxu : x = u
      · subst hxu; simp
      · simp [Function.update_of_ne hxu, hinv.nonEx_some x hnx]
  | cycle S f =>
    obtain ⟨_, hS, hperm, hinj⟩ := ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro x y c hx hy
      simp only [turnApply] at hx hy
      by_cases hxS : x ∈ S <;> by_cases hyS : y ∈ S
      · simp only [hxS, hyS, ite_true, Option.some.injEq] at hx hy
        exact hinj hxS hyS (hx.trans hy.symm)
      · simp only [hxS, ite_true, hyS, ite_false, Option.some.injEq] at hx hy
        obtain ⟨v, hvS, hfv⟩ := hperm x hxS
        have hvpos : s.pos v = some (G.orig v) := (hS v hvS).1
        rw [← hfv, hx] at hvpos
        have hvy : v = y := hinv.inj v y c hvpos hy
        exact absurd (hvy ▸ hvS) hyS
      · simp only [hxS, ite_false, hyS, ite_true, Option.some.injEq] at hx hy
        obtain ⟨v, hvS, hfv⟩ := hperm y hyS
        have hvpos : s.pos v = some (G.orig v) := (hS v hvS).1
        rw [← hfv, hy] at hvpos
        have hvx : v = x := hinv.inj v x c hvpos hx
        exact absurd (hvx ▸ hvS) hxS
      · simp only [hxS, hyS, ite_false] at hx hy
        exact hinv.inj x y c hx hy
    · intro x c hxm hx
      simp only [turnApply, mem_union, not_or] at hxm hx
      simp only [hxm.2, ite_false] at hx
      exact hinv.unmoved_orig x c hxm.1 hx
    · intro x c hxm hx
      simp only [turnApply, mem_union] at hxm hx
      by_cases hxS : x ∈ S
      · simp only [hxS, ite_true, Option.some.injEq] at hx
        exact hx ▸ (hS x hxS).2.1
      · simp only [hxS, ite_false] at hx
        exact hinv.moved_ne_orig x c (hxm.resolve_right hxS) hx
    · intro x hnx
      simp only [turnApply]
      split_ifs
      · simp
      · exact hinv.nonEx_some x hnx
  | atk u e =>
    exact ⟨hinv.inj, hinv.unmoved_orig, hinv.moved_ne_orig, hinv.nonEx_some⟩
  | exile u =>
    obtain ⟨hex, _⟩ := ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro x y c hx hy
      simp only [turnApply] at hx hy
      by_cases hxu : x = u
      · subst hxu; simp at hx
      · by_cases hyu : y = u
        · subst hyu; simp at hy
        · simp only [Function.update_of_ne hxu] at hx
          simp only [Function.update_of_ne hyu] at hy
          exact hinv.inj x y c hx hy
    · intro x c hxm hx
      simp only [turnApply] at hxm hx
      by_cases hxu : x = u
      · subst hxu; simp at hx
      · simp only [Function.update_of_ne hxu] at hx
        exact hinv.unmoved_orig x c hxm hx
    · intro x c hxm hx
      simp only [turnApply] at hxm hx
      by_cases hxu : x = u
      · subst hxu; simp at hx
      · simp only [Function.update_of_ne hxu] at hx
        exact hinv.moved_ne_orig x c hxm hx
    · intro x hnx
      simp only [turnApply]
      by_cases hxu : x = u
      · subst hxu; simp [hex] at hnx
      · simp [Function.update_of_ne hxu, hinv.nonEx_some x hnx]

theorem posInv_stateAt {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l) (k : ℕ) :
    PosInv G (stateAt G (turnStart G) l k) := by
  suffices H : ∀ s l k, PosInv G s → TraceOK G s l → PosInv G (stateAt G s l k) from
    H _ l k (posInv_start G) htr
  intro s l k
  induction l generalizing s k with
  | nil => intro hs _; simpa [stateAt] using hs
  | cons a l ih =>
    intro hs hok
    cases k with
    | zero => simpa [stateAt] using hs
    | succ k => exact ih (turnApply G s a) k (posInv_step G hs hok.1) hok.2

/-- Step monotonicity along any enabled action. -/
theorem trace_step_mono {s : TurnState U E H} {a : TurnAct U E H} (ha : turnEnabled G s a) :
    s.moved ⊆ (turnApply G s a).moved ∧
    s.attacked ⊆ (turnApply G s a).attacked ∧
    s.dead ⊆ (turnApply G s a).dead ∧
    (∀ u, s.pos u = none → (turnApply G s a).pos u = none) := by
  cases a with
  | move u h =>
    refine ⟨subset_insert _ _, Subset.rfl, Subset.rfl, fun x hx => ?_⟩
    have hxu : x ≠ u := by rintro rfl; rw [ha.1] at hx; simp at hx
    simp [turnApply, Function.update_of_ne hxu, hx]
  | cycle S f =>
    refine ⟨subset_union_left, Subset.rfl, Subset.rfl, fun x hx => ?_⟩
    have hxS : x ∉ S := fun hS => by rw [(ha.2.1 x hS).1] at hx; simp at hx
    simp [turnApply, hxS, hx]
  | atk u e =>
    refine ⟨Subset.rfl, subset_insert _ _, ?_, fun _ hx => hx⟩
    simp only [turnApply]
    split_ifs
    · exact subset_insert _ _
    · exact Subset.rfl
  | exile u =>
    refine ⟨Subset.rfl, Subset.rfl, Subset.rfl, fun x hx => ?_⟩
    simp only [turnApply]
    by_cases hxu : x = u
    · subst hxu; simp
    · simp [Function.update_of_ne hxu, hx]

theorem stateAt_mono {s : TurnState U E H} {l : List (TurnAct U E H)} (htr : TraceOK G s l)
    {j k : ℕ} (hjk : j ≤ k) :
    (stateAt G s l j).moved ⊆ (stateAt G s l k).moved ∧
    (stateAt G s l j).attacked ⊆ (stateAt G s l k).attacked ∧
    (stateAt G s l j).dead ⊆ (stateAt G s l k).dead ∧
    (∀ u, (stateAt G s l j).pos u = none → (stateAt G s l k).pos u = none) := by
  induction hjk with
  | refl => exact ⟨Subset.rfl, Subset.rfl, Subset.rfl, fun _ h => h⟩
  | @step m _ ih =>
    by_cases hm : m < l.length
    · rw [stateAt_succ_getElem G s l hm]
      have hst := trace_step_mono G (traceOK_enabled_getElem G htr hm)
      exact ⟨ih.1.trans hst.1, ih.2.1.trans hst.2.1, ih.2.2.1.trans hst.2.2.1,
        fun u hu => hst.2.2.2 u (ih.2.2.2 u hu)⟩
    · have h1 : stateAt G s l (m + 1) = stateAt G s l l.length := stateAt_ge_length G s l (by omega)
      have h2 : stateAt G s l m = stateAt G s l l.length := stateAt_ge_length G s l (by omega)
      rw [h1, ← h2]
      exact ih

theorem pos_stable_step_of_moved {s : TurnState U E H} {a : TurnAct U E H}
    (ha : turnEnabled G s a) {u : U} (hm : u ∈ s.moved) (hnotex : a ≠ .exile u) :
    (turnApply G s a).pos u = s.pos u := by
  cases a with
  | move v h =>
    have hvu : u ≠ v := by rintro rfl; exact ha.2.2.1 hm
    simp [turnApply, Function.update_of_ne hvu]
  | cycle S f =>
    have huS : u ∉ S := fun hS => (ha.2.1 u hS).2.2.1 hm
    simp [turnApply, huS]
  | atk v e => rfl
  | exile v =>
    have hvu : u ≠ v := fun h => hnotex (by rw [h])
    simp [turnApply, Function.update_of_ne hvu]

theorem pos_stable_step_of_attacked_nonEx {s : TurnState U E H} {a : TurnAct U E H}
    (ha : turnEnabled G s a) {u : U} (hnx : G.canExile u = false) (hat : u ∈ s.attacked) :
    (turnApply G s a).pos u = s.pos u := by
  cases a with
  | move v h =>
    have hvu : u ≠ v := by rintro rfl; exact ha.2.2.2.1 hat
    simp [turnApply, Function.update_of_ne hvu]
  | cycle S f =>
    have huS : u ∉ S := fun hS => (ha.2.1 u hS).2.2.2.1 hat
    simp [turnApply, huS]
  | atk v e => rfl
  | exile v =>
    have hvu : u ≠ v := by rintro rfl; simp [ha.1] at hnx
    simp [turnApply, Function.update_of_ne hvu]

theorem pos_stable_of_moved_nonEx {s : TurnState U E H} {l : List (TurnAct U E H)}
    (htr : TraceOK G s l) {u : U} (hnx : G.canExile u = false) {j k : ℕ} (hjk : j ≤ k)
    (hm : u ∈ (stateAt G s l j).moved) :
    (stateAt G s l k).pos u = (stateAt G s l j).pos u := by
  induction hjk with
  | refl => rfl
  | @step m hjm ih =>
    by_cases hml : m < l.length
    · rw [stateAt_succ_getElem G s l hml]
      have hen := traceOK_enabled_getElem G htr hml
      have hmm : u ∈ (stateAt G s l m).moved := (stateAt_mono G htr hjm).1 hm
      have hne : l[m] ≠ .exile u := by
        intro heq
        rw [heq] at hen
        simp [turnEnabled, hnx] at hen
      rw [pos_stable_step_of_moved G hen hmm hne, ih]
    · rw [stateAt_ge_length G s l (by omega), ← stateAt_ge_length G s l (k := m) (by omega)]
      exact ih

theorem pos_stable_of_attacked_nonEx {s : TurnState U E H} {l : List (TurnAct U E H)}
    (htr : TraceOK G s l) {u : U} (hnx : G.canExile u = false) {j k : ℕ} (hjk : j ≤ k)
    (hat : u ∈ (stateAt G s l j).attacked) :
    (stateAt G s l k).pos u = (stateAt G s l j).pos u := by
  induction hjk with
  | refl => rfl
  | @step m hjm ih =>
    by_cases hml : m < l.length
    · rw [stateAt_succ_getElem G s l hml]
      have hen := traceOK_enabled_getElem G htr hml
      have hatm : u ∈ (stateAt G s l m).attacked := (stateAt_mono G htr hjm).2.1 hat
      rw [pos_stable_step_of_attacked_nonEx G hen hnx hatm, ih]
    · rw [stateAt_ge_length G s l (by omega), ← stateAt_ge_length G s l (k := m) (by omega)]
      exact ih

/-! ### Theorem 1: `committed_stay_bb` (stayers + committed non-exiled swap cycles) is NEVER empty -/

/-- A committed cycle `C` maps bijectively onto `C.image orig`, so every hex of `C` is occupied. -/
theorem cycle_surj_on_orig {C : Finset U} {s : TurnState U E H} (hinv : PosInv G s)
    (hmap : ∀ u ∈ C, ∃ v ∈ C, s.pos u = some (G.orig v)) :
    ∀ v ∈ C, ∃ u ∈ C, s.pos u = some (G.orig v) := by
  classical
  have hhex : ∀ u ∈ C, ∃ h ∈ C.image G.orig, s.pos u = some h := fun u hu => by
    obtain ⟨v, hv, hpos⟩ := hmap u hu
    exact ⟨G.orig v, mem_image_of_mem G.orig hv, hpos⟩
  let g : U → H := fun u => (s.pos u).getD (G.orig u)
  have hg_eq : ∀ u ∈ C, s.pos u = some (g u) := fun u hu => by
    obtain ⟨v, _, hpos⟩ := hmap u hu
    simp [g, hpos]
  have hg_mem : ∀ u ∈ C, g u ∈ C.image G.orig := fun u hu => by
    obtain ⟨v, hv, hpos⟩ := hmap u hu
    simpa [g, hpos] using mem_image_of_mem G.orig hv
  have hg_inj : Set.InjOn g C := by
    intro u hu v hv huv
    have h1 := hg_eq u hu
    have h2 := hg_eq v hv
    rw [huv] at h1
    exact hinv.inj u v _ h1 h2
  have hsub : C.image g ⊆ C.image G.orig := by
    intro h hh
    obtain ⟨u, hu, rfl⟩ := mem_image.1 hh
    exact hg_mem u hu
  have hcard1 : (C.image g).card = C.card := card_image_of_injOn hg_inj
  have hcard2 : (C.image G.orig).card = C.card := card_image_of_injective C G.orig_inj
  have heq : C.image g = C.image G.orig := eq_of_subset_of_card_le hsub (by omega)
  intro v hv
  have hvmem : G.orig v ∈ C.image g := by rw [heq]; exact mem_image_of_mem G.orig hv
  obtain ⟨u, hu, hgu⟩ := mem_image.1 hvmem
  exact ⟨u, hu, by rw [← hgu]; exact hg_eq u hu⟩

/-- **Committed non-exiled swap cycles stay closed on their own hexes at every step.** -/
theorem committedCycle_step {C : Finset U} (hC : G.IsCommittedCycle C)
    {s : TurnState U E H} (hinv : PosInv G s)
    (hmap : ∀ u ∈ C, ∃ v ∈ C, s.pos u = some (G.orig v))
    {a : TurnAct U E H} (ha : turnEnabled G s a) :
    ∀ u ∈ C, ∃ v ∈ C, (turnApply G s a).pos u = some (G.orig v) := by
  cases a with
  | move x h =>
    have hxC : x ∉ C := by
      intro hx
      obtain ⟨v, hv, hdest⟩ := hC.2 x hx
      have hh : h = G.orig v := ha.2.2.2.2.2.2 (G.orig v) hdest
      obtain ⟨w, _, hwpos⟩ := cycle_surj_on_orig G hinv hmap v hv
      exact ha.2.2.2.2.2.1 w (hh ▸ hwpos)
    intro u hu
    have hux : u ≠ x := fun h => hxC (h ▸ hu)
    simpa [turnApply, Function.update_of_ne hux] using hmap u hu
  | cycle S f =>
    intro u hu
    simp only [turnApply]
    by_cases huS : u ∈ S
    · obtain ⟨v, hv, hdest⟩ := hC.2 u hu
      have hfu : f u = G.orig v := (ha.2.1 u huS).2.2.2.2.2 (G.orig v) hdest
      exact ⟨v, hv, by simp [huS, hfu]⟩
    · simpa [huS] using hmap u hu
  | atk x e =>
    exact hmap
  | exile x =>
    have hxC : x ∉ C := by
      intro hx
      have hnx := G.not_canExile_of_mem_cycle hC hx
      simp [ha.1] at hnx
    intro u hu
    have hux : u ≠ x := fun h => hxC (h ▸ hu)
    simpa [turnApply, Function.update_of_ne hux] using hmap u hu

theorem committedCycle_preserved {C : Finset U} (hC : G.IsCommittedCycle C)
    {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l) (k : ℕ) :
    ∀ u ∈ C, ∃ w ∈ C, (stateAt G (turnStart G) l k).pos u = some (G.orig w) := by
  have hmap : ∀ s l k, PosInv G s → TraceOK G s l →
      (∀ u ∈ C, ∃ w ∈ C, s.pos u = some (G.orig w)) →
      ∀ u ∈ C, ∃ w ∈ C, (stateAt G s l k).pos u = some (G.orig w) := by
    intro s l k
    induction l generalizing s k with
    | nil => intro _ _ hm; simpa [stateAt] using hm
    | cons a l ih =>
      intro hinv hok hm
      cases k with
      | zero => simpa [stateAt] using hm
      | succ k =>
        exact ih (turnApply G s a) k (posInv_step G hinv hok.1) hok.2
          (committedCycle_step G hC hinv hm hok.1)
  exact hmap (turnStart G) l k (posInv_start G) htr (fun u hu => ⟨u, hu, rfl⟩)

/-- **Theorem 1 (`committed_stay_bb` soundness)**: at EVERY step `k` of EVERY valid turn trace (normal OR
necromancer-win), every hex `h` in `committedStay G` (committed stayers AND committed non-exiled swap cycles)
is occupied by a non-exilable member of that cycle — hence NEVER empty and NEVER usable by any exilable friend. -/
theorem committedStay_always_occupied {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    (k : ℕ) {h : H} (hh : G.committedStay h) :
    ∃ u, (stateAt G (turnStart G) l k).pos u = some h ∧ G.canExile u = false := by
  obtain ⟨C, hC, v, hvC, rfl⟩ := hh
  have hcur := committedCycle_preserved G hC htr k
  obtain ⟨u, huC, hupos⟩ := cycle_surj_on_orig G (posInv_stateAt G htr k) hcur v hvC
  exact ⟨u, hupos, G.not_canExile_of_mem_cycle hC huC⟩

/-- If `G.dest u = .at_ d` and `u` has moved by step `k`, then `u` is at `d` at step `k`. -/
theorem pos_eq_dest_of_moved {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {d : H} (hd : G.dest u = .at_ d) :
    ∀ k, u ∈ (stateAt G (turnStart G) l k).moved →
      (stateAt G (turnStart G) l k).pos u = some d := by
  have hnx : G.canExile u = false := by simp [Geo.canExile, Minions.canExileUnit, hd]
  intro k
  induction k with
  | zero => simp [stateAt_zero, turnStart]
  | succ m ih =>
    intro hm
    by_cases hml : m < l.length
    · by_cases hmm : u ∈ (stateAt G (turnStart G) l m).moved
      · have hst := pos_stable_of_moved_nonEx G htr hnx (Nat.le_succ m) hmm
        rw [hst, ih hmm]
      · rw [stateAt_succ_getElem G _ l hml] at hm ⊢
        have hen := traceOK_enabled_getElem G htr hml
        cases ha : l[m] with
        | move x h =>
          rw [ha] at hen hm
          simp only [turnApply, mem_insert] at hm
          rcases hm with rfl | hmem
          · have hhd : h = d := hen.2.2.2.2.2.2 d hd
            simp [turnApply, hhd]
          · exact absurd hmem hmm
        | cycle S f =>
          rw [ha] at hen hm
          simp only [turnApply, mem_union] at hm
          have huS : u ∈ S := hm.resolve_left hmm
          have hfd : f u = d := (hen.2.1 u huS).2.2.2.2.2 d hd
          simp [turnApply, huS, hfd]
        | atk x e =>
          rw [ha] at hm
          simp [turnApply] at hm
          exact absurd hm hmm
        | exile x =>
          rw [ha] at hm
          simp [turnApply] at hm
          exact absurd hm hmm
    · rw [stateAt_ge_length G _ l (by omega)] at hm ⊢
      rw [← stateAt_ge_length G _ l (k := m) (by omega)] at hm ⊢
      exact ih hm

/-- **Committed-stay occupant characterization (`legal.rs:891-892` for `win_only = true`)**:
if `h ∈ committedStay G` (either a committed stayer OR a `k ≥ 2` committed swap cycle) and friend `u`
occupies `h` at step `k` of a valid trace, then `G.dest u = .at_ h ∨ h = G.orig u`. -/
theorem committedStay_occupant_dest_or_orig {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l) (k : ℕ) {h : H} (hh : G.committedStay h)
    {u : U} (hpos : (stateAt G (turnStart G) l k).pos u = some h) :
    G.dest u = .at_ h ∨ h = G.orig u := by
  obtain ⟨C, hC, v, hvC, rfl⟩ := hh
  have hcur := committedCycle_preserved G hC htr k
  obtain ⟨w, hwC, hwpos⟩ := cycle_surj_on_orig G (posInv_stateAt G htr k) hcur v hvC
  have huw : u = w := (posInv_stateAt G htr k).inj u w _ hpos hwpos
  subst huw
  by_cases hum : u ∈ (stateAt G (turnStart G) l k).moved
  · obtain ⟨x, _, hdest⟩ := hC.2 u hwC
    have hpos' := pos_eq_dest_of_moved G htr hdest k hum
    rw [hpos] at hpos'
    have hEq := Option.some.inj hpos'
    rw [← hEq] at hdest
    exact Or.inl hdest
  · exact Or.inr ((posInv_stateAt G htr k).unmoved_orig u _ hum hpos)

/-- A committed stayer `G.dest v = .at_ (G.orig v)` stays at `G.orig v` at EVERY step of every valid trace. -/
theorem committed_stayer_always_at_orig {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l) {v : U} (hd : G.dest v = .at_ (G.orig v)) (k : ℕ) :
    (stateAt G (turnStart G) l k).pos v = some (G.orig v) := by
  have hC : G.IsCommittedCycle {v} :=
    ⟨singleton_nonempty v, fun x hx => ⟨v, mem_singleton_self v, by rw [mem_singleton.1 hx]; exact hd⟩⟩
  obtain ⟨w, hw, hpos⟩ := committedCycle_preserved G hC htr k v (mem_singleton_self v)
  rw [mem_singleton.1 hw] at hpos
  exact hpos

theorem committedStay_never_exilable_occupied {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l) (k : ℕ) {h : H} (hh : G.committedStay h)
    {w : U} (hw : G.canExile w = true) :
    (stateAt G (turnStart G) l k).pos w ≠ some h := by
  intro hpos
  obtain ⟨u, hupos, hnx⟩ := committedStay_always_occupied G htr k hh
  have heq : w = u := (posInv_stateAt G htr k).inj w u h hpos hupos
  subst heq
  simp [hw] at hnx

/-! ### Theorem 2: `stay_h` exclusivity (staying non-exilable attacker occupies origin throughout turn) -/

/-- **Theorem 2 (`stay_h` soundness)**: if a non-exilable friend `u` attacks from its origin `G.orig u` at
step `t`, then `u` occupies `G.orig u` at EVERY step `k` of the entire turn. -/
theorem stay_nonexilable_never_vacates {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} (hnx : G.canExile u = false) {t : ℕ} (ht : t < l.length) {e : E}
    (hatk : l[t] = .atk u e) (horig : (stateAt G (turnStart G) l t).pos u = some (G.orig u)) :
    ∀ k : ℕ, (stateAt G (turnStart G) l k).pos u = some (G.orig u) := by
  have hinv_t := posInv_stateAt G htr t
  have hnm_t : u ∉ (stateAt G (turnStart G) l t).moved := fun hm =>
    hinv_t.moved_ne_orig u (G.orig u) hm horig rfl
  have hat_t1 : u ∈ (stateAt G (turnStart G) l (t + 1)).attacked := by
    rw [stateAt_succ_getElem G _ l ht, hatk]
    simp [turnApply]
  have hpos_t1 : (stateAt G (turnStart G) l (t + 1)).pos u = some (G.orig u) := by
    rw [stateAt_succ_getElem G _ l ht, hatk]
    simpa [turnApply] using horig
  intro k
  by_cases hkt : k ≤ t
  · have hnm_k : u ∉ (stateAt G (turnStart G) l k).moved := fun hm =>
      hnm_t ((stateAt_mono G htr hkt).1 hm)
    have hsome := (posInv_stateAt G htr k).nonEx_some u hnx
    cases hp : (stateAt G (turnStart G) l k).pos u with
    | none => simp [hp] at hsome
    | some h =>
      have hh : h = G.orig u := (posInv_stateAt G htr k).unmoved_orig u h hnm_k hp
      rw [hh]
  · have ht1k : t + 1 ≤ k := by omega
    rw [pos_stable_of_attacked_nonEx G htr hnx ht1k hat_t1, hpos_t1]

/-- Corollary (`stay_h` exclusivity): NO other unit `v ≠ u` (exilable OR non-exilable!) can EVER occupy or
attack from `G.orig u` at any step of the turn! -/
theorem stay_h_exclusive {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} (hnx : G.canExile u = false) {t : ℕ} (ht : t < l.length) {e : E}
    (hatk : l[t] = .atk u e) (horig : (stateAt G (turnStart G) l t).pos u = some (G.orig u))
    {v : U} (hne : v ≠ u) (k : ℕ) :
    (stateAt G (turnStart G) l k).pos v ≠ some (G.orig u) := by
  intro hv
  have hu := stay_nonexilable_never_vacates G htr hnx ht hatk horig k
  exact hne ((posInv_stateAt G htr k).inj v u (G.orig u) hv hu)

/-! ### Theorem 3: Relay hard ordering edge (`move(r) < atk(r) < exile(r) < move(p)`) -/

/-- If a moved unit `r` is at `h` at step `j` and no longer at `h` at step `k ≥ j`, it must have exiled at
some step `t_er` with `j ≤ t_er < k`. -/
theorem exists_exile_between {s : TurnState U E H} {l : List (TurnAct U E H)}
    (htr : TraceOK G s l) {r : U} {h : H} {j k : ℕ} (hjk : j ≤ k)
    (hm : r ∈ (stateAt G s l j).moved) (hpos : (stateAt G s l j).pos r = some h)
    (hgone : (stateAt G s l k).pos r ≠ some h) :
    ∃ t_er, ∃ htl : t_er < l.length, j ≤ t_er ∧ t_er < k ∧ l[t_er]'htl = .exile r := by
  induction hjk with
  | refl => exact absurd hpos hgone
  | @step m hjm ih =>
    by_cases hmpos : (stateAt G s l m).pos r = some h
    · by_cases hml : m < l.length
      · by_cases hex : l[m] = .exile r
        · exact ⟨m, hml, hjm, Nat.lt_succ_self m, hex⟩
        · exfalso
          apply hgone
          rw [stateAt_succ_getElem G s l hml]
          have hen := traceOK_enabled_getElem G htr hml
          have hmm : r ∈ (stateAt G s l m).moved := (stateAt_mono G htr hjm).1 hm
          rw [pos_stable_step_of_moved G hen hmm hex, hmpos]
      · exfalso
        apply hgone
        rw [stateAt_ge_length G s l (by omega), ← stateAt_ge_length G s l (k := m) (by omega)]
        exact hmpos
    · obtain ⟨t_er, htl, hjt, htm, hact⟩ := ih hmpos
      exact ⟨t_er, htl, hjt, Nat.lt_succ_of_lt htm, hact⟩

/-- **Theorem 3 (Relay hard ordering edge `ordered`)**:
If an exilable relay `r` moves onto `h ≠ G.orig r` at step `t_mr`, attacks from `h` at step `t_ar`, and a
non-exilable mover `p ≠ r` moves onto `h` at step `t_mp` (via `Move` or `Cycle`), then `r` MUST exile at
some step `t_er` with **`t_mr < t_ar < t_er < t_mp`** — in particular **`t_mr < t_mp`**! -/
theorem relay_hard_order {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {r p : U} {h : H} {e : E} (hpr : p ≠ r) (hnx_p : G.canExile p = false) (hhorig : h ≠ G.orig r)
    {t_mr t_ar t_mp : ℕ} (ht_ar : t_ar < l.length) (ht_mp : t_mp < l.length)
    (hr_not_moved : r ∉ (stateAt G (turnStart G) l t_mr).moved)
    (hr_moved : r ∈ (stateAt G (turnStart G) l (t_mr + 1)).moved)
    (hr_pos : (stateAt G (turnStart G) l (t_mr + 1)).pos r = some h)
    (hr_atk : l[t_ar] = .atk r e)
    (hr_atk_pos : (stateAt G (turnStart G) l t_ar).pos r = some h)
    (hp_not_moved : p ∉ (stateAt G (turnStart G) l t_mp).moved)
    (hp_moved : p ∈ (stateAt G (turnStart G) l (t_mp + 1)).moved)
    (hp_pos : (stateAt G (turnStart G) l (t_mp + 1)).pos p = some h) :
    ∃ t_er, ∃ htl : t_er < l.length, l[t_er]'htl = .exile r ∧ t_mr < t_ar ∧ t_ar < t_er ∧ t_er < t_mp := by
  -- 1. `t_mr < t_ar`: before `t_mr + 1`, `r` has not moved so cannot be at `h ≠ orig r`.
  have h_mr_lt_ar : t_mr < t_ar := by
    by_contra hle
    push Not at hle
    have hnm : r ∉ (stateAt G (turnStart G) l t_ar).moved := fun hm =>
      hr_not_moved ((stateAt_mono G htr hle).1 hm)
    exact hhorig ((posInv_stateAt G htr t_ar).unmoved_orig r h hnm hr_atk_pos)
  -- 2. `t_mr < t_mp`: once `p` moves to `h` at `t_mp + 1`, `p` stays at `h` forever.
  have h_mr_lt_mp : t_mr < t_mp := by
    by_contra hle
    push Not at hle
    have hle' : t_mp + 1 ≤ t_mr + 1 := by omega
    have hp_at := pos_stable_of_moved_nonEx G htr hnx_p hle' hp_moved
    rw [hp_pos] at hp_at
    exact hpr ((posInv_stateAt G htr (t_mr + 1)).inj p r h hp_at hr_pos)
  -- 3. `r` is no longer at `h` at `t_mp + 1` (because `p ≠ r` is at `h`).
  have hr_gone : (stateAt G (turnStart G) l (t_mp + 1)).pos r ≠ some h := fun hrp =>
    hpr ((posInv_stateAt G htr (t_mp + 1)).inj p r h hp_pos hrp)
  -- 4. Hence `r` must exile at some `t_er` with `t_mr + 1 ≤ t_er < t_mp + 1`.
  obtain ⟨t_er, ht_er_len, h_mr1_le_er, h_er_lt_mp1, h_ex_act⟩ :=
    exists_exile_between G htr (by omega : t_mr + 1 ≤ t_mp + 1) hr_moved hr_pos hr_gone
  -- 5. `t_er < t_mp`: at `t_mp`, `p` transitions from `∉ moved` to `∈ moved`, so `l[t_mp] ≠ .exile r`.
  have h_er_ne_mp : t_er ≠ t_mp := by
    rintro rfl
    rw [stateAt_succ_getElem G _ l ht_mp, h_ex_act] at hp_moved
    exact hp_not_moved (by simpa [turnApply] using hp_moved)
  have h_er_lt_mp : t_er < t_mp := by omega
  -- 6. `t_ar < t_er`: for all `k ≥ t_er + 1`, `pos r = none`, and `l[t_ar] = .atk r e ≠ .exile r`.
  have hr_none_after : (stateAt G (turnStart G) l (t_er + 1)).pos r = none := by
    rw [stateAt_succ_getElem G _ l ht_er_len, h_ex_act]
    simp [turnApply]
  have h_ar_lt_er : t_ar < t_er := by
    by_contra hle
    push Not at hle
    rcases Nat.eq_or_lt_of_le hle with rfl | hlt
    · rw [hr_atk] at h_ex_act
      cases h_ex_act
    · have := (stateAt_mono G htr (by omega : t_er + 1 ≤ t_ar)).2.2.2 r hr_none_after
      rw [hr_atk_pos] at this
      simp at this
  exact ⟨t_er, ht_er_len, h_ex_act, h_mr_lt_ar, h_ar_lt_er, h_er_lt_mp⟩

/-! ## Section 2: Operational-trace bridge (`run_of_trace`), `layers_in`, `occ_view_in`, `deficiency_in`, `implied` -/

/-- What friend `u` contributes to enemy `e` under the attack map `atk`. -/
def dealt (atk : U → Option (H × E)) (u : U) (e : E) : ℕ :=
  match atk u with
  | some (h, e') => if e' = e then G.dmg u h e else 0
  | none => 0

/-- Concrete operational feasibility: there exists a legal turn trace (`TraceOK ∧ TurnValid`) from `turnStart G`. -/
def TraceFeasible (winOnly : Bool := false) : Prop :=
  ∃ l : List (TurnAct U E H),
    TraceOK G (turnStart G) l ∧ TurnValid G winOnly (stateAt G (turnStart G) l l.length)

/-- What every legal turn (normal `winOnly = false` OR necromancer-win `winOnly = true`, with or without
`allowExile`) contains. Constructed directly from ANY operational trace `TraceOK ∧ TurnValid` by
`run_of_trace` below. -/
structure Run (winOnly : Bool) where
  R : Finset E
  rank : E → ℕ
  atk : U → Option (H × E)
  /-- Non-exilable attackers stand on distinct hexes. -/
  nonEx_hex_inj : ∀ u v h e e', G.canExile u = false → G.canExile v = false →
    atk u = some (h, e) → atk v = some (h, e') → u = v
  /-- `stay_h` exclusivity: a non-exilable attacker at its origin cannot share that hex with ANY other attacker. -/
  stay_h_excl : ∀ u v e e', G.canExile u = false →
    atk u = some (G.orig u, e) → atk v = some (G.orig u, e') → v = u
  /-- No exilable attacker can use a hex in `committedStay G`. -/
  ex_not_committedStay : ∀ u h e, G.canExile u = true → atk u = some (h, e) → ¬ G.committedStay h
  /-- Every attack is legal under `attacksFrom` and `opens` once earlier-removed enemies are gone. -/
  atk_ok : ∀ u h e, atk u = some (h, e) →
    e ∈ R ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h (R.filter fun x => rank x < rank e) = true
  /-- Tightened `atk_dest` matching `legal.rs:891-892`:
  on normal turns, no non-exilable attacker uses another friend's committed hex; on `winOnly = true`,
  no non-exilable attacker uses a `committedStay` hex (including `k ≥ 2` swap cycles) unless
  `dest u = .at_ h` or `h = orig u`. -/
  atk_dest : ∀ u h e, G.canExile u = false → atk u = some (h, e) →
    if winOnly = true then G.committedStay h → G.dest u = .at_ h ∨ h = G.orig u
    else ∀ v, G.dest v = .at_ h → v = u
  /-- `fin_of` exclusion matching `legal.rs:588-592, 690` (used by `occBestNonEx`). -/
  atk_fin_ok : ∀ u h e, G.canExile u = false → atk u = some (h, e) →
    ∀ v, G.dest v = .at_ h → (winOnly = false ∨ h = G.orig v) → v = u
  /-- Every removed enemy receives at least `need e`. -/
  dmg_ok : ∀ e ∈ R, G.need e ≤ ∑ u, dealt G atk u e
  /-- No enemy committed to stay is removed. -/
  stay_ok : ∀ e ∈ R, G.stay e = false
  /-- Normal turns remove every committed target; necromancer-win turns remove an enemy necromancer. -/
  goal_ok : if winOnly = true then ∃ n ∈ R, G.enemyNecro n = true else ∀ e, G.remove e = true → e ∈ R
  /-- On normal turns, committed destinations open and committed exiles are allowed. -/
  dest_ok : winOnly = false → ∀ u h, G.dest u = .at_ h → G.opens u h R = true
  exile_commit_ok : winOnly = false → ∀ u, G.dest u = .exiled → G.canExile u = true
  /-- Final hexes of non-exilable friends (used by `homes_ok` on normal turns). -/
  fin : U → H
  fin_inj : winOnly = false → ∀ u v, G.canExile u = false → G.canExile v = false → fin u = fin v → u = v
  fin_opens : winOnly = false → ∀ u, G.canExile u = false → G.opens u (fin u) R = true
  fin_atk : winOnly = false → ∀ u h e, G.canExile u = false → atk u = some (h, e) → fin u = h
  fin_dest : winOnly = false → ∀ u h, G.dest u = .at_ h → fin u = h
  /-- Friends that vacated their origin hex during the turn, with their concrete leave timestamps. -/
  left : Finset U
  moveTime : U → ℕ
  left_ok : ∀ u ∈ left,
    (G.dest u = .open_ ∨ G.dest u = .exiled) ∨
    ∃ S : Finset U, u ∈ S ∧ ∀ x ∈ S, ∃ cx, G.dest x = .at_ cx ∧ cx ≠ G.orig x ∧
      G.opens x cx (R.filter fun e => rank e < moveTime u) = true ∧
      ∀ w, G.orig w = cx → w ∈ S ∨ G.dest w = .open_ ∨ G.dest w = .exiled ∨ (w ∈ left ∧ moveTime w < moveTime u)
  comm_left : winOnly = false → ∀ u c, G.dest u = .at_ c → c ≠ G.orig u → u ∈ left
  atk_move_ok : ∀ f h e, atk f = some (h, e) → h ≠ G.orig f →
    f ∈ left ∧ moveTime f < rank e ∧ G.opens f h (R.filter fun x => rank x < moveTime f) = true ∧
    ∀ w, G.orig w = h → w ∈ left ∧ moveTime w ≤ moveTime f
  comm_move_ok : winOnly = false → ∀ f c, G.dest f = .at_ c → c ≠ G.orig f →
    G.opens f c (R.filter fun x => rank x < moveTime f) = true
  relay_order : ∀ p r h e, p ≠ r → G.canExile p = false → G.canExile r = true →
    atk r = some (h, e) → h ≠ G.orig r →
    ((∃ e', atk p = some (h, e') ∧ h ≠ G.orig p) ∨
     (winOnly = false ∧ G.dest p = .at_ h ∧ h ≠ G.orig p)) →
    moveTime r < moveTime p
  soft_order : ∀ f g h, f ≠ g → h = G.orig g →
    ((∃ e, atk f = some (h, e) ∧ h ≠ G.orig f) ∨
     (winOnly = false ∧ G.dest f = .at_ h ∧ h ≠ G.orig f)) →
    ((∃ h' e', atk g = some (h', e') ∧ h' ≠ G.orig g) ∨
     (winOnly = false ∧ ∃ c', G.dest g = .at_ c' ∧ c' ≠ G.orig g)) →
    moveTime g ≤ moveTime f

/-- The node has a legal completion (in the relaxed sense, normal or necromancer-win). -/
def Feasible (winOnly : Bool := false) : Prop := Nonempty (Run G winOnly)

/-! ### Operational-trace bridge (`run_of_trace` : `TraceOK ∧ TurnValid → Run`) -/

section TraceBridge

/-- A monotone predicate `P : ℕ → Prop` that is false at `0` and true at `n` has a unique transition step `t < n`. -/
private theorem exists_unique_transition {P : ℕ → Prop} {n : ℕ}
    (hmono : ∀ j k, j ≤ k → P j → P k) (h0 : ¬ P 0) (hn : P n) :
    ∃ t, t < n ∧ ¬ P t ∧ P (t + 1) ∧ ∀ k, P k ↔ t < k := by
  have hex : ∀ m, P m → ∃ t < m, ¬ P t ∧ P (t + 1) := by
    intro m
    induction m with
    | zero => intro h; exact absurd h h0
    | succ m ih =>
      intro hm1
      by_cases hm : P m
      · obtain ⟨t, ht, hnt, ht1⟩ := ih hm
        exact ⟨t, Nat.lt_succ_of_lt ht, hnt, ht1⟩
      · exact ⟨m, Nat.lt_succ_self m, hm, hm1⟩
  obtain ⟨t, ht, hnt, ht1⟩ := hex n hn
  refine ⟨t, ht, hnt, ht1, fun k => ⟨fun hk => ?_, fun htk => hmono (t + 1) k htk ht1⟩⟩
  by_contra hle
  exact hnt (hmono k t (by omega) hk)

private theorem pos_eq_of_moved_some {s : TurnState U E H} {l : List (TurnAct U E H)}
    (htr : TraceOK G s l) {u : U} {h h' : H} {j k : ℕ} (hjk : j ≤ k)
    (hm : u ∈ (stateAt G s l j).moved)
    (hj : (stateAt G s l j).pos u = some h)
    (hk : (stateAt G s l k).pos u = some h') : h' = h := by
  by_contra hne
  have hgone : (stateAt G s l k).pos u ≠ some h := by rw [hk]; simp [hne]
  obtain ⟨t_er, htl, _, htk, hex⟩ := exists_exile_between G htr hjk hm hj hgone
  have hnone : (stateAt G s l (t_er + 1)).pos u = none := by
    rw [stateAt_succ_getElem G s l htl, hex]; simp [turnApply]
  have hnone_k := (stateAt_mono G htr (by omega : t_er + 1 ≤ k)).2.2.2 u hnone
  rw [hk] at hnone_k
  cases hnone_k

private theorem vacated_mono {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {j k : ℕ} (hjk : j ≤ k)
    (hv : (stateAt G (turnStart G) l j).pos u ≠ some (G.orig u)) :
    (stateAt G (turnStart G) l k).pos u ≠ some (G.orig u) := by
  cases hp : (stateAt G (turnStart G) l j).pos u with
  | none =>
    rw [(stateAt_mono G htr hjk).2.2.2 u hp]
    simp
  | some h =>
    have hne : h ≠ G.orig u := fun heq => hv (by rw [hp, heq])
    have hum : u ∈ (stateAt G (turnStart G) l j).moved := by
      by_contra hnm
      exact hne ((posInv_stateAt G htr j).unmoved_orig u h hnm hp)
    have hum_k : u ∈ (stateAt G (turnStart G) l k).moved := (stateAt_mono G htr hjk).1 hum
    intro hpk
    exact (posInv_stateAt G htr k).moved_ne_orig u (G.orig u) hum_k hpk rfl

private theorem dead_props {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l) :
    ∀ k, ∀ e ∈ (stateAt G (turnStart G) l k).dead,
      G.need e ≤ (stateAt G (turnStart G) l k).acc e ∧ G.stay e = false := by
  intro k
  induction k with
  | zero => simp [stateAt_zero, turnStart]
  | succ m ih =>
    intro e he
    by_cases hml : m < l.length
    · have hen := traceOK_enabled_getElem G htr hml
      rw [stateAt_succ_getElem G _ l hml] at he ⊢
      cases ha : l[m] with
      | move _ _ =>
        rw [ha] at he
        simp only [turnApply] at he ⊢
        exact ih e he
      | cycle _ _ =>
        rw [ha] at he
        simp only [turnApply] at he ⊢
        exact ih e he
      | exile _ =>
        rw [ha] at he
        simp only [turnApply] at he ⊢
        exact ih e he
      | atk u e' =>
        rw [ha] at hen he
        simp only [turnApply] at he ⊢
        by_cases hee : e = e'
        · subst hee
          simp only [Function.update_self]
          split_ifs at he with hneed
          · rcases mem_insert.1 he with _ | hmem
            · exact ⟨hneed, hen.choose_spec.2.2.1⟩
            · exact ⟨(ih e hmem).1.trans (Nat.le_add_right _ _), (ih e hmem).2⟩
          · exact ⟨(ih e he).1.trans (Nat.le_add_right _ _), (ih e he).2⟩
        · simp only [Function.update_of_ne hee]
          split_ifs at he with hneed
          · rcases mem_insert.1 he with hEq | hmem
            · exact absurd hEq hee
            · exact ih e hmem
          · exact ih e he
    · rw [stateAt_ge_length G _ l (by omega)] at he ⊢
      rw [← stateAt_ge_length G _ l (k := m) (by omega)] at he ⊢
      exact ih e he

private theorem atk_unique_step {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {e₁ e₂ : E} {t₁ t₂ : ℕ} (ht₁ : t₁ < l.length) (ht₂ : t₂ < l.length)
    (h1 : l[t₁] = .atk u e₁) (h2 : l[t₂] = .atk u e₂) : t₁ = t₂ ∧ e₁ = e₂ := by
  have hlt : ∀ {a b : ℕ} {ea eb : E} (ha : a < l.length) (hb : b < l.length),
      l[a] = .atk u ea → l[b] = .atk u eb → a < b → False := by
    intro a b ea eb ha hb hma hmb hab
    have hu_in : u ∈ (stateAt G (turnStart G) l (a + 1)).attacked := by
      rw [stateAt_succ_getElem G _ l ha, hma]; simp [turnApply]
    have hu_b : u ∈ (stateAt G (turnStart G) l b).attacked :=
      (stateAt_mono G htr (by omega : a + 1 ≤ b)).2.1 hu_in
    have hen := traceOK_enabled_getElem G htr hb
    rw [hmb] at hen
    exact hen.choose_spec.2.1 hu_b
  have hteq : t₁ = t₂ := by
    rcases Nat.lt_trichotomy t₁ t₂ with h | h | h
    · exact False.elim (hlt ht₁ ht₂ h1 h2 h)
    · exact h
    · exact False.elim (hlt ht₂ ht₁ h2 h1 h)
  subst hteq
  rw [h1] at h2
  cases h2
  exact ⟨rfl, rfl⟩

/-- The attack map extracted from a concrete trace `l` (retaining attacks against removed enemies). -/
noncomputable def traceAtk (l : List (TurnAct U E H)) (u : U) : Option (H × E) :=
  open Classical in
  if h : ∃ t, ∃ ht : t < l.length, ∃ e ∈ (stateAt G (turnStart G) l l.length).dead,
      l[t]'ht = .atk u e then
    let t := Classical.choose h
    let e := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
    match (stateAt G (turnStart G) l t).pos u with
    | some hx => some (hx, e)
    | none => none
  else none

private theorem traceAtk_eq_some_iff {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {h : H} {e : E} :
    traceAtk G l u = some (h, e) ↔
      e ∈ (stateAt G (turnStart G) l l.length).dead ∧
      ∃ t, ∃ ht : t < l.length, l[t]'ht = .atk u e ∧ (stateAt G (turnStart G) l t).pos u = some h := by
  classical
  unfold traceAtk
  constructor
  · intro heq
    split_ifs at heq with hex
    · set t := Classical.choose hex
      have hspec1 := Classical.choose_spec hex
      set ht : t < l.length := Classical.choose hspec1
      have hspec2 := Classical.choose_spec hspec1
      set e' := Classical.choose hspec2
      obtain ⟨he'_dead, hatk⟩ := Classical.choose_spec hspec2
      cases hp : (stateAt G (turnStart G) l t).pos u with
      | none => simp [t, hp] at heq
      | some hx =>
        simp only [t, e', hp, Option.some.injEq, Prod.mk.injEq] at heq
        obtain ⟨rfl, rfl⟩ := heq
        exact ⟨he'_dead, t, ht, hatk, hp⟩
  · rintro ⟨he_dead, t, ht, hatk, hpos⟩
    have hex : ∃ t, ∃ ht : t < l.length, ∃ e ∈ (stateAt G (turnStart G) l l.length).dead,
        l[t]'ht = .atk u e := ⟨t, ht, e, he_dead, hatk⟩
    simp only [hex, ↓reduceDIte]
    set t' := Classical.choose hex
    have hspec1 := Classical.choose_spec hex
    set ht' : t' < l.length := Classical.choose hspec1
    have hspec2 := Classical.choose_spec hspec1
    set e' := Classical.choose hspec2
    obtain ⟨_, hatk'⟩ := Classical.choose_spec hspec2
    obtain ⟨hteq, heeq⟩ := atk_unique_step G htr ht' ht hatk' hatk
    have hpos' : (stateAt G (turnStart G) l t').pos u = some h := by rw [hteq]; exact hpos
    simp [t', e', hpos', heeq]

private theorem acc_eq_sum_dealt {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {e : E} (he : e ∈ (stateAt G (turnStart G) l l.length).dead) :
    ∀ k ≤ l.length, (stateAt G (turnStart G) l k).acc e =
      ∑ u ∈ (stateAt G (turnStart G) l k).attacked, dealt G (traceAtk G l) u e := by
  intro k
  induction k with
  | zero => intro _; simp [stateAt_zero, turnStart]
  | succ m ih =>
    intro hm1
    have hml : m < l.length := by omega
    have hen := traceOK_enabled_getElem G htr hml
    rw [stateAt_succ_getElem G _ l hml]
    cases ha : l[m] with
    | move _ _ => simpa [turnApply] using ih (by omega)
    | cycle _ _ => simpa [turnApply] using ih (by omega)
    | exile _ => simpa [turnApply] using ih (by omega)
    | atk u e' =>
      rw [ha] at hen
      obtain ⟨hu_h, hu_pos, hu_na, _, _, _⟩ := hen
      simp only [turnApply, sum_insert hu_na]
      rw [← ih (by omega)]
      by_cases hee : e = e'
      · subst hee
        have hta : traceAtk G l u = some (hu_h, e) :=
          (traceAtk_eq_some_iff G htr).2 ⟨he, m, hml, ha, hu_pos⟩
        simp [Function.update_self, hu_pos, dealt, hta, Nat.add_comm]
      · have hdealt0 : dealt G (traceAtk G l) u e = 0 := by
          unfold dealt
          cases hta : traceAtk G l u with
          | none => rfl
          | some p =>
            obtain ⟨hx, ex⟩ := p
            obtain ⟨_, t', ht', hatk', _⟩ := (traceAtk_eq_some_iff G htr).1 hta
            obtain ⟨_, hex⟩ := atk_unique_step G htr ht' hml hatk' ha
            subst hex
            simp [Ne.symm hee]
        simp [Function.update_of_ne hee, hdealt0]

private theorem attacked_of_traceAtk {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {h : H} {e : E} (ha : traceAtk G l u = some (h, e)) :
    u ∈ (stateAt G (turnStart G) l l.length).attacked := by
  obtain ⟨_, t, ht, hatk, _⟩ := (traceAtk_eq_some_iff G htr).1 ha
  have hu1 : u ∈ (stateAt G (turnStart G) l (t + 1)).attacked := by
    rw [stateAt_succ_getElem G _ l ht, hatk]; simp [turnApply]
  exact (stateAt_mono G htr (by omega : t + 1 ≤ l.length)).2.1 hu1

/-- Concrete death timestamp of enemy `e` along trace `l`. -/
noncomputable def deadTime (l : List (TurnAct U E H)) (e : E) : ℕ :=
  open Classical in
  if h : ∃ t, t < l.length ∧ e ∉ (stateAt G (turnStart G) l t).dead ∧
      e ∈ (stateAt G (turnStart G) l (t + 1)).dead then
    Classical.choose h
  else 0

private theorem deadTime_spec {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {e : E} (he : e ∈ (stateAt G (turnStart G) l l.length).dead) :
    deadTime G l e < l.length ∧
    e ∉ (stateAt G (turnStart G) l (deadTime G l e)).dead ∧
    e ∈ (stateAt G (turnStart G) l (deadTime G l e + 1)).dead ∧
    ∀ k, e ∈ (stateAt G (turnStart G) l k).dead ↔ deadTime G l e < k := by
  classical
  have htr_ex := exists_unique_transition
    (P := fun k => e ∈ (stateAt G (turnStart G) l k).dead)
    (fun j k hjk hj => (stateAt_mono G htr hjk).2.2.1 hj)
    (by simp [stateAt_zero, turnStart]) he
  obtain ⟨t, ht, hnt, ht1, hiff⟩ := htr_ex
  have hex : ∃ t, t < l.length ∧ e ∉ (stateAt G (turnStart G) l t).dead ∧
      e ∈ (stateAt G (turnStart G) l (t + 1)).dead := ⟨t, ht, hnt, ht1⟩
  have hdt : deadTime G l e = Classical.choose hex := by unfold deadTime; simp [hex]
  obtain ⟨h1, h2, h3⟩ := Classical.choose_spec hex
  have hteq : Classical.choose hex = t := by
    have hlt1 : t < Classical.choose hex + 1 := (hiff _).1 h3
    have hnot : ¬ (t < Classical.choose hex) := fun h => h2 ((hiff _).2 h)
    omega
  rw [hdt, hteq]
  exact ⟨ht, hnt, ht1, hiff⟩

/-- Concrete origin-vacation timestamp of friend `u` along trace `l`. -/
noncomputable def leaveTime (l : List (TurnAct U E H)) (u : U) : ℕ :=
  open Classical in
  if h : ∃ t, t < l.length ∧ (stateAt G (turnStart G) l t).pos u = some (G.orig u) ∧
      (stateAt G (turnStart G) l (t + 1)).pos u ≠ some (G.orig u) then
    Classical.choose h
  else 0

private theorem leaveTime_spec {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} (hu : (stateAt G (turnStart G) l l.length).pos u ≠ some (G.orig u)) :
    leaveTime G l u < l.length ∧
    (stateAt G (turnStart G) l (leaveTime G l u)).pos u = some (G.orig u) ∧
    (stateAt G (turnStart G) l (leaveTime G l u + 1)).pos u ≠ some (G.orig u) ∧
    ∀ k, (stateAt G (turnStart G) l k).pos u ≠ some (G.orig u) ↔ leaveTime G l u < k := by
  classical
  have htr_ex := exists_unique_transition
    (P := fun k => (stateAt G (turnStart G) l k).pos u ≠ some (G.orig u))
    (fun j k hjk hj => vacated_mono G htr hjk hj)
    (by simp [stateAt_zero, turnStart]) hu
  obtain ⟨t, ht, hnt, ht1, hiff⟩ := htr_ex
  have hnt' : (stateAt G (turnStart G) l t).pos u = some (G.orig u) := by
    by_contra h; exact hnt h
  have hex : ∃ t, t < l.length ∧ (stateAt G (turnStart G) l t).pos u = some (G.orig u) ∧
      (stateAt G (turnStart G) l (t + 1)).pos u ≠ some (G.orig u) := ⟨t, ht, hnt', ht1⟩
  have hlt_eq : leaveTime G l u = Classical.choose hex := by unfold leaveTime; simp [hex]
  obtain ⟨h1, h2, h3⟩ := Classical.choose_spec hex
  have hteq : Classical.choose hex = t := by
    have hlt1 : t < Classical.choose hex + 1 := (hiff _).1 h3
    have hnot : ¬ (t < Classical.choose hex) := fun h => ((hiff _).2 h) h2
    omega
  rw [hlt_eq, hteq]
  exact ⟨ht, hnt', ht1, hiff⟩

/-- If `u` is at `h ≠ orig u` at step `k`, then `u` moved to `h` at step `t = leaveTime G l u < k`,
with `u ∉ moved(t)`, `u ∈ moved(t+1)`, `pos(t+1) u = some h`, and `G.opens u h (dead(t)) = true`. -/
private theorem move_at_leaveTime {l : List (TurnAct U E H)} (htr : TraceOK G (turnStart G) l)
    {u : U} {h : H} {k : ℕ} (hpos : (stateAt G (turnStart G) l k).pos u = some h)
    (hne : h ≠ G.orig u) :
    let t := leaveTime G l u
    (stateAt G (turnStart G) l l.length).pos u ≠ some (G.orig u) ∧
    t < k ∧ t < l.length ∧
    u ∉ (stateAt G (turnStart G) l t).moved ∧
    u ∈ (stateAt G (turnStart G) l (t + 1)).moved ∧
    (stateAt G (turnStart G) l (t + 1)).pos u = some h ∧
    G.opens u h (stateAt G (turnStart G) l t).dead = true := by
  have hvac_k : (stateAt G (turnStart G) l k).pos u ≠ some (G.orig u) := by rw [hpos]; simp [hne]
  have hvac_end : (stateAt G (turnStart G) l l.length).pos u ≠ some (G.orig u) := by
    by_cases hkl : k ≤ l.length
    · exact vacated_mono G htr hkl hvac_k
    · rw [← stateAt_ge_length G _ l (by omega : l.length ≤ k)]; exact hvac_k
  obtain ⟨ht_len, hpos_t, hvac_t1, hiff⟩ := leaveTime_spec G htr hvac_end
  set t := leaveTime G l u
  have htk : t < k := (hiff k).1 hvac_k
  have hnm_t : u ∉ (stateAt G (turnStart G) l t).moved := fun hm =>
    (posInv_stateAt G htr t).moved_ne_orig u (G.orig u) hm hpos_t rfl
  have hen := traceOK_enabled_getElem G htr ht_len
  have hsucc := stateAt_succ_getElem G (turnStart G) l ht_len
  cases ha : l[t] with
  | move x hx =>
    rw [ha] at hen hsucc
    have hxu : x = u := by
      by_contra hne_xu
      apply hvac_t1
      rw [hsucc]; simp [turnApply, Function.update_of_ne (Ne.symm hne_xu), hpos_t]
    subst x
    have hm_t1 : u ∈ (stateAt G (turnStart G) l (t + 1)).moved := by rw [hsucc]; simp [turnApply]
    have hp_t1 : (stateAt G (turnStart G) l (t + 1)).pos u = some hx := by rw [hsucc]; simp [turnApply]
    have hhx : h = hx := pos_eq_of_moved_some G htr (by omega : t + 1 ≤ k) hm_t1 hp_t1 hpos
    subst h
    exact ⟨hvac_end, htk, ht_len, hnm_t, hm_t1, hp_t1, hen.2.2.2.2.1⟩
  | cycle S f =>
    rw [ha] at hen hsucc
    have huS : u ∈ S := by
      by_contra hnuS
      apply hvac_t1
      rw [hsucc]; simp [turnApply, hnuS, hpos_t]
    have hm_t1 : u ∈ (stateAt G (turnStart G) l (t + 1)).moved := by
      rw [hsucc]; simp [turnApply, huS]
    have hp_t1 : (stateAt G (turnStart G) l (t + 1)).pos u = some (f u) := by
      rw [hsucc]; simp [turnApply, huS]
    have hhf : h = f u := pos_eq_of_moved_some G htr (by omega : t + 1 ≤ k) hm_t1 hp_t1 hpos
    rw [hhf] at hpos ⊢
    exact ⟨hvac_end, htk, ht_len, hnm_t, hm_t1, hp_t1, (hen.2.1 u huS).2.2.2.2.1⟩
  | atk x ex =>
    rw [ha] at hsucc
    exfalso; apply hvac_t1; rw [hsucc]; simpa [turnApply] using hpos_t
  | exile x =>
    rw [ha] at hsucc
    by_cases hxu : x = u
    · subst x
      have hnone : (stateAt G (turnStart G) l (t + 1)).pos u = none := by rw [hsucc]; simp [turnApply]
      have hnone_k := (stateAt_mono G htr (by omega : t + 1 ≤ k)).2.2.2 u hnone
      rw [hpos] at hnone_k; cases hnone_k
    · exfalso; apply hvac_t1; rw [hsucc]; simp [turnApply, Function.update_of_ne (Ne.symm hxu), hpos_t]

/-- **Operational-trace bridge (`TraceOK ∧ TurnValid → Run`)**:
every concrete legal turn trace (normal `winOnly = false` OR necromancer-win `winOnly = true`, with or without
`allowExile`) yields a `Run G winOnly` satisfying every invariant used by `layers_in`, `occ_view_in`,
`deficiency_in`, `relaxed_assignment`, and `blocker_assignment`. -/
noncomputable def run_of_trace {winOnly : Bool} {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l)
    (hval : TurnValid G winOnly (stateAt G (turnStart G) l l.length)) :
    Run G winOnly := by
  classical
  let s_end := stateAt G (turnStart G) l l.length
  let R := s_end.dead
  let fin : U → H := fun u => (s_end.pos u).getD (G.orig u)
  have hfin_nonEx : ∀ u, G.canExile u = false → s_end.pos u = some (fin u) := by
    intro u hnx
    have hsome := (posInv_stateAt G htr l.length).nonEx_some u hnx
    cases hp : s_end.pos u with
    | none => change (s_end.pos u).isSome at hsome; simp [hp] at hsome
    | some h => simp [fin, hp]
  have hdead_lt : ∀ {k : ℕ}, (stateAt G (turnStart G) l k).dead ⊆ R.filter (fun x => deadTime G l x < k) := by
    intro k x hx
    have hxR : x ∈ R := by
      by_cases hkl : k ≤ l.length
      · exact (stateAt_mono G htr hkl).2.2.1 hx
      · change x ∈ (stateAt G (turnStart G) l l.length).dead
        rw [← stateAt_ge_length G _ l (by omega : l.length ≤ k)]; exact hx
    exact mem_filter.2 ⟨hxR, ((deadTime_spec G htr hxR).2.2.2 k).1 hx⟩
  have hnonEx_atk_end : ∀ {u : U} {h : H} {e : E}, G.canExile u = false →
      traceAtk G l u = some (h, e) → s_end.pos u = some h := by
    intro u h e hunx hu
    obtain ⟨_, t, ht, hatk, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hu
    have hat1 : u ∈ (stateAt G (turnStart G) l (t + 1)).attacked := by
      rw [stateAt_succ_getElem G _ l ht, hatk]; simp [turnApply]
    have hp1 : (stateAt G (turnStart G) l (t + 1)).pos u = some h := by
      rw [stateAt_succ_getElem G _ l ht, hatk]; simpa [turnApply] using hpos
    change (stateAt G (turnStart G) l l.length).pos u = some h
    rw [pos_stable_of_attacked_nonEx G htr hunx (by omega : t + 1 ≤ l.length) hat1, hp1]
  refine
    { R := R
      rank := deadTime G l
      atk := traceAtk G l
      nonEx_hex_inj := ?_
      stay_h_excl := ?_
      ex_not_committedStay := ?_
      atk_ok := ?_
      atk_dest := ?_
      atk_fin_ok := ?_
      dmg_ok := ?_
      stay_ok := ?_
      goal_ok := ?_
      dest_ok := ?_
      exile_commit_ok := ?_
      fin := fin
      fin_inj := ?_
      fin_opens := ?_
      fin_atk := ?_
      fin_dest := ?_
      left := univ.filter fun u => s_end.pos u ≠ some (G.orig u)
      moveTime := leaveTime G l
      left_ok := ?_
      comm_left := ?_
      atk_move_ok := ?_
      comm_move_ok := ?_
      relay_order := ?_
      soft_order := ?_ }
  · -- nonEx_hex_inj
    intro u v h e e' hunx hvnx hu hv
    exact (posInv_stateAt G htr l.length).inj u v h (hnonEx_atk_end hunx hu) (hnonEx_atk_end hvnx hv)
  · -- stay_h_excl
    intro u v e e' hunx hu hv
    obtain ⟨_, tu, htu, hatk_u, hpos_u⟩ := (traceAtk_eq_some_iff G htr).1 hu
    obtain ⟨_, tv, _, _, hpos_v⟩ := (traceAtk_eq_some_iff G htr).1 hv
    by_contra hne
    exact stay_h_exclusive G htr hunx htu hatk_u hpos_u hne tv hpos_v
  · -- ex_not_committedStay
    intro u h e huex hu hcs
    obtain ⟨_, t, _, _, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hu
    exact committedStay_never_exilable_occupied G htr t hcs huex hpos
  · -- atk_ok
    intro u h e hu
    obtain ⟨heR, t, ht, hatk, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hu
    have hen := traceOK_enabled_getElem G htr ht
    rw [hatk] at hen
    have hnotdead : e ∉ (stateAt G (turnStart G) l t).dead := hen.choose_spec.2.2.2.1
    have ht_le : t ≤ deadTime G l e := by
      by_contra hgt
      exact hnotdead (((deadTime_spec G htr heR).2.2.2 t).2 (by omega))
    refine ⟨heR, ?_, ?_⟩
    · -- attacksFrom
      unfold Geo.attacksFrom
      cases hd : G.dest u with
      | open_ => rfl
      | exiled => rfl
      | at_ d =>
        have hunx : G.canExile u = false := by simp [Geo.canExile, Minions.canExileUnit, hd]
        simp only [decide_eq_true_eq]
        cases winOnly with
        | true =>
          by_cases hm : u ∈ (stateAt G (turnStart G) l t).moved
          · have hpd := pos_eq_dest_of_moved G htr hd t hm
            rw [hpos] at hpd; cases hpd; exact Or.inl rfl
          · exact Or.inr ⟨rfl, (posInv_stateAt G htr t).unmoved_orig u h hm hpos⟩
        | false =>
          have hu_end := hnonEx_atk_end hunx hu
          have hd_end : s_end.pos u = some d := hval.2.1 u d hd
          rw [hu_end] at hd_end; cases hd_end; exact Or.inl rfl
    · -- opens
      by_cases hho : h = G.orig u
      · rw [hho]; exact G.opens_orig u _
      · obtain ⟨_, htm_lt_t, _, _, _, _, hop⟩ := move_at_leaveTime G htr hpos hho
        refine G.opens_mono u h _ _ ?_ hop
        intro x hx
        have hxf := hdead_lt hx
        rw [mem_filter] at hxf ⊢
        exact ⟨hxf.1, by omega⟩
  · -- atk_dest
    intro u h e hunx hu
    obtain ⟨_, t, _, _, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hu
    cases winOnly with
    | true =>
      simp only [ite_true]
      intro hcs
      exact committedStay_occupant_dest_or_orig G htr t hcs hpos
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      intro v hv
      have hu_end := hnonEx_atk_end hunx hu
      have hv_end : s_end.pos v = some h := hval.2.1 v h hv
      exact (posInv_stateAt G htr l.length).inj v u h hv_end hu_end
  · -- atk_fin_ok
    intro u h e hunx hu v hv hcond
    obtain ⟨_, t, _, _, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hu
    rcases hcond with hw0 | hho
    · subst hw0
      have hu_end := hnonEx_atk_end hunx hu
      have hv_end : s_end.pos v = some h := hval.2.1 v h hv
      exact (posInv_stateAt G htr l.length).inj v u h hv_end hu_end
    · rw [hho] at hv hpos
      have hv_t := committed_stayer_always_at_orig G htr hv t
      exact (posInv_stateAt G htr t).inj v u (G.orig v) hv_t hpos
  · -- dmg_ok
    intro e he
    have hneed := (dead_props G htr l.length e he).1
    rw [acc_eq_sum_dealt G htr he l.length le_rfl] at hneed
    refine hneed.trans (le_of_eq ?_)
    apply sum_subset (subset_univ _)
    intro u _ hna
    unfold dealt
    cases hta : traceAtk G l u with
    | none => rfl
    | some p => exact absurd (attacked_of_traceAtk G htr hta) hna
  · -- stay_ok
    intro e he
    exact (dead_props G htr l.length e he).2
  · -- goal_ok
    cases winOnly with
    | true => simpa [TurnValid] using hval
    | false => exact hval.1
  · -- dest_ok
    intro hw0 u h hd
    subst hw0
    have hpos_end : s_end.pos u = some h := hval.2.1 u h hd
    by_cases hho : h = G.orig u
    · rw [hho]; exact G.opens_orig u R
    · obtain ⟨_, _, htm_len, _, _, _, hop⟩ := move_at_leaveTime G htr hpos_end hho
      exact G.opens_mono u h _ R (stateAt_mono G htr (by omega : leaveTime G l u ≤ l.length)).2.2.1 hop
  · -- exile_commit_ok
    intro hw0 u hd
    subst hw0
    have hnone : s_end.pos u = none := hval.2.2 u hd
    by_contra hnx
    have hnx' : G.canExile u = false := by cases h : G.canExile u <;> simp_all
    have hsome : (s_end.pos u).isSome := (posInv_stateAt G htr l.length).nonEx_some u hnx'
    simp [hnone] at hsome
  · -- fin_inj
    intro _ u v hunx hvnx heq
    have hu := hfin_nonEx u hunx
    have hv := hfin_nonEx v hvnx
    rw [heq] at hu
    exact (posInv_stateAt G htr l.length).inj u v (fin v) hu hv
  · -- fin_opens
    intro _ u hunx
    have hu := hfin_nonEx u hunx
    by_cases hho : fin u = G.orig u
    · rw [hho]; exact G.opens_orig u R
    · obtain ⟨_, _, htm_len, _, _, _, hop⟩ := move_at_leaveTime G htr hu hho
      exact G.opens_mono u (fin u) _ R (stateAt_mono G htr (by omega : leaveTime G l u ≤ l.length)).2.2.1 hop
  · -- fin_atk
    intro _ u h e hunx hu
    simp [fin, hnonEx_atk_end hunx hu]
  · -- fin_dest
    intro hw0 u h hd
    subst hw0
    have hp : s_end.pos u = some h := hval.2.1 u h hd
    simp [fin, hp]
  · -- left_ok
    intro u hu
    have hvac : s_end.pos u ≠ some (G.orig u) := (mem_filter.1 hu).2
    cases hdu : G.dest u with
    | open_ => exact Or.inl (Or.inl rfl)
    | exiled => exact Or.inl (Or.inr rfl)
    | at_ c =>
      right
      obtain ⟨ht_len, hpos_t, hvac_t1, _⟩ := leaveTime_spec G htr hvac
      set t := leaveTime G l u
      have hen := traceOK_enabled_getElem G htr ht_len
      have hsucc := stateAt_succ_getElem G (turnStart G) l ht_len
      cases ha : l[t] with
      | move x hx =>
        rw [ha] at hen hsucc
        have hxu : x = u := by
          by_contra hne_xu
          apply hvac_t1
          rw [hsucc]; simp [turnApply, Function.update_of_ne (Ne.symm hne_xu), hpos_t]
        subst x
        have hxc : hx = c := hen.2.2.2.2.2.2 c hdu
        subst hx
        refine ⟨{u}, mem_singleton_self u, fun y hyS => ?_⟩
        rw [mem_singleton.1 hyS]
        refine ⟨c, hdu, hen.2.1, G.opens_mono u c _ _ hdead_lt hen.2.2.2.2.1, fun w hwo => ?_⟩
        have hw_vac_t : (stateAt G (turnStart G) l t).pos w ≠ some (G.orig w) := by
          rw [hwo]; exact hen.2.2.2.2.2.1 w
        have hw_vac_end : s_end.pos w ≠ some (G.orig w) :=
          vacated_mono G htr (by omega : t ≤ l.length) hw_vac_t
        have hw_lt : leaveTime G l w < t := ((leaveTime_spec G htr hw_vac_end).2.2.2 t).1 hw_vac_t
        exact Or.inr (Or.inr (Or.inr ⟨mem_filter.2 ⟨mem_univ w, hw_vac_end⟩, hw_lt⟩))
      | cycle S₀ f =>
        rw [ha] at hen hsucc
        have huS0 : u ∈ S₀ := by
          by_contra hnuS
          apply hvac_t1
          rw [hsucc]; simp [turnApply, hnuS, hpos_t]
        let S := S₀.filter fun x => ∃ cx, G.dest x = .at_ cx
        refine ⟨S, mem_filter.2 ⟨huS0, c, hdu⟩, fun x hxS => ?_⟩
        obtain ⟨hxS0, cx, hdx⟩ := mem_filter.1 hxS
        have hfx : f x = cx := (hen.2.1 x hxS0).2.2.2.2.2 cx hdx
        refine ⟨cx, hdx, hfx ▸ (hen.2.1 x hxS0).2.1,
          G.opens_mono x cx _ _ hdead_lt (hfx ▸ (hen.2.1 x hxS0).2.2.2.2.1), fun w hwo => ?_⟩
        obtain ⟨v, hvS0, hfv⟩ := hen.2.2.1 x hxS0
        rw [hfx, ← hwo] at hfv
        have hwv : w = v := G.orig_inj hfv
        subst w
        cases hdw : G.dest v with
        | open_ => exact Or.inr (Or.inl rfl)
        | exiled => exact Or.inr (Or.inr (Or.inl rfl))
        | at_ cw => exact Or.inl (mem_filter.2 ⟨hvS0, cw, hdw⟩)
      | atk x ex =>
        rw [ha] at hsucc
        exfalso; apply hvac_t1; rw [hsucc]; simpa [turnApply] using hpos_t
      | exile x =>
        rw [ha] at hen hsucc
        have hxu : x = u := by
          by_contra hne_xu
          apply hvac_t1
          rw [hsucc]; simp [turnApply, Function.update_of_ne (Ne.symm hne_xu), hpos_t]
        subst x
        have hnx : G.canExile u = false := by simp [Geo.canExile, Minions.canExileUnit, hdu]
        simp [hen.1] at hnx
  · -- comm_left
    intro hw0 u c hd hne
    subst hw0
    have hp := hval.2.1 u c hd
    exact mem_filter.2 ⟨mem_univ u, by rw [hp]; simp [hne]⟩
  · -- atk_move_ok
    intro f h e hf hne
    obtain ⟨heR, t, ht, hatk, hpos⟩ := (traceAtk_eq_some_iff G htr).1 hf
    have hen := traceOK_enabled_getElem G htr ht
    rw [hatk] at hen
    have ht_le : t ≤ deadTime G l e := by
      by_contra hgt
      exact hen.choose_spec.2.2.2.1 (((deadTime_spec G htr heR).2.2.2 t).2 (by omega))
    obtain ⟨hvac_end, htm_lt_t, htm_len, _, _, hpos_t1, hop⟩ := move_at_leaveTime G htr hpos hne
    refine ⟨mem_filter.2 ⟨mem_univ f, hvac_end⟩, by omega,
      G.opens_mono f h _ _ hdead_lt hop, fun w hwo => ?_⟩
    have hwf : w ≠ f := fun heq => hne (by rw [← hwo, heq])
    have hw_vac : (stateAt G (turnStart G) l (leaveTime G l f + 1)).pos w ≠ some (G.orig w) := by
      intro hwp
      rw [hwo] at hwp
      exact hwf ((posInv_stateAt G htr (leaveTime G l f + 1)).inj w f h hwp hpos_t1)
    have hw_vac_end : s_end.pos w ≠ some (G.orig w) :=
      vacated_mono G htr (by omega : leaveTime G l f + 1 ≤ l.length) hw_vac
    have hw_lt : leaveTime G l w < leaveTime G l f + 1 :=
      ((leaveTime_spec G htr hw_vac_end).2.2.2 (leaveTime G l f + 1)).1 hw_vac
    exact ⟨mem_filter.2 ⟨mem_univ w, hw_vac_end⟩, by omega⟩
  · -- comm_move_ok
    intro hw0 f c hd hne
    subst hw0
    have hpos_end := hval.2.1 f c hd
    obtain ⟨_, _, _, _, _, _, hop⟩ := move_at_leaveTime G htr hpos_end hne
    exact G.opens_mono f c _ _ hdead_lt hop
  · -- relay_order
    intro p r h e hpr hnx_p _ hr hne_r hp
    obtain ⟨_, t_ar, ht_ar, hatk_r, hpos_r⟩ := (traceAtk_eq_some_iff G htr).1 hr
    obtain ⟨_, _, _, hr_nm, hr_m, hr_pos1, _⟩ := move_at_leaveTime G htr hpos_r hne_r
    have hp_move : leaveTime G l p < l.length ∧
        p ∉ (stateAt G (turnStart G) l (leaveTime G l p)).moved ∧
        p ∈ (stateAt G (turnStart G) l (leaveTime G l p + 1)).moved ∧
        (stateAt G (turnStart G) l (leaveTime G l p + 1)).pos p = some h := by
      rcases hp with ⟨e', hatk_p, hne_p⟩ | ⟨hw0, hdp, hne_p⟩
      · obtain ⟨_, _, _, _, hpos_p⟩ := (traceAtk_eq_some_iff G htr).1 hatk_p
        obtain ⟨_, _, htp_len, hp_nm, hp_m, hp_pos1, _⟩ := move_at_leaveTime G htr hpos_p hne_p
        exact ⟨htp_len, hp_nm, hp_m, hp_pos1⟩
      · subst hw0
        have hpos_p := hval.2.1 p h hdp
        obtain ⟨_, _, htp_len, hp_nm, hp_m, hp_pos1, _⟩ := move_at_leaveTime G htr hpos_p hne_p
        exact ⟨htp_len, hp_nm, hp_m, hp_pos1⟩
    obtain ⟨_, _, _, h1, h2, h3⟩ := relay_hard_order G htr hpr hnx_p hne_r ht_ar hp_move.1
      hr_nm hr_m hr_pos1 hatk_r hpos_r hp_move.2.1 hp_move.2.2.1 hp_move.2.2.2
    omega
  · -- soft_order
    intro f g h hfg hhg hf _
    have hne_f : h ≠ G.orig f := by
      rcases hf with ⟨_, _, hne⟩ | ⟨_, _, hne⟩ <;> exact hne
    have hf_pos1 : leaveTime G l f < l.length ∧
        (stateAt G (turnStart G) l (leaveTime G l f + 1)).pos f = some h := by
      rcases hf with ⟨e, hatk_f, _⟩ | ⟨hw0, hdf, _⟩
      · obtain ⟨_, _, _, _, hpos_f⟩ := (traceAtk_eq_some_iff G htr).1 hatk_f
        obtain ⟨_, _, htf_len, _, _, hpos1, _⟩ := move_at_leaveTime G htr hpos_f hne_f
        exact ⟨htf_len, hpos1⟩
      · subst hw0
        have hpos_f := hval.2.1 f h hdf
        obtain ⟨_, _, htf_len, _, _, hpos1, _⟩ := move_at_leaveTime G htr hpos_f hne_f
        exact ⟨htf_len, hpos1⟩
    have hg_vac : (stateAt G (turnStart G) l (leaveTime G l f + 1)).pos g ≠ some (G.orig g) := by
      intro hgp
      rw [← hhg] at hgp
      exact hfg ((posInv_stateAt G htr (leaveTime G l f + 1)).inj f g h hf_pos1.2 hgp)
    have hg_vac_end : s_end.pos g ≠ some (G.orig g) :=
      vacated_mono G htr (by omega : leaveTime G l f + 1 ≤ l.length) hg_vac
    have hlt := ((leaveTime_spec G htr hg_vac_end).2.2.2 (leaveTime G l f + 1)).1 hg_vac
    omega

theorem feasible_of_traceFeasible {G : Geo U E H} {winOnly : Bool} (h : TraceFeasible G winOnly) :
    Feasible G winOnly :=
  let ⟨_, htr, hval⟩ := h
  ⟨run_of_trace G htr hval⟩

end TraceBridge

/-! ### Exile-aware `layers_in` (`legal::layers_in` / `legal::removable_in`) -/

/-- Best non-exilable damage into `e` from hex `h` with `D` gone (`legal.rs::removable_in`). -/
def bestNonEx (winOnly : Bool) (D : Finset E) (e : E) (h : H) : ℕ :=
  univ.sup fun u =>
    if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D = true
    then G.dmg u h e else 0

/-- Best exilable damage of friend `u` into `e` across non-`committedStay` hexes with `D` gone
(`legal.rs::removable_in`, where exilable friends may relay through shared non-stayer hexes). -/
noncomputable def bestExU (winOnly : Bool) (D : Finset E) (e : E) (u : U) : ℕ :=
  open Classical in
  univ.sup fun h =>
    if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D = true
    then G.dmg u h e else 0

/-- One round of the exile-aware layer computation (`legal::layers_in`). -/
noncomputable def step (winOnly : Bool) (D : Finset E) : Finset E :=
  D ∪ univ.filter fun e =>
    G.stay e = false ∧
      G.need e ≤ (∑ h, bestNonEx G winOnly D e h) + ∑ u, bestExU G winOnly D e u

/-- The layers so far after `k` rounds. -/
noncomputable def iter (winOnly : Bool) : ℕ → Finset E
  | 0 => ∅
  | k + 1 => step G winOnly (iter winOnly k)

theorem bestNonEx_mono (winOnly : Bool) {D D' : Finset E} (hD : D ⊆ D') (e : E) (h : H) :
    bestNonEx G winOnly D e h ≤ bestNonEx G winOnly D' e h := by
  unfold bestNonEx
  apply Finset.sup_le
  intro u _
  split_ifs with h1
  · have hop := G.opens_mono u h D D' hD h1.2.2
    have h1' : G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true :=
      ⟨h1.1, h1.2.1, hop⟩
    calc G.dmg u h e
        = (if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
           then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun u =>
        if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
        then G.dmg u h e else 0) (mem_univ u)
  · exact Nat.zero_le _

theorem bestExU_mono (winOnly : Bool) {D D' : Finset E} (hD : D ⊆ D') (e : E) (u : U) :
    bestExU G winOnly D e u ≤ bestExU G winOnly D' e u := by
  classical
  unfold bestExU
  apply Finset.sup_le
  intro h _
  split_ifs with h1
  · have hop := G.opens_mono u h D D' hD h1.2.2.2
    have h1' : G.canExile u = true ∧ ¬ G.committedStay h ∧
        G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true := ⟨h1.1, h1.2.1, h1.2.2.1, hop⟩
    calc G.dmg u h e
        = (if G.canExile u = true ∧ ¬ G.committedStay h ∧
              G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
           then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun h =>
        if G.canExile u = true ∧ ¬ G.committedStay h ∧
          G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
        then G.dmg u h e else 0) (mem_univ h)
  · exact Nat.zero_le _

theorem subset_step (winOnly : Bool) (D : Finset E) : D ⊆ step G winOnly D := subset_union_left

theorem step_mono (winOnly : Bool) {D D' : Finset E} (hD : D ⊆ D') :
    step G winOnly D ⊆ step G winOnly D' := by
  intro e he
  unfold step at he ⊢
  rcases mem_union.1 he with h | h
  · exact mem_union_left _ (hD h)
  · simp only [mem_filter, mem_univ, true_and] at h
    refine mem_union_right _ ?_
    simp only [mem_filter, mem_univ, true_and]
    refine ⟨h.1, h.2.trans (Nat.add_le_add ?_ ?_)⟩
    · exact sum_le_sum fun x _ => bestNonEx_mono G winOnly hD e x
    · exact sum_le_sum fun u _ => bestExU_mono G winOnly hD e u

theorem iter_succ_sub (winOnly : Bool) (k : ℕ) : iter G winOnly k ⊆ iter G winOnly (k + 1) :=
  subset_step G winOnly _

theorem iter_stable (winOnly : Bool) {k : ℕ} (hk : iter G winOnly (k + 1) = iter G winOnly k) :
    ∀ j, k ≤ j → iter G winOnly j = iter G winOnly k := by
  intro j hj
  induction hj with
  | refl => rfl
  | step _ ih => show step G winOnly (iter G winOnly _) = _; rw [ih]; exact hk

theorem card_iter_ge (winOnly : Bool) (m : ℕ)
    (h : ∀ k < m, iter G winOnly (k + 1) ≠ iter G winOnly k) :
    m ≤ (iter G winOnly m).card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hss : iter G winOnly m ⊂ iter G winOnly (m + 1) :=
      ssubset_of_subset_of_ne (iter_succ_sub G winOnly m) (fun he => h m (Nat.lt_succ_self m) he.symm)
    have := card_lt_card hss
    omega

/-- **The exile-aware layers terminate in at most `|E|` rounds.** -/
theorem iter_card_fixed (winOnly : Bool) :
    step G winOnly (iter G winOnly (Fintype.card E)) = iter G winOnly (Fintype.card E) := by
  by_contra hne
  have hall : ∀ k < Fintype.card E + 1, iter G winOnly (k + 1) ≠ iter G winOnly k := by
    intro k hk heq
    have h1 := iter_stable G winOnly heq (Fintype.card E + 1) (by omega)
    have h2 := iter_stable G winOnly heq (Fintype.card E) (by omega)
    exact hne (by rw [show step G winOnly (iter G winOnly (Fintype.card E)) =
      iter G winOnly (Fintype.card E + 1) from rfl, h1, h2])
  have := card_iter_ge G winOnly (Fintype.card E + 1) hall
  have := card_le_univ (iter G winOnly (Fintype.card E + 1))
  omega

/-- The layered enemies: everything `layers_in` can ever remove. -/
noncomputable def lfp (winOnly : Bool) : Finset E := iter G winOnly (Fintype.card E)

theorem lfp_step (winOnly : Bool) : step G winOnly (lfp G winOnly) = lfp G winOnly :=
  iter_card_fixed G winOnly

variable {G}

/-- The attackers of `e` (with positive damage). -/
def attackers {winOnly : Bool} (r : Run G winOnly) (e : E) : Finset U :=
  univ.filter fun u => ∃ h, r.atk u = some (h, e) ∧ 0 < G.dmg u h e

theorem attackers_hex {winOnly : Bool} (r : Run G winOnly) {e : E} {u : U} (hu : u ∈ attackers r e) :
    ∃ h, r.atk u = some (h, e) ∧ 0 < G.dmg u h e := by
  simpa [attackers] using hu

theorem sum_dealt_eq {winOnly : Bool} (r : Run G winOnly) (e : E) :
    ∑ u, dealt G r.atk u e = ∑ u ∈ attackers r e, dealt G r.atk u e := by
  symm
  apply sum_subset (subset_univ _)
  intro u _ hu
  unfold dealt
  cases ha : r.atk u with
  | none => rfl
  | some p =>
    obtain ⟨h, e'⟩ := p
    by_cases he : e' = e
    · subst he
      simp only [attackers, mem_filter, mem_univ, true_and, not_exists, not_and] at hu
      have := hu h ha
      simp
      omega
    · simp [he]

/-- **Exile-aware `layers_in` are sound (`Reason::Unremovable`, both normal and `win_only`)**:
every removed enemy of every run is in `lfp G winOnly`. -/
theorem mem_lfp {winOnly : Bool} (r : Run G winOnly) : ∀ e ∈ r.R, e ∈ lfp G winOnly := by
  suffices H : ∀ n, ∀ e ∈ r.R, r.rank e = n → e ∈ lfp G winOnly from fun e he => H _ e he rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro e he hn
    have hbefore : r.R.filter (fun x => r.rank x < r.rank e) ⊆ lfp G winOnly := by
      intro x hx
      rw [mem_filter] at hx
      exact ih (r.rank x) (hn ▸ hx.2) x hx.1 rfl
    have hneed : G.need e ≤
        (∑ h, bestNonEx G winOnly (lfp G winOnly) e h) +
        ∑ u, bestExU G winOnly (lfp G winOnly) e u := by
      classical
      have hd := r.dmg_ok e he
      rw [sum_dealt_eq] at hd
      let W := attackers r e
      let W_nx := W.filter fun u => G.canExile u = false
      let W_ex := W.filter fun u => G.canExile u = true
      have hpart : ∑ u ∈ W, dealt G r.atk u e =
          (∑ u ∈ W_nx, dealt G r.atk u e) + ∑ u ∈ W_ex, dealt G r.atk u e := by
        have hdisj : Disjoint W_nx W_ex := by
          rw [disjoint_left]
          intro u h1 h2
          simp only [W_nx, W_ex, mem_filter] at h1 h2
          simp [h1.2] at h2
        have hunion : W_nx ∪ W_ex = W := by
          ext u
          simp only [W_nx, W_ex, mem_union, mem_filter]
          cases G.canExile u <;> simp
        rw [← hunion, sum_union hdisj]
      -- Bound non-exilable attackers by per-hex bests (their hexes are distinct).
      have hnx_le : ∑ u ∈ W_nx, dealt G r.atk u e ≤ ∑ h, bestNonEx G winOnly (lfp G winOnly) e h := by
        rcases W_nx.eq_empty_or_nonempty with h0 | ⟨u0, hu0⟩
        · rw [h0, sum_empty]; exact Nat.zero_le _
        obtain ⟨h0, _, _⟩ := attackers_hex r (mem_filter.1 hu0).1
        let hx : U → H := fun u => match r.atk u with | some (h, _) => h | none => h0
        have hinj : Set.InjOn hx W_nx := by
          intro u hu v hv huv
          obtain ⟨huW, huNx⟩ := mem_filter.1 hu
          obtain ⟨hvW, hvNx⟩ := mem_filter.1 hv
          obtain ⟨h1, ha1, _⟩ := attackers_hex r huW
          obtain ⟨h2, ha2, _⟩ := attackers_hex r hvW
          simp only [hx, ha1, ha2] at huv
          subst huv
          exact r.nonEx_hex_inj u v h1 e e huNx hvNx ha1 ha2
        have h1 : ∑ u ∈ W_nx, dealt G r.atk u e ≤
            ∑ u ∈ W_nx, bestNonEx G winOnly (lfp G winOnly) e (hx u) := by
          apply sum_le_sum
          intro u hu
          obtain ⟨huW, huNx⟩ := mem_filter.1 hu
          obtain ⟨h, ha, _⟩ := attackers_hex r huW
          have hok := r.atk_ok u h e ha
          have hop := G.opens_mono u h _ _ hbefore hok.2.2
          have hcond : G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
              G.opens u h (lfp G winOnly) = true := ⟨huNx, hok.2.1, hop⟩
          have hdealt : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
          rw [hdealt]
          simp only [hx, ha]
          unfold bestNonEx
          calc G.dmg u h e
              = (if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
                    G.opens u h (lfp G winOnly) = true then G.dmg u h e else 0) := by simp [hcond]
            _ ≤ _ := Finset.le_sup (f := fun u =>
              if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
                G.opens u h (lfp G winOnly) = true then G.dmg u h e else 0) (mem_univ u)
        have h2 : ∑ u ∈ W_nx, bestNonEx G winOnly (lfp G winOnly) e (hx u) =
            ∑ h ∈ W_nx.image hx, bestNonEx G winOnly (lfp G winOnly) e h :=
          (sum_image fun u hu v hv h => hinj hu hv h).symm
        have h3 : ∑ h ∈ W_nx.image hx, bestNonEx G winOnly (lfp G winOnly) e h ≤
            ∑ h, bestNonEx G winOnly (lfp G winOnly) e h :=
          sum_le_sum_of_subset (subset_univ _)
        omega
      -- Bound exilable attackers per friend (each counted at most once, outside `committedStay`).
      have hex_le : ∑ u ∈ W_ex, dealt G r.atk u e ≤ ∑ u, bestExU G winOnly (lfp G winOnly) e u := by
        calc ∑ u ∈ W_ex, dealt G r.atk u e
            ≤ ∑ u ∈ W_ex, bestExU G winOnly (lfp G winOnly) e u := by
              apply sum_le_sum
              intro u hu
              obtain ⟨huW, huEx⟩ := mem_filter.1 hu
              obtain ⟨h, ha, _⟩ := attackers_hex r huW
              have hok := r.atk_ok u h e ha
              have hop := G.opens_mono u h _ _ hbefore hok.2.2
              have hncs := r.ex_not_committedStay u h e huEx ha
              have hcond : G.canExile u = true ∧ ¬ G.committedStay h ∧
                  G.attacksFrom winOnly u h = true ∧ G.opens u h (lfp G winOnly) = true :=
                ⟨huEx, hncs, hok.2.1, hop⟩
              have hdealt : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
              rw [hdealt]
              unfold bestExU
              calc G.dmg u h e
                  = (if G.canExile u = true ∧ ¬ G.committedStay h ∧
                        G.attacksFrom winOnly u h = true ∧ G.opens u h (lfp G winOnly) = true
                     then G.dmg u h e else 0) := by simp [hcond]
                _ ≤ _ := Finset.le_sup (f := fun h =>
                  if G.canExile u = true ∧ ¬ G.committedStay h ∧
                    G.attacksFrom winOnly u h = true ∧ G.opens u h (lfp G winOnly) = true
                  then G.dmg u h e else 0) (mem_univ h)
          _ ≤ ∑ u, bestExU G winOnly (lfp G winOnly) e u := sum_le_sum_of_subset (subset_univ _)
      change G.need e ≤ ∑ u ∈ W, dealt G r.atk u e at hd
      omega
    rw [← lfp_step]
    exact mem_union_right _ (by simp [r.stay_ok e he, hneed])

theorem dest_opens_lfp (r : Run G false) {u : U} {h : H} (hd : G.dest u = .at_ h) :
    G.opens u h (lfp G false) = true :=
  G.opens_mono u h _ _ (fun e he => mem_lfp r e he) (r.dest_ok rfl u h hd)

/-- Soundness of `Reason::Unremovable` on normal turns. -/
theorem infeasible_of_unlayered {e : E} (hr : G.remove e = true) (he : e ∉ lfp G false) :
    ¬ Feasible G false :=
  fun ⟨r⟩ => he (mem_lfp r e (r.goal_ok e hr))

/-- Soundness of `Reason::Unremovable` on the necromancer-win branch (`win_only = true`). -/
theorem win_infeasible_of_unlayered (h : ∀ n, G.enemyNecro n = true → n ∉ lfp G true) :
    ¬ Feasible G true := by
  rintro ⟨r⟩
  obtain ⟨n, hnR, hnec⟩ := r.goal_ok
  exact h n hnec (mem_lfp r n hnR)

/-- Soundness of `Reason::MoverUnreachable` (unreachable `At(h)` or illegal `Exiled`). -/
theorem infeasible_of_closed {u : U} {h : H} (hd : G.dest u = .at_ h)
    (hc : G.opens u h (lfp G false) = false) : ¬ Feasible G false :=
  fun ⟨r⟩ => by simp [dest_opens_lfp r hd] at hc

theorem infeasible_of_illegal_exile_commit {u : U} (hd : G.dest u = .exiled)
    (hc : G.canExile u = false) : ¬ Feasible G false :=
  fun ⟨r⟩ => by simp [r.exile_commit_ok rfl u hd] at hc

/-- Soundness of `Reason::Unremovable` on normal turns (operational trace level). -/
theorem trace_infeasible_of_unlayered {e : E} (hr : G.remove e = true) (he : e ∉ lfp G false) :
    ¬ TraceFeasible G false :=
  fun h => infeasible_of_unlayered hr he (feasible_of_traceFeasible h)

/-- Soundness of `Reason::Unremovable` on `win_only = true` (operational trace level). -/
theorem trace_win_infeasible_of_unlayered (h : ∀ n, G.enemyNecro n = true → n ∉ lfp G true) :
    ¬ TraceFeasible G true :=
  fun hf => win_infeasible_of_unlayered h (feasible_of_traceFeasible hf)

/-- Soundness of `Reason::MoverUnreachable` (operational trace level). -/
theorem trace_infeasible_of_closed {u : U} {h : H} (hd : G.dest u = .at_ h)
    (hc : G.opens u h (lfp G false) = false) : ¬ TraceFeasible G false :=
  fun hf => infeasible_of_closed hd hc (feasible_of_traceFeasible hf)

theorem trace_infeasible_of_illegal_exile_commit {u : U} (hd : G.dest u = .exiled)
    (hc : G.canExile u = false) : ¬ TraceFeasible G false :=
  fun hf => infeasible_of_illegal_exile_commit hd hc (feasible_of_traceFeasible hf)

/-! ### Faithful exile-aware `occ_view_in` (`legal::occupancy_fix`, `:588-690`) -/

variable (G) in
/-- Whether hex `h` can be entered by friend `u` given friends `L` able to leave their origins. -/
def occHexOpen (L : Finset U) (u : U) (h : H) : Prop :=
  h = G.orig u ∨ ∀ w, G.orig w = h → w ∈ L

variable (G) in
/-- `fin_of` exclusion matching `legal.rs:588-592, 690`: a non-exilable attacker `u` cannot use a hex `h`
committed to another friend `v ≠ u` (on `winOnly = true`, only committed stayers `h = orig v`). -/
def occFinOk (winOnly : Bool) (u : U) (h : H) : Prop :=
  ∀ v, G.dest v = .at_ h → (winOnly = false ∨ h = G.orig v) → v = u

variable (G) in
noncomputable def occBestNonEx (winOnly : Bool) (D : Finset E) (L : Finset U) (e : E) (h : H) : ℕ :=
  open Classical in
  univ.sup fun u =>
    if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
        occFinOk G winOnly u h ∧ G.opens u h D = true ∧ occHexOpen G L u h
    then G.dmg u h e else 0

variable (G) in
noncomputable def occBestExU (winOnly : Bool) (D : Finset E) (L : Finset U) (e : E) (u : U) : ℕ :=
  open Classical in
  univ.sup fun h =>
    if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
        G.opens u h D = true ∧ occHexOpen G L u h
    then G.dmg u h e else 0

variable (G) in
/-- Faithful one-round step of `legal.rs::occupancy_fix` (`:588-690`):
- Seeds uncommitted (`DestCommit.open_`) and exile-committed (`DestCommit.exiled`) friends into `L'`.
- NEVER adds committed stayers (`DestCommit.at_ (G.orig u)`) to `L'`.
- Adds committed movers (`DestCommit.at_ c`, `c ≠ G.orig u`) to `L'` iff they belong to a ready chain or
  simultaneous swap rotation `S` whose destinations open with `D` and are occupied only by friends in `L ∪ S`.
- Uses `occFinOk` (`fin_of`) in `occBestNonEx` and `¬ committedStay` in `occBestExU`. -/
noncomputable def occStep (winOnly : Bool) (p : Finset E × Finset U) : Finset E × Finset U :=
  open Classical in
  let D := p.1
  let L := p.2
  let D' := D ∪ univ.filter fun e =>
    G.stay e = false ∧
      G.need e ≤ (∑ h, occBestNonEx G winOnly D L e h) + ∑ u, occBestExU G winOnly D L e u
  let L' := L ∪ univ.filter fun u =>
    G.dest u = .open_ ∨ G.dest u = .exiled ∨
    ∃ S : Finset U, u ∈ S ∧ ∀ x ∈ S, ∃ cx,
      G.dest x = .at_ cx ∧ cx ≠ G.orig x ∧ G.opens x cx D = true ∧
      ∀ w, G.orig w = cx → w ∈ L ∪ S
  (D', L')

variable (G) in
noncomputable def occIter (winOnly : Bool) : ℕ → Finset E × Finset U
  | 0 => (∅, ∅)
  | k + 1 => occStep G winOnly (occIter winOnly k)

variable (G) in
/-- Least fixpoint of `occStep` (`occ_view_in`, reached within `|E| + |U|` rounds). -/
noncomputable def occLfp (winOnly : Bool) : Finset E × Finset U :=
  occIter G winOnly (Fintype.card E + Fintype.card U)

theorem occBestNonEx_mono (winOnly : Bool) {D D' : Finset E} {L L' : Finset U}
    (hD : D ⊆ D') (hL : L ⊆ L') (e : E) (h : H) :
    occBestNonEx G winOnly D L e h ≤ occBestNonEx G winOnly D' L' e h := by
  classical
  unfold occBestNonEx
  apply Finset.sup_le
  intro u _
  split_ifs with h1
  · have hopen : occHexOpen G L' u h := by
      rcases h1.2.2.2.2 with rfl | hw
      · exact Or.inl rfl
      · exact Or.inr fun w hwo => hL (hw w hwo)
    have h1' : G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
        occFinOk G winOnly u h ∧ G.opens u h D' = true ∧ occHexOpen G L' u h :=
      ⟨h1.1, h1.2.1, h1.2.2.1, G.opens_mono u h D D' hD h1.2.2.2.1, hopen⟩
    calc G.dmg u h e
        = (if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
              occFinOk G winOnly u h ∧ G.opens u h D' = true ∧ occHexOpen G L' u h
           then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun u =>
        if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
          occFinOk G winOnly u h ∧ G.opens u h D' = true ∧ occHexOpen G L' u h
        then G.dmg u h e else 0) (mem_univ u)
  · exact Nat.zero_le _

theorem occBestExU_mono (winOnly : Bool) {D D' : Finset E} {L L' : Finset U}
    (hD : D ⊆ D') (hL : L ⊆ L') (e : E) (u : U) :
    occBestExU G winOnly D L e u ≤ occBestExU G winOnly D' L' e u := by
  classical
  unfold occBestExU
  apply Finset.sup_le
  intro h _
  split_ifs with h1
  · have hopen : occHexOpen G L' u h := by
      rcases h1.2.2.2.2 with rfl | hw
      · exact Or.inl rfl
      · exact Or.inr fun w hwo => hL (hw w hwo)
    have h1' : G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
        G.opens u h D' = true ∧ occHexOpen G L' u h :=
      ⟨h1.1, h1.2.1, h1.2.2.1, G.opens_mono u h D D' hD h1.2.2.2.1, hopen⟩
    calc G.dmg u h e
        = (if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
              G.opens u h D' = true ∧ occHexOpen G L' u h then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun h =>
        if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
          G.opens u h D' = true ∧ occHexOpen G L' u h then G.dmg u h e else 0) (mem_univ h)
  · exact Nat.zero_le _

theorem occBestNonEx_le_bestNonEx (winOnly : Bool) {D D' : Finset E} (hD : D ⊆ D') (L : Finset U)
    (e : E) (h : H) : occBestNonEx G winOnly D L e h ≤ bestNonEx G winOnly D' e h := by
  classical
  unfold occBestNonEx bestNonEx
  apply Finset.sup_le
  intro u _
  split_ifs with h1
  · have h1' : G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true :=
      ⟨h1.1, h1.2.1, G.opens_mono u h D D' hD h1.2.2.2.1⟩
    calc G.dmg u h e
        = (if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
           then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun u =>
        if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧ G.opens u h D' = true
        then G.dmg u h e else 0) (mem_univ u)
  · exact Nat.zero_le _

theorem occBestExU_le_bestExU (winOnly : Bool) {D D' : Finset E} (hD : D ⊆ D') (L : Finset U)
    (e : E) (u : U) : occBestExU G winOnly D L e u ≤ bestExU G winOnly D' e u := by
  classical
  unfold occBestExU bestExU
  apply Finset.sup_le
  intro h _
  split_ifs with h1
  · have h1' : G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
        G.opens u h D' = true := ⟨h1.1, h1.2.1, h1.2.2.1, G.opens_mono u h D D' hD h1.2.2.2.1⟩
    calc G.dmg u h e
        = (if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
              G.opens u h D' = true then G.dmg u h e else 0) := by simp [h1']
      _ ≤ _ := Finset.le_sup (f := fun h =>
        if G.canExile u = true ∧ ¬ G.committedStay h ∧ G.attacksFrom winOnly u h = true ∧
          G.opens u h D' = true then G.dmg u h e else 0) (mem_univ h)
  · exact Nat.zero_le _

variable (G) in
theorem occIter_succ_sub (winOnly : Bool) (k : ℕ) :
    (occIter G winOnly k).1 ⊆ (occIter G winOnly (k + 1)).1 ∧
    (occIter G winOnly k).2 ⊆ (occIter G winOnly (k + 1)).2 :=
  ⟨subset_union_left, subset_union_left⟩

variable (G) in
theorem occIter_stable (winOnly : Bool) {k : ℕ}
    (hk : occIter G winOnly (k + 1) = occIter G winOnly k) :
    ∀ j, k ≤ j → occIter G winOnly j = occIter G winOnly k := by
  intro j hj
  induction hj with
  | refl => rfl
  | step _ ih => show occStep G winOnly (occIter G winOnly _) = _; rw [ih]; exact hk

variable (G) in
theorem occIter_card_ge (winOnly : Bool) (m : ℕ)
    (h : ∀ k < m, occIter G winOnly (k + 1) ≠ occIter G winOnly k) :
    m ≤ (occIter G winOnly m).1.card + (occIter G winOnly m).2.card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hsub := occIter_succ_sub G winOnly m
    have hne : occIter G winOnly m ≠ occIter G winOnly (m + 1) :=
      fun he => h m (Nat.lt_succ_self m) he.symm
    have hlt : (occIter G winOnly m).1.card + (occIter G winOnly m).2.card <
        (occIter G winOnly (m + 1)).1.card + (occIter G winOnly (m + 1)).2.card := by
      by_cases h1 : (occIter G winOnly m).1 = (occIter G winOnly (m + 1)).1
      · have h2 : (occIter G winOnly m).2 ≠ (occIter G winOnly (m + 1)).2 := by
          intro h2; exact hne (Prod.ext h1 h2)
        have hlt2 := card_lt_card (ssubset_of_subset_of_ne hsub.2 h2)
        have hle1 := card_le_card hsub.1
        omega
      · have hlt1 := card_lt_card (ssubset_of_subset_of_ne hsub.1 h1)
        have hle2 := card_le_card hsub.2
        omega
    omega

variable (G) in
theorem occLfp_fixed (winOnly : Bool) :
    occStep G winOnly (occLfp G winOnly) = occLfp G winOnly := by
  by_contra hne
  have hall : ∀ k < Fintype.card E + Fintype.card U + 1,
      occIter G winOnly (k + 1) ≠ occIter G winOnly k := by
    intro k hk heq
    have h1 := occIter_stable G winOnly heq (Fintype.card E + Fintype.card U + 1) (by omega)
    have h2 := occIter_stable G winOnly heq (Fintype.card E + Fintype.card U) (by omega)
    exact hne (by unfold occLfp; rw [show occStep G winOnly (occIter G winOnly (Fintype.card E + Fintype.card U)) =
      occIter G winOnly (Fintype.card E + Fintype.card U + 1) from rfl, h1, h2])
  have hge := occIter_card_ge G winOnly (Fintype.card E + Fintype.card U + 1) hall
  have hle1 := card_le_univ (occIter G winOnly (Fintype.card E + Fintype.card U + 1)).1
  have hle2 := card_le_univ (occIter G winOnly (Fintype.card E + Fintype.card U + 1)).2
  omega

variable (G) in
/-- Every enemy removable in `occLfp` is also removable in `lfp` (`occ_view_in` refines `layers_in`). -/
theorem occLfp_sub_lfp (winOnly : Bool) : (occLfp G winOnly).1 ⊆ lfp G winOnly := by
  suffices H : ∀ k, (occIter G winOnly k).1 ⊆ lfp G winOnly from H _
  intro k
  induction k with
  | zero => exact empty_subset _
  | succ k ih =>
    intro e he
    simp only [occIter, occStep, mem_union, mem_filter, mem_univ, true_and] at he
    rcases he with h | ⟨hstay, hneed⟩
    · exact ih h
    · rw [← lfp_step G winOnly]
      refine mem_union_right _ (mem_filter.2 ⟨mem_univ e, hstay, hneed.trans (Nat.add_le_add ?_ ?_)⟩)
      · exact sum_le_sum fun h _ => occBestNonEx_le_bestNonEx winOnly ih _ e h
      · exact sum_le_sum fun u _ => occBestExU_le_bestExU winOnly ih _ e u

variable (G) in
/-- Committed stayers (`G.dest u = .at_ (G.orig u)`) NEVER enter `(occLfp G winOnly).2`! -/
theorem committed_stayer_not_in_occLfp (winOnly : Bool) {u : U} (hd : G.dest u = .at_ (G.orig u)) :
    u ∉ (occLfp G winOnly).2 := by
  suffices H : ∀ k, u ∉ (occIter G winOnly k).2 from H _
  intro k
  induction k with
  | zero => simp [occIter]
  | succ k ih =>
    intro hmem
    simp only [occIter, occStep, mem_union, mem_filter, mem_univ, true_and] at hmem
    rcases hmem with h0 | h1 | h2 | ⟨S, huS, hS⟩
    · exact ih h0
    · rw [hd] at h1; cases h1
    · rw [hd] at h2; cases h2
    · obtain ⟨cx, hdx, hne, _, _⟩ := hS u huS
      rw [hd] at hdx; cases hdx
      exact hne rfl

/-- **Unconditional soundness of faithful `occ_view_in` (`occupancy_fix`)**:
proved directly from trace timestamps (`r.rank`, `r.moveTime`) with **ZERO external `hL` hypothesis**!
Every removed enemy `e ∈ r.R` belongs to `(occLfp G winOnly).1` AND every vacating friend `u ∈ r.left`
(including simultaneous swap rotations!) belongs to `(occLfp G winOnly).2`. -/
theorem occLfp_sound {winOnly : Bool} (r : Run G winOnly) :
    (∀ e ∈ r.R, e ∈ (occLfp G winOnly).1) ∧ r.left ⊆ (occLfp G winOnly).2 := by
  classical
  have hfix1 : (occStep G winOnly (occLfp G winOnly)).1 = (occLfp G winOnly).1 :=
    congrArg Prod.fst (occLfp_fixed G winOnly)
  have hfix2 : (occStep G winOnly (occLfp G winOnly)).2 = (occLfp G winOnly).2 :=
    congrArg Prod.snd (occLfp_fixed G winOnly)
  have hseed : ∀ w, G.dest w = .open_ ∨ G.dest w = .exiled → w ∈ (occLfp G winOnly).2 := by
    intro w hw
    rw [← hfix2]
    unfold occStep
    refine mem_union_right _ (mem_filter.2 ⟨mem_univ w, ?_⟩)
    rcases hw with h1 | h2
    · exact Or.inl h1
    · exact Or.inr (Or.inl h2)
  suffices H : ∀ t,
      (∀ e ∈ r.R, r.rank e = t → e ∈ (occLfp G winOnly).1) ∧
      (∀ u ∈ r.left, r.moveTime u = t → u ∈ (occLfp G winOnly).2) by
    exact ⟨fun e he => (H (r.rank e)).1 e he rfl, fun u hu => (H (r.moveTime u)).2 u hu rfl⟩
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    have hD_lt : r.R.filter (fun x => r.rank x < t) ⊆ (occLfp G winOnly).1 := by
      intro x hx
      rw [mem_filter] at hx
      exact (ih (r.rank x) hx.2).1 x hx.1 rfl
    have hL_lt : ∀ w ∈ r.left, r.moveTime w < t → w ∈ (occLfp G winOnly).2 := fun w hw hlt =>
      (ih (r.moveTime w) hlt).2 w hw rfl
    constructor
    · -- Part 1: enemy `e ∈ r.R` with `r.rank e = t` enters `(occLfp G winOnly).1`
      intro e he hre
      have hneed : G.need e ≤
          (∑ h, occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e h) +
          ∑ u, occBestExU G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e u := by
        classical
        have hd := r.dmg_ok e he
        rw [sum_dealt_eq] at hd
        let W := attackers r e
        let W_nx := W.filter fun u => G.canExile u = false
        let W_ex := W.filter fun u => G.canExile u = true
        have hpart : ∑ u ∈ W, dealt G r.atk u e =
            (∑ u ∈ W_nx, dealt G r.atk u e) + ∑ u ∈ W_ex, dealt G r.atk u e := by
          have hdisj : Disjoint W_nx W_ex := by
            rw [disjoint_left]; intro u h1 h2
            simp only [W_nx, W_ex, mem_filter] at h1 h2; simp [h1.2] at h2
          have hunion : W_nx ∪ W_ex = W := by
            ext u; simp only [W_nx, W_ex, mem_union, mem_filter]; cases G.canExile u <;> simp
          rw [← hunion, sum_union hdisj]
        have hatk_open : ∀ u h, r.atk u = some (h, e) →
            G.opens u h (occLfp G winOnly).1 = true ∧ occHexOpen G (occLfp G winOnly).2 u h := by
          intro u h ha
          have hok := r.atk_ok u h e ha
          refine ⟨G.opens_mono u h _ _ (by rw [hre]; exact hD_lt) hok.2.2, ?_⟩
          by_cases hho : h = G.orig u
          · exact Or.inl hho
          · obtain ⟨_, htm_lt, _, hw_all⟩ := r.atk_move_ok u h e ha hho
            exact Or.inr fun w hwo =>
              let ⟨hwl, hwm⟩ := hw_all w hwo
              hL_lt w hwl (by omega)
        have hnx_le : ∑ u ∈ W_nx, dealt G r.atk u e ≤
            ∑ h, occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e h := by
          rcases W_nx.eq_empty_or_nonempty with h0 | ⟨u0, hu0⟩
          · rw [h0, sum_empty]; exact Nat.zero_le _
          obtain ⟨h0, _, _⟩ := attackers_hex r (mem_filter.1 hu0).1
          let hx : U → H := fun u => match r.atk u with | some (h, _) => h | none => h0
          have hinj : Set.InjOn hx W_nx := by
            intro u hu v hv huv
            obtain ⟨huW, huNx⟩ := mem_filter.1 hu
            obtain ⟨hvW, hvNx⟩ := mem_filter.1 hv
            obtain ⟨h1, ha1, _⟩ := attackers_hex r huW
            obtain ⟨h2, ha2, _⟩ := attackers_hex r hvW
            simp only [hx, ha1, ha2] at huv; subst huv
            exact r.nonEx_hex_inj u v h1 e e huNx hvNx ha1 ha2
          have h1 : ∑ u ∈ W_nx, dealt G r.atk u e ≤
              ∑ u ∈ W_nx, occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e (hx u) := by
            apply sum_le_sum; intro u hu
            obtain ⟨huW, huNx⟩ := mem_filter.1 hu
            obtain ⟨h, ha, _⟩ := attackers_hex r huW
            have hok := r.atk_ok u h e ha
            obtain ⟨hop, hocc⟩ := hatk_open u h ha
            have hfin := r.atk_fin_ok u h e huNx ha
            have hcond : G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
                occFinOk G winOnly u h ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                occHexOpen G (occLfp G winOnly).2 u h := ⟨huNx, hok.2.1, hfin, hop, hocc⟩
            have hdealt : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
            rw [hdealt]; simp only [hx, ha]; unfold occBestNonEx
            calc G.dmg u h e
                = (if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
                      occFinOk G winOnly u h ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                      occHexOpen G (occLfp G winOnly).2 u h then G.dmg u h e else 0) := by simp [hcond]
              _ ≤ _ := Finset.le_sup (f := fun u =>
                if G.canExile u = false ∧ G.attacksFrom winOnly u h = true ∧
                  occFinOk G winOnly u h ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                  occHexOpen G (occLfp G winOnly).2 u h then G.dmg u h e else 0) (mem_univ u)
          have h2 : ∑ u ∈ W_nx, occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e (hx u) =
              ∑ h ∈ W_nx.image hx, occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e h :=
            (sum_image fun u hu v hv h => hinj hu hv h).symm
          have h3 := sum_le_sum_of_subset
            (f := fun h => occBestNonEx G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e h)
            (subset_univ (W_nx.image hx))
          omega
        have hex_le : ∑ u ∈ W_ex, dealt G r.atk u e ≤
            ∑ u, occBestExU G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e u := by
          calc ∑ u ∈ W_ex, dealt G r.atk u e
              ≤ ∑ u ∈ W_ex, occBestExU G winOnly (occLfp G winOnly).1 (occLfp G winOnly).2 e u := by
                apply sum_le_sum; intro u hu
                obtain ⟨huW, huEx⟩ := mem_filter.1 hu
                obtain ⟨h, ha, _⟩ := attackers_hex r huW
                have hok := r.atk_ok u h e ha
                obtain ⟨hop, hocc⟩ := hatk_open u h ha
                have hncs := r.ex_not_committedStay u h e huEx ha
                have hcond : G.canExile u = true ∧ ¬ G.committedStay h ∧
                    G.attacksFrom winOnly u h = true ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                    occHexOpen G (occLfp G winOnly).2 u h := ⟨huEx, hncs, hok.2.1, hop, hocc⟩
                have hdealt : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
                rw [hdealt]; unfold occBestExU
                calc G.dmg u h e
                    = (if G.canExile u = true ∧ ¬ G.committedStay h ∧
                          G.attacksFrom winOnly u h = true ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                          occHexOpen G (occLfp G winOnly).2 u h then G.dmg u h e else 0) := by simp [hcond]
                  _ ≤ _ := Finset.le_sup (f := fun h =>
                    if G.canExile u = true ∧ ¬ G.committedStay h ∧
                      G.attacksFrom winOnly u h = true ∧ G.opens u h (occLfp G winOnly).1 = true ∧
                      occHexOpen G (occLfp G winOnly).2 u h then G.dmg u h e else 0) (mem_univ h)
            _ ≤ _ := sum_le_sum_of_subset (subset_univ _)
        change G.need e ≤ ∑ u ∈ W, dealt G r.atk u e at hd
        omega
      rw [← hfix1]
      unfold occStep
      exact mem_union_right _ (by simp [r.stay_ok e he, hneed])
    · -- Part 2: vacating friend `u ∈ r.left` with `r.moveTime u = t` enters `(occLfp G winOnly).2`
      intro u hu hmu
      rcases r.left_ok u hu with hopen | ⟨S, huS, hS⟩
      · exact hseed u hopen
      · rw [← hfix2]
        unfold occStep
        refine mem_union_right _ (mem_filter.2 ⟨mem_univ u, Or.inr (Or.inr ⟨S, huS, fun x hxS => ?_⟩)⟩)
        obtain ⟨cx, hdx, hne, hop, hw_all⟩ := hS x hxS
        rw [hmu] at hop hw_all
        refine ⟨cx, hdx, hne, G.opens_mono x cx _ _ hD_lt hop, fun w hwo => ?_⟩
        rcases hw_all w hwo with hwS | hwo1 | hwo2 | ⟨hwl, hwm⟩
        · exact mem_union_right _ hwS
        · exact mem_union_left _ (hseed w (Or.inl hwo1))
        · exact mem_union_left _ (hseed w (Or.inr hwo2))
        · exact mem_union_left _ (hL_lt w hwl hwm)

/-- Soundness of `Reason::OccupiedTarget` (normal turns, operational trace level). -/
theorem infeasible_of_occTarget {e : E} (hr : G.remove e = true) (he : e ∉ (occLfp G false).1) :
    ¬ Feasible G false :=
  fun ⟨r⟩ => he ((occLfp_sound r).1 e (r.goal_ok e hr))

theorem trace_infeasible_of_occTarget {e : E} (hr : G.remove e = true) (he : e ∉ (occLfp G false).1) :
    ¬ TraceFeasible G false :=
  fun h => infeasible_of_occTarget hr he (feasible_of_traceFeasible h)

/-- **Soundness of `Reason::OccupiedMover`** (`legal.rs:566-568`, operational trace level):
if a committed mover `u` (`dest u = At(c)`, `c ≠ orig u`) is not in `(occLfp G false).2`,
then NO legal normal turn exists. -/
theorem infeasible_of_occMover {u : U} {c : H} (hd : G.dest u = .at_ c) (hne : c ≠ G.orig u)
    (hu : u ∉ (occLfp G false).2) : ¬ Feasible G false :=
  fun ⟨r⟩ => hu ((occLfp_sound r).2 (r.comm_left rfl u c hd hne))

theorem trace_infeasible_of_occMover {u : U} {c : H} (hd : G.dest u = .at_ c) (hne : c ≠ G.orig u)
    (hu : u ∉ (occLfp G false).2) : ¬ TraceFeasible G false :=
  fun h => infeasible_of_occMover hd hne hu (feasible_of_traceFeasible h)

/-- Soundness of `win_disproved`'s occupancy check (`legal.rs:3299-3300`, operational trace level). -/
theorem win_infeasible_of_occ (h : ∀ n, G.enemyNecro n = true → n ∉ (occLfp G true).1) :
    ¬ Feasible G true := by
  rintro ⟨r⟩
  obtain ⟨n, hnR, hnec⟩ := r.goal_ok
  exact h n hnec ((occLfp_sound r).1 n hnR)

theorem trace_win_infeasible_of_occ (h : ∀ n, G.enemyNecro n = true → n ∉ (occLfp G true).1) :
    ¬ TraceFeasible G true :=
  fun hf => win_infeasible_of_occ h (feasible_of_traceFeasible hf)

/-! ### Exile-aware `deficiency_in` (`cover_bound` and `hall_bound`, both `lfp` and `occLfp`, normal and `win_only`) -/

variable (G) in
/-- Friend `u` may attack `e` from `h` in the exile-aware relaxation (`legal::relaxed_slots_in`, matching
`legal.rs:852-908` including `blk_h = committed_stay` for `winOnly = true` and optional `occ: Option<&OccView>`). -/
def slotIn (winOnly : Bool) (D : Finset E) (L : Option (Finset U)) (u : U) (h : H) (e : E) : Prop :=
  G.attacksFrom winOnly u h = true ∧
  G.opens u h D = true ∧
  (match L with | none => True | some L' => occHexOpen G L' u h) ∧
  (if G.canExile u = true then ¬ G.committedStay h
   else if winOnly = true then G.committedStay h → G.dest u = .at_ h ∨ h = G.orig u
   else ∀ v, G.dest v = .at_ h → v = u) ∧
  0 < G.dmg u h e

variable (G) in
/-- Relaxed slot under `lfp G winOnly` (`deficiency_in(..., None, ...)`). -/
def slot (winOnly : Bool) (u : U) (h : H) (e : E) : Prop :=
  slotIn G winOnly (lfp G winOnly) none u h e

variable (G) in
/-- Occupancy-tightened relaxed slot under `occLfp G winOnly` (`deficiency_in(..., Some(&o), ...)`). -/
def occSlot (winOnly : Bool) (u : U) (h : H) (e : E) : Prop :=
  slotIn G winOnly (occLfp G winOnly).1 (some (occLfp G winOnly).2) u h e

variable (G) in
/-- The most friend `u` can deal `e` through some relaxed slot under `(D, L)`. -/
noncomputable def bestUIn (winOnly : Bool) (D : Finset E) (L : Option (Finset U)) (e : E) (u : U) : ℕ :=
  open Classical in
  univ.sup fun h => if slotIn G winOnly D L u h e then G.dmg u h e else 0

variable (G) in
/-- The most friend `u` can deal `e` through some `lfp`-relaxed slot. -/
noncomputable def bestU (winOnly : Bool) (e : E) (u : U) : ℕ :=
  bestUIn G winOnly (lfp G winOnly) none e u

variable (G) in
/-- The most friend `u` can deal `e` through some `occLfp`-relaxed slot. -/
noncomputable def occBestU (winOnly : Bool) (e : E) (u : U) : ℕ :=
  bestUIn G winOnly (occLfp G winOnly).1 (some (occLfp G winOnly).2) e u

theorem atk_slotIn {winOnly : Bool} (r : Run G winOnly) {D : Finset E} {L : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D) (hL : ∀ L', L = some L' → (occLfp G winOnly).2 ⊆ L')
    {u : U} {h : H} {e : E} (ha : r.atk u = some (h, e)) (hd : 0 < G.dmg u h e) :
    slotIn G winOnly D L u h e := by
  have hok := r.atk_ok u h e ha
  have hocc_snd := occLfp_sound r
  have hop : G.opens u h D = true :=
    G.opens_mono u h _ D (fun x hx => hD (hocc_snd.1 x (mem_filter.1 hx).1)) hok.2.2
  refine ⟨hok.2.1, hop, ?_, ?_, hd⟩
  · cases L with
    | none => trivial
    | some L' =>
      by_cases hho : h = G.orig u
      · exact Or.inl hho
      · obtain ⟨_, _, _, hw_all⟩ := r.atk_move_ok u h e ha hho
        exact Or.inr fun w hwo => hL L' rfl (hocc_snd.2 (hw_all w hwo).1)
  · cases hx : G.canExile u with
    | true =>
      simp only [ite_true]
      exact r.ex_not_committedStay u h e hx ha
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      exact r.atk_dest u h e hx ha

theorem atk_occSlot {winOnly : Bool} (r : Run G winOnly) {u : U} {h : H} {e : E}
    (ha : r.atk u = some (h, e)) (hd : 0 < G.dmg u h e) :
    occSlot G winOnly u h e :=
  atk_slotIn r Subset.rfl (fun _ h => by cases h; exact Subset.rfl) ha hd

theorem atk_slot {winOnly : Bool} (r : Run G winOnly) {u : U} {h : H} {e : E}
    (ha : r.atk u = some (h, e)) (hd : 0 < G.dmg u h e) :
    slot G winOnly u h e :=
  atk_slotIn r (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) ha hd

theorem dmg_le_bestUIn {winOnly : Bool} (r : Run G winOnly) {D : Finset E} {L : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D) (hL : ∀ L', L = some L' → (occLfp G winOnly).2 ⊆ L')
    {u : U} {h : H} {e : E} (ha : r.atk u = some (h, e)) :
    G.dmg u h e ≤ bestUIn G winOnly D L e u := by
  classical
  rcases Nat.eq_zero_or_pos (G.dmg u h e) with h0 | hd
  · omega
  have hs := atk_slotIn r hD hL ha hd
  unfold bestUIn
  calc G.dmg u h e = (if slotIn G winOnly D L u h e then G.dmg u h e else 0) := by simp [hs]
    _ ≤ _ := Finset.le_sup (f := fun h => if slotIn G winOnly D L u h e then G.dmg u h e else 0) (mem_univ h)

theorem dmg_le_bestU {winOnly : Bool} (r : Run G winOnly) {u : U} {h : H} {e : E}
    (ha : r.atk u = some (h, e)) : G.dmg u h e ≤ bestU G winOnly e u :=
  dmg_le_bestUIn r (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) ha

theorem need_le_attackersIn {winOnly : Bool} (r : Run G winOnly) {D : Finset E} {L : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D) (hL : ∀ L', L = some L' → (occLfp G winOnly).2 ⊆ L')
    {e : E} (he : e ∈ r.R) :
    G.need e ≤ ∑ u ∈ attackers r e, bestUIn G winOnly D L e u := by
  have hd := r.dmg_ok e he
  rw [sum_dealt_eq] at hd
  refine hd.trans (sum_le_sum fun u hu => ?_)
  obtain ⟨h, ha, _⟩ := attackers_hex r hu
  have : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
  rw [this]
  exact dmg_le_bestUIn r hD hL ha

theorem need_le_attackers {winOnly : Bool} (r : Run G winOnly) {e : E} (he : e ∈ r.R) :
    G.need e ≤ ∑ u ∈ attackers r e, bestU G winOnly e u :=
  need_le_attackersIn r (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) he

theorem attackers_disjoint {winOnly : Bool} (r : Run G winOnly) {e e' : E} (hne : e ≠ e') :
    Disjoint (attackers r e) (attackers r e') := by
  rw [Finset.disjoint_left]
  intro u hu hu'
  obtain ⟨h, ha, _⟩ := attackers_hex r hu
  obtain ⟨h', ha', _⟩ := attackers_hex r hu'
  rw [ha] at ha'
  exact hne (Prod.mk.inj (Option.some.inj ha')).2

/-- General exile-aware cover certificate parameterized over `(D, L)` (covering both `lfp` and `occLfp`). -/
theorem cover_bound_in {winOnly : Bool} (r : Run G winOnly) {D : Finset E} {L : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D) (hL : ∀ L', L = some L' → (occLfp G winOnly).2 ⊆ L')
    {T : Finset E} (hT : T ⊆ r.R) (m : E → ℕ)
    (hm : ∀ e ∈ T, ∀ S : Finset U, G.need e ≤ ∑ u ∈ S, bestUIn G winOnly D L e u → m e ≤ S.card)
    (A : Finset U) (B : Finset H)
    (hcov : ∀ e ∈ T, ∀ u h, slotIn G winOnly D L u h e →
      if G.canExile u = true then u ∈ A else (u ∈ A ∨ h ∈ B)) :
    ∑ e ∈ T, m e ≤ A.card + B.card := by
  classical
  let W := T.biUnion (attackers r)
  have h1 : ∑ e ∈ T, m e ≤ W.card := by
    rw [card_biUnion (fun e _ e' _ hne => attackers_disjoint r hne)]
    exact sum_le_sum fun e he => hm e he _ (need_le_attackersIn r hD hL (hT he))
  have h2 : (W.filter fun u => u ∉ A).card ≤ B.card := by
    rcases (W.filter fun u => u ∉ A).eq_empty_or_nonempty with h0 | ⟨u0, hu0⟩
    · rw [h0]; exact Nat.zero_le _
    obtain ⟨e0, -, hu0e⟩ := mem_biUnion.1 (mem_filter.1 hu0).1
    obtain ⟨h0, -, -⟩ := attackers_hex r hu0e
    let hx : U → H := fun u => match r.atk u with | some (h, _) => h | none => h0
    apply card_le_card_of_injOn hx
    · intro u hu
      rw [coe_filter] at hu
      obtain ⟨hw, hnA⟩ := hu
      obtain ⟨e, he, hue⟩ := mem_biUnion.1 hw
      obtain ⟨h, ha, hd⟩ := attackers_hex r hue
      have hs := atk_slotIn r hD hL ha hd
      have hc := hcov e he u h hs
      have hnx : G.canExile u = false := by
        cases hex : G.canExile u with
        | true => simp [hex] at hc; exact absurd hc hnA
        | false => rfl
      simp only [hnx, Bool.false_eq_true, ite_false] at hc
      have : hx u = h := by simp only [hx, ha]
      rw [this]
      exact hc.resolve_left hnA
    · intro u hu v hv huv
      rw [coe_filter] at hu hv
      obtain ⟨e, he, hue⟩ := mem_biUnion.1 hu.1
      obtain ⟨e', he', hve⟩ := mem_biUnion.1 hv.1
      obtain ⟨h, ha, hd⟩ := attackers_hex r hue
      obtain ⟨h', ha', hd'⟩ := attackers_hex r hve
      have hcu := hcov e he u h (atk_slotIn r hD hL ha hd)
      have hcv := hcov e' he' v h' (atk_slotIn r hD hL ha' hd')
      have hunx : G.canExile u = false := by
        cases hex : G.canExile u with
        | true => simp [hex] at hcu; exact absurd hcu hu.2
        | false => rfl
      have hvnx : G.canExile v = false := by
        cases hex : G.canExile v with
        | true => simp [hex] at hcv; exact absurd hcv hv.2
        | false => rfl
      simp only [hx, ha, ha'] at huv
      subst huv
      exact r.nonEx_hex_inj u v h e e' hunx hvnx ha ha'
  have h3 : (W.filter fun u => u ∈ A).card ≤ A.card := card_le_card (fun u hu => (mem_filter.1 hu).2)
  have h4 := card_filter_add_card_filter_not (s := W) (fun u => u ∈ A)
  omega

/-- **The exile-aware cover certificate** (`Reason::Deficient`, `lfp` slots, both `allowExile = false` and `true`,
and both normal and `win_only`). -/
theorem cover_bound {winOnly : Bool} (r : Run G winOnly) {T : Finset E} (hT : T ⊆ r.R) (m : E → ℕ)
    (hm : ∀ e ∈ T, ∀ S : Finset U, G.need e ≤ ∑ u ∈ S, bestU G winOnly e u → m e ≤ S.card)
    (A : Finset U) (B : Finset H)
    (hcov : ∀ e ∈ T, ∀ u h, slot G winOnly u h e →
      if G.canExile u = true then u ∈ A else (u ∈ A ∨ h ∈ B)) :
    ∑ e ∈ T, m e ≤ A.card + B.card :=
  cover_bound_in r (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) hT m hm A B hcov

/-- **The occupancy-tightened exile-aware cover certificate** (`Reason::Deficient` with `Some(&o)`). -/
theorem occ_cover_bound {winOnly : Bool} (r : Run G winOnly) {T : Finset E} (hT : T ⊆ r.R) (m : E → ℕ)
    (hm : ∀ e ∈ T, ∀ S : Finset U, G.need e ≤ ∑ u ∈ S, occBestU G winOnly e u → m e ≤ S.card)
    (A : Finset U) (B : Finset H)
    (hcov : ∀ e ∈ T, ∀ u h, occSlot G winOnly u h e →
      if G.canExile u = true then u ∈ A else (u ∈ A ∨ h ∈ B)) :
    ∑ e ∈ T, m e ≤ A.card + B.card :=
  cover_bound_in r Subset.rfl (fun _ h => by cases h; exact Subset.rfl) hT m hm A B hcov

/-- General exile-aware Hall damage bound parameterized over `(D, L)`. -/
theorem hall_bound_in {winOnly : Bool} (r : Run G winOnly) {D : Finset E} {L : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D) (hL : ∀ L', L = some L' → (occLfp G winOnly).2 ⊆ L')
    {T : Finset E} (hT : T ⊆ r.R) :
    ∑ e ∈ T, G.need e ≤ ∑ u, T.sup fun e => bestUIn G winOnly D L e u := by
  calc ∑ e ∈ T, G.need e ≤ ∑ e ∈ T, ∑ u, dealt G r.atk u e := sum_le_sum fun e he => r.dmg_ok e (hT he)
    _ = ∑ u, ∑ e ∈ T, dealt G r.atk u e := sum_comm
    _ ≤ ∑ u, T.sup fun e => bestUIn G winOnly D L e u := by
      apply sum_le_sum
      intro u _
      unfold dealt
      cases ha : r.atk u with
      | none => simp
      | some p =>
        obtain ⟨h, e0⟩ := p
        simp only
        by_cases h0 : e0 ∈ T
        · have hsum : ∑ e ∈ T, (if e0 = e then G.dmg u h e else 0) = G.dmg u h e0 := by
            rw [Finset.sum_eq_single e0]
            · simp
            · intro b _ hbe; simp [Ne.symm hbe]
            · intro hne; exact absurd h0 hne
          rw [hsum]
          exact (dmg_le_bestUIn r hD hL ha).trans
            (Finset.le_sup (f := fun e => bestUIn G winOnly D L e u) h0)
        · have hsum : ∑ e ∈ T, (if e0 = e then G.dmg u h e else 0) = 0 :=
            Finset.sum_eq_zero fun b hb => by
              have hne : e0 ≠ b := fun h => h0 (h ▸ hb)
              simp [hne]
          rw [hsum]
          exact Nat.zero_le _

/-- **The exile-aware damage bound** (`Reason::Hall`, `lfp` slots, both normal and `win_only`). -/
theorem hall_bound {winOnly : Bool} (r : Run G winOnly) {T : Finset E} (hT : T ⊆ r.R) :
    ∑ e ∈ T, G.need e ≤ ∑ u, T.sup fun e => bestU G winOnly e u :=
  hall_bound_in r (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) hT

/-- **The occupancy-tightened exile-aware damage bound** (`Reason::Hall` with `Some(&o)`). -/
theorem occ_hall_bound {winOnly : Bool} (r : Run G winOnly) {T : Finset E} (hT : T ⊆ r.R) :
    ∑ e ∈ T, G.need e ≤ ∑ u, T.sup fun e => occBestU G winOnly e u :=
  hall_bound_in r Subset.rfl (fun _ h => by cases h; exact Subset.rfl) hT

/-- Operational-trace `Reason::Deficient` rejection (with `occSlot`). -/
theorem trace_infeasible_of_occ_cover {winOnly : Bool} {T : Finset E}
    (hT : ∀ l, TraceOK G (turnStart G) l → TurnValid G winOnly (stateAt G (turnStart G) l l.length) →
      T ⊆ (stateAt G (turnStart G) l l.length).dead)
    (m : E → ℕ)
    (hm : ∀ e ∈ T, ∀ S : Finset U, G.need e ≤ ∑ u ∈ S, occBestU G winOnly e u → m e ≤ S.card)
    (A : Finset U) (B : Finset H)
    (hcov : ∀ e ∈ T, ∀ u h, occSlot G winOnly u h e →
      if G.canExile u = true then u ∈ A else (u ∈ A ∨ h ∈ B))
    (hdef : A.card + B.card < ∑ e ∈ T, m e) :
    ¬ TraceFeasible G winOnly := by
  rintro ⟨l, htr, hval⟩
  have hle := occ_cover_bound (run_of_trace G htr hval) (hT l htr hval) m hm A B hcov
  omega

/-- Operational-trace `Reason::Hall` rejection (with `occSlot`). -/
theorem trace_infeasible_of_occ_hall {winOnly : Bool} {T : Finset E}
    (hT : ∀ l, TraceOK G (turnStart G) l → TurnValid G winOnly (stateAt G (turnStart G) l l.length) →
      T ⊆ (stateAt G (turnStart G) l l.length).dead)
    (hhall : (∑ u, T.sup fun e => occBestU G winOnly e u) < ∑ e ∈ T, G.need e) :
    ¬ TraceFeasible G winOnly := by
  rintro ⟨l, htr, hval⟩
  have hle := occ_hall_bound (run_of_trace G htr hval) (hT l htr hval)
  omega

/-! ### Implied removals -/

/-- The node with `x` also committed to stay. -/
def Geo.withStay (G : Geo U E H) (x : E) : Geo U E H :=
  { G with stay := fun e => if e = x then true else G.stay e }

/-- A run that leaves `x` standing is a run of the node with `x` committed to stay. -/
def Run.toStay {winOnly : Bool} (r : Run G winOnly) {x : E} (hx : x ∉ r.R) :
    Run (G.withStay x) winOnly where
  R := r.R
  rank := r.rank
  atk := r.atk
  nonEx_hex_inj := r.nonEx_hex_inj
  stay_h_excl := r.stay_h_excl
  ex_not_committedStay := r.ex_not_committedStay
  atk_ok := r.atk_ok
  atk_dest := r.atk_dest
  atk_fin_ok := r.atk_fin_ok
  dmg_ok := r.dmg_ok
  stay_ok e he := by
    have hne : e ≠ x := fun h => hx (h ▸ he)
    simp [Geo.withStay, hne, r.stay_ok e he]
  goal_ok := r.goal_ok
  dest_ok := r.dest_ok
  exile_commit_ok := r.exile_commit_ok
  fin := r.fin
  fin_inj := r.fin_inj
  fin_opens := r.fin_opens
  fin_atk := r.fin_atk
  fin_dest := r.fin_dest
  left := r.left
  moveTime := r.moveTime
  left_ok := r.left_ok
  comm_left := r.comm_left
  atk_move_ok := r.atk_move_ok
  comm_move_ok := r.comm_move_ok
  relay_order := r.relay_order
  soft_order := r.soft_order

theorem implied_of_layers {winOnly : Bool} (r : Run G winOnly) {x e : E} (he : e ∈ r.R)
    (hout : e ∉ lfp (G.withStay x) winOnly) : x ∈ r.R := by
  by_contra hx
  exact hout (mem_lfp (r.toStay hx) e he)

theorem implied_of_mover (r : Run G false) {u : U} {h : H} {x : E} (hd : G.dest u = .at_ h)
    (hall : ∀ D ⊆ lfp G false, G.opens u h D = true → x ∈ D) : x ∈ r.R :=
  hall r.R (fun e he => mem_lfp r e he) (r.dest_ok rfl u h hd)

/-! ## Section 3: Hard/soft event graph (`ordered`) & `push_target` dominance/dedup (`blocker_assignment`) -/

/-- A directed dependency graph with hard edges (`v` strictly after `u`) and soft edges (`v` at or after `u`),
matching `legal.rs::ordered`. -/
@[ext]
structure OrdGraph (V : Type) where
  hard : V → V → Prop
  soft : V → V → Prop

/-- A non-empty directed walk in `OrdGraph` tracking whether it has crossed at least one hard edge. -/
inductive Walk {V : Type} (g : OrdGraph V) : V → V → Bool → Prop
  | hardStep {u v} : g.hard u v → Walk g u v true
  | softStep {u v} : g.soft u v → Walk g u v false
  | hardCons {u v w b} : g.hard u v → Walk g v w b → Walk g u w true
  | softCons {u v w b} : g.soft u v → Walk g v w b → Walk g u w b

/-- If a timestamp function `time : V → ℕ` satisfies `g.hard u v → time v < time u` and
`g.soft u v → time v ≤ time u`, then every walk decreases `time` (strictly when crossing a hard edge). -/
theorem walk_time {V : Type} {g : OrdGraph V} {time : V → ℕ}
    (hh : ∀ u v, g.hard u v → time v < time u)
    (hs : ∀ u v, g.soft u v → time v ≤ time u)
    {u v : V} {b : Bool} (w : Walk g u v b) :
    if b = true then time v < time u else time v ≤ time u := by
  induction w with
  | hardStep h => simpa using hh _ _ h
  | softStep h => simpa using hs _ _ h
  | hardCons h _ ih =>
    have h1 := hh _ _ h
    simp only [ite_true]
    split_ifs at ih <;> omega
  | softCons h _ ih =>
    have h1 := hs _ _ h
    split_ifs at ih ⊢ <;> omega

/-- **Soundness of `legal.rs::ordered` (including the relay hard edge `move(p) -> move(r)`)**:
any dependency graph respected by step timestamps has NO closed walk containing a hard edge. -/
theorem no_hard_cycle {V : Type} {g : OrdGraph V} {time : V → ℕ}
    (hh : ∀ u v, g.hard u v → time v < time u)
    (hs : ∀ u v, g.soft u v → time v ≤ time u) :
    ∀ v, ¬ Walk g v v true := by
  intro v hw
  have := walk_time hh hs hw
  simp at this

/-- Graph lemma powering `ex_dom`: if vertex `x` has out-degree 0 in `g'` (`∀ w, ¬ g'.hard x w ∧ ¬ g'.soft x w`),
and every edge of `g'` NOT ending at `x` is already an edge of `g`, then `g'` has no hard cycle whenever `g`
has no hard cycle! -/
theorem no_hard_cycle_of_outdeg_zero {V : Type} {g g' : OrdGraph V} (x : V)
    (h0 : ∀ w, ¬ g'.hard x w ∧ ¬ g'.soft x w)
    (hsub_h : ∀ u v, u ≠ x → v ≠ x → g'.hard u v → g.hard u v)
    (hsub_s : ∀ u v, u ≠ x → v ≠ x → g'.soft u v → g.soft u v)
    (hacyc : ∀ v, ¬ Walk g v v true) :
    ∀ v, ¬ Walk g' v v true := by
  -- Any walk in `g'` that ends at `v ≠ x` never touches `x`, hence lifts to `g`.
  have lift : ∀ {u v : V} {b : Bool}, Walk g' u v b → v ≠ x → Walk g u v b := by
    intro u v b hw hvx
    induction hw with
    | @hardStep a c h =>
      have hax : a ≠ x := fun he => (h0 c).1 (he ▸ h)
      exact Walk.hardStep (hsub_h a c hax hvx h)
    | @softStep a c h =>
      have hax : a ≠ x := fun he => (h0 c).2 (he ▸ h)
      exact Walk.softStep (hsub_s a c hax hvx h)
    | @hardCons a c d b' h hw' ih =>
      have hax : a ≠ x := fun he => (h0 c).1 (he ▸ h)
      have hcx : c ≠ x := by
        intro he; subst he
        cases hw' with
        | hardStep h' => exact (h0 _).1 h'
        | softStep h' => exact (h0 _).2 h'
        | hardCons h' _ => exact (h0 _).1 h'
        | softCons h' _ => exact (h0 _).2 h'
      exact Walk.hardCons (hsub_h a c hax hcx h) (ih hvx)
    | @softCons a c d b' h hw' ih =>
      have hax : a ≠ x := fun he => (h0 c).2 (he ▸ h)
      have hcx : c ≠ x := by
        intro he; subst he
        cases hw' with
        | hardStep h' => exact (h0 _).1 h'
        | softStep h' => exact (h0 _).2 h'
        | hardCons h' _ => exact (h0 _).1 h'
        | softCons h' _ => exact (h0 _).2 h'
      exact Walk.softCons (hsub_s a c hax hcx h) (ih hvx)
  intro v hw
  by_cases hvx : v = x
  · subst hvx
    cases hw with
    | hardStep h => exact (h0 _).1 h
    | hardCons h _ => exact (h0 _).1 h
    | softCons h _ => exact (h0 _).2 h
  · exact hacyc v (lift hw hvx)

/-! ### `blocker_assignment` (`BlockerAssign`), `ex_dom_sound`, and `free_hex_dedup_sound` -/

variable (G) in
/-- The event graph constructed by `legal.rs::ordered` from a blocker-assignment choice
`(atk, blk)` (where `blk u` is the chosen blocker set for `u`'s attack move when `h ≠ orig u`).
Vertices are `E ⊕ U` (`inl e` = removal of `e`, `inr f` = move of `f`). -/
def assignGraph (winOnly : Bool) (atk : U → Option (H × E)) (blk : U → Finset E)
    (commBlk : U → Finset E) : OrdGraph (E ⊕ U) where
  hard v w :=
    -- Target `e` needs its moving attackers' moves (`g[e].0 |= bit(ne + f)`)
    (∃ e f h, v = .inl e ∧ w = .inr f ∧ atk f = some (h, e) ∧ h ≠ G.orig f) ∨
    -- Moving attacker `f` needs its chosen blocker enemies removed (`g[ne + f].0 |= ev(b)`)
    (∃ f h e x, v = .inr f ∧ w = .inl x ∧ atk f = some (h, e) ∧ h ≠ G.orig f ∧ x ∈ blk f) ∨
    -- Non-attacking committed mover `f` (when `!winOnly`) needs its certain blockers removed
    (winOnly = false ∧ ∃ f c x, v = .inr f ∧ w = .inl x ∧ atk f = none ∧
      G.dest f = .at_ c ∧ c ≠ G.orig f ∧ x ∈ commBlk f) ∨
    -- Relay hard edge (`legal.rs:2995-3004`): non-exilable mover `p` onto `h` needs exilable relay `r` on `h`
    (∃ p r h e, v = .inr p ∧ w = .inr r ∧ p ≠ r ∧ G.canExile p = false ∧ G.canExile r = true ∧
      atk r = some (h, e) ∧ h ≠ G.orig r ∧
      ((∃ e', atk p = some (h, e') ∧ h ≠ G.orig p) ∨
       (winOnly = false ∧ atk p = none ∧ G.dest p = .at_ h ∧ h ≠ G.orig p)))
  soft v w :=
    -- Move of `f` onto `orig g` (where `g ≠ f` also moves) softly waits for `g`'s move
    ∃ f g h, v = .inr f ∧ w = .inr g ∧ f ≠ g ∧ h = G.orig g ∧
      ((∃ e, atk f = some (h, e) ∧ h ≠ G.orig f) ∨
       (winOnly = false ∧ atk f = none ∧ G.dest f = .at_ h ∧ h ≠ G.orig f)) ∧
      ((∃ h' e', atk g = some (h', e') ∧ h' ≠ G.orig g) ∨
       (winOnly = false ∧ atk g = none ∧ ∃ c', G.dest g = .at_ c' ∧ c' ≠ G.orig g))

variable (G) in
/-- Concrete certain-blocker set of committed mover `f` (`legal.rs:2976`): enemies present in EVERY
opening set `D ⊆ D_all` for `f`'s committed destination `c ≠ orig f` (empty if none exist or not a mover). -/
noncomputable def commBlk (D_all : Finset E) (f : U) : Finset E :=
  open Classical in
  match G.dest f with
  | .at_ c =>
    if c ≠ G.orig f ∧ ∃ D ⊆ D_all, G.opens f c D = true then
      univ.filter fun x => ∀ D ⊆ D_all, G.opens f c D = true → x ∈ D
    else ∅
  | _ => ∅

variable (G) in
/-- A feasible solution to `legal::blocker_assignment` for target set `T` under open-enemy bound `D_all`
and optional occupancy set `L_occ`, with `commBlk` concretely fixed to `commBlk G D_all` (NOT a free parameter!). -/
structure BlockerAssign (winOnly : Bool) (D_all : Finset E) (L_occ : Option (Finset U)) (T : Finset E) where
  atk : U → Option (H × E)
  blk : U → Finset E
  nonEx_hex_inj : ∀ u v h e e', G.canExile u = false → G.canExile v = false →
    atk u = some (h, e) → atk v = some (h, e') → u = v
  stay_h_excl : ∀ u v e e', G.canExile u = false →
    atk u = some (G.orig u, e) → atk v = some (G.orig u, e') → v = u
  slot_ok : ∀ u h e, atk u = some (h, e) →
    slotIn G winOnly D_all L_occ u h e ∧ (h ≠ G.orig u → G.opens u h (blk u) = true ∧ blk u ⊆ D_all)
  enough : ∀ e ∈ T, G.need e ≤ ∑ u, dealt G atk u e
  ordered_ok : ∀ v, ¬ Walk (assignGraph G winOnly atk blk (commBlk G D_all)) v v true
  fin : U → H
  fin_inj : winOnly = false → ∀ u v, G.canExile u = false → G.canExile v = false → fin u = fin v → u = v
  fin_ok : winOnly = false → ∀ u, G.canExile u = false →
    G.opens u (fin u) D_all = true ∧ ∀ v, G.dest v = .at_ (fin u) → v = u
  fin_atk : winOnly = false → ∀ u h e, G.canExile u = false → atk u = some (h, e) → fin u = h

/-- **Concrete `BlockerAssign` construction from any `Run`** (instantiating `no_hard_cycle` on real trace
timestamps `r.rank` / `r.moveTime`, with concrete `commBlk G D_all`). -/
noncomputable def blockerAssign_of_run {winOnly : Bool} (r : Run G winOnly)
    {D_all : Finset E} {L_occ : Option (Finset U)}
    (hD : (occLfp G winOnly).1 ⊆ D_all) (hL : ∀ L', L_occ = some L' → (occLfp G winOnly).2 ⊆ L')
    {T : Finset E} (hT : T ⊆ r.R) :
    BlockerAssign G winOnly D_all L_occ T := by
  classical
  let atk : U → Option (H × E) := fun u =>
    match r.atk u with
    | some (h, e) => if e ∈ T ∧ 0 < G.dmg u h e then some (h, e) else none
    | none => none
  let blk : U → Finset E := fun u => r.R.filter fun x => r.rank x < r.moveTime u
  have hatk_imp : ∀ u h e, atk u = some (h, e) → r.atk u = some (h, e) ∧ e ∈ T ∧ 0 < G.dmg u h e := by
    intro u h e hu
    cases ha : r.atk u with
    | none => simp [atk, ha] at hu
    | some p =>
      obtain ⟨h1, e1⟩ := p
      simp only [atk, ha] at hu
      split_ifs at hu with hc
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      exact ⟨rfl, hc.1, hc.2⟩
  let time : E ⊕ U → ℕ
    | .inl e => r.rank e
    | .inr f => r.moveTime f
  have hhard_time : ∀ v w, (assignGraph G winOnly atk blk (commBlk G D_all)).hard v w → time w < time v := by
    intro v w hE
    rcases hE with ⟨e, f, h, rfl, rfl, hf, hne⟩ |
                   ⟨f, h, e, x, rfl, rfl, hf, hne, hx⟩ |
                   ⟨hw0, f, c, x, rfl, rfl, _, hdf, hne, hx⟩ |
                   ⟨p, r', h, e, rfl, rfl, hpr, hnx_p, hex_r, hr', hne_r, hp⟩
    · exact (r.atk_move_ok f h e (hatk_imp f h e hf).1 hne).2.1
    · exact (mem_filter.1 hx).2
    · subst hw0
      have hD0_sub : r.R.filter (fun y => r.rank y < r.moveTime f) ⊆ D_all := fun y hy =>
        hD ((occLfp_sound r).1 y (mem_filter.1 hy).1)
      have hopen0 := r.comm_move_ok rfl f c hdf hne
      have hex0 : ∃ D ⊆ D_all, G.opens f c D = true := ⟨_, hD0_sub, hopen0⟩
      have hx' : x ∈ univ.filter (fun z => ∀ D ⊆ D_all, G.opens f c D = true → z ∈ D) := by
        simpa [commBlk, hdf, hne, hex0] using hx
      exact (mem_filter.1 ((mem_filter.1 hx').2 _ hD0_sub hopen0)).2
    · have hr'_orig := (hatk_imp r' h e hr').1
      have hp' : (∃ e', r.atk p = some (h, e') ∧ h ≠ G.orig p) ∨
          (winOnly = false ∧ G.dest p = .at_ h ∧ h ≠ G.orig p) := by
        rcases hp with ⟨e', hap, hnp⟩ | ⟨hw0, _, hdp, hnp⟩
        · exact Or.inl ⟨e', (hatk_imp p h e' hap).1, hnp⟩
        · exact Or.inr ⟨hw0, hdp, hnp⟩
      exact r.relay_order p r' h e hpr hnx_p hex_r hr'_orig hne_r hp'
  have hsoft_time : ∀ v w, (assignGraph G winOnly atk blk (commBlk G D_all)).soft v w → time w ≤ time v := by
    intro v w hE
    obtain ⟨f, g, h, rfl, rfl, hfg, hhg, hf, hg⟩ := hE
    have hf' : (∃ e, r.atk f = some (h, e) ∧ h ≠ G.orig f) ∨
        (winOnly = false ∧ G.dest f = .at_ h ∧ h ≠ G.orig f) := by
      rcases hf with ⟨e, haf, hnf⟩ | ⟨hw0, _, hdf, hnf⟩
      · exact Or.inl ⟨e, (hatk_imp f h e haf).1, hnf⟩
      · exact Or.inr ⟨hw0, hdf, hnf⟩
    have hg' : (∃ h' e', r.atk g = some (h', e') ∧ h' ≠ G.orig g) ∨
        (winOnly = false ∧ ∃ c', G.dest g = .at_ c' ∧ c' ≠ G.orig g) := by
      rcases hg with ⟨h', e', hag, hng⟩ | ⟨hw0, _, c', hdg, hng⟩
      · exact Or.inl ⟨h', e', (hatk_imp g h' e' hag).1, hng⟩
      · exact Or.inr ⟨hw0, c', hdg, hng⟩
    exact r.soft_order f g h hfg hhg hf' hg'
  refine
    { atk := atk
      blk := blk
      nonEx_hex_inj := fun u v h e e' hunx hvnx hu hv =>
        r.nonEx_hex_inj u v h e e' hunx hvnx (hatk_imp u h e hu).1 (hatk_imp v h e' hv).1
      stay_h_excl := fun u v e e' hunx hu hv =>
        r.stay_h_excl u v e e' hunx (hatk_imp u _ e hu).1 (hatk_imp v _ e' hv).1
      slot_ok := fun u h e hu => by
        obtain ⟨ha, _, hpos⟩ := hatk_imp u h e hu
        refine ⟨atk_slotIn r hD hL ha hpos, fun hne => ?_⟩
        exact ⟨(r.atk_move_ok u h e ha hne).2.2.1,
          fun x hx => hD ((occLfp_sound r).1 x (mem_filter.1 hx).1)⟩
      enough := fun e he => by
        refine (r.dmg_ok e (hT he)).trans (sum_le_sum fun u _ => ?_)
        unfold dealt
        cases ha : r.atk u with
        | none => simp [atk, ha]
        | some p =>
          obtain ⟨h1, e1⟩ := p
          by_cases hc : e1 ∈ T ∧ 0 < G.dmg u h1 e1
          · simp [atk, ha, hc]
          · by_cases he1 : e1 = e
            · subst he1
              have : G.dmg u h1 e1 = 0 := by
                by_contra h0; exact hc ⟨he, Nat.pos_of_ne_zero h0⟩
              simp [atk, ha, this]
            · simp [atk, ha, hc, he1]
      ordered_ok := no_hard_cycle hhard_time hsoft_time
      fin := r.fin
      fin_inj := r.fin_inj
      fin_ok := fun hw0 u hunx => by
        subst hw0
        refine ⟨G.opens_mono u _ _ D_all (fun x hx => hD ((occLfp_sound r).1 x hx))
          (r.fin_opens rfl u hunx), fun v hv => ?_⟩
        have hvnx : G.canExile v = false := by simp [Geo.canExile, Minions.canExileUnit, hv]
        exact r.fin_inj rfl v u hvnx hunx (r.fin_dest rfl v _ hv)
      fin_atk := fun hw0 u h e hunx hu => r.fin_atk hw0 u h e hunx (hatk_imp u h e hu).1 }

/-- **Operational-trace `BlockerAssign` bridge (`TraceOK ∧ TurnValid → BlockerAssign`)** with `occLfp`
and concrete `commBlk`. -/
noncomputable def blockerAssign_of_trace {winOnly : Bool} {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l)
    (hval : TurnValid G winOnly (stateAt G (turnStart G) l l.length))
    {T : Finset E} (hT : T ⊆ (stateAt G (turnStart G) l l.length).dead) :
    BlockerAssign G winOnly (occLfp G winOnly).1 (some (occLfp G winOnly).2) T :=
  blockerAssign_of_run (run_of_trace G htr hval) Subset.rfl (fun _ h => by cases h; exact Subset.rfl) hT

/-- **Operational-trace `BlockerAssign` bridge** with `lfp` (`occ = None`). -/
noncomputable def blockerAssign_of_trace_lfp {winOnly : Bool} {l : List (TurnAct U E H)}
    (htr : TraceOK G (turnStart G) l)
    (hval : TurnValid G winOnly (stateAt G (turnStart G) l l.length))
    {T : Finset E} (hT : T ⊆ (stateAt G (turnStart G) l l.length).dead) :
    BlockerAssign G winOnly (lfp G winOnly) none T :=
  blockerAssign_of_run (run_of_trace G htr hval) (occLfp_sub_lfp G winOnly) (fun _ h => by cases h) hT

/-- **Soundness of `Reason::NoBlockerAssignment`** (operational trace level, both normal and `win_only`,
with `occLfp` and concrete `commBlk`). -/
theorem trace_infeasible_of_no_blockerAssign {winOnly : Bool} {T : Finset E}
    (hT : ∀ l, TraceOK G (turnStart G) l → TurnValid G winOnly (stateAt G (turnStart G) l l.length) →
      T ⊆ (stateAt G (turnStart G) l l.length).dead)
    (h : IsEmpty (BlockerAssign G winOnly (occLfp G winOnly).1 (some (occLfp G winOnly).2) T)) :
    ¬ TraceFeasible G winOnly :=
  fun ⟨l, htr, hval⟩ => h.false (blockerAssign_of_trace htr hval (hT l htr hval))

/-- **Soundness of `legal.rs::win_disproved`** (`:3295-3300`, operational trace level):
if for every enemy necromancer `n`, EITHER `n ∉ (occLfp G true).1` OR `BlockerAssign` for `{n}` under
`occLfp G true` is empty, then NO legal mid-turn necromancer-win trace (`TraceOK ∧ TurnValid true`) exists! -/
theorem win_disproved_sound
    (h : ∀ n, G.enemyNecro n = true →
      n ∉ (occLfp G true).1 ∨
      IsEmpty (BlockerAssign G true (occLfp G true).1 (some (occLfp G true).2) {n})) :
    ¬ TraceFeasible G true := by
  rintro ⟨l, htr, hval⟩
  have ⟨n, hn_dead, hnec⟩ := hval
  rcases h n hnec with hnot | hempty
  · exact hnot ((occLfp_sound (run_of_trace G htr hval)).1 n hn_dead)
  · exact hempty.false (blockerAssign_of_trace htr hval (singleton_subset_iff.2 hn_dead))

private theorem occHexOpen_opt_of_free (L_occ : Option (Finset U)) (u : U) (h : H)
    (hfree : h = G.orig u ∨ ∀ w, G.orig w ≠ h) :
    match L_occ with | none => True | some L' => occHexOpen G L' u h := by
  cases L_occ with
  | none => trivial
  | some _ => exact hfree.imp id fun hno w hwo => absurd hwo (hno w)

/-- **Soundness of `push_target`'s `ex_dom` (out-degree-0 dominance for exilable friends, `legal.rs:2819-2834`)**:
If an exilable friend `f` has a blocker-free positive-damage slot `(f, h₀)` on `e₀` with
`h₀ = orig f ∨ ∀ w, orig w ≠ h₀`, `¬ committedStay h₀`, `G.attacksFrom winOnly f h₀ = true`, and
`G.opens f h₀ ∅ = true`, then replacing ANY chosen slot `(f, h, b)` of `f` on `e₀` in a valid
`BlockerAssign` with `(f, h₀, ∅)` preserves `BlockerAssign` — with NO external damage hypothesis
(damage equality `G.dmg f h e₀ = G.dmg f h₀ e₀` follows from `Geo.dmg_uniform`). -/
theorem ex_dom_sound {winOnly : Bool} {D_all : Finset E} {L_occ : Option (Finset U)} {T : Finset E}
    (A : BlockerAssign G winOnly D_all L_occ T)
    {f : U} {h h₀ : H} {e₀ : E}
    (hf_ex : G.canExile f = true) (hatk : A.atk f = some (h, e₀))
    (h0_free : h₀ = G.orig f ∨ ∀ w, G.orig w ≠ h₀)
    (h0_ncs : ¬ G.committedStay h₀)
    (h0_af : G.attacksFrom winOnly f h₀ = true)
    (h0_open : G.opens f h₀ ∅ = true)
    (h0_pos : 0 < G.dmg f h₀ e₀) :
    Nonempty (BlockerAssign G winOnly D_all L_occ T) := by
  have h0_dmg : G.dmg f h e₀ = G.dmg f h₀ e₀ :=
    G.dmg_uniform f h h₀ e₀ (A.slot_ok f h e₀ hatk).1.2.2.2.2 h0_pos
  let atk' : U → Option (H × E) := Function.update A.atk f (some (h₀, e₀))
  let blk' : U → Finset E := Function.update A.blk f ∅
  have hatk'_ne : ∀ u, u ≠ f → atk' u = A.atk u := fun u hu => Function.update_of_ne hu _ _
  have hblk'_ne : ∀ u, u ≠ f → blk' u = A.blk u := fun u hu => Function.update_of_ne hu _ _
  -- Vertex `Sum.inr f` has OUT-DEGREE ZERO in `assignGraph G winOnly atk' blk' (commBlk G D_all)`!
  have hout0 : ∀ w, ¬ (assignGraph G winOnly atk' blk' (commBlk G D_all)).hard (.inr f) w ∧
      ¬ (assignGraph G winOnly atk' blk' (commBlk G D_all)).soft (.inr f) w := by
    intro w
    constructor
    · rintro (⟨e, f', h', heq, _⟩ | ⟨f', h', e', x, heq, _, ha', _, hx⟩ |
              ⟨_, f', c, x, heq, _, ha', _⟩ | ⟨p, r, h', e', heq, _, _, hnx_p, _⟩)
      · cases heq
      · cases heq
        simp [blk'] at hx
      · cases heq
        simp [atk'] at ha'
      · cases heq
        simp [hf_ex] at hnx_p
    · rintro ⟨f', g, h', heq, _, hfg, hhg, hmv, _⟩
      cases heq
      rcases hmv with ⟨e', ha', hne_orig⟩ | ⟨_, ha', _⟩
      · simp only [atk', Function.update_self, Option.some.injEq, Prod.mk.injEq] at ha'
        obtain ⟨rfl, rfl⟩ := ha'
        rcases h0_free with rfl | hno
        · exact hne_orig rfl
        · exact hno g hhg.symm
      · simp [atk'] at ha'
  -- Every edge NOT incident to `Sum.inr f` in the new graph is already an edge of the old graph!
  have hsub_h : ∀ u v, u ≠ .inr f → v ≠ .inr f →
      (assignGraph G winOnly atk' blk' (commBlk G D_all)).hard u v →
      (assignGraph G winOnly A.atk A.blk (commBlk G D_all)).hard u v := by
    intro u v hu hv hE
    rcases hE with ⟨e, f', h', rfl, rfl, ha', hne⟩ |
                   ⟨f', h', e', x, rfl, rfl, ha', hne, hx⟩ |
                   ⟨hw0, f', c, x, rfl, rfl, ha', hd, hne, hx⟩ |
                   ⟨p, r, h', e', rfl, rfl, hpr, hnx_p, hex_r, ha', hne, hp⟩
    · have hff : f' ≠ f := fun h => hv (by rw [h])
      exact Or.inl ⟨e, f', h', rfl, rfl, by rwa [hatk'_ne f' hff] at ha', hne⟩
    · have hff : f' ≠ f := fun h => hu (by rw [h])
      exact Or.inr (Or.inl ⟨f', h', e', x, rfl, rfl, by rwa [hatk'_ne f' hff] at ha', hne,
        by rwa [hblk'_ne f' hff] at hx⟩)
    · have hff : f' ≠ f := fun h => hu (by rw [h])
      exact Or.inr (Or.inr (Or.inl ⟨hw0, f', c, x, rfl, rfl, by rwa [hatk'_ne f' hff] at ha', hd, hne, hx⟩))
    · have hpf : p ≠ f := fun h => hu (by rw [h])
      have hrf : r ≠ f := fun h => hv (by rw [h])
      refine Or.inr (Or.inr (Or.inr ⟨p, r, h', e', rfl, rfl, hpr, hnx_p, hex_r,
        by rwa [hatk'_ne r hrf] at ha', hne, ?_⟩))
      rcases hp with ⟨e'', hap, hnp⟩ | ⟨hw0, hap, hdp, hnp⟩
      · exact Or.inl ⟨e'', by rwa [hatk'_ne p hpf] at hap, hnp⟩
      · exact Or.inr ⟨hw0, by rwa [hatk'_ne p hpf] at hap, hdp, hnp⟩
  have hsub_s : ∀ u v, u ≠ .inr f → v ≠ .inr f →
      (assignGraph G winOnly atk' blk' (commBlk G D_all)).soft u v →
      (assignGraph G winOnly A.atk A.blk (commBlk G D_all)).soft u v := by
    intro u v hu hv hE
    obtain ⟨f', g, h', rfl, rfl, hfg, hhg, h1, h2⟩ := hE
    have hff : f' ≠ f := fun h => hu (by rw [h])
    have hgf : g ≠ f := fun h => hv (by rw [h])
    refine ⟨f', g, h', rfl, rfl, hfg, hhg, ?_, ?_⟩
    · rcases h1 with ⟨e', ha', hne⟩ | ⟨hw0, ha', hd, hne⟩
      · exact Or.inl ⟨e', by rwa [hatk'_ne f' hff] at ha', hne⟩
      · exact Or.inr ⟨hw0, by rwa [hatk'_ne f' hff] at ha', hd, hne⟩
    · rcases h2 with ⟨h'', e'', ha', hne⟩ | ⟨hw0, ha', c', hd, hne⟩
      · exact Or.inl ⟨h'', e'', by rwa [hatk'_ne g hgf] at ha', hne⟩
      · exact Or.inr ⟨hw0, by rwa [hatk'_ne g hgf] at ha', c', hd, hne⟩
  refine ⟨⟨atk', blk', ?_, ?_, ?_, ?_,
    no_hard_cycle_of_outdeg_zero (.inr f) hout0 hsub_h hsub_s A.ordered_ok,
    A.fin, A.fin_inj, A.fin_ok, ?_⟩⟩
  · -- nonEx_hex_inj (neither `u` nor `v` can be `f`)
    intro u v h' e1 e2 hunx hvnx hu hv
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    have hvf : v ≠ f := by rintro rfl; simp [hf_ex] at hvnx
    rw [hatk'_ne u huf] at hu; rw [hatk'_ne v hvf] at hv
    exact A.nonEx_hex_inj u v h' e1 e2 hunx hvnx hu hv
  · -- stay_h_excl (`u` is non-exilable so `u ≠ f`; if `v = f`, `h₀` cannot equal `orig u`!)
    intro u v e1 e2 hunx hu hv
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    rw [hatk'_ne u huf] at hu
    by_cases hvf : v = f
    · subst hvf
      simp only [atk', Function.update_self, Option.some.injEq, Prod.mk.injEq] at hv
      obtain ⟨h_eq, _⟩ := hv
      rcases h0_free with rfl | hno
      · exact absurd (G.orig_inj h_eq.symm) huf
      · exact absurd h_eq.symm (hno u)
    · rw [hatk'_ne v hvf] at hv
      exact A.stay_h_excl u v e1 e2 hunx hu hv
  · -- slot_ok
    intro u h' e' hu
    by_cases huf : u = f
    · subst huf
      simp only [atk', Function.update_self, Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      have hocc0 := occHexOpen_opt_of_free (G := G) L_occ u h₀ h0_free
      refine ⟨⟨h0_af, G.opens_mono u h₀ ∅ _ (empty_subset _) h0_open, hocc0,
        by simp [hf_ex, h0_ncs], h0_pos⟩,
        fun _ => ⟨by simpa [blk'] using h0_open, by simp [blk']⟩⟩
    · rw [hatk'_ne u huf] at hu
      simpa [hblk'_ne u huf] using A.slot_ok u h' e' hu
  · -- enough
    intro e he
    refine (A.enough e he).trans (sum_le_sum fun u _ => ?_)
    by_cases huf : u = f
    · subst huf
      unfold dealt
      simp only [atk', Function.update_self, hatk]
      split_ifs with he0
      · subst he0; omega
      · exact Nat.le_refl 0
    · simp [dealt, hatk'_ne u huf]
  · -- fin_atk (`u` is non-exilable so `u ≠ f`)
    intro hw0 u h' e' hunx hu
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    rw [hatk'_ne u huf] at hu
    exact A.fin_atk hw0 u h' e' hunx hu

/-- **Soundness of `push_target`'s free-hex dedup for exilable friends (`legal.rs:2835-2854`)**:
Suppose exilable `f` has two positive-damage hexes `h₁, h₂` on target `e₀` with the same opening on `A.blk f`,
neither in `committedStay`, neither any friend's origin (`∀ w, orig w ≠ h₁ ∧ orig w ≠ h₂`), and neither
reachable by any non-exilable mover. Then replacing `(f, h₂)` with `(f, h₁)` leaves the ENTIRE `assignGraph`
**IDENTICAL**, preserving `BlockerAssign` — with NO external damage-equality hypothesis (`Geo.dmg_uniform`
supplies `G.dmg f h₁ e₀ = G.dmg f h₂ e₀`). -/
theorem free_hex_dedup_sound {winOnly : Bool} {D_all : Finset E} {L_occ : Option (Finset U)} {T : Finset E}
    (A : BlockerAssign G winOnly D_all L_occ T)
    {f : U} {h₁ h₂ : H} {e₀ : E}
    (hf_ex : G.canExile f = true) (hatk : A.atk f = some (h₂, e₀))
    (h1_no_orig : ∀ w, G.orig w ≠ h₁) (h2_no_orig : ∀ w, G.orig w ≠ h₂)
    (h1_no_nonex_atk : ∀ p e', G.canExile p = false → A.atk p ≠ some (h₁, e'))
    (h2_no_nonex_atk : ∀ p e', G.canExile p = false → A.atk p ≠ some (h₂, e'))
    (h1_no_dest : ∀ p, G.dest p ≠ .at_ h₁) (h2_no_dest : ∀ p, G.dest p ≠ .at_ h₂)
    (h1_ncs : ¬ G.committedStay h₁)
    (h1_af : G.attacksFrom winOnly f h₁ = true)
    (h1_open : G.opens f h₁ (A.blk f) = true)
    (h1_pos : 0 < G.dmg f h₁ e₀) :
    Nonempty (BlockerAssign G winOnly D_all L_occ T) := by
  have hslot_orig := A.slot_ok f h₂ e₀ hatk
  have hdmg : G.dmg f h₁ e₀ = G.dmg f h₂ e₀ :=
    G.dmg_uniform f h₁ h₂ e₀ h1_pos hslot_orig.1.2.2.2.2
  let atk' : U → Option (H × E) := Function.update A.atk f (some (h₁, e₀))
  have hatk'_ne : ∀ u, u ≠ f → atk' u = A.atk u := fun u hu => Function.update_of_ne hu _ _
  have h1_ne_orig : h₁ ≠ G.orig f := fun h => h1_no_orig f h.symm
  have h2_ne_orig : h₂ ≠ G.orig f := fun h => h2_no_orig f h.symm
  -- The event graph is IDENTICAL after swapping `h₂` -> `h₁`!
  have hgraph_eq : assignGraph G winOnly atk' A.blk (commBlk G D_all) =
      assignGraph G winOnly A.atk A.blk (commBlk G D_all) := by
    have hhard : ∀ (a₁ a₂ : U → Option (H × E)) (v w : E ⊕ U),
        (∀ u, u ≠ f → a₁ u = a₂ u) →
        (∃ h_a, a₁ f = some (h_a, e₀) ∧ h_a ≠ G.orig f ∧ (∀ p e', G.canExile p = false → a₁ p ≠ some (h_a, e')) ∧ (∀ p, G.dest p ≠ .at_ h_a)) →
        (∃ h_b, a₂ f = some (h_b, e₀) ∧ h_b ≠ G.orig f) →
        (assignGraph G winOnly a₁ A.blk (commBlk G D_all)).hard v w →
        (assignGraph G winOnly a₂ A.blk (commBlk G D_all)).hard v w := by
      intro a₁ a₂ v w hne ⟨ha, haf, hane, ha_nx, ha_d⟩ ⟨hb, hbf, hbne⟩ hE
      rcases hE with ⟨e, f', h', rfl, rfl, h1, h2⟩ |
                     ⟨f', h', e', x, rfl, rfl, h1, h2, h3⟩ |
                     ⟨hw0, f', c, x, rfl, rfl, h1, h2, h3, h4⟩ |
                     ⟨p, r, h', e', rfl, rfl, hpr, hnx_p, hex_r, h1, h2, hp⟩
      · by_cases hff : f' = f
        · subst hff
          rw [haf] at h1; cases h1
          exact Or.inl ⟨e₀, f', hb, rfl, rfl, hbf, hbne⟩
        · exact Or.inl ⟨e, f', h', rfl, rfl, by rwa [hne f' hff] at h1, h2⟩
      · by_cases hff : f' = f
        · subst hff
          rw [haf] at h1; cases h1
          exact Or.inr (Or.inl ⟨f', hb, e₀, x, rfl, rfl, hbf, hbne, h3⟩)
        · exact Or.inr (Or.inl ⟨f', h', e', x, rfl, rfl, by rwa [hne f' hff] at h1, h2, h3⟩)
      · have hff : f' ≠ f := by rintro rfl; rw [haf] at h1; cases h1
        exact Or.inr (Or.inr (Or.inl ⟨hw0, f', c, x, rfl, rfl, by rwa [hne f' hff] at h1, h2, h3, h4⟩))
      · have hpf : p ≠ f := by rintro rfl; simp [hf_ex] at hnx_p
        by_cases hrf : r = f
        · subst hrf
          rw [haf] at h1; cases h1
          rcases hp with ⟨e'', hap, _⟩ | ⟨_, _, hdp, _⟩
          · exact absurd hap (ha_nx p e'' hnx_p)
          · exact absurd hdp (ha_d p)
        · refine Or.inr (Or.inr (Or.inr ⟨p, r, h', e', rfl, rfl, hpr, hnx_p, hex_r,
            by rwa [hne r hrf] at h1, h2, ?_⟩))
          rcases hp with ⟨e'', hap, hnp⟩ | ⟨hw0, hap, hdp, hnp⟩
          · exact Or.inl ⟨e'', by rwa [hne p hpf] at hap, hnp⟩
          · exact Or.inr ⟨hw0, by rwa [hne p hpf] at hap, hdp, hnp⟩
    have h1_nx' : ∀ p e', G.canExile p = false → atk' p ≠ some (h₁, e') := fun p e' hnx => by
      have hpf : p ≠ f := by rintro rfl; simp [hf_ex] at hnx
      rw [hatk'_ne p hpf]; exact h1_no_nonex_atk p e' hnx
    have hsoft : ∀ (a₁ a₂ : U → Option (H × E)) (v w : E ⊕ U),
        (∀ u, u ≠ f → a₁ u = a₂ u) →
        (∃ h_a, a₁ f = some (h_a, e₀) ∧ h_a ≠ G.orig f ∧ ∀ g, G.orig g ≠ h_a) →
        (∃ h_b, a₂ f = some (h_b, e₀) ∧ h_b ≠ G.orig f) →
        (assignGraph G winOnly a₁ A.blk (commBlk G D_all)).soft v w →
        (assignGraph G winOnly a₂ A.blk (commBlk G D_all)).soft v w := by
      intro a₁ a₂ v w hne ⟨ha, haf, hane, ha_no⟩ ⟨hb, hbf, hbne⟩ hE
      obtain ⟨f', g, h', rfl, rfl, hfg, hhg, h1, h2⟩ := hE
      have hff : f' ≠ f := by
        rintro rfl
        rcases h1 with ⟨e', ha', _⟩ | ⟨_, ha', _⟩
        · rw [haf] at ha'; cases ha'; exact ha_no g hhg.symm
        · rw [haf] at ha'; cases ha'
      refine ⟨f', g, h', rfl, rfl, hfg, hhg, ?_, ?_⟩
      · rcases h1 with ⟨e', ha', hne'⟩ | ⟨hw0, ha', hd, hne'⟩
        · exact Or.inl ⟨e', by rwa [hne f' hff] at ha', hne'⟩
        · exact Or.inr ⟨hw0, by rwa [hne f' hff] at ha', hd, hne'⟩
      · by_cases hgf : g = f
        · subst hgf
          exact Or.inl ⟨hb, e₀, hbf, hbne⟩
        · rcases h2 with ⟨h'', e'', ha', hne'⟩ | ⟨hw0, ha', c', hd, hne'⟩
          · exact Or.inl ⟨h'', e'', by rwa [hne g hgf] at ha', hne'⟩
          · exact Or.inr ⟨hw0, by rwa [hne g hgf] at ha', c', hd, hne'⟩
    ext v w
    · exact ⟨hhard atk' A.atk v w hatk'_ne ⟨h₁, by simp [atk'], h1_ne_orig, h1_nx', h1_no_dest⟩
          ⟨h₂, hatk, h2_ne_orig⟩,
        hhard A.atk atk' v w (fun u hu => (hatk'_ne u hu).symm)
          ⟨h₂, hatk, h2_ne_orig, h2_no_nonex_atk, h2_no_dest⟩ ⟨h₁, by simp [atk'], h1_ne_orig⟩⟩
    · exact ⟨hsoft atk' A.atk v w hatk'_ne ⟨h₁, by simp [atk'], h1_ne_orig, h1_no_orig⟩
          ⟨h₂, hatk, h2_ne_orig⟩,
        hsoft A.atk atk' v w (fun u hu => (hatk'_ne u hu).symm)
          ⟨h₂, hatk, h2_ne_orig, h2_no_orig⟩ ⟨h₁, by simp [atk'], h1_ne_orig⟩⟩
  refine ⟨⟨atk', A.blk, ?_, ?_, ?_, ?_, by rw [hgraph_eq]; exact A.ordered_ok,
    A.fin, A.fin_inj, A.fin_ok, ?_⟩⟩
  · intro u v h' e1 e2 hunx hvnx hu hv
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    have hvf : v ≠ f := by rintro rfl; simp [hf_ex] at hvnx
    rw [hatk'_ne u huf] at hu; rw [hatk'_ne v hvf] at hv
    exact A.nonEx_hex_inj u v h' e1 e2 hunx hvnx hu hv
  · intro u v e1 e2 hunx hu hv
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    rw [hatk'_ne u huf] at hu
    by_cases hvf : v = f
    · subst hvf
      simp only [atk', Function.update_self, Option.some.injEq, Prod.mk.injEq] at hv
      exact absurd hv.1.symm (h1_no_orig u)
    · rw [hatk'_ne v hvf] at hv
      exact A.stay_h_excl u v e1 e2 hunx hu hv
  · intro u h' e' hu
    by_cases huf : u = f
    · subst huf
      simp only [atk', Function.update_self, Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      have hsub : A.blk u ⊆ D_all := (hslot_orig.2 h2_ne_orig).2
      have hocc1 := occHexOpen_opt_of_free (G := G) L_occ u h₁ (Or.inr h1_no_orig)
      exact ⟨⟨h1_af, G.opens_mono u h₁ _ _ hsub h1_open, hocc1, by simp [hf_ex, h1_ncs], h1_pos⟩,
        fun _ => ⟨h1_open, hsub⟩⟩
    · rw [hatk'_ne u huf] at hu
      exact A.slot_ok u h' e' hu
  · intro e he
    refine (A.enough e he).trans (sum_le_sum fun u _ => ?_)
    by_cases huf : u = f
    · subst huf
      unfold dealt
      simp only [atk', Function.update_self, hatk]
      split_ifs with he0
      · subst he0; omega
      · exact Nat.le_refl 0
    · simp [dealt, hatk'_ne u huf]
  · intro hw0 u h' e' hunx hu
    have huf : u ≠ f := by rintro rfl; simp [hf_ex] at hunx
    rw [hatk'_ne u huf] at hu
    exact A.fin_atk hw0 u h' e' hunx hu

/-! ### Exile-aware relaxed assignment (`Assign` / `infeasible_of_no_assign`) -/

variable (G) in
/-- Relaxed assignment (`legal::relaxed_assignment`) with `allowExile`, `stay_h`, `committedStay`, and
`homes_ok` over non-exilable friends when `winOnly = false`. -/
structure Assign (winOnly : Bool) (T : Finset E) where
  atk : U → Option (H × E)
  nonEx_hex_inj : ∀ u v h e e', G.canExile u = false → G.canExile v = false →
    atk u = some (h, e) → atk v = some (h, e') → u = v
  stay_h_excl : ∀ u v e e', G.canExile u = false →
    atk u = some (G.orig u, e) → atk v = some (G.orig u, e') → v = u
  slot_ok : ∀ u h e, atk u = some (h, e) → e ∈ T ∧ slot G winOnly u h e
  enough : ∀ e ∈ T, G.need e ≤ ∑ u, dealt G atk u e
  fin : U → H
  fin_inj : winOnly = false → ∀ u v, G.canExile u = false → G.canExile v = false → fin u = fin v → u = v
  fin_ok : winOnly = false → ∀ u, G.canExile u = false →
    G.opens u (fin u) (lfp G false) = true ∧ ∀ v, G.dest v = .at_ (fin u) → v = u
  fin_atk : winOnly = false → ∀ u h e, G.canExile u = false → atk u = some (h, e) → fin u = h

/-- Every run restricts to a relaxed assignment for any set of enemies it removes (normal OR `win_only`). -/
def Run.assign {winOnly : Bool} (r : Run G winOnly) {T : Finset E} (hT : T ⊆ r.R) :
    Assign G winOnly T where
  atk u := match r.atk u with
    | some (h, e) => if e ∈ T ∧ 0 < G.dmg u h e then some (h, e) else none
    | none => none
  nonEx_hex_inj u v h e e' hunx hvnx hu hv := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      cases hb : r.atk v with
      | none => simp [hb] at hv
      | some q =>
        obtain ⟨h1, e1⟩ := p; obtain ⟨h2, e2⟩ := q
        simp only [ha, hb] at hu hv
        split_ifs at hu hv
        simp only [Option.some.injEq, Prod.mk.injEq] at hu hv
        obtain ⟨rfl, rfl⟩ := hu; obtain ⟨rfl, rfl⟩ := hv
        exact r.nonEx_hex_inj u v _ _ _ hunx hvnx ha hb
  stay_h_excl u v e e' hunx hu hv := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      cases hb : r.atk v with
      | none => simp [hb] at hv
      | some q =>
        obtain ⟨h1, e1⟩ := p; obtain ⟨h2, e2⟩ := q
        simp only [ha, hb] at hu hv
        split_ifs at hu hv
        simp only [Option.some.injEq, Prod.mk.injEq] at hu hv
        obtain ⟨rfl, rfl⟩ := hu; obtain ⟨rfl, rfl⟩ := hv
        exact r.stay_h_excl u v _ _ hunx ha hb
  slot_ok u h e hu := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      obtain ⟨h1, e1⟩ := p
      simp only [ha] at hu
      split_ifs at hu with hc
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      exact ⟨hc.1, atk_slot r ha hc.2⟩
  enough e he := by
    refine (r.dmg_ok e (hT he)).trans (sum_le_sum fun u _ => ?_)
    unfold dealt
    cases ha : r.atk u with
    | none => simp
    | some p =>
      obtain ⟨h1, e1⟩ := p
      by_cases hc : e1 ∈ T ∧ 0 < G.dmg u h1 e1
      · simp [hc, ha]
      · by_cases he1 : e1 = e
        · subst he1
          have : G.dmg u h1 e1 = 0 := by
            by_contra h0; exact hc ⟨he, Nat.pos_of_ne_zero h0⟩
          simp [this, ha]
        · simp [he1, ha]
  fin := r.fin
  fin_inj := r.fin_inj
  fin_ok hw0 u hunx := by
    subst hw0
    refine ⟨G.opens_mono u _ _ _ (fun e he => mem_lfp r e he) (r.fin_opens rfl u hunx), fun v hv => ?_⟩
    have hvnx : G.canExile v = false := by simp [Geo.canExile, Minions.canExileUnit, hv]
    exact r.fin_inj rfl v u hvnx hunx (r.fin_dest rfl v _ hv)
  fin_atk hw0 u h e hunx hu := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      obtain ⟨h1, e1⟩ := p
      simp only [ha] at hu
      split_ifs at hu
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      exact r.fin_atk hw0 u _ _ hunx ha

/-- Soundness of `Reason::NoAssignment` (for both `winOnly = false` and `winOnly = true`). -/
theorem infeasible_of_no_assign {winOnly : Bool} {T : Finset E}
    (hT : ∀ r : Run G winOnly, T ⊆ r.R) (h : IsEmpty (Assign G winOnly T)) :
    ¬ Feasible G winOnly := fun ⟨r⟩ => h.false (r.assign (hT r))

/-- Operational-trace soundness of `Reason::NoAssignment`. -/
theorem trace_infeasible_of_no_assign {winOnly : Bool} {T : Finset E}
    (hT : ∀ r : Run G winOnly, T ⊆ r.R) (h : IsEmpty (Assign G winOnly T)) :
    ¬ TraceFeasible G winOnly :=
  fun hf => infeasible_of_no_assign hT h (feasible_of_traceFeasible hf)

/-! ## Section 4: Updated polynomial running time (`decideCost_le`, zero-SAT budgets)

Matches the updated constants in `crates/games/minions/src/legal.rs`:
* `ASSIGN_BUDGET = 256` (up from 48)
* `GROUP_NODES = 512` (up from 256)
* `RELAXED_BUDGET = 16384` (up from 4096)
* `COMMIT_RETRIES = 8` (multi-path committed-mover blocker combinations in `construct_in`)
* `CONSTRUCT_PASSES = 3` (normal, layer order, and `exile_bystanders` 3rd pass when `allow_exile`)
Still strictly polynomial: `decideCost N F E ≤ 10^13 · (N + 1)^5 = O(n^10)`. -/

def PATHS : ℕ := 258
def DESTS : ℕ := 37
def ASSIGN_BUDGET : ℕ := 256
def GROUP_NODES : ℕ := 512
def RELAXED_BUDGET : ℕ := 16384
def MAX_CYCLE : ℕ := 16
def COMMIT_RETRIES : ℕ := 8
def CONSTRUCT_PASSES : ℕ := 3

section cost

variable (N F E : ℕ)

def rootCost : ℕ := N + F * (PATHS * 6 * PATHS + N)
def layersCost : ℕ := (E + 1) * (E * (6 * F * PATHS))
def reachCost : ℕ := 2 * (E + F) * (E + F + 1)
def slotsCost : ℕ := E + 6 * F * PATHS * (10 * reachCost F E + 1)
def assignCost : ℕ := (ASSIGN_BUDGET + 1) * (E * slotsCost F E + GROUP_NODES * 6 * F + (E + F) * (E + F + 1))
def stepAsideCost : ℕ := F * (F * DESTS * (PATHS + 5 * reachCost F E))
def scheduleCost : ℕ := (F + E + 1) * (F * F * N + F * MAX_CYCLE * F + E * F * N)
def constructCost : ℕ :=
  CONSTRUCT_PASSES * (F * PATHS + COMMIT_RETRIES * (assignCost F E + stepAsideCost F E + scheduleCost N F E))
def flowCost : ℕ :=
  E * (6 * F * PATHS + 6 * F * F) + (F + 2) * ((2 + F + 2 * N + E) + (7 * F + 6 * N + 6 * E)) + E * E * F * F
def impliedCost : ℕ := E * (6 * F * PATHS + E * layersCost F E)
def relaxedCost : ℕ := E * 6 * F * PATHS + F * DESTS * (PATHS + F) + RELAXED_BUDGET * (6 * F + DESTS * F + 1)

def decideCost : ℕ :=
  2 * layersCost F E + F * N + 2 * constructCost N F E + 2 * flowCost N F E + impliedCost F E + relaxedCost F E

end cost

theorem decideCost_mono {N F E M : ℕ} (hN : N ≤ M) (hF : F ≤ M) (hE : E ≤ M) :
    decideCost N F E ≤ decideCost M M M := by
  simp only [decideCost, layersCost, constructCost, assignCost, slotsCost, reachCost, stepAsideCost, scheduleCost,
    flowCost, impliedCost, relaxedCost]
  gcongr

theorem pow_le_pow5 {M j : ℕ} (hM : 1 ≤ M) (hj : j ≤ 5) : M ^ j ≤ M ^ 5 := Nat.pow_le_pow_right hM hj

/-- **The zero-SAT exile decision is polynomial**: at most `10^13 · (N + 1)^5` steps on `N` hexes. -/
theorem decideCost_le {N F E : ℕ} (hF : F ≤ N) (hE : E ≤ N) :
    decideCost N F E ≤ 10 ^ 13 * (N + 1) ^ 5 := by
  set M := N + 1 with hMdef
  have hM : 1 ≤ M := by omega
  refine (decideCost_mono (M := M) (by omega) (by omega) (by omega)).trans ?_
  have h1 : M ^ 1 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h2 : M ^ 2 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h3 : M ^ 3 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h4 : M ^ 4 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h0 : 1 ≤ M ^ 5 := Nat.one_le_pow _ _ hM
  simp only [decideCost, layersCost, constructCost, assignCost, slotsCost, reachCost, stepAsideCost, scheduleCost,
    flowCost, impliedCost, relaxedCost, PATHS, DESTS, ASSIGN_BUDGET, GROUP_NODES, RELAXED_BUDGET, MAX_CYCLE,
    COMMIT_RETRIES, CONSTRUCT_PASSES]
  ring_nf
  nlinarith [h0, h1, h2, h3, h4]

/-- On an `n × n` board: `O(n^10)`. -/
theorem decideCost_board {n F E : ℕ} (hF : F ≤ n * n) (hE : E ≤ n * n) :
    decideCost (n * n) F E ≤ 10 ^ 13 * (n * n + 1) ^ 5 :=
  decideCost_le hF hE

/-- The turn start's precomputation, shared by all of a turn's decisions. -/
theorem rootCost_le {N F : ℕ} (hF : F ≤ N) : rootCost N F ≤ 400000 * (N + 1) ^ 2 := by
  unfold rootCost PATHS
  have : F * (258 * 6 * 258 + N) ≤ (N + 1) * (258 * 6 * 258 + (N + 1)) := by gcongr <;> omega
  nlinarith [this, Nat.zero_le N]

end Minions.Legal

