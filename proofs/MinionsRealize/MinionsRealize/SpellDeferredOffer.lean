import MinionsRealize.SpellPipelineComplete
import MinionsRealize.SpellAlgorithmComplexity

/-!
# Wave 43: Deferred Start-of-Turn Playable 1-from-2 Offer (Zero Root Branching)

Formal Lean 4 soundness, completeness, and exact step-counted complexity proofs for Wave 43's
**Zero-Root-Branching Deferred Offer** architecture in `minions-engine`:

1. **Section 1 — Wave 43 Offer Model & 2-Bit `OfferMask` (`offer_alive : u8`):**
   - `OfferIdx` (`pickA` / `pickB`), `OfferPair` (`cardA`, `cardB`), `withOfferPick`.
   - `OfferMask` (`aliveA`, `aliveB`) with exact bijection `toU8 : OfferMask → Fin 4` (`0b00..0b11`),
     immediate `A == B` auto-collapse (`initOfferMask_collapse_eq`), monotone narrowing
     (`narrowMask_submask`), `forcedIdx` (0 NN branching on `0b01`/`0b10`), and `needsNNBranch`
     (NN choice ONLY when `0b11` survives to `CardSettlement`).

2. **Section 2 — Operational Mid-Turn `PickSpell` Semantics & Canonical Move-#0 Commutation:**
   - Models the exact Wave 43 game rule (`OfferTurnSt`, `OfferTurnAct`, `OfferExec`):
     `PickSpell(idx)` is legal anytime during the turn while `offered = some (A, B)` (moving
     `kept` into `hand` and `passed` into `passed`, setting `offered = none` without ending the
     phase), and `EndPhase` requires `offered = none ∧ LegalEndTurn`.
   - Proves exact hand-monotonicity & commutation (`fullExec_add_hand`) across ALL 46 spells and
     non-spell actions.
   - **Theorem 1 (`midTurn_pickSpell_iff_move0_pickSpell`):** A legal turn with `PickSpell(idx)` at
     ANY position in the turn exists and reaches `s_end` **iff** the canonical `TurnSpec` move-#0
     replay `[PickSpell(idx), m_1, ..., m_k]` is legal and reaches the exact same `s_end`
     (and `pickA`/`pickB` are identical when `A == B`).

3. **Section 3 — Exact Spell-Count, `ManaWell`, `Repeat`, Cantrip/Non-Cantrip Discard Economy & `TurnSat` `pick_b` Equivalence:**
   - Exact per-spell copy requirement `reqCopies` accounting for `Repeat` non-duration bounces
     (`max ((casts s - bounced s) + discards s) (if 0 < casts s then 1 else 0)` — catching the
     1-bounced-cast edge case where `casts = bounced = 1` still requires `1` copy in hand!).
   - Exact non-truncating `ℤ` non-cantrip voluntary-discard headroom identity (`availNonCantrip_eq`),
     handling cantrip vs non-cantrip offers, `ManaWell` offered vs in hand, and `Repeat`-bounced
     offered cards (including bounce-then-discard).
   - **Theorem 2 (`turnSat_pickB_iff_offer_feasible` & `turnSat_offer_clause_overhead_O1`):**
     Exact `↔` equivalence between the `TurnSat` single-boolean-switch `pick_b` constraint system
     and offer-hand feasibility under `h + {kept}`, with strictly `O(1)` clause overhead (`≤ 5`
     offer-specific clauses regardless of board size or all 46 spells).

4. **Section 4 — Deferred `offer_alive` 4-Stage Pipeline (`Combat -> PCB -> EndDurations -> CardSettlement`):**
   - Exact monotone narrowing of `offer_alive` across the 4 T2 stages (`offer_alive_monotone_narrowing`),
     sound immediate pruning when `offer_alive == 0b00` (`prune_zero_mask_sound`).
   - **Theorem 3 (`deferred_offer_exact_iff`):** Exact `↔` soundness and completeness of the
     deferred `offer_alive` pipeline for any fixed declaration / move trace `[PickSpell(idx), m_1, ..., m_k]`.
   - **Theorem 4 (`deferred_offer_pipeline6_dominance_complete`):** Lifting
     `Minions.SpellPipelineComplete.pipeline_6stage_dominance_complete` to Wave 43 offers: every
     legal Wave 43 operational turn (with `PickSpell` anywhere) is dominated by a valid 6-stage
     deferred-offer realization reaching `CardSettlement` with its canonical bit alive (zero
     premature pruning, and `idx` uniquely forced with zero NN branching whenever `m₃.isSingleton`).

5. **Section 5 — Zero-Wasted-Branching Theorem & Exact Step-Counted Complexity Bound (`StepM`):**
   - Executable step-counted `evalStageDeferred` over `StepM` (`Minions.SpellAlgorithmComplexity.StepM`).
   - Proves exactness (`evalStageDeferred_exact`) using hand-monotonicity, `0` work on dead mask,
     `1x` work on singleton mask / `A == B` / stage-irrelevant `{A, B}` / base-feasible single-relevant
     offer, and `≤ 2x` stage-local check work unconditionally (`evalStageDeferred_steps_le_two`).
   - **Theorem 5 (`deferred_tree_zero_root_branching`):** Exact search-tree node & check-cost
     comparison against naive root splitting: **0 root branching** (`1x` vs `2x` root factor and
     `1x` vs `2x` internal tree nodes across Combat/PCB/EndDurations), `1x` check work on every
     stage where `{A, B}` don't conflict, and `≤ 2x` stage-local check only when both `A` and `B`
     belong to that stage's spell class.
   - Exact `decide`-verified taxonomy counts over all `46 × 46 = 2116` real `SpellId` offer pairs.

All theorems are proved with zero `sorry`, zero `admit`, zero `native_decide`, and only the
standard Lean axioms `[propext, Classical.choice, Quot.sound]`.
-/

namespace Minions.SpellDeferredOffer

set_option linter.unusedSectionVars false

open Finset
open Minions.SpellPipelineComplete

/-! ## Section 1: Wave 43 Offer Model & 2-Bit `OfferMask` (`offer_alive : u8`) -/

/-- The 1-from-2 offer choice (`0 => A`, `1 => B`). -/
inductive OfferIdx
  | pickA
  | pickB
  deriving DecidableEq, Repr

instance : Fintype OfferIdx where
  elems := {.pickA, .pickB}
  complete := by intro i; cases i <;> simp

/-- Exact correspondence to `TurnSat`'s single boolean switch variable `pick_b`. -/
def OfferIdx.toBool : OfferIdx → Bool
  | .pickA => false
  | .pickB => true

def OfferIdx.ofBool : Bool → OfferIdx
  | false => .pickA
  | true => .pickB

@[simp] theorem OfferIdx.ofBool_toBool (i : OfferIdx) : OfferIdx.ofBool i.toBool = i := by
  cases i <;> rfl

@[simp] theorem OfferIdx.toBool_ofBool (b : Bool) : (OfferIdx.ofBool b).toBool = b := by
  cases b <;> rfl

def OfferIdx.toFin2 : OfferIdx → Fin 2
  | .pickA => ⟨0, by omega⟩
  | .pickB => ⟨1, by omega⟩

/-- Start-of-turn 1-from-2 spell offer `offered = Some((cardA, cardB))`. -/
structure OfferPair where
  cardA : SpellId
  cardB : SpellId
  deriving DecidableEq, Repr

/-- Card added to `hands[me]` when choosing `idx`. -/
def OfferPair.kept (p : OfferPair) : OfferIdx → SpellId
  | .pickA => p.cardA
  | .pickB => p.cardB

/-- Card moved to `passed[me]` when choosing `idx`. -/
def OfferPair.passed (p : OfferPair) : OfferIdx → SpellId
  | .pickA => p.cardB
  | .pickB => p.cardA

/-- Canonical index collapsing `A == B` to `pickA` (`0b01`). -/
def OfferPair.canonIdx (p : OfferPair) (idx : OfferIdx) : OfferIdx :=
  if p.cardA = p.cardB then .pickA else idx

theorem OfferPair.kept_canonIdx (p : OfferPair) (idx : OfferIdx) :
    p.kept (p.canonIdx idx) = p.kept idx := by
  unfold canonIdx kept
  split_ifs with h <;> cases idx <;> simp [h]

theorem OfferPair.passed_canonIdx (p : OfferPair) (idx : OfferIdx) :
    p.passed (p.canonIdx idx) = p.passed idx := by
  unfold canonIdx passed
  split_ifs with h <;> cases idx <;> simp [h]

/-- Board instance obtained by committing `PickSpell(idx)` at move #0 (`hands[me] + {kept}`). -/
def withOfferPick {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (p : OfferPair) (idx : OfferIdx) : FullTurnInst U E S H T :=
  { I with initHand := p.kept idx ::ₘ I.initHand }

theorem withOfferPick_eq_of_card_eq {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (p : OfferPair) (hEq : p.cardA = p.cardB) :
    withOfferPick I p .pickB = withOfferPick I p .pickA := by
  simp [withOfferPick, OfferPair.kept, hEq]

/-- 2-bit `offer_alive : u8` mask (`0b00`, `0b01`, `0b10`, `0b11`). -/
structure OfferMask where
  aliveA : Bool
  aliveB : Bool
  deriving DecidableEq, Repr

/-- Exact 2-bit integer encoding matching Rust `offer_alive: u8` (`0b01 = A`, `0b10 = B`). -/
def OfferMask.toU8 (m : OfferMask) : Fin 4 :=
  ⟨(if m.aliveA then 1 else 0) + (if m.aliveB then 2 else 0), by
    cases m.aliveA <;> cases m.aliveB <;> simp⟩

def OfferMask.ofU8 (x : Fin 4) : OfferMask :=
  ⟨x.val % 2 = 1, x.val / 2 = 1⟩

theorem OfferMask.ofU8_toU8 (m : OfferMask) : OfferMask.ofU8 m.toU8 = m := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b <;> rfl

theorem OfferMask.toU8_ofU8 (x : Fin 4) : (OfferMask.ofU8 x).toU8 = x := by
  fin_cases x <;> rfl

/-- Membership of `idx` in `OfferMask`. -/
def OfferMask.mem (m : OfferMask) : OfferIdx → Bool
  | .pickA => m.aliveA
  | .pickB => m.aliveB

/-- Empty mask `0b00` (prune immediately). -/
def OfferMask.zero : OfferMask := ⟨false, false⟩

/-- Singleton mask `0b01` (only A feasible). -/
def OfferMask.onlyA : OfferMask := ⟨true, false⟩

/-- Singleton mask `0b10` (only B feasible). -/
def OfferMask.onlyB : OfferMask := ⟨false, true⟩

/-- Both feasible `0b11`. -/
def OfferMask.both : OfferMask := ⟨true, true⟩

/-- Initial `offer_alive` mask at turn root: `0b01` if `A == B` (immediate collapse), else `0b11`. -/
def initOfferMask (p : OfferPair) : OfferMask :=
  ⟨true, decide (p.cardA ≠ p.cardB)⟩

theorem initOfferMask_collapse_eq (p : OfferPair) (h : p.cardA = p.cardB) :
    initOfferMask p = OfferMask.onlyA ∧ (initOfferMask p).toU8 = ⟨1, by omega⟩ := by
  simp [initOfferMask, OfferMask.onlyA, OfferMask.toU8, h]

theorem initOfferMask_distinct (p : OfferPair) (h : p.cardA ≠ p.cardB) :
    initOfferMask p = OfferMask.both ∧ (initOfferMask p).toU8 = ⟨3, by omega⟩ := by
  simp [initOfferMask, OfferMask.both, OfferMask.toU8, h]

theorem initOfferMask_mem_canonIdx (p : OfferPair) (idx : OfferIdx) :
    (initOfferMask p).mem (p.canonIdx idx) = true := by
  unfold initOfferMask OfferPair.canonIdx OfferMask.mem
  split_ifs with h
  · rfl
  · cases idx <;> simp [h]

/-- Non-emptiness (`offer_alive != 0b00`). -/
def OfferMask.nonempty (m : OfferMask) : Bool := m.aliveA || m.aliveB

/-- Exact bit-count (`0`, `1`, or `2`). -/
def OfferMask.popcount (m : OfferMask) : ℕ :=
  (if m.aliveA then 1 else 0) + (if m.aliveB then 1 else 0)

/-- Exactly one bit alive (`0b01` or `0b10`): uniquely forces `idx` with zero NN branching. -/
def OfferMask.isSingleton (m : OfferMask) : Bool := m.aliveA != m.aliveB

/-- Both bits alive (`0b11`): the ONLY case requiring a 2-way NN choice at `CardSettlement`. -/
def OfferMask.needsNNBranch (m : OfferMask) : Bool := m.aliveA && m.aliveB

/-- Unique forced offer choice when `m` is a singleton (`0b01 => pickA`, `0b10 => pickB`). -/
def OfferMask.forcedIdx (m : OfferMask) : Option OfferIdx :=
  match m.aliveA, m.aliveB with
  | true, false => some .pickA
  | false, true => some .pickB
  | _, _ => none

/-- Bitwise submask ordering (`m₁ ⊆ m₂`, i.e. `m₁ & ~m₂ == 0`). -/
def OfferMask.submask (m₁ m₂ : OfferMask) : Prop :=
  ∀ idx : OfferIdx, m₁.mem idx = true → m₂.mem idx = true

/-- Bitwise intersection (`m₁ & m₂`). -/
def OfferMask.inter (m₁ m₂ : OfferMask) : OfferMask :=
  ⟨m₁.aliveA && m₂.aliveA, m₁.aliveB && m₂.aliveB⟩

/-- Exact stage narrowing given per-choice feasibility booleans `feasA`, `feasB`. -/
def OfferMask.narrow (m : OfferMask) (feas : OfferIdx → Bool) : OfferMask :=
  ⟨m.aliveA && feas .pickA, m.aliveB && feas .pickB⟩

theorem OfferMask.mem_narrow (m : OfferMask) (feas : OfferIdx → Bool) (idx : OfferIdx) :
    (m.narrow feas).mem idx = (m.mem idx && feas idx) := by
  cases idx <;> rfl

theorem OfferMask.narrow_submask (m : OfferMask) (feas : OfferIdx → Bool) :
    (m.narrow feas).submask m := by
  intro idx h
  rw [OfferMask.mem_narrow, Bool.and_eq_true] at h
  exact h.1

theorem OfferMask.submask_trans {m₁ m₂ m₃ : OfferMask}
    (h₁₂ : m₁.submask m₂) (h₂₃ : m₂.submask m₃) : m₁.submask m₃ :=
  fun idx h => h₂₃ idx (h₁₂ idx h)

theorem OfferMask.nonempty_iff (m : OfferMask) :
    m.nonempty = true ↔ ∃ idx : OfferIdx, m.mem idx = true := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b <;> constructor <;> intro h
  · simp [OfferMask.nonempty] at h
  · obtain ⟨idx, hi⟩ := h; cases idx <;> simp [OfferMask.mem] at hi
  · exact ⟨.pickB, rfl⟩
  · rfl
  · exact ⟨.pickA, rfl⟩
  · rfl
  · exact ⟨.pickA, rfl⟩
  · rfl

theorem OfferMask.forcedIdx_unique {m : OfferMask} {idx : OfferIdx}
    (h : m.forcedIdx = some idx) :
    m.mem idx = true ∧ ∀ idx', m.mem idx' = true → idx' = idx := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b <;> simp [OfferMask.forcedIdx] at h
  · subst h; refine ⟨rfl, fun idx' hi => by cases idx' <;> simp [OfferMask.mem] at hi ⊢⟩
  · subst h; refine ⟨rfl, fun idx' hi => by cases idx' <;> simp [OfferMask.mem] at hi ⊢⟩

theorem OfferMask.singleton_iff_forcedIdx (m : OfferMask) :
    m.isSingleton = true ↔ ∃ idx, m.forcedIdx = some idx := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b <;> simp [OfferMask.isSingleton, OfferMask.forcedIdx]

theorem OfferMask.nonempty_cases (m : OfferMask) (h : m.nonempty = true) :
    (∃ idx, m.forcedIdx = some idx) ∨ m = OfferMask.both := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b <;> simp [OfferMask.nonempty, OfferMask.forcedIdx, OfferMask.both] at h ⊢

/-! ## Section 2: Operational Mid-Turn `PickSpell` Semantics & Canonical Move-#0 Commutation -/

section HandMonotonicity

variable {U E S H T : Type}
variable [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
variable [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]

/-- Multiset erase commutes with right-addition whenever `sp ∈ h`. -/
theorem multiset_erase_add_left_of_mem {α : Type*} [DecidableEq α]
    {h Δ : Multiset α} {x : α} (hmem : x ∈ h) :
    (h + Δ).erase x = h.erase x + Δ := by
  ext y
  rw [Multiset.count_add]
  by_cases hy : y = x
  · subst hy
    rw [Multiset.count_erase_self, Multiset.count_erase_self, Multiset.count_add]
    have hpos : 0 < Multiset.count y h := Multiset.count_pos.mpr hmem
    omega
  · rw [Multiset.count_erase_of_ne hy, Multiset.count_erase_of_ne hy, Multiset.count_add]

/-- Adding cards `Δ` to `s.hand` never invalidates `canPaySpell`. -/
theorem canPaySpell_add_hand (s : FullTurnSt U E S H T) (Δ : Multiset SpellId)
    (sp : SpellId) (wardCost : ℕ) (hpay : canPaySpell s sp wardCost) :
    canPaySpell { s with hand := s.hand + Δ } sp wardCost := by
  obtain ⟨hmem, hmana⟩ := hpay
  refine ⟨Multiset.mem_add.mpr (Or.inl hmem), ?_⟩
  have hcard : s.hand.card ≤ (s.hand + Δ).card := by
    rw [Multiset.card_add]; omega
  dsimp only at hmana ⊢
  omega

/-- Adding cards `Δ` to `s.hand` commutes with `chargeSpell` whenever `sp ∈ s.hand`. -/
theorem chargeSpell_add_hand (s : FullTurnSt U E S H T) (Δ : Multiset SpellId)
    (sp : SpellId) (wardCost : ℕ) (hmem : sp ∈ s.hand) :
    chargeSpell { s with hand := s.hand + Δ } sp wardCost =
      { chargeSpell s sp wardCost with hand := (chargeSpell s sp wardCost).hand + Δ } := by
  unfold chargeSpell
  dsimp only
  by_cases hrep : (s.repeatActive && !sp.isDuration) = true
  · simp [hrep]
  · simp [hrep, multiset_erase_add_left_of_mem hmem]

private theorem noteAction_add_hand (s : FullTurnSt U E S H T) (Δ : Multiset SpellId)
    (w : FUnit U S) :
    noteAction { s with hand := s.hand + Δ } w =
      { noteAction s w with hand := (noteAction s w).hand + Δ } := by
  unfold noteAction
  cases hlm : s.lastMover with
  | none => simp [hlm]
  | some prev =>
    by_cases h : prev ≠ w ∧ prev ∈ s.fAlive
    · simp [h]
    · simp [h, hlm]

private theorem applyKillCore_add_hand (I : FullTurnInst U E S H T)
    (s : FullTurnSt U E S H T) (Δ : Multiset SpellId) (e : E) :
    applyKillCore I { s with hand := s.hand + Δ } e =
      { applyKillCore I s e with hand := (applyKillCore I s e).hand + Δ } := by
  unfold applyKillCore
  by_cases h : e ∈ s.eUndying <;> simp [h]

private theorem applyKillEnemy_add_hand (I : FullTurnInst U E S H T)
    (s : FullTurnSt U E S H T) (Δ : Multiset SpellId) (e : E) :
    applyKillEnemy I { s with hand := s.hand + Δ } e =
      { applyKillEnemy I s e with hand := (applyKillEnemy I s e).hand + Δ } := by
  unfold applyKillEnemy
  dsimp only
  by_cases hn : I.eNecro e = true
  · simp [hn]
  · by_cases hsc : e ∈ s.eSoulCatcher
    · by_cases hd : (s.eDur e).impendingDoom = true
      · simp only [hn, Bool.false_eq_true, ↓reduceIte, hsc, hd]
        exact applyKillCore_add_hand I
          { { s with eSoulCatcher := s.eSoulCatcher.erase e } with
            eDur := Function.update s.eDur e { s.eDur e with impendingDoom := false } } Δ e
      · simp [hn, hsc, hd]
    · simp only [hn, Bool.false_eq_true, ↓reduceIte, hsc]
      exact applyKillCore_add_hand I s Δ e

private theorem applyDirectDmg_add_hand (I : FullTurnInst U E S H T)
    (s : FullTurnSt U E S H T) (Δ : Multiset SpellId) (e : E) (d : ℕ) :
    applyDirectDmg I { s with hand := s.hand + Δ } e d =
      { applyDirectDmg I s e d with hand := (applyDirectDmg I s e d).hand + Δ } := by
  unfold applyDirectDmg
  dsimp only
  by_cases hle : I.eHp e ≤ s.eDmg e + d
  · simp only [hle, ↓reduceIte]
    exact applyKillEnemy_add_hand I { s with eDmg := Function.update s.eDmg e (s.eDmg e + d) } Δ e
  · simp [hle]

private theorem applyUnsummonEnemy_add_hand (I : FullTurnInst U E S H T)
    (s : FullTurnSt U E S H T) (Δ : Multiset SpellId) (e : E) (p : ℕ) :
    applyUnsummonEnemy I { s with hand := s.hand + Δ } e p =
      { applyUnsummonEnemy I s e p with hand := (applyUnsummonEnemy I s e p).hand + Δ } := by
  unfold applyUnsummonEnemy
  dsimp only
  by_cases hp : (I.typeStats (I.eType e)).persistent = true
  · simp only [hp, ↓reduceIte]
    exact applyDirectDmg_add_hand I s Δ e _
  · by_cases hn : I.eNecro e = true
    · simp [hp, hn]
    · by_cases hd : (s.eDur e).impendingDoom = true
      · simp only [hp, hn, Bool.false_eq_true, ↓reduceIte, hd]
        exact applyKillEnemy_add_hand I
          { s with eDur := Function.update s.eDur e { s.eDur e with impendingDoom := false } } Δ e
      · simp [hp, hn, hd]

private theorem applyCombatStrike_add_hand (I : FullTurnInst U E S H T)
    (s : FullTurnSt U E S H T) (Δ : Multiset SpellId) (w : FUnit U S) (e : E)
    (d : ℕ) (isSt : Bool) :
    applyCombatStrike I { s with hand := s.hand + Δ } w e d isSt =
      { applyCombatStrike I s w e d isSt with hand := (applyCombatStrike I s w e d isSt).hand + Δ } := by
  unfold applyCombatStrike
  rw [noteAction_add_hand]
  dsimp only
  set sN := noteAction s w
  set s0 : FullTurnSt U E S H T := { sN with
    fAttacked := insert w sN.fAttacked
    fLastTarget := Function.update sN.fLastTarget w (some e)
    eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
  by_cases ha : e ∈ s0.eAbsorb
  · simp [s0, ha]
  · by_cases hst : isSt = true
    · simp only [s0, ha, ↓reduceIte, hst]
      exact applyUnsummonEnemy_add_hand I s0 Δ e _
    · simp only [s0, ha, ↓reduceIte, hst, Bool.false_eq_true]
      exact applyDirectDmg_add_hand I s0 Δ e _

/-- Every operational action `a` (across all 46 spells + moves/attacks/exiles/spawns/discards)
remains enabled when extra cards `Δ` are added to `s.hand`. -/
theorem enabled_add_hand (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T)
    (Δ : Multiset SpellId) (a : FullAct U E S H T) (hen : SpellPipelineComplete.enabled I s a) :
    SpellPipelineComplete.enabled I { s with hand := s.hand + Δ } a := by
  cases a with
  | move _ _ _ | moveCycle _ _ | attack _ _ _ | exile _ | spawnUnit _ _ _ _ =>
    exact hen
  | discard sp =>
    exact ⟨Multiset.mem_add.mpr (Or.inl hen.1), hen.2⟩
  | castFester _ | castDismember _ | castUnsummon _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2⟩
  | castCriticalHit _ =>
    exact ⟨hen.1, hen.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2⟩
  | castCleave _ _ | castSunder _ _ | castIntoTheVoid _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2⟩
  | castUnholyMight _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2⟩
  | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2⟩
  | castWildCardDmg _ | castWildCardUnsummon _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2⟩
  | castTrap _ _ | castImpendingDoom _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2⟩
  | castNormalize _ =>
    exact canPaySpell_add_hand s Δ _ _ hen
  | castTerrain _ _ _ | castTerraformFriendly _ _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2⟩
  | castTerraformEnemy _ _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2⟩
  | castReposition _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2⟩
  | castPortal _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2⟩
  | castRetreat _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2⟩
  | castSpawnGrant _ =>
    exact ⟨hen.1, hen.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2⟩
  | castLesserSpawn _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2⟩
  | castFarspawn _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2⟩
  | castRaiseZombie _ _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           hen.2.2.2.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2⟩
  | castShield _ | castProtection _ | castPersistent _
  | castWeaken _ | castNerf _ | castRayOfEnfeeblement _
  | castFreezeRay _ | castLumbering _ | castShackle _ =>
    exact ⟨hen.1, hen.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2⟩
  | castWingClip _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2.2⟩
  | castDrain =>
    exact canPaySpell_add_hand s Δ _ _ hen
  | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ | castSoulCatcher _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, canPaySpell_add_hand s Δ _ _ hen.2.2.2⟩
  | castBlockade _ _ =>
    exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1,
           canPaySpell_add_hand s Δ _ _ hen.2.2.2.2.2⟩
  | castManaWell | castRepeat =>
    exact canPaySpell_add_hand s Δ _ _ hen

/-- Operational transition `apply` commutes identically with adding `Δ` to `s.hand`. -/
theorem apply_add_hand (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T)
    (Δ : Multiset SpellId) (a : FullAct U E S H T) (hen : SpellPipelineComplete.enabled I s a) :
    SpellPipelineComplete.apply I { s with hand := s.hand + Δ } a =
      { SpellPipelineComplete.apply I s a with hand := (SpellPipelineComplete.apply I s a).hand + Δ } := by
  cases a with
  | move w h steps =>
    simp only [SpellPipelineComplete.apply, noteAction_add_hand]
  | moveCycle M dest =>
    rfl
  | attack w e fa =>
    unfold SpellPipelineComplete.apply
    dsimp only
    have hfs : fStats I { s with hand := s.hand + Δ } w = fStats I s w := rfl
    rw [hfs]
    by_cases h1 : 0 < (fStats I s w).starCount
    · simp only [h1, ↓reduceIte]
      exact applyCombatStrike_add_hand I
        { s with fStarRem := Function.update s.fStarRem w (s.fStarRem w - 1) } Δ w e 1 true
    · by_cases h2 : (fStats I s w).flurry = true
      · simp only [h1, ↓reduceIte, h2]
        exact applyCombatStrike_add_hand I
          { s with fFlurryRem := Function.update s.fFlurryRem w (s.fFlurryRem w - fa) } Δ w e fa false
      · simp only [h1, ↓reduceIte, h2, Bool.false_eq_true]
        exact applyCombatStrike_add_hand I s Δ w e _ false
  | exile w =>
    rfl
  | spawnUnit slot t h anc =>
    simp only [SpellPipelineComplete.apply, noteAction_add_hand, fStats]
    rfl
  | discard sp =>
    simp only [SpellPipelineComplete.apply, multiset_erase_add_left_of_mem hen.1]
  | castFester e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
    exact applyDirectDmg_add_hand I _ Δ e 1
  | castDismember e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
    exact applyDirectDmg_add_hand I _ Δ e 3
  | castUnsummon e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
    exact applyUnsummonEnemy_add_hand I _ Δ e 1
  | castCriticalHit e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.1]
  | castCleave w e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2.1]
    exact applyCombatStrike_add_hand I _ Δ w e 1 false
  | castSunder w e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2.1]
    exact applyCombatStrike_add_hand I _ Δ w e 2 false
  | castIntoTheVoid w e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2.1]
    exact applyCombatStrike_add_hand I _ Δ w e 1 true
  | castUnholyMight w e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.2.2.2.2.1]
    exact applyCombatStrike_add_hand I _ Δ w e 1 true
  | castStumble e h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.1]
  | castDoubleStumble e h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.1]
  | castForceBack e h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.1]
  | castWildCardDmg e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
    exact applyDirectDmg_add_hand I _ Δ e 1
  | castWildCardUnsummon e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
    exact applyUnsummonEnemy_add_hand I _ Δ e 1
  | castWildCardMove e h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.1]
  | castTrap e h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1]
    split_ifs
    · rw [applyDirectDmg_add_hand]
    · exact applyDirectDmg_add_hand I _ Δ e 1
  | castImpendingDoom e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1]
  | castNormalize τ =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.1]
  | castTerrain τ anc h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1, noteAction_add_hand]
  | castTerraformFriendly τ anc h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1, noteAction_add_hand]
  | castTerraformEnemy τ anc h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
  | castReposition w h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.1]
  | castPortal w₁ w₂ =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.1]
  | castRetreat w h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.1]
  | castSpawnGrant w =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.1]
  | castLesserSpawn w =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1]
  | castFarspawn w =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
  | castRaiseZombie anc slot h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.2.2.1, noteAction_add_hand]
  | castShield w | castProtection w | castPersistent w
  | castWeaken w | castNerf w | castRayOfEnfeeblement w
  | castFreezeRay w | castLumbering w | castShackle w =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.1]
  | castWingClip e =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.1]
  | castDrain =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.1]
  | castTaunt w | castSticky w | castAbsorb w | castUndying w | castSoulCatcher w =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.1]
  | castBlockade anc h =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.2.2.2.2.2.1]
  | castManaWell | castRepeat =>
    simp only [SpellPipelineComplete.apply, chargeSpell_add_hand s Δ _ _ hen.1]

/-- Multi-step operational execution commutes with adding extra cards `Δ` to `hand`. -/
theorem fullExec_add_hand (I : FullTurnInst U E S H T) (Δ : Multiset SpellId)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hex : FullExec I s₁ acts s₂) :
    FullExec I { s₁ with hand := s₁.hand + Δ } acts { s₂ with hand := s₂.hand + Δ } := by
  induction hex with
  | nil s => exact .nil _
  | @cons s s_end a tl hen _ ih =>
    have hen' := enabled_add_hand I s Δ a hen
    have happ := apply_add_hand I s Δ a hen
    exact .cons hen' (happ ▸ ih)

/-- Changing `I.initHand` does not affect `enabled` or `apply` on an explicit state `s`. -/
theorem enabled_initHand_irrel (I : FullTurnInst U E S H T) (h' : Multiset SpellId)
    (s : FullTurnSt U E S H T) (a : FullAct U E S H T) :
    SpellPipelineComplete.enabled { I with initHand := h' } s a ↔
      SpellPipelineComplete.enabled I s a := by
  cases a <;> rfl

theorem apply_initHand_irrel (I : FullTurnInst U E S H T) (h' : Multiset SpellId)
    (s : FullTurnSt U E S H T) (a : FullAct U E S H T) :
    SpellPipelineComplete.apply { I with initHand := h' } s a =
      SpellPipelineComplete.apply I s a := by
  cases a <;> rfl

theorem fullExec_initHand_irrel (I : FullTurnInst U E S H T) (h' : Multiset SpellId)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)} :
    FullExec { I with initHand := h' } s₁ acts s₂ ↔ FullExec I s₁ acts s₂ := by
  constructor <;> intro hex
  · induction hex with
    | nil s => exact .nil s
    | cons hen _ ih =>
      exact .cons ((enabled_initHand_irrel I h' _ _).mp hen)
        (by rw [← apply_initHand_irrel I h']; exact ih)
  · induction hex with
    | nil s => exact .nil s
    | cons hen _ ih =>
      exact .cons ((enabled_initHand_irrel I h' _ _).mpr hen)
        (by rw [apply_initHand_irrel I h']; exact ih)

end HandMonotonicity

/-! ### Wave 43 Operational Turn Semantics with Mid-Turn `PickSpell` -/

section Wave43Operational

variable {U E S H T : Type}
variable [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
variable [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]

/-- Wave 43 turn state: full board/hand state plus `offered : Option OfferPair` and `passed`. -/
@[ext]
structure OfferTurnSt (U E S H T : Type) where
  st : FullTurnSt U E S H T
  offered : Option OfferPair
  passed : Multiset SpellId

/-- Start-of-turn state with `offered = some p` and `passed = 0`. -/
def initOfferSt (I : FullTurnInst U E S H T) (p : OfferPair) : OfferTurnSt U E S H T where
  st := initSt I
  offered := some p
  passed := 0

/-- Wave 43 operational action: either any base turn action or `PickSpell { idx }`. -/
inductive OfferTurnAct (U E S H T : Type)
  | base (a : FullAct U E S H T)
  | pickSpell (idx : OfferIdx)

/-- Exact Wave 43 legality: `PickSpell` is legal anytime while `offered.is_some()` without
ending the phase; base actions are legal whenever enabled on `s.st`. -/
def offerEnabled (I : FullTurnInst U E S H T) (s : OfferTurnSt U E S H T) :
    OfferTurnAct U E S H T → Prop
  | .base a => SpellPipelineComplete.enabled I s.st a
  | .pickSpell _ => s.offered.isSome = true

/-- Exact Wave 43 state update: `PickSpell` moves `kept` into `hands[me]`, `passed` into
`passed[me]`, and sets `offered = none` without altering any board/mana/phase flags. -/
def offerApply (I : FullTurnInst U E S H T) (s : OfferTurnSt U E S H T) :
    OfferTurnAct U E S H T → OfferTurnSt U E S H T
  | .base a => { s with st := SpellPipelineComplete.apply I s.st a }
  | .pickSpell idx =>
      match s.offered with
      | some p =>
          { st := { s.st with hand := p.kept idx ::ₘ s.st.hand }
            offered := none
            passed := p.passed idx ::ₘ s.passed }
      | none => s

/-- Multi-step Wave 43 operational execution. -/
inductive OfferExec (I : FullTurnInst U E S H T) :
    OfferTurnSt U E S H T → List (OfferTurnAct U E S H T) → OfferTurnSt U E S H T → Prop
  | nil (s : OfferTurnSt U E S H T) : OfferExec I s [] s
  | cons {s s_end : OfferTurnSt U E S H T} {a : OfferTurnAct U E S H T}
      {tl : List (OfferTurnAct U E S H T)} :
      offerEnabled I s a →
      OfferExec I (offerApply I s a) tl s_end →
      OfferExec I s (a :: tl) s_end

/-- Wave 43 `EndPhase` precondition: `offered.is_none()` AND settled mana (`0 ≤ s.st.mana`). -/
def LegalOfferEndTurn (s : OfferTurnSt U E S H T) : Prop :=
  s.offered = none ∧ LegalEndTurn s.st

/-- Lifting a pure `FullExec` trace into `OfferExec` once `offered = none`. -/
theorem offerExec_of_fullExec (I : FullTurnInst U E S H T)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (off : Option OfferPair) (pass : Multiset SpellId)
    (hex : FullExec I s₁ acts s₂) :
    OfferExec I ⟨s₁, off, pass⟩ (acts.map .base) ⟨s₂, off, pass⟩ := by
  induction hex with
  | nil _ => exact .nil _
  | cons hen _ ih => exact .cons hen ih

/-- Once `offered = none`, no further `PickSpell` can execute, so `OfferExec` is purely `.base`. -/
theorem offerExec_none_eq_fullExec (I : FullTurnInst U E S H T)
    {s₁ s₂ : FullTurnSt U E S H T} {pass₁ pass₂ : Multiset SpellId}
    {acts : List (OfferTurnAct U E S H T)} {off₂ : Option OfferPair}
    (hex : OfferExec I ⟨s₁, none, pass₁⟩ acts ⟨s₂, off₂, pass₂⟩) :
    ∃ baseActs : List (FullAct U E S H T),
      acts = baseActs.map .base ∧ off₂ = none ∧ pass₂ = pass₁ ∧ FullExec I s₁ baseActs s₂ := by
  generalize hS1 : (⟨s₁, none, pass₁⟩ : OfferTurnSt U E S H T) = st₁ at hex
  generalize hS2 : (⟨s₂, off₂, pass₂⟩ : OfferTurnSt U E S H T) = st₂ at hex
  induction hex generalizing s₁ pass₁ with
  | nil s =>
    cases hS1; cases hS2
    exact ⟨[], rfl, rfl, rfl, .nil _⟩
  | @cons s _ a tl hen htl ih =>
    subst hS1
    cases a with
    | pickSpell idx => simp [offerEnabled] at hen
    | base b =>
      obtain ⟨baseActs, hmap, hoff, hpass, hfe⟩ := ih rfl hS2
      exact ⟨b :: baseActs, by simp [hmap], hoff, hpass, .cons hen hfe⟩

/-- Any `OfferExec` from `offered = some p` ending with `offered = none` splits uniquely at its
single `PickSpell(idx)` action into `pre_base ++ [.pickSpell idx] ++ post_base`. -/
theorem offerExec_split_pick (I : FullTurnInst U E S H T) (p : OfferPair)
    {s₁ s₂ : FullTurnSt U E S H T} {pass₁ pass₂ : Multiset SpellId}
    {acts : List (OfferTurnAct U E S H T)}
    (hex : OfferExec I ⟨s₁, some p, pass₁⟩ acts ⟨s₂, none, pass₂⟩) :
    ∃ (idx : OfferIdx) (pre post : List (FullAct U E S H T)) (s_mid : FullTurnSt U E S H T),
      acts = pre.map .base ++ [.pickSpell idx] ++ post.map .base ∧
      FullExec I s₁ pre s_mid ∧
      FullExec I { s_mid with hand := p.kept idx ::ₘ s_mid.hand } post s₂ ∧
      pass₂ = p.passed idx ::ₘ pass₁ := by
  generalize hS1 : (⟨s₁, some p, pass₁⟩ : OfferTurnSt U E S H T) = st₁ at hex
  generalize hS2 : (⟨s₂, none, pass₂⟩ : OfferTurnSt U E S H T) = st₂ at hex
  induction hex generalizing s₁ pass₁ with
  | nil s =>
    cases hS1; cases hS2
  | @cons s _ a tl hen htl ih =>
    subst hS1
    cases a with
    | pickSpell idx =>
      subst hS2
      simp only [offerApply] at htl
      obtain ⟨post, hmap, _, hpass, hfe⟩ := offerExec_none_eq_fullExec I htl
      exact ⟨idx, [], post, s₁, by simp [hmap], .nil _, hfe, hpass⟩
    | base b =>
      obtain ⟨idx, pre, post, s_mid, hsplit, hpre, hpost, hpass⟩ := ih rfl hS2
      exact ⟨idx, b :: pre, post, s_mid, by simp [hsplit], .cons hen hpre, hpost, hpass⟩

/-- **Theorem 1 (`midTurn_pickSpell_iff_move0_pickSpell`)**:
A legal Wave 43 turn from `initOfferSt I p` with `PickSpell(idx)` occurring ANYWHERE before
`EndPhase` exists and produces end state `s_end` **if and only if** canonical `TurnSpec` move-#0
replay `[.pickSpell idx] ++ baseActs.map .base` is legal and produces the EXACT same `s_end`
(equivalently, `FullExec (withOfferPick I p idx) (initSt (withOfferPick I p idx)) baseActs s_end.st`
with `LegalEndTurn s_end.st`, `s_end.offered = none`, and `s_end.passed = {p.passed idx}`). -/
theorem midTurn_pickSpell_iff_move0_pickSpell (I : FullTurnInst U E S H T) (p : OfferPair)
    (s_end : OfferTurnSt U E S H T) (hleg : LegalOfferEndTurn s_end) :
    (∃ acts, OfferExec I (initOfferSt I p) acts s_end) ↔
      ∃ (idx : OfferIdx) (baseActs : List (FullAct U E S H T)),
        OfferExec I (initOfferSt I p) (.pickSpell idx :: baseActs.map .base) s_end ∧
        FullExec (withOfferPick I p idx) (initSt (withOfferPick I p idx)) baseActs s_end.st ∧
        s_end.passed = {p.passed idx} := by
  constructor
  · rintro ⟨acts, hex⟩
    rcases s_end with ⟨st_end, off_end, pass_end⟩
    obtain ⟨rfl, _⟩ := hleg
    obtain ⟨idx, pre, post, s_mid, _, hpre, hpost, hpass⟩ :=
      offerExec_split_pick I p hex
    have hpre_add := fullExec_add_hand I {p.kept idx} hpre
    have hinit_eq : ({ initSt I with hand := (initSt I).hand + {p.kept idx} } : FullTurnSt U E S H T) =
        { initSt I with hand := p.kept idx ::ₘ (initSt I).hand } := by
      rw [add_comm, Multiset.singleton_add]
    have hmid_eq : ({ s_mid with hand := s_mid.hand + {p.kept idx} } : FullTurnSt U E S H T) =
        { s_mid with hand := p.kept idx ::ₘ s_mid.hand } := by
      rw [add_comm, Multiset.singleton_add]
    rw [hinit_eq, hmid_eq] at hpre_add
    have hfull : FullExec I { initSt I with hand := p.kept idx ::ₘ (initSt I).hand } (pre ++ post) st_end :=
      fullExec_append hpre_add hpost
    have hpass' : pass_end = {p.passed idx} := by simpa using hpass
    refine ⟨idx, pre ++ post, ?_, ?_, hpass'⟩
    · refine .cons (by simp [offerEnabled, initOfferSt]) ?_
      simp only [offerApply, initOfferSt]
      simpa [hpass'] using offerExec_of_fullExec I none {p.passed idx} hfull
    · have hst_eq : initSt (withOfferPick I p idx) =
          { initSt I with hand := p.kept idx ::ₘ (initSt I).hand } := rfl
      rw [hst_eq]
      exact (fullExec_initHand_irrel I (p.kept idx ::ₘ I.initHand)).mpr hfull
  · rintro ⟨idx, baseActs, hex, _, _⟩
    exact ⟨.pickSpell idx :: baseActs.map .base, hex⟩

/-- Immediate `A == B` collapse theorem: when `p.cardA = p.cardB`, `pickB` and `pickA` have
identical move-#0 executions and identical end states (`passed = {A} = {B}`). -/
theorem move0_collapse_of_card_eq (I : FullTurnInst U E S H T) (p : OfferPair)
    (hEq : p.cardA = p.cardB) (baseActs : List (FullAct U E S H T))
    (s_end : OfferTurnSt U E S H T) :
    OfferExec I (initOfferSt I p) (.pickSpell .pickB :: baseActs.map .base) s_end ↔
      OfferExec I (initOfferSt I p) (.pickSpell .pickA :: baseActs.map .base) s_end := by
  have hkept : p.kept .pickB = p.kept .pickA := by simp [OfferPair.kept, hEq]
  have hpass : p.passed .pickB = p.passed .pickA := by simp [OfferPair.passed, hEq]
  constructor <;> intro hex <;> cases hex with
  | cons hen htl =>
    exact .cons hen (by simpa [offerApply, initOfferSt, hkept, hpass] using htl)

end Wave43Operational

/-! ## Section 3: Exact Spell-Count, `ManaWell`, `Repeat`, Cantrip/Non-Cantrip Economy & `TurnSat` `pick_b` Equivalence -/

section TurnSatEconomy

/-- Summary of committed spell casts, `Repeat` bounces, voluntary non-cantrip discards,
ward surcharges, and `ManaWell` activation for a turn. -/
structure SpellPlan where
  casts : SpellId → ℕ
  bounced : SpellId → ℕ
  discards : SpellId → ℕ
  wardCost : ℕ
  usedManaWell : Bool

/-- Well-formedness of a `SpellPlan` (independent of hand / offer):
- Every bounce is a cast of a non-duration spell;
- Total bounces cannot exceed net consumed `.repeat` copies;
- Only non-cantrip spells may be voluntarily discarded;
- `usedManaWell = true` requires casting `.mana_well`. -/
def SpellPlan.WellFormed (pl : SpellPlan) : Prop :=
  (∀ s, pl.bounced s ≤ pl.casts s) ∧
  (∀ s, 0 < pl.bounced s → s.isDuration = false) ∧
  (∑ s : SpellId, pl.bounced s) ≤ pl.casts .repeat - pl.bounced .repeat ∧
  (∀ s, 0 < pl.discards s → s.isCantrip = false) ∧
  (pl.usedManaWell = true → 0 < pl.casts .mana_well)

/-- Net card copies of `s` consumed by casts (after `Repeat` bounces). -/
def SpellPlan.castConsumed (pl : SpellPlan) (s : SpellId) : ℕ :=
  pl.casts s - pl.bounced s

/-- Net card copies of `s` consumed by casts + voluntary discards. -/
def SpellPlan.netUsed (pl : SpellPlan) (s : SpellId) : ℕ :=
  pl.castConsumed s + pl.discards s

/-- **Exact required copies of spell `s` in hand** (handling the subtle `Repeat` edge case:
even if `casts s = bounced s = 1` and `discards s = 0` so `netUsed s = 0`, casting `s` once
still requires `1` copy of `s` in hand!). -/
def SpellPlan.reqCopies (pl : SpellPlan) (s : SpellId) : ℕ :=
  max (pl.netUsed s) (if 0 < pl.casts s then 1 else 0)

/-- Total mana gained from casting Cantrips (`+1` per cantrip cast). -/
def SpellPlan.cantripGain (pl : SpellPlan) : ℕ :=
  ∑ s : SpellId, if s.isCantrip then pl.casts s else 0

/-- Total effective spell mana cost (`0` if `ManaWell` is active, else base costs + ward). -/
def SpellPlan.effManaCost (pl : SpellPlan) : ℕ :=
  if pl.usedManaWell then 0 else (∑ s : SpellId, pl.casts s * s.manaCost) + pl.wardCost

/-- Total mana gained from voluntary non-cantrip discards (`+1` per discarded non-cantrip). -/
def SpellPlan.discardGain (pl : SpellPlan) : ℕ :=
  ∑ s : SpellId, pl.discards s

/-- Exact offer-augmented copy count of `s` in `h + {kept_idx}`. -/
def offerHandCount (h : Multiset SpellId) (p : OfferPair) (idx : OfferIdx) (s : SpellId) : ℕ :=
  h.count s + (if s = p.kept idx then 1 else 0)

theorem offerHandCount_eq_count_cons (h : Multiset SpellId) (p : OfferPair) (idx : OfferIdx)
    (s : SpellId) :
    offerHandCount h p idx s = (p.kept idx ::ₘ h).count s := by
  unfold offerHandCount
  by_cases hs : s = p.kept idx
  · subst hs; simp [Multiset.count_cons_self]
  · simp [hs, Multiset.count_cons_of_ne hs]

/-- Direct feasibility of `pl` (with explicit discards) under hand `h + {p.kept idx}` and initial mana `m₀`. -/
def SpellPlan.FeasibleUnder (pl : SpellPlan) (m₀ : ℤ) (h : Multiset SpellId)
    (p : OfferPair) (idx : OfferIdx) : Prop :=
  pl.WellFormed ∧
  (∀ s : SpellId, pl.reqCopies s ≤ offerHandCount h p idx s) ∧
  0 ≤ m₀ + (pl.cantripGain : ℤ) - (pl.effManaCost : ℤ) + (pl.discardGain : ℤ)

/-- Non-cantrip spell count in a base hand `h`. -/
def nonCantripHandCount (h : Multiset SpellId) : ℕ :=
  ∑ s : SpellId, if !s.isCantrip then h.count s else 0

/-- Non-cantrip copies consumed by casts in `pl` (before voluntary discards). -/
def SpellPlan.nonCantripCastConsumed (pl : SpellPlan) : ℕ :=
  ∑ s : SpellId, if !s.isCantrip then pl.castConsumed s else 0

/-- **Exact non-truncating `ℤ` non-cantrip headroom identity**:
for ANY offer choice `idx`, the total remaining discardable non-cantrip cards after casts is
`nonCantripHandCount h + 1[!(kept idx).isCantrip] - nonCantripCastConsumed pl` in `ℤ`! -/
theorem availNonCantrip_int_identity (h : Multiset SpellId) (p : OfferPair) (idx : OfferIdx)
    (pl : SpellPlan) (hcount : ∀ s, pl.castConsumed s ≤ offerHandCount h p idx s) :
    (∑ s : SpellId, if !s.isCantrip then ((offerHandCount h p idx s - pl.castConsumed s : ℕ) : ℤ) else 0) =
      (nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
        (pl.nonCantripCastConsumed : ℤ) := by
  have h1 : (∑ s : SpellId, if !s.isCantrip then ((offerHandCount h p idx s - pl.castConsumed s : ℕ) : ℤ) else 0) =
      (∑ s : SpellId, if !s.isCantrip then ((offerHandCount h p idx s : ℤ) - (pl.castConsumed s : ℤ)) else 0) := by
    apply Finset.sum_congr rfl
    intro s _
    split_ifs
    · exact Nat.cast_sub (hcount s)
    · rfl
  rw [h1]
  have h2 : (∑ s : SpellId, if !s.isCantrip then ((offerHandCount h p idx s : ℤ) - (pl.castConsumed s : ℤ)) else 0) =
      (∑ s : SpellId, if !s.isCantrip then (offerHandCount h p idx s : ℤ) else 0) -
        (∑ s : SpellId, if !s.isCantrip then (pl.castConsumed s : ℤ) else 0) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro s _
    split_ifs <;> ring
  rw [h2]
  have h3 : (∑ s : SpellId, if !s.isCantrip then (offerHandCount h p idx s : ℤ) else 0) =
      (∑ s : SpellId, if !s.isCantrip then (h.count s : ℤ) else 0) +
        (∑ s : SpellId, if !s.isCantrip then (if s = p.kept idx then (1 : ℤ) else 0) else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro s _
    unfold offerHandCount
    split_ifs <;> push_cast <;> ring
  rw [h3]
  have h4 : (∑ s : SpellId, if !s.isCantrip then (if s = p.kept idx then (1 : ℤ) else 0) else 0) =
      if !(p.kept idx).isCantrip then (1 : ℤ) else 0 := by
    rw [Finset.sum_eq_single (p.kept idx)]
    · simp
    · intro s _ hne; simp [hne]
    · intro hnot; exact absurd (Finset.mem_univ _) hnot
  rw [h4]
  unfold nonCantripHandCount SpellPlan.nonCantripCastConsumed
  push_cast
  rfl

/-- **`TurnSat` Single-Boolean-Switch (`pick_b`) Constraint System** (for a cast/bounce plan before
CardSettlement chooses exact discards):
- `mask.mem (OfferIdx.ofBool pickB) = true` (1 unit/restriction clause for `offer_alive`),
- `p.cardA = p.cardB → pickB = false` (1 symmetry-breaking unit clause),
- Base spells `s ∉ {A, B}`: `reqNoDisc s ≤ h.count s` (0 offer clauses!),
- At most 2 offer-coupled count clauses (`s = A` and `s = B`),
- 1 exact `ℤ` non-cantrip headroom inequality with `+(if !(kept pickB).isCantrip then 1 else 0)`. -/
def TurnSatOfferSat (m₀ : ℤ) (h : Multiset SpellId) (p : OfferPair) (mask : OfferMask)
    (pl : SpellPlan) (pickB : Bool) : Prop :=
  let idx := OfferIdx.ofBool pickB
  let reqNoDisc : SpellId → ℕ := fun s => max (pl.castConsumed s) (if 0 < pl.casts s then 1 else 0)
  pl.WellFormed ∧
  (∀ s, pl.discards s = 0) ∧
  mask.mem idx = true ∧
  (p.cardA = p.cardB → pickB = false) ∧
  (∀ s : SpellId, s ≠ p.cardA → s ≠ p.cardB → reqNoDisc s ≤ h.count s) ∧
  reqNoDisc p.cardA ≤ h.count p.cardA + (if !pickB ∨ p.cardA = p.cardB then 1 else 0) ∧
  reqNoDisc p.cardB ≤ h.count p.cardB + (if pickB ∨ p.cardA = p.cardB then 1 else 0) ∧
  0 ≤ m₀ + (pl.cantripGain : ℤ) - (pl.effManaCost : ℤ) +
        ((nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
          (pl.nonCantripCastConsumed : ℤ))

/-- Helper: greedily allocate `need` discards out of per-spell capacity `cap : SpellId → ℕ`
whenever `need ≤ ∑ s, cap s`. -/
private theorem exists_bounded_sum_le {α : Type*} [Fintype α] [DecidableEq α]
    (cap : α → ℕ) (need : ℕ) (hneed : need ≤ ∑ x : α, cap x) :
    ∃ d : α → ℕ, (∀ x, d x ≤ cap x) ∧ ∑ x : α, d x = need := by
  have hfin : ∀ (S : Finset α) (n : ℕ), n ≤ ∑ x ∈ S, cap x →
      ∃ d : α → ℕ, (∀ x ∈ S, d x ≤ cap x) ∧ (∀ x ∉ S, d x = 0) ∧ ∑ x ∈ S, d x = n := by
    intro S
    induction S using Finset.induction_on with
    | empty =>
      intro n hn
      simp only [Finset.sum_empty, Nat.le_zero] at hn
      exact ⟨fun _ => 0, by simp, by simp, by simp [hn]⟩
    | @insert a S ha ih =>
      intro n hn
      rw [Finset.sum_insert ha] at hn
      set take := min n (cap a)
      obtain ⟨d, hdle, hdout, hdsum⟩ := ih (n - take) (by omega)
      refine ⟨Function.update d a take, ?_, ?_, ?_⟩
      · intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hxS
        · simp [take]
        · rw [Function.update_of_ne (by rintro rfl; exact ha hxS)]; exact hdle x hxS
      · intro x hx
        have hne : x ≠ a := fun hEq => hx (hEq ▸ Finset.mem_insert_self a S)
        have hnotS : x ∉ S := fun hxS => hx (Finset.mem_insert_of_mem hxS)
        rw [Function.update_of_ne hne]; exact hdout x hnotS
      · rw [Finset.sum_insert ha, Function.update_self]
        have hsumS : ∑ x ∈ S, Function.update d a take x = ∑ x ∈ S, d x := by
          apply Finset.sum_congr rfl
          intro x hx
          exact Function.update_of_ne (show x ≠ a by rintro rfl; exact ha hx) take d
        rw [hsumS, hdsum]
        omega
  obtain ⟨d, hdle, _, hdsum⟩ := hfin Finset.univ need hneed
  exact ⟨d, fun x => hdle x (Finset.mem_univ x), hdsum⟩

/-- **Theorem 2 (`turnSat_pickB_iff_offer_feasible`)**:
For any cast/bounce plan `pl` (with `pl.discards = 0`), the `TurnSat` `pick_b` encoding is
satisfied by `pickB` **if and only if** `idx = OfferIdx.ofBool pickB` is alive in `mask`
(respecting `A == B` collapse) and there exists a valid non-cantrip voluntary-discard vector `d`
making `{ pl with discards := d }` feasible under `h + {p.kept idx}` (covering all count bounds,
`ManaWell`, `Repeat`, and cantrip/non-cantrip headroom simultaneously)! -/
theorem turnSat_pickB_iff_offer_feasible (m₀ : ℤ) (h : Multiset SpellId) (p : OfferPair)
    (mask : OfferMask) (pl : SpellPlan) (hnoDisc : ∀ s, pl.discards s = 0) (pickB : Bool) :
    TurnSatOfferSat m₀ h p mask pl pickB ↔
      (mask.mem (OfferIdx.ofBool pickB) = true ∧
       (p.cardA = p.cardB → pickB = false) ∧
       ∃ d : SpellId → ℕ, { pl with discards := d }.FeasibleUnder m₀ h p (OfferIdx.ofBool pickB)) := by
  set idx := OfferIdx.ofBool pickB
  have hcount_equiv :
      ((∀ s : SpellId, s ≠ p.cardA → s ≠ p.cardB →
          max (pl.castConsumed s) (if 0 < pl.casts s then 1 else 0) ≤ h.count s) ∧
       max (pl.castConsumed p.cardA) (if 0 < pl.casts p.cardA then 1 else 0) ≤
         h.count p.cardA + (if !pickB ∨ p.cardA = p.cardB then 1 else 0) ∧
       max (pl.castConsumed p.cardB) (if 0 < pl.casts p.cardB then 1 else 0) ≤
         h.count p.cardB + (if pickB ∨ p.cardA = p.cardB then 1 else 0)) ↔
      (∀ s : SpellId,
        max (pl.castConsumed s) (if 0 < pl.casts s then 1 else 0) ≤ offerHandCount h p idx s) := by
    constructor
    · rintro ⟨hother, hA, hB⟩ s
      by_cases hsA : s = p.cardA
      · subst hsA
        cases pickB with
        | false => simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept] using hA
        | true =>
          by_cases hAB : p.cardA = p.cardB
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB] using hA
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB] using hA
      · by_cases hsB : s = p.cardB
        · subst hsB
          cases pickB with
          | false =>
            have hAB : p.cardA ≠ p.cardB := fun hEq => hsA hEq.symm
            simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB, Ne.symm hAB] using hB
          | true =>
            simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept] using hB
        · have hne : s ≠ p.kept idx := by
            cases pickB <;> simp [idx, OfferIdx.ofBool, OfferPair.kept, hsA, hsB]
          simpa [offerHandCount, hne] using hother s hsA hsB
    · intro hall
      refine ⟨?_, ?_, ?_⟩
      · intro s hsA hsB
        have hne : s ≠ p.kept idx := by
          cases pickB <;> simp [idx, OfferIdx.ofBool, OfferPair.kept, hsA, hsB]
        simpa [offerHandCount, hne] using hall s
      · cases pickB with
        | false => simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept] using hall p.cardA
        | true =>
          by_cases hAB : p.cardA = p.cardB
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB] using hall p.cardA
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB] using hall p.cardA
      · cases pickB with
        | false =>
          by_cases hAB : p.cardA = p.cardB
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB] using hall p.cardB
          · simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept, hAB, Ne.symm hAB] using hall p.cardB
        | true => simpa [idx, OfferIdx.ofBool, offerHandCount, OfferPair.kept] using hall p.cardB
  constructor
  · rintro ⟨hwf, _, hmask, hsym, hother, hA, hB, hhead⟩
    have hall := hcount_equiv.mp ⟨hother, hA, hB⟩
    have hcastLe : ∀ s, pl.castConsumed s ≤ offerHandCount h p idx s :=
      fun s => le_trans (le_max_left _ _) (hall s)
    have hid := availNonCantrip_int_identity h p idx pl hcastLe
    -- Define per-spell non-cantrip discard capacity
    let cap : SpellId → ℕ := fun s =>
      if !s.isCantrip then offerHandCount h p idx s - pl.castConsumed s else 0
    have hcapSum : (∑ s : SpellId, cap s : ℤ) =
        (nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
          (pl.nonCantripCastConsumed : ℤ) := by
      rw [← hid]
      apply Finset.sum_congr rfl
      intro s _
      dsimp only [cap]
      split_ifs <;> simp
    set debt : ℤ := -(m₀ + (pl.cantripGain : ℤ) - (pl.effManaCost : ℤ))
    set need : ℕ := Int.toNat debt
    have hneedLe : need ≤ ∑ s : SpellId, cap s := by
      have hcapInt : ((∑ s : SpellId, cap s : ℕ) : ℤ) =
          (nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
            (pl.nonCantripCastConsumed : ℤ) := by
        simpa [Nat.cast_sum] using hcapSum
      have hneedInt : (need : ℤ) ≤ ((∑ s : SpellId, cap s : ℕ) : ℤ) := by
        rw [hcapInt]
        have hhead' : 0 ≤ m₀ + (pl.cantripGain : ℤ) - (pl.effManaCost : ℤ) +
            ((nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
              (pl.nonCantripCastConsumed : ℤ)) := hhead
        have hcapNonneg : (0 : ℤ) ≤
            (nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
              (pl.nonCantripCastConsumed : ℤ) := by
          rw [← hcapInt]; exact Nat.cast_nonneg _
        dsimp only [need, debt]
        omega
      exact_mod_cast hneedInt
    obtain ⟨d, hdle, hdsum⟩ := exists_bounded_sum_le cap need hneedLe
    refine ⟨hmask, hsym, d, ?_, ?_, ?_⟩
    · refine ⟨hwf.1, hwf.2.1, hwf.2.2.1, ?_, hwf.2.2.2.2⟩
      intro s hds
      have hcapPos : 0 < cap s := lt_of_lt_of_le hds (hdle s)
      dsimp only [cap] at hcapPos
      cases hc : s.isCantrip
      · rfl
      · simp [hc] at hcapPos
    · intro s
      unfold SpellPlan.reqCopies SpellPlan.netUsed
      dsimp only
      apply max_le
      · have hle := hdle s
        dsimp only [cap] at hle
        have hc := hcastLe s
        change pl.castConsumed s + d s ≤ offerHandCount h p idx s
        split_ifs at hle <;> omega
      · exact le_trans (le_max_right _ _) (hall s)
    · have hdg : ({ pl with discards := d } : SpellPlan).discardGain = need := hdsum
      have hcg : ({ pl with discards := d } : SpellPlan).cantripGain = pl.cantripGain := rfl
      have hmc : ({ pl with discards := d } : SpellPlan).effManaCost = pl.effManaCost := rfl
      rw [hdg, hcg, hmc]
      dsimp only [need, debt]
      omega
  · rintro ⟨hmask, hsym, d, hwf_d, hreq_d, hmana_d⟩
    have hwf : pl.WellFormed :=
      ⟨hwf_d.1, hwf_d.2.1, hwf_d.2.2.1, fun s hs => by simp [hnoDisc s] at hs, hwf_d.2.2.2.2⟩
    have hall : ∀ s : SpellId,
        max (pl.castConsumed s) (if 0 < pl.casts s then 1 else 0) ≤ offerHandCount h p idx s := by
      intro s
      have hle := hreq_d s
      unfold SpellPlan.reqCopies SpellPlan.netUsed at hle
      dsimp only at hle
      exact le_trans (max_le_max (Nat.le_add_right _ _) le_rfl) hle
    have hcastLe : ∀ s, pl.castConsumed s ≤ offerHandCount h p idx s :=
      fun s => le_trans (le_max_left _ _) (hall s)
    have hdiscBound : ((∑ s : SpellId, d s : ℕ) : ℤ) ≤
        (nonCantripHandCount h : ℤ) + (if !(p.kept idx).isCantrip then (1 : ℤ) else 0) -
          (pl.nonCantripCastConsumed : ℤ) := by
      rw [← availNonCantrip_int_identity h p idx pl hcastLe, Nat.cast_sum]
      apply Finset.sum_le_sum
      intro s _
      by_cases hds : 0 < d s
      · have hnc : s.isCantrip = false := hwf_d.2.2.2.1 s hds
        simp only [hnc, Bool.not_false, ↓reduceIte]
        have hle := le_trans (le_max_left _ _) (hreq_d s)
        have hle' : pl.castConsumed s + d s ≤ offerHandCount h p idx s := hle
        exact_mod_cast (show d s ≤ offerHandCount h p idx s - pl.castConsumed s by omega)
      · have hd0 : d s = 0 := by omega
        rw [hd0]
        split_ifs <;> simp
    obtain ⟨hother, hA, hB⟩ := hcount_equiv.mpr hall
    refine ⟨hwf, hnoDisc, hmask, hsym, hother, hA, hB, ?_⟩
    have hdg : ({ pl with discards := d } : SpellPlan).discardGain = ∑ s : SpellId, d s := rfl
    have hcg : ({ pl with discards := d } : SpellPlan).cantripGain = pl.cantripGain := rfl
    have hmc : ({ pl with discards := d } : SpellPlan).effManaCost = pl.effManaCost := rfl
    rw [hdg, hcg, hmc] at hmana_d
    exact by linarith

/-- **O(1) Clause Overhead Bound (`turnSat_offer_clause_overhead_O1`)**:
The number of `TurnSat` constraints that mention `pick_b` is at most `5` (1 `offer_alive`
restriction, 1 `A == B` symmetry unit, at most 2 per-spell count clauses for `{A, B}`, and 1
non-cantrip headroom term) — strictly constant `O(1)`, completely independent of the 46 spells
or board size! -/
def turnSatOfferClauseCount (p : OfferPair) : ℕ :=
  1 + -- offer_alive bit restriction
  (if p.cardA = p.cardB then 1 else 0) + -- A == B collapse unit
  (if p.cardA = p.cardB then 1 else 2) + -- distinct offer spell count constraints (≤ 2)
  1   -- single non-cantrip headroom delta term

theorem turnSat_offer_clause_overhead_O1 (p : OfferPair) :
    turnSatOfferClauseCount p ≤ 5 := by
  unfold turnSatOfferClauseCount
  split_ifs <;> omega

end TurnSatEconomy

/-! ## Section 4: Deferred `offer_alive` 4-Stage Pipeline — Soundness, Completeness & Monotone Narrowing -/

section DeferredPipeline

/-- Abstract 4-stage T2 feasibility predicates (`Combat -> PCB -> EndDurations -> CardSettlement`)
indexed by the chosen offer `idx : OfferIdx`. -/
structure StageFeasPreds (D1 D2 D3 D4 : Type*) where
  combat : D1 → OfferIdx → Bool
  pcb : D1 → D2 → OfferIdx → Bool
  endDur : D1 → D2 → D3 → OfferIdx → Bool
  settle : D1 → D2 → D3 → D4 → OfferIdx → Bool

/-- Exact 4-stage deferred `offer_alive` mask progression:
`m0 = initOfferMask p`, narrowed monotonically across `Combat -> PCB -> EndDurations -> CardSettlement`. -/
structure DeferredMaskTrace where
  m0 : OfferMask
  m1 : OfferMask
  m2 : OfferMask
  m3 : OfferMask
  m4 : OfferMask
  deriving DecidableEq, Repr

/-- Compute the exact `offer_alive` mask trace for a 4-stage declaration `(d1, d2, d3, d4)`. -/
def runDeferredMasks {D1 D2 D3 D4 : Type*} (F : StageFeasPreds D1 D2 D3 D4)
    (p : OfferPair) (d1 : D1) (d2 : D2) (d3 : D3) (d4 : D4) : DeferredMaskTrace :=
  let m0 := initOfferMask p
  let m1 := m0.narrow (F.combat d1)
  let m2 := m1.narrow (F.pcb d1 d2)
  let m3 := m2.narrow (F.endDur d1 d2 d3)
  let m4 := m3.narrow (F.settle d1 d2 d3 d4)
  ⟨m0, m1, m2, m3, m4⟩

/-- **Theorem 3a (`offer_alive_monotone_narrowing`)**:
`offer_alive` narrows monotonically across `Root → Combat → PCB → EndDurations → CardSettlement`,
and at EVERY stage `k`, bit `idx` is alive iff `idx` survived `initOfferMask` and all stages `1..k`. -/
theorem offer_alive_monotone_narrowing {D1 D2 D3 D4 : Type*} (F : StageFeasPreds D1 D2 D3 D4)
    (p : OfferPair) (d1 : D1) (d2 : D2) (d3 : D3) (d4 : D4) :
    let tr := runDeferredMasks F p d1 d2 d3 d4
    tr.m4.submask tr.m3 ∧ tr.m3.submask tr.m2 ∧ tr.m2.submask tr.m1 ∧ tr.m1.submask tr.m0 ∧
    (∀ idx, tr.m1.mem idx = true ↔
      (initOfferMask p).mem idx = true ∧ F.combat d1 idx = true) ∧
    (∀ idx, tr.m2.mem idx = true ↔
      (initOfferMask p).mem idx = true ∧ F.combat d1 idx = true ∧ F.pcb d1 d2 idx = true) ∧
    (∀ idx, tr.m3.mem idx = true ↔
      (initOfferMask p).mem idx = true ∧ F.combat d1 idx = true ∧ F.pcb d1 d2 idx = true ∧
      F.endDur d1 d2 d3 idx = true) ∧
    (∀ idx, tr.m4.mem idx = true ↔
      (initOfferMask p).mem idx = true ∧ F.combat d1 idx = true ∧ F.pcb d1 d2 idx = true ∧
      F.endDur d1 d2 d3 idx = true ∧ F.settle d1 d2 d3 d4 idx = true) := by
  dsimp only [runDeferredMasks]
  refine ⟨OfferMask.narrow_submask _ _, OfferMask.narrow_submask _ _,
          OfferMask.narrow_submask _ _, OfferMask.narrow_submask _ _, ?_, ?_, ?_, ?_⟩
  · intro idx; simp [OfferMask.mem_narrow]
  · intro idx; simp [OfferMask.mem_narrow, and_assoc]
  · intro idx; simp [OfferMask.mem_narrow, and_assoc]
  · intro idx; simp [OfferMask.mem_narrow, and_assoc]

/-- **Theorem 3b (`prune_zero_mask_sound`)**:
Pruning immediately whenever `offer_alive == 0b00` at ANY stage (`m1`, `m2`, or `m3`) is 100% sound:
no completion `(d2, d3, d4)` can ever revive a dead bit or produce a surviving `CardSettlement` choice. -/
theorem prune_zero_mask_sound {D1 D2 D3 D4 : Type*} (F : StageFeasPreds D1 D2 D3 D4)
    (p : OfferPair) (d1 : D1) (d2 : D2) (d3 : D3) (d4 : D4) :
    let tr := runDeferredMasks F p d1 d2 d3 d4
    (tr.m1.nonempty = false → tr.m4 = OfferMask.zero) ∧
    (tr.m2.nonempty = false → tr.m4 = OfferMask.zero) ∧
    (tr.m3.nonempty = false → tr.m4 = OfferMask.zero) := by
  have hmono := offer_alive_monotone_narrowing F p d1 d2 d3 d4
  dsimp only at hmono ⊢
  set tr := runDeferredMasks F p d1 d2 d3 d4
  have hzero_of_sub : ∀ {m : OfferMask}, tr.m4.submask m → m.nonempty = false → tr.m4 = OfferMask.zero := by
    intro m hsub hne
    rcases hm : tr.m4 with ⟨a, b⟩
    have ha : a = false := by
      cases a with
      | false => rfl
      | true =>
        have ha1 : tr.m4.mem .pickA = true := by simp [hm, OfferMask.mem]
        have hm1 := (OfferMask.nonempty_iff m).mpr ⟨.pickA, hsub .pickA ha1⟩
        rw [hne] at hm1; cases hm1
    have hb : b = false := by
      cases b with
      | false => rfl
      | true =>
        have hb1 : tr.m4.mem .pickB = true := by simp [hm, OfferMask.mem]
        have hm1 := (OfferMask.nonempty_iff m).mpr ⟨.pickB, hsub .pickB hb1⟩
        rw [hne] at hm1; cases hm1
    simp [ha, hb, OfferMask.zero]
  refine ⟨hzero_of_sub (OfferMask.submask_trans hmono.1 (OfferMask.submask_trans hmono.2.1 hmono.2.2.1)),
          hzero_of_sub (OfferMask.submask_trans hmono.1 hmono.2.1),
          hzero_of_sub hmono.1⟩

/-- **Theorem 3c (`cardSettlement_nn_branch_exact`)**:
At `CardSettlement` entry (mask `m3` after `Combat -> PCB -> EndDurations`):
- If `m3.isSingleton = true` (`0b01` or `0b10`), `idx` is uniquely forced (`m3.forcedIdx = some idx`),
  so EVERY legal `CardSettlement` completion has `idx' = idx` (ZERO NN branching needed!).
- ONLY when `m3.needsNNBranch = true` (`m3 = 0b11`, which forces `p.cardA ≠ p.cardB`) can two
  distinct offer choices reach `CardSettlement`. -/
theorem cardSettlement_nn_branch_exact {D1 D2 D3 D4 : Type*} (F : StageFeasPreds D1 D2 D3 D4)
    (p : OfferPair) (d1 : D1) (d2 : D2) (d3 : D3) (d4 : D4) :
    let tr := runDeferredMasks F p d1 d2 d3 d4
    (∀ idx, tr.m3.forcedIdx = some idx →
      ∀ idx', tr.m4.mem idx' = true → idx' = idx) ∧
    (tr.m3.needsNNBranch = true → p.cardA ≠ p.cardB) := by
  have hmono := offer_alive_monotone_narrowing F p d1 d2 d3 d4
  dsimp only at hmono ⊢
  set tr := runDeferredMasks F p d1 d2 d3 d4
  refine ⟨?_, ?_⟩
  · intro idx hforced idx' hmem4
    exact (OfferMask.forcedIdx_unique hforced).2 idx' (hmono.1 idx' hmem4)
  · intro hnn hEq
    have hsub30 : tr.m3.submask tr.m0 :=
      OfferMask.submask_trans hmono.2.1 (OfferMask.submask_trans hmono.2.2.1 hmono.2.2.2.1)
    have hmemB3 : tr.m3.mem .pickB = true := by
      unfold OfferMask.needsNNBranch at hnn
      rw [Bool.and_eq_true] at hnn
      exact hnn.2
    have hmemB0 : tr.m0.mem .pickB = true := hsub30 .pickB hmemB3
    have hm0 : tr.m0 = OfferMask.onlyA := (initOfferMask_collapse_eq p hEq).1
    rw [hm0] at hmemB0
    simp [OfferMask.onlyA, OfferMask.mem] at hmemB0

/-! ### Operational Bridge to Faithful 46-Spell `Pipeline6Realizes` -/

section OperationalBridge

variable {U E S H T : Type}
variable [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
variable [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]

/-- Noncomputable exact 4-stage feasibility predicates on `FullTurnInst` + `Pipeline6Decl`,
matching the 4 T2 deferred stages:
1. `Combat` (`Fates + CombatMoves + CombatSpells`: `stage1_fates`, `stage2_combatSet`, `stage3_combatSpells_terrains`),
2. `PCB` (`PostCombatBoard`: `stage4_postCombatBoard`),
3. `EndDurations` (`stage5_endDurations`),
4. `CardSettlement` (`stage6_settlement` + `LegalEndTurn`). -/
noncomputable def pipelineStagePreds (I : FullTurnInst U E S H T) (p : OfferPair) :
    StageFeasPreds
      ((E → EnemyFate) × Finset U × (Terrain4 → Option H))
      (H → Option T)
      (Stage5EndDurationsDecl E H)
      Stage6SettlementDecl where
  combat d1 idx :=
    let I' := withOfferPick I p idx
    let (fates, C, terr3) := d1
    @decide
      (∃ (t_pre t_combat t_cspell : List (FullAct U E S H T))
         (s1 s2 s3 : FullTurnSt U E S H T),
        FullExec I' (initSt I') t_pre s1 ∧
        FullExec I' s1 t_combat s2 ∧
        FullExec I' s2 t_cspell s3 ∧
        (t_pre = [] ∨ t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]) ∧
        (∀ a ∈ t_combat, IsStage2CombatAct fates C a) ∧
        (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) ∧
        s2.eFate = fates ∧ s3.eFate = fates ∧
        CombatSplitInvariant I' C s2 ∧ CombatSplitInvariant I' C s3 ∧
        s3.terrains = terr3)
      (Classical.propDecidable _)
  pcb d1 d2 idx :=
    let I' := withOfferPick I p idx
    let (fates, C, terr3) := d1
    @decide
      (∃ (t_pre t_combat t_cspell t_pcb : List (FullAct U E S H T))
         (s1 s2 s3 s4 : FullTurnSt U E S H T),
        FullExec I' (initSt I') t_pre s1 ∧
        FullExec I' s1 t_combat s2 ∧
        FullExec I' s2 t_cspell s3 ∧
        FullExec I' s3 t_pcb s4 ∧
        (t_pre = [] ∨ t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]) ∧
        (∀ a ∈ t_combat, IsStage2CombatAct fates C a) ∧
        (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) ∧
        (∀ a ∈ t_pcb, IsStage4PCBAct a) ∧
        Stage2CausallyMinimal I' s1 s2 s3 s4 t_combat t_cspell t_pcb ∧
        s2.eFate = fates ∧ s3.eFate = fates ∧ s4.eFate = fates ∧
        CombatSplitInvariant I' C s2 ∧ CombatSplitInvariant I' C s3 ∧
        s3.terrains = terr3 ∧
        (∀ h, friendlyHexType s4 h = d2 h))
      (Classical.propDecidable _)
  endDur d1 d2 d3 idx :=
    let I' := withOfferPick I p idx
    let (fates, C, terr3) := d1
    @decide
      (∃ (t_pre t_combat t_cspell t_pcb t_end : List (FullAct U E S H T))
         (s1 s2 s3 s4 s5 : FullTurnSt U E S H T),
        FullExec I' (initSt I') t_pre s1 ∧
        FullExec I' s1 t_combat s2 ∧
        FullExec I' s2 t_cspell s3 ∧
        FullExec I' s3 t_pcb s4 ∧
        FullExec I' s4 t_end s5 ∧
        (t_pre = [] ∨ t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]) ∧
        (∀ a ∈ t_combat, IsStage2CombatAct fates C a) ∧
        (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) ∧
        (∀ a ∈ t_pcb, IsStage4PCBAct a) ∧
        (∀ a ∈ t_end, IsStage5EndDurAct a) ∧
        Stage2CausallyMinimal I' s1 s2 s3 s4 t_combat t_cspell t_pcb ∧
        s2.eFate = fates ∧ s3.eFate = fates ∧ s4.eFate = fates ∧ s5.eFate = fates ∧
        CombatSplitInvariant I' C s2 ∧ CombatSplitInvariant I' C s3 ∧
        s3.terrains = terr3 ∧
        (∀ h, friendlyHexType s4 h = d2 h) ∧
        (∀ h, friendlyHexType s5 h = d2 h) ∧
        s5.terrains = d3.terrainsFinal ∧
        s5.blockades = d3.blockades ∧
        s5.oppManaDrains = d3.oppManaDrains ∧
        s5.eDur = d3.eDur ∧
        (∀ e, s5.eFate e = .keep → s5.ePos e = d3.ePosFinal e))
      (Classical.propDecidable _)
  settle d1 d2 d3 d4 idx :=
    let I' := withOfferPick I p idx
    let D : Pipeline6Decl U E H T :=
      { stage1_fates := d1.1
        stage2_combatSet := d1.2.1
        stage3_combatSpells_terrains := d1.2.2
        stage4_postCombatBoard := d2
        stage5_endDurations := d3
        stage6_settlement := d4 }
    @decide
      (∃ (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
         (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
        Pipeline6Realizes I' D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6)
      (Classical.propDecidable _)

/-- Helper: extract the 4-stage mask trace for a `Pipeline6Decl`. -/
noncomputable def pipelineDeferredTrace (I : FullTurnInst U E S H T) (p : OfferPair)
    (D : Pipeline6Decl U E H T) : DeferredMaskTrace :=
  runDeferredMasks (pipelineStagePreds I p) p
    (D.stage1_fates, D.stage2_combatSet, D.stage3_combatSpells_terrains)
    D.stage4_postCombatBoard D.stage5_endDurations D.stage6_settlement

/-- **Theorem 4a (`deferred_pipeline_sound_and_exact_iff`)**:
For ANY `Pipeline6Decl` `D` and canonical offer choice `idx` (`(initOfferMask p).mem idx = true`),
the deferred 4-stage `offer_alive` pipeline reaches `CardSettlement` with bit `idx` alive
(`tr.m4.mem idx = true`) **if and only if** `D` has a full legal 6-stage operational realization
under `withOfferPick I p idx` — which in turn executes legally as canonical move-#0 replay
`[.pickSpell idx] ++ baseActs.map .base` from `initOfferSt I p` to `LegalOfferEndTurn`! -/
theorem deferred_pipeline_sound_and_exact_iff (I : FullTurnInst U E S H T) (p : OfferPair)
    (D : Pipeline6Decl U E H T) (idx : OfferIdx)
    (hinit : (initOfferMask p).mem idx = true) :
    (pipelineDeferredTrace I p D).m4.mem idx = true ↔
      ∃ (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
        (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
        Pipeline6Realizes (withOfferPick I p idx) D
          t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 := by
  have hmono := offer_alive_monotone_narrowing (pipelineStagePreds I p) p
    (D.stage1_fates, D.stage2_combatSet, D.stage3_combatSpells_terrains)
    D.stage4_postCombatBoard D.stage5_endDurations D.stage6_settlement
  dsimp only [pipelineDeferredTrace] at hmono ⊢
  rw [hmono.2.2.2.2.2.2.2 idx]
  constructor
  · rintro ⟨_, _, _, _, hset⟩
    simpa [pipelineStagePreds] using hset
  · rintro ⟨t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5, s6, hreal⟩
    obtain ⟨he1, he2, he3, he4, he5, he6,
            hmwF, hmwT,
            ha2, ha3, ha4, ha5,
            hmin2,
            hsetEq, hsetNC, hsetLen, hrepEq, hleg6,
            hf2, hf3, hf4, hf5, hf6,
            hcs2, hcs3, hterr3,
            hft4, hft5, hft6,
            hterr5, hblk5, hmd5, hedur5, hepos5, hfri6⟩ := hreal
    have hpre_disj : t_pre = [] ∨ t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell] := by
      cases hmw : D.stage6_settlement.usedManaWell
      · exact Or.inl (hmwF hmw)
      · exact Or.inr (hmwT hmw)
    refine ⟨hinit, ?_, ?_, ?_, ?_⟩
    · simp only [pipelineStagePreds, decide_eq_true_eq]
      exact ⟨t_pre, t_combat, t_cspell, s1, s2, s3,
             he1, he2, he3, hpre_disj, ha2, ha3, hf2, hf3, hcs2, hcs3, hterr3⟩
    · simp only [pipelineStagePreds, decide_eq_true_eq]
      exact ⟨t_pre, t_combat, t_cspell, t_pcb, s1, s2, s3, s4,
             he1, he2, he3, he4, hpre_disj, ha2, ha3, ha4, hmin2,
             hf2, hf3, hf4, hcs2, hcs3, hterr3, hft4⟩
    · simp only [pipelineStagePreds, decide_eq_true_eq]
      exact ⟨t_pre, t_combat, t_cspell, t_pcb, t_end, s1, s2, s3, s4, s5,
             he1, he2, he3, he4, he5, hpre_disj, ha2, ha3, ha4, ha5, hmin2,
             hf2, hf3, hf4, hf5, hcs2, hcs3, hterr3, hft4, hft5,
             hterr5, hblk5, hmd5, hedur5, hepos5⟩
    · simp only [pipelineStagePreds, decide_eq_true_eq]
      exact ⟨t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5, s6,
             he1, he2, he3, he4, he5, he6,
             hmwF, hmwT, ha2, ha3, ha4, ha5, hmin2,
             hsetEq, hsetNC, hsetLen, hrepEq, hleg6,
             hf2, hf3, hf4, hf5, hf6, hcs2, hcs3, hterr3,
             hft4, hft5, hft6, hterr5, hblk5, hmd5, hedur5, hepos5, hfri6⟩

/-- **Soundness Corollary (`deferred_pipeline_sound_to_offerExec`)**:
Any surviving `(D, idx)` at `CardSettlement` (`tr.m4.mem idx = true`) yields a legal canonical
move-#0 Wave 43 operational turn `[.pickSpell idx] ++ baseActs.map .base` reaching `LegalOfferEndTurn`. -/
theorem deferred_pipeline_sound_to_offerExec (I : FullTurnInst U E S H T) (p : OfferPair)
    (D : Pipeline6Decl U E H T) (idx : OfferIdx)
    (hsurv : (pipelineDeferredTrace I p D).m4.mem idx = true) :
    ∃ (baseActs : List (FullAct U E S H T)) (s6 : FullTurnSt U E S H T),
      OfferExec I (initOfferSt I p) (.pickSpell idx :: baseActs.map .base) ⟨s6, none, {p.passed idx}⟩ ∧
      LegalOfferEndTurn ⟨s6, none, {p.passed idx}⟩ := by
  have hmono := offer_alive_monotone_narrowing (pipelineStagePreds I p) p
    (D.stage1_fates, D.stage2_combatSet, D.stage3_combatSpells_terrains)
    D.stage4_postCombatBoard D.stage5_endDurations D.stage6_settlement
  have hinit : (initOfferMask p).mem idx = true := (hmono.2.2.2.2.2.2.2 idx).mp hsurv |>.1
  obtain ⟨t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5, s6, hreal⟩ :=
    (deferred_pipeline_sound_and_exact_iff I p D idx hinit).mp hsurv
  let allActs := t_pre ++ t_combat ++ t_cspell ++ t_pcb ++ t_end ++ t_settle
  have hfe' : FullExec (withOfferPick I p idx) (initSt (withOfferPick I p idx)) allActs s6 :=
    fullExec_append
      (fullExec_append
        (fullExec_append
          (fullExec_append
            (fullExec_append hreal.1 hreal.2.1) hreal.2.2.1)
          hreal.2.2.2.1)
        hreal.2.2.2.2.1)
      hreal.2.2.2.2.2.1
  have hfe : FullExec I { initSt I with hand := p.kept idx ::ₘ (initSt I).hand } allActs s6 :=
    (fullExec_initHand_irrel I (p.kept idx ::ₘ I.initHand)).mp hfe'
  refine ⟨allActs, s6, ?_, ⟨rfl, hreal.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩⟩
  refine .cons (by simp [offerEnabled, initOfferSt]) ?_
  simpa [offerApply, initOfferSt] using offerExec_of_fullExec I none {p.passed idx} hfe

/-- **Theorem 4b (`deferred_offer_pipeline6_dominance_complete`)**:
Full Wave 43 Soundness + Dominance-Completeness lifting `pipeline_6stage_dominance_complete`:
For **EVERY** legal Wave 43 operational turn `acts` from `initOfferSt I p` to `s_end` with
`LegalOfferEndTurn s_end` (with `PickSpell` occurring ANYWHERE in the turn), there exist a
canonical offer index `idx'` (`(initOfferMask p).mem idx' = true`), a `Pipeline6Decl` `D`, and a
canonical move-#0 operational realization reaching `s6` such that:
1. All 4 deferred masks `m1, m2, m3, m4` remain nonempty (`bit idx'` survives every stage — ZERO
   premature pruning!),
2. `OfferExec I (initOfferSt I p) (.pickSpell idx' :: baseActs.map .base) ⟨s6, none, s_end.passed⟩`,
3. `Dominates (eotSummary I s6) (eotSummary I s_end.st)`! -/
theorem deferred_offer_pipeline6_dominance_complete (I : FullTurnInst U E S H T) (p : OfferPair)
    {acts : List (OfferTurnAct U E S H T)} {s_end : OfferTurnSt U E S H T}
    (hex : OfferExec I (initOfferSt I p) acts s_end)
    (hleg : LegalOfferEndTurn s_end) :
    ∃ (idx' : OfferIdx) (D : Pipeline6Decl U E H T)
      (baseActs : List (FullAct U E S H T)) (s6 : FullTurnSt U E S H T),
      let tr := pipelineDeferredTrace I p D
      tr.m1.nonempty = true ∧ tr.m2.nonempty = true ∧ tr.m3.nonempty = true ∧
      tr.m4.mem idx' = true ∧
      OfferExec I (initOfferSt I p) (.pickSpell idx' :: baseActs.map .base) ⟨s6, none, s_end.passed⟩ ∧
      LegalOfferEndTurn ⟨s6, none, s_end.passed⟩ ∧
      Dominates (eotSummary I s6) (eotSummary I s_end.st) := by
  obtain ⟨idx, origActs, _, hfull_orig, hpass_eq⟩ :=
    (midTurn_pickSpell_iff_move0_pickSpell I p s_end hleg).mp ⟨acts, hex⟩
  set idx' := p.canonIdx idx
  have hinit' : (initOfferMask p).mem idx' = true := initOfferMask_mem_canonIdx p idx
  have hinst_eq : withOfferPick I p idx' = withOfferPick I p idx := by
    simp [withOfferPick, idx', OfferPair.kept_canonIdx]
  have hpass' : s_end.passed = {p.passed idx'} := by
    rw [hpass_eq, OfferPair.passed_canonIdx]
  rw [← hinst_eq] at hfull_orig
  obtain ⟨D, t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5, s6, hreal, hdom⟩ :=
    pipeline_6stage_dominance_complete (withOfferPick I p idx') hfull_orig hleg.2
  have hsurv : (pipelineDeferredTrace I p D).m4.mem idx' = true :=
    (deferred_pipeline_sound_and_exact_iff I p D idx' hinit').mpr
      ⟨t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5, s6, hreal⟩
  have hmono := offer_alive_monotone_narrowing (pipelineStagePreds I p) p
    (D.stage1_fates, D.stage2_combatSet, D.stage3_combatSpells_terrains)
    D.stage4_postCombatBoard D.stage5_endDurations D.stage6_settlement
  have hm3 : (pipelineDeferredTrace I p D).m3.nonempty = true :=
    (OfferMask.nonempty_iff _).mpr ⟨idx', hmono.1 idx' hsurv⟩
  have hm2 : (pipelineDeferredTrace I p D).m2.nonempty = true :=
    (OfferMask.nonempty_iff _).mpr ⟨idx', hmono.2.1 idx' (hmono.1 idx' hsurv)⟩
  have hm1 : (pipelineDeferredTrace I p D).m1.nonempty = true :=
    (OfferMask.nonempty_iff _).mpr ⟨idx', hmono.2.2.1 idx' (hmono.2.1 idx' (hmono.1 idx' hsurv))⟩
  let allActs := t_pre ++ t_combat ++ t_cspell ++ t_pcb ++ t_end ++ t_settle
  have hfe' : FullExec (withOfferPick I p idx') (initSt (withOfferPick I p idx')) allActs s6 :=
    fullExec_append
      (fullExec_append
        (fullExec_append
          (fullExec_append
            (fullExec_append hreal.1 hreal.2.1) hreal.2.2.1)
          hreal.2.2.2.1)
        hreal.2.2.2.2.1)
      hreal.2.2.2.2.2.1
  have hfe : FullExec I { initSt I with hand := p.kept idx' ::ₘ (initSt I).hand } allActs s6 :=
    (fullExec_initHand_irrel I (p.kept idx' ::ₘ I.initHand)).mp hfe'
  have heot_eq : ∀ st, eotSummary (withOfferPick I p idx') st = eotSummary I st := fun _ => rfl
  rw [heot_eq, heot_eq] at hdom
  refine ⟨idx', D, allActs, s6, hm1, hm2, hm3, hsurv, ?_, ⟨rfl, hreal.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩, hdom⟩
  refine .cons (by simp [offerEnabled, initOfferSt]) ?_
  rw [hpass']
  simpa [offerApply, initOfferSt] using offerExec_of_fullExec I none {p.passed idx'} hfe

/-- **Top-Level Soundness & Completeness Equivalence (`legal_offer_turn_exists_iff_deferred_pipeline_admits`)**:
A legal Wave 43 canonical move-#0 turn `[.pickSpell idx, m_1, ..., m_k, EndPhase]` (equivalently,
ANY legal Wave 43 turn with `PickSpell` anywhere before `EndPhase`) exists from
`(I, offered = Some(A, B))` **if and only if** the deferred 4-stage `offer_alive` pipeline admits
a declaration `D` reaching `CardSettlement` with a surviving bit `idx'` (`m4.mem idx' = true`,
with all intermediate masks `m1, m2, m3` nonempty). -/
theorem legal_offer_turn_exists_iff_deferred_pipeline_admits (I : FullTurnInst U E S H T)
    (p : OfferPair) :
    (∃ (idx : OfferIdx) (baseActs : List (FullAct U E S H T)) (s_end : OfferTurnSt U E S H T),
        OfferExec I (initOfferSt I p) (.pickSpell idx :: baseActs.map .base) s_end ∧
        LegalOfferEndTurn s_end) ↔
      (∃ (D : Pipeline6Decl U E H T) (idx' : OfferIdx),
        let tr := pipelineDeferredTrace I p D
        tr.m1.nonempty = true ∧ tr.m2.nonempty = true ∧ tr.m3.nonempty = true ∧
        tr.m4.mem idx' = true) := by
  constructor
  · rintro ⟨idx, baseActs, s_end, hex, hleg⟩
    obtain ⟨idx', D, _, _, hm1, hm2, hm3, hsurv, _, _, _⟩ :=
      deferred_offer_pipeline6_dominance_complete I p hex hleg
    exact ⟨D, idx', hm1, hm2, hm3, hsurv⟩
  · rintro ⟨D, idx', _, _, _, hsurv⟩
    obtain ⟨baseActs, s6, hex, hleg⟩ :=
      deferred_pipeline_sound_to_offerExec I p D idx' hsurv
    exact ⟨idx', baseActs, ⟨s6, none, {p.passed idx'}⟩, hex, hleg⟩

end OperationalBridge

end DeferredPipeline

/-! ## Section 5: Zero-Wasted-Branching Theorem & Exact Step-Counted Complexity (`StepM`) -/

section ZeroWastedBranching

open Minions.SpellAlgorithmComplexity

/-- Exact stage-relevance classification of every one of the 46 Minions spells across the 3
pre-settlement T2 stages (`Combat`, `PCB`, `EndDurations`).
Note: `mana_well` and `repeat` are economy meta-spells that can aid any spell stage, and Hook (f)
terrain buffs (`shield`/`protection`/`persistent`) can unlock terrain entry in Combat/PCB. -/
structure StageRel where
  combat : Bool
  pcb : Bool
  endDur : Bool
  deriving DecidableEq, Repr

/-- Exact conservative stage-relevance table for all 46 `SpellId`s. -/
def spellStageRel : SpellId → StageRel
  -- Cat 1a/1b/1c (combat damage/finishers/extra attacks)
  | .fester | .dismember | .unsummon | .critical_hit
  | .cleave | .sunder | .into_the_void | .unholy_might => ⟨true, false, false⟩
  -- Cat 2a (displacement/doom; also Hook (b) non-lethal Keep->Chip in EndDur)
  | .stumble | .double_stumble | .force_back | .wild_card | .trap | .impending_doom =>
      ⟨true, false, true⟩
  -- Cat 2b (terrain; CombatSpells + Hook (b) post-board terrain)
  | .normalize | .firestorm | .earthquake | .flood | .whirlwind | .terraform =>
      ⟨true, false, true⟩
  -- Cat 3a/3b (friendly positioning & spawn enablers: PCB only)
  | .reposition | .portal | .retreat
  | .spawn | .lesser_spawn | .farspawn | .raise_zombie => ⟨false, true, false⟩
  -- Cat 4a Hook (f) pre-move terrain-entry buffs (`shield`/`protection`/`persistent`)
  | .shield | .protection | .persistent => ⟨true, true, true⟩
  -- Cat 4a Hook (f2) pre-displacement `wing_clip`
  | .wing_clip => ⟨true, false, true⟩
  -- Pure Cat 4a/4b/4c EOT durations (EndDurations ONLY — zero Combat & zero PCB relevance!)
  | .weaken | .nerf | .ray_of_enfeeblement | .freeze_ray | .lumbering | .shackle
  | .drain
  | .taunt | .sticky | .absorb | .undying | .soul_catcher => ⟨false, false, true⟩
  -- Cat 4c `blockade` (Hook (c)/(d) PCB anchor + EndDurations)
  | .blockade => ⟨false, true, true⟩
  -- Cat 4d meta-economy (`mana_well`/`repeat`)
  | .mana_well | .repeat => ⟨true, true, true⟩

/-- Exact executable step-counted stage feasibility evaluator for Wave 43 deferred `offer_alive`:
- `m = 0b00`: `0` solver calls (`0` steps).
- `m = 0b01` or `0b10`: `1` solver call (for the sole surviving branch).
- `m = 0b11`:
  - Neither `A` nor `B` relevant to this stage (`!relA && !relB`): **1 call** on base hand (`baseCheck`).
  - Only `A` relevant (`relA && !relB`): **1 call** on `baseCheck` first; if feasible, by
    hand-monotonicity BOTH `A` and `B` are feasible (`0b11` in **1 call**!); only if `baseCheck`
    fails do we run `checkA` to test whether `A` unlocks the stage (`0b01` vs `0b00`).
  - Only `B` relevant (`!relA && relB`): symmetric!
  - Both `A` and `B` relevant (`relA && relB`): `2` calls (`checkA` and `checkB`, `≤ 2x`). -/
def evalStageDeferred (m : OfferMask) (relA relB : Bool)
    (baseCheck checkA checkB : StepM Bool) : StepM OfferMask :=
  match m.aliveA, m.aliveB with
  | false, false => StepM.pure OfferMask.zero
  | true, false =>
      checkA.map (fun ok => ⟨ok, false⟩)
  | false, true =>
      checkB.map (fun ok => ⟨false, ok⟩)
  | true, true =>
      match relA, relB with
      | false, false =>
          baseCheck.map (fun ok => ⟨ok, ok⟩)
      | true, false =>
          baseCheck.bind fun okBase =>
            if okBase then StepM.pure OfferMask.both
            else checkA.map (fun okA => ⟨okA, false⟩)
      | false, true =>
          baseCheck.bind fun okBase =>
            if okBase then StepM.pure OfferMask.both
            else checkB.map (fun okB => ⟨false, okB⟩)
      | true, true =>
          checkA.bind fun okA =>
            checkB.map (fun okB => ⟨okA, okB⟩)

/-- **Exactness of `evalStageDeferred`**:
Under hand-monotonicity (`baseCheck = true → checkA = true ∧ checkB = true`) and stage-irrelevance
(`!relA → checkA = baseCheck`, `!relB → checkB = baseCheck`), `evalStageDeferred` computes the
EXACT narrowed `OfferMask` (`m.narrow feas`)! -/
theorem evalStageDeferred_exact (m : OfferMask) (relA relB : Bool)
    (baseCheck checkA checkB : StepM Bool)
    (hmonoA : baseCheck.val = true → checkA.val = true)
    (hmonoB : baseCheck.val = true → checkB.val = true)
    (hirrelA : relA = false → checkA.val = baseCheck.val)
    (hirrelB : relB = false → checkB.val = baseCheck.val) :
    (evalStageDeferred m relA relB baseCheck checkA checkB).val =
      m.narrow (fun idx => match idx with | .pickA => checkA.val | .pickB => checkB.val) := by
  rcases m with ⟨a, b⟩
  cases a <;> cases b
  · rfl
  · rfl
  · rfl
  · cases relA <;> cases relB
    · simp [evalStageDeferred, OfferMask.narrow, hirrelA rfl, hirrelB rfl]
    · simp only [evalStageDeferred, StepM.bind_val, OfferMask.narrow, Bool.true_and]
      cases hb : baseCheck.val
      · simp [hirrelA rfl, hb]
      · simp [OfferMask.both, hmonoA hb, hmonoB hb]
    · simp only [evalStageDeferred, StepM.bind_val, OfferMask.narrow, Bool.true_and]
      cases hb : baseCheck.val
      · simp [hirrelB rfl, hb]
      · simp [OfferMask.both, hmonoA hb, hmonoB hb]
    · simp [evalStageDeferred, OfferMask.narrow]

/-- **Exact Step Bounds of `evalStageDeferred`**:
1. `0` steps when `m = 0b00`;
2. `≤ C` (`1x`) when `m` is singleton (`0b01`/`0b10`, including ALL `A == B` offers!);
3. `≤ C` (`1x`, ZERO extra work!) when neither `A` nor `B` touches the stage (`!relA && !relB`);
4. `≤ C` (`1x`, ZERO extra work!) when at most one of `{A, B}` touches the stage AND `baseCheck` succeeds;
5. `≤ 2 * C` (`≤ 2x`) unconditionally in EVERY case! -/
theorem evalStageDeferred_step_bounds (m : OfferMask) (relA relB : Bool)
    (baseCheck checkA checkB : StepM Bool) (C : ℕ)
    (hCbase : baseCheck.steps ≤ C) (hCA : checkA.steps ≤ C) (hCB : checkB.steps ≤ C) :
    let res := evalStageDeferred m relA relB baseCheck checkA checkB
    (m = OfferMask.zero → res.steps = 0) ∧
    (m.isSingleton = true → res.steps ≤ C) ∧
    (relA = false ∧ relB = false → res.steps ≤ C) ∧
    (((relA = true ∧ relB = false) ∨ (relA = false ∧ relB = true)) ∧ baseCheck.val = true →
      res.steps ≤ C) ∧
    res.steps ≤ 2 * C := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hm; subst hm; rfl
  · intro hs
    rcases m with ⟨a, b⟩
    cases a <;> cases b <;> simp [OfferMask.isSingleton] at hs
    · exact hCB
    · exact hCA
  · rintro ⟨hA, hB⟩
    subst hA; subst hB
    rcases m with ⟨a, b⟩
    cases a <;> cases b <;> simp [evalStageDeferred] <;> omega
  · rintro ⟨hxor, hbase⟩
    rcases m with ⟨a, b⟩
    cases a <;> cases b
    · simp [evalStageDeferred]
    · exact hCB
    · exact hCA
    · rcases hxor with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp [evalStageDeferred, hbase] <;> omega
  · rcases m with ⟨a, b⟩
    cases a <;> cases b
    · simp [evalStageDeferred]
    · simp [evalStageDeferred]; omega
    · simp [evalStageDeferred]; omega
    · cases relA <;> cases relB
      · simp [evalStageDeferred]; omega
      · simp only [evalStageDeferred, StepM.bind_steps]
        cases baseCheck.val <;> simp <;> omega
      · simp only [evalStageDeferred, StepM.bind_steps]
        cases baseCheck.val <;> simp <;> omega
      · simp only [evalStageDeferred, StepM.bind_steps, StepM.map_steps]
        omega

/-- **Theorem 5 (`deferred_tree_zero_root_branching`)**:
Tree-level complexity comparison between **Naive Root Splitting** (`PickOffer(0 | 1)` at the T2 root)
and **Wave 43 Deferred `offer_alive`** over a T2 lattice search with `N_c` Combat nodes, `N_p` PCB
nodes, `N_e` EndDurations nodes, per-stage check costs `(C_c, C_p, C_e)`, and `N_s` CardSettlement
leaves (of which `N_s_both ≤ N_s` survive with `offer_alive == 0b11`):
1. **Root branching factor**: `1` (deferred) vs `2` (naive root split when `A ≠ B`) — **0 root branching**!
2. **Pre-settlement tree nodes visited**: `N_c + N_p + N_e` (`1x`) vs `2 * (N_c + N_p + N_e)` (`2x`).
3. **Stage check cost multiplier `stageMult (relA relB : Bool)`**:
   - `1` whenever `!relA ∧ !relB` (zero extra work),
   - `1` on all base-feasible nodes whenever at most one of `{A, B}` is relevant to that stage,
   - `≤ 2` ONLY when both `A` and `B` belong to that stage's spell class (or single-relevant base-fail).
4. **Total worst-case check work** is ALWAYS strictly `≤` Naive Root Splitting, and achieves exact
   `1x` (2× speedup!) on every non-conflicting stage (and across ALL stages when `A == B` or
   when `offer_alive` narrows to a singleton!). -/
def naiveRootBranchFactor (p : OfferPair) : ℕ :=
  if p.cardA = p.cardB then 1 else 2

def deferredRootBranchFactor (_p : OfferPair) : ℕ := 1

def stageCheckMult (relA relB : Bool) (allBaseFeas : Bool) : ℕ :=
  if !relA && !relB then 1
  else if (relA != relB) && allBaseFeas then 1
  else 2

theorem deferred_tree_zero_root_branching (p : OfferPair)
    (N_c N_p N_e C_c C_p C_e : ℕ) (baseC baseP baseE : Bool) :
    let rA := spellStageRel p.cardA
    let rB := spellStageRel p.cardB
    let naiveNodes := naiveRootBranchFactor p * (N_c + N_p + N_e)
    let defNodes := deferredRootBranchFactor p * (N_c + N_p + N_e)
    let defCheckCost :=
      if p.cardA = p.cardB then
        N_c * C_c + N_p * C_p + N_e * C_e
      else
        stageCheckMult rA.combat rB.combat baseC * (N_c * C_c) +
        stageCheckMult rA.pcb rB.pcb baseP * (N_p * C_p) +
        stageCheckMult rA.endDur rB.endDur baseE * (N_e * C_e)
    let naiveCheckCost := naiveRootBranchFactor p * (N_c * C_c + N_p * C_p + N_e * C_e)
    -- (1) Zero root branching (1 vs 2 when A ≠ B)
    deferredRootBranchFactor p = 1 ∧
    (p.cardA ≠ p.cardB → naiveNodes = 2 * defNodes) ∧
    -- (2) Always ≤ naive check work
    defCheckCost ≤ naiveCheckCost ∧
    -- (3) Exact 1x check work on Combat when neither A nor B is a combat spell
    (rA.combat = false ∧ rB.combat = false → stageCheckMult rA.combat rB.combat baseC = 1) ∧
    -- (4) Exact 1x check work on PCB when neither A nor B is a PCB spell
    (rA.pcb = false ∧ rB.pcb = false → stageCheckMult rA.pcb rB.pcb baseP = 1) ∧
    -- (5) Exact 1x check work on EndDur when neither A nor B is an EndDur spell
    (rA.endDur = false ∧ rB.endDur = false → stageCheckMult rA.endDur rB.endDur baseE = 1) ∧
    -- (6) Exact 1x check work on any stage with ≤ 1 relevant card when base-feasible
    (∀ a b : Bool, (a = false ∨ b = false) → stageCheckMult a b true = 1) ∧
    -- (7) Never exceeds 2x on any stage
    (∀ a b f : Bool, stageCheckMult a b f ≤ 2) := by
  dsimp only [deferredRootBranchFactor, naiveRootBranchFactor, stageCheckMult]
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro hne; simp [hne]
  · by_cases hEq : p.cardA = p.cardB
    · simp [hEq]
    · simp only [hEq, ↓reduceIte]
      have hc : (if (!(spellStageRel p.cardA).combat && !(spellStageRel p.cardB).combat) = true then 1
                 else if (((spellStageRel p.cardA).combat != (spellStageRel p.cardB).combat) && baseC) = true then 1
                 else 2) ≤ 2 := by split_ifs <;> omega
      have hp : (if (!(spellStageRel p.cardA).pcb && !(spellStageRel p.cardB).pcb) = true then 1
                 else if (((spellStageRel p.cardA).pcb != (spellStageRel p.cardB).pcb) && baseP) = true then 1
                 else 2) ≤ 2 := by split_ifs <;> omega
      have he : (if (!(spellStageRel p.cardA).endDur && !(spellStageRel p.cardB).endDur) = true then 1
                 else if (((spellStageRel p.cardA).endDur != (spellStageRel p.cardB).endDur) && baseE) = true then 1
                 else 2) ≤ 2 := by split_ifs <;> omega
      have h1 := Nat.mul_le_mul_right (N_c * C_c) hc
      have h2 := Nat.mul_le_mul_right (N_p * C_p) hp
      have h3 := Nat.mul_le_mul_right (N_e * C_e) he
      linarith
  · rintro ⟨h1, h2⟩; simp [h1, h2]
  · rintro ⟨h1, h2⟩; simp [h1, h2]
  · rintro ⟨h1, h2⟩; simp [h1, h2]
  · intro a b hab; cases a <;> cases b <;> simp at hab ⊢
  · intro a b f; split_ifs <;> omega

/-! ### Exact 46-Spell Taxonomy Statistics (Machine-Checked via `decide`) -/

/-- Exact counts of the 46 spells touching each pre-settlement stage. -/
theorem spellId_combat_rel_count :
    (univ.filter (fun s : SpellId => (spellStageRel s).combat)).card = 26 := by decide

theorem spellId_pcb_rel_count :
    (univ.filter (fun s : SpellId => (spellStageRel s).pcb)).card = 13 := by decide

theorem spellId_endDur_rel_count :
    (univ.filter (fun s : SpellId => (spellStageRel s).endDur)).card = 31 := by decide

/-- Helper: counting non-conflicting pairs `!(f p.1 && f p.2)` in `SpellId × SpellId` via
`46² - |{s | f s}|²`. -/
private theorem card_pair_not_both (f : SpellId → Bool) :
    (univ.filter (fun p : SpellId × SpellId => !(f p.1 && f p.2))).card =
      46 * 46 - (univ.filter (fun s : SpellId => f s)).card * (univ.filter (fun s : SpellId => f s)).card := by
  let S := univ.filter (fun s : SpellId => f s)
  have hcompl : (univ.filter (fun p : SpellId × SpellId => !(f p.1 && f p.2))).card +
      (univ.filter (fun p : SpellId × SpellId => f p.1 && f p.2)).card =
      (univ : Finset (SpellId × SpellId)).card := by
    have hdisj : Disjoint
        (univ.filter (fun p : SpellId × SpellId => !(f p.1 && f p.2)))
        (univ.filter (fun p : SpellId × SpellId => f p.1 && f p.2)) := by
      rw [Finset.disjoint_filter]; intro p _ h1 h2; simp [h2] at h1
    rw [← Finset.card_union_of_disjoint hdisj]
    congr 1
    ext p
    cases h1 : f p.1 <;> cases h2 : f p.2 <;> simp [h1, h2]
  have hprod : univ.filter (fun p : SpellId × SpellId => f p.1 && f p.2) = S ×ˢ S := by
    ext ⟨a, b⟩; simp [S]
  have huniv : (univ : Finset (SpellId × SpellId)).card = 46 * 46 := by
    rw [Finset.card_univ, Fintype.card_prod, spellId_card]
  have hprodCard : (univ.filter (fun p : SpellId × SpellId => f p.1 && f p.2)).card =
      (univ.filter (fun s : SpellId => f s)).card * (univ.filter (fun s : SpellId => f s)).card := by
    rw [hprod, Finset.card_product]
  omega

/-- Out of all `46 × 46 = 2116` ordered `(A, B)` offer pairs:
- `46` pairs have `A == B` (immediately auto-collapsed to `0b01`, 100% `1x` work);
- `1440 / 2116` (`68.1%`) have AT MOST ONE combat-relevant card (`!(A.combat && B.combat)`);
- `1947 / 2116` (`92.0%`) have AT MOST ONE PCB-relevant card (`!(A.pcb && B.pcb)`);
- `1155 / 2116` (`54.6%`) have AT MOST ONE EndDur-relevant card (`!(A.endDur && B.endDur)`). -/
theorem offer_pair_collapse_and_nonconflict_counts :
    (univ.filter (fun p : SpellId × SpellId => p.1 = p.2)).card = 46 ∧
    (univ.filter (fun p : SpellId × SpellId => !((spellStageRel p.1).combat && (spellStageRel p.2).combat))).card = 1440 ∧
    (univ.filter (fun p : SpellId × SpellId => !((spellStageRel p.1).pcb && (spellStageRel p.2).pcb))).card = 1947 ∧
    (univ.filter (fun p : SpellId × SpellId => !((spellStageRel p.1).endDur && (spellStageRel p.2).endDur))).card = 1155 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hdiag : univ.filter (fun p : SpellId × SpellId => p.1 = p.2) =
        (univ : Finset SpellId).image (fun s => (s, s)) := by
      ext ⟨a, b⟩; simp [eq_comm]
    rw [hdiag, Finset.card_image_of_injective _ (fun a b h => (Prod.mk.inj h).1),
        Finset.card_univ, spellId_card]
  · rw [card_pair_not_both (fun s => (spellStageRel s).combat), spellId_combat_rel_count]
  · rw [card_pair_not_both (fun s => (spellStageRel s).pcb), spellId_pcb_rel_count]
  · rw [card_pair_not_both (fun s => (spellStageRel s).endDur), spellId_endDur_rel_count]

end ZeroWastedBranching

end Minions.SpellDeferredOffer
