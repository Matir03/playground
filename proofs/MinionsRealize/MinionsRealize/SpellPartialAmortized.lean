import MinionsRealize.SpellTightness
import MinionsRealize.SpellAlgorithmComplexity
import MinionsRealize.SpellAmortizedComplexity

/-!
# Incremental Partial-Query T2 Lattice Amortization Model

This module formalizes and machine-checks the **Incremental Partial-Query T2 Lattice Model**
used in `minions-engine`'s `Stage::Fates | Stage::Moves | Stage::PostCombatBoard` search
(`direct_spell_dp.rs`, `legal.rs`, `steps.rs`, `pcb.rs`, `lattice.rs`), establishing five
machine-checked pillars (zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms):

1. **Section 1 — Exact Signature-Collapsed Partial-Query Model (`partial_sig_collapse_sound_and_complexity`)**:
   * Models an incremental partial query `(E_kill, E_stay, E_open, F_fixed, F_open)` over a board
     of side length `L` (`rhombusBoardCells L = L²`, `hexBoardCells L = 3L² - 3L + 1`).
   * Collapses each open friend `f ∈ F_open` from up to `L²` reachable hexes to its distinct
     maximal target-attack signatures `s_f = |maxSigs(f)| ≤ min(2^|T|, L²)`, proving `s_f = 1`
     for every open friend outside `N(T)`.
   * Proves: (a) signature collapse preserves optimistic feasibility (`↔`) for ANY monotone
     combat+spell allocation predicate, (b) exact product collapse
     `∏_{f ∈ F_open} s_f = ∏_{f ∈ F_open ∩ N(T)} s_f ≤ (L²)^|F_open|`, and (c) exact executable
     `StepM` step count for the signature-collapsed enumerator.

2. **Section 2 — Partial-Query Optimistic Relaxation Soundness & Minimal UNSAT-Core Extraction (`partial_relaxation_minimal_core_sound`)**:
   * Models optimistic partial relaxation (open enemies = 0-cost `STAY`, open friends choose any
     reachable target-attack signature without move-cycle deadlock) under explicit sound guards
     (`noDispAttackPosGain ∧ noTerrainUnblock ∧ noUnmodeledB3RepeatW5`).
   * Defines `minCoreOf` containing **ONLY** the fixed target kills/unsummons in the failing
     subset `S ⊆ T` and the fixed moves of friends whose fixed destination prevented them from
     reaching `S` — **strictly excluding** unrelated `TARGET_STAY` fixes and unrelated fixed
     friend moves.
   * Proves `minCoreOf` is a valid `SpellTightness.SoundRefutationOracle` refuting all
     `3^(n - |minCore|)` binary partial lattice nodes, AND proves the **exact pruning
     amplification factor**: returning `minCore` instead of full `fixes` multiplies pruned
     partial lattice nodes by **`3^(|fixes| - |minCore|)`** (generalized to
     `(|α| + 1)^(|fixes| - |minCore|)`).

3. **Section 3 — `UNDECIDED` / Complete-Only Contagion Separation Theorem (`undecided_contagion_exponential_separation`)**:
   * Proves an exact **`2^(n - |c|)` to `3^(n - |c|)`** exponential separation over a partial
     assignment space refining a dead core `c`:
     - Any complete-only refuter (which escalates/fails to refute when `!all_fixed`) visits at
       least `2^(n - |c|)` leaves and `2^(n - |c| + 1) - 1` distinct partial nodes along a fixed
       variable ordering (and fails to prune all `3^(n - |c|)` nodes across orderings).
     - Any false-`UNDECIDED` (`no_nogood`) solver fails to record `c` and pays `K` full solves
       across any duplicate-free stream of `K` queries refining `c` (`K = 2^(n - |c|)` or
       `3^(n - |c|)`).
     - A sound partial-query refuter emitting `minCore` into a nogood table evaluates `c`
       **at most ONCE** (`1` solve) and prunes all `K - 1` remaining queries in `O(|c|)` each!

4. **Section 4 — Downward-Monotone PCB Pruning Soundness & Necessary-Condition Counterexamples (`pcb_downward_monotone_sound_and_boundaries`)**:
   * **(a) Soundness (`pcb_downward_monotone_prune_sound`):** Under existential partial
     feasibility (`is_complete = false`: `∃ valid completion B ⊇ S`), exact `Infeasible(S ∪ {x})`
     implies `Infeasible(S' ∪ {x})` for EVERY superset `S' ⊇ S` (covering chained spawns where a
     newly spawned unit anchors later spawns), AND when `NO_MOVE` quantifies existentially over
     reachable Necromancer destinations, `Infeasible(NO_MOVE, S ∪ {x})` implies
     `Infeasible(necro_move, S' ∪ {x})` for EVERY committed `necro_move` and `S' ⊇ S`.
   * **(b) Boundary Counterexamples (`pcb_boundary_counterexamples`):** Explicit finite
     counterexamples proving downward-monotone pruning is **UNSOUND** if:
     (i) triggered by `Capped` instead of exact `Infeasible`,
     (ii) triggered by `is_complete = true` (chained anchor/portal witness `{1}` invalid alone,
          `{0, 1}` valid!), OR
     (iii) applied across `NO_MOVE = stay → necro_move` when `NO_MOVE` is NOT existentially
           quantified over Necromancer destinations.

5. **Section 5 — Full Incremental Partial-Query `Q`-Query Amortized Complexity Theorem (`partial_lattice_amortized_bound`)**:
   * Executable state machine `execPartialStream` partitioning `Q` parent-to-child partial
     queries on a fixed `base` into `Q_wit + Q_ng + Q_hall + Q_dp + Q_fb = Q`.
   * Proves exact pointwise oracle soundness (`partial_inc_stream_sound`), exact `ℕ` total bound,
     exact `ℚ`-amortized per-query bound, zero-`TurnSat`-init when `Q_fb = 0`, and concrete
     `board10` numerical operation-count bounds (`board10_partial_concrete_bounds`), keeping ALL
     parameters `(L, u, e, m, s_max, t, k_disp, Δ_disp, k_1a, k_1b, k_1c, k_mw, k_rep, Φ, r_ex, c_max, Q)`
     strictly separate!

## Scope & Modeling Boundary
* **Operationally derived from executable step-counted / inductive Lean models:**
  - Signature-collapse `↔` preservation, `s_f ≤ min(2^|T|, L²)`, `s_f = 1` outside `N(T)`,
    `∏_{F_open} s_f = ∏_{F_open ∩ N(T)} s_f ≤ (L²)^|F_open|`, and `sigCollapseSearch` step bounds
    (Section 1).
  - Concrete optimistic partial relaxation soundness, `minCoreOf` exclusion of unrelated
    `TARGET_STAY` / friend moves, `SoundRefutationOracle` validity, and exact
    `(|α|+1)^(|fixes|-|minCore|)` / `3^(|fixes|-|minCore|)` pruning amplification (Section 2).
  - Exact `2^(n-|c|)` / `2^(n-|c|+1)-1` / `3^(n-|c|)` vs `1`-solve exponential separation for
    complete-only and false-`UNDECIDED` solvers vs partial-query minimal-core nogoods (Section 3).
  - Downward-monotone PCB pruning soundness (spawn supersets, chained spawns, existential
    `NO_MOVE → necro_move`) and all three explicit finite boundary counterexamples (Section 4).
  - Exact 5-way query partition `Q_wit + Q_ng + Q_hall + Q_dp + Q_fb = Q`, one-shot lazy
    `baseSetup` and `turnSatInit` latches (`0` builds if `Q_fb = 0`, `≤ 1` if `Q_fb > 0`),
    pointwise cache/nogood/PCB-prune soundness, `T_hall_partial` linkage to
    `SpellTightness.spell_hall_bound_poly_time`, and `ℕ`/`ℚ` amortized bounds (Section 5).
* **Parameterized abstract leaf/overhead constants (not measured Rust/CaDiCaL wall-clock timings):**
  - Per-bucket primitive cost weights `T_wit_agree`, `T_ng_check`, `T_dp_partial`, `T_base_setup`,
    `T_sat_init`, and `T_sat_solve` are explicit symbolic cost-model formulas over
    `PartialAmortizedParams` (extending `SpellAmortizedComplexity.AmortizedParams`), not derived
    from compiled x86/C++ CaDiCaL cycle counts.
  - Concrete `board10` bounds in Section 5 evaluate these symbolic cost formulas directly; their
    correspondence to `minions-engine` relies on the Rust implementation threading minimal UNSAT
    cores from `direct_spell_dp.rs`/`steps.rs` into `lattice.rs`, maintaining tightened sound
    `disp_tier2_may_help` guards, and propagating only exact `PcbFeasVerdict::Infeasible`
    under existential `!is_complete` semantics.
-/

namespace Minions.SpellPartialAmortized

set_option linter.unusedSectionVars false

open Finset
open Minions.SpellTightness
open Minions.SpellAlgorithmComplexity
open Minions.SpellAmortizedComplexity

/-! ## Section 1: Exact Signature-Collapsed Partial-Query Model -/

section PartialSigCollapse

/-- Partial enemy fate declaration in an incremental T2 lattice query. -/
inductive PartialFate
  | kill
  | stay
  | openFate
  deriving DecidableEq, Repr

/-- Partial friendly move declaration in an incremental T2 lattice query. -/
inductive PartialMove (Cell : Type)
  | fixed (d : Cell)
  | openMove
  deriving DecidableEq, Repr

/-- Incremental partial combat query `(E_kill, E_stay, E_open, F_fixed, F_open)` over board cells
`Cell`, friendly units `U`, and enemy units `E`. -/
structure PartialCombatQuery (U E Cell : Type) where
  enemyFate : E → PartialFate
  friendMove : U → PartialMove Cell
  /-- Reachable non-`TARGET_STAY` destination hexes for each friend `f` when open. -/
  reach : U → Finset Cell
  /-- Whether friend `f` standing at destination `d` can attack enemy `e`. -/
  canAttack : U → Cell → E → Bool

variable {U E Cell : Type} [Fintype U] [Fintype E] [Fintype Cell]
variable [DecidableEq U] [DecidableEq E] [DecidableEq Cell]

/-- Fixed kill/unsummon combat targets `E_kill = T`. -/
def E_kill (q : PartialCombatQuery U E Cell) : Finset E :=
  univ.filter fun e => q.enemyFate e = .kill

/-- Fixed `TARGET_STAY` enemies `E_stay`. -/
def E_stay (q : PartialCombatQuery U E Cell) : Finset E :=
  univ.filter fun e => q.enemyFate e = .stay

/-- Open (undecided) enemies `E_open`. -/
def E_open (q : PartialCombatQuery U E Cell) : Finset E :=
  univ.filter fun e => q.enemyFate e = .openFate

/-- Friends with a fixed move destination `F_fixed`. -/
def F_fixed (q : PartialCombatQuery U E Cell) : Finset U :=
  univ.filter fun f =>
    (match q.friendMove f with | .fixed _ => true | .openMove => false) = true

/-- Open (undecided) friends `F_open`. -/
def F_open (q : PartialCombatQuery U E Cell) : Finset U :=
  univ.filter fun f =>
    (match q.friendMove f with | .openMove => true | .fixed _ => false) = true

/-- Target-attack signature of friend `f` standing at cell `d`: the subset of combat targets
`T = E_kill q` reachable by `f` from `d`. -/
def targetSig (q : PartialCombatQuery U E Cell) (f : U) (d : Cell) : Finset E :=
  (E_kill q).filter fun e => q.canAttack f d e = true

theorem targetSig_subset_E_kill (q : PartialCombatQuery U E Cell) (f : U) (d : Cell) :
    targetSig q f d ⊆ E_kill q :=
  filter_subset _ _

/-- All target-attack signatures achievable by open friend `f` over its reachable hexes. -/
def allSigs (q : PartialCombatQuery U E Cell) (f : U) : Finset (Finset E) :=
  (q.reach f).image (targetSig q f)

/-- Distinct **maximal** target-attack signatures achievable by open friend `f` (dropping strictly
dominated signatures `s ⊂ s'`). -/
def maxSigs (q : PartialCombatQuery U E Cell) (f : U) : Finset (Finset E) :=
  (allSigs q f).filter fun s => ∀ s' ∈ allSigs q f, s ⊆ s' → s' = s

/-- Active open friends in the attack neighborhood `N(T)`: those open friends having at least one
reachable hex that can attack at least one combat target in `T = E_kill q`. -/
def activeOpenFriends (q : PartialCombatQuery U E Cell) : Finset U :=
  (F_open q).filter fun f => ∃ d ∈ q.reach f, (targetSig q f d).Nonempty

/-- Number of distinct maximal target-attack signatures `s_f` of friend `f`. -/
def sigCount (q : PartialCombatQuery U E Cell) (f : U) : ℕ :=
  (maxSigs q f).card

/-- Every finite nonempty family of finsets containing `s` has a maximal element `m ⊇ s`. -/
private lemma exists_maximal_superset {α : Type} [DecidableEq α]
    (A : Finset (Finset α)) {s : Finset α} (hs : s ∈ A) :
    ∃ m ∈ A, s ⊆ m ∧ ∀ t ∈ A, m ⊆ t → t = m := by
  let S := A.filter fun t => s ⊆ t
  have hS : S.Nonempty := ⟨s, mem_filter.2 ⟨hs, subset_rfl⟩⟩
  obtain ⟨m, hmS, hm_max⟩ := S.exists_max_image Finset.card hS
  obtain ⟨hmA, hsm⟩ := mem_filter.1 hmS
  refine ⟨m, hmA, hsm, fun t htA hmt => ?_⟩
  have htS : t ∈ S := mem_filter.2 ⟨htA, hsm.trans hmt⟩
  have hcard : t.card ≤ m.card := hm_max t htS
  exact (eq_of_subset_of_card_le hmt hcard).symm

/-- Every reachable target-attack signature is contained in a maximal signature in `maxSigs q f`. -/
theorem exists_maxSig_superset (q : PartialCombatQuery U E Cell) (f : U)
    {d : Cell} (hd : d ∈ q.reach f) :
    ∃ m ∈ maxSigs q f, targetSig q f d ⊆ m := by
  have hmem : targetSig q f d ∈ allSigs q f := mem_image_of_mem _ hd
  obtain ⟨m, hmA, hsub, hmax⟩ := exists_maximal_superset (allSigs q f) hmem
  exact ⟨m, mem_filter.2 ⟨hmA, hmax⟩, hsub⟩

/-- **Signature Count Upper Bound:** For every open friend `f`,
`s_f ≤ min (2 ^ |T|) (q.reach f).card`. -/
theorem sigCount_le_min (q : PartialCombatQuery U E Cell) (f : U) :
    sigCount q f ≤ min (2 ^ (E_kill q).card) (q.reach f).card := by
  unfold sigCount
  apply le_min
  · have hsub : maxSigs q f ⊆ (E_kill q).powerset := by
      intro s hs
      have hsA : s ∈ allSigs q f := (mem_filter.1 hs).1
      obtain ⟨d, _, rfl⟩ := mem_image.1 hsA
      exact mem_powerset.2 (targetSig_subset_E_kill q f d)
    calc (maxSigs q f).card ≤ (E_kill q).powerset.card := card_le_card hsub
      _ = 2 ^ (E_kill q).card := card_powerset _
  · calc (maxSigs q f).card ≤ (allSigs q f).card := card_le_card (filter_subset _ _)
      _ ≤ (q.reach f).card := card_image_le

/-- Board-geometry corollary: on a rhombus `L × L` board (`N_grid(L) = L²`) or regular hex board
(`N_hex(L) = 3L² - 3L + 1`), if `|reach(f)| ≤ N_grid(L)` then
`s_f ≤ min (2 ^ |T|) (N_grid(L)) ≤ min (2 ^ |T|) (N_hex(L))`. -/
theorem sigCount_le_board_min (q : PartialCombatQuery U E Cell) (f : U) (L : ℕ)
    (hL : 1 ≤ L) (hreach : (q.reach f).card ≤ rhombusBoardCells L) :
    sigCount q f ≤ min (2 ^ (E_kill q).card) (rhombusBoardCells L) ∧
    min (2 ^ (E_kill q).card) (rhombusBoardCells L) ≤
      min (2 ^ (E_kill q).card) (hexBoardCells L) := by
  have h1 := sigCount_le_min q f
  have hgeo := rhombusBoardCells_le_hexBoardCells L hL
  constructor
  · exact le_min (h1.trans (min_le_left _ _)) ((h1.trans (min_le_right _ _)).trans hreach)
  · exact le_min (min_le_left _ _) ((min_le_right _ _).trans hgeo)

/-- **Zero-Branching Outside `N(T)`:** Every open friend `f ∉ N(T)` (with nonempty reachable set,
e.g. staying at its origin) has `maxSigs q f = {∅}` and therefore `s_f = 1`! -/
theorem sigCount_eq_one_outside_NT (q : PartialCombatQuery U E Cell) {f : U}
    (hf_open : f ∈ F_open q) (hf_not : f ∉ activeOpenFriends q)
    (hreach_ne : (q.reach f).Nonempty) :
    maxSigs q f = {∅} ∧ sigCount q f = 1 := by
  have hall_empty : ∀ d ∈ q.reach f, targetSig q f d = ∅ := by
    intro d hd
    by_contra hne
    have hnon : (targetSig q f d).Nonempty := nonempty_iff_ne_empty.2 hne
    exact hf_not (mem_filter.2 ⟨hf_open, d, hd, hnon⟩)
  have hall_eq : allSigs q f = {∅} := by
    ext s
    simp only [allSigs, mem_image, mem_singleton]
    constructor
    · rintro ⟨d, hd, rfl⟩; exact hall_empty d hd
    · rintro rfl
      obtain ⟨d, hd⟩ := hreach_ne
      exact ⟨d, hd, hall_empty d hd⟩
  have hmax_eq : maxSigs q f = {∅} := by
    unfold maxSigs
    rw [hall_eq]
    ext s
    simp only [mem_filter, mem_singleton]
    constructor
    · exact And.left
    · rintro rfl; exact ⟨rfl, fun _ ht _ => ht⟩
  exact ⟨hmax_eq, by simp [sigCount, hmax_eq]⟩

/-- **Exact Product Collapse:** Multiplying `s_f` across ALL open friends equals the product over
ONLY active open friends `F_open ∩ N(T)`! -/
theorem prod_sigCount_eq_active (q : PartialCombatQuery U E Cell)
    (hreach_ne : ∀ f ∈ F_open q, (q.reach f).Nonempty) :
    ∏ f ∈ F_open q, sigCount q f = ∏ f ∈ activeOpenFriends q, sigCount q f := by
  symm
  apply prod_subset (filter_subset _ _)
  intro f hf_open hf_not
  exact (sigCount_eq_one_outside_NT q hf_open hf_not (hreach_ne f hf_open)).2

/-- Comparison against naive hex branching:
`∏_{f ∈ F_open ∩ N(T)} s_f ≤ ∏_{f ∈ F_open} |reach(f)| ≤ (L²)^|F_open|`. -/
theorem prod_sigCount_le_naive_hex (q : PartialCombatQuery U E Cell) (L : ℕ)
    (hreach_ne : ∀ f ∈ F_open q, (q.reach f).Nonempty)
    (hreach_le : ∀ f ∈ F_open q, (q.reach f).card ≤ rhombusBoardCells L) :
    ∏ f ∈ activeOpenFriends q, sigCount q f ≤ ∏ f ∈ F_open q, (q.reach f).card ∧
    ∏ f ∈ F_open q, (q.reach f).card ≤ (rhombusBoardCells L) ^ (F_open q).card := by
  rw [← prod_sigCount_eq_active q hreach_ne]
  constructor
  · exact prod_le_prod fun f _ => (sigCount_le_min q f).trans (min_le_right _ _)
  · calc ∏ f ∈ F_open q, (q.reach f).card
        ≤ ∏ _f ∈ F_open q, rhombusBoardCells L :=
          prod_le_prod fun f hf => hreach_le f hf
      _ = (rhombusBoardCells L) ^ (F_open q).card := by simp

/-- Valid destination assignment for friend `f` in partial query `q`. -/
def ValidHexChoice (q : PartialCombatQuery U E Cell) (f : U) (d : Cell) : Prop :=
  match q.friendMove f with
  | .fixed d₀ => d = d₀
  | .openMove => d ∈ q.reach f

/-- Valid maximal-signature assignment for friend `f` in partial query `q`. -/
def ValidMaxSigChoice (q : PartialCombatQuery U E Cell) (f : U) (s : Finset E) : Prop :=
  match q.friendMove f with
  | .fixed d₀ => s = targetSig q f d₀
  | .openMove => s ∈ maxSigs q f

/-- Optimistic feasibility over full hex assignments for a target-signature predicate `P`. -/
def HexOptFeasible (q : PartialCombatQuery U E Cell) (P : (U → Finset E) → Prop) : Prop :=
  ∃ choice : U → Cell, (∀ f, ValidHexChoice q f (choice f)) ∧ P (fun f => targetSig q f (choice f))

/-- Optimistic feasibility over signature-collapsed maximal signatures for predicate `P`. -/
def MaxSigOptFeasible (q : PartialCombatQuery U E Cell) (P : (U → Finset E) → Prop) : Prop :=
  ∃ sig : U → Finset E, (∀ f, ValidMaxSigChoice q f (sig f)) ∧ P sig

/-- Monotonicity of a combat+spell allocation feasibility predicate in friends' target-attack sets:
expanding any friend's attackable target set can only preserve or enable killing allocations. -/
def MonotoneInSigs (P : (U → Finset E) → Prop) : Prop :=
  ∀ A B : U → Finset E, (∀ f, A f ⊆ B f) → P A → P B

/-- **Exact Soundness & Completeness of Signature Collapse (`hexOptFeasible_iff_maxSigOptFeasible`)**:
For EVERY monotone combat+spell feasibility predicate `P`, collapsing every open friend from up to
`L²` reachable hexes to its distinct maximal target-attack signatures preserves optimistic
feasibility **100% identically (`↔`)**! -/
theorem hexOptFeasible_iff_maxSigOptFeasible (q : PartialCombatQuery U E Cell)
    (P : (U → Finset E) → Prop) (hmono : MonotoneInSigs P) :
    HexOptFeasible q P ↔ MaxSigOptFeasible q P := by
  constructor
  · rintro ⟨choice, hvalid, hP⟩
    have hex : ∀ f : U, ∃ s : Finset E, ValidMaxSigChoice q f s ∧ targetSig q f (choice f) ⊆ s := by
      intro f
      specialize hvalid f
      unfold ValidHexChoice at hvalid
      cases hm : q.friendMove f with
      | fixed d₀ =>
        rw [hm] at hvalid
        rw [hvalid]
        exact ⟨targetSig q f d₀, by simp [ValidMaxSigChoice, hm], subset_rfl⟩
      | openMove =>
        rw [hm] at hvalid
        obtain ⟨m, hm_max, hsub⟩ := exists_maxSig_superset q f hvalid
        exact ⟨m, by simp [ValidMaxSigChoice, hm, hm_max], hsub⟩
    choose sig hsig_valid hsig_sub using hex
    exact ⟨sig, hsig_valid, hmono _ _ hsig_sub hP⟩
  · rintro ⟨sig, hvalid, hP⟩
    have hex : ∀ f : U, ∃ d : Cell, ValidHexChoice q f d ∧ targetSig q f d = sig f := by
      intro f
      specialize hvalid f
      unfold ValidMaxSigChoice at hvalid
      cases hm : q.friendMove f with
      | fixed d₀ =>
        rw [hm] at hvalid
        exact ⟨d₀, by simp [ValidHexChoice, hm], hvalid.symm⟩
      | openMove =>
        rw [hm] at hvalid
        have hsA : sig f ∈ allSigs q f := (mem_filter.1 hvalid).1
        obtain ⟨d, hd_reach, hsig_eq⟩ := mem_image.1 hsA
        exact ⟨d, by simp [ValidHexChoice, hm, hd_reach], hsig_eq⟩
    choose choice hch_valid hch_eq using hex
    refine ⟨choice, hch_valid, ?_⟩
    have hfun : (fun f => targetSig q f (choice f)) = sig := funext hch_eq
    rw [hfun]
    exact hP

/-- Executable step-counted signature-collapsed search over a list `active` of active open friends
`F_open ∩ N(T)`, enumerating each friend's maximal signature list `sigsOf f` and calling
`checkLeaf` at each leaf. -/
def sigCollapseSearch {W : Type*}
    (sigsOf : U → List (Finset E))
    (checkLeaf : (U → Finset E) → StepM (Option W)) :
    List U → (U → Finset E) → StepM (Option W)
  | [], assign => checkLeaf assign
  | f :: rest, assign =>
      stepFindSome (fun s => sigCollapseSearch sigsOf checkLeaf rest (Function.update assign f s))
        (sigsOf f)

private lemma list_prod_pos_of_pos {l : List ℕ} (h : ∀ x ∈ l, 1 ≤ x) : 1 ≤ l.prod := by
  induction l with
  | nil => simp
  | cons a as ih =>
    simp only [List.prod_cons]
    have ha := h a (List.mem_cons_self ..)
    have has := ih (fun x hx => h x (List.mem_cons_of_mem a hx))
    exact Nat.mul_pos ha has

/-- Exact executable step bound of `sigCollapseSearch`:
`(sigCollapseSearch sigsOf checkLeaf active assign).steps ≤
  (∏ f ∈ active, |sigsOf f|) * (C_leaf + 2 * active.length) + 1`,
with zero branching on friends outside `active = F_open ∩ N(T)`! -/
theorem sigCollapseSearch_steps_le {W : Type*}
    (sigsOf : U → List (Finset E))
    (checkLeaf : (U → Finset E) → StepM (Option W))
    (C_leaf : ℕ) (hleaf : ∀ a, (checkLeaf a).steps ≤ C_leaf) :
    ∀ (active : List U) (assign : U → Finset E),
      (∀ f ∈ active, 1 ≤ (sigsOf f).length) →
      (sigCollapseSearch sigsOf checkLeaf active assign).steps ≤
        (active.map (fun f => (sigsOf f).length)).prod * (C_leaf + 2 * active.length) + 1 := by
  intro active
  induction active with
  | nil =>
    intro assign _
    simp only [sigCollapseSearch, List.map_nil, List.prod_nil, List.length_nil, Nat.mul_zero,
      Nat.add_zero, one_mul]
    have := hleaf assign
    omega
  | cons f rest ih =>
    intro assign hpos
    unfold sigCollapseSearch
    have hrest_pos : ∀ g ∈ rest, 1 ≤ (sigsOf g).length :=
      fun g hg => hpos g (List.mem_cons_of_mem f hg)
    have hsub := stepFindSome_steps_le
      (fun s => sigCollapseSearch sigsOf checkLeaf rest (Function.update assign f s))
      (sigsOf f)
      ((rest.map (fun g => (sigsOf g).length)).prod * (C_leaf + 2 * rest.length) + 1)
      (fun s _ => ih (Function.update assign f s) hrest_pos)
    have hP_pos : 1 ≤ (rest.map (fun g => (sigsOf g).length)).prod := by
      apply list_prod_pos_of_pos
      intro x hx
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hx
      exact hrest_pos g hg
    simp only [List.map_cons, List.prod_cons, List.length_cons]
    set b := (sigsOf f).length
    set P := (rest.map (fun g => (sigsOf g).length)).prod
    have h2b : 2 * b ≤ 2 * (b * P) := by
      have : b ≤ b * P := Nat.le_mul_of_pos_right b hP_pos
      omega
    have hrew : b * (P * (C_leaf + 2 * rest.length) + 1 + 1) + 1 =
        (b * P) * (C_leaf + 2 * rest.length) + 2 * b + 1 := by ring
    have htarget : (b * P) * (C_leaf + 2 * (rest.length + 1)) + 1 =
        (b * P) * (C_leaf + 2 * rest.length) + 2 * (b * P) + 1 := by ring
    omega

/-- Concrete unit-attack + spell-damage feasibility predicate over friend target-attack signatures
`sig : U → Finset E`: there exists a per-unit integer blow allocation `blows : U → E → ℕ`
respecting unit capacities `cap` and signatures `sig`, plus a spell damage allocation
`spellDmg : E → ℕ` within total budget `maxSpellDmg`, killing every target `e ∈ E_kill q`. -/
def ConcreteUnitSpellFeas (q : PartialCombatQuery U E Cell)
    (hp : E → ℕ) (cap : U → ℕ) (unitDmg : U → E → ℕ) (maxSpellDmg : ℕ)
    (sig : U → Finset E) : Prop :=
  ∃ (blows : U → E → ℕ) (spellDmg : E → ℕ),
    (∀ f e, 0 < blows f e → e ∈ sig f) ∧
    (∀ f, (∑ e ∈ E_kill q, blows f e) ≤ cap f) ∧
    (∑ e ∈ E_kill q, spellDmg e) ≤ maxSpellDmg ∧
    (∀ e ∈ E_kill q, hp e ≤ (∑ f : U, blows f e * unitDmg f e) + spellDmg e)

/-- **Concrete Monotonicity Witness:** `ConcreteUnitSpellFeas` is unconditionally `MonotoneInSigs`,
instantiating `hexOptFeasible_iff_maxSigOptFeasible` on concrete combat+spell allocations! -/
theorem concreteUnitSpellFeas_monotone (q : PartialCombatQuery U E Cell)
    (hp : E → ℕ) (cap : U → ℕ) (unitDmg : U → E → ℕ) (maxSpellDmg : ℕ) :
    MonotoneInSigs (ConcreteUnitSpellFeas q hp cap unitDmg maxSpellDmg) := by
  intro A B hAB ⟨blows, spellDmg, hsig, hcap, hsp, hkill⟩
  exact ⟨blows, spellDmg, fun f e hpos => hAB f (hsig f e hpos), hcap, hsp, hkill⟩

/-- **Theorem 1 (`partial_sig_collapse_sound_and_complexity`)**:
Exact Signature-Collapsed Partial-Query Model over a side-`L` board (`N_grid(L) = L²`,
`N_hex(L) = 3L² - 3L + 1`):
1. **Exact Optimistic Feasibility Preservation (`↔`)**: For every monotone combat+spell predicate
   `P`, hex-level optimistic feasibility is logically equivalent to maximal-signature optimistic
   feasibility.
2. **Per-Friend Signature Collapse & Zero-Branching Outside `N(T)`**: Every open friend `f` has
   `s_f ≤ min (2^|T|) (L²) ≤ min (2^|T|) (3L² - 3L + 1)`, and every open friend `f ∉ N(T)` has
   `s_f = 1`.
3. **Exact Product Collapse vs Naive Hex Branching**:
   `∏_{f ∈ F_open} s_f = ∏_{f ∈ F_open ∩ N(T)} s_f ≤ ∏_{f ∈ F_open} |reach(f)| ≤ (L²)^|F_open|`.
4. **Executable Step-Counted Bound**: For any duplicate-free list `active` enumerating
   `F_open ∩ N(T)` with `(sigsOf f).length = sigCount q f`, `sigCollapseSearch` executes at most
   `(∏ f ∈ F_open ∩ N(T), s_f) * (C_leaf + 2 * |F_open ∩ N(T)|) + 1` steps! -/
theorem partial_sig_collapse_sound_and_complexity
    (q : PartialCombatQuery U E Cell) (L : ℕ) (hL : 1 ≤ L)
    (hreach_ne : ∀ f ∈ F_open q, (q.reach f).Nonempty)
    (hreach_le : ∀ f ∈ F_open q, (q.reach f).card ≤ rhombusBoardCells L) :
    -- 1. Exact ↔ feasibility preservation for every monotone predicate
    (∀ P : (U → Finset E) → Prop, MonotoneInSigs P →
      (HexOptFeasible q P ↔ MaxSigOptFeasible q P)) ∧
    -- 2. Per-friend signature bound & s_f = 1 outside N(T)
    (∀ f ∈ F_open q,
      sigCount q f ≤ min (2 ^ (E_kill q).card) (rhombusBoardCells L) ∧
      min (2 ^ (E_kill q).card) (rhombusBoardCells L) ≤
        min (2 ^ (E_kill q).card) (hexBoardCells L) ∧
      (f ∉ activeOpenFriends q → sigCount q f = 1)) ∧
    -- 3. Exact product collapse vs naive (L²)^|F_open| hex branching
    (∏ f ∈ F_open q, sigCount q f = ∏ f ∈ activeOpenFriends q, sigCount q f ∧
     ∏ f ∈ activeOpenFriends q, sigCount q f ≤ ∏ f ∈ F_open q, (q.reach f).card ∧
     ∏ f ∈ F_open q, (q.reach f).card ≤ (rhombusBoardCells L) ^ (F_open q).card) ∧
    -- 4. Exact executable StepM bound over F_open ∩ N(T)
    (∀ {W : Type*} (sigsOf : U → List (Finset E))
      (checkLeaf : (U → Finset E) → StepM (Option W)) (C_leaf : ℕ)
      (active : List U) (assign : U → Finset E),
      (∀ a, (checkLeaf a).steps ≤ C_leaf) →
      active.Nodup →
      active.toFinset = activeOpenFriends q →
      (∀ f ∈ active, (sigsOf f).length = sigCount q f) →
      (sigCollapseSearch sigsOf checkLeaf active assign).steps ≤
        (∏ f ∈ activeOpenFriends q, sigCount q f) *
          (C_leaf + 2 * (activeOpenFriends q).card) + 1) := by
  refine ⟨fun P hmono => hexOptFeasible_iff_maxSigOptFeasible q P hmono,
    fun f hf => ?_, ?_, ?_⟩
  · have hb := sigCount_le_board_min q f L hL (hreach_le f hf)
    exact ⟨hb.1, hb.2, fun hnot => (sigCount_eq_one_outside_NT q hf hnot (hreach_ne f hf)).2⟩
  · have hcol := prod_sigCount_eq_active q hreach_ne
    have hle := prod_sigCount_le_naive_hex q L hreach_ne hreach_le
    exact ⟨hcol, hle.1, hle.2⟩
  · intro W sigsOf checkLeaf C_leaf active assign hleaf hnd hset hlen
    have hpos : ∀ f ∈ active, 1 ≤ (sigsOf f).length := by
      intro f hf
      rw [hlen f hf]
      have hf_act : f ∈ activeOpenFriends q := by rw [← hset]; exact List.mem_toFinset.2 hf
      have hf_open : f ∈ F_open q := (mem_filter.1 hf_act).1
      obtain ⟨d, hd⟩ := hreach_ne f hf_open
      obtain ⟨m, hm, _⟩ := exists_maxSig_superset q f hd
      exact card_pos.2 ⟨m, hm⟩
    have hsteps := sigCollapseSearch_steps_le sigsOf checkLeaf C_leaf hleaf active assign hpos
    have hcard : active.length = (activeOpenFriends q).card := by
      rw [← hset, List.toFinset_card_of_nodup hnd]
    have hprod : (active.map (fun f => (sigsOf f).length)).prod =
        ∏ f ∈ activeOpenFriends q, sigCount q f := by
      rw [← hset, List.prod_toFinset _ hnd]
      have hmap : active.map (fun f => (sigsOf f).length) = active.map (sigCount q) :=
        List.map_congr_left hlen
      rw [hmap]
    rw [hprod, hcard] at hsteps
    exact hsteps

end PartialSigCollapse

/-! ## Section 2: Partial-Query Optimistic Relaxation Soundness & Minimal UNSAT-Core Extraction -/

section MinimalCoreSoundness

/-- Explicit sound guards required for partial-query optimistic relaxation refutation (`#242`, `#243`).
Every guard must be `true` before emitting a sound refutation nogood from the optimistic relaxation:
- `noDispAttackPosGain`: tightened `disp_tier2_may_help == false` (no displacement creates a new
  attack position for any friend, nor enables B3/multi-Trap/W5 triggers),
- `noTerrainUnblock`: `clearable_masks ≤ 1` or terrain-relaxed optimistic check is also refuted,
- `noUnmodeledB3RepeatW5`: no unmodeled B3 / Repeat / W5 interaction outside the relaxation model. -/
structure PartialRelaxGuards where
  noDispAttackPosGain : Bool
  noTerrainUnblock : Bool
  noUnmodeledB3RepeatW5 : Bool
  deriving DecidableEq, Repr

def PartialRelaxGuards.allSound (g : PartialRelaxGuards) : Bool :=
  g.noDispAttackPosGain && g.noTerrainUnblock && g.noUnmodeledB3RepeatW5

/-- Embedding of enemy fate variables and friend move variables into the `Fin n` lattice
variable space (disjoint variable indices, mirroring `lattice.rs`'s `var_of`). -/
structure LatticeVarLayout (n : ℕ) (U E : Type) where
  enemyVar : E ↪ Fin n
  friendVar : U ↪ Fin n
  disjoint : ∀ e f, enemyVar e ≠ friendVar f

/-- **Minimal UNSAT Core Projection (`minCoreOf`):**
Given partial assignment `p : PartialAssign n α`, failing kill/unsummon target subset `S ⊆ E`,
and `blockedFriends ⊆ U` (the friends whose fixed move prevented them from reaching `S`),
retains **ONLY** the variables in `{enemyVar e | e ∈ S} ∪ {friendVar f | f ∈ blockedFriends}`,
**strictly excluding** unrelated `TARGET_STAY` fixes and unrelated fixed friend moves! -/
def minCoreOf {n : ℕ} {α U E : Type} [DecidableEq U] [DecidableEq E]
    (lay : LatticeVarLayout n U E)
    (p : PartialAssign n α) (S : Finset E) (blockedFriends : Finset U) :
    PartialAssign n α :=
  fun i =>
    if i ∈ S.image lay.enemyVar ∨ i ∈ blockedFriends.image lay.friendVar then p i else none

/-- `minCoreOf` is always a sub-assignment refined by `p`. -/
theorem minCoreOf_refines {n : ℕ} {α U E : Type} [DecidableEq U] [DecidableEq E]
    (lay : LatticeVarLayout n U E)
    (p : PartialAssign n α) (S : Finset E) (blockedFriends : Finset U) :
    Refines (minCoreOf lay p S blockedFriends) p := by
  intro i a h
  unfold minCoreOf at h
  split_ifs at h
  exact h

/-- `fixedVars (minCoreOf ...)` is a subset of `fixedVars p`. -/
theorem fixedVars_subset_of_refines {n : ℕ} {α : Type} {c p : PartialAssign n α}
    (href : Refines c p) : fixedVars c ⊆ fixedVars p := by
  intro i hi
  simp only [fixedVars, mem_filter, mem_univ, true_and, Option.isSome_iff_exists] at hi ⊢
  obtain ⟨a, ha⟩ := hi
  exact ⟨a, href i a ha⟩

/-- **Strict Exclusion of Unrelated Fixes:**
1. Every enemy `e ∉ S` (in particular every unrelated `TARGET_STAY` fix!) is `none` in `minCoreOf`.
2. Every friend `f ∉ blockedFriends` (unrelated fixed friend move!) is `none` in `minCoreOf`. -/
theorem minCoreOf_excludes_unrelated {n : ℕ} {α U E : Type} [DecidableEq U] [DecidableEq E]
    (lay : LatticeVarLayout n U E)
    (p : PartialAssign n α) (S : Finset E) (blockedFriends : Finset U) :
    (∀ e, e ∉ S → minCoreOf lay p S blockedFriends (lay.enemyVar e) = none) ∧
    (∀ f, f ∉ blockedFriends → minCoreOf lay p S blockedFriends (lay.friendVar f) = none) := by
  constructor
  · intro e he
    unfold minCoreOf
    split_ifs with h
    · exfalso
      rcases h with h1 | h2
      · obtain ⟨e', he', heq⟩ := mem_image.1 h1
        exact he (lay.enemyVar.injective heq ▸ he')
      · obtain ⟨f', _, heq⟩ := mem_image.1 h2
        exact lay.disjoint e f' heq.symm
    · rfl
  · intro f hf
    unfold minCoreOf
    split_ifs with h
    · exfalso
      rcases h with h1 | h2
      · obtain ⟨e', _, heq⟩ := mem_image.1 h1
        exact lay.disjoint e' f heq
      · obtain ⟨f', hf', heq⟩ := mem_image.1 h2
        exact hf (lay.friendVar.injective heq ▸ hf')
    · rfl

/-- Exact multiplicative pruning amplification of a sub-core `core` vs full `fixes` (`p`):
returning `core` (`Refines core p`) instead of `p` multiplies the number of pruned partial
lattice nodes by `(|α| + 1) ^ (|fixes| - |core|)` — and **`3 ^ (|fixes| - |core|)`** for binary
variables! -/
theorem minimal_core_pruning_amplification {n : ℕ} {α : Type} [Fintype α] [DecidableEq α]
    {core p : PartialAssign n α} (href : Refines core p) :
    (fixedVars core).card ≤ (fixedVars p).card ∧
    (univ.filter fun q : PartialAssign n α => Refines core q).card =
      (Fintype.card α + 1) ^ ((fixedVars p).card - (fixedVars core).card) *
        (univ.filter fun q : PartialAssign n α => Refines p q).card := by
  have hsub : fixedVars core ⊆ fixedVars p := fixedVars_subset_of_refines href
  have hcle : (fixedVars core).card ≤ (fixedVars p).card := card_le_card hsub
  have hple : (fixedVars p).card ≤ n := by
    calc (fixedVars p).card ≤ (univ : Finset (Fin n)).card := card_le_univ _
      _ = n := by simp
  refine ⟨hcle, ?_⟩
  rw [pruned_partial_card core, pruned_partial_card p, ← pow_add]
  congr 1
  omega

/-- Concrete optimistic partial combat+spell relaxation model connecting partial fixes to
monotone target-attack signatures and `SpellTightness.SoundRefutationOracle`:
- `actualSig f u`: the subset of `E` that friend `u` can attack under complete assignment `f`.
- `fixedDestSig u val`: the subset of `E` friend `u` can attack when fixed to move value `val`.
- `optReachSig u`: optimistic union of all targets in `E` friend `u` can attack from ANY
  reachable destination (without move-cycle deadlock).
- `RelaxFeas S sig`: monotone predicate expressing "there exists a killing allocation for target
  subset `S` (with open enemies treated as 0-cost `STAY`) given friend attack sets `sig`". -/
structure PartialRelaxModel (n : ℕ) (α U E : Type) [DecidableEq U] [DecidableEq E] where
  lay : LatticeVarLayout n U E
  guards : PartialRelaxGuards
  /-- Complete-assignment realization predicate `R` (full operational combat+spell+disp+terrain). -/
  R : (Fin n → α) → Prop
  /-- Static realization predicate `staticR`. -/
  staticR : (Fin n → α) → Prop
  /-- Concrete targets attacked by friend `u` in complete assignment `f`. -/
  actualSig : (Fin n → α) → U → Finset E
  /-- Fixed-destination attack set of friend `u` when its move variable is fixed to `val`. -/
  fixedDestSig : U → α → Finset E
  /-- Optimistic reachable attack union of friend `u` when open / unfixed. -/
  optReachSig : U → Finset E
  /-- When `f` assigns `val` to `u`, `actualSig f u ⊆ fixedDestSig u val`. -/
  actual_le_fixed : ∀ f u val, f (lay.friendVar u) = val → actualSig f u ⊆ fixedDestSig u val
  /-- Regardless of `f`'s move choice, `actualSig f u ⊆ optReachSig u` (when guards hold). -/
  actual_le_opt : guards.allSound = true → ∀ f u, actualSig f u ⊆ optReachSig u
  /-- Optimistic killing-allocation feasibility predicate for target subset `S`. -/
  RelaxFeas : Finset E → (U → Finset E) → Prop
  /-- Monotonicity of `RelaxFeas S` in friend attack sets. -/
  relax_mono : ∀ S, MonotoneInSigs (RelaxFeas S)
  /-- Soundness bridge: under `guards.allSound = true`, if complete assignment `f` is realizable
  (`R f`) and agrees with `p` on every target in `S`, then `RelaxFeas S (actualSig f)` holds! -/
  real_implies_relax :
    guards.allSound = true →
    ∀ (p : PartialAssign n α) (S : Finset E) (f : Fin n → α),
      (∀ e ∈ S, ∀ a, p (lay.enemyVar e) = some a → f (lay.enemyVar e) = a) →
      R f → RelaxFeas S (actualSig f)

/-- Optimistic per-friend attack signature under `(p, blockedFriends)`:
- friends in `blockedFriends` with fixed move `some val` use `fixedDestSig u val`,
- all other friends (open OR unrelated fixed friends outside `blockedFriends`) use the optimistic
  maximum `optReachSig u`! -/
def relaxSigOf {n : ℕ} {α U E : Type} [DecidableEq U] [DecidableEq E]
    (M : PartialRelaxModel n α U E)
    (p : PartialAssign n α) (blockedFriends : Finset U) (u : U) : Finset E :=
  if u ∈ blockedFriends then
    match p (M.lay.friendVar u) with
    | some val => M.fixedDestSig u val
    | none => M.optReachSig u
  else
    M.optReachSig u

/-- **Theorem 2 (`partial_relaxation_minimal_core_sound`)**:
Whenever the optimistic partial relaxation (`RelaxFeas S (relaxSigOf M p blockedFriends)`) has NO
killing allocation for target subset `S ⊆ T` under sound guards (`M.guards.allSound = true`):
1. **Minimal Core Structure**: `minCore = minCoreOf M.lay p S blockedFriends` refines `p`,
   strictly excludes every unrelated `TARGET_STAY` enemy `e ∉ S` and every unrelated fixed friend
   `u ∉ blockedFriends`.
2. **Valid `SoundRefutationOracle`**: `minCore` is a valid `SpellTightness.SoundRefutationOracle`,
   soundly refuting ALL `(|α| + 1)^(n - |minCore|)` partial lattice nodes (`3^(n - |minCore|)`
   for binary variables) refining `minCore` with ZERO false negatives!
3. **Exact Pruning Amplification**: Returning `minCore` instead of all `fixes` (`p`) multiplies
   pruned partial lattice nodes by **`(|α| + 1)^(|fixes| - |minCore|)`** (and **`3^(|fixes| - |minCore|)`**
   on binary variables)! -/
theorem partial_relaxation_minimal_core_sound {n : ℕ} {α U E : Type}
    [Fintype α] [DecidableEq α] [DecidableEq U] [DecidableEq E]
    (M : PartialRelaxModel n α U E)
    (dispFlag : Bool) (clearMasks : ℕ)
    (p : PartialAssign n α) (S : Finset E) (blockedFriends : Finset U)
    (hguard : M.guards.allSound = true)
    (hunsat : ¬ M.RelaxFeas S (relaxSigOf M p blockedFriends)) :
    let core := minCoreOf M.lay p S blockedFriends
    -- 1. Core refines p and strictly excludes unrelated STAY enemies & unrelated fixed friends
    Refines core p ∧
    (∀ e, e ∉ S → core (M.lay.enemyVar e) = none) ∧
    (∀ u, u ∉ blockedFriends → core (M.lay.friendVar u) = none) ∧
    -- 2. Valid SoundRefutationOracle refuting all extensions and refinements
    SoundRefutationOracle M.R M.staticR dispFlag clearMasks core ∧
    (∀ q : PartialAssign n α, Refines core q → ¬ RealizablePartial M.R q) ∧
    (univ.filter fun q : PartialAssign n α => Refines core q).card =
      (Fintype.card α + 1) ^ (n - (fixedVars core).card) ∧
    -- 3. Exact pruning amplification vs full-fixes core p
    (univ.filter fun q : PartialAssign n α => Refines core q).card =
      (Fintype.card α + 1) ^ ((fixedVars p).card - (fixedVars core).card) *
        (univ.filter fun q : PartialAssign n α => Refines p q).card := by
  set core := minCoreOf M.lay p S blockedFriends
  have href : Refines core p := minCoreOf_refines M.lay p S blockedFriends
  have hexcl := minCoreOf_excludes_unrelated M.lay p S blockedFriends
  have hno_ext : ∀ f : Fin n → α, Extends core f → ¬ M.R f := by
    intro f hext hRf
    have hS_agree : ∀ e ∈ S, ∀ a, p (M.lay.enemyVar e) = some a → f (M.lay.enemyVar e) = a := by
      intro e he a hpe
      apply hext (M.lay.enemyVar e) a
      have hmem : M.lay.enemyVar e ∈ S.image M.lay.enemyVar := mem_image_of_mem _ he
      simp [core, minCoreOf, hmem, hpe]
    have hrel_f : M.RelaxFeas S (M.actualSig f) := M.real_implies_relax hguard p S f hS_agree hRf
    have hsig_sub : ∀ u : U, M.actualSig f u ⊆ relaxSigOf M p blockedFriends u := by
      intro u
      unfold relaxSigOf
      split_ifs with hu
      · cases hpu : p (M.lay.friendVar u) with
        | none => exact M.actual_le_opt hguard f u
        | some val =>
          have hcore_u : core (M.lay.friendVar u) = some val := by
            have hmem : M.lay.friendVar u ∈ blockedFriends.image M.lay.friendVar :=
              mem_image_of_mem _ hu
            simp [core, minCoreOf, hmem, hpu]
          exact M.actual_le_fixed f u val (hext (M.lay.friendVar u) val hcore_u)
      · exact M.actual_le_opt hguard f u
    exact hunsat (M.relax_mono S _ _ hsig_sub hrel_f)
  have hor : SoundRefutationOracle M.R M.staticR dispFlag clearMasks core :=
    .legalDecideReject hno_ext
  have hsound := (unsat_core_nogood_sound M.R M.staticR dispFlag clearMasks).1 core hor
  have hamp := minimal_core_pruning_amplification href
  exact ⟨href, hexcl.1, hexcl.2, hor, hsound.1, pruned_partial_card core, hamp.2⟩

/-- **Binary Pruning Amplification Corollary (`minimal_core_binary_3x_amplification`)**:
On binary (`Bool`) lattice variables, dropping `Δ = |fixes| - |minCore|` unrelated fixes
(unrelated `TARGET_STAY` enemies and unrelated fixed friend moves) multiplies pruned partial
lattice nodes by **`3 ^ Δ`** (and `2 ^ Δ` for complete extensions)! -/
theorem minimal_core_binary_3x_amplification {n : ℕ}
    {core p : PartialAssign n Bool} (href : Refines core p) :
    (univ.filter fun q : PartialAssign n Bool => Refines core q).card =
      3 ^ ((fixedVars p).card - (fixedVars core).card) *
        (univ.filter fun q : PartialAssign n Bool => Refines p q).card ∧
    (univ.filter fun f : Fin n → Bool => Extends core f).card =
      2 ^ ((fixedVars p).card - (fixedVars core).card) *
        (univ.filter fun f : Fin n → Bool => Extends p f).card := by
  have hamp := minimal_core_pruning_amplification href
  simp only [Fintype.card_bool] at hamp
  have hsub : fixedVars core ⊆ fixedVars p := fixedVars_subset_of_refines href
  have hcle : (fixedVars core).card ≤ (fixedVars p).card := card_le_card hsub
  have hple : (fixedVars p).card ≤ n := by
    calc (fixedVars p).card ≤ (univ : Finset (Fin n)).card := card_le_univ _
      _ = n := by simp
  refine ⟨hamp.2, ?_⟩
  rw [pruned_complete_card core, pruned_complete_card p, Fintype.card_bool, ← pow_add]
  congr 1
  omega

/-- **Stage 0c Concrete Instantiation (`partial_spell_hall_minimal_core_sound`)**:
Directly connects `SpellTightness.spell_hall_bound_sound` into `minCoreOf`: whenever Stage 0c
`SpellHallBound` fails on a non-necro persistent target subset `S` for the optimistic partial
relaxation `I_opt` whose reach depends ONLY on `minCoreOf lay p S blockedFriends`, then
`minCoreOf lay p S blockedFriends` is a valid `SoundRefutationOracle` refuting ALL
`(|α| + 1)^(n - |minCore|)` partial lattice nodes (`3^(n - |minCore|)` binary) and achieving
exact `(|α| + 1)^(|fixes| - |minCore|)` pruning amplification over full `fixes`! -/
theorem partial_spell_hall_minimal_core_sound {n : ℕ} {α U E K : Type}
    [Fintype α] [DecidableEq α] [Fintype U] [Fintype E] [Fintype K]
    [DecidableEq U] [DecidableEq E] [DecidableEq K]
    (lay : LatticeVarLayout n U E)
    (R staticR : (Fin n → α) → Prop) (dispFlag : Bool) (clearMasks : ℕ)
    (p : PartialAssign n α) (S : Finset E) (blockedFriends : Finset U)
    (I_opt : SpellHallInst U E K)
    (hrelax : ∀ f, Extends (minCoreOf lay p S blockedFriends) f → R f → SHRealizable I_opt)
    (hn : ∀ e, I_opt.kill e = true → I_opt.necro e = false)
    (hS_kill : ∀ e ∈ S, I_opt.kill e = true)
    (hS_pers : ∀ e ∈ S, I_opt.persistent e = true)
    (hfail : ¬ SpellHallPass I_opt S) :
    let core := minCoreOf lay p S blockedFriends
    SoundRefutationOracle R staticR dispFlag clearMasks core ∧
    (∀ q : PartialAssign n α, Refines core q → ¬ RealizablePartial R q) ∧
    (univ.filter fun q : PartialAssign n α => Refines core q).card =
      (Fintype.card α + 1) ^ ((fixedVars p).card - (fixedVars core).card) *
        (univ.filter fun q : PartialAssign n α => Refines p q).card := by
  have hng := spell_hall_bound_gives_sound_nogood R staticR dispFlag clearMasks
    (minCoreOf lay p S blockedFriends) I_opt hrelax hn S hS_kill hS_pers hfail
  have hamp := minimal_core_pruning_amplification (minCoreOf_refines lay p S blockedFriends)
  exact ⟨hng.1, hng.2, hamp.2⟩

end MinimalCoreSoundness

/-! ## Section 3: `UNDECIDED` / Complete-Only Contagion Separation Theorem -/

section UndecidedSeparation

/-- List of all partial binary assignments visited by a fixed-order complete-only decision tree
branching over free variables `vars : List (Fin n)` starting from partial assignment `cur`.
Because a complete-only solver refuses to refute when `!all_fixed`, it MUST split on both
`false` and `true` for every free variable in `vars`! -/
def completeOnlyTree {n : ℕ} : List (Fin n) → PartialAssign n Bool → List (PartialAssign n Bool)
  | [], cur => [cur]
  | v :: vs, cur =>
      cur :: (completeOnlyTree vs (Function.update cur v (some false)) ++
              completeOnlyTree vs (Function.update cur v (some true)))

/-- List of complete leaves visited by the fixed-order complete-only decision tree. -/
def completeOnlyLeaves {n : ℕ} : List (Fin n) → PartialAssign n Bool → List (PartialAssign n Bool)
  | [], cur => [cur]
  | v :: vs, cur =>
      completeOnlyLeaves vs (Function.update cur v (some false)) ++
      completeOnlyLeaves vs (Function.update cur v (some true))

/-- Every node visited by `completeOnlyTree vars cur` (and every leaf in
`completeOnlyLeaves vars cur`) is DISTINCT (`Nodup`) and refines `cur`! -/
theorem completeOnlyTree_props {n : ℕ} :
    ∀ (vars : List (Fin n)) (cur : PartialAssign n Bool),
      vars.Nodup →
      (∀ v ∈ vars, cur v = none) →
      (completeOnlyTree vars cur).Nodup ∧
      (completeOnlyTree vars cur).length = 2 ^ (vars.length + 1) - 1 ∧
      (∀ q ∈ completeOnlyTree vars cur, Refines cur q) ∧
      (completeOnlyLeaves vars cur).Nodup ∧
      (completeOnlyLeaves vars cur).length = 2 ^ vars.length ∧
      (∀ q ∈ completeOnlyLeaves vars cur, Refines cur q) := by
  intro vars
  induction vars with
  | nil =>
    intro cur _ _
    refine ⟨List.nodup_singleton cur, by simp [completeOnlyTree], ?_,
      List.nodup_singleton cur, by simp [completeOnlyLeaves], ?_⟩
    · intro q hq; simp [completeOnlyTree] at hq; subst hq; exact fun _ _ h => h
    · intro q hq; simp [completeOnlyLeaves] at hq; subst hq; exact fun _ _ h => h
  | cons v vs ih =>
    intro cur hnd hopen
    rw [List.nodup_cons] at hnd
    obtain ⟨hv_not, hvs_nd⟩ := hnd
    have hcur_v : cur v = none := hopen v (List.mem_cons_self ..)
    have hopen_b : ∀ b : Bool, ∀ w ∈ vs, Function.update cur v (some b) w = none := by
      intro b w hw
      have hne : w ≠ v := fun heq => hv_not (heq ▸ hw)
      rw [Function.update_of_ne hne]
      exact hopen w (List.mem_cons_of_mem v hw)
    have hF := ih (Function.update cur v (some false)) hvs_nd (hopen_b false)
    have hT := ih (Function.update cur v (some true)) hvs_nd (hopen_b true)
    have href_cur_of : ∀ (b : Bool) {q : PartialAssign n Bool},
        Refines (Function.update cur v (some b)) q → Refines cur q := by
      intro b q hq i a hia
      have hiv : i ≠ v := by rintro rfl; rw [hcur_v] at hia; cases hia
      apply hq i a
      rw [Function.update_of_ne hiv]
      exact hia
    have hqv_of : ∀ (b : Bool) {q : PartialAssign n Bool},
        Refines (Function.update cur v (some b)) q → q v = some b := by
      intro b q hq
      exact hq v b (Function.update_self v (some b) cur)
    have hdisj_tree : ∀ q ∈ completeOnlyTree vs (Function.update cur v (some false)),
        q ∉ completeOnlyTree vs (Function.update cur v (some true)) := by
      intro q hqF hqT
      have h1 := hqv_of false (hF.2.2.1 q hqF)
      have h2 := hqv_of true (hT.2.2.1 q hqT)
      rw [h1] at h2; cases h2
    have hcur_not_F : cur ∉ completeOnlyTree vs (Function.update cur v (some false)) := by
      intro hc
      have h1 := hqv_of false (hF.2.2.1 cur hc)
      rw [hcur_v] at h1; cases h1
    have hcur_not_T : cur ∉ completeOnlyTree vs (Function.update cur v (some true)) := by
      intro hc
      have h1 := hqv_of true (hT.2.2.1 cur hc)
      rw [hcur_v] at h1; cases h1
    have hdisj_leaf : ∀ q ∈ completeOnlyLeaves vs (Function.update cur v (some false)),
        q ∉ completeOnlyLeaves vs (Function.update cur v (some true)) := by
      intro q hqF hqT
      have h1 := hqv_of false (hF.2.2.2.2.2 q hqF)
      have h2 := hqv_of true (hT.2.2.2.2.2 q hqT)
      rw [h1] at h2; cases h2
    have htree_nd : (completeOnlyTree (v :: vs) cur).Nodup := by
      simp only [completeOnlyTree, List.nodup_cons, List.mem_append, not_or]
      refine ⟨⟨hcur_not_F, hcur_not_T⟩, List.nodup_append.2 ⟨hF.1, hT.1, fun a ha b hb heq => ?_⟩⟩
      subst heq; exact hdisj_tree a ha hb
    have htree_len : (completeOnlyTree (v :: vs) cur).length = 2 ^ ((v :: vs).length + 1) - 1 := by
      simp only [completeOnlyTree, List.length_cons, List.length_append, hF.2.1, hT.2.1]
      have hpos : 1 ≤ 2 ^ (vs.length + 1) := Nat.one_le_pow _ _ (by omega)
      have hpow : 2 ^ (vs.length + 1 + 1) = 2 ^ (vs.length + 1) + 2 ^ (vs.length + 1) := by ring
      omega
    have htree_ref : ∀ q ∈ completeOnlyTree (v :: vs) cur, Refines cur q := by
      intro q hq
      simp only [completeOnlyTree, List.mem_cons, List.mem_append] at hq
      rcases hq with rfl | hqF | hqT
      · exact fun _ _ h => h
      · exact href_cur_of false (hF.2.2.1 q hqF)
      · exact href_cur_of true (hT.2.2.1 q hqT)
    have hleaf_nd : (completeOnlyLeaves (v :: vs) cur).Nodup := by
      simp only [completeOnlyLeaves]
      exact List.nodup_append.2 ⟨hF.2.2.2.1, hT.2.2.2.1, fun a ha b hb heq => by
        subst heq; exact hdisj_leaf a ha hb⟩
    have hleaf_len : (completeOnlyLeaves (v :: vs) cur).length = 2 ^ (v :: vs).length := by
      simp only [completeOnlyLeaves, List.length_append, List.length_cons, hF.2.2.2.2.1,
        hT.2.2.2.2.1]
      ring
    have hleaf_ref : ∀ q ∈ completeOnlyLeaves (v :: vs) cur, Refines cur q := by
      intro q hq
      simp only [completeOnlyLeaves, List.mem_append] at hq
      rcases hq with hqF | hqT
      · exact href_cur_of false (hF.2.2.2.2.2 q hqF)
      · exact href_cur_of true (hT.2.2.2.2.2 q hqT)
    exact ⟨htree_nd, htree_len, htree_ref, hleaf_nd, hleaf_len, hleaf_ref⟩

/-- Executable stream evaluator for a **false-`UNDECIDED` (`no_nogood`)** solver on a query stream
`qs`: because an over-broad guard sets `UNDECIDED` (`no_nogood = true`), it NEVER records a nogood
in `nogoods`, returning `(solverCalls, nogoodHits, totalSteps)`. -/
def runUndecidedStream {n : ℕ} (T_solve T_check : ℕ)
    (nogoods : List (PartialAssign n Bool)) :
    List (PartialAssign n Bool) → ℕ × ℕ × ℕ
  | [] => (0, 0, 0)
  | q :: rest =>
      if hitsNogood nogoods q then
        let (sc, nh, st) := runUndecidedStream T_solve T_check nogoods rest
        (sc, nh + 1, st + T_check)
      else
        -- UNDECIDED (`no_nogood`): solver ran, yet `nogoods` is UNCHANGED!
        let (sc, nh, st) := runUndecidedStream T_solve T_check nogoods rest
        (sc + 1, nh, st + T_solve)

/-- Executable stream evaluator for a **sound partial-query refuter + minimal-core nogood table**:
on the first query refining `core`, it runs 1 solve and records `core` in `nogoods`; every
subsequent query refining `core` hits `nogoods` in `T_check = O(|core|)` with 0 solver calls! -/
def runPartialNogoodStream {n : ℕ} (T_solve T_check : ℕ)
    (core : PartialAssign n Bool)
    (nogoods : List (PartialAssign n Bool)) :
    List (PartialAssign n Bool) → ℕ × ℕ × ℕ
  | [] => (0, 0, 0)
  | q :: rest =>
      if hitsNogood nogoods q then
        let (sc, nh, st) := runPartialNogoodStream T_solve T_check core nogoods rest
        (sc, nh + 1, st + T_check)
      else
        -- Sound partial-query refutation emits `core` into `nogoods`!
        let (sc, nh, st) := runPartialNogoodStream T_solve T_check core (core :: nogoods) rest
        (sc + 1, nh, st + T_solve)

private lemma runUndecidedStream_empty {n : ℕ} (T_solve T_check : ℕ)
    (qs : List (PartialAssign n Bool)) :
    runUndecidedStream T_solve T_check [] qs = (qs.length, 0, qs.length * T_solve) := by
  induction qs with
  | nil => simp [runUndecidedStream]
  | cons q rest ih =>
    simp only [runUndecidedStream, hitsNogood, List.any_nil, Bool.false_eq_true, ↓reduceIte, ih,
      List.length_cons, Prod.mk.injEq]
    refine ⟨trivial, trivial, ?_⟩
    ring

private lemma runPartialNogoodStream_hit_all {n : ℕ} (T_solve T_check : ℕ)
    (core : PartialAssign n Bool) (nogoods : List (PartialAssign n Bool))
    (hmem : core ∈ nogoods)
    (qs : List (PartialAssign n Bool))
    (href : ∀ q ∈ qs, Refines core q) :
    runPartialNogoodStream T_solve T_check core nogoods qs = (0, qs.length, qs.length * T_check) := by
  induction qs with
  | nil => simp [runPartialNogoodStream]
  | cons q rest ih =>
    have hhit : hitsNogood nogoods q = true := by
      unfold hitsNogood
      exact List.any_eq_true.2 ⟨core, hmem, decide_eq_true (href q (List.mem_cons_self ..))⟩
    have hrest := ih (fun q' hq' => href q' (List.mem_cons_of_mem q hq'))
    simp only [runPartialNogoodStream, hhit, ↓reduceIte, hrest, List.length_cons, Prod.mk.injEq]
    refine ⟨trivial, trivial, ?_⟩
    ring

private lemma runPartialNogoodStream_from_empty {n : ℕ} (T_solve T_check : ℕ)
    (core : PartialAssign n Bool) (qs : List (PartialAssign n Bool))
    (hne : qs ≠ []) (href : ∀ q ∈ qs, Refines core q) :
    runPartialNogoodStream T_solve T_check core [] qs =
      (1, qs.length - 1, T_solve + (qs.length - 1) * T_check) := by
  cases qs with
  | nil => exact absurd rfl hne
  | cons q rest =>
    have hrest := runPartialNogoodStream_hit_all T_solve T_check core [core]
      (List.mem_cons_self ..) rest (fun q' hq' => href q' (List.mem_cons_of_mem q hq'))
    simp only [runPartialNogoodStream, hitsNogood, List.any_nil, Bool.false_eq_true, ↓reduceIte,
      hrest, List.length_cons, Nat.add_sub_cancel, Prod.mk.injEq]
    refine ⟨trivial, trivial, ?_⟩
    omega

/-- **Theorem 3 (`undecided_contagion_exponential_separation`)**:
Exact **`2^(n - |c|)` to `3^(n - |c|)`** exponential separation between (i) complete-only or
false-`UNDECIDED` (`no_nogood`) solvers and (ii) a sound partial-query refuter with a minimal-core
nogood table over ANY dead core `c : PartialAssign n Bool`:
1. **Complete-Only Lower Bound (Fixed Variable Ordering):** Starting from `c`, a complete-only
   refuter visits `2^(n - |c|)` distinct complete leaves and `2^(n - |c| + 1) - 1 ≥ 2^(n - |c|)`
   distinct partial nodes, ALL refining `c`.
2. **Full Dead Sublattice Size (Across Variable Orderings):** There are exactly `3^(n - |c|)`
   distinct partial nodes refining `c` (and `2^(n - |c|)` complete extensions).
3. **False-`UNDECIDED` (`no_nogood`) Lower Bound:** Across ANY nonempty stream `qs` of `K` queries
   all refining `c` (in particular the `2^(n - |c|)`-node complete-only leaves, the
   `2^(n - |c| + 1) - 1`-node complete-only tree, or the `3^(n - |c|)`-node full dead sublattice),
   a false-`UNDECIDED` solver executes **`K` full solves** (`0` nogood hits, cost `K * T_solve`).
4. **Sound Partial-Query Minimal-Core Upper Bound:** On the EXACT same stream `qs` of `K ≥ 1`
   queries refining `c`, a sound partial-query refuter emitting `c` into the nogood table executes
   **EXACTLY `1` solve** and **`K - 1` `O(|c|)` nogood hits** (cost `T_solve + (K - 1) * T_check`) —
   giving an exact **`2^(n - |c|)×` to `3^(n - |c|)×`** reduction in solver evaluations! -/
theorem undecided_contagion_exponential_separation {n : ℕ}
    (c : PartialAssign n Bool) (T_solve T_check : ℕ) :
    let m := n - (fixedVars c).card
    let freeVars : List (Fin n) := (univ.filter fun i : Fin n => i ∉ fixedVars c).toList
    -- 1. Complete-only fixed-order tree visits 2^m distinct leaves & 2^(m+1)-1 distinct partial nodes refining c
    ((completeOnlyLeaves freeVars c).Nodup ∧
     (completeOnlyLeaves freeVars c).length = 2 ^ m ∧
     (∀ q ∈ completeOnlyLeaves freeVars c, Refines c q) ∧
     (completeOnlyTree freeVars c).Nodup ∧
     (completeOnlyTree freeVars c).length = 2 ^ (m + 1) - 1 ∧
     2 ^ m ≤ (completeOnlyTree freeVars c).length ∧
     (∀ q ∈ completeOnlyTree freeVars c, Refines c q)) ∧
    -- 2. Across all variable orderings, dead sublattice has exact size 3^m
    ((univ.filter fun q : PartialAssign n Bool => Refines c q).card = 3 ^ m) ∧
    -- 3 & 4. Exact exponential separation on BOTH the 2^m leaf stream and the 3^m sublattice stream
    (let leafStream := completeOnlyLeaves freeVars c
     runUndecidedStream T_solve T_check [] leafStream = (2 ^ m, 0, 2 ^ m * T_solve) ∧
     runPartialNogoodStream T_solve T_check c [] leafStream =
       (1, 2 ^ m - 1, T_solve + (2 ^ m - 1) * T_check)) ∧
    (let allDeadStream := (univ.filter fun q : PartialAssign n Bool => Refines c q).toList
     allDeadStream.Nodup ∧
     allDeadStream.length = 3 ^ m ∧
     runUndecidedStream T_solve T_check [] allDeadStream = (3 ^ m, 0, 3 ^ m * T_solve) ∧
     runPartialNogoodStream T_solve T_check c [] allDeadStream =
       (1, 3 ^ m - 1, T_solve + (3 ^ m - 1) * T_check)) := by
  set m := n - (fixedVars c).card
  set freeSet : Finset (Fin n) := univ.filter fun i : Fin n => i ∉ fixedVars c
  set freeVars : List (Fin n) := freeSet.toList
  have hfree_card : freeSet.card = m := by
    have h1 : (univ.filter fun i : Fin n => i ∉ fixedVars c).card =
        (univ \ fixedVars c).card := by
      congr 1; ext i; simp
    rw [show freeSet = univ.filter fun i : Fin n => i ∉ fixedVars c from rfl, h1,
      card_sdiff]
    simp [m]
  have hfree_len : freeVars.length = m := by
    rw [Finset.length_toList, hfree_card]
  have hfree_nd : freeVars.Nodup := Finset.nodup_toList freeSet
  have hfree_open : ∀ v ∈ freeVars, c v = none := by
    intro v hv
    have hmem : v ∈ freeSet := Finset.mem_toList.1 hv
    have hnot : v ∉ fixedVars c := (mem_filter.1 hmem).2
    cases hcv : c v with
    | none => rfl
    | some b => exfalso; exact hnot (by simp [fixedVars, hcv])
  have htree := completeOnlyTree_props freeVars c hfree_nd hfree_open
  rw [hfree_len] at htree
  have hpow2_le : 2 ^ m ≤ 2 ^ (m + 1) - 1 := by
    have hpos : 1 ≤ 2 ^ m := Nat.one_le_pow _ _ (by omega)
    have h2 : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by ring
    omega
  have hdead_card : (univ.filter fun q : PartialAssign n Bool => Refines c q).card = 3 ^ m := by
    have h3 := pruned_partial_card c
    simp only [Fintype.card_bool] at h3
    exact h3
  have hleaf_ne : completeOnlyLeaves freeVars c ≠ [] := by
    intro hnil
    have hlen := htree.2.2.2.2.1
    rw [hnil] at hlen
    have hpos : 1 ≤ 2 ^ m := Nat.one_le_pow _ _ (by omega)
    simp at hlen; omega
  set allDeadSet : Finset (PartialAssign n Bool) := univ.filter fun q => Refines c q
  set allDeadStream := allDeadSet.toList
  have hall_len : allDeadStream.length = 3 ^ m := by
    rw [Finset.length_toList, hdead_card]
  have hall_ne : allDeadStream ≠ [] := by
    intro hnil
    rw [hnil] at hall_len
    have hpos : 1 ≤ 3 ^ m := Nat.one_le_pow _ _ (by omega)
    simp at hall_len; omega
  have hall_ref : ∀ q ∈ allDeadStream, Refines c q := by
    intro q hq
    exact (mem_filter.1 (Finset.mem_toList.1 hq)).2
  refine ⟨⟨htree.2.2.2.1, htree.2.2.2.2.1, htree.2.2.2.2.2,
    htree.1, htree.2.1, by rw [htree.2.1]; exact hpow2_le, htree.2.2.1⟩,
    hdead_card, ?_, ?_⟩
  · have hu := runUndecidedStream_empty T_solve T_check (completeOnlyLeaves freeVars c)
    have hp := runPartialNogoodStream_from_empty T_solve T_check c (completeOnlyLeaves freeVars c)
      hleaf_ne htree.2.2.2.2.2
    rw [htree.2.2.2.2.1] at hu hp
    exact ⟨hu, hp⟩
  · have hu := runUndecidedStream_empty T_solve T_check allDeadStream
    have hp := runPartialNogoodStream_from_empty T_solve T_check c allDeadStream hall_ne hall_ref
    rw [hall_len] at hu hp
    exact ⟨Finset.nodup_toList allDeadSet, hall_len, hu, hp⟩

end UndecidedSeparation

/-! ## Section 4: Downward-Monotone PCB Pruning Soundness & Necessary-Condition Counterexamples -/

section PcbDownwardMonotone

/-- Tri-state verdict of the PCB feasibility solver (`pcb.rs: PcbFeasVerdict`). -/
inductive PcbVerdict
  | feasible
  | infeasible
  | capped
  deriving DecidableEq, Repr

/-- Existential partial PCB feasibility (`is_complete = false`) with fixed Necromancer destination
`np`: "there exists a legal complete post-combat board `B ⊇ S` (possibly adding chained anchor
spawns or other units) with Necromancer at `np`". -/
def PartialFeasFixed {Item NecroPos : Type}
    (ValidBoard : NecroPos → Finset Item → Prop) (np : NecroPos) (S : Finset Item) : Prop :=
  ∃ B : Finset Item, S ⊆ B ∧ ValidBoard np B

/-- Existential partial PCB feasibility (`is_complete = false`) with **open / free Necromancer**
(`NO_MOVE` quantifies existentially over all reachable Necromancer destinations `np`). -/
def PartialFeasFree {Item NecroPos : Type}
    (ValidBoard : NecroPos → Finset Item → Prop) (S : Finset Item) : Prop :=
  ∃ (np : NecroPos) (B : Finset Item), S ⊆ B ∧ ValidBoard np B

/-- Exact complete PCB feasibility (`is_complete = true`): the exact committed set `S` itself
(with NO extra spawns) must be a legal final post-combat board! -/
def CompleteFeasFixed {Item NecroPos : Type}
    (ValidBoard : NecroPos → Finset Item → Prop) (np : NecroPos) (S : Finset Item) : Prop :=
  ValidBoard np S

/-- **Theorem 4a (`pcb_downward_monotone_prune_sound`)**:
Under existential partial feasibility (`is_complete = false`):
1. **Spawn Superset Monotonicity (Fixed Necro, including chained spawns!):**
   Exact `¬ PartialFeasFixed ValidBoard np (insert x S)` implies
   `¬ PartialFeasFixed ValidBoard np (insert x S')` for EVERY `S' ⊇ S`.
2. **Spawn Superset Monotonicity (Free / Existential `NO_MOVE`):**
   Exact `¬ PartialFeasFree ValidBoard (insert x S)` implies
   `¬ PartialFeasFree ValidBoard (insert x S')` for EVERY `S' ⊇ S`.
3. **Open-Necro (`NO_MOVE`) → Committed-Necro Monotonicity:**
   When `NO_MOVE` quantifies existentially over Necro destinations (`PartialFeasFree`),
   exact `¬ PartialFeasFree ValidBoard (insert x S)` implies
   `¬ PartialFeasFixed ValidBoard np (insert x S')` for EVERY committed `np` and EVERY `S' ⊇ S`!
4. **Sound Tri-State Exact-`Infeasible` Propagation:**
   Any sound tri-state solver (`verdict = .infeasible → ¬ PartialFeas...`) soundly prunes `x`
   from ALL descendants `(S' ⊇ S)` with ZERO false prunes! -/
theorem pcb_downward_monotone_prune_sound {Item NecroPos : Type} [DecidableEq Item]
    (ValidBoard : NecroPos → Finset Item → Prop) :
    -- 1. Fixed-Necro downward monotonicity
    (∀ (np : NecroPos) (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFixed ValidBoard np (insert x S) →
      ¬ PartialFeasFixed ValidBoard np (insert x S')) ∧
    -- 2. Free-Necro downward monotonicity
    (∀ (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFree ValidBoard (insert x S) →
      ¬ PartialFeasFree ValidBoard (insert x S')) ∧
    -- 3. Existential NO_MOVE → committed necro_move downward monotonicity
    (∀ (np : NecroPos) (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFree ValidBoard (insert x S) →
      ¬ PartialFeasFixed ValidBoard np (insert x S')) ∧
    -- 4. Tri-state solver exact-Infeasible soundness
    (∀ (solver : Finset Item → PcbVerdict),
      (∀ T, solver T = .infeasible → ¬ PartialFeasFree ValidBoard T) →
      ∀ (S S' : Finset Item) (x : Item) (np : NecroPos),
        S ⊆ S' → solver (insert x S) = .infeasible →
        ¬ PartialFeasFree ValidBoard (insert x S') ∧
        ¬ PartialFeasFixed ValidBoard np (insert x S')) := by
  have h1 : ∀ (np : NecroPos) (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFixed ValidBoard np (insert x S) →
      ¬ PartialFeasFixed ValidBoard np (insert x S') := by
    intro np S S' x hsub hinf ⟨B, hBsub, hBval⟩
    exact hinf ⟨B, (insert_subset_insert x hsub).trans hBsub, hBval⟩
  have h2 : ∀ (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFree ValidBoard (insert x S) →
      ¬ PartialFeasFree ValidBoard (insert x S') := by
    intro S S' x hsub hinf ⟨np, B, hBsub, hBval⟩
    exact hinf ⟨np, B, (insert_subset_insert x hsub).trans hBsub, hBval⟩
  have h3 : ∀ (np : NecroPos) (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      ¬ PartialFeasFree ValidBoard (insert x S) →
      ¬ PartialFeasFixed ValidBoard np (insert x S') := by
    intro np S S' x hsub hinf ⟨B, hBsub, hBval⟩
    exact hinf ⟨np, B, (insert_subset_insert x hsub).trans hBsub, hBval⟩
  refine ⟨h1, h2, h3, fun solver hsound S S' x np hsub hinfeas => ?_⟩
  have hnot := hsound (insert x S) hinfeas
  exact ⟨h2 S S' x hsub hnot, h3 np S S' x hsub hnot⟩

/-! ### Explicit Finite Boundary Counterexamples (Formalizing `#244`!) -/

/-- Counterexample (i) & (ii) board: `NecroPos = Fin 1` (unique Necro cell `0`), `Item = Fin 2`
where `0` is an anchor/portal spawn adjacent to Necro and `1` is a chained spawn adjacent ONLY
to `0` (NOT to Necro). Valid exact boards are `∅`, `{0}`, and `{0, 1}` — NEVER `{1}` alone! -/
def anchorChainBoard : Fin 1 → Finset (Fin 2) → Prop :=
  fun _ B => B = ∅ ∨ B = {0} ∨ B = {0, 1}

/-- Budget-capped solver on `anchorChainBoard` that hits its budget cap (`PcbVerdict.capped`) on
`{1}` even though `{0, 1}` is a valid completion! -/
def cappedSolverOnChain : Finset (Fin 2) → PcbVerdict
  | S => if S = {1} then .capped else .feasible

/-- Counterexample (iii) board: `NecroPos = Fin 2` (`0` = stay origin, `1` = moved Necro hex),
`Item = Fin 1` (spawn `0` is adjacent ONLY to hex `1`, NOT to hex `0`!).
Valid boards are `(np, ∅)` for any `np`, or `(1, {0})` when Necro moved to `1`! -/
def necroMoveBoard : Fin 2 → Finset (Fin 1) → Prop :=
  fun np B => B = ∅ ∨ (np = 1 ∧ B = {0})

/-- **Theorem 4b (`pcb_downward_monotone_sound_and_boundaries`)**:
Combines exact downward-monotone soundness (`pcb_downward_monotone_prune_sound`) with **THREE
explicit finite counterexamples** formalizing every boundary condition from `#244`:
1. **Counterexample (i) — `Capped` is UNSOUND to propagate:**
   `cappedSolverOnChain` is sound on `.infeasible` (never falsely emits `.infeasible`), returns
   `.capped` on `insert 1 ∅ = {1}`, YET `PartialFeasFree anchorChainBoard (insert 1 {0})` IS TRUE
   (witnessed by `B = {0, 1}`), so pruning `1` upon `.capped` drops a valid descendant!
2. **Counterexample (ii) — `is_complete = true` is UNSOUND to propagate:**
   On `anchorChainBoard`, `¬ CompleteFeasFixed anchorChainBoard 0 (insert 1 ∅)` (`{1}` is NOT a
   valid exact complete board because anchor `0` is missing!), YET for `S' = {0} ⊇ ∅`,
   `CompleteFeasFixed anchorChainBoard 0 (insert 1 S')` (`{0, 1}`) IS TRUE!
3. **Counterexample (iii) — `NO_MOVE = stay → necro_move` is UNSOUND to propagate:**
   On `necroMoveBoard`, when `NO_MOVE` means "Necro stays at `0`" (`PartialFeasFixed ... 0`),
   `¬ PartialFeasFixed necroMoveBoard 0 (insert 0 ∅)` holds, YET committing `necro_move = 1`
   makes `PartialFeasFixed necroMoveBoard 1 (insert 0 ∅)` TRUE (and `PartialFeasFree` was TRUE
   all along)! -/
theorem pcb_downward_monotone_sound_and_boundaries :
    -- (a) General downward-monotone soundness under existential partial feasibility
    (∀ {Item NecroPos : Type} [DecidableEq Item]
      (ValidBoard : NecroPos → Finset Item → Prop)
      (np : NecroPos) (S S' : Finset Item) (x : Item),
      S ⊆ S' →
      (¬ PartialFeasFixed ValidBoard np (insert x S) →
        ¬ PartialFeasFixed ValidBoard np (insert x S')) ∧
      (¬ PartialFeasFree ValidBoard (insert x S) →
        ¬ PartialFeasFree ValidBoard (insert x S') ∧
        ¬ PartialFeasFixed ValidBoard np (insert x S'))) ∧
    -- (b.i) Counterexample: Capped verdict CANNOT be propagated downward
    ((∀ T, cappedSolverOnChain T = .infeasible → ¬ PartialFeasFree anchorChainBoard T) ∧
     cappedSolverOnChain (insert (1 : Fin 2) ∅) = .capped ∧
     PartialFeasFree anchorChainBoard (insert (1 : Fin 2) {0})) ∧
    -- (b.ii) Counterexample: is_complete = true infeasibility CANNOT be propagated downward
    ((∅ : Finset (Fin 2)) ⊆ ({0} : Finset (Fin 2)) ∧
     ¬ CompleteFeasFixed anchorChainBoard 0 (insert (1 : Fin 2) ∅) ∧
     CompleteFeasFixed anchorChainBoard 0 (insert (1 : Fin 2) {0}) ∧
     PartialFeasFixed anchorChainBoard 0 (insert (1 : Fin 2) ∅)) ∧
    -- (b.iii) Counterexample: NO_MOVE = stay CANNOT propagate across necro_move
    (¬ PartialFeasFixed necroMoveBoard 0 (insert (0 : Fin 1) ∅) ∧
     PartialFeasFixed necroMoveBoard 1 (insert (0 : Fin 1) ∅) ∧
     PartialFeasFree necroMoveBoard (insert (0 : Fin 1) ∅)) := by
  refine ⟨fun ValidBoard np S S' x hsub => ?_, ?_, ?_, ?_⟩
  · have hs := pcb_downward_monotone_prune_sound ValidBoard
    exact ⟨hs.1 np S S' x hsub, fun hfree => ⟨hs.2.1 S S' x hsub hfree, hs.2.2.1 np S S' x hsub hfree⟩⟩
  · -- (b.i) Capped counterexample
    refine ⟨fun T hinf => ?_, by decide, ⟨0, {0, 1}, ?_, Or.inr (Or.inr rfl)⟩⟩
    · unfold cappedSolverOnChain at hinf
      dsimp only at hinf
      split_ifs at hinf
    · intro x hx
      fin_cases x <;> simp at hx ⊢
  · -- (b.ii) is_complete = true counterexample
    refine ⟨empty_subset _, ?_, ?_, ⟨{0, 1}, ?_, Or.inr (Or.inr rfl)⟩⟩
    · intro hcomp
      unfold CompleteFeasFixed anchorChainBoard at hcomp
      rcases hcomp with h | h | h
      · have : (1 : Fin 2) ∈ (∅ : Finset (Fin 2)) := h ▸ mem_insert_self 1 ∅
        simp at this
      · have : (1 : Fin 2) ∈ ({0} : Finset (Fin 2)) := h ▸ mem_insert_self 1 ∅
        simp at this
      · have : (0 : Fin 2) ∈ insert (1 : Fin 2) ∅ := h.symm ▸ mem_insert_self 0 {1}
        simp at this
    · unfold CompleteFeasFixed anchorChainBoard
      right; right
      ext x; fin_cases x <;> simp
    · intro x hx; fin_cases x <;> simp at hx ⊢
  · -- (b.iii) NO_MOVE = stay → necro_move counterexample
    refine ⟨?_, ⟨{0}, subset_rfl, Or.inr ⟨rfl, rfl⟩⟩, ⟨1, {0}, subset_rfl, Or.inr ⟨rfl, rfl⟩⟩⟩
    rintro ⟨B, hBsub, hBval⟩
    unfold necroMoveBoard at hBval
    rcases hBval with rfl | ⟨h01, _⟩
    · have : (0 : Fin 1) ∈ (∅ : Finset (Fin 1)) := hBsub (mem_insert_self 0 ∅)
      simp at this
    · cases h01

end PcbDownwardMonotone

/-! ## Section 5: Full Incremental Partial-Query `Q`-Query Amortized Complexity Theorem -/

section PartialAmortizedMachine

/-- Full 16-parameter tuple for incremental partial-query T2 lattice amortization, keeping every
parameter strictly separate:
`(L, u, e, m, s_max, t, k_disp, Δ_disp, k_1a, k_1b, k_1c, k_mw, k_rep, Φ, r_ex, c_max)`
(with stream length `Q` as the stream parameter). -/
structure PartialAmortizedParams where
  /-- Board side length (`L = 10` on `board10`, `N_grid = L² = 100`, `N_hex = 3L² - 3L + 1 = 271`). -/
  L : ℕ
  /-- Total friendly unit count `|F|`. -/
  u : ℕ
  /-- Total enemy unit count `|E|`. -/
  e : ℕ
  /-- Active open-friend branching count `|F_open ∩ N(T)| ≤ u`. -/
  m : ℕ
  /-- Maximum distinct maximal target-attack signatures per active open friend `s_max ≤ min(2^|T|, L²)`. -/
  s_max : ℕ
  /-- Active clearable terrain kinds on board (`t ≤ 4`). -/
  t : ℕ
  /-- Cat 2a displacement spells in hand. -/
  k_disp : ℕ
  /-- Max displacement destinations per enemy (`≤ 6` for r=1, `≤ 18` for r=2). -/
  Δ_disp : ℕ
  /-- Cat 1a direct-damage / unsummon spells in hand. -/
  k_1a : ℕ
  /-- Cat 1b `CriticalHit` spells in hand. -/
  k_1b : ℕ
  /-- Cat 1c attack-triggered B3 spells in hand. -/
  k_1c : ℕ
  /-- `ManaWell` availability (`0` or `1`). -/
  k_mw : ℕ
  /-- `Repeat` cards in hand. -/
  k_rep : ℕ
  /-- Augmented scalar potential budget `Φ = m₀ + |H₀| + 𝕀[repeatArmed]`. -/
  Φ : ℕ
  /-- F1 contested-relay / multi-exile coupling parameter. -/
  r_ex : ℕ
  /-- Maximum width `|c|` of a minimal UNSAT core stored in the nogood table (`c_max ≤ u + e`). -/
  c_max : ℕ
  deriving DecidableEq, Repr

/-- Projection into `SpellAmortizedComplexity.AmortizedParams` to directly reuse `T_hall`, `T_r1`,
`T_base_setup`, `T_sat_init`, and `T_sat_solve`. -/
def PartialAmortizedParams.toAmortized (p : PartialAmortizedParams) : AmortizedParams where
  L := p.L
  u := p.u
  e := p.e
  t := p.t
  k_disp := p.k_disp
  Δ_disp := p.Δ_disp
  k_1a := p.k_1a
  k_1b := p.k_1b
  k_1c := p.k_1c
  k_mw := p.k_mw
  k_rep := p.k_rep
  Φ := p.Φ
  r_ex := p.r_ex

def PartialAmortizedParams.kCombat (p : PartialAmortizedParams) : ℕ :=
  p.k_1a + p.k_1b + p.k_1c

/-- O(1) parent-witness / `ictx` agreement cost (`Q_wit`). -/
def T_wit_agree : ℕ := 8

/-- O(|c|) minimal UNSAT-core nogood check / O(1) downward-monotone exact-`Infeasible` PCB prune (`Q_ng`). -/
def T_ng_check (p : PartialAmortizedParams) : ℕ := p.c_max + 4

/-- Stage 0c partial `SpellHallBound` refutation cost (`Q_hall`), directly linked to
`SpellTightness.spell_hall_bound_poly_time` via `SpellAmortizedComplexity.T_hall`. -/
def T_hall_partial (p : PartialAmortizedParams) : ℕ := T_hall p.toAmortized

/-- Direct linkage of `T_hall_partial` to `SpellTightness.evalSpellHallBound`. -/
theorem evalSpellHallBound_le_T_hall_partial {U E K : Type} [Fintype U] [Fintype E] [Fintype K]
    [DecidableEq U] [DecidableEq E] [DecidableEq K]
    (I : SpellHallInst U E K) (units : List U) (enemies : List E) (hand : List K)
    (hhand : hand.Perm I.initHand.toList) (S : Finset E) (p : PartialAmortizedParams)
    (hu : units.length ≤ p.u) (he : enemies.length ≤ p.e)
    (hh : hand.length ≤ p.toAmortized.handSize) (hΦ : (phiMax I).toNat ≤ p.Φ) :
    (evalSpellHallBound I units enemies hand S).2 ≤ T_hall_partial p :=
  evalSpellHallBound_le_T_hall I units enemies hand hhand S p.toAmortized hu he hh hΦ

/-- Signature-collapsed direct partial solver cost (`Q_dp`):
replaces naive `(L²)^u` hex branching with `(s_max ^ m)` active signature branching from Section 1! -/
def T_dp_partial (p : PartialAmortizedParams) : ℕ :=
  T_hall_partial p +
    (p.s_max ^ p.m) * (1 + p.k_mw) * (1 + p.k_rep) * ((p.e * p.Δ_disp + 1) ^ p.k_disp) *
      (p.u * p.e + p.e * (p.Φ + 1) * (2 ^ p.kCombat) + T_r1 p.toAmortized)

/-- One-shot lazy per-`base` setup cost. -/
def T_partial_setup (p : PartialAmortizedParams) : ℕ := T_base_setup p.toAmortized

/-- One-shot lazy `TurnSat` init cost (paid `0` times when `Q_fb = 0`, `≤ 1` time when `Q_fb > 0`). -/
def T_partial_sat_init (p : PartialAmortizedParams) : ℕ := T_sat_init p.toAmortized

/-- Per-query cold fallback solve cost (`Q_fb`), invoked ONLY outside the direct partial domain. -/
def T_partial_fb_solve (p : PartialAmortizedParams) : ℕ := T_sat_solve p.toAmortized

/-- One parent-to-child incremental partial query on a fixed `base`. -/
structure PartialIncQuery (n : ℕ) (α PcbItem : Type) where
  decl : PartialAssign n α
  /-- Parent witness / `ictx` agrees with the child's newly committed `fix` (`O(1)` accept!). -/
  parentWitAgrees : Bool
  /-- Optional PCB child item `(t, h)` checked against exact-`Infeasible` downward-monotone mask. -/
  pcbItem : Option PcbItem
  /-- Whether Stage 0c partial `SpellHallBound` refutes this query (emitting a minimal core). -/
  hallRejects : Bool
  /-- Whether this query lies inside the direct partial solver domain (so `TurnSat` is NOT needed). -/
  inDirectPartialDomain : Bool
  /-- Whether this query triggers lazy per-`base` setup tables. -/
  triggersBaseSetup : Bool

/-- Mutable incremental state maintained across `Q` partial queries on a fixed `base`. -/
structure PartialIncState (n : ℕ) (α PcbItem : Type) where
  baseSetupDone : Bool
  turnSatInit : Bool
  nogoods : List (PartialAssign n α)
  infeasPcb : List PcbItem

def PartialIncState.empty {n : ℕ} {α PcbItem : Type} : PartialIncState n α PcbItem where
  baseSetupDone := false
  turnSatInit := false
  nogoods := []
  infeasPcb := []

/-- Ground-truth oracle bundle for the 5-bucket incremental partial-query machine. -/
structure PartialIncModel (n : ℕ) (α PcbItem : Type) where
  params : PartialAmortizedParams
  /-- Ground-truth direct partial solver oracle (when `inDirectPartialDomain = true`). -/
  dpOracle : PartialAssign n α → Bool
  /-- Ground-truth cold `TurnSat` fallback oracle (when `inDirectPartialDomain = false`). -/
  fbOracle : PartialAssign n α → Bool
  /-- Minimal UNSAT-core extractor called on `Q_hall`, `Q_dp`, or `Q_fb` refutation. -/
  extractMinCore : PartialAssign n α → Option (PartialAssign n α)
  /-- Whether a refutation of `q.pcbItem` was a proven exact `PcbVerdict.infeasible` (never `Capped`!). -/
  isExactPcbInfeas : PartialIncQuery n α PcbItem → Bool

/-- Ground-truth uncached verdict for a single incremental partial query. -/
def partialQueryOracle {n : ℕ} {α PcbItem : Type}
    (M : PartialIncModel n α PcbItem) (q : PartialIncQuery n α PcbItem) : Bool :=
  if q.inDirectPartialDomain then M.dpOracle q.decl else M.fbOracle q.decl

/-- Exact 5-bucket cost trace for incremental partial-query execution. -/
structure PartialCostTrace where
  qWit : ℕ
  qNg : ℕ
  qHall : ℕ
  qDp : ℕ
  qFb : ℕ
  baseSetupPaid : ℕ
  satInitPaid : ℕ
  deriving DecidableEq, Repr

def PartialCostTrace.zero : PartialCostTrace := ⟨0, 0, 0, 0, 0, 0, 0⟩

def PartialCostTrace.add (a b : PartialCostTrace) : PartialCostTrace where
  qWit := a.qWit + b.qWit
  qNg := a.qNg + b.qNg
  qHall := a.qHall + b.qHall
  qDp := a.qDp + b.qDp
  qFb := a.qFb + b.qFb
  baseSetupPaid := a.baseSetupPaid + b.baseSetupPaid
  satInitPaid := a.satInitPaid + b.satInitPaid

/-- Total concrete operation count represented by `PartialCostTrace` under `p`. -/
def PartialCostTrace.total (p : PartialAmortizedParams) (tr : PartialCostTrace) : ℕ :=
  tr.baseSetupPaid * T_partial_setup p +
  tr.satInitPaid * T_partial_sat_init p +
  tr.qWit * T_wit_agree +
  tr.qNg * T_ng_check p +
  tr.qHall * T_hall_partial p +
  tr.qDp * T_dp_partial p +
  tr.qFb * T_partial_fb_solve p

theorem PartialCostTrace.total_add (p : PartialAmortizedParams) (a b : PartialCostTrace) :
    (a.add b).total p = a.total p + b.total p := by
  unfold PartialCostTrace.total PartialCostTrace.add
  ring

/-- Check whether `q.pcbItem` is already pruned by the exact-`Infeasible` downward-monotone set. -/
def hitsInfeasPcb {n : ℕ} {α PcbItem : Type} [DecidableEq PcbItem]
    (infeas : List PcbItem) (q : PartialIncQuery n α PcbItem) : Bool :=
  match q.pcbItem with
  | none => false
  | some item => decide (item ∈ infeas)

/-- Executable single-query step of the 5-bucket incremental partial-query machine:
1. `Q_wit`: parent witness / `ictx` agrees with new `fix` (`O(1)`),
2. `Q_ng`: minimal UNSAT-core nogood hit OR downward-monotone exact-`Infeasible` PCB prune (`O(|c|)`/`O(1)`),
3. `Q_hall`: Stage 0c partial `SpellHallBound` refutation (`O(u·e + |H|·Φ)`), learning `minCore`,
4. `Q_dp`: signature-collapsed direct partial solver (inside direct partial domain), learning `minCore` on UNSAT,
5. `Q_fb`: cold `TurnSat` fallback ONLY outside direct partial domain, paying lazy `TurnSat` init `≤ 1` time! -/
def execPartialQuery {n : ℕ} {α PcbItem : Type} [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (st : PartialIncState n α PcbItem)
    (q : PartialIncQuery n α PcbItem) :
    PartialIncState n α PcbItem × Bool × PartialCostTrace :=
  -- Bucket 1: Q_wit — parent witness / ictx agrees with new fix in O(1)
  if q.parentWitAgrees then
    (st, true, ⟨1, 0, 0, 0, 0, 0, 0⟩)
  -- Bucket 2: Q_ng — minimal UNSAT core nogood OR downward-monotone exact-Infeasible PCB prune
  else if hitsNogood st.nogoods q.decl || hitsInfeasPcb st.infeasPcb q then
    (st, false, ⟨0, 1, 0, 0, 0, 0, 0⟩)
  else
    let baseSetupPaid := if q.triggersBaseSetup && !st.baseSetupDone then 1 else 0
    let baseSetupDone' := st.baseSetupDone || q.triggersBaseSetup
    -- Bucket 3: Q_hall — Stage 0c partial SpellHallBound refutation (emits minimal core!)
    if q.hallRejects then
      let nogoods' := match M.extractMinCore q.decl with
        | some c => c :: st.nogoods
        | none => st.nogoods
      let infeasPcb' := match q.pcbItem with
        | some item => if M.isExactPcbInfeas q then item :: st.infeasPcb else st.infeasPcb
        | none => st.infeasPcb
      ({ st with baseSetupDone := baseSetupDone', nogoods := nogoods', infeasPcb := infeasPcb' },
        false, ⟨0, 0, 1, 0, 0, baseSetupPaid, 0⟩)
    -- Bucket 4: Q_dp — signature-collapsed direct partial solver (0 TurnSat init!)
    else if q.inDirectPartialDomain then
      let v := M.dpOracle q.decl
      let nogoods' := if !v then
        match M.extractMinCore q.decl with
        | some c => c :: st.nogoods
        | none => st.nogoods
        else st.nogoods
      let infeasPcb' := if !v then
        match q.pcbItem with
        | some item => if M.isExactPcbInfeas q then item :: st.infeasPcb else st.infeasPcb
        | none => st.infeasPcb
        else st.infeasPcb
      ({ st with baseSetupDone := baseSetupDone', nogoods := nogoods', infeasPcb := infeasPcb' },
        v, ⟨0, 0, 0, 1, 0, baseSetupPaid, 0⟩)
    -- Bucket 5: Q_fb — cold TurnSat fallback ONLY outside direct partial domain (lazy init ≤ 1)
    else
      let satInitPaid := if !st.turnSatInit then 1 else 0
      let v := M.fbOracle q.decl
      let nogoods' := if !v then
        match M.extractMinCore q.decl with
        | some c => c :: st.nogoods
        | none => st.nogoods
        else st.nogoods
      let infeasPcb' := if !v then
        match q.pcbItem with
        | some item => if M.isExactPcbInfeas q then item :: st.infeasPcb else st.infeasPcb
        | none => st.infeasPcb
        else st.infeasPcb
      ({ baseSetupDone := baseSetupDone', turnSatInit := true,
         nogoods := nogoods', infeasPcb := infeasPcb' },
        v, ⟨0, 0, 0, 0, 1, baseSetupPaid, satInitPaid⟩)

/-- Execute a stream of `Q` incremental partial queries on a fixed `base`. -/
def execPartialStream {n : ℕ} {α PcbItem : Type} [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (st : PartialIncState n α PcbItem) :
    List (PartialIncQuery n α PcbItem) →
    PartialIncState n α PcbItem × List Bool × PartialCostTrace
  | [] => (st, [], PartialCostTrace.zero)
  | q :: qs =>
      let (st1, v1, c1) := execPartialQuery M st q
      let (st2, vs, c2) := execPartialStream M st1 qs
      (st2, v1 :: vs, c1.add c2)

/-- Exact single-step partition & one-shot latch invariants for `execPartialQuery`. -/
private lemma execPartialQuery_step_inv {n : ℕ} {α PcbItem : Type}
    [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (st : PartialIncState n α PcbItem)
    (q : PartialIncQuery n α PcbItem) :
    let (st1, _, c1) := execPartialQuery M st q
    c1.qWit + c1.qNg + c1.qHall + c1.qDp + c1.qFb = 1 ∧
    (st.baseSetupDone = true → st1.baseSetupDone = true ∧ c1.baseSetupPaid = 0) ∧
    (c1.baseSetupPaid ≤ 1 ∧ (c1.baseSetupPaid > 0 → st1.baseSetupDone = true)) ∧
    (c1.baseSetupPaid > 0 → q.triggersBaseSetup = true) ∧
    (st.turnSatInit = true → st1.turnSatInit = true ∧ c1.satInitPaid = 0) ∧
    (c1.satInitPaid ≤ c1.qFb ∧ (c1.satInitPaid > 0 → st1.turnSatInit = true)) ∧
    (c1.qFb > 0 → q.inDirectPartialDomain = false) := by
  unfold execPartialQuery
  by_cases hw : q.parentWitAgrees = true
  · simp only [hw, ↓reduceIte]
    exact ⟨by decide, fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩,
      by omega, fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩, by omega⟩
  · simp only [hw, Bool.false_eq_true, ↓reduceIte]
    by_cases hng : (hitsNogood st.nogoods q.decl || hitsInfeasPcb st.infeasPcb q) = true
    · simp only [hng, ↓reduceIte]
      exact ⟨by decide, fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩,
        by omega, fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩, by omega⟩
    · simp only [hng, Bool.false_eq_true, ↓reduceIte]
      by_cases hh : q.hallRejects = true
      · simp only [hh, ↓reduceIte]
        refine ⟨by decide, fun h => ⟨by simp [h], by simp [h]⟩, ⟨?_, ?_⟩, ?_,
          fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩, by omega⟩
        · cases q.triggersBaseSetup <;> cases st.baseSetupDone <;> simp
        · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
            simp [hb, ht] at hp ⊢
        · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
            simp [hb, ht] at hp ⊢
      · simp only [hh, Bool.false_eq_true, ↓reduceIte]
        by_cases hd : q.inDirectPartialDomain = true
        · simp only [hd, ↓reduceIte]
          refine ⟨by decide, fun h => ⟨by simp [h], by simp [h]⟩, ⟨?_, ?_⟩, ?_,
            fun h => ⟨h, trivial⟩, ⟨by omega, by omega⟩, by omega⟩
          · cases q.triggersBaseSetup <;> cases st.baseSetupDone <;> simp
          · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
              simp [hb, ht] at hp ⊢
          · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
              simp [hb, ht] at hp ⊢
        · simp only [hd, Bool.false_eq_true, ↓reduceIte]
          refine ⟨by decide, fun h => ⟨by simp [h], by simp [h]⟩, ⟨?_, ?_⟩, ?_,
            fun h => ⟨trivial, by simp [h]⟩, ⟨?_, fun _ => trivial⟩, fun _ => trivial⟩
          · cases q.triggersBaseSetup <;> cases st.baseSetupDone <;> simp
          · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
              simp [hb, ht] at hp ⊢
          · intro hp; cases hb : st.baseSetupDone <;> cases ht : q.triggersBaseSetup <;>
              simp [hb, ht] at hp ⊢
          · cases st.turnSatInit <;> simp

/-- Exact inductive partition and one-shot latch theorem for `execPartialStream` from any state `st`. -/
theorem execPartialStream_invariants {n : ℕ} {α PcbItem : Type}
    [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (st : PartialIncState n α PcbItem)
    (qs : List (PartialIncQuery n α PcbItem)) :
    let tr := (execPartialStream M st qs).2.2
    tr.qWit + tr.qNg + tr.qHall + tr.qDp + tr.qFb = qs.length ∧
    tr.baseSetupPaid ≤ (if !st.baseSetupDone && qs.any (fun q => q.triggersBaseSetup) then 1 else 0) ∧
    tr.satInitPaid ≤ (if !st.turnSatInit && decide (0 < tr.qFb) then 1 else 0) ∧
    tr.qFb ≤ (qs.filter fun q => !q.inDirectPartialDomain).length := by
  induction qs generalizing st with
  | nil =>
    simp [execPartialStream, PartialCostTrace.zero]
  | cons q rest ih =>
    have hstep := execPartialQuery_step_inv M st q
    rcases h1 : execPartialQuery M st q with ⟨st1, v1, c1⟩
    simp only [h1] at hstep
    rcases hstep with ⟨hpart1, hbase_mon, ⟨hbase_le1, hbase_lat⟩, hbase_trig,
      hsat_mon, ⟨hsat_lefb, hsat_lat⟩, hfb_out⟩
    have hih := ih st1
    rcases h2 : execPartialStream M st1 rest with ⟨st2, vs, c2⟩
    simp only [h2] at hih
    rcases hih with ⟨hpart2, hbase2, hsat2, hfb2⟩
    simp only [execPartialStream, h1, h2, PartialCostTrace.add, List.length_cons]
    refine ⟨by omega, ?_, ?_, ?_⟩
    · -- baseSetupPaid ≤ 1 when !st.baseSetupDone && any triggersBaseSetup
      cases hst : st.baseSetupDone
      · by_cases hp1 : c1.baseSetupPaid > 0
        · have hst1 : st1.baseSetupDone = true := hbase_lat hp1
          have htq : q.triggersBaseSetup = true := hbase_trig hp1
          simp only [hst1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hbase2
          simp only [List.any_cons, htq, Bool.true_or, Bool.not_false, Bool.true_and, ↓reduceIte]
          omega
        · have hz1 : c1.baseSetupPaid = 0 := by omega
          cases hs1 : st1.baseSetupDone
          · cases hr : rest.any (fun q => q.triggersBaseSetup)
            · simp only [hs1, hr, Bool.not_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte] at hbase2
              omega
            · simp only [hs1, hr, Bool.not_false, Bool.true_and, ↓reduceIte] at hbase2
              simp only [List.any_cons, hr, Bool.or_true, Bool.not_false, Bool.true_and, ↓reduceIte]
              omega
          · simp only [hs1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hbase2
            omega
      · have h0 := hbase_mon hst
        simp only [h0.1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hbase2
        simp only [Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        omega
    · -- satInitPaid ≤ 1 when !st.turnSatInit && 0 < c1.qFb + c2.qFb
      cases hst : st.turnSatInit
      · by_cases hp1 : c1.satInitPaid > 0
        · have hst1 : st1.turnSatInit = true := hsat_lat hp1
          simp only [hst1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hsat2
          have hfb_pos : 0 < c1.qFb + c2.qFb := by omega
          have h1_le : c1.satInitPaid ≤ 1 := by omega
          simp only [Bool.not_false, Bool.true_and, decide_eq_true hfb_pos, ↓reduceIte]
          omega
        · have hz1 : c1.satInitPaid = 0 := by omega
          cases hs1 : st1.turnSatInit
          · by_cases hfb2_pos : 0 < c2.qFb
            · have htot_pos : 0 < c1.qFb + c2.qFb := by omega
              simp only [hs1, Bool.not_false, Bool.true_and, decide_eq_true hfb2_pos, ↓reduceIte] at hsat2
              simp only [Bool.not_false, Bool.true_and, decide_eq_true htot_pos, ↓reduceIte]
              omega
            · simp only [hs1, Bool.not_false, Bool.true_and, decide_eq_false hfb2_pos,
                Bool.false_eq_true, ↓reduceIte] at hsat2
              omega
          · simp only [hs1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hsat2
            omega
      · have h0 := hsat_mon hst
        simp only [h0.1, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hsat2
        simp only [Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        omega
    · -- qFb ≤ count of queries outside direct partial domain
      cases hd : q.inDirectPartialDomain
      · simp only [List.filter_cons, hd, Bool.not_false, ↓reduceIte, List.length_cons]
        omega
      · have hfb0 : c1.qFb = 0 := by
          by_contra hne
          have := hfb_out (by omega)
          rw [hd] at this; cases this
        simp only [List.filter_cons, hd, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        omega

/-- Soundness invariant maintained by `PartialIncState` across a query stream:
1. Every stored nogood is a valid `SoundRefutationOracle` (refuting all refinements).
2. Every stored `infeasPcb` item has `¬ PcbFeas item` (justified by Theorem 4a downward-monotone
   exact-`Infeasible` PCB pruning!). -/
def PartialStateSound {n : ℕ} {α PcbItem : Type}
    (R staticR : (Fin n → α) → Prop) (dispFlag : Bool) (clearMasks : ℕ)
    (PcbFeas : PcbItem → Prop)
    (st : PartialIncState n α PcbItem) : Prop :=
  (∀ c ∈ st.nogoods, SoundRefutationOracle R staticR dispFlag clearMasks c) ∧
  (∀ item ∈ st.infeasPcb, ¬ PcbFeas item)

/-- **Exact Pointwise Soundness (`partial_inc_stream_sound`)**:
Across ALL `Q` incremental partial queries, the 5-bucket cached/pruned machine `execPartialStream`
returns the **100% EXACT** ground-truth oracle verdict on every single query (zero false prunes
from parent-witness hits, minimal UNSAT cores, Stage 0c `SpellHallBound`, or downward-monotone
exact-`Infeasible` PCB masks)! -/
theorem partial_inc_stream_sound {n : ℕ} {α PcbItem : Type}
    [Fintype α] [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (R staticR : (Fin n → α) → Prop) (dispFlag : Bool) (clearMasks : ℕ)
    (PcbFeas : PcbItem → Prop)
    (qs : List (PartialIncQuery n α PcbItem))
    (hwit : ∀ q ∈ qs, q.parentWitAgrees = true → partialQueryOracle M q = true)
    (hhall : ∀ q ∈ qs, q.hallRejects = true → partialQueryOracle M q = false)
    (hreal : ∀ q ∈ qs, partialQueryOracle M q = true → RealizablePartial R q.decl)
    (hpcb_req : ∀ q ∈ qs, ∀ item, q.pcbItem = some item →
      partialQueryOracle M q = true → PcbFeas item)
    (hcore : ∀ q ∈ qs, partialQueryOracle M q = false → ∀ c, M.extractMinCore q.decl = some c →
      SoundRefutationOracle R staticR dispFlag clearMasks c)
    (hpcb_inf : ∀ q ∈ qs, partialQueryOracle M q = false → M.isExactPcbInfeas q = true →
      ∀ item, q.pcbItem = some item → ¬ PcbFeas item) :
    (execPartialStream M PartialIncState.empty qs).2.1 = qs.map (partialQueryOracle M) ∧
    PartialStateSound R staticR dispFlag clearMasks PcbFeas
      (execPartialStream M PartialIncState.empty qs).1 := by
  have hstep : ∀ (st : PartialIncState n α PcbItem) (q : PartialIncQuery n α PcbItem),
      PartialStateSound R staticR dispFlag clearMasks PcbFeas st →
      (q.parentWitAgrees = true → partialQueryOracle M q = true) →
      (q.hallRejects = true → partialQueryOracle M q = false) →
      (partialQueryOracle M q = true → RealizablePartial R q.decl) →
      (∀ item, q.pcbItem = some item → partialQueryOracle M q = true → PcbFeas item) →
      (partialQueryOracle M q = false → ∀ c, M.extractMinCore q.decl = some c →
        SoundRefutationOracle R staticR dispFlag clearMasks c) →
      (partialQueryOracle M q = false → M.isExactPcbInfeas q = true →
        ∀ item, q.pcbItem = some item → ¬ PcbFeas item) →
      (execPartialQuery M st q).2.1 = partialQueryOracle M q ∧
      PartialStateSound R staticR dispFlag clearMasks PcbFeas (execPartialQuery M st q).1 := by
    intro st q ⟨hng_s, hpcb_s⟩ hqw hqh hqr hqpr hqc hqpi
    unfold execPartialQuery
    by_cases hw : q.parentWitAgrees = true
    · simp only [hw, ↓reduceIte]; exact ⟨(hqw hw).symm, ⟨hng_s, hpcb_s⟩⟩
    · simp only [hw, Bool.false_eq_true, ↓reduceIte]
      by_cases hpr : (hitsNogood st.nogoods q.decl || hitsInfeasPcb st.infeasPcb q) = true
      · simp only [hpr, ↓reduceIte]
        have hfalse : partialQueryOracle M q = false := by
          cases hqo : partialQueryOracle M q
          · rfl
          · exfalso
            rcases Bool.or_eq_true_iff.1 hpr with hng | hpi
            · obtain ⟨c, hc_mem, hcref⟩ := List.any_eq_true.1 hng
              have href : Refines c q.decl := of_decide_eq_true hcref
              exact ((unsat_core_nogood_sound R staticR dispFlag clearMasks).1 c
                (hng_s c hc_mem)).1 q.decl href (hqr hqo)
            · unfold hitsInfeasPcb at hpi
              cases hitem : q.pcbItem with
              | none => simp [hitem] at hpi
              | some item =>
                simp only [hitem] at hpi
                exact hpcb_s item (of_decide_eq_true hpi) (hqpr item hitem hqo)
        exact ⟨hfalse.symm, ⟨hng_s, hpcb_s⟩⟩
      · simp only [hpr, Bool.false_eq_true, ↓reduceIte]
        have hupd : ∀ (v : Bool), v = partialQueryOracle M q →
            (∀ c ∈ (if !v then match M.extractMinCore q.decl with
              | some c' => c' :: st.nogoods | none => st.nogoods else st.nogoods),
              SoundRefutationOracle R staticR dispFlag clearMasks c) ∧
            (∀ item ∈ (if !v then match q.pcbItem with
              | some it => if M.isExactPcbInfeas q then it :: st.infeasPcb else st.infeasPcb
              | none => st.infeasPcb else st.infeasPcb), ¬ PcbFeas item) := by
          intro v hv
          cases hv_val : v
          · simp only [Bool.not_false, ↓reduceIte]
            have hqo_f : partialQueryOracle M q = false := hv.symm.trans hv_val
            constructor
            · intro c hc
              cases he : M.extractMinCore q.decl with
              | none => simp only [he] at hc; exact hng_s c hc
              | some c' =>
                simp only [he, List.mem_cons] at hc
                rcases hc with rfl | hc'
                · exact hqc hqo_f c he
                · exact hng_s c hc'
            · intro item hitem
              cases hp : q.pcbItem with
              | none => simp only [hp] at hitem; exact hpcb_s item hitem
              | some it =>
                simp only [hp] at hitem
                by_cases hex : M.isExactPcbInfeas q = true
                · simp only [hex, ↓reduceIte, List.mem_cons] at hitem
                  rcases hitem with rfl | hi'
                  · exact hqpi hqo_f hex item hp
                  · exact hpcb_s item hi'
                · simp only [hex, Bool.false_eq_true, ↓reduceIte] at hitem
                  exact hpcb_s item hitem
          · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            exact ⟨hng_s, hpcb_s⟩
        by_cases hh : q.hallRejects = true
        · simp only [hh, ↓reduceIte]
          have hqo_f : partialQueryOracle M q = false := hqh hh
          have hu := hupd false hqo_f.symm
          simp only [Bool.not_false, ↓reduceIte] at hu
          exact ⟨hqo_f.symm, hu⟩
        · simp only [hh, Bool.false_eq_true, ↓reduceIte]
          by_cases hd : q.inDirectPartialDomain = true
          · simp only [hd, ↓reduceIte]
            have hveq : M.dpOracle q.decl = partialQueryOracle M q := by
              simp [partialQueryOracle, hd]
            exact ⟨hveq, hupd (M.dpOracle q.decl) hveq⟩
          · simp only [hd, Bool.false_eq_true, ↓reduceIte]
            have hveq : M.fbOracle q.decl = partialQueryOracle M q := by
              simp [partialQueryOracle, hd]
            exact ⟨hveq, hupd (M.fbOracle q.decl) hveq⟩
  have hgen : ∀ (st : PartialIncState n α PcbItem) (l : List (PartialIncQuery n α PcbItem)),
      PartialStateSound R staticR dispFlag clearMasks PcbFeas st →
      (∀ q ∈ l, q.parentWitAgrees = true → partialQueryOracle M q = true) →
      (∀ q ∈ l, q.hallRejects = true → partialQueryOracle M q = false) →
      (∀ q ∈ l, partialQueryOracle M q = true → RealizablePartial R q.decl) →
      (∀ q ∈ l, ∀ item, q.pcbItem = some item → partialQueryOracle M q = true → PcbFeas item) →
      (∀ q ∈ l, partialQueryOracle M q = false → ∀ c, M.extractMinCore q.decl = some c →
        SoundRefutationOracle R staticR dispFlag clearMasks c) →
      (∀ q ∈ l, partialQueryOracle M q = false → M.isExactPcbInfeas q = true →
        ∀ item, q.pcbItem = some item → ¬ PcbFeas item) →
      (execPartialStream M st l).2.1 = l.map (partialQueryOracle M) ∧
      PartialStateSound R staticR dispFlag clearMasks PcbFeas (execPartialStream M st l).1 := by
    intro st l
    induction l generalizing st with
    | nil => intro hs _ _ _ _ _ _; exact ⟨rfl, hs⟩
    | cons q rest ih =>
      intro hs hw1 hh1 hr1 hp1 hc1 hi1
      have h1 := hstep st q hs
        (hw1 q (List.mem_cons_self ..)) (hh1 q (List.mem_cons_self ..))
        (hr1 q (List.mem_cons_self ..)) (hp1 q (List.mem_cons_self ..))
        (hc1 q (List.mem_cons_self ..)) (hi1 q (List.mem_cons_self ..))
      have h2 := ih (execPartialQuery M st q).1 h1.2
        (fun x hx => hw1 x (List.mem_cons_of_mem _ hx))
        (fun x hx => hh1 x (List.mem_cons_of_mem _ hx))
        (fun x hx => hr1 x (List.mem_cons_of_mem _ hx))
        (fun x hx => hp1 x (List.mem_cons_of_mem _ hx))
        (fun x hx => hc1 x (List.mem_cons_of_mem _ hx))
        (fun x hx => hi1 x (List.mem_cons_of_mem _ hx))
      simp only [execPartialStream, List.map_cons, h1.1, h2.1]
      exact ⟨trivial, h2.2⟩
  have hempty : PartialStateSound R staticR dispFlag clearMasks PcbFeas
      (PartialIncState.empty : PartialIncState n α PcbItem) :=
    ⟨fun _ h => by simp [PartialIncState.empty] at h,
     fun _ h => by simp [PartialIncState.empty] at h⟩
  exact hgen PartialIncState.empty qs hempty hwit hhall hreal hpcb_req hcore hpcb_inf

/-- **Theorem 5 (`partial_lattice_amortized_bound`)**:
Full Incremental Partial-Query `Q`-Query Amortized Complexity Theorem over a fixed `base`,
keeping ALL parameters `(L, u, e, m, s_max, t, k_disp, Δ_disp, k_1a, k_1b, k_1c, k_mw, k_rep,
Φ, r_ex, c_max, Q)` strictly separate:
1. **Exact 5-Way Partition:** `Q_wit + Q_ng + Q_hall + Q_dp + Q_fb = Q`.
2. **One-Shot Lazy Isolation:** `baseSetupPaid ≤ 𝕀[hot]` and `satInitPaid ≤ 𝕀[Q_fb > 0]`
   (strictly **`0` `TurnSat` constructions** whenever all queries stay inside the direct partial
   domain!).
3. **Exact `ℕ` Total Bound:**
   `T_total(Q) ≤ 𝕀[hot] · T_partial_setup + 𝕀[Q_fb > 0] · T_partial_sat_init + Q_wit · T_wit_agree + Q_ng · T_ng_check + Q_hall · T_hall_partial + Q_dp · T_dp_partial + Q_fb · T_partial_fb_solve`.
4. **Exact `ℚ`-Amortized Per-Query Bound (for all `Q > 0`):**
   `(T_total(Q) : ℚ) / Q ≤ (𝕀[hot] · T_partial_setup + 𝕀[Q_fb > 0] · T_partial_sat_init) / Q + (Q_wit/Q)·T_wit + (Q_ng/Q)·T_ng + (Q_hall/Q)·T_hall + (Q_dp/Q)·T_dp + (Q_fb/Q)·T_fb`! -/
theorem partial_lattice_amortized_bound {n : ℕ} {α PcbItem : Type}
    [DecidableEq α] [DecidableEq PcbItem]
    (M : PartialIncModel n α PcbItem)
    (qs : List (PartialIncQuery n α PcbItem)) :
    let tr := (execPartialStream M PartialIncState.empty qs).2.2
    let p := M.params
    let Q := qs.length
    let hot := qs.any (fun q => q.triggersBaseSetup)
    let setupBound := (if hot then 1 else 0) * T_partial_setup p
    let satInitBound := (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p
    -- 1. Exact 5-way query partition
    tr.qWit + tr.qNg + tr.qHall + tr.qDp + tr.qFb = Q ∧
    -- 2. Zero TurnSat init when all queries stay in direct partial domain
    ((∀ q ∈ qs, q.inDirectPartialDomain = true) → tr.qFb = 0 ∧ tr.satInitPaid = 0) ∧
    -- 3. Exact ℕ total step bound
    tr.total p ≤
      setupBound + satInitBound +
      tr.qWit * T_wit_agree +
      tr.qNg * T_ng_check p +
      tr.qHall * T_hall_partial p +
      tr.qDp * T_dp_partial p +
      tr.qFb * T_partial_fb_solve p ∧
    -- 4. Exact ℚ-amortized per-query bound
    (0 < Q →
      (tr.total p : ℚ) / (Q : ℚ) ≤
        ((setupBound + satInitBound : ℕ) : ℚ) / (Q : ℚ) +
        ((tr.qWit : ℚ) / (Q : ℚ)) * (T_wit_agree : ℚ) +
        ((tr.qNg : ℚ) / (Q : ℚ)) * (T_ng_check p : ℚ) +
        ((tr.qHall : ℚ) / (Q : ℚ)) * (T_hall_partial p : ℚ) +
        ((tr.qDp : ℚ) / (Q : ℚ)) * (T_dp_partial p : ℚ) +
        ((tr.qFb : ℚ) / (Q : ℚ)) * (T_partial_fb_solve p : ℚ)) := by
  have hinv := execPartialStream_invariants M PartialIncState.empty qs
  rcases hinv with ⟨hpart, hbase, hsat, hfb_le⟩
  set tr := (execPartialStream M PartialIncState.empty qs).2.2
  set p := M.params
  set hot := qs.any (fun q => q.triggersBaseSetup)
  have hbase' : tr.baseSetupPaid ≤ if hot then 1 else 0 := by
    have hb0 : (PartialIncState.empty : PartialIncState n α PcbItem).baseSetupDone = false := rfl
    rw [hb0] at hbase
    simpa [tr, hot] using hbase
  have hbase_mul : tr.baseSetupPaid * T_partial_setup p ≤
      (if hot then 1 else 0) * T_partial_setup p :=
    Nat.mul_le_mul_right _ hbase'
  have hsat' : tr.satInitPaid ≤ if 0 < tr.qFb then 1 else 0 := by
    have hs0 : (PartialIncState.empty : PartialIncState n α PcbItem).turnSatInit = false := rfl
    rw [hs0] at hsat
    by_cases hpos : 0 < tr.qFb
    · have : tr.satInitPaid ≤ 1 := by
        simpa [tr, decide_eq_true hpos] using hsat
      simpa [hpos] using this
    · have : tr.satInitPaid ≤ 0 := by
        simpa [tr, decide_eq_false hpos] using hsat
      simpa [hpos] using this
  have hsat_mul : tr.satInitPaid * T_partial_sat_init p ≤
      (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p :=
    Nat.mul_le_mul_right _ hsat'
  have hnat : tr.total p ≤
      (if hot then 1 else 0) * T_partial_setup p +
      (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p +
      tr.qWit * T_wit_agree +
      tr.qNg * T_ng_check p +
      tr.qHall * T_hall_partial p +
      tr.qDp * T_dp_partial p +
      tr.qFb * T_partial_fb_solve p := by
    unfold PartialCostTrace.total
    omega
  refine ⟨hpart, ?_, hnat, fun hQ => ?_⟩
  · intro hall_dir
    have hfilt_nil : (qs.filter fun q => !q.inDirectPartialDomain) = [] := by
      rw [List.filter_eq_nil_iff]
      intro q hq
      simp [hall_dir q hq]
    rw [hfilt_nil, List.length_nil] at hfb_le
    have hqfb0 : tr.qFb = 0 := by omega
    have hsat0 : tr.satInitPaid = 0 := by
      have hnp : ¬ 0 < tr.qFb := by omega
      simp only [hnp, ↓reduceIte] at hsat'
      omega
    exact ⟨hqfb0, hsat0⟩
  · have hQ_pos : (0 : ℚ) < (qs.length : ℚ) := Nat.cast_pos.2 hQ
    have hne : (qs.length : ℚ) ≠ 0 := ne_of_gt hQ_pos
    have hcast : (tr.total p : ℚ) ≤
        (((if hot then 1 else 0) * T_partial_setup p +
          (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p : ℕ) : ℚ) +
        (tr.qWit : ℚ) * (T_wit_agree : ℚ) +
        (tr.qNg : ℚ) * (T_ng_check p : ℚ) +
        (tr.qHall : ℚ) * (T_hall_partial p : ℚ) +
        (tr.qDp : ℚ) * (T_dp_partial p : ℚ) +
        (tr.qFb : ℚ) * (T_partial_fb_solve p : ℚ) := by
      exact_mod_cast hnat
    have hdiv := div_le_div_of_nonneg_right hcast (le_of_lt hQ_pos)
    calc (tr.total p : ℚ) / (qs.length : ℚ)
        ≤ ((((if hot then 1 else 0) * T_partial_setup p +
            (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p : ℕ) : ℚ) +
          (tr.qWit : ℚ) * (T_wit_agree : ℚ) +
          (tr.qNg : ℚ) * (T_ng_check p : ℚ) +
          (tr.qHall : ℚ) * (T_hall_partial p : ℚ) +
          (tr.qDp : ℚ) * (T_dp_partial p : ℚ) +
          (tr.qFb : ℚ) * (T_partial_fb_solve p : ℚ)) / (qs.length : ℚ) := hdiv
      _ = (((if hot then 1 else 0) * T_partial_setup p +
            (if 0 < tr.qFb then 1 else 0) * T_partial_sat_init p : ℕ) : ℚ) / (qs.length : ℚ) +
          ((tr.qWit : ℚ) / (qs.length : ℚ)) * (T_wit_agree : ℚ) +
          ((tr.qNg : ℚ) / (qs.length : ℚ)) * (T_ng_check p : ℚ) +
          ((tr.qHall : ℚ) / (qs.length : ℚ)) * (T_hall_partial p : ℚ) +
          ((tr.qDp : ℚ) / (qs.length : ℚ)) * (T_dp_partial p : ℚ) +
          ((tr.qFb : ℚ) / (qs.length : ℚ)) * (T_partial_fb_solve p : ℚ) := by
        field_simp [hne]

/-- **Amortized Setup + `TurnSat`-Init Overhead Convergence (`partial_amortized_overhead_converges`)**:
For ANY fixed `base` parameter tuple `p` and ANY rational `ε > 0`, there exists an explicit
threshold `Q₀ > 0` such that across ANY `Q ≥ Q₀` incremental partial queries, the amortized
one-time overhead `(T_partial_setup p + T_partial_sat_init p) / Q` is strictly less than `ε`! -/
theorem partial_amortized_overhead_converges (p : PartialAmortizedParams) :
    ∀ ε : ℚ, 0 < ε → ∃ Q₀ : ℕ, 0 < Q₀ ∧ ∀ Q : ℕ, Q₀ ≤ Q →
      ((T_partial_setup p + T_partial_sat_init p : ℕ) : ℚ) / (Q : ℚ) < ε := by
  intro ε hε
  obtain ⟨Q₀, hQ0_pos, hconv⟩ :=
    (amortized_overhead_converges_to_zero 0 (T_partial_setup p + T_partial_sat_init p)).2 ε hε
  refine ⟨Q₀, hQ0_pos, fun Q hQ => ?_⟩
  have h := hconv Q hQ (T_partial_setup p + T_partial_sat_init p) (by omega)
  simpa using h

/-! ### Concrete `board10` Numerical Partial-Query Separation & Amortization Bounds -/

/-- Canonical late-game `board10` partial-query parameter tuple (`L = 10`, `N_grid = 100` cells,
`u = 8`, `e = 6`, `m = 2` active open friends in `N(T)`, `s_max = 2` maximal signatures each,
`t = 2`, `k_disp = 0` after tightened `disp_tier2`, `k_1a = 1`, `k_1b = 1`, `k_1c = 0`,
`k_mw = 1`, `k_rep = 0`, `Φ = 12`, `r_ex = 0`, `c_max = 3` minimal-core width). -/
def board10PartialParams : PartialAmortizedParams where
  L := 10
  u := 8
  e := 6
  m := 2
  s_max := 2
  t := 2
  k_disp := 0
  Δ_disp := 6
  k_1a := 1
  k_1b := 1
  k_1c := 0
  k_mw := 1
  k_rep := 0
  Φ := 12
  r_ex := 0
  c_max := 3

/-- Concrete hot `Q = 2,000`-query total op count on `board10`
(`Q_wit = 1,200`, `Q_ng = 650`, `Q_hall = 100`, `Q_dp = 48`, `Q_fb = 2`, `hot = true`). -/
def board10PartialHot2000 : ℕ :=
  T_partial_setup board10PartialParams +
  T_partial_sat_init board10PartialParams +
  1200 * T_wit_agree +
  650 * T_ng_check board10PartialParams +
  100 * T_hall_partial board10PartialParams +
  48 * T_dp_partial board10PartialParams +
  2 * T_partial_fb_solve board10PartialParams

/-- **Concrete `board10` Partial-Query Numerical Theorem (`board10_partial_concrete_bounds`)**:
Demonstrates quantitatively on `board10` (`L = 10`, `N_grid = 100`, `u = 8`, `e = 6`, `m = 2`,
`s_max = 2`, `c_max = 3`):
1. **Signature Collapse vs Naive Hex Branching:** `s_max ^ m = 4` vs naive `(L²) ^ u = 10^16`
   (**2.5 × 10¹⁵×** smaller search space!).
2. **Minimal-Core Pruning Amplification:** Dropping `Δ = 8` unrelated fixes (width-2 core at
   depth 10) amplifies pruned partial lattice nodes by **`3^8 = 6,561×`**!
3. **`UNDECIDED` Separation:** For a width-2 dead core on `n = 14` binary variables (`m = 12`),
   a false-`UNDECIDED` solver pays **`4,096` to `531,441` solves** vs **`1` solve**!
4. **Amortized Per-Query Ops on a Hot `Q = 2,000`-Query Base** (partitioned as `Q_wit = 1,200`,
   `Q_ng = 650`, `Q_hall = 100`, `Q_dp = 48`, `Q_fb = 2`, `hot = true`):
   - Total cost **`= 858,217` ops** across 2,000 partial queries $\implies$ **`< 430` ops/query**
     (`429.11` ops/q), vs `162,400` ops for a single cold `TurnSat` construction! -/
theorem board10_partial_concrete_bounds :
    -- 1. Signature collapse (4) vs naive hex branching (10^16)
    board10PartialParams.s_max ^ board10PartialParams.m = 4 ∧
    (rhombusBoardCells board10PartialParams.L) ^ board10PartialParams.u = 10 ^ 16 ∧
    -- 2. Minimal-core pruning amplification (width 2 vs depth 10 => Δ = 8 => 3^8 = 6561×)
    3 ^ (10 - 2) = 6561 ∧
    -- 3. UNDECIDED contagion separation (n = 14, |c| = 2 => 2^12 = 4096, 3^12 = 531441)
    2 ^ (14 - 2) = 4096 ∧
    3 ^ (14 - 2) = 531441 ∧
    -- 4. Concrete stage op counts & Q = 2,000 hot amortized bound (< 430 ops/query!)
    T_wit_agree = 8 ∧
    T_ng_check board10PartialParams = 7 ∧
    T_hall_partial board10PartialParams = 3275 ∧
    T_dp_partial board10PartialParams = 7171 ∧
    board10PartialHot2000 = 858217 ∧
    (board10PartialHot2000 : ℚ) / 2000 < 430 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [board10PartialHot2000, board10PartialParams, PartialAmortizedParams.toAmortized,
      PartialAmortizedParams.kCombat, AmortizedParams.handSize, AmortizedParams.kCombat,
      rhombusBoardCells, gridCells, T_wit_agree, T_ng_check, T_hall_partial, T_hall,
      T_dp_partial, T_r1, T_partial_setup, T_base_setup, T_partial_sat_init, T_sat_init,
      T_partial_fb_solve, T_sat_solve]

end PartialAmortizedMachine

end Minions.SpellPartialAmortized
