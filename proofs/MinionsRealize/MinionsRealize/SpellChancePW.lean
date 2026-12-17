import MinionsRealize.Convergence

/-!
# Wave 44: Progressive-Widening Chance Nodes & Cross-Turn Public-State Merging

Formal Lean 4 verification for **Wave 44** in `minions-engine`: replacing fixed `K = 4` PIMC
with unbounded Progressive-Widening (PW) Chance Nodes at Ply 1 AND every Ply `≥ 2`, coupled with
cross-turn public-state merging / world resampling under the memoryless single-turn prior.

## Main Results

1. **Section 1 — Deck Conservation, Reshuffle Semantics & Uniform Memoryless Posterior (`U`, `U' = U \ P_opp`):**
   - Exact model of `spells.rs:1405-1484` (`DeckZoneState`, `reshuffle`, `drawOne`, `drawOffer`),
     proving `reshuffle_preserves_conservation`, `drawOne_preserves_conservation`, and
     `drawOffer_preserves_conservation` (including mid-offer reshuffle keeping card `a` out of the
     reshuffle and `< 2` cards returning `a` to deck).
   - Unknown pool `unknownPool D myHand pubSpent myPassed = D - myHand - pubSpent - myPassed` and
     valid-world resampling (`sample_world_preserves_conservation`, `post_opp_turn_pool_eq`,
     `post_opp_turn_conservation`).
   - **Exact Uniform Memoryless Posterior (`uniform_shuffle_posterior_fiber_eq`,
     `uniform_posterior_condExp_eq_fresh_resample`)**: conditioning a uniform random shuffle of `U`
     on opponent publicly spending multiset `P_opp ≤ U` induces the **exact** uniform distribution
     over all shuffles of `U' = U - P_opp` (even with duplicate card copies in the 46-spell deck!).

2. **Section 2 — Exact Public-State Merging Theorem & Consistent-Branch vs. Resampled Comparison:**
   - **`public_state_merging_one_step_exact` & `public_state_merging_multidepth_exact`**: under the
     memoryless uniform prior over `U'`, merging sibling chance worlds that produce the same public
     post-turn state `(board, my_hand, pub_spent, my_passed, opp_hand_size, pub_passed_cnt)` into
     one shared next-ply chance node with fresh resampling from `U'` preserves the **exact**
     expectimax value (`0` bias vs. unmerged tree at every ply!).
   - **`public_state_merging_variance_reduction` & `merged_var_strict_lt_per_branch`**: pooling
     `N = ∑ n_i` visits across `m` merged sibling branches strictly reduces estimation variance
     below every unmerged branch (`σ² / N < σ² / n_i`) and satisfies the exact Cauchy-Schwarz
     bound `σ² / N ≤ ∑ w_i² * (σ² / n_i)` for any convex weights `w`.
   - **Consistent-Branch vs. Public-State-Resampled Expectimax**:
     - `resampled_le_consistent_of_product_prior` & `consistent_eq_resampled_of_uninformative`:
       exact `0` gap when Ply-1 actions do not signal unplayed cards and optimal Ply-2 action is
       uniform across unplayed cards.
     - `consistent_vs_resampled_strict_separation`: explicit 2-world, 2-ply separation proving
       consistent-branch peeking suffers Ply-2 strategy-fusion overestimation (`1/2 < 1`, gap `1/2`).

3. **Section 3 — Exact PW Schedule `max(1, ⌈c * (n+1)^α⌉₊)` & Balanced `argmin n` Invariants:**
   - Exact Rust PW widening recurrence (`pwTarget`, `pwOpenCount`) for any `c > 0, α ∈ (0, 1)`
     (instantiated to Ply 1 `c_ch1 = 1.5, α_ch1 = 0.5` and Ply `≥ 2` `c_ch = 1.0, α_ch = 0.5`).
   - Proves `pwOpenCount_tendsto_atTop` (`k(n) → ∞`), `pwOpenCount_div_n_tendsto_zero` (`k(n)/n → 0`),
     and `pwOpenCount_eventually_close_to_pwTarget` (`pwTarget - 1 ≤ pwOpenCount ≤ pwTarget` eventually).
   - Models balanced `argmin n` selection (`BalancedPWTrace`), proving exact visit conservation,
     the max-visit catch-up lemma (`maxVis_inc_witness`), `maxVis_div_n_le_rpow`
     (`max_j (n_j / n) ≤ C * n^{-α} = O(1 / k(n)) → 0`), `sum_sq_weights_le` (`∑ w_j² ≤ C * n^{-α}`),
     and `undervisited_weight_tendsto_zero` (total visit weight on children with `< R` visits is
     `≤ k(n) * R / n → 0` for every fixed `R : ℕ`).

4. **Section 4 — Expectimax Consistency, `O(1/k(n))` Variance Decay, Almost-Sure Convergence & Fixed `K = 4` Separation:**
   - **Exact Unbiasedness & `O(1/k(n))` Variance Decay (`pw_chance_unbiased`,
     `pw_chance_variance_le`, `pw_chance_L2_tendsto_zero`)**: because `argmin n` weights depend ONLY
     on `(n, c, α)` (zero data-dependent selection bias, unlike UCB!), the empirical backup `W / N`
     is unbiased with variance `≤ σ² * C * n^{-α} → 0`.
   - **Almost-Sure Convergence (`pw_chance_ae_tendsto`, `pw_chance_full_ae_tendsto`)**: via
     Hoeffding's sub-Gaussian inequality (`HasSubgaussianMGF`) and the First Borel-Cantelli Lemma
     (`ae_eventually_notMem`), proves `Q_C(n) → μ` **almost surely** (including convergent per-child
     estimators `Q_hat_j(m) → X_j`), instantiated to Wave 44's Ply 1 (`1.5, 0.5`) and Ply `≥ 2`
     (`1.0, 0.5`) schedules.
   - **Multi-Ply Expectimax Lifting (`pw_expectimax_tree_ae_tendsto`)**: inductive convergence of
     alternating Decision + PW Chance trees at arbitrary finite depth `d`.
   - **Strict Improvement over Fixed `K = 4` PIMC (`fixed_K4_irreducible_variance_and_bias`)**:
     proves that fixed `K = 4` suffers BOTH irreducible sampling variance `σ² / 4 = 1/16 > 0`
     (RMSE `1/4`) even at `n = ∞` AND strict finite-sample winner's-curse optimistic bias
     `E[max(X̄_4, Ȳ_4)] = 1/2 + 35/256 > 1/2`, both eliminated (`→ 0`) by PW Chance Nodes.

All theorems are proved with zero `sorry`, zero `admit`, zero `native_decide`, and only the
standard Lean axioms `[propext, Classical.choice, Quot.sound]`.
-/

namespace Minions.SpellChancePW

set_option linter.unusedSectionVars false

open scoped BigOperators NNReal
open Finset MeasureTheory ProbabilityTheory Filter
open Minions.Convergence

/-! ## Section 1: Exact Deck Conservation, Reshuffle Semantics & Uniform Memoryless Posterior -/

section DeckConservation

variable {Card : Type*} [DecidableEq Card]

/-- Multiset of cards currently held in `offered : Option (Card × Card)`. -/
def offeredMultiset : Option (Card × Card) → Multiset Card
  | none => 0
  | some (a, b) => {a, b}

/-- Exact multiset model of `SpellColdState` (`spells.rs:1405-1416`) from the active mover's
    perspective (`myHand`, `myPassed` known; `oppHand`, `oppPassed`, `deck` hidden; `pubSpent`
    public). -/
@[ext]
structure DeckZoneState (Card : Type*) where
  deck : Multiset Card
  myHand : Multiset Card
  oppHand : Multiset Card
  pubSpent : Multiset Card
  myPassed : Multiset Card
  oppPassed : Multiset Card
  offered : Option (Card × Card)

/-- Total card multiset across all zones (`spells.rs:1462`). -/
def DeckZoneState.totalCards (s : DeckZoneState Card) : Multiset Card :=
  s.deck + s.myHand + s.oppHand + s.pubSpent + s.myPassed + s.oppPassed +
    offeredMultiset s.offered

/-- Exact deck conservation law: sum of all zones equals full deck `D`. -/
def DeckConserved (D : Multiset Card) (s : DeckZoneState Card) : Prop :=
  s.totalCards = D

/-- Exact reshuffle operation (`spells.rs:1421-1432`): merges `pubSpent + myPassed + oppPassed`
    back into `deck`, zeroing those three zones while leaving `myHand`, `oppHand`, and `offered`
    untouched. -/
def DeckZoneState.reshuffle (s : DeckZoneState Card) : DeckZoneState Card where
  deck := s.deck + s.pubSpent + s.myPassed + s.oppPassed
  myHand := s.myHand
  oppHand := s.oppHand
  pubSpent := 0
  myPassed := 0
  oppPassed := 0
  offered := s.offered

theorem reshuffle_preserves_totalCards (s : DeckZoneState Card) :
    s.reshuffle.totalCards = s.totalCards := by
  simp only [DeckZoneState.totalCards, DeckZoneState.reshuffle, add_zero]
  ac_rfl

/-- **Theorem 1A-i**: `reshuffle` preserves exact multiset deck conservation. -/
theorem reshuffle_preserves_conservation {D : Multiset Card} {s : DeckZoneState Card}
    (h : DeckConserved D s) : DeckConserved D s.reshuffle := by
  unfold DeckConserved at *
  rw [reshuffle_preserves_totalCards, h]

/-- Non-deterministic single-card draw step modeling `SpellColdState::draw_one` (`spells.rs:1435`):
    reshuffles first iff `s.deck = 0`, then removes a chosen card `c ∈ s'.deck` (or returns `none`
    if the reshuffled deck is still empty). -/
inductive DrawOneRel : DeckZoneState Card → Option Card → DeckZoneState Card → Prop
  | draw_direct {s : DeckZoneState Card} {c : Card}
      (hne : s.deck ≠ 0) (hmem : c ∈ s.deck) :
      DrawOneRel s (some c) { s with deck := s.deck.erase c }
  | draw_after_reshuffle {s : DeckZoneState Card} {c : Card}
      (hemp : s.deck = 0) (hmem : c ∈ s.reshuffle.deck) :
      DrawOneRel s (some c) { s.reshuffle with deck := s.reshuffle.deck.erase c }
  | draw_empty {s : DeckZoneState Card}
      (hemp : s.deck = 0) (hremp : s.reshuffle.deck = 0) :
      DrawOneRel s none s.reshuffle

/-- **Theorem 1A-ii**: `drawOne` conserves total cards (drawn card + new zones = old zones). -/
theorem drawOne_preserves_conservation {D : Multiset Card} {s s' : DeckZoneState Card}
    {oc : Option Card} (hcons : DeckConserved D s) (hdraw : DrawOneRel s oc s') :
    match oc with
    | some c => c ::ₘ s'.totalCards = D
    | none => s'.totalCards = D := by
  cases hdraw with
  | @draw_direct c _ hmem =>
    dsimp only
    unfold DeckConserved DeckZoneState.totalCards at hcons
    unfold DeckZoneState.totalCards
    dsimp only
    have herase : c ::ₘ s.deck.erase c = s.deck := Multiset.cons_erase hmem
    have hcons' : c ::ₘ (s.deck.erase c + s.myHand + s.oppHand + s.pubSpent +
        s.myPassed + s.oppPassed + offeredMultiset s.offered) =
        (c ::ₘ s.deck.erase c) + s.myHand + s.oppHand + s.pubSpent +
        s.myPassed + s.oppPassed + offeredMultiset s.offered := by
      simp only [Multiset.cons_add]
    rw [hcons', herase]
    exact hcons
  | @draw_after_reshuffle c _ hmem =>
    dsimp only
    have hr := reshuffle_preserves_conservation hcons
    unfold DeckConserved DeckZoneState.totalCards at hr
    unfold DeckZoneState.totalCards
    dsimp only
    have herase : c ::ₘ s.reshuffle.deck.erase c = s.reshuffle.deck := Multiset.cons_erase hmem
    have hcons' : c ::ₘ (s.reshuffle.deck.erase c + s.reshuffle.myHand + s.reshuffle.oppHand +
        s.reshuffle.pubSpent + s.reshuffle.myPassed + s.reshuffle.oppPassed +
        offeredMultiset s.reshuffle.offered) =
        (c ::ₘ s.reshuffle.deck.erase c) + s.reshuffle.myHand + s.reshuffle.oppHand +
        s.reshuffle.pubSpent + s.reshuffle.myPassed + s.reshuffle.oppPassed +
        offeredMultiset s.reshuffle.offered := by
      simp only [Multiset.cons_add]
    rw [hcons', herase]
    exact hr
  | draw_empty _ _ =>
    exact reshuffle_preserves_conservation hcons

/-- Exact 1-of-2 offer draw relation modeling `SpellColdState::draw_offer` (`spells.rs:1446-1453`):
    starting from `s.offered = none`, draws `a` via `drawOne`, then draws `b` via `drawOne`
    (keeping `a` out of any mid-offer reshuffle!). If `b` fails (`none`), puts `a` back into
    `deck` and leaves `offered = none`. -/
inductive DrawOfferRel : DeckZoneState Card → DeckZoneState Card → Prop
  | both_drawn {s s₁ s₂ : DeckZoneState Card} {a b : Card}
      (hoff : s.offered = none)
      (hd1 : DrawOneRel s (some a) s₁)
      (hd2 : DrawOneRel s₁ (some b) s₂) :
      DrawOfferRel s { s₂ with offered := some (a, b) }
  | only_one_card {s s₁ s₂ : DeckZoneState Card} {a : Card}
      (hoff : s.offered = none)
      (hd1 : DrawOneRel s (some a) s₁)
      (hd2 : DrawOneRel s₁ none s₂) :
      DrawOfferRel s { s₂ with deck := a ::ₘ s₂.deck, offered := none }
  | zero_cards {s s₁ : DeckZoneState Card}
      (hoff : s.offered = none)
      (hd1 : DrawOneRel s none s₁) :
      DrawOfferRel s s₁

private lemma drawOne_preserves_offered {s s' : DeckZoneState Card} {oc : Option Card}
    (h : DrawOneRel s oc s') : s'.offered = s.offered := by
  cases h <;> rfl

/-- **Theorem 1A-iii**: `drawOffer` (including mid-offer reshuffle and `< 2` card fallback)
    preserves exact multiset deck conservation `DeckConserved D`. -/
theorem drawOffer_preserves_conservation {D : Multiset Card} {s s' : DeckZoneState Card}
    (hcons : DeckConserved D s) (hoff : DrawOfferRel s s') : DeckConserved D s' := by
  cases hoff with
  | @both_drawn s₁ s₂ a b h0 hd1 hd2 =>
    have h1 : a ::ₘ s₁.totalCards = D := drawOne_preserves_conservation hcons hd1
    have h2 : b ::ₘ s₂.totalCards = s₁.totalCards :=
      drawOne_preserves_conservation (D := s₁.totalCards) rfl hd2
    have ho1 : s₁.offered = none := by rw [drawOne_preserves_offered hd1, h0]
    have ho2 : s₂.offered = none := by rw [drawOne_preserves_offered hd2, ho1]
    unfold DeckConserved DeckZoneState.totalCards
    dsimp only
    unfold DeckZoneState.totalCards at h1 h2
    rw [ho1] at h1 h2; rw [ho2] at h2
    simp only [offeredMultiset, add_zero] at h1 h2 ⊢
    have hpair : ({a, b} : Multiset Card) = a ::ₘ b ::ₘ 0 := rfl
    rw [hpair]
    have hadd : (s₂.deck + s₂.myHand + s₂.oppHand + s₂.pubSpent + s₂.myPassed + s₂.oppPassed) +
        (a ::ₘ b ::ₘ 0) =
        a ::ₘ (b ::ₘ (s₂.deck + s₂.myHand + s₂.oppHand + s₂.pubSpent + s₂.myPassed + s₂.oppPassed)) := by
      rw [add_comm, Multiset.cons_add, Multiset.cons_add, zero_add]
    rw [hadd, h2, h1]
  | @only_one_card s₁ s₂ a h0 hd1 hd2 =>
    have h1 : a ::ₘ s₁.totalCards = D := drawOne_preserves_conservation hcons hd1
    have h2 : s₂.totalCards = s₁.totalCards :=
      drawOne_preserves_conservation (D := s₁.totalCards) rfl hd2
    have ho1 : s₁.offered = none := by rw [drawOne_preserves_offered hd1, h0]
    have ho2 : s₂.offered = none := by rw [drawOne_preserves_offered hd2, ho1]
    unfold DeckConserved DeckZoneState.totalCards
    dsimp only
    unfold DeckZoneState.totalCards at h1 h2
    rw [ho1] at h1 h2; rw [ho2] at h2
    simp only [offeredMultiset, add_zero] at h1 h2 ⊢
    have hcons' : (a ::ₘ s₂.deck) + s₂.myHand + s₂.oppHand + s₂.pubSpent + s₂.myPassed + s₂.oppPassed =
        a ::ₘ (s₂.deck + s₂.myHand + s₂.oppHand + s₂.pubSpent + s₂.myPassed + s₂.oppPassed) := by
      simp only [Multiset.cons_add]
    rw [hcons', h2, h1]
  | zero_cards _ hd1 =>
    exact drawOne_preserves_conservation hcons hd1

/-- Exact remaining unknown card pool at a post-turn Chance Node (`offered = none`):
    `U = D_full - my_hand - pub_spent - my_passed`. -/
def unknownPool (D myHand pubSpent myPassed : Multiset Card) : Multiset Card :=
  D - myHand - pubSpent - myPassed

/-- Hidden world sampled at Ply-1 Chance Node `C`: `(oppHand, oppPassed, oppOffer, remDeck)`. -/
structure HiddenWorld (Card : Type*) where
  oppHand : Multiset Card
  oppPassed : Multiset Card
  oppOffer : Option (Card × Card)
  remDeck : Multiset Card

/-- Valid hidden world support: partitions `U` with exact public zone cardinalities. -/
def ValidWorld (U : Multiset Card) (hOpp pOpp oOpp : ℕ) (w : HiddenWorld Card) : Prop :=
  w.oppHand + w.oppPassed + offeredMultiset w.oppOffer + w.remDeck = U ∧
  w.oppHand.card = hOpp ∧
  w.oppPassed.card = pOpp ∧
  (offeredMultiset w.oppOffer).card = oOpp

/-- Assemble a full `DeckZoneState` from known/public zones and a sampled `HiddenWorld`. -/
def assembleState (myHand pubSpent myPassed : Multiset Card) (w : HiddenWorld Card) :
    DeckZoneState Card where
  deck := w.remDeck
  myHand := myHand
  oppHand := w.oppHand
  pubSpent := pubSpent
  myPassed := myPassed
  oppPassed := w.oppPassed
  offered := w.oppOffer

private lemma unknownPool_add_known {D myHand pubSpent myPassed : Multiset Card}
    (hle : myHand + pubSpent + myPassed ≤ D) :
    (myHand + pubSpent + myPassed) + unknownPool D myHand pubSpent myPassed = D := by
  ext c
  have hc : Multiset.count c (myHand + pubSpent + myPassed) ≤ Multiset.count c D :=
    Multiset.le_iff_count.mp hle c
  simp only [unknownPool, Multiset.count_add, Multiset.count_sub] at hc ⊢
  omega

/-- **Theorem 1B-i (Ply-1 Resampling Deck Conservation)**:
    whenever `myHand + pubSpent + myPassed ≤ D`, sampling ANY valid hidden world `w` from
    `U = D - myHand - pubSpent - myPassed` preserves exact multiset deck conservation. -/
theorem sample_world_preserves_conservation
    {D myHand pubSpent myPassed : Multiset Card}
    (hle : myHand + pubSpent + myPassed ≤ D)
    {hOpp pOpp oOpp : ℕ} {w : HiddenWorld Card}
    (hw : ValidWorld (unknownPool D myHand pubSpent myPassed) hOpp pOpp oOpp w) :
    DeckConserved D (assembleState myHand pubSpent myPassed w) := by
  unfold DeckConserved DeckZoneState.totalCards assembleState
  dsimp only
  have hsum : w.remDeck + myHand + w.oppHand + pubSpent + myPassed + w.oppPassed +
      offeredMultiset w.oppOffer =
      (myHand + pubSpent + myPassed) +
      (w.oppHand + w.oppPassed + offeredMultiset w.oppOffer + w.remDeck) := by
    ac_rfl
  rw [hsum, hw.1, unknownPool_add_known hle]

/-- **Theorem 1B-ii (Post-Opponent-Turn Pool Identity `U' = U \ P_opp`)**:
    when Opponent publicly spends/discards multiset `P_opp`, updating `pubSpent' = pubSpent + P_opp`
    shrinks the unknown pool by exactly `P_opp`: `U' = U - P_opp`. -/
theorem post_opp_turn_pool_eq (D myHand pubSpent myPassed P_opp : Multiset Card) :
    unknownPool D myHand (pubSpent + P_opp) myPassed =
      unknownPool D myHand pubSpent myPassed - P_opp := by
  ext c
  simp only [unknownPool, Multiset.count_sub, Multiset.count_add]
  omega

/-- **Theorem 1B-iii (Post-Opponent-Turn Deck Conservation)**:
    if `myHand + pubSpent + myPassed ≤ D` and Opponent publicly spends `P_opp ≤ U`, then
    resampling any valid remaining world from `U' = U - P_opp` preserves exact conservation `D`. -/
theorem post_opp_turn_conservation
    {D myHand pubSpent myPassed P_opp : Multiset Card}
    (hle : myHand + pubSpent + myPassed ≤ D)
    (hP : P_opp ≤ unknownPool D myHand pubSpent myPassed)
    {hOpp' pOpp' oOpp' : ℕ} {w' : HiddenWorld Card}
    (hw' : ValidWorld (unknownPool D myHand pubSpent myPassed - P_opp) hOpp' pOpp' oOpp' w') :
    DeckConserved D (assembleState myHand (pubSpent + P_opp) myPassed w') := by
  have hle' : myHand + (pubSpent + P_opp) + myPassed ≤ D := by
    rw [Multiset.le_iff_count]
    intro c
    have hc1 := Multiset.le_iff_count.mp hle c
    have hc2 := Multiset.le_iff_count.mp hP c
    simp only [unknownPool, Multiset.count_add, Multiset.count_sub] at hc1 hc2 ⊢
    omega
  rw [← post_opp_turn_pool_eq D myHand pubSpent myPassed P_opp] at hw'
  exact sample_world_preserves_conservation hle' hw'

/-! ### 1C. Exact Uniform Memoryless Posterior Theorem (Conditioning on Publicly Spent `P_opp`) -/

/-- Shuffle of a base card list `u : List Card` by a permutation `σ : Equiv.Perm (Fin u.length)`. -/
def shuffleList (u : List Card) (σ : Equiv.Perm (Fin u.length)) : List Card :=
  List.ofFn fun i : Fin u.length => u[(σ i).val]

lemma shuffleList_length (u : List Card) (σ : Equiv.Perm (Fin u.length)) :
    (shuffleList u σ).length = u.length := by
  simp [shuffleList]

private lemma list_ofFn_coe_multiset {α : Type*} {n : ℕ} (f : Fin n → α) :
    (List.ofFn f : Multiset α) = Finset.univ.val.map f := by
  rw [List.ofFn_eq_map]
  rfl

lemma shuffleList_perm (u : List Card) (σ : Equiv.Perm (Fin u.length)) :
    (shuffleList u σ).Perm u := by
  rw [← Multiset.coe_eq_coe]
  unfold shuffleList
  rw [list_ofFn_coe_multiset]
  have hmap : Finset.univ.val.map (fun i : Fin u.length => u[(σ i).val]) =
      (Finset.univ.val.map (fun i : Fin u.length => σ i)).map (fun j : Fin u.length => u[j.val]) := by
    rw [Multiset.map_map]; rfl
  have huniv : Finset.univ.val.map (fun i : Fin u.length => σ i) =
      (Finset.univ : Finset (Fin u.length)).val := by
    have h1 : Finset.univ.map σ.toEmbedding = (Finset.univ : Finset (Fin u.length)) := by
      ext j
      simp only [Finset.mem_map, Finset.mem_univ, Equiv.toEmbedding_apply, true_and, iff_true]
      exact ⟨σ.symm j, σ.apply_symm_apply j⟩
    exact congrArg Finset.val h1
  rw [hmap, huniv, ← list_ofFn_coe_multiset]
  exact congrArg Multiset.ofList List.ofFn_getElem

/-- Prefix (spent slots `0 .. m-1`) of a shuffled deck list `u`. -/
def shufflePrefix (u : List Card) (m : ℕ) (σ : Equiv.Perm (Fin u.length)) : List Card :=
  (shuffleList u σ).take m

/-- Suffix (remaining unplayed slots `m .. n-1`) of a shuffled deck list `u`. -/
def shuffleSuffix (u : List Card) (m : ℕ) (σ : Equiv.Perm (Fin u.length)) : List Card :=
  (shuffleList u σ).drop m

lemma shuffleSuffix_length (u : List Card) (m : ℕ) (σ : Equiv.Perm (Fin u.length)) :
    (shuffleSuffix u m σ).length = u.length - m := by
  simp [shuffleSuffix, shuffleList]

/-- Lift a permutation `τ` of the remaining `n - m` suffix slots to a permutation of `Fin n`
    fixing all prefix slots `i < m`. -/
def liftSuffixPerm {n m : ℕ} (hm : m ≤ n) (τ : Equiv.Perm (Fin (n - m))) :
    Equiv.Perm (Fin n) where
  toFun i :=
    if h : i.val < m then i
    else ⟨m + (τ ⟨i.val - m, by omega⟩).val, by
      have := (τ ⟨i.val - m, by omega⟩).isLt; omega⟩
  invFun i :=
    if h : i.val < m then i
    else ⟨m + (τ.symm ⟨i.val - m, by omega⟩).val, by
      have := (τ.symm ⟨i.val - m, by omega⟩).isLt; omega⟩
  left_inv i := by
    by_cases h : i.val < m
    · simp [h]
    · simp only [h, ↓reduceDIte]
      have hge : ¬ (m + (τ ⟨i.val - m, by omega⟩).val < m) := by omega
      simp only [hge, ↓reduceDIte]
      apply Fin.ext
      dsimp only
      have harg : (⟨m + (τ ⟨i.val - m, by omega⟩).val - m, by omega⟩ : Fin (n - m)) =
          τ ⟨i.val - m, by omega⟩ := Fin.ext (by dsimp only; omega)
      have hsym : (τ.symm ⟨m + (τ ⟨i.val - m, by omega⟩).val - m, by omega⟩).val = i.val - m := by
        rw [harg, Equiv.symm_apply_apply]
      rw [hsym]
      omega
  right_inv i := by
    by_cases h : i.val < m
    · simp [h]
    · simp only [h, ↓reduceDIte]
      have hge : ¬ (m + (τ.symm ⟨i.val - m, by omega⟩).val < m) := by omega
      simp only [hge, ↓reduceDIte]
      apply Fin.ext
      dsimp only
      have harg : (⟨m + (τ.symm ⟨i.val - m, by omega⟩).val - m, by omega⟩ : Fin (n - m)) =
          τ.symm ⟨i.val - m, by omega⟩ := Fin.ext (by dsimp only; omega)
      have hsym : (τ ⟨m + (τ.symm ⟨i.val - m, by omega⟩).val - m, by omega⟩).val = i.val - m := by
        rw [harg, Equiv.apply_symm_apply]
      rw [hsym]
      omega

lemma shufflePrefix_comp_liftSuffixPerm (u : List Card) {m : ℕ} (hm : m ≤ u.length)
    (σ : Equiv.Perm (Fin u.length)) (τ : Equiv.Perm (Fin (u.length - m))) :
    shufflePrefix u m ((liftSuffixPerm hm τ).trans σ) = shufflePrefix u m σ := by
  unfold shufflePrefix shuffleList
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp only [List.getElem_take, List.getElem_ofFn, Equiv.trans_apply]
    have him : i < m := by simp [List.length_take] at h1; omega
    simp [liftSuffixPerm, him]

private lemma list_getElem_eq_of_eq {α : Type*} {l₁ l₂ : List α} (hl : l₁ = l₂)
    {i j : ℕ} (hi : i < l₁.length) (hj : j < l₂.length) (hij : i = j) :
    l₁[i]'hi = l₂[j]'hj := by
  subst hl; subst hij; rfl

lemma shuffleSuffix_comp_liftSuffixPerm (u : List Card) {m : ℕ} (hm : m ≤ u.length)
    (σ : Equiv.Perm (Fin u.length)) (τ : Equiv.Perm (Fin (u.length - m))) :
    shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ) =
      shuffleList (shuffleSuffix u m σ)
        (Equiv.permCongr (finCongr (shuffleSuffix_length u m σ).symm) τ) := by
  unfold shuffleSuffix shuffleList
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    have hi_sub : i < u.length - m := by simpa [shuffleList] using h2
    have hi_suf : i < (shuffleSuffix u m σ).length := by rw [shuffleSuffix_length]; exact hi_sub
    have hge : ¬ (m + i < m) := by omega
    simp only [List.getElem_drop, List.getElem_ofFn, Equiv.trans_apply, Equiv.permCongr_apply,
      finCongr_symm, finCongr_apply, liftSuffixPerm, Equiv.coe_fn_mk, hge, ↓reduceDIte]
    have hlt1 : m + (τ ⟨m + i - m, by omega⟩).val < u.length := by
      have := (τ ⟨m + i - m, by omega⟩).isLt; omega
    have hlt2 : m + (Fin.cast (shuffleSuffix_length u m σ).symm
        (τ (Fin.cast (shuffleSuffix_length u m σ) ⟨i, hi_suf⟩))).val < u.length := by
      rw [Fin.val_cast]
      have := (τ (Fin.cast (shuffleSuffix_length u m σ) ⟨i, hi_suf⟩)).isLt; omega
    have harg : (⟨m + (τ ⟨m + i - m, by omega⟩).val, hlt1⟩ : Fin u.length) =
        ⟨m + (Fin.cast (shuffleSuffix_length u m σ).symm
          (τ (Fin.cast (shuffleSuffix_length u m σ) ⟨i, hi_suf⟩))).val, hlt2⟩ := by
      apply Fin.ext
      dsimp only
      rw [Fin.val_cast]
      congr 2
      apply Fin.ext
      simp
    have hfin := congrArg σ harg
    exact list_getElem_eq_of_eq rfl _ _ (congrArg Fin.val hfin)

/-- For any two lists `l₁, l₂` that are permutations of each other, there exists a permutation
    `π : Equiv.Perm (Fin l₂.length)` realizing `l₁` as `shuffleList l₂ π`. -/
lemma exists_perm_shuffleList_of_perm {l₁ l₂ : List Card} (hp : l₁.Perm l₂) :
    ∃ π : Equiv.Perm (Fin l₂.length), l₁ = shuffleList l₂ π := by
  induction hp with
  | nil =>
    exact ⟨Equiv.refl _, rfl⟩
  | @cons x l₁ l₂ _ ih =>
    obtain ⟨π, hπ⟩ := ih
    let e : Equiv.Perm (Fin (l₂.length + 1)) :=
      { toFun := Fin.cases 0 (fun i => (π i).succ)
        invFun := Fin.cases 0 (fun i => (π.symm i).succ)
        left_inv := fun i => by refine Fin.cases ?_ (fun j => ?_) i <;> simp
        right_inv := fun i => by refine Fin.cases ?_ (fun j => ?_) i <;> simp }
    refine ⟨e, ?_⟩
    apply List.ext_getElem
    · simp [shuffleList, hπ]
    · intro i h1 h2
      cases i with
      | zero => simp [shuffleList, e]
      | succ j =>
        simp only [List.getElem_cons_succ, shuffleList, List.getElem_ofFn, e, Equiv.coe_fn_mk]
        have hj : j < l₁.length := by simp at h1; omega
        have hget : l₁[j]'hj = (shuffleList l₂ π)[j]'(by rw [← hπ]; exact hj) :=
          list_getElem_eq_of_eq hπ _ _ rfl
        rw [hget]
        simp [shuffleList]
  | @swap x y l =>
    let e : Equiv.Perm (Fin (x :: y :: l).length) :=
      Equiv.swap ⟨0, by simp⟩ ⟨1, by simp⟩
    refine ⟨e, ?_⟩
    apply List.ext_getElem
    · simp [shuffleList]
    · intro i h1 h2
      match i with
      | 0 =>
        simp only [List.getElem_cons_zero, shuffleList, List.getElem_ofFn, e, Equiv.swap_apply_left]
        rfl
      | 1 =>
        simp only [List.getElem_cons_succ, List.getElem_cons_zero, shuffleList, List.getElem_ofFn,
          e, Equiv.swap_apply_right]
      | k + 2 =>
        have hlt : k + 2 < (x :: y :: l).length := by simpa using h1
        have hne0 : (⟨k + 2, hlt⟩ : Fin (x :: y :: l).length) ≠ ⟨0, by simp⟩ := by
          intro h; have hval : k + 2 = 0 := congrArg Fin.val h; omega
        have hne1 : (⟨k + 2, hlt⟩ : Fin (x :: y :: l).length) ≠ ⟨1, by simp⟩ := by
          intro h; have hval : k + 2 = 1 := congrArg Fin.val h; omega
        simp only [List.getElem_cons_succ, shuffleList, List.getElem_ofFn, e]
        have hsw : (Equiv.swap (⟨0, by simp⟩ : Fin (x :: y :: l).length) ⟨1, by simp⟩)
            ⟨k + 2, hlt⟩ = ⟨k + 2, hlt⟩ :=
          Equiv.swap_apply_of_ne_of_ne hne0 hne1
        apply list_getElem_eq_of_eq rfl
        have hval := congrArg Fin.val hsw
        simp
  | @trans l₁ l₂ l₃ hp₁₂ hp₂₃ ih₁ ih₂ =>
    obtain ⟨π₁, hπ₁⟩ := ih₁
    obtain ⟨π₂, hπ₂⟩ := ih₂
    have hlen : l₂.length = l₃.length := hp₂₃.length_eq
    let π : Equiv.Perm (Fin l₃.length) :=
      (Equiv.permCongr (finCongr hlen) π₁).trans π₂
    refine ⟨π, ?_⟩
    apply List.ext_getElem
    · simp [shuffleList, hπ₁, hlen]
    · intro i h1 h2
      have h1' : i < (shuffleList l₂ π₁).length := by rwa [← hπ₁]
      have hg1 : l₁[i]'h1 = (shuffleList l₂ π₁)[i]'h1' := list_getElem_eq_of_eq hπ₁ _ _ rfl
      rw [hg1]
      simp only [shuffleList, List.getElem_ofFn, π, Equiv.trans_apply, Equiv.permCongr_apply,
        finCongr_symm, finCongr_apply]
      have hi2 : i < l₂.length := by simpa [shuffleList] using h1'
      have hidx : (π₁ ⟨i, hi2⟩).val < (shuffleList l₃ π₂).length := by
        rw [← hπ₂]; exact (π₁ ⟨i, hi2⟩).isLt
      have hg2 : l₂[(π₁ ⟨i, hi2⟩).val]'(π₁ ⟨i, hi2⟩).isLt =
          (shuffleList l₃ π₂)[(π₁ ⟨i, hi2⟩).val]'hidx :=
        list_getElem_eq_of_eq hπ₂ _ _ rfl
      trans (shuffleList l₃ π₂)[(π₁ ⟨i, hi2⟩).val]'hidx
      · exact hg2
      · simp only [shuffleList, List.getElem_ofFn]
        apply list_getElem_eq_of_eq rfl
        have hfin :
            (⟨(π₁ ⟨i, hi2⟩).val, by rw [← hlen]; exact (π₁ ⟨i, hi2⟩).isLt⟩ : Fin l₃.length) =
            Fin.cast hlen (π₁ (Fin.cast hlen.symm ⟨i, by simpa [shuffleList] using h2⟩)) := by
          apply Fin.ext
          simp
        exact congrArg Fin.val (congrArg π₂ hfin)

lemma sum_shuffleList_perm_eq {l₁ l₂ : List Card} (hp : l₁.Perm l₂) (f : List Card → ℝ) :
    ∑ τ : Equiv.Perm (Fin l₁.length), f (shuffleList l₁ τ) =
      ∑ τ : Equiv.Perm (Fin l₂.length), f (shuffleList l₂ τ) := by
  obtain ⟨π, rfl⟩ := exists_perm_shuffleList_of_perm hp
  have hlen : (shuffleList l₂ π).length = l₂.length := shuffleList_length l₂ π
  let bij : Equiv.Perm (Fin (shuffleList l₂ π).length) ≃ Equiv.Perm (Fin l₂.length) :=
    (Equiv.permCongr (finCongr hlen)).trans
      { toFun := fun τ => τ.trans π
        invFun := fun τ => τ.trans π.symm
        left_inv := fun τ => by ext i; simp
        right_inv := fun τ => by ext i; simp }
  refine Fintype.sum_equiv bij _ _ fun τ => ?_
  congr 1
  unfold shuffleList
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    have hi1 : i < (shuffleList l₂ π).length := by simpa [shuffleList] using h1
    have hi2 : i < l₂.length := by simpa [shuffleList] using h2
    simp only [List.getElem_ofFn]
    have hlt_l2 : (τ ⟨i, hi1⟩).val < l₂.length := hlen ▸ (τ ⟨i, hi1⟩).isLt
    have hfin :
        (⟨(τ ⟨i, hi1⟩).val, hlt_l2⟩ : Fin l₂.length) =
        ((finCongr hlen).permCongr τ) ⟨i, hi2⟩ := by
      apply Fin.ext
      simp [Equiv.permCongr_apply]
    have hbij : bij τ ⟨i, hi2⟩ = π (((finCongr hlen).permCongr τ) ⟨i, hi2⟩) := rfl
    apply list_getElem_eq_of_eq rfl
    have heq := congrArg Fin.val (hbij.trans (congrArg π hfin.symm))
    exact heq.symm

/-- Event that the first `m` publicly spent slots of a uniform shuffle of `u` yield multiset `P_opp`. -/
def spentEvent (u : List Card) (m : ℕ) (P_opp : Multiset Card) :
    Finset (Equiv.Perm (Fin u.length)) :=
  Finset.univ.filter fun σ => (shufflePrefix u m σ : Multiset Card) = P_opp

lemma shuffleSuffix_perm_of_mem_spentEvent {u u' : List Card} {m : ℕ} {P_opp : Multiset Card}
    {σ : Equiv.Perm (Fin u.length)}
    (hmem : σ ∈ spentEvent u m P_opp)
    (hu' : (u' : Multiset Card) = (u : Multiset Card) - P_opp) :
    (shuffleSuffix u m σ).Perm u' := by
  simp only [spentEvent, Finset.mem_filter, Finset.mem_univ, true_and] at hmem
  rw [← Multiset.coe_eq_coe, hu']
  have hsplit : shufflePrefix u m σ ++ shuffleSuffix u m σ = shuffleList u σ :=
    List.take_append_drop m (shuffleList u σ)
  have hms : (shufflePrefix u m σ : Multiset Card) + (shuffleSuffix u m σ : Multiset Card) =
      (u : Multiset Card) := by
    have h1 : (shufflePrefix u m σ : Multiset Card) + (shuffleSuffix u m σ : Multiset Card) =
        (shuffleList u σ : Multiset Card) :=
      (Multiset.coe_add (shufflePrefix u m σ) (shuffleSuffix u m σ)).symm.trans
        (congrArg Multiset.ofList hsplit)
    rw [h1]
    exact Multiset.coe_eq_coe.mpr (shuffleList_perm u σ)
  rw [hmem] at hms
  rw [← hms, add_tsub_cancel_left]

/-- **Theorem 1C-i (Exact Uniform Memoryless Posterior — Conditional Expectation Identity)**:
    Under a uniform random shuffle of the unknown pool `U = ↑u`, conditioning on Opponent publicly
    spending multiset `P_opp` (`P_opp.card = m ≤ u.length`) gives the **EXACT** same conditional
    expectation for ANY observable `f` of the remaining unplayed cards as drawing a fresh uniform
    shuffle of the updated unknown pool `U' = U - P_opp = ↑u'`! (Works identically with duplicate
    card copies in the Full-46 deck.) -/
theorem uniform_posterior_condExp_eq_fresh_resample
    {u u' : List Card} {m : ℕ} {P_opp : Multiset Card}
    (hm : m ≤ u.length)
    (hu' : (u' : Multiset Card) = (u : Multiset Card) - P_opp)
    (hne : (spentEvent u m P_opp).Nonempty)
    (f : List Card → ℝ) :
    (∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m σ)) /
        ((spentEvent u m P_opp).card : ℝ) =
      (∑ τ : Equiv.Perm (Fin u'.length), f (shuffleList u' τ)) /
        (Fintype.card (Equiv.Perm (Fin u'.length)) : ℝ) := by
  have hlen_u' : u'.length = u.length - m := by
    obtain ⟨σ₀, hσ₀⟩ := hne
    have hp := shuffleSuffix_perm_of_mem_spentEvent hσ₀ hu'
    rw [← hp.length_eq, shuffleSuffix_length]
  have hrow : ∀ τ : Equiv.Perm (Fin (u.length - m)),
      ∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ)) =
        ∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m σ) := by
    intro τ
    refine Finset.sum_bij (fun σ _ => (liftSuffixPerm hm τ).trans σ) ?_ ?_ ?_ ?_
    · intro σ hσ
      simp only [spentEvent, Finset.mem_filter, Finset.mem_univ, true_and] at hσ ⊢
      rw [shufflePrefix_comp_liftSuffixPerm, hσ]
    · intro σ₁ _ σ₂ _ heq
      ext i
      have hval := congrFun (congrArg DFunLike.coe heq) ((liftSuffixPerm hm τ).symm i)
      simp only [Equiv.trans_apply, Equiv.apply_symm_apply] at hval
      exact congrArg Fin.val hval
    · intro σ hσ
      refine ⟨(liftSuffixPerm hm τ).symm.trans σ, ?_, ?_⟩
      · simp only [spentEvent, Finset.mem_filter, Finset.mem_univ, true_and] at hσ ⊢
        have hsymm : (liftSuffixPerm hm τ).symm = liftSuffixPerm hm τ.symm := by
          ext i; simp [liftSuffixPerm]
        rw [hsymm, shufflePrefix_comp_liftSuffixPerm, hσ]
      · ext i; simp
    · intro _ _; rfl
  have hcol : ∀ σ ∈ spentEvent u m P_opp,
      ∑ τ : Equiv.Perm (Fin (u.length - m)),
        f (shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ)) =
      ∑ τ : Equiv.Perm (Fin u'.length), f (shuffleList u' τ) := by
    intro σ hσ
    have hp : (shuffleSuffix u m σ).Perm u' := shuffleSuffix_perm_of_mem_spentEvent hσ hu'
    have h1 :
        ∑ τ : Equiv.Perm (Fin (u.length - m)),
          f (shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ)) =
        ∑ τ : Equiv.Perm (Fin (shuffleSuffix u m σ).length),
          f (shuffleList (shuffleSuffix u m σ) τ) := by
      refine Fintype.sum_equiv
        (Equiv.permCongr (finCongr (shuffleSuffix_length u m σ).symm)) _ _ fun τ => ?_
      rw [shuffleSuffix_comp_liftSuffixPerm u hm σ τ]
    rw [h1, sum_shuffleList_perm_eq hp f]
  have hdouble :
      (Fintype.card (Equiv.Perm (Fin (u.length - m))) : ℝ) *
        (∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m σ)) =
      ((spentEvent u m P_opp).card : ℝ) *
        (∑ τ : Equiv.Perm (Fin u'.length), f (shuffleList u' τ)) := by
    calc
      (Fintype.card (Equiv.Perm (Fin (u.length - m))) : ℝ) *
          (∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m σ))
          = ∑ _τ : Equiv.Perm (Fin (u.length - m)),
              ∑ σ ∈ spentEvent u m P_opp, f (shuffleSuffix u m σ) := by
                rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      _ = ∑ τ : Equiv.Perm (Fin (u.length - m)),
            ∑ σ ∈ spentEvent u m P_opp,
              f (shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ)) :=
            Finset.sum_congr rfl fun τ _ => (hrow τ).symm
      _ = ∑ σ ∈ spentEvent u m P_opp,
            ∑ τ : Equiv.Perm (Fin (u.length - m)),
              f (shuffleSuffix u m ((liftSuffixPerm hm τ).trans σ)) :=
            Finset.sum_comm
      _ = ∑ _σ ∈ spentEvent u m P_opp,
            ∑ τ : Equiv.Perm (Fin u'.length), f (shuffleList u' τ) :=
            Finset.sum_congr rfl fun σ hσ => hcol σ hσ
      _ = ((spentEvent u m P_opp).card : ℝ) *
            (∑ τ : Equiv.Perm (Fin u'.length), f (shuffleList u' τ)) := by
            rw [Finset.sum_const, nsmul_eq_mul]
  have hcard_eq : Fintype.card (Equiv.Perm (Fin (u.length - m))) =
      Fintype.card (Equiv.Perm (Fin u'.length)) := by
    rw [hlen_u']
  rw [hcard_eq] at hdouble
  have hne_event : ((spentEvent u m P_opp).card : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hne)
  have hne_perm : (Fintype.card (Equiv.Perm (Fin u'.length)) : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [div_eq_div_iff hne_event hne_perm]
  linarith

/-- **Theorem 1C-ii (Uniform Posterior Fiber Equality)**:
    For ANY two valid remaining suffix orderings `suf₁, suf₂` of `U' = U - P_opp`, the exact
    number of shuffles in `spentEvent u m P_opp` yielding `suf₁` equals the number yielding `suf₂`. -/
theorem uniform_shuffle_posterior_fiber_eq
    {u : List Card} {m : ℕ} {P_opp : Multiset Card}
    (hm : m ≤ u.length)
    {suf₁ suf₂ : List Card}
    (hperm : suf₁.Perm suf₂)
    (hlen₁ : suf₁.length = u.length - m) :
    ((spentEvent u m P_opp).filter fun σ => shuffleSuffix u m σ = suf₁).card =
      ((spentEvent u m P_opp).filter fun σ => shuffleSuffix u m σ = suf₂).card := by
  obtain ⟨π, hπ⟩ := exists_perm_shuffleList_of_perm hperm.symm
  let τ : Equiv.Perm (Fin (u.length - m)) :=
    Equiv.permCongr (finCongr hlen₁) π
  refine Finset.card_bij (fun σ _ => (liftSuffixPerm hm τ).trans σ) ?_ ?_ ?_
  · intro σ hσ
    simp only [Finset.mem_filter] at hσ ⊢
    rcases hσ with ⟨hmem, hsuf⟩
    refine ⟨?_, ?_⟩
    · simp only [spentEvent, Finset.mem_filter, Finset.mem_univ, true_and] at hmem ⊢
      rw [shufflePrefix_comp_liftSuffixPerm, hmem]
    · rw [shuffleSuffix_comp_liftSuffixPerm, hπ]
      apply List.ext_getElem
      · simp [shuffleList, hsuf]
      · intro i h1 h2
        simp only [shuffleList, List.getElem_ofFn, Equiv.permCongr_apply, finCongr_symm,
          finCongr_apply, τ]
        apply list_getElem_eq_of_eq hsuf
        simp
  · intro σ₁ _ σ₂ _ heq
    ext i
    have hval := congrFun (congrArg DFunLike.coe heq) ((liftSuffixPerm hm τ).symm i)
    simp only [Equiv.trans_apply, Equiv.apply_symm_apply] at hval
    exact congrArg Fin.val hval
  · intro σ hσ
    simp only [Finset.mem_filter] at hσ
    rcases hσ with ⟨hmem, hsuf⟩
    refine ⟨(liftSuffixPerm hm τ).symm.trans σ, ?_, by ext i; simp⟩
    simp only [Finset.mem_filter]
    have hsymm : (liftSuffixPerm hm τ).symm = liftSuffixPerm hm τ.symm := by
      ext i; simp [liftSuffixPerm]
    refine ⟨?_, ?_⟩
    · simp only [spentEvent, Finset.mem_filter, Finset.mem_univ, true_and] at hmem ⊢
      rw [hsymm, shufflePrefix_comp_liftSuffixPerm, hmem]
    · rw [hsymm, shuffleSuffix_comp_liftSuffixPerm]
      apply List.ext_getElem
      · simp [shuffleList, hsuf, hperm.length_eq.symm]
      · intro i h1 h2
        have hi_suf : i < (shuffleSuffix u m σ).length := by simpa [shuffleList] using h1
        simp only [shuffleList, List.getElem_ofFn, Equiv.permCongr_apply, finCongr_symm,
          finCongr_apply, τ]
        have hτsym : ∀ j : Fin (u.length - m),
            (((finCongr hlen₁).permCongr π).symm j).val = (π.symm (Fin.cast hlen₁.symm j)).val := by
          intro j
          change ((finCongr hlen₁) (π.symm ((finCongr hlen₁).symm j))).val = _
          simp
        have hval_eq :
            (Fin.cast (shuffleSuffix_length u m σ).symm
              (((finCongr hlen₁).permCongr π).symm
                (Fin.cast (shuffleSuffix_length u m σ) ⟨i, hi_suf⟩))).val =
            (π.symm ⟨i, h2⟩).val := by
          rw [Fin.val_cast, hτsym]
          congr 2
        trans suf₂[(π.symm ⟨i, h2⟩).val]'(by rw [← hperm.length_eq]; exact (π.symm ⟨i, h2⟩).isLt)
        · exact list_getElem_eq_of_eq hsuf _ _ hval_eq
        · have hget2 : suf₂[(π.symm ⟨i, h2⟩).val]'(by rw [← hperm.length_eq]; exact (π.symm ⟨i, h2⟩).isLt) =
              (shuffleList suf₁ π)[(π.symm ⟨i, h2⟩).val]'(by rw [shuffleList_length]; exact (π.symm ⟨i, h2⟩).isLt) :=
            list_getElem_eq_of_eq hπ _ _ rfl
          rw [hget2]
          simp only [shuffleList, List.getElem_ofFn, Fin.eta, Equiv.apply_symm_apply]

end DeckConservation

/-! ## Section 2: Exact Public-State Merging Theorem & Consistent-Branch vs. Resampled Comparison -/

section PublicStateMerging

/-- Memoryless public-state stochastic game where:
    - Each public observable state `p : Pub` (modeling `(board, my_hand, pub_spent, my_passed,
      opp_hand_size, pub_passed_cnt)`) carries a memoryless belief `μ p ∈ Δ(Hid)` over hidden
      worlds `h : Hid` (uniform over valid worlds from `U(p)`).
    - Legal actions `actions p h` depend on `(p, h)` (e.g., opponent's legal spell turns depend on
      their hidden hand `h`).
    - Crucially, the post-turn public observable state `pubNext p a : Pub`, immediate reward
      `rew p a : ℝ`, and turn-flip `opp p a : Bool` depend ONLY on `(p, a)` (NOT on unplayed
      hidden cards in `h`!). -/
structure PublicStateGame (Pub Hid Act : Type*) [DecidableEq Pub] [Fintype Hid] where
  actions : Pub → Hid → Finset Act
  actions_nonempty : ∀ p h, (actions p h).Nonempty
  belief : Pub → Hid → ℝ
  belief_nonneg : ∀ p h, 0 ≤ belief p h
  belief_sum_one : ∀ p, ∑ h : Hid, belief p h = 1
  pubNext : Pub → Act → Pub
  rew : Pub → Act → ℝ
  opp : Pub → Act → Bool
  γ : ℝ
  γ_nonneg : 0 ≤ γ

namespace PublicStateGame

variable {Pub Hid Act : Type*} [DecidableEq Pub] [Fintype Hid]
variable (G : PublicStateGame Pub Hid Act)

/-- Unmerged expectimax value of a single-world decision node `(p, h)` given continuation values
    `V_chance : Pub → ℝ` at the next-ply chance nodes. -/
def worldDecisionVal (V_chance : Pub → ℝ) (p : Pub) (h : Hid) : ℝ :=
  (G.actions p h).sup' (G.actions_nonempty p h) fun a =>
    G.rew p a + G.γ * edgeSign (G.opp p a) (V_chance (G.pubNext p a))

/-- Unmerged chance node value `E_{h ~ μ(p)}[worldDecisionVal V_chance p h]`. -/
def unmergedChanceVal (V_chance : Pub → ℝ) (p : Pub) : ℝ :=
  ∑ h : Hid, G.belief p h * G.worldDecisionVal V_chance p h

/-- Given a reply selection `reply : Hid → Act` across sibling worlds at chance node `p`,
    probability mass reaching merged post-turn public state `q : Pub`. -/
def mergedReachProb (p : Pub) (reply : Hid → Act) (q : Pub) : ℝ :=
  ∑ h ∈ Finset.univ.filter (fun h => G.pubNext p (reply h) = q), G.belief p h

/-- **Theorem 2A (Exact One-Step Public-State Merging Theorem — Zero Bias)**:
    For ANY reply selection `reply : Hid → Act` across sibling worlds under chance node `C(p)`,
    grouping sibling worlds that produce the SAME post-turn public observable state
    `q = pubNext p (reply h)` into ONE merged next-ply chance node `V_chance q` (with fresh
    memoryless resampling from `U'(q)`) produces the **EXACT** same expectation (`0` bias vs.
    the unmerged tree!). -/
theorem public_state_merging_one_step_exact (p : Pub) (reply : Hid → Act)
    (V_chance : Pub → ℝ) :
    ∑ h : Hid, G.belief p h * V_chance (G.pubNext p (reply h)) =
      ∑ q ∈ Finset.univ.image (fun h => G.pubNext p (reply h)),
        G.mergedReachProb p reply q * V_chance q := by
  rw [← Finset.sum_fiberwise_of_maps_to
    (g := fun h : Hid => G.pubNext p (reply h))
    (t := Finset.univ.image (fun h => G.pubNext p (reply h)))
    (fun h _ => Finset.mem_image_of_mem _ (Finset.mem_univ h))]
  refine Finset.sum_congr rfl fun q _ => ?_
  unfold mergedReachProb
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun h hh => ?_
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hh
  rw [hh]

/-- Exact finite-horizon (`d`-ply) unmerged memoryless-resampled expectimax value:
    each sibling world `(p, h)` expands its own separate next-ply chance subtree. -/
def unmergedHorizonVal (V₀ : Pub → ℝ) : ℕ → Pub → ℝ
  | 0, p => V₀ p
  | d + 1, p =>
      ∑ h : Hid, G.belief p h *
        ((G.actions p h).sup' (G.actions_nonempty p h) fun a =>
          G.rew p a + G.γ * edgeSign (G.opp p a) (unmergedHorizonVal V₀ d (G.pubNext p a)))

/-- Exact finite-horizon (`d`-ply) public-state-merged DAG expectimax value:
    each distinct post-turn public state `q` is merged into a SINGLE shared chance node
    evaluated once via `mergedHorizonVal V₀ d q` and reused across all sibling worlds reaching `q`. -/
def mergedHorizonVal (V₀ : Pub → ℝ) : ℕ → Pub → ℝ
  | 0, p => V₀ p
  | d + 1, p =>
      let V_next : Pub → ℝ := mergedHorizonVal V₀ d
      ∑ h : Hid, G.belief p h *
        ((G.actions p h).sup' (G.actions_nonempty p h) fun a =>
          G.rew p a + G.γ * edgeSign (G.opp p a) (V_next (G.pubNext p a)))

/-- **Theorem 2B (Exact Multi-Ply Public-State Merging Theorem — Zero Bias at Every Ply)**:
    For EVERY horizon `d : ℕ` and EVERY public state `p : Pub`, merging identical post-turn public
    states across sibling chance worlds into shared DAG chance nodes with fresh resampling from
    `U'` preserves the **EXACT** `d`-ply expectimax value (`0` bias!). -/
theorem public_state_merging_multidepth_exact (V₀ : Pub → ℝ) :
    ∀ d p, G.mergedHorizonVal V₀ d p = G.unmergedHorizonVal V₀ d p := by
  intro d
  induction d with
  | zero => intro p; rfl
  | succ d ih =>
    intro p
    simp only [mergedHorizonVal, unmergedHorizonVal]
    refine Finset.sum_congr rfl fun h _ => ?_
    congr 1
    congr 1
    funext a
    rw [ih (G.pubNext p a)]

/-- Corollary: Under any optimal reply selector `reply` realizing the decision max at each world
    (with constant `opp = flip` and `rew = 0`), the merged `(d+1)`-ply value is literally the
    probability-weighted sum over DISTINCT merged post-turn public states `q`. -/
theorem public_state_merging_dag_backup (V₀ : Pub → ℝ) (d : ℕ) (p : Pub)
    (flip : Bool)
    (reply : Hid → Act)
    (hopt : ∀ h : Hid,
      G.worldDecisionVal (G.mergedHorizonVal V₀ d) p h =
      G.γ * edgeSign flip (G.mergedHorizonVal V₀ d (G.pubNext p (reply h)))) :
    G.unmergedHorizonVal V₀ (d + 1) p =
      G.γ * edgeSign flip
        (∑ q ∈ Finset.univ.image (fun h => G.pubNext p (reply h)),
          G.mergedReachProb p reply q * G.mergedHorizonVal V₀ d q) := by
  rw [← G.public_state_merging_multidepth_exact V₀ (d + 1) p]
  have h1 : G.mergedHorizonVal V₀ (d + 1) p =
      ∑ h : Hid, G.belief p h * G.worldDecisionVal (G.mergedHorizonVal V₀ d) p h := by
    rfl
  rw [h1]
  have h2 :
      ∑ h : Hid, G.belief p h * G.worldDecisionVal (G.mergedHorizonVal V₀ d) p h =
      G.γ * edgeSign flip (∑ h : Hid, G.belief p h * G.mergedHorizonVal V₀ d (G.pubNext p (reply h))) := by
    have hpull : ∀ v : Hid → ℝ,
        ∑ h : Hid, G.belief p h * (G.γ * edgeSign flip (v h)) =
        G.γ * edgeSign flip (∑ h : Hid, G.belief p h * v h) := by
      intro v
      cases flip
      · simp only [edgeSign, Bool.false_eq_true, ↓reduceIte, Finset.mul_sum]
        refine Finset.sum_congr rfl fun h _ => by ring
      · simp only [edgeSign, ↓reduceIte, mul_neg, ← Finset.sum_neg_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun h _ => by ring
    calc
      ∑ h : Hid, G.belief p h * G.worldDecisionVal (G.mergedHorizonVal V₀ d) p h
          = ∑ h : Hid, G.belief p h * (G.γ * edgeSign flip (G.mergedHorizonVal V₀ d (G.pubNext p (reply h)))) :=
            Finset.sum_congr rfl fun h _ => by rw [hopt h]
      _ = G.γ * edgeSign flip (∑ h : Hid, G.belief p h * G.mergedHorizonVal V₀ d (G.pubNext p (reply h))) :=
            hpull _
  rw [h2, G.public_state_merging_one_step_exact p reply (G.mergedHorizonVal V₀ d)]

end PublicStateGame

/-! ### 2B. Finite-Sample Variance Reduction from Visit Pooling Across Merged Public States -/

/-- **Theorem 2C-i (Pooled Merged-Node Variance Dominance — Exact Cauchy-Schwarz Bound)**:
    When `m` sibling branches reach the same post-turn public state `q` with positive visit counts
    `n i > 0` (pooled total `N = ∑ i, n i`), any convex combination `∑ w i = 1` of independent
    unmerged per-branch estimators (each with variance `σ² / n i`) has variance
    `∑ w i² * (σ² / n i) ≥ σ² / N`, i.e., pooling all `N` visits into ONE merged chance node
    achieves the **global minimum variance** `σ² / N`! -/
theorem public_state_merging_variance_reduction {ι : Type*} {s : Finset ι}
    {n w : ι → ℝ} {σ2 : ℝ}
    (hσ : 0 ≤ σ2)
    (hn : ∀ i ∈ s, 0 < n i)
    (hw_sum : ∑ i ∈ s, w i = 1) :
    σ2 / (∑ i ∈ s, n i) ≤ ∑ i ∈ s, (w i) ^ 2 * (σ2 / n i) := by
  by_cases hs : s = ∅
  · subst hs; simp at hw_sum
  have hne : s.Nonempty := Finset.nonempty_iff_ne_empty.mpr hs
  have hN_pos : 0 < ∑ i ∈ s, n i := Finset.sum_pos hn hne
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s
    (fun i => Real.sqrt (n i))
    (fun i => w i / Real.sqrt (n i))
  have hlhs : ∑ i ∈ s, Real.sqrt (n i) * (w i / Real.sqrt (n i)) = 1 := by
    rw [← hw_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hsq : Real.sqrt (n i) ≠ 0 := (Real.sqrt_pos.mpr (hn i hi)).ne'
    field_simp [hsq]
  have hrhs1 : ∑ i ∈ s, (Real.sqrt (n i)) ^ 2 = ∑ i ∈ s, n i :=
    Finset.sum_congr rfl fun i hi => Real.sq_sqrt (hn i hi).le
  have hrhs2 : ∑ i ∈ s, (w i / Real.sqrt (n i)) ^ 2 = ∑ i ∈ s, (w i) ^ 2 / n i :=
    Finset.sum_congr rfl fun i hi => by
      rw [div_pow, Real.sq_sqrt (hn i hi).le]
  rw [hlhs, hrhs1, hrhs2, one_pow] at hcs
  have h1 : 1 / (∑ i ∈ s, n i) ≤ ∑ i ∈ s, (w i) ^ 2 / n i :=
    (div_le_iff₀ hN_pos).mpr (by linarith)
  have hmul : σ2 * (1 / (∑ i ∈ s, n i)) ≤ σ2 * (∑ i ∈ s, (w i) ^ 2 / n i) :=
    mul_le_mul_of_nonneg_left h1 hσ
  have hl : σ2 * (1 / (∑ i ∈ s, n i)) = σ2 / (∑ i ∈ s, n i) := by ring
  have hr : σ2 * (∑ i ∈ s, (w i) ^ 2 / n i) = ∑ i ∈ s, (w i) ^ 2 * (σ2 / n i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- **Theorem 2C-ii (Strict Per-Branch Variance Improvement)**:
    Whenever at least two sibling branches with positive visits merge (`∃ j ∈ s, j ≠ i`), the
    pooled merged chance node has **strictly smaller** variance than unmerged branch `i`:
    `σ² / (∑ n) < σ² / n i`. -/
theorem merged_var_strict_lt_per_branch {ι : Type*} [DecidableEq ι] {s : Finset ι}
    {n : ι → ℝ} {σ2 : ℝ} {i j : ι}
    (hσ : 0 < σ2) (hn : ∀ k ∈ s, 0 < n k)
    (hi : i ∈ s) (hj : j ∈ s) (hne : j ≠ i) :
    σ2 / (∑ k ∈ s, n k) < σ2 / n i := by
  have hpair : n i + n j ≤ ∑ k ∈ s, n k := by
    have hsub : ({i, j} : Finset ι) ⊆ s := by
      intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl <;> assumption
    have hle := Finset.sum_le_sum_of_subset_of_nonneg hsub fun k hk _ => (hn k hk).le
    rw [Finset.sum_pair hne.symm] at hle
    exact hle
  have hlt : n i < ∑ k ∈ s, n k := by linarith [hn j hj]
  exact div_lt_div_of_pos_left hσ (hn i hi) hlt

/-! ### 2C. Consistent-Branch Expectimax vs. Public-State-Resampled Expectimax -/

/-- Two-ply hidden-world model comparing:
    - **Consistent-branch expectimax**: initial hidden world `(h₁, h₂)` is drawn at Ply 1 and the
      unplayed component `h₂` stays FIXED along the branch into Ply 2+;
    - **Public-state-resampled expectimax**: after observing the Ply-1 public outcome `o = pub₁(h₁, h₂)`,
      the unplayed component `h₂'` is freshly resampled from the memoryless prior `μ₂`! -/
structure TwoPlyHiddenModel (H₁ H₂ Pub₁ Act₂ : Type*) [Fintype H₁] [Fintype H₂] where
  prior : H₁ → H₂ → ℝ
  prior_nonneg : ∀ h₁ h₂, 0 ≤ prior h₁ h₂
  prior_sum_one : ∑ h₁ : H₁, ∑ h₂ : H₂, prior h₁ h₂ = 1
  pub₁ : H₁ → H₂ → Pub₁
  resamplePrior : Pub₁ → H₂ → ℝ
  resamplePrior_nonneg : ∀ p h₂, 0 ≤ resamplePrior p h₂
  resamplePrior_sum_one : ∀ p, ∑ h₂ : H₂, resamplePrior p h₂ = 1
  actions₂ : Pub₁ → Finset Act₂
  actions₂_nonempty : ∀ p, (actions₂ p).Nonempty
  payoff : Pub₁ → H₂ → Act₂ → ℝ

namespace TwoPlyHiddenModel

variable {H₁ H₂ Pub₁ Act₂ : Type*} [Fintype H₁] [Fintype H₂]
variable (M : TwoPlyHiddenModel H₁ H₂ Pub₁ Act₂)

/-- Consistent-branch expectimax value: Ply-2 decision chooses `a₂` knowing the fixed `h₂` along
    its branch (standard single-world-after-Ply-1 consistent-tree evaluation). -/
def consistentValue : ℝ :=
  ∑ h₁ : H₁, ∑ h₂ : H₂, M.prior h₁ h₂ *
    ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
      M.payoff (M.pub₁ h₁ h₂) h₂ a₂)

/-- Public-state-resampled expectimax value: after Ply 1 produces public state `p = pub₁(h₁, h₂)`,
    Ply-2 decision chooses `a₂` BEFORE Nature resamples `h₂' ~ resamplePrior p`. -/
def resampledValue : ℝ :=
  ∑ h₁ : H₁, ∑ h₂ : H₂, M.prior h₁ h₂ *
    ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
      ∑ h₂' : H₂, M.resamplePrior (M.pub₁ h₁ h₂) h₂' * M.payoff (M.pub₁ h₁ h₂) h₂' a₂)

/-- **Theorem 2D-i (Consistent-Branch ≥ Public-State-Resampled under Memoryless Product Prior)**:
    When the Ply-1 prior factorizes `prior h₁ h₂ = μ₁ h₁ * μ₂ h₂`, the Ply-1 public transition
    does not depend on unplayed `h₂` (`pub₁ h₁ h₂ = pub₀ h₁`), and `resamplePrior = μ₂`,
    then `resampledValue ≤ consistentValue` always (Jensen / strategy-fusion inequality on Ply 2+). -/
theorem resampled_le_consistent_of_product_prior
    {μ₁ : H₁ → ℝ} {μ₂ : H₂ → ℝ} {pub₀ : H₁ → Pub₁}
    (hμ₁ : ∀ h₁, 0 ≤ μ₁ h₁)
    (hprod : ∀ h₁ h₂, M.prior h₁ h₂ = μ₁ h₁ * μ₂ h₂)
    (hpub : ∀ h₁ h₂, M.pub₁ h₁ h₂ = pub₀ h₁)
    (hres : ∀ p h₂, M.resamplePrior p h₂ = μ₂ h₂)
    (hμ₂_nonneg : ∀ h₂, 0 ≤ μ₂ h₂)
    (hμ₂_sum : ∑ h₂ : H₂, μ₂ h₂ = 1) :
    M.resampledValue ≤ M.consistentValue := by
  unfold resampledValue consistentValue
  refine Finset.sum_le_sum fun h₁ _ => ?_
  have hlhs :
      ∑ h₂ : H₂, M.prior h₁ h₂ *
        ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
          ∑ h₂' : H₂, M.resamplePrior (M.pub₁ h₁ h₂) h₂' * M.payoff (M.pub₁ h₁ h₂) h₂' a₂) =
      μ₁ h₁ *
        ((M.actions₂ (pub₀ h₁)).sup' (M.actions₂_nonempty _) fun a₂ =>
          ∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a₂) := by
    have hcongr : ∀ h₂ : H₂,
        M.prior h₁ h₂ *
          ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
            ∑ h₂' : H₂, M.resamplePrior (M.pub₁ h₁ h₂) h₂' * M.payoff (M.pub₁ h₁ h₂) h₂' a₂) =
        μ₂ h₂ * (μ₁ h₁ *
          ((M.actions₂ (pub₀ h₁)).sup' (M.actions₂_nonempty _) fun a₂ =>
            ∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a₂)) := fun h₂ => by
      simp only [hprod, hpub, hres]; ring
    rw [Finset.sum_congr rfl fun h₂ _ => hcongr h₂, ← Finset.sum_mul, hμ₂_sum, one_mul]
  have hrhs :
      ∑ h₂ : H₂, M.prior h₁ h₂ *
        ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
          M.payoff (M.pub₁ h₁ h₂) h₂ a₂) =
      μ₁ h₁ *
        (∑ h₂ : H₂, μ₂ h₂ *
          ((M.actions₂ (pub₀ h₁)).sup' (M.actions₂_nonempty _) fun a₂ =>
            M.payoff (pub₀ h₁) h₂ a₂)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun h₂ _ => by simp only [hprod, hpub]; ring
  rw [hlhs, hrhs]
  apply mul_le_mul_of_nonneg_left _ (hμ₁ h₁)
  refine Finset.sup'_le (M.actions₂_nonempty (pub₀ h₁)) _ fun a₂ ha₂ => ?_
  refine Finset.sum_le_sum fun h₂ _ => ?_
  exact mul_le_mul_of_nonneg_left
    (Finset.le_sup' (f := fun a => M.payoff (pub₀ h₁) h₂ a) ha₂)
    (hμ₂_nonneg h₂)

/-- **Theorem 2D-ii (Exact Equivalence of Consistent-Branch & Public-State-Resampled)**:
    Whenever the product prior holds, `pub₁` is independent of unplayed `h₂`, and there exists a
    uniformly optimal Ply-2 action `a_star h₁` at each `pub₀ h₁`, consistent-branch and
    public-state-resampled expectimax are IDENTICAL (`0` gap)! -/
theorem consistent_eq_resampled_of_uninformative
    {μ₁ : H₁ → ℝ} {μ₂ : H₂ → ℝ} {pub₀ : H₁ → Pub₁}
    (hprod : ∀ h₁ h₂, M.prior h₁ h₂ = μ₁ h₁ * μ₂ h₂)
    (hpub : ∀ h₁ h₂, M.pub₁ h₁ h₂ = pub₀ h₁)
    (hres : ∀ p h₂, M.resamplePrior p h₂ = μ₂ h₂)
    (hμ₂_nonneg : ∀ h₂, 0 ≤ μ₂ h₂)
    (hμ₂_sum : ∑ h₂ : H₂, μ₂ h₂ = 1)
    (hdom : ∀ h₁, ∃ a_star ∈ M.actions₂ (pub₀ h₁),
      ∀ h₂, ∀ a₂ ∈ M.actions₂ (pub₀ h₁), M.payoff (pub₀ h₁) h₂ a₂ ≤ M.payoff (pub₀ h₁) h₂ a_star) :
    M.consistentValue = M.resampledValue := by
  unfold consistentValue resampledValue
  refine Finset.sum_congr rfl fun h₁ _ => ?_
  obtain ⟨a_star, ha_star, hmax⟩ := hdom h₁
  have hsup_c : ∀ h₂,
      ((M.actions₂ (pub₀ h₁)).sup' (M.actions₂_nonempty _) fun a₂ => M.payoff (pub₀ h₁) h₂ a₂) =
        M.payoff (pub₀ h₁) h₂ a_star := fun h₂ =>
    le_antisymm (Finset.sup'_le _ _ fun a₂ ha₂ => hmax h₂ a₂ ha₂)
      (Finset.le_sup' (f := fun a₂ => M.payoff (pub₀ h₁) h₂ a₂) ha_star)
  have hsup_r :
      ((M.actions₂ (pub₀ h₁)).sup' (M.actions₂_nonempty _) fun a₂ =>
        ∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a₂) =
      ∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a_star := by
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a₂ ha₂ => Finset.sum_le_sum fun h₂' _ => ?_
      exact mul_le_mul_of_nonneg_left (hmax h₂' a₂ ha₂) (hμ₂_nonneg h₂')
    · exact Finset.le_sup' (f := fun a₂ => ∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a₂) ha_star
  calc
    ∑ h₂ : H₂, M.prior h₁ h₂ *
        ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
          M.payoff (M.pub₁ h₁ h₂) h₂ a₂)
        = ∑ h₂ : H₂, μ₁ h₁ * μ₂ h₂ * M.payoff (pub₀ h₁) h₂ a_star :=
          Finset.sum_congr rfl fun h₂ _ => by simp only [hprod, hpub, hsup_c]
    _ = μ₁ h₁ * (∑ h₂ : H₂, μ₂ h₂ * M.payoff (pub₀ h₁) h₂ a_star) := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun h₂ _ => by ring
    _ = (∑ h₂ : H₂, μ₂ h₂) * (μ₁ h₁ * (∑ h₂' : H₂, μ₂ h₂' * M.payoff (pub₀ h₁) h₂' a_star)) := by
          rw [hμ₂_sum, one_mul]
    _ = ∑ h₂ : H₂, M.prior h₁ h₂ *
          ((M.actions₂ (M.pub₁ h₁ h₂)).sup' (M.actions₂_nonempty _) fun a₂ =>
            ∑ h₂' : H₂, M.resamplePrior (M.pub₁ h₁ h₂) h₂' * M.payoff (M.pub₁ h₁ h₂) h₂' a₂) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun h₂ _ => ?_
          simp only [hprod, hpub, hres, hsup_r]; ring

end TwoPlyHiddenModel

/-- Concrete 2-world, 2-ply separation example between consistent-branch and public-state-resampled
    expectimax: `H₁ = Unit`, `H₂ = Bool` (`oppHasWard`), `Pub₁ = Unit`, `Act₂ = Bool` (`{attack, hold}`),
    payoff `1` if `h₂ = a₂` else `0`. -/
noncomputable def consistentVsResampledModel :
    TwoPlyHiddenModel Unit Bool Unit Bool where
  prior _ _ := (1 / 2 : ℝ)
  prior_nonneg _ _ := by norm_num
  prior_sum_one := by simp
  pub₁ _ _ := ()
  resamplePrior _ _ := (1 / 2 : ℝ)
  resamplePrior_nonneg _ _ := by norm_num
  resamplePrior_sum_one _ := by simp
  actions₂ _ := Finset.univ
  actions₂_nonempty _ := ⟨false, Finset.mem_univ _⟩
  payoff _ h₂ a₂ := if h₂ = a₂ then (1 : ℝ) else 0

/-- **Theorem 2D-iii (Strict Separation Between Consistent-Branch and Resampled Expectimax)**:
    In `consistentVsResampledModel`, public-state-resampled expectimax (enforcing zero Ply-2
    peeking at unplayed opponent cards) evaluates to `1/2`, whereas consistent-branch expectimax
    (keeping `h₂` fixed and visible on Ply 2) suffers Ply-2 strategy-fusion overestimation to `1`
    (strict gap `1/2 > 0`)! -/
theorem consistent_vs_resampled_strict_separation :
    consistentVsResampledModel.resampledValue = 1 / 2 ∧
    consistentVsResampledModel.consistentValue = 1 ∧
    consistentVsResampledModel.resampledValue < consistentVsResampledModel.consistentValue := by
  have hbool : ∀ f : Bool → ℝ, ∑ b : Bool, f b = f false + f true := fun f => by
    have hu : (Finset.univ : Finset Bool) = {false, true} := by decide
    rw [hu, Finset.sum_pair (by decide)]
  have hsup_bool : ∀ f : Bool → ℝ,
      (Finset.univ : Finset Bool).sup' ⟨false, Finset.mem_univ _⟩ f = max (f false) (f true) := fun f => by
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun b _ => ?_
      cases b
      · exact le_max_left _ _
      · exact le_max_right _ _
    · exact max_le
        (Finset.le_sup' (f := f) (Finset.mem_univ false))
        (Finset.le_sup' (f := f) (Finset.mem_univ true))
  have hr : consistentVsResampledModel.resampledValue = 1 / 2 := by
    unfold TwoPlyHiddenModel.resampledValue consistentVsResampledModel
    simp only [Fintype.sum_unique]
    rw [hbool]
    simp only [hsup_bool, hbool]
    norm_num
  have hc : consistentVsResampledModel.consistentValue = 1 := by
    unfold TwoPlyHiddenModel.consistentValue consistentVsResampledModel
    simp only [Fintype.sum_unique]
    rw [hbool]
    simp only [hsup_bool]
    norm_num
  exact ⟨hr, hc, by linarith⟩

end PublicStateMerging

/-! ## Section 3: Progressive-Widening Schedule & Balanced `argmin n` Invariants -/

section PWSchedule

/-- Exact Wave-44 PW widening target at visit count `n`: `max(1, ⌈c * (n + 1)^α⌉₊)`.
    Matches Ply 1 (`c = 1.5, α = 0.5`) and Ply `≥ 2` (`c = 1.0, α = 0.5`). -/
noncomputable def pwTarget (c α : ℝ) (n : ℕ) : ℕ :=
  max 1 ⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊

/-- Exact Wave-44 step-by-step opened chance child count `k(n)`:
    starts at `k(0) = 0`, opens 1 fresh child whenever `k(n) < pwTarget c α n`. -/
noncomputable def pwOpenCount (c α : ℝ) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      if pwOpenCount c α n < pwTarget c α n then pwOpenCount c α n + 1
      else pwOpenCount c α n

lemma pwTarget_pos (c α : ℝ) (n : ℕ) : 1 ≤ pwTarget c α n :=
  le_max_left 1 _

lemma pwTarget_mono {c α : ℝ} (hc : 0 ≤ c) (hα : 0 ≤ α) {n₁ n₂ : ℕ} (h : n₁ ≤ n₂) :
    pwTarget c α n₁ ≤ pwTarget c α n₂ := by
  unfold pwTarget
  refine max_le_max_left 1 (Nat.ceil_mono ?_)
  apply mul_le_mul_of_nonneg_left _ hc
  apply Real.rpow_le_rpow (Nat.cast_nonneg _) _ hα
  exact_mod_cast Nat.add_le_add_right h 1

lemma pwOpenCount_mono (c α : ℝ) : Monotone (pwOpenCount c α) := by
  refine monotone_nat_of_le_succ fun n => ?_
  simp only [pwOpenCount]
  split_ifs <;> omega

lemma pwOpenCount_le_pwTarget {c α : ℝ} (hc : 0 ≤ c) (hα : 0 ≤ α) (n : ℕ) :
    pwOpenCount c α n ≤ pwTarget c α n := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    have hmono : pwTarget c α n ≤ pwTarget c α (n + 1) := pwTarget_mono hc hα (by omega)
    rw [pwOpenCount]
    split_ifs <;> omega

lemma pwOpenCount_pos (c α : ℝ) {n : ℕ} (hn : 1 ≤ n) : 1 ≤ pwOpenCount c α n := by
  have h1 : 1 ≤ pwOpenCount c α 1 := by
    rw [show (1 : ℕ) = 0 + 1 from rfl, pwOpenCount, pwOpenCount]
    have ht : 0 < pwTarget c α 0 := lt_of_lt_of_le Nat.zero_lt_one (pwTarget_pos c α 0)
    simp [ht]
  exact le_trans h1 (pwOpenCount_mono c α hn)

lemma pwOpenCount_le_self (c α : ℝ) (n : ℕ) : pwOpenCount c α n ≤ n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    simp only [pwOpenCount]
    split_ifs <;> omega

lemma pwTarget_tendsto_atTop {c α : ℝ} (hc : 0 < c) (hα : 0 < α) :
    Tendsto (fun n : ℕ => (pwTarget c α n : ℝ)) atTop atTop := by
  have hrpow : Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ) ^ α) atTop atTop :=
    (tendsto_rpow_atTop hα).comp
      (tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1))
  have hmul : Tendsto (fun n : ℕ => c * ((n + 1 : ℕ) : ℝ) ^ α) atTop atTop :=
    hrpow.const_mul_atTop hc
  refine tendsto_atTop_mono (fun n => ?_) hmul
  have h1 : c * ((n + 1 : ℕ) : ℝ) ^ α ≤ (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) := Nat.le_ceil _
  have h2 : (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) ≤ (pwTarget c α n : ℝ) := by
    exact_mod_cast le_max_right 1 _
  linarith

/-- **Theorem 3A-i (Unbounded Chance Widening `k(n) → ∞`)**:
    For ANY `c > 0, α > 0`, the opened child count `pwOpenCount c α n` diverges to `+∞`. -/
theorem pwOpenCount_tendsto_atTop {c α : ℝ} (hc : 0 < c) (hα : 0 < α) :
    Tendsto (fun n : ℕ => (pwOpenCount c α n : ℝ)) atTop atTop := by
  rw [tendsto_atTop]
  intro b
  obtain ⟨M, hM⟩ := exists_nat_gt b
  have htar := (tendsto_atTop.mp (pwTarget_tendsto_atTop hc hα)) ((M : ℝ) + 1)
  obtain ⟨N, hN⟩ := eventually_atTop.mp htar
  have hstep : ∀ d : ℕ, M ≤ pwOpenCount c α (N + d) ∨ d ≤ pwOpenCount c α (N + d) := by
    intro d
    induction d with
    | zero => exact Or.inr (Nat.zero_le _)
    | succ d ih =>
      have htar_ge : M < pwTarget c α (N + d) := by
        have h := hN (N + d) (Nat.le_add_right N d)
        exact_mod_cast (by linarith : (M : ℝ) < (pwTarget c α (N + d) : ℝ))
      rw [show N + (d + 1) = (N + d) + 1 by omega]
      simp only [pwOpenCount]
      rcases ih with hgeM | hged
      · left; split_ifs <;> omega
      · by_cases hlt : pwOpenCount c α (N + d) < pwTarget c α (N + d)
        · right; simp only [hlt, ↓reduceIte]; omega
        · left; simp only [hlt, ↓reduceIte]; omega
  refine eventually_atTop.mpr ⟨N + M, fun n hn => ?_⟩
  have hbase : M ≤ pwOpenCount c α (N + M) := by
    rcases hstep M with h | h <;> exact h
  have hle : M ≤ pwOpenCount c α n := le_trans hbase (pwOpenCount_mono c α hn)
  have hcast : (M : ℝ) ≤ (pwOpenCount c α n : ℝ) := by exact_mod_cast hle
  linarith

lemma pwTarget_div_n_tendsto_zero {c α : ℝ} (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) :
    Tendsto (fun n : ℕ => (pwTarget c α n : ℝ) / (n : ℝ)) atTop (nhds 0) := by
  have hupper : Tendsto
      (fun n : ℕ => (2 : ℝ) * (n : ℝ) ^ (-1 : ℝ) + (c * (2 : ℝ) ^ α) * (n : ℝ) ^ (α - 1))
      atTop (nhds 0) := by
    have h1 : Tendsto (fun n : ℕ => (n : ℝ) ^ (-1 : ℝ)) atTop (nhds 0) :=
      (tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 1)).comp tendsto_natCast_atTop_atTop
    have h2 : Tendsto (fun n : ℕ => (n : ℝ) ^ (α - 1)) atTop (nhds 0) := by
      have heq : (fun n : ℕ => (n : ℝ) ^ (α - 1)) = (fun n : ℕ => (n : ℝ) ^ (-(1 - α))) := by
        funext n; congr 1; ring
      rw [heq]
      exact (tendsto_rpow_neg_atTop (by linarith : 0 < 1 - α)).comp tendsto_natCast_atTop_atTop
    simpa using (h1.const_mul (2 : ℝ)).add (h2.const_mul (c * (2 : ℝ) ^ α))
  refine squeeze_zero' (eventually_atTop.mpr ⟨1, fun n _ => by positivity⟩)
    (eventually_atTop.mpr ⟨1, fun n hn => ?_⟩) hupper
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
  have hceil : (pwTarget c α n : ℝ) ≤ 2 + c * ((n + 1 : ℕ) : ℝ) ^ α := by
    unfold pwTarget
    have h1 : (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) ≤ c * ((n + 1 : ℕ) : ℝ) ^ α + 1 := by
      have hlt := Nat.ceil_lt_add_one (by positivity : 0 ≤ c * ((n + 1 : ℕ) : ℝ) ^ α)
      linarith
    have hmax : ((max 1 ⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℕ) : ℝ) =
        max (1 : ℝ) (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) := by
      push_cast; rfl
    rw [hmax]
    exact max_le (by linarith [show (0 : ℝ) ≤ c * ((n + 1 : ℕ) : ℝ) ^ α by positivity]) (by linarith)
  have h2n : ((n + 1 : ℕ) : ℝ) ≤ 2 * (n : ℝ) := by
    have : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    push_cast; linarith
  have hrpow_le : ((n + 1 : ℕ) : ℝ) ^ α ≤ (2 : ℝ) ^ α * (n : ℝ) ^ α := by
    calc ((n + 1 : ℕ) : ℝ) ^ α ≤ (2 * (n : ℝ)) ^ α :=
          Real.rpow_le_rpow (Nat.cast_nonneg _) h2n hα0.le
      _ = (2 : ℝ) ^ α * (n : ℝ) ^ α := Real.mul_rpow (by norm_num) hn_pos.le
  have hnum : (pwTarget c α n : ℝ) ≤ 2 + (c * (2 : ℝ) ^ α) * (n : ℝ) ^ α := by
    have := mul_le_mul_of_nonneg_left hrpow_le hc.le
    linarith
  calc (pwTarget c α n : ℝ) / (n : ℝ)
      ≤ (2 + (c * (2 : ℝ) ^ α) * (n : ℝ) ^ α) / (n : ℝ) := div_le_div_of_nonneg_right hnum hn_pos.le
    _ = 2 * ((n : ℝ) ^ (-1 : ℝ)) + (c * (2 : ℝ) ^ α) * ((n : ℝ) ^ α * (n : ℝ) ^ (-1 : ℝ)) := by
          rw [Real.rpow_neg_one]; field_simp [hn_pos.ne']
    _ = 2 * (n : ℝ) ^ (-1 : ℝ) + (c * (2 : ℝ) ^ α) * (n : ℝ) ^ (α - 1) := by
          rw [← Real.rpow_add hn_pos]; ring_nf

/-- **Theorem 3A-ii (Sublinear Widening `k(n) / n → 0`)**:
    For ANY `c > 0` and `0 < α < 1`, the ratio `k(n) / n → 0` (so average per-child visits
    `n / k(n) → ∞`). -/
theorem pwOpenCount_div_n_tendsto_zero {c α : ℝ} (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) :
    Tendsto (fun n : ℕ => (pwOpenCount c α n : ℝ) / (n : ℝ)) atTop (nhds 0) := by
  refine squeeze_zero (fun n => by positivity) (fun n => ?_)
    (pwTarget_div_n_tendsto_zero hc hα0 hα1)
  exact div_le_div_of_nonneg_right (by exact_mod_cast pwOpenCount_le_pwTarget hc.le hα0.le n)
    (Nat.cast_nonneg n)

/-- Eventually `pwTarget c α (n + 1) ≤ pwTarget c α n + 1` (since `d/dx (c x^α) = c α x^{α-1} → 0`). -/
lemma pwTarget_step_le_one_eventually {c α : ℝ} (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, pwTarget c α (n + 1) ≤ pwTarget c α n + 1 := by
  have hderiv_zero : Tendsto (fun n : ℕ => c * α * ((n + 1 : ℕ) : ℝ) ^ (α - 1)) atTop (nhds 0) := by
    have heq : (fun n : ℕ => ((n + 1 : ℕ) : ℝ) ^ (α - 1)) =
        (fun n : ℕ => ((n + 1 : ℕ) : ℝ) ^ (-(1 - α))) := by
      funext n; congr 1; ring
    have h1 : Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ) ^ (α - 1)) atTop (nhds 0) := by
      rw [heq]
      exact (tendsto_rpow_neg_atTop (by linarith : 0 < 1 - α)).comp
        (tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1))
    simpa using h1.const_mul (c * α)
  obtain ⟨N₀, hN₀⟩ := eventually_atTop.mp (hderiv_zero.eventually (gt_mem_nhds zero_lt_one))
  refine ⟨N₀, fun n hn => ?_⟩
  have ha : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hab : ((n + 1 : ℕ) : ℝ) < ((n + 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : n + 1 < n + 2)
  have hcont : ContinuousOn (fun x : ℝ => x ^ α) (Set.Icc ((n + 1 : ℕ) : ℝ) ((n + 2 : ℕ) : ℝ)) := by
    intro x hx
    exact (Real.continuousAt_rpow_const x α (Or.inl (by linarith [hx.1]))).continuousWithinAt
  have hdiff : ∀ x ∈ Set.Ioo ((n + 1 : ℕ) : ℝ) ((n + 2 : ℕ) : ℝ),
      HasDerivAt (fun t : ℝ => t ^ α) (α * x ^ (α - 1)) x := fun x hx =>
    Real.hasDerivAt_rpow_const (Or.inl (by linarith [hx.1]))
  obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => t ^ α)
    (fun t : ℝ => α * t ^ (α - 1)) hab hcont hdiff
  have hdiff_eq : ((n + 2 : ℕ) : ℝ) ^ α - ((n + 1 : ℕ) : ℝ) ^ α = α * ξ ^ (α - 1) := by
    have hden : ((n + 2 : ℕ) : ℝ) - ((n + 1 : ℕ) : ℝ) = 1 := by push_cast; ring
    rw [hden, div_one] at hslope
    exact hslope.symm
  have hξ_le : ξ ^ (α - 1) ≤ ((n + 1 : ℕ) : ℝ) ^ (α - 1) :=
    Real.rpow_le_rpow_of_nonpos ha hξ.1.le (by linarith)
  have hinc_lt : c * ((n + 2 : ℕ) : ℝ) ^ α - c * ((n + 1 : ℕ) : ℝ) ^ α < 1 := by
    have h1 : c * ((n + 2 : ℕ) : ℝ) ^ α - c * ((n + 1 : ℕ) : ℝ) ^ α =
        c * α * ξ ^ (α - 1) := by linarith [congrArg (c * ·) hdiff_eq]
    have h2 : c * α * ξ ^ (α - 1) ≤ c * α * ((n + 1 : ℕ) : ℝ) ^ (α - 1) :=
      mul_le_mul_of_nonneg_left hξ_le (by positivity)
    linarith [hN₀ n hn]
  have hceil_le : ⌈c * ((n + 2 : ℕ) : ℝ) ^ α⌉₊ ≤ ⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ + 1 := by
    rw [Nat.ceil_le]
    have hle := Nat.le_ceil (c * ((n + 1 : ℕ) : ℝ) ^ α)
    have hcast : ((⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ + 1 : ℕ) : ℝ) =
        (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) + 1 := by simp
    rw [hcast]
    linarith
  unfold pwTarget
  have hmax : max 1 ⌈c * ((n + 1 + 1 : ℕ) : ℝ) ^ α⌉₊ ≤
      max 1 ⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ + 1 := by
    have : n + 1 + 1 = n + 2 := by omega
    rw [this]
    exact max_le (by omega) (le_trans hceil_le (Nat.add_le_add_right (le_max_right 1 _) 1))
  exact hmax

/-- Eventually `pwOpenCount c α n` catches up and stays within `1` of `pwTarget c α n`, hence
    grows at least as `(c / 2) * n^α` for all sufficiently large `n`. -/
lemma pwOpenCount_eventually_lower_rpow {c α : ℝ} (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) :
    ∃ N₂ : ℕ, 1 ≤ N₂ ∧ ∀ n ≥ N₂, (c / 2) * (n : ℝ) ^ α ≤ (pwOpenCount c α n : ℝ) := by
  obtain ⟨N₀, hstep⟩ := pwTarget_step_le_one_eventually hc hα0 hα1
  -- First show `∃ N₁ ≥ N₀, pwTarget c α N₁ - 1 ≤ pwOpenCount c α N₁`.
  have hcatch : ∃ N₁ ≥ N₀, pwTarget c α N₁ - 1 ≤ pwOpenCount c α N₁ := by
    by_contra hnone
    push Not at hnone
    have hstrict : ∀ n ≥ N₀, pwOpenCount c α n < pwTarget c α n := fun n hn => by
      have := hnone n hn; omega
    have hlin : ∀ d : ℕ, pwOpenCount c α (N₀ + d) = pwOpenCount c α N₀ + d := by
      intro d
      induction d with
      | zero => simp
      | succ d ih =>
        rw [show N₀ + (d + 1) = (N₀ + d) + 1 by omega]
        change (if pwOpenCount c α (N₀ + d) < pwTarget c α (N₀ + d) then
            pwOpenCount c α (N₀ + d) + 1 else pwOpenCount c α (N₀ + d)) = pwOpenCount c α N₀ + (d + 1)
        have hs := hstrict (N₀ + d) (Nat.le_add_right N₀ d)
        split_ifs
        omega
    have hzero := pwOpenCount_div_n_tendsto_zero hc hα0 hα1
    obtain ⟨M, hM⟩ := eventually_atTop.mp (hzero.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2)))
    let d := max M (N₀ + 1)
    have hgeM : M ≤ N₀ + d := by omega
    have hlt := hM (N₀ + d) hgeM
    have hpos : (0 : ℝ) < ((N₀ + d : ℕ) : ℝ) := by positivity
    have hle1 : (d : ℝ) ≤ (pwOpenCount c α (N₀ + d) : ℝ) := by
      rw [hlin d]; exact_mod_cast (by omega : d ≤ pwOpenCount c α N₀ + d)
    have hge_half : (1 / 2 : ℝ) ≤ (d : ℝ) / ((N₀ + d : ℕ) : ℝ) := by
      rw [le_div_iff₀ hpos]
      have hd : (N₀ : ℝ) ≤ (d : ℝ) := by exact_mod_cast (by omega : N₀ ≤ d)
      push_cast; linarith
    have hle2 : (d : ℝ) / ((N₀ + d : ℕ) : ℝ) ≤ (pwOpenCount c α (N₀ + d) : ℝ) / ((N₀ + d : ℕ) : ℝ) :=
      div_le_div_of_nonneg_right hle1 hpos.le
    linarith
  obtain ⟨N₁, hN₁_ge, hN₁⟩ := hcatch
  have hclose : ∀ n ≥ N₁, pwTarget c α n - 1 ≤ pwOpenCount c α n := by
    intro n hn
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hn
    induction d with
    | zero => simpa using hN₁
    | succ d ih =>
      have ih' := ih (Nat.le_add_right N₁ d)
      have hs := hstep (N₁ + d) (by omega)
      have hle := pwOpenCount_le_pwTarget hc.le hα0.le (N₁ + d)
      rw [show N₁ + (d + 1) = (N₁ + d) + 1 by omega]
      simp only [pwOpenCount]
      split_ifs <;> omega
  -- Now choose `N₂ ≥ max 1 N₁` so `(c / 2) * n^α ≥ 1`, hence `c * n^α - 1 ≥ (c / 2) * n^α`.
  have hrpow : Tendsto (fun n : ℕ => (c / 2) * (n : ℝ) ^ α) atTop atTop :=
    ((tendsto_rpow_atTop hα0).comp tendsto_natCast_atTop_atTop).const_mul_atTop (by linarith)
  obtain ⟨N₃, hN₃⟩ := eventually_atTop.mp (tendsto_atTop.mp hrpow 1)
  refine ⟨max 1 (max N₁ N₃), le_max_left _ _, fun n hn => ?_⟩
  have hn1 : N₁ ≤ n := le_trans (le_max_left _ _) (le_trans (le_max_right _ _) hn)
  have hn3 : N₃ ≤ n := le_trans (le_max_right _ _) (le_trans (le_max_right _ _) hn)
  have hcl := hclose n hn1
  have htar : c * (n : ℝ) ^ α ≤ (pwTarget c α n : ℝ) := by
    have h1 : c * (n : ℝ) ^ α ≤ c * ((n + 1 : ℕ) : ℝ) ^ α := by
      apply mul_le_mul_of_nonneg_left _ hc.le
      exact Real.rpow_le_rpow (Nat.cast_nonneg _) (by exact_mod_cast Nat.le_succ n) hα0.le
    have h2 : c * ((n + 1 : ℕ) : ℝ) ^ α ≤ (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) := Nat.le_ceil _
    have h3 : (⌈c * ((n + 1 : ℕ) : ℝ) ^ α⌉₊ : ℝ) ≤ (pwTarget c α n : ℝ) := by
      exact_mod_cast le_max_right 1 _
    linarith
  have hsub : (pwTarget c α n : ℝ) - 1 ≤ (pwOpenCount c α n : ℝ) := by
    have hpos : 1 ≤ pwTarget c α n := pwTarget_pos c α n
    have hcast : ((pwTarget c α n - 1 : ℕ) : ℝ) ≤ (pwOpenCount c α n : ℝ) := by exact_mod_cast hcl
    rw [Nat.cast_sub hpos, Nat.cast_one] at hcast
    exact hcast
  linarith [hN₃ n hn3]

/-! ### 3B. Balanced `argmin n` Chance-Node Visit Allocation -/

/-- Exact visit-count trace of a Wave-44 PW Chance Node using balanced `argmin n` selection
    (NOT UCB: weights depend ONLY on `(n, c, α)` and tie-breaking, independent of Nature's payoffs!). -/
structure BalancedPWTrace (c α : ℝ) where
  visits : ℕ → ℕ → ℕ
  visits_zero : ∀ j, visits 0 j = 0
  visits_support : ∀ n j, pwOpenCount c α n ≤ j → visits n j = 0
  visits_step_widen : ∀ n, pwOpenCount c α n < pwTarget c α n →
    ∀ j, visits (n + 1) j = if j = pwOpenCount c α n then 1 else visits n j
  visits_step_argmin : ∀ n, ¬ (pwOpenCount c α n < pwTarget c α n) →
    ∃ j_sel < pwOpenCount c α n,
      (∀ i < pwOpenCount c α n, visits n j_sel ≤ visits n i) ∧
      (∀ j, visits (n + 1) j = if j = j_sel then visits n j + 1 else visits n j)

namespace BalancedPWTrace

variable {c α : ℝ} (tr : BalancedPWTrace c α)

/-- Exact visit conservation: `∑_{j < k(n)} visits n j = n`. -/
theorem sum_visits_eq (n : ℕ) :
    ∑ j ∈ Finset.range (pwOpenCount c α n), tr.visits n j = n := by
  induction n with
  | zero => simp [pwOpenCount]
  | succ n ih =>
    by_cases hlt : pwOpenCount c α n < pwTarget c α n
    · have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n + 1 := by
        simp [pwOpenCount, hlt]
      rw [hk, Finset.sum_range_succ, tr.visits_step_widen n hlt (pwOpenCount c α n)]
      simp only [↓reduceIte]
      have hcongr : ∑ j ∈ Finset.range (pwOpenCount c α n), tr.visits (n + 1) j =
          ∑ j ∈ Finset.range (pwOpenCount c α n), tr.visits n j := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hne : j ≠ pwOpenCount c α n := (Finset.mem_range.mp hj).ne
        simp [tr.visits_step_widen n hlt j, hne]
      rw [hcongr, ih]
    · have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n := by
        simp [pwOpenCount, hlt]
      obtain ⟨j_sel, hj_lt, _, hupd⟩ := tr.visits_step_argmin n hlt
      rw [hk]
      have hsum : ∑ j ∈ Finset.range (pwOpenCount c α n), tr.visits (n + 1) j =
          (∑ j ∈ Finset.range (pwOpenCount c α n), tr.visits n j) + 1 := by
        have hmem : j_sel ∈ Finset.range (pwOpenCount c α n) := Finset.mem_range.mpr hj_lt
        rw [← Finset.add_sum_erase _ _ hmem, ← Finset.add_sum_erase _ (tr.visits n) hmem]
        have hrest : ∑ j ∈ (Finset.range (pwOpenCount c α n)).erase j_sel, tr.visits (n + 1) j =
            ∑ j ∈ (Finset.range (pwOpenCount c α n)).erase j_sel, tr.visits n j := by
          refine Finset.sum_congr rfl fun j hj => ?_
          simp [hupd j, (Finset.mem_erase.mp hj).1]
        rw [hrest, hupd j_sel]
        simp only [↓reduceIte]
        omega
      rw [hsum, ih]

/-- Every opened child `j < k(n)` has at least `1` visit. -/
theorem visits_pos_of_lt (n : ℕ) : ∀ j < pwOpenCount c α n, 1 ≤ tr.visits n j := by
  induction n with
  | zero => intro j hj; simp [pwOpenCount] at hj
  | succ n ih =>
    intro j hj
    by_cases hlt : pwOpenCount c α n < pwTarget c α n
    · have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n + 1 := by simp [pwOpenCount, hlt]
      rw [tr.visits_step_widen n hlt j]
      split_ifs with heq
      · exact le_rfl
      · exact ih j (by omega)
    · have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n := by simp [pwOpenCount, hlt]
      obtain ⟨j_sel, _, _, hupd⟩ := tr.visits_step_argmin n hlt
      rw [hupd j]
      split_ifs <;> have := ih j (by omega) <;> omega

/-- Maximum visit count across all currently opened children at step `n`. -/
noncomputable def maxVis (n : ℕ) : ℕ :=
  (Finset.range (pwOpenCount c α n)).sup (tr.visits n)

lemma visits_le_maxVis (n j : ℕ) (hj : j < pwOpenCount c α n) :
    tr.visits n j ≤ tr.maxVis n :=
  Finset.le_sup (f := tr.visits n) (Finset.mem_range.mpr hj)

lemma maxVis_ge_one {n : ℕ} (hn : 1 ≤ n) : 1 ≤ tr.maxVis n := by
  have hk : 0 < pwOpenCount c α n := lt_of_lt_of_le Nat.zero_lt_one (pwOpenCount_pos c α hn)
  exact le_trans (tr.visits_pos_of_lt n 0 hk) (tr.visits_le_maxVis n 0 hk)

lemma maxVis_one : tr.maxVis 1 = 1 := by
  have hlt : pwOpenCount c α 0 < pwTarget c α 0 :=
    lt_of_lt_of_le Nat.zero_lt_one (pwTarget_pos c α 0)
  have hk : pwOpenCount c α 1 = 1 := by
    change (if pwOpenCount c α 0 < pwTarget c α 0 then
        pwOpenCount c α 0 + 1 else pwOpenCount c α 0) = 1
    have h0 : pwOpenCount c α 0 = 0 := rfl
    split_ifs
    omega
  unfold maxVis
  rw [hk, Finset.range_one, Finset.sup_singleton]
  have h := tr.visits_step_widen 0 hlt 0
  simpa [pwOpenCount] using h

/-- **Key Catch-Up Lemma**: At every step `n ≥ 1`, `maxVis (n + 1)` either equals `maxVis n`
    OR increments by `1` ONLY when EVERY currently opened child had reached `maxVis n`
    (so `pwOpenCount c α n * maxVis n = n`)! -/
lemma maxVis_step {n : ℕ} (hn : 1 ≤ n) :
    tr.maxVis (n + 1) = tr.maxVis n ∨
      (tr.maxVis (n + 1) = tr.maxVis n + 1 ∧ pwOpenCount c α n * tr.maxVis n = n) := by
  by_cases hlt : pwOpenCount c α n < pwTarget c α n
  · left
    have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n + 1 := by simp [pwOpenCount, hlt]
    apply le_antisymm
    · change (Finset.range (pwOpenCount c α (n + 1))).sup (tr.visits (n + 1)) ≤ tr.maxVis n
      rw [hk]
      refine Finset.sup_le fun j hj => ?_
      rw [tr.visits_step_widen n hlt j]
      split_ifs with heq
      · exact tr.maxVis_ge_one hn
      · exact tr.visits_le_maxVis n j (by have := Finset.mem_range.mp hj; omega)
    · change (Finset.range (pwOpenCount c α n)).sup (tr.visits n) ≤ tr.maxVis (n + 1)
      refine Finset.sup_le fun j hj => ?_
      have hj' : j < pwOpenCount c α n := Finset.mem_range.mp hj
      have hne : j ≠ pwOpenCount c α n := hj'.ne
      have heq : tr.visits (n + 1) j = tr.visits n j := by
        simp [tr.visits_step_widen n hlt j, hne]
      rw [← heq]
      exact tr.visits_le_maxVis (n + 1) j (by omega)
  · have hk : pwOpenCount c α (n + 1) = pwOpenCount c α n := by simp [pwOpenCount, hlt]
    obtain ⟨j_sel, hj_lt, hmin, hupd⟩ := tr.visits_step_argmin n hlt
    by_cases hless : tr.visits n j_sel < tr.maxVis n
    · left
      apply le_antisymm
      · change (Finset.range (pwOpenCount c α (n + 1))).sup (tr.visits (n + 1)) ≤ tr.maxVis n
        rw [hk]
        refine Finset.sup_le fun j hj => ?_
        rw [hupd j]
        split_ifs with heq
        · subst heq; omega
        · exact tr.visits_le_maxVis n j (Finset.mem_range.mp hj)
      · change (Finset.range (pwOpenCount c α n)).sup (tr.visits n) ≤ tr.maxVis (n + 1)
        refine Finset.sup_le fun j hj => ?_
        have hle : tr.visits n j ≤ tr.visits (n + 1) j := by
          rw [hupd j]; split_ifs <;> omega
        exact le_trans hle (tr.visits_le_maxVis (n + 1) j (by have := Finset.mem_range.mp hj; omega))
    · right
      have hall : ∀ i < pwOpenCount c α n, tr.visits n i = tr.maxVis n := fun i hi => by
        have h1 := hmin i hi
        have h2 := tr.visits_le_maxVis n i hi
        omega
      have hmul : pwOpenCount c α n * tr.maxVis n = n := by
        calc pwOpenCount c α n * tr.maxVis n
            = ∑ _i ∈ Finset.range (pwOpenCount c α n), tr.maxVis n := by
              rw [Finset.sum_const, Finset.card_range, smul_eq_mul]
          _ = ∑ i ∈ Finset.range (pwOpenCount c α n), tr.visits n i :=
              Finset.sum_congr rfl fun i hi => (hall i (Finset.mem_range.mp hi)).symm
          _ = n := tr.sum_visits_eq n
      refine ⟨?_, hmul⟩
      apply le_antisymm
      · change (Finset.range (pwOpenCount c α (n + 1))).sup (tr.visits (n + 1)) ≤ tr.maxVis n + 1
        rw [hk]
        refine Finset.sup_le fun j hj => ?_
        rw [hupd j]
        split_ifs
        · have := tr.visits_le_maxVis n j (Finset.mem_range.mp hj); omega
        · have := tr.visits_le_maxVis n j (Finset.mem_range.mp hj); omega
      · have hsel_eq : tr.visits (n + 1) j_sel = tr.maxVis n + 1 := by
          rw [hupd j_sel]
          simp only [↓reduceIte, hall j_sel hj_lt]
        rw [← hsel_eq]
        exact tr.visits_le_maxVis (n + 1) j_sel (by omega)

/-- For every `n ≥ 1`, either `maxVis n ≤ 1` or there is a prior catch-up time `1 ≤ t < n`
    where `maxVis n = maxVis t + 1` and `pwOpenCount c α t * maxVis t = t`. -/
lemma maxVis_inc_witness :
    ∀ n ≥ 1, tr.maxVis n ≤ 1 ∨
      ∃ t, 1 ≤ t ∧ t < n ∧ tr.maxVis n = tr.maxVis t + 1 ∧ pwOpenCount c α t * tr.maxVis t = t := by
  intro n hn
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hn
  induction d with
  | zero =>
    left; simp [tr.maxVis_one]
  | succ d ih =>
    have ih' := ih (Nat.le_add_right 1 d)
    have hst := tr.maxVis_step (n := 1 + d) (Nat.le_add_right 1 d)
    rw [show 1 + (d + 1) = (1 + d) + 1 by omega]
    rcases hst with heq | ⟨hinc, hmul⟩
    · rw [heq]
      rcases ih' with hle | ⟨t, ht1, htn, hmt, hmt_mul⟩
      · exact Or.inl hle
      · exact Or.inr ⟨t, ht1, by omega, hmt, hmt_mul⟩
    · exact Or.inr ⟨1 + d, Nat.le_add_right 1 d, by omega, hinc, hmul⟩

/-- **Theorem 3B-i (`O(n^{-α}) = O(1 / k(n))` Max Visit-Weight Decay)**:
    For ANY `c > 0` and `0 < α < 1`, there exists an explicit constant `C > 0` such that
    for ALL `n ≥ 1`, the maximum child visit fraction satisfies
    `(maxVis n : ℝ) / n ≤ C * n^(-α)`. -/
theorem maxVis_div_n_le_rpow {c α : ℝ} (tr : BalancedPWTrace c α)
    (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) :
    ∃ C : ℝ, 0 < C ∧ ∀ n ≥ 1, (tr.maxVis n : ℝ) / (n : ℝ) ≤ C * (n : ℝ) ^ (-α) := by
  obtain ⟨N₂, hN₂_pos, hN₂⟩ := pwOpenCount_eventually_lower_rpow hc hα0 hα1
  let C : ℝ := max (N₂ : ℝ) (2 / c + 1)
  have hC_pos : 0 < C := lt_of_lt_of_le (by exact_mod_cast hN₂_pos : (0 : ℝ) < (N₂ : ℝ)) (le_max_left _ _)
  refine ⟨C, hC_pos, fun n hn => ?_⟩
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
  have hn_ge1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hpow_le : (n : ℝ) ^ (-1 : ℝ) ≤ (n : ℝ) ^ (-α) :=
    Real.rpow_le_rpow_of_exponent_le hn_ge1 (by linarith)
  have hinv_le : (1 : ℝ) / (n : ℝ) ≤ (n : ℝ) ^ (-α) := by
    rw [one_div, ← Real.rpow_neg_one]; exact hpow_le
  rcases tr.maxVis_inc_witness n hn with hle1 | ⟨t, ht1, htn, hmt, hmul⟩
  · calc (tr.maxVis n : ℝ) / (n : ℝ)
        ≤ 1 / (n : ℝ) := div_le_div_of_nonneg_right (by exact_mod_cast hle1) hn_pos.le
      _ ≤ (n : ℝ) ^ (-α) := hinv_le
      _ ≤ C * (n : ℝ) ^ (-α) := by
          have hC1 : (1 : ℝ) ≤ C := le_trans (by exact_mod_cast hN₂_pos) (le_max_left _ _)
          exact le_mul_of_one_le_left (Real.rpow_nonneg hn_pos.le _) hC1
  · by_cases ht : t < N₂
    · have hk1 : 1 ≤ pwOpenCount c α t := pwOpenCount_pos c α ht1
      have hmv_le : tr.maxVis t ≤ t := by nlinarith
      have hmv_n : tr.maxVis n ≤ N₂ := by omega
      calc (tr.maxVis n : ℝ) / (n : ℝ)
          ≤ (N₂ : ℝ) / (n : ℝ) := div_le_div_of_nonneg_right (by exact_mod_cast hmv_n) hn_pos.le
        _ = (N₂ : ℝ) * (1 / (n : ℝ)) := by ring
        _ ≤ (N₂ : ℝ) * (n : ℝ) ^ (-α) := mul_le_mul_of_nonneg_left hinv_le (Nat.cast_nonneg _)
        _ ≤ C * (n : ℝ) ^ (-α) :=
            mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg hn_pos.le _)
    · have ht_ge : N₂ ≤ t := by omega
      have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr (by omega)
      have hlow := hN₂ t ht_ge
      have hmul_r : (pwOpenCount c α t : ℝ) * (tr.maxVis t : ℝ) = (t : ℝ) := by
        exact_mod_cast hmul
      have hprod : (c / 2) * (t : ℝ) ^ α * (tr.maxVis t : ℝ) ≤ (t : ℝ) := by
        calc (c / 2) * (t : ℝ) ^ α * (tr.maxVis t : ℝ)
            ≤ (pwOpenCount c α t : ℝ) * (tr.maxVis t : ℝ) :=
              mul_le_mul_of_nonneg_right hlow (Nat.cast_nonneg _)
          _ = (t : ℝ) := hmul_r
      have hden_pos : 0 < (c / 2) * (t : ℝ) ^ α := by positivity
      have hmv_t : (tr.maxVis t : ℝ) ≤ (2 / c) * (t : ℝ) ^ (1 - α) := by
        have h1 : (tr.maxVis t : ℝ) ≤ (t : ℝ) / ((c / 2) * (t : ℝ) ^ α) :=
          (le_div_iff₀' hden_pos).mpr hprod
        have hrhs : (t : ℝ) / ((c / 2) * (t : ℝ) ^ α) = (2 / c) * (t : ℝ) ^ (1 - α) := by
          rw [Real.rpow_sub ht_pos, Real.rpow_one]
          field_simp [hc.ne', (Real.rpow_pos_of_pos ht_pos α).ne']
        linarith
      have ht_le_n : (t : ℝ) ^ (1 - α) ≤ (n : ℝ) ^ (1 - α) :=
        Real.rpow_le_rpow ht_pos.le (by exact_mod_cast htn.le) (by linarith)
      have h1_le_n : (1 : ℝ) ≤ (n : ℝ) ^ (1 - α) :=
        Real.one_le_rpow hn_ge1 (by linarith)
      have hmv_n : (tr.maxVis n : ℝ) ≤ (2 / c + 1) * (n : ℝ) ^ (1 - α) := by
        have hcast : (tr.maxVis n : ℝ) = (tr.maxVis t : ℝ) + 1 := by exact_mod_cast hmt
        have h2c : 0 ≤ 2 / c := by positivity
        nlinarith
      calc (tr.maxVis n : ℝ) / (n : ℝ)
          ≤ ((2 / c + 1) * (n : ℝ) ^ (1 - α)) / (n : ℝ) := div_le_div_of_nonneg_right hmv_n hn_pos.le
        _ = (2 / c + 1) * (n : ℝ) ^ (-α) := by
            rw [Real.rpow_sub hn_pos, Real.rpow_one, Real.rpow_neg hn_pos.le]
            field_simp [hn_pos.ne']
        _ ≤ C * (n : ℝ) ^ (-α) :=
            mul_le_mul_of_nonneg_right (le_max_right _ _) (Real.rpow_nonneg hn_pos.le _)

/-- Normalized empirical visit weight `w(n, j) = visits(n, j) / n` used in backup `Q(C) = W / N`. -/
noncomputable def weight (n j : ℕ) : ℝ :=
  (tr.visits n j : ℝ) / (n : ℝ)

lemma weight_nonneg (n j : ℕ) : 0 ≤ tr.weight n j := by
  unfold weight; positivity

lemma sum_weight_eq_one {n : ℕ} (hn : 1 ≤ n) :
    ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j = 1 := by
  unfold weight
  rw [← Finset.sum_div]
  have hsum : ∑ j ∈ Finset.range (pwOpenCount c α n), (tr.visits n j : ℝ) = (n : ℝ) := by
    exact_mod_cast tr.sum_visits_eq n
  rw [hsum]
  exact div_self (Nat.cast_ne_zero.mpr (by omega))

lemma weight_le_maxVis_div_n (n j : ℕ) (hj : j < pwOpenCount c α n) :
    tr.weight n j ≤ (tr.maxVis n : ℝ) / (n : ℝ) :=
  div_le_div_of_nonneg_right (by exact_mod_cast tr.visits_le_maxVis n j hj) (Nat.cast_nonneg n)

/-- **Theorem 3B-ii (`∑ w_j² ≤ maxVis(n) / n`)**:
    Sum of squared empirical weights is bounded by the maximum single-child weight `maxVis(n)/n`. -/
theorem sum_sq_weight_le {n : ℕ} (hn : 1 ≤ n) :
    ∑ j ∈ Finset.range (pwOpenCount c α n), (tr.weight n j) ^ 2 ≤ (tr.maxVis n : ℝ) / (n : ℝ) := by
  calc
    ∑ j ∈ Finset.range (pwOpenCount c α n), (tr.weight n j) ^ 2
        ≤ ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j * ((tr.maxVis n : ℝ) / (n : ℝ)) := by
          refine Finset.sum_le_sum fun j hj => ?_
          rw [sq]
          exact mul_le_mul_of_nonneg_left
            (tr.weight_le_maxVis_div_n n j (Finset.mem_range.mp hj))
            (tr.weight_nonneg n j)
    _ = (∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j) * ((tr.maxVis n : ℝ) / (n : ℝ)) :=
          (Finset.sum_mul _ _ _).symm
    _ = (tr.maxVis n : ℝ) / (n : ℝ) := by rw [tr.sum_weight_eq_one hn, one_mul]

/-- **Theorem 3B-iii (Under-Visited Child Weight Bound)**:
    For ANY visit threshold `R : ℕ`, the total visit weight on ALL opened children with `< R` visits
    is at most `k(n) * R / n`, which converges to `0` as `n → ∞`! -/
theorem undervisited_weight_le (n R : ℕ) :
    ∑ j ∈ (Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R), tr.weight n j ≤
      (pwOpenCount c α n : ℝ) * (R : ℝ) / (n : ℝ) := by
  calc
    ∑ j ∈ (Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R), tr.weight n j
        ≤ ∑ _j ∈ (Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R),
            (R : ℝ) / (n : ℝ) := by
          refine Finset.sum_le_sum fun j hj => ?_
          have hlt : tr.visits n j < R := (Finset.mem_filter.mp hj).2
          exact div_le_div_of_nonneg_right (by exact_mod_cast hlt.le) (Nat.cast_nonneg n)
    _ = (((Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R)).card : ℝ) *
          ((R : ℝ) / (n : ℝ)) := by
          rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (pwOpenCount c α n : ℝ) * ((R : ℝ) / (n : ℝ)) := by
          apply mul_le_mul_of_nonneg_right _ (by positivity)
          have hcard : ((Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R)).card ≤
              pwOpenCount c α n := by
            calc _ ≤ (Finset.range (pwOpenCount c α n)).card := Finset.card_filter_le _ _
              _ = pwOpenCount c α n := Finset.card_range _
          exact_mod_cast hcard
    _ = (pwOpenCount c α n : ℝ) * (R : ℝ) / (n : ℝ) := by ring

theorem undervisited_weight_tendsto_zero {c α : ℝ} (tr : BalancedPWTrace c α)
    (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1) (R : ℕ) :
    Tendsto
      (fun n : ℕ => ∑ j ∈ (Finset.range (pwOpenCount c α n)).filter (fun j => tr.visits n j < R),
        tr.weight n j)
      atTop (nhds 0) := by
  have hup : Tendsto (fun n : ℕ => (pwOpenCount c α n : ℝ) * (R : ℝ) / (n : ℝ)) atTop (nhds 0) := by
    have heq : (fun n : ℕ => (pwOpenCount c α n : ℝ) * (R : ℝ) / (n : ℝ)) =
        (fun n : ℕ => (R : ℝ) * ((pwOpenCount c α n : ℝ) / (n : ℝ))) := by
      funext n; ring
    rw [heq]
    simpa using (pwOpenCount_div_n_tendsto_zero hc hα0 hα1).const_mul (R : ℝ)
  refine squeeze_zero (fun n => Finset.sum_nonneg fun j _ => tr.weight_nonneg n j)
    (fun n => tr.undervisited_weight_le n R) hup

end BalancedPWTrace

end PWSchedule

/-! ## Section 4: Expectimax Consistency, `O(1/k(n))` Variance Decay, Almost-Sure Convergence & Fixed-`K=4` Separation -/

section PWConvergence

/-- Scaling lemma for sub-Gaussian MGF: multiplying `Z` by constant `w` scales the sub-Gaussian
    variance proxy by `w²`. -/
lemma hasSubgaussianMGF_const_mul {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {Z : Ω → ℝ} {s : ℝ≥0} (hZ : HasSubgaussianMGF Z s μ) (w : ℝ) :
    HasSubgaussianMGF (fun ω => w * Z ω) (⟨w ^ 2, sq_nonneg w⟩ * s) μ where
  integrable_exp_mul t := by
    have heq : (fun ω => Real.exp (t * (w * Z ω))) = (fun ω => Real.exp ((t * w) * Z ω)) := by
      funext ω; ring_nf
    rw [heq]
    exact hZ.integrable_exp_mul (t * w)
  mgf_le t := by
    have hmgf : mgf (fun ω => w * Z ω) μ t = mgf Z μ (t * w) := by
      unfold mgf
      congr 1; funext ω; ring_nf
    rw [hmgf]
    calc mgf Z μ (t * w)
        ≤ Real.exp (s * (t * w) ^ 2 / 2) := hZ.mgf_le (t * w)
      _ = Real.exp ((↑(⟨w ^ 2, sq_nonneg w⟩ * s) : ℝ) * t ^ 2 / 2) := by
          change Real.exp ((s : ℝ) * (t * w) ^ 2 / 2) = Real.exp ((w ^ 2 * (s : ℝ)) * t ^ 2 / 2)
          ring_nf

/-- Exponential stretch-decay summability: for ANY `κ > 0` and `α > 0`,
    `∑_n exp(-κ * n^α) < ∞`. -/
lemma summable_exp_neg_rpow {κ α : ℝ} (hκ : 0 < κ) (hα : 0 < α) :
    Summable (fun n : ℕ => Real.exp (-κ * (n : ℝ) ^ α)) := by
  rw [← summable_nat_add_iff 1]
  let p : ℕ := ⌈2 / α⌉₊
  have hp_ge : (2 : ℝ) ≤ (p : ℝ) * α := by
    have h1 : 2 / α ≤ (p : ℝ) := Nat.le_ceil _
    exact (div_le_iff₀ hα).mp h1
  let M : ℝ := (Nat.factorial p : ℝ) / κ ^ p
  have hsum_inv : Summable (fun k : ℕ => M * (((k + 1 : ℕ) : ℝ) ^ (2 : ℝ))⁻¹) :=
    ((summable_nat_add_iff 1).mpr
      (Real.summable_nat_rpow_inv.mpr (by norm_num : (1 : ℝ) < 2))).mul_left M
  refine Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le) ?_ hsum_inv
  intro k
  have hk_pos : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := by positivity
  have hk_ge1 : (1 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos k
  set x : ℝ := κ * ((k + 1 : ℕ) : ℝ) ^ α
  have hx_pos : 0 < x := by positivity
  have hpow_le : x ^ p / (Nat.factorial p : ℝ) ≤ Real.exp x :=
    Real.pow_div_factorial_le_exp x hx_pos.le p
  have hfact_pos : (0 : ℝ) < (Nat.factorial p : ℝ) := Nat.cast_pos.mpr (Nat.factorial_pos p)
  have hexp_inv : Real.exp (-x) ≤ (Nat.factorial p : ℝ) / x ^ p := by
    rw [Real.exp_neg, le_div_iff₀ (pow_pos hx_pos p)]
    have h1 : x ^ p ≤ Real.exp x * (Nat.factorial p : ℝ) := by
      have := (div_le_iff₀ hfact_pos).mp hpow_le
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (inv_nonneg.mpr (Real.exp_pos x).le)
    have hcancel : (Real.exp x)⁻¹ * (Real.exp x * (Nat.factorial p : ℝ)) = (Nat.factorial p : ℝ) := by
      field_simp [(Real.exp_pos x).ne']
    linarith
  have hxp_eq : x ^ p = κ ^ p * ((k + 1 : ℕ) : ℝ) ^ ((p : ℝ) * α) := by
    simp only [x, mul_pow]
    congr 1
    rw [← Real.rpow_natCast (((k + 1 : ℕ) : ℝ) ^ α) p, ← Real.rpow_mul hk_pos.le, mul_comm]
  have hrpow_ge : ((k + 1 : ℕ) : ℝ) ^ (2 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) ^ ((p : ℝ) * α) :=
    Real.rpow_le_rpow_of_exponent_le hk_ge1 hp_ge
  have hden_ge : κ ^ p * ((k + 1 : ℕ) : ℝ) ^ (2 : ℝ) ≤ x ^ p := by
    rw [hxp_eq]
    exact mul_le_mul_of_nonneg_left hrpow_ge (pow_nonneg hκ.le p)
  have hneg_eq : -κ * ((k + 1 : ℕ) : ℝ) ^ α = -x := by simp only [x]; ring
  rw [hneg_eq]
  calc Real.exp (-x)
      ≤ (Nat.factorial p : ℝ) / x ^ p := hexp_inv
    _ ≤ (Nat.factorial p : ℝ) / (κ ^ p * ((k + 1 : ℕ) : ℝ) ^ (2 : ℝ)) :=
          div_le_div_of_nonneg_left hfact_pos.le (by positivity) hden_ge
    _ = M * (((k + 1 : ℕ) : ℝ) ^ (2 : ℝ))⁻¹ := by
          simp only [M]; field_simp [(pow_pos hκ p).ne', (Real.rpow_pos_of_pos hk_pos 2).ne']

/-- Empirical mean estimator at a PW Chance Node after `n` visits (`Q(C) = W / N` for exact child
    payoffs `X j`): `Y n ω = ∑_{j < k(n)} (visits n j / n) * X j ω`. -/
noncomputable def pwChanceMean {c α : ℝ} (tr : BalancedPWTrace c α)
    {Ω : Type*} (X : ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j * X j ω

/-- **Theorem 4A-i (Exact Unbiasedness of Balanced `argmin n` PW Chance Nodes)**:
    Because `argmin n` selection weights depend ONLY on `(n, c, α)` (independent of Nature's
    realizations `X j`), the empirical backup `Q(C) = W / N` is **EXACTLY UNBIASED** at every
    visit count `n ≥ 1` (`E[pwChanceMean] = m`)! -/
theorem pw_chance_unbiased {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {c α : ℝ} (tr : BalancedPWTrace c α)
    {X : ℕ → Ω → ℝ} {m : ℝ}
    (hint : ∀ j, Integrable (X j) μ)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    {n : ℕ} (hn : 1 ≤ n) :
    ∫ ω, pwChanceMean tr X n ω ∂μ = m := by
  unfold pwChanceMean
  rw [integral_finsetSum _ fun j _ => (hint j).const_mul (tr.weight n j)]
  have hterm : ∀ j ∈ Finset.range (pwOpenCount c α n),
      ∫ ω, tr.weight n j * X j ω ∂μ = tr.weight n j * m := fun j _ => by
    rw [integral_const_mul, hmean j]
  rw [Finset.sum_congr rfl hterm, ← Finset.sum_mul, tr.sum_weight_eq_one hn, one_mul]

/-- **Theorem 4A-ii (Exact `O(1/k(n)) = O(n^{-α})` Variance & `L²` Decay of PW Chance Nodes)**:
    For independent bounded Nature draws `X j ∈ [a, b]` with common mean `m`, the balanced
    `argmin n` PW backup satisfies:
    1. `E[(Y n - m)²] ≤ (b - a)² * (maxVis n / n)` for all `n ≥ 1`;
    2. `E[(Y n - m)²] ≤ (b - a)² * C * n^{-α}` for all `n ≥ 1`;
    3. `L²` error `E[(Y n - m)²] → 0` as `n → ∞`! -/
theorem pw_chance_L2_bound_and_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    {c α : ℝ} (tr : BalancedPWTrace c α)
    (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1)
    {X : ℕ → Ω → ℝ} {a b m : ℝ}
    (hmeas : ∀ j, AEMeasurable (X j) μ)
    (hbound : ∀ j, ∀ᵐ ω ∂μ, X j ω ∈ Set.Icc a b)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    (hindep : iIndepFun X μ) :
    (∀ n ≥ 1, ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ ≤
        (b - a) ^ 2 * ((tr.maxVis n : ℝ) / (n : ℝ))) ∧
    (∃ C : ℝ, 0 < C ∧ ∀ n ≥ 1, ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ ≤
        (b - a) ^ 2 * C * (n : ℝ) ^ (-α)) ∧
    Tendsto (fun n : ℕ => ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ) atTop (nhds 0) := by
  have hint : ∀ j, Integrable (X j) μ := fun j => Integrable.of_mem_Icc a b (hmeas j) (hbound j)
  have hmemLp2 : ∀ j, MemLp (fun ω => X j ω - m) 2 μ := by
    intro j
    have hm_bound : ∀ᵐ ω ∂μ, ‖X j ω - m‖ ≤ |b - a| := by
      have ha_le_m : a ≤ m := by
        rw [← hmean j]
        calc a = ∫ _ω, a ∂μ := by simp
          _ ≤ ∫ ω, X j ω ∂μ := integral_mono_ae (integrable_const a) (hint j)
              (hbound j |>.mono fun ω hω => hω.1)
      have hm_le_b : m ≤ b := by
        rw [← hmean j]
        calc ∫ ω, X j ω ∂μ ≤ ∫ _ω, b ∂μ := integral_mono_ae (hint j) (integrable_const b)
              (hbound j |>.mono fun ω hω => hω.2)
          _ = b := by simp
      filter_upwards [hbound j] with ω ⟨hlo, hhi⟩
      rw [Real.norm_eq_abs, abs_of_nonneg (by linarith : 0 ≤ b - a)]
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    exact MemLp.of_bound ((hmeas j).aestronglyMeasurable.sub aestronglyMeasurable_const) |b - a| hm_bound
  have hvar_each : ∀ j, ∫ ω, (X j ω - m) ^ 2 ∂μ ≤ (b - a) ^ 2 := by
    intro j
    have ha_le_m : a ≤ m := by
      rw [← hmean j]
      calc a = ∫ _ω, a ∂μ := by simp
        _ ≤ ∫ ω, X j ω ∂μ := integral_mono_ae (integrable_const a) (hint j)
            (hbound j |>.mono fun ω hω => hω.1)
    have hm_le_b : m ≤ b := by
      rw [← hmean j]
      calc ∫ ω, X j ω ∂μ ≤ ∫ _ω, b ∂μ := integral_mono_ae (hint j) (integrable_const b)
            (hbound j |>.mono fun ω hω => hω.2)
        _ = b := by simp
    have hsq_int : Integrable (fun ω => (X j ω - m) ^ 2) μ := (hmemLp2 j).integrable_sq
    calc ∫ ω, (X j ω - m) ^ 2 ∂μ
        ≤ ∫ _ω, (b - a) ^ 2 ∂μ := by
          refine integral_mono_ae hsq_int (integrable_const _) ?_
          filter_upwards [hbound j] with ω ⟨hlo, hhi⟩
          have habs : |X j ω - m| ≤ b - a := abs_le.mpr ⟨by linarith, by linarith⟩
          have h1 : |X j ω - m| ^ 2 ≤ (b - a) ^ 2 :=
            sq_le_sq' (by linarith [abs_nonneg (X j ω - m)]) habs
          simpa [sq_abs] using h1
      _ = (b - a) ^ 2 := by simp
  have hL2 : ∀ n ≥ 1, ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ ≤
      (b - a) ^ 2 * ((tr.maxVis n : ℝ) / (n : ℝ)) := by
    intro n hn
    set S := Finset.range (pwOpenCount c α n)
    have hdiff_eq : ∀ ω, pwChanceMean tr X n ω - m =
        ∑ j ∈ S, tr.weight n j * (X j ω - m) := fun ω => by
      unfold pwChanceMean
      have h1 : m = ∑ j ∈ S, tr.weight n j * m := by
        rw [← Finset.sum_mul, tr.sum_weight_eq_one hn, one_mul]
      conv_lhs => rw [h1]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    simp_rw [hdiff_eq]
    have hsq_expand : ∀ ω, (∑ j ∈ S, tr.weight n j * (X j ω - m)) ^ 2 =
        ∑ j ∈ S, ∑ l ∈ S, (tr.weight n j * tr.weight n l) * ((X j ω - m) * (X l ω - m)) := fun ω => by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => by ring
    simp_rw [hsq_expand]
    have hint_prod : ∀ j l, Integrable (fun ω => (X j ω - m) * (X l ω - m)) μ := fun j l =>
      (hmemLp2 j).integrable_mul (hmemLp2 l)
    rw [integral_finsetSum _ fun j _ =>
      integrable_finsetSum _ fun l _ => (hint_prod j l).const_mul _]
    have hinner : ∀ j ∈ S,
        ∫ ω, ∑ l ∈ S, (tr.weight n j * tr.weight n l) * ((X j ω - m) * (X l ω - m)) ∂μ =
        (tr.weight n j) ^ 2 * ∫ ω, (X j ω - m) ^ 2 ∂μ := by
      intro j hj
      rw [integral_finsetSum _ fun l _ => (hint_prod j l).const_mul _]
      rw [Finset.sum_eq_single j]
      · rw [integral_const_mul]
        simp_rw [← sq]
      · intro l _ hne
        rw [integral_const_mul]
        have hind_jl : IndepFun (fun ω => X j ω - m) (fun ω => X l ω - m) μ :=
          (hindep.indepFun hne.symm).comp (measurable_id.sub_const m) (measurable_id.sub_const m)
        have hmul_eq : ∫ ω, (X j ω - m) * (X l ω - m) ∂μ =
            (∫ ω, (X j ω - m) ∂μ) * (∫ ω, (X l ω - m) ∂μ) :=
          hind_jl.integral_mul_eq_mul_integral
            ((hmeas j).sub_const m).aestronglyMeasurable
            ((hmeas l).sub_const m).aestronglyMeasurable
        have hzero : ∫ ω, (X j ω - m) ∂μ = 0 := by
          rw [integral_sub (hint j) (integrable_const m), hmean j]; simp
        rw [hmul_eq, hzero, zero_mul, mul_zero]
      · intro hnot; exact absurd hj hnot
    rw [Finset.sum_congr rfl hinner]
    calc
      ∑ j ∈ S, (tr.weight n j) ^ 2 * ∫ ω, (X j ω - m) ^ 2 ∂μ
          ≤ ∑ j ∈ S, (tr.weight n j) ^ 2 * (b - a) ^ 2 :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hvar_each j) (sq_nonneg _)
      _ = (b - a) ^ 2 * ∑ j ∈ S, (tr.weight n j) ^ 2 := by rw [← Finset.sum_mul, mul_comm]
      _ ≤ (b - a) ^ 2 * ((tr.maxVis n : ℝ) / (n : ℝ)) :=
            mul_le_mul_of_nonneg_left (tr.sum_sq_weight_le hn) (sq_nonneg _)
  obtain ⟨C, hC_pos, hC⟩ := tr.maxVis_div_n_le_rpow hc hα0 hα1
  have hL2_rpow : ∀ n ≥ 1, ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ ≤
      (b - a) ^ 2 * C * (n : ℝ) ^ (-α) := fun n hn => by
    have h1 := hL2 n hn
    have h2 := hC n hn
    have h3 : (b - a) ^ 2 * ((tr.maxVis n : ℝ) / (n : ℝ)) ≤ (b - a) ^ 2 * (C * (n : ℝ) ^ (-α)) :=
      mul_le_mul_of_nonneg_left h2 (sq_nonneg _)
    linarith
  have htend : Tendsto (fun n : ℕ => ∫ ω, (pwChanceMean tr X n ω - m) ^ 2 ∂μ) atTop (nhds 0) := by
    have hup : Tendsto (fun n : ℕ => (b - a) ^ 2 * C * (n : ℝ) ^ (-α)) atTop (nhds 0) := by
      have h1 : Tendsto (fun n : ℕ => (n : ℝ) ^ (-α)) atTop (nhds 0) :=
        (tendsto_rpow_neg_atTop hα0).comp tendsto_natCast_atTop_atTop
      simpa using h1.const_mul ((b - a) ^ 2 * C)
    exact squeeze_zero'
      (eventually_atTop.mpr ⟨1, fun n _ => integral_nonneg fun ω => sq_nonneg _⟩)
      (eventually_atTop.mpr ⟨1, hL2_rpow⟩) hup
  exact ⟨hL2, ⟨C, hC_pos, hL2_rpow⟩, htend⟩

/-- **Theorem 4B-i (Almost-Sure Convergence of PW Chance Nodes — Exact Child Payoffs)**:
    For ANY `c > 0, α ∈ (0, 1)`, balanced `argmin n` PW Chance Node over independent bounded
    Nature draws `X j ∈ [a, b]` with common mean `m` converges **ALMOST SURELY** to the exact
    expectation `m` via Hoeffding's sub-Gaussian inequality + First Borel-Cantelli! -/
theorem pw_chance_ae_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    {c α : ℝ} (tr : BalancedPWTrace c α)
    (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1)
    {X : ℕ → Ω → ℝ} {a b m : ℝ}
    (hmeas : ∀ j, AEMeasurable (X j) μ)
    (hbound : ∀ j, ∀ᵐ ω ∂μ, X j ω ∈ Set.Icc a b)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    (hindep : iIndepFun X μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => pwChanceMean tr X n ω) atTop (nhds m) := by
  obtain ⟨C, hC_pos, hC⟩ := tr.maxVis_div_n_le_rpow hc hα0 hα1
  let s₀ : ℝ≥0 := (‖b - a‖₊ / 2) ^ 2
  -- Handle degenerate `s₀ = 0` (i.e. `a = b`, so `X j =ᵐ m` for all `j`):
  by_cases hs₀ : s₀ = 0
  · have hba : b - a = 0 := by
      have : ‖b - a‖₊ = 0 := by
        simp only [s₀, sq_eq_zero_iff, div_eq_zero_iff, OfNat.ofNat_ne_zero, or_false] at hs₀
        exact hs₀
      exact norm_eq_zero.mp (congrArg NNReal.toReal this)
    have hXeq : ∀ j, ∀ᵐ ω ∂μ, X j ω = m := by
      intro j
      have ha_eq_b : a = b := by linarith
      have hint : Integrable (X j) μ := Integrable.of_mem_Icc a b (hmeas j) (hbound j)
      have ha_eq : ∀ᵐ ω ∂μ, X j ω = a := by
        filter_upwards [hbound j] with ω ⟨h1, h2⟩
        linarith
      have hma : m = a := by
        rw [← hmean j, integral_congr_ae ha_eq]; simp
      filter_upwards [ha_eq] with ω hω
      rw [hω, hma]
    have hall : ∀ᵐ ω ∂μ, ∀ j, X j ω = m := ae_all_iff.mpr hXeq
    filter_upwards [hall] with ω hω
    refine tendsto_const_nhds.congr' (eventually_atTop.mpr ⟨1, fun n hn => ?_⟩)
    unfold pwChanceMean
    dsimp only
    have hsum : ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j * X j ω =
        ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j * m :=
      Finset.sum_congr rfl fun j _ => by rw [hω j]
    rw [hsum, ← Finset.sum_mul, tr.sum_weight_eq_one hn, one_mul]
  -- Non-degenerate case `s₀ > 0`: Hoeffding + Borel-Cantelli for each `ε_r = 1 / (r + 1)`.
  · have hs₀_pos : (0 : ℝ) < (s₀ : ℝ) := NNReal.coe_pos.mpr (pos_iff_ne_zero.mpr hs₀)
    have hsubG_each : ∀ j, HasSubgaussianMGF (fun ω => X j ω - m) s₀ μ := fun j => by
      have h := hasSubgaussianMGF_of_mem_Icc (hmeas j) (hbound j)
      simpa only [hmean j, s₀] using h
    have h_eps : ∀ r : ℕ, ∀ᵐ ω ∂μ, ∀ᶠ n in atTop,
        |pwChanceMean tr X n ω - m| < 1 / ((r + 1 : ℕ) : ℝ) := by
      intro r
      set ε : ℝ := 1 / ((r + 1 : ℕ) : ℝ)
      have hε_pos : 0 < ε := by positivity
      set κ : ℝ := ε ^ 2 / (2 * (s₀ : ℝ) * C)
      have hκ_pos : 0 < κ := by positivity
      have htail : ∀ n ≥ 1,
          μ {ω | ε ≤ |pwChanceMean tr X n ω - m|} ≤
            ENNReal.ofReal (2 * Real.exp (-κ * (n : ℝ) ^ α)) := by
        intro n hn
        set S := Finset.range (pwOpenCount c α n)
        have hdiff_eq : ∀ ω, pwChanceMean tr X n ω - m =
            ∑ j ∈ S, tr.weight n j * (X j ω - m) := fun ω => by
          unfold pwChanceMean
          have h1 : m = ∑ j ∈ S, tr.weight n j * m := by
            rw [← Finset.sum_mul, tr.sum_weight_eq_one hn, one_mul]
          conv_lhs => rw [h1]
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun j _ => by ring
        let Z : ℕ → Ω → ℝ := fun j ω => tr.weight n j * (X j ω - m)
        have hZ_indep : iIndepFun Z μ :=
          hindep.comp (fun j x => tr.weight n j * (x - m))
            (fun j => measurable_const.mul (measurable_id.sub_const m))
        let cs : ℕ → ℝ≥0 := fun j => ⟨(tr.weight n j) ^ 2, sq_nonneg _⟩ * s₀
        have hZ_subG : ∀ j ∈ S, HasSubgaussianMGF (Z j) (cs j) μ := fun j _ =>
          hasSubgaussianMGF_const_mul (hsubG_each j) (tr.weight n j)
        have hsum_subG : HasSubgaussianMGF (fun ω => ∑ j ∈ S, Z j ω) (∑ j ∈ S, cs j) μ :=
          HasSubgaussianMGF.sum_of_iIndepFun hZ_indep hZ_subG
        have hcs_coe : ∀ j, (cs j : ℝ) = (tr.weight n j) ^ 2 * (s₀ : ℝ) := fun _ => rfl
        have hcs_le : ((∑ j ∈ S, cs j : ℝ≥0) : ℝ) ≤ (s₀ : ℝ) * C * (n : ℝ) ^ (-α) := by
          have hcast : ((∑ j ∈ S, cs j : ℝ≥0) : ℝ) =
              (∑ j ∈ S, (tr.weight n j) ^ 2) * (s₀ : ℝ) := by
            rw [NNReal.coe_sum]
            simp_rw [hcs_coe]
            rw [Finset.sum_mul]
          rw [hcast]
          calc (∑ j ∈ S, (tr.weight n j) ^ 2) * (s₀ : ℝ)
              ≤ ((tr.maxVis n : ℝ) / (n : ℝ)) * (s₀ : ℝ) :=
                mul_le_mul_of_nonneg_right (tr.sum_sq_weight_le hn) hs₀_pos.le
            _ ≤ (C * (n : ℝ) ^ (-α)) * (s₀ : ℝ) :=
                mul_le_mul_of_nonneg_right (hC n hn) hs₀_pos.le
            _ = (s₀ : ℝ) * C * (n : ℝ) ^ (-α) := by ring
        have hcs_pos : (0 : ℝ) < ((∑ j ∈ S, cs j : ℝ≥0) : ℝ) := by
          have h0 : 0 ∈ S := Finset.mem_range.mpr
            (lt_of_lt_of_le Nat.zero_lt_one (pwOpenCount_pos c α hn))
          have hw0 : 0 < tr.weight n 0 := by
            unfold BalancedPWTrace.weight
            have hv0 := tr.visits_pos_of_lt n 0 (Finset.mem_range.mp h0)
            have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
            exact div_pos (by exact_mod_cast hv0) hn_pos
          have hterm_pos : (0 : ℝ) < (cs 0 : ℝ) := by
            rw [hcs_coe 0]
            exact mul_pos (pow_pos hw0 2) hs₀_pos
          have hle_sum : (cs 0 : ℝ) ≤ ((∑ j ∈ S, cs j : ℝ≥0) : ℝ) := by
            push_cast
            exact Finset.single_le_sum (fun j _ => NNReal.coe_nonneg _) h0
          linarith
        have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
        have hexp_le : Real.exp (-ε ^ 2 / (2 * ((∑ j ∈ S, cs j : ℝ≥0) : ℝ))) ≤
            Real.exp (-κ * (n : ℝ) ^ α) := by
          apply Real.exp_le_exp.mpr
          have h1 : ε ^ 2 / (2 * ((s₀ : ℝ) * C * (n : ℝ) ^ (-α))) ≤
              ε ^ 2 / (2 * ((∑ j ∈ S, cs j : ℝ≥0) : ℝ)) :=
            div_le_div_of_nonneg_left (sq_nonneg ε) (by positivity) (by linarith)
          have h2 : ε ^ 2 / (2 * ((s₀ : ℝ) * C * (n : ℝ) ^ (-α))) = κ * (n : ℝ) ^ α := by
            simp only [κ]
            rw [Real.rpow_neg hn_pos.le]
            field_simp [hs₀_pos.ne', hC_pos.ne', (Real.rpow_pos_of_pos hn_pos α).ne']
          rw [neg_div]
          linarith
        have hpos_tail : μ.real {ω | ε ≤ ∑ j ∈ S, Z j ω} ≤ Real.exp (-κ * (n : ℝ) ^ α) :=
          le_trans (hsum_subG.measure_ge_le hε_pos.le) hexp_le
        have hneg_tail : μ.real {ω | ε ≤ -(∑ j ∈ S, Z j ω)} ≤ Real.exp (-κ * (n : ℝ) ^ α) :=
          le_trans (hsum_subG.neg.measure_ge_le hε_pos.le) hexp_le
        have hsub_union : {ω | ε ≤ |pwChanceMean tr X n ω - m|} ⊆
            {ω | ε ≤ ∑ j ∈ S, Z j ω} ∪ {ω | ε ≤ -(∑ j ∈ S, Z j ω)} := by
          intro ω hω
          simp only [Set.mem_ofPred_eq, hdiff_eq ω, Set.mem_union] at hω ⊢
          rcases le_abs.mp hω with h1 | h2
          · exact Or.inl h1
          · exact Or.inr h2
        have hreal_le : μ.real {ω | ε ≤ |pwChanceMean tr X n ω - m|} ≤
            2 * Real.exp (-κ * (n : ℝ) ^ α) := by
          calc μ.real {ω | ε ≤ |pwChanceMean tr X n ω - m|}
              ≤ μ.real ({ω | ε ≤ ∑ j ∈ S, Z j ω} ∪ {ω | ε ≤ -(∑ j ∈ S, Z j ω)}) :=
                measureReal_mono hsub_union
            _ ≤ μ.real {ω | ε ≤ ∑ j ∈ S, Z j ω} + μ.real {ω | ε ≤ -(∑ j ∈ S, Z j ω)} :=
                measureReal_union_le _ _
            _ ≤ Real.exp (-κ * (n : ℝ) ^ α) + Real.exp (-κ * (n : ℝ) ^ α) :=
                add_le_add hpos_tail hneg_tail
            _ = 2 * Real.exp (-κ * (n : ℝ) ^ α) := by ring
        rw [← ENNReal.ofReal_toReal (measure_ne_top μ {ω | ε ≤ |pwChanceMean tr X n ω - m|})]
        exact ENNReal.ofReal_le_ofReal hreal_le
      have htsum_ne_top :
          (∑' n : ℕ, μ {ω | ε ≤ |pwChanceMean tr X n ω - m|}) ≠ ⊤ := by
        let g : ℕ → ℝ := fun n => if n = 0 then 1 else 2 * Real.exp (-κ * (n : ℝ) ^ α)
        have hg_nonneg : ∀ n, 0 ≤ g n := fun n => by
          dsimp only [g]; split_ifs <;> positivity
        have hg_sum : Summable g := by
          rw [← summable_nat_add_iff 1]
          have h1 : (fun k : ℕ => g (k + 1)) =
              (fun k : ℕ => 2 * Real.exp (-κ * ((k + 1 : ℕ) : ℝ) ^ α)) := by
            funext k; simp [g]
          rw [h1]
          exact ((summable_nat_add_iff 1).mpr (summable_exp_neg_rpow hκ_pos hα0)).mul_left 2
        have hle : ∀ n, μ {ω | ε ≤ |pwChanceMean tr X n ω - m|} ≤ ENNReal.ofReal (g n) := fun n => by
          cases n with
          | zero =>
            simp only [g, ↓reduceIte, ENNReal.ofReal_one]
            exact prob_le_one
          | succ k =>
            simpa [g] using htail (k + 1) (Nat.succ_pos k)
        exact ne_top_of_le_ne_top
          (by rw [← ENNReal.ofReal_tsum_of_nonneg hg_nonneg hg_sum]; exact ENNReal.ofReal_ne_top)
          (ENNReal.tsum_le_tsum hle)
      filter_upwards [ae_eventually_notMem htsum_ne_top] with ω hω
      filter_upwards [hω] with n hn
      simpa only [Set.mem_ofPred_eq, not_le] using hn
    filter_upwards [ae_all_iff.mpr h_eps] with ω hω
    rw [Metric.tendsto_atTop]
    intro δ hδ
    obtain ⟨r, hr⟩ := exists_nat_one_div_lt hδ
    have hr' : 1 / ((r + 1 : ℕ) : ℝ) < δ := by simpa [Nat.cast_add, Nat.cast_one] using hr
    obtain ⟨N, hN⟩ := eventually_atTop.mp (hω r)
    refine ⟨N, fun n hn => ?_⟩
    rw [Real.dist_eq]
    exact lt_trans (hN n hn) hr'

/-- Empirical backup at a PW Chance Node using per-child search estimators `Q_hat j v ω`
    (after child `j` has received `v = tr.visits n j` visits). -/
noncomputable def pwChanceEst {c α : ℝ} (tr : BalancedPWTrace c α)
    {Ω : Type*} (Q_hat : ℕ → ℕ → Ω → ℝ) (n : ℕ) (ω : Ω) : ℝ :=
  ∑ j ∈ Finset.range (pwOpenCount c α n), tr.weight n j * Q_hat j (tr.visits n j) ω

/-- **Theorem 4B-ii (Full PW Chance Node Almost-Sure Convergence with Per-Child Estimation Error)**:
    Combines Nature sampling consistency (`pw_chance_ae_tendsto`) with bounded per-child
    estimation error (`|Q_hat j v ω - X j ω| ≤ 2B` and uniform convergence `→ 0` as child visits
    `v → ∞`), proving that the actual backed-up empirical mean `Q(C) = W / N` converges
    **ALMOST SURELY** to the exact expectimax expectation `m`! -/
theorem pw_chance_full_ae_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    {c α : ℝ} (tr : BalancedPWTrace c α)
    (hc : 0 < c) (hα0 : 0 < α) (hα1 : α < 1)
    {X : ℕ → Ω → ℝ} {Q_hat : ℕ → ℕ → Ω → ℝ} {a b B m : ℝ}
    (hB : 0 ≤ B)
    (hmeas : ∀ j, AEMeasurable (X j) μ)
    (hbound : ∀ j, ∀ᵐ ω ∂μ, X j ω ∈ Set.Icc a b)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    (hindep : iIndepFun X μ)
    (hQ_bound : ∀ᵐ ω ∂μ, ∀ j v, |Q_hat j v ω - X j ω| ≤ B)
    (hQ_conv : ∀ᵐ ω ∂μ, ∀ ε > 0, ∃ R : ℕ, ∀ j, ∀ v ≥ R, |Q_hat j v ω - X j ω| ≤ ε) :
    ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => pwChanceEst tr Q_hat n ω) atTop (nhds m) := by
  have hbase := pw_chance_ae_tendsto tr hc hα0 hα1 hmeas hbound hmean hindep
  filter_upwards [hbase, hQ_bound, hQ_conv] with ω hbase_ω hQb_ω hQc_ω
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨R, hR⟩ := hQc_ω (ε / 3) (by linarith)
  have hunder := tr.undervisited_weight_tendsto_zero hc hα0 hα1 R
  have hB1_pos : 0 < B + 1 := by linarith
  obtain ⟨N₁, hN₁⟩ := eventually_atTop.mp
    (hunder.eventually (gt_mem_nhds (by positivity : (0 : ℝ) < ε / (3 * (B + 1)))))
  obtain ⟨N₂, hN₂⟩ := (Metric.tendsto_atTop.mp hbase_ω) (ε / 3) (by linarith)
  refine ⟨max 1 (max N₁ N₂), fun n hn => ?_⟩
  have hn1 : 1 ≤ n := le_trans (le_max_left _ _) hn
  have hnN1 : N₁ ≤ n := le_trans (le_max_left _ _) (le_trans (le_max_right _ _) hn)
  have hnN2 : N₂ ≤ n := le_trans (le_max_right _ _) (le_trans (le_max_right _ _) hn)
  rw [Real.dist_eq]
  have htri : |pwChanceEst tr Q_hat n ω - m| ≤
      |pwChanceEst tr Q_hat n ω - pwChanceMean tr X n ω| + |pwChanceMean tr X n ω - m| :=
    abs_sub_le _ _ _
  have hpart2 : |pwChanceMean tr X n ω - m| < ε / 3 := by
    simpa [Real.dist_eq] using hN₂ n hnN2
  set S := Finset.range (pwOpenCount c α n)
  have hpart1 : |pwChanceEst tr Q_hat n ω - pwChanceMean tr X n ω| ≤
      B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) + ε / 3 := by
    have hdiff : pwChanceEst tr Q_hat n ω - pwChanceMean tr X n ω =
        ∑ j ∈ S, tr.weight n j * (Q_hat j (tr.visits n j) ω - X j ω) := by
      unfold pwChanceEst pwChanceMean
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hdiff]
    calc |∑ j ∈ S, tr.weight n j * (Q_hat j (tr.visits n j) ω - X j ω)|
        ≤ ∑ j ∈ S, |tr.weight n j * (Q_hat j (tr.visits n j) ω - X j ω)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j ∈ S, tr.weight n j * |Q_hat j (tr.visits n j) ω - X j ω| :=
          Finset.sum_congr rfl fun j _ => by rw [abs_mul, abs_of_nonneg (tr.weight_nonneg n j)]
      _ = (∑ j ∈ S.filter (fun j => tr.visits n j < R),
            tr.weight n j * |Q_hat j (tr.visits n j) ω - X j ω|) +
          (∑ j ∈ S.filter (fun j => ¬ (tr.visits n j < R)),
            tr.weight n j * |Q_hat j (tr.visits n j) ω - X j ω|) :=
          (Finset.sum_filter_add_sum_filter_not S (fun j => tr.visits n j < R) _).symm
      _ ≤ (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j * B) +
          (∑ j ∈ S.filter (fun j => ¬ (tr.visits n j < R)), tr.weight n j * (ε / 3)) := by
          refine add_le_add ?_ ?_
          · exact Finset.sum_le_sum fun j _ =>
              mul_le_mul_of_nonneg_left (hQb_ω j (tr.visits n j)) (tr.weight_nonneg n j)
          · exact Finset.sum_le_sum fun j hj =>
              mul_le_mul_of_nonneg_left
                (hR j (tr.visits n j) (Nat.le_of_not_lt (Finset.mem_filter.mp hj).2))
                (tr.weight_nonneg n j)
      _ = B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) +
          (∑ j ∈ S.filter (fun j => ¬ (tr.visits n j < R)), tr.weight n j) * (ε / 3) := by
          rw [← Finset.sum_mul, ← Finset.sum_mul, mul_comm _ B]
      _ ≤ B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) + 1 * (ε / 3) := by
          have hsub : ∑ j ∈ S.filter (fun j => ¬ (tr.visits n j < R)), tr.weight n j ≤ 1 := by
            calc _ ≤ ∑ j ∈ S, tr.weight n j :=
                  Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
                    fun j _ _ => tr.weight_nonneg n j
              _ = 1 := tr.sum_weight_eq_one hn1
          have := mul_le_mul_of_nonneg_right hsub (by linarith : 0 ≤ ε / 3)
          linarith
      _ = B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) + ε / 3 := by ring
  have hunder_lt := hN₁ n hnN1
  have hBterm : B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) < ε / 3 := by
    have hsum_nn : 0 ≤ ∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j :=
      Finset.sum_nonneg fun j _ => tr.weight_nonneg n j
    calc B * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j)
        ≤ (B + 1) * (∑ j ∈ S.filter (fun j => tr.visits n j < R), tr.weight n j) :=
          mul_le_mul_of_nonneg_right (by linarith) hsum_nn
      _ < (B + 1) * (ε / (3 * (B + 1))) := mul_lt_mul_of_pos_left hunder_lt hB1_pos
      _ = ε / 3 := by field_simp [hB1_pos.ne']
  linarith

/-- Explicit Wave-44 Ply-1 instantiation (`c_ch1 = 1.5, α_ch1 = 0.5`): almost-sure convergence. -/
theorem pw_ply1_default_ae_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    (tr : BalancedPWTrace (3 / 2) (1 / 2))
    {X : ℕ → Ω → ℝ} {Q_hat : ℕ → ℕ → Ω → ℝ} {a b B m : ℝ}
    (hB : 0 ≤ B)
    (hmeas : ∀ j, AEMeasurable (X j) μ)
    (hbound : ∀ j, ∀ᵐ ω ∂μ, X j ω ∈ Set.Icc a b)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    (hindep : iIndepFun X μ)
    (hQ_bound : ∀ᵐ ω ∂μ, ∀ j v, |Q_hat j v ω - X j ω| ≤ B)
    (hQ_conv : ∀ᵐ ω ∂μ, ∀ ε > 0, ∃ R : ℕ, ∀ j, ∀ v ≥ R, |Q_hat j v ω - X j ω| ≤ ε) :
    ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => pwChanceEst tr Q_hat n ω) atTop (nhds m) :=
  pw_chance_full_ae_tendsto tr (by norm_num) (by norm_num) (by norm_num) hB hmeas hbound hmean
    hindep hQ_bound hQ_conv

/-- Explicit Wave-44 Ply-`≥ 2` instantiation (`c_ch = 1.0, α_ch = 0.5`): almost-sure convergence. -/
theorem pw_ply2_default_ae_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ]
    (tr : BalancedPWTrace 1 (1 / 2))
    {X : ℕ → Ω → ℝ} {Q_hat : ℕ → ℕ → Ω → ℝ} {a b B m : ℝ}
    (hB : 0 ≤ B)
    (hmeas : ∀ j, AEMeasurable (X j) μ)
    (hbound : ∀ j, ∀ᵐ ω ∂μ, X j ω ∈ Set.Icc a b)
    (hmean : ∀ j, ∫ ω, X j ω ∂μ = m)
    (hindep : iIndepFun X μ)
    (hQ_bound : ∀ᵐ ω ∂μ, ∀ j v, |Q_hat j v ω - X j ω| ≤ B)
    (hQ_conv : ∀ᵐ ω ∂μ, ∀ ε > 0, ∃ R : ℕ, ∀ j, ∀ v ≥ R, |Q_hat j v ω - X j ω| ≤ ε) :
    ∀ᵐ ω ∂μ, Tendsto (fun n : ℕ => pwChanceEst tr Q_hat n ω) atTop (nhds m) :=
  pw_chance_full_ae_tendsto tr (by norm_num) (by norm_num) (by norm_num) hB hmeas hbound hmean
    hindep hQ_bound hQ_conv

/-! ### 4C. Multi-Ply Decision + PW Chance Expectimax Lifting -/

/-- **Theorem 4C (Decision-Node `max` Lifting over Convergent PW Chance Nodes)**:
    At any Decision Node with finite nonempty legal action set `A`, if for EVERY action `a ∈ A`
    its post-turn PW Chance Node estimator `Q_est a n ω` converges almost surely to the exact
    expected value `Q_true a` (and each action receives diverging visits `n_a(t) → ∞`, guaranteed
    by prior-floor PUCT), then the decision node's empirical value `max_{a ∈ A} Q_est a (n_a(t)) ω`
    converges **ALMOST SURELY** to `max_{a ∈ A} Q_true a`! -/
theorem pw_expectimax_decision_step_ae_tendsto {Ω Act : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {A : Finset Act} (hA : A.Nonempty)
    (Q_est : Act → ℕ → Ω → ℝ) (Q_true : Act → ℝ) (n_act : Act → ℕ → ℕ)
    (hconv : ∀ a ∈ A, ∀ᵐ ω ∂μ, Tendsto (fun n => Q_est a n ω) atTop (nhds (Q_true a)))
    (hvis : ∀ a ∈ A, Tendsto (n_act a) atTop atTop) :
    ∀ᵐ ω ∂μ, Tendsto (fun t => A.sup' hA fun a => Q_est a (n_act a t) ω) atTop
      (nhds (A.sup' hA Q_true)) := by
  have hall : ∀ᵐ ω ∂μ, ∀ a ∈ (A : Set Act), Tendsto (fun t => Q_est a (n_act a t) ω) atTop (nhds (Q_true a)) := by
    rw [ae_ball_iff A.countable_toSet]
    intro a ha
    have ha' : a ∈ A := Finset.mem_coe.mp ha
    filter_upwards [hconv a ha'] with ω hω
    exact hω.comp (hvis a ha')
  filter_upwards [hall] with ω hω
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hN_each : ∀ a ∈ A, ∃ N : ℕ, ∀ t ≥ N, |Q_est a (n_act a t) ω - Q_true a| < ε / 2 := fun a ha => by
    obtain ⟨N, hN⟩ := (Metric.tendsto_atTop.mp (hω a (Finset.mem_coe.mpr ha))) (ε / 2) (by linarith)
    exact ⟨N, fun t ht => by simpa [Real.dist_eq] using hN t ht⟩
  classical
  choose N_fn hN_fn using fun a : A => hN_each a.1 a.2
  let N_max : ℕ := (Finset.univ : Finset A).sup N_fn
  refine ⟨N_max, fun t ht => ?_⟩
  rw [Real.dist_eq]
  have hpt : ∀ a ∈ A, |Q_est a (n_act a t) ω - Q_true a| ≤ ε / 2 := fun a ha => by
    have hle : N_fn ⟨a, ha⟩ ≤ N_max :=
      Finset.le_sup (f := N_fn) (Finset.mem_univ (⟨a, ha⟩ : A))
    exact (hN_fn ⟨a, ha⟩ t (le_trans hle ht)).le
  have hsup := abs_sup'_sub_sup'_le hA hpt
  linarith

/-- **Theorem 4C-ii (Multi-Ply Alternating Decision + PW-Chance Expectimax Convergence)**:
    Inductively lifts `pw_chance_full_ae_tendsto` and `pw_expectimax_decision_step_ae_tendsto`
    across arbitrary finite ply depth `d : ℕ`:
    if at every depth `k < d`, each decision node takes `max` over finitely many legal actions
    with diverging visits, and each post-action PW chance node backs up its child estimators
    converging to the true depth-`k` expectimax value `V_true k`, then the empirical root
    expectimax value converges **ALMOST SURELY** to `V_true d`! -/
theorem pw_expectimax_multidepth_ae_tendsto {Ω State Act : Type*}
    [MeasurableSpace Ω] {μ : Measure Ω}
    (actions : State → Finset Act)
    (actions_nonempty : ∀ s, (actions s).Nonempty)
    (Q_est : ℕ → State → Act → ℕ → Ω → ℝ)
    (Q_true : ℕ → State → Act → ℝ)
    (n_act : ℕ → State → Act → ℕ → ℕ)
    (V_est : ℕ → State → ℕ → Ω → ℝ)
    (V_true : ℕ → State → ℝ)
    (hV0 : ∀ s, ∀ᵐ ω ∂μ, Tendsto (fun t => V_est 0 s t ω) atTop (nhds (V_true 0 s)))
    (hV_step : ∀ k s t ω,
      V_est (k + 1) s t ω =
        (actions s).sup' (actions_nonempty s) fun a => Q_est k s a (n_act k s a t) ω)
    (hV_true_step : ∀ k s,
      V_true (k + 1) s = (actions s).sup' (actions_nonempty s) (Q_true k s))
    (hchance : ∀ k s, ∀ a ∈ actions s,
      (∀ s', ∀ᵐ ω ∂μ, Tendsto (fun t => V_est k s' t ω) atTop (nhds (V_true k s'))) →
      ∀ᵐ ω ∂μ, Tendsto (fun n => Q_est k s a n ω) atTop (nhds (Q_true k s a)))
    (hvis : ∀ k s, ∀ a ∈ actions s, Tendsto (n_act k s a) atTop atTop) :
    ∀ d s, ∀ᵐ ω ∂μ, Tendsto (fun t => V_est d s t ω) atTop (nhds (V_true d s)) := by
  intro d
  induction d with
  | zero => exact hV0
  | succ k ih =>
    intro s
    have hq : ∀ a ∈ actions s,
        ∀ᵐ ω ∂μ, Tendsto (fun n => Q_est k s a n ω) atTop (nhds (Q_true k s a)) :=
      fun a ha => hchance k s a ha ih
    have hdec := pw_expectimax_decision_step_ae_tendsto (actions_nonempty s)
      (Q_est k s) (Q_true k s) (n_act k s) hq (hvis k s)
    filter_upwards [hdec] with ω hω
    simpa only [hV_step k s, hV_true_step k s] using hω

/-! ### 4D. Strict Separation vs. Fixed `K = 4` PIMC (Irreducible Variance & Winner's-Curse Bias) -/

/-- Bernoulli(1/2) 4-world empirical mean for `x : Fin 4 → Bool` (`true ↦ 1, false ↦ 0`). -/
noncomputable def k4Mean (x : Fin 4 → Bool) : ℝ :=
  (∑ i : Fin 4, if x i then (1 : ℝ) else 0) / 4

/-- Exact `Fin 4 → Bool` uniform expectation (`1 / 16` per 4-world draw). -/
noncomputable def k4Exp (f : (Fin 4 → Bool) → ℝ) : ℝ :=
  (∑ x : Fin 4 → Bool, f x) / 16

private lemma sum_pi_bool_succ {n : ℕ} (f : (Fin (n + 1) → Bool) → ℝ) :
    ∑ x : Fin (n + 1) → Bool, f x =
      (∑ y : Fin n → Bool, f (Fin.cons false y)) +
      (∑ y : Fin n → Bool, f (Fin.cons true y)) := by
  let e : (Bool × (Fin n → Bool)) ≃ (Fin (n + 1) → Bool) :=
    (Fin.consEquiv fun _ : Fin (n + 1) => Bool)
  rw [← Fintype.sum_equiv e (fun p => f (e p)) f (fun _ => rfl)]
  rw [Fintype.sum_prod_type]
  have hb : ∀ g : Bool → ℝ, ∑ b : Bool, g b = g false + g true := fun g => by
    have hu : (Finset.univ : Finset Bool) = {false, true} := by decide
    rw [hu, Finset.sum_pair (by decide)]
  rw [hb]
  rfl

/-- Direct 16-world product-space verification over `x : Fin 4 → Bool`:
    fixed `K = 4` PIMC on Bernoulli(1/2) worlds has exact mean `1/2` and exact irreducible
    variance `1/16 > 0` (`RMSE = 1/4`) even at infinite visits `n → ∞`. -/
theorem fixed_K4_product_space_variance :
    k4Exp k4Mean = 1 / 2 ∧
    k4Exp (fun x => (k4Mean x - 1 / 2) ^ 2) = 1 / 16 := by
  have hc2 : ∀ (b₀ b₁ b₂ b₃ : Bool) (y : Fin 0 → Bool),
      k4Mean (Fin.cons b₀ (Fin.cons b₁ (Fin.cons b₂ (Fin.cons b₃ y)))) =
        ((if b₀ then (1 : ℝ) else 0) + (if b₁ then 1 else 0) +
         (if b₂ then 1 else 0) + (if b₃ then 1 else 0)) / 4 := fun b₀ b₁ b₂ b₃ y => by
    unfold k4Mean
    rw [Fin.sum_univ_four]
    rfl
  constructor
  · unfold k4Exp
    rw [sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ]
    simp only [Fintype.sum_unique, hc2]
    norm_num
  · unfold k4Exp
    rw [sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ,
      sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ, sum_pi_bool_succ]
    simp only [Fintype.sum_unique, hc2]
    norm_num

/-- Binomial(4, 1/2) exact probability weight `C(4, k) / 16` for `k : Fin 5`. -/
noncomputable def binom4Prob (k : Fin 5) : ℝ :=
  (Nat.choose 4 k.val : ℝ) / 16

/-- **Theorem 4D (Strict Separation Over Fixed `K = 4` PIMC — Irreducible Variance & Winner's-Curse Bias)**:
    On Bernoulli(1/2) Nature outcomes (`μ = 1/2`, `σ² = 1/4`), even with infinite visits `n → ∞`
    and exact (`ε = 0`) child evaluations:
    1. **Exact mean**: `E[X̄_4] = 1/2`;
    2. **Irreducible finite-sample variance**: `Var(X̄_4) = E[(X̄_4 - 1/2)²] = 1/16 > 0`
       (`RMSE = 1/4 = 1 / (2√4)` forever!);
    3. **Strict winner's-curse optimistic bias**: taking `max(X̄_4, Ȳ_4)` over two independent
       symmetric Bernoulli(1/2) actions (true expectimax value `max(1/2, 1/2) = 1/2`) yields
       `E[max(X̄_4, Ȳ_4)] = 1/2 + 35/256 = 163/256 > 1/2` (strict permanent optimistic bias
       `+35/256`!), whereas PW Chance Nodes drive both variance (`≤ C * n^{-α}`) and estimation
       error to `0` almost surely! -/
theorem fixed_K4_irreducible_variance_and_bias :
    (∑ k : Fin 5, binom4Prob k = 1) ∧
    (∑ k : Fin 5, binom4Prob k * ((k.val : ℝ) / 4) = 1 / 2) ∧
    (∑ k : Fin 5, binom4Prob k * ((k.val : ℝ) / 4 - 1 / 2) ^ 2 = 1 / 16) ∧
    (0 < (1 / 16 : ℝ)) ∧
    (∑ i : Fin 5, ∑ j : Fin 5, binom4Prob i * binom4Prob j *
      max ((i.val : ℝ) / 4) ((j.val : ℝ) / 4) = 1 / 2 + 35 / 256) ∧
    ((1 / 2 : ℝ) < 1 / 2 + 35 / 256) := by
  have h42 : Nat.choose 4 2 = 6 := by decide
  refine ⟨?_, ?_, ?_, by norm_num, ?_, by norm_num⟩
  · simp [Fin.sum_univ_five, binom4Prob, h42]; norm_num
  · simp [Fin.sum_univ_five, binom4Prob, h42]; norm_num
  · simp [Fin.sum_univ_five, binom4Prob, h42]; norm_num
  · simp [Fin.sum_univ_five, binom4Prob, h42]; norm_num

end PWConvergence

end Minions.SpellChancePW

