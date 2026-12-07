import Mathlib

/-!
# Convergence, Finite-Horizon Bounds, PUCT Exploration Floors, and Starvation Traps

Formal verification of ε → δ convergence and strategy suboptimality bounds for approximate
minimax value iteration and PUCT-guided neural self-play in deterministic two-player zero-sum
games (including Minions' stage-factored turns `Fates → Moves → Spawns` and same-side mid-turn
Necromancer-kill resets).

## Main results

1. **Discounted zero-sum minimax Bellman contraction & ε → δ convergence** (`γ ∈ [0, 1)`):
   - `Game.bellman_contracting`: the negamax Bellman operator `T` (supporting arbitrary turn flips
     and same-side transitions via `edgeSign`) is a `γ`-contraction in sup-norm, yielding a unique
     optimal value function `V*` (`Game.optimalValue`).
   - `approx_value_iter_bound` & `approx_value_iter_from_search_and_nn`: if full-support search
     evaluates every legal action within `ε_search` and a universal function approximator fits the
     targets within `ε_nn` (`ε = ε_nn + ε_search`), then
     `‖V_k - V*‖ ≤ γ^k * ‖V_0 - V*‖ + ε / (1 - γ)`.
   - `greedy_policy_suboptimality`, `approx_vi_greedy_suboptimality`,
     `approx_vi_asymptotic_suboptimality`, `lookahead_greedy_suboptimality`:
     an `ε_pol`-near-greedy policy `π` w.r.t. `V_k` (`‖V_k - V*‖ ≤ η`) played against a
     best-responding opponent satisfies
     `‖V* - V^π‖ ≤ (2 * γ * η + ε_pol) / (1 - γ)`, yielding asymptotic suboptimality
     `δ = (2 * γ * ε) / (1 - γ)^2 + ε_pol / (1 - γ)` (and `2 * ε / (1 - γ)` for 1-step Bellman
     lookahead greedy policies).
   - `policyValue_le_optimalValue_of_consistent`: when turn flips match a two-player side
     assignment `isHero`, Hero's policy value against a best-responding opponent satisfies
     `V^π(s) ≤ V*(s)` at every Hero state.

2. **Finite-horizon exact ε → δ bound & `d`-stage factored lattice turn bound** (`γ ≤ 1`,
   including Minions' undiscounted `γ = 1` with `turn_cap = 70`):
   - `finite_horizon_value_error`: per-turn error `≤ ε` yields horizon-`H` value error `≤ H * ε`.
   - `finite_horizon_greedy_suboptimality`: per-turn Q-evaluation error `≤ ε` yields exact greedy
     strategy suboptimality `δ ≤ 2 * H * ε`.
   - `factored_stage_error` & `factored_turn_horizon_suboptimality`: composing `d` sequential
     non-expansive micro-stages (`Fates → Moves → Spawns`, `d = 3`) with per-stage error
     `≤ ε_stage` yields composed turn Bellman error `≤ d * ε_stage` and horizon-`H` greedy
     suboptimality `δ ≤ 2 * H * d * ε_stage`.

3. **PUCT finite-budget exploration floor guarantee**:
   - `puct_visits_every_action` & `puct_visits_every_action_unit`: under bounded Q-values
     (`Q_t(b) - Q_t(a) ≤ Δ`, e.g., `Δ = 1` on `[0, 1]`), `c_puct > 0`, and positive prior floor
     `P(a) ≥ p_min > 0` (`∑ P(b) ≤ 1`), any simulation budget
     `T > (2 * Δ / (c_puct * p_min))^2 + 1 + 2 * (1 - p_min) / p_min`
     forces PUCT to visit EVERY legal action at least once (`visitCount sel T a ≥ 1`).

4. **Exploration starvation counterexample**:
   - `starvation_trap_counterexample`: in a concrete 2-action game `{stay, exile}` with
     `V*(root) = 1` (`exile`) and `Q(stay) = 0`, if `c_puct * P_0(exile) * √N < -Q_init` (including
     `P_0(exile) = 0` or under-budgeted small priors) and training only updates visited actions,
     then EVEN with an exact (`ε = 0`) value+policy universal function approximator, `exile` is
     never visited in ANY generation and `V*(root) - V_k(root) = 1` for all `k : ℕ`.

5. **Prior-floor mixture & fast-focus bound (`priorFloor`)**:
   - `priorFloor_nonneg`, `priorFloor_sum_eq_one`, `priorFloor_sum_le_one`, `priorFloor_ge`,
     `priorFloor_preserves_top`: blending any NN prior `P` with uniform weight `η ∈ (0, 1]`
     preserves strong priors up to factor `1 - η` while enforcing the uniform floor `η / |A|`.
   - `puct_visits_every_action_priorFloor`: composing with `puct_visits_every_action_unit` proves
     PUCT with `priorFloor P η A` visits EVERY legal action (even if `P(a) = 0`) within budget
     `T > 4 * |A|² / (c_puct * η)² + 2 * |A| / η - 1`.

6. **Multi-step trajectory ergodicity, zero perpetual avoidance, & Boltzmann-Q speed advantage**:
   - `boltzmannProb_pos`, `boltzmannProb_sum_eq_one`, `boltzmannProb_lower_bound`,
     `boltzmann_near_optimal_vs_worst`: Boltzmann-Q sampling gives near-optimal alternatives
     probability `≥ exp(-δ / τ) / |A|` (strictly beating uniform `ε`-exploration whenever
     `ε < exp(-δ / τ)`) while maintaining a strictly positive floor `exp(-Δ / τ) / |A| > 0`
     even on severely mis-evaluated actions.
   - `path_hit_prob_ge`, `trajectory_hit_prob_bounds`, `avoidance_prob_le_exp`,
     `avoidance_prob_tendsto_zero`, `boltzmann_trajectory_zero_avoidance`: any reachable
     length-`L` trajectory has single-game hit probability `p ≥ ρ^L > 0`, avoidance probability
     `(1 - p)^M ≤ (1 - ρ^L)^M ≤ exp(-M * ρ^L)`, and `(1 - p)^M → 0` as `M → ∞`.

7. **Off-policy outcome pollution vs. clean Bellman fixed point**:
   - `Game.mixedBellman_contracting`, `Game.mixedValue`, `Game.mixedValue_bias_bounds`,
     `Game.mixedValue_ne_optimalValue`, `Game.mixedValue_pointwise_bias`: mixing unmasked
     exploratory outcomes `V_beh` with weight `w ∈ (0, 1)` produces a `(1 - w) * γ`-contraction
     whose unique fixed point `V_mix` is permanently biased whenever `V_beh ≠ V*`.
   - `trapGame_mixedValue_eq` & `trapGame_offpolicy_outcome_pollution`: on `trapGame`, playing
     `stay` with probability `q > 0` (`V_beh(root) = 1 - q < 1`) permanently biases the mixed
     fixed point to `V_mix(root) = 1 - w * q < 1 = V*(root)`.
   - `Game.mixedValue_zero_eq_optimalValue`: masking exploratory outcomes (`w = 0`, clean Bellman
     target) preserves the exact optimal fixed point `V*` with zero exploration bias.
-/

namespace Minions.Convergence

open scoped BigOperators NNReal

/-! ### 0. Sign flips and finite-supremum perturbation helpers -/

/-- Edge sign for negamax transitions: `false` preserves the side (`+v`, e.g. mid-turn lattice
    stage or Necromancer-kill same-side reset), `true` flips perspective to the opponent (`-v`). -/
def edgeSign (flip : Bool) (v : ℝ) : ℝ :=
  if flip then -v else v

lemma abs_edgeSign_sub (flip : Bool) (u v : ℝ) :
    |edgeSign flip u - edgeSign flip v| = |u - v| := by
  cases flip <;> simp [edgeSign]
  rw [show -u + v = -(u - v) by ring, abs_neg]

lemma edgeSign_sub (flip : Bool) (u v : ℝ) :
    edgeSign flip u - edgeSign flip v = edgeSign flip (u - v) := by
  cases flip <;> simp [edgeSign]
  ring

lemma edgeSign_mul (flip : Bool) (c v : ℝ) :
    edgeSign flip (c * v) = c * edgeSign flip v := by
  cases flip <;> simp [edgeSign]

lemma edgeSign_involutive (flip : Bool) (v : ℝ) :
    edgeSign flip (edgeSign flip v) = v := by
  cases flip <;> simp [edgeSign]

lemma edgeSign_xor (b₁ b₂ : Bool) (v : ℝ) :
    edgeSign b₁ (edgeSign b₂ v) = edgeSign (xor b₁ b₂) v := by
  cases b₁ <;> cases b₂ <;> simp [edgeSign]

/-- Perturbation bound for `Finset.sup'` over `ℝ`. -/
lemma abs_sup'_sub_sup'_le {α : Type*} {s : Finset α} (hs : s.Nonempty)
    {f g : α → ℝ} {B : ℝ} (h : ∀ a ∈ s, |f a - g a| ≤ B) :
    |s.sup' hs f - s.sup' hs g| ≤ B := by
  rw [abs_sub_le_iff]
  constructor
  · have hle : s.sup' hs f ≤ s.sup' hs g + B :=
      Finset.sup'_le hs f fun a ha => by
        have h1 : f a - g a ≤ B := (abs_sub_le_iff.mp (h a ha)).1
        have h2 : g a ≤ s.sup' hs g := Finset.le_sup' (f := g) ha
        linarith
    linarith
  · have hle : s.sup' hs g ≤ s.sup' hs f + B :=
      Finset.sup'_le hs g fun a ha => by
        have h1 : g a - f a ≤ B := (abs_sub_le_iff.mp (h a ha)).2
        have h2 : f a ≤ s.sup' hs f := Finset.le_sup' (f := f) ha
        linarith
    linarith

/-- One-step loss of an `ε_pol`-near-greedy choice with respect to an approximate score `g`
    within `B` of the true score `f`. -/
lemma sup'_sub_le_of_near_greedy {α : Type*} {s : Finset α} (hs : s.Nonempty)
    {f g : α → ℝ} {a₀ : α} (ha₀ : a₀ ∈ s) {B ε_pol : ℝ}
    (hfg : ∀ a ∈ s, |f a - g a| ≤ B)
    (hgreedy : ∀ a ∈ s, g a ≤ g a₀ + ε_pol) :
    0 ≤ s.sup' hs f - f a₀ ∧ s.sup' hs f - f a₀ ≤ 2 * B + ε_pol := by
  constructor
  · have := Finset.le_sup' (f := f) ha₀
    linarith
  · have hle : s.sup' hs f ≤ f a₀ + (2 * B + ε_pol) :=
      Finset.sup'_le hs f fun a ha => by
        have h1 : f a - g a ≤ B := (abs_sub_le_iff.mp (hfg a ha)).1
        have h2 : g a ≤ g a₀ + ε_pol := hgreedy a ha
        have h3 : g a₀ - f a₀ ≤ B := (abs_sub_le_iff.mp (hfg a₀ ha₀)).2
        linarith
    linarith

/-! ### 1. Discounted Zero-Sum Minimax Bellman Contraction & `ε → δ` Convergence -/

/-- A deterministic two-player zero-sum game with nonempty finite legal action sets and
    general turn-flip edges `opp` (allowing both alternating turns and same-side resets). -/
structure Game (S Act : Type*) where
  actions : S → Finset Act
  actions_nonempty : ∀ s, (actions s).Nonempty
  step : S → Act → S
  reward : S → Act → ℝ
  opp : S → Act → Bool
  γ : ℝ
  γ_nonneg : 0 ≤ γ

namespace Game

variable {S Act : Type*} (G : Game S Act)

/-- State-action backed-up value `Q_V(s, a)`. -/
def qValue (V : S → ℝ) (s : S) (a : Act) : ℝ :=
  G.reward s a + G.γ * edgeSign (G.opp s a) (V (G.step s a))

/-- Exact minimax Bellman operator `T V(s) = max_{a ∈ A(s)} Q_V(s, a)`. -/
def bellman (V : S → ℝ) (s : S) : ℝ :=
  (G.actions s).sup' (G.actions_nonempty s) (G.qValue V s)

/-- Policy evaluation Bellman operator `T^π`: controlled states play `π(s)`, while uncontrolled
    states (a best-responding opponent) maximize over all legal actions `A(s)`. -/
def policyBellman (controlled : S → Bool) (π : S → Act) (V : S → ℝ) (s : S) : ℝ :=
  if controlled s then G.qValue V s (π s) else G.bellman V s

lemma abs_qValue_sub (U V : S → ℝ) (s : S) (a : Act) :
    |G.qValue U s a - G.qValue V s a| = G.γ * |U (G.step s a) - V (G.step s a)| := by
  unfold qValue
  have hsub :
      (G.reward s a + G.γ * edgeSign (G.opp s a) (U (G.step s a))) -
      (G.reward s a + G.γ * edgeSign (G.opp s a) (V (G.step s a))) =
      G.γ * (edgeSign (G.opp s a) (U (G.step s a)) -
             edgeSign (G.opp s a) (V (G.step s a))) := by ring
  rw [hsub, abs_mul, abs_of_nonneg G.γ_nonneg, abs_edgeSign_sub]

/-- Pointwise `γ`-contraction of the minimax Bellman operator `T` (for arbitrary state space `S`). -/
theorem bellman_contraction_pointwise {U V : S → ℝ} {B : ℝ}
    (hUV : ∀ s, |U s - V s| ≤ B) :
    ∀ s, |G.bellman U s - G.bellman V s| ≤ G.γ * B := by
  intro s
  apply abs_sup'_sub_sup'_le (G.actions_nonempty s)
  intro a _
  rw [G.abs_qValue_sub]
  exact mul_le_mul_of_nonneg_left (hUV (G.step s a)) G.γ_nonneg

/-- Pointwise `γ`-contraction of the policy-vs-best-response operator `T^π`. -/
theorem policyBellman_contraction_pointwise (controlled : S → Bool) (π : S → Act)
    {U V : S → ℝ} {B : ℝ} (hUV : ∀ s, |U s - V s| ≤ B) :
    ∀ s, |G.policyBellman controlled π U s - G.policyBellman controlled π V s| ≤ G.γ * B := by
  intro s
  unfold policyBellman
  cases hc : controlled s
  · simpa using G.bellman_contraction_pointwise hUV s
  · simp only [↓reduceIte]
    rw [G.abs_qValue_sub]
    exact mul_le_mul_of_nonneg_left (hUV (G.step s (π s))) G.γ_nonneg

/-- Exact finite-`k` geometric error bound for approximate value iteration (arbitrary state space
    `S`, relative to any fixed point `V* = T V*`). -/
theorem approx_value_iter_pointwise_exact {Vstar : S → ℝ} {V : ℕ → S → ℝ} {D₀ ε : ℝ}
    (hγ1 : G.γ < 1)
    (hfix : G.bellman Vstar = Vstar)
    (hinit : ∀ s, |V 0 s - Vstar s| ≤ D₀)
    (hstep : ∀ k s, |V (k + 1) s - G.bellman (V k) s| ≤ ε) :
    ∀ k s, |V k s - Vstar s| ≤ G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ) := by
  intro k
  induction k with
  | zero =>
    intro s
    simpa using hinit s
  | succ k ih =>
    intro s
    have h1 : |V (k + 1) s - G.bellman (V k) s| ≤ ε := hstep k s
    have h2 : |G.bellman (V k) s - G.bellman Vstar s| ≤
        G.γ * (G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ)) :=
      G.bellman_contraction_pointwise ih s
    have htri : |V (k + 1) s - Vstar s| ≤
        |V (k + 1) s - G.bellman (V k) s| + |G.bellman (V k) s - G.bellman Vstar s| := by
      have hVstar : G.bellman Vstar s = Vstar s := congrFun hfix s
      rw [hVstar]
      exact abs_sub_le (V (k + 1) s) (G.bellman (V k) s) (Vstar s)
    have h1mg : 1 - G.γ ≠ 0 := by linarith
    have halg :
        ε + G.γ * (G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ)) =
        G.γ ^ (k + 1) * D₀ + ε * (1 - G.γ ^ (k + 1)) / (1 - G.γ) := by
      field_simp [h1mg]
      ring
    linarith

/-- Pointwise asymptotic-form error bound for approximate value iteration (arbitrary state space
    `S`). -/
theorem approx_value_iter_pointwise {Vstar : S → ℝ} {V : ℕ → S → ℝ} {D₀ ε : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε)
    (hfix : G.bellman Vstar = Vstar)
    (hinit : ∀ s, |V 0 s - Vstar s| ≤ D₀)
    (hstep : ∀ k s, |V (k + 1) s - G.bellman (V k) s| ≤ ε) :
    ∀ k s, |V k s - Vstar s| ≤ G.γ ^ k * D₀ + ε / (1 - G.γ) := by
  intro k s
  have hex := G.approx_value_iter_pointwise_exact hγ1 hfix hinit hstep k s
  have hpow : 0 ≤ G.γ ^ k := pow_nonneg G.γ_nonneg k
  have h1mg : 0 < 1 - G.γ := by linarith
  have hdiv : ε * (1 - G.γ ^ k) / (1 - G.γ) ≤ ε / (1 - G.γ) := by
    apply div_le_div_of_nonneg_right _ h1mg.le
    nlinarith
  linarith

section FiniteState

variable [Fintype S]

/-- On a finite state space `S`, `G.bellman` is a `ContractingWith ⟨γ, _⟩` map in the sup-norm
    on `S → ℝ`. -/
theorem bellman_contracting (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ G.bellman := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.bellman U - G.bellman V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro s
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.bellman_contraction_pointwise hbound s

/-- Unique optimal minimax value function `V*` obtained via Banach's fixed-point theorem. -/
noncomputable def optimalValue (hγ1 : G.γ < 1) : S → ℝ :=
  (G.bellman_contracting hγ1).fixedPoint G.bellman

theorem optimalValue_isFixedPt (hγ1 : G.γ < 1) :
    G.bellman (G.optimalValue hγ1) = G.optimalValue hγ1 :=
  (G.bellman_contracting hγ1).fixedPoint_isFixedPt

theorem optimalValue_unique (hγ1 : G.γ < 1) {V : S → ℝ} (hV : G.bellman V = V) :
    V = G.optimalValue hγ1 :=
  (G.bellman_contracting hγ1).fixedPoint_unique hV

/-- On a finite state space `S`, `G.policyBellman controlled π` is a `γ`-contraction in sup-norm. -/
theorem policyBellman_contracting (controlled : S → Bool) (π : S → Act) (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ (G.policyBellman controlled π) := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.policyBellman controlled π U - G.policyBellman controlled π V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro s
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.policyBellman_contraction_pointwise controlled π hbound s

/-- Unique value function `V^π` of policy `π` played on `controlled` states against a
    best-responding opponent on uncontrolled states. -/
noncomputable def policyValue (controlled : S → Bool) (π : S → Act) (hγ1 : G.γ < 1) : S → ℝ :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint (G.policyBellman controlled π)

theorem policyValue_isFixedPt (controlled : S → Bool) (π : S → Act) (hγ1 : G.γ < 1) :
    G.policyBellman controlled π (G.policyValue controlled π hγ1) =
      G.policyValue controlled π hγ1 :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint_isFixedPt

theorem policyValue_unique (controlled : S → Bool) (π : S → Act) (hγ1 : G.γ < 1)
    {V : S → ℝ} (hV : G.policyBellman controlled π V = V) :
    V = G.policyValue controlled π hγ1 :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint_unique hV

/-- Theorem 1A (Sup-norm Value Convergence): under per-generation approximation + search error
    `≤ ε`, approximate value iteration satisfies
    `‖V_k - V*‖ ≤ γ^k * ‖V_0 - V*‖ + ε / (1 - γ)`. -/
theorem approx_value_iter_bound {V : ℕ → S → ℝ} {ε : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε)
    (hstep : ∀ k s, |V (k + 1) s - G.bellman (V k) s| ≤ ε) (k : ℕ) :
    ‖V k - G.optimalValue hγ1‖ ≤
      G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + ε / (1 - G.γ) := by
  have h1mg : 0 < 1 - G.γ := by linarith
  have hnonneg : 0 ≤ G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + ε / (1 - G.γ) :=
    add_nonneg (mul_nonneg (pow_nonneg G.γ_nonneg k) (norm_nonneg _))
      (div_nonneg hε h1mg.le)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro s
  have hinit : ∀ x, |V 0 x - G.optimalValue hγ1 x| ≤ ‖V 0 - G.optimalValue hγ1‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (V 0 - G.optimalValue hγ1) x
  simpa [Real.norm_eq_abs] using
    G.approx_value_iter_pointwise hγ1 hε (G.optimalValue_isFixedPt hγ1) hinit hstep k s

/-- Theorem 1A (NN Universal Approximator + Full-Support Search Decomposition):
    if at every generation `k`, search evaluates every legal action `a ∈ A(s)` to within
    `ε_search` of `Q_{V_k}(s, a)` and the neural net fits the resulting target to within `ε_nn`
    across all states, then `‖V_k - V*‖ ≤ γ^k * ‖V_0 - V*‖ + (ε_nn + ε_search) / (1 - γ)`. -/
theorem approx_value_iter_from_search_and_nn
    {V : ℕ → S → ℝ} {Q_search : ℕ → S → Act → ℝ} {ε_nn ε_search : ℝ}
    (hγ1 : G.γ < 1) (hε_nn : 0 ≤ ε_nn) (hε_search : 0 ≤ ε_search)
    (hsearch : ∀ k s, ∀ a ∈ G.actions s, |Q_search k s a - G.qValue (V k) s a| ≤ ε_search)
    (hnn : ∀ k s,
      |V (k + 1) s - (G.actions s).sup' (G.actions_nonempty s) (Q_search k s)| ≤ ε_nn)
    (k : ℕ) :
    ‖V k - G.optimalValue hγ1‖ ≤
      G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + (ε_nn + ε_search) / (1 - G.γ) := by
  refine G.approx_value_iter_bound hγ1 (add_nonneg hε_nn hε_search) ?_ k
  intro j s
  have ht1 := hnn j s
  have ht2 : |(G.actions s).sup' (G.actions_nonempty s) (Q_search j s) - G.bellman (V j) s| ≤
      ε_search :=
    abs_sup'_sub_sup'_le (G.actions_nonempty s) (hsearch j s)
  have htri := abs_sub_le (V (j + 1) s)
    ((G.actions s).sup' (G.actions_nonempty s) (Q_search j s)) (G.bellman (V j) s)
  linarith

/-- Theorem 1B (Greedy / Near-Greedy Policy Suboptimality against a Best-Responding Opponent):
    if `‖V_hat - V*‖ ≤ η` and `π` is `ε_pol`-near-greedy w.r.t. `Q_{V_hat}` on every controlled
    state, then `‖V* - V^π‖ ≤ (2 * γ * η + ε_pol) / (1 - γ)`. -/
theorem greedy_policy_suboptimality
    (controlled : S → Bool) (π : S → Act) {V_hat : S → ℝ} {η ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hη : 0 ≤ η) (hε_pol : 0 ≤ ε_pol)
    (hV : ‖V_hat - G.optimalValue hγ1‖ ≤ η)
    (hlegal : ∀ s, controlled s = true → π s ∈ G.actions s)
    (hgreedy : ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, G.qValue V_hat s a ≤ G.qValue V_hat s (π s) + ε_pol) :
    ‖G.optimalValue hγ1 - G.policyValue controlled π hγ1‖ ≤
      (2 * G.γ * η + ε_pol) / (1 - G.γ) := by
  set Vstar := G.optimalValue hγ1
  set Vpi := G.policyValue controlled π hγ1
  have h1mg : 0 < 1 - G.γ := by linarith
  have hstep_bound : ∀ s, |Vstar s - Vpi s| ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    intro s
    have hVstar_eq : Vstar s = G.bellman Vstar s :=
      (congrFun (G.optimalValue_isFixedPt hγ1) s).symm
    have hVpi_eq : Vpi s = G.policyBellman controlled π Vpi s :=
      (congrFun (G.policyValue_isFixedPt controlled π hγ1) s).symm
    rw [hVstar_eq, hVpi_eq]
    have htri := abs_sub_le (G.bellman Vstar s) (G.policyBellman controlled π Vstar s)
      (G.policyBellman controlled π Vpi s)
    have hdiff_bound : ∀ x, |Vstar x - Vpi x| ≤ ‖Vstar - Vpi‖ := fun x => by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm (Vstar - Vpi) x
    have hcontr : |G.policyBellman controlled π Vstar s - G.policyBellman controlled π Vpi s| ≤
        G.γ * ‖Vstar - Vpi‖ :=
      G.policyBellman_contraction_pointwise controlled π hdiff_bound s
    have hone : |G.bellman Vstar s - G.policyBellman controlled π Vstar s| ≤
        2 * G.γ * η + ε_pol := by
      unfold policyBellman
      cases hc : controlled s
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        nlinarith [G.γ_nonneg]
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions s, |G.qValue Vstar s a - G.qValue V_hat s a| ≤ G.γ * η := by
          intro a _
          rw [G.abs_qValue_sub]
          have hx : |Vstar (G.step s a) - V_hat (G.step s a)| ≤ η := by
            rw [abs_sub_comm]
            have h1 : |V_hat (G.step s a) - Vstar (G.step s a)| ≤ ‖V_hat - Vstar‖ := by
              simpa [Real.norm_eq_abs] using norm_le_pi_norm (V_hat - Vstar) (G.step s a)
            linarith
          exact mul_le_mul_of_nonneg_left hx G.γ_nonneg
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty s) (hlegal s hc)
          hqdiff (hgreedy s hc)
        unfold bellman
        rw [abs_of_nonneg hloss.1]
        linarith [hloss.2]
    linarith
  have hnorm_le : ‖Vstar - Vpi‖ ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    have hnonneg : 0 ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
      nlinarith [G.γ_nonneg, norm_nonneg (Vstar - Vpi)]
    rw [pi_norm_le_iff_of_nonneg hnonneg]
    intro s
    simpa [Real.norm_eq_abs] using hstep_bound s
  have hrearr : (1 - G.γ) * ‖Vstar - Vpi‖ ≤ 2 * G.γ * η + ε_pol := by linarith
  exact (le_div_iff₀ h1mg).mpr (by linarith)

/-- End-to-end finite-generation `ε → δ` strategy suboptimality for approximate value iteration:
    `‖V* - V^{π_k}‖ ≤ (2 * γ^(k+1) * ‖V_0 - V*‖) / (1 - γ) + (2 * γ * ε) / (1 - γ)^2 + ε_pol / (1 - γ)`. -/
theorem approx_vi_greedy_suboptimality
    (controlled : S → Bool) {V : ℕ → S → ℝ} {π : ℕ → S → Act} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hstep : ∀ k s, |V (k + 1) s - G.bellman (V k) s| ≤ ε)
    (hlegal : ∀ k s, controlled s = true → π k s ∈ G.actions s)
    (hgreedy : ∀ k s, controlled s = true →
      ∀ a ∈ G.actions s, G.qValue (V k) s a ≤ G.qValue (V k) s (π k s) + ε_pol)
    (k : ℕ) :
    ‖G.optimalValue hγ1 - G.policyValue controlled (π k) hγ1‖ ≤
      (2 * G.γ ^ (k + 1) * ‖V 0 - G.optimalValue hγ1‖) / (1 - G.γ) +
      (2 * G.γ * ε) / (1 - G.γ) ^ 2 +
      ε_pol / (1 - G.γ) := by
  have h1mg : 0 < 1 - G.γ := by linarith
  have h1mg_ne : 1 - G.γ ≠ 0 := h1mg.ne'
  set η := G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + ε / (1 - G.γ)
  have hη : 0 ≤ η := add_nonneg (mul_nonneg (pow_nonneg G.γ_nonneg k) (norm_nonneg _))
    (div_nonneg hε h1mg.le)
  have hVk : ‖V k - G.optimalValue hγ1‖ ≤ η := G.approx_value_iter_bound hγ1 hε hstep k
  have hsub := G.greedy_policy_suboptimality controlled (π k) hγ1 hη hε_pol hVk
    (hlegal k) (hgreedy k)
  have halg :
      (2 * G.γ * η + ε_pol) / (1 - G.γ) =
      (2 * G.γ ^ (k + 1) * ‖V 0 - G.optimalValue hγ1‖) / (1 - G.γ) +
      (2 * G.γ * ε) / (1 - G.γ) ^ 2 +
      ε_pol / (1 - G.γ) := by
    simp only [η]
    field_simp [h1mg_ne]
    ring
  linarith

/-- Explicit asymptotic `ε → δ` convergence: for any tolerance `τ > 0`, after finitely many
    training generations `K`, the greedy policy `π_k` achieves
    `‖V* - V^{π_k}‖ ≤ (2 * γ * ε) / (1 - γ)^2 + ε_pol / (1 - γ) + τ`. -/
theorem approx_vi_asymptotic_suboptimality
    (controlled : S → Bool) {V : ℕ → S → ℝ} {π : ℕ → S → Act} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hstep : ∀ k s, |V (k + 1) s - G.bellman (V k) s| ≤ ε)
    (hlegal : ∀ k s, controlled s = true → π k s ∈ G.actions s)
    (hgreedy : ∀ k s, controlled s = true →
      ∀ a ∈ G.actions s, G.qValue (V k) s a ≤ G.qValue (V k) s (π k s) + ε_pol)
    {τ : ℝ} (hτ : 0 < τ) :
    ∃ K : ℕ, ∀ k ≥ K,
      ‖G.optimalValue hγ1 - G.policyValue controlled (π k) hγ1‖ ≤
        (2 * G.γ * ε) / (1 - G.γ) ^ 2 + ε_pol / (1 - G.γ) + τ := by
  have h1mg : 0 < 1 - G.γ := by linarith
  set D₀ := ‖V 0 - G.optimalValue hγ1‖
  by_cases hD : D₀ = 0
  · refine ⟨0, fun k _ => ?_⟩
    have h := G.approx_vi_greedy_suboptimality controlled hγ1 hε hε_pol hstep hlegal hgreedy k
    have hz : (2 * G.γ ^ (k + 1) * D₀) / (1 - G.γ) = 0 := by rw [hD]; ring
    linarith
  · have hDpos : 0 < D₀ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hD)
    have htarget_pos : 0 < τ * (1 - G.γ) / (2 * D₀) := by positivity
    obtain ⟨K, hK⟩ := exists_pow_lt_of_lt_one htarget_pos hγ1
    refine ⟨K, fun k hk => ?_⟩
    have h := G.approx_vi_greedy_suboptimality controlled hγ1 hε hε_pol hstep hlegal hgreedy k
    have hpow_le : G.γ ^ (k + 1) ≤ G.γ ^ K :=
      pow_le_pow_of_le_one G.γ_nonneg hγ1.le (by omega)
    have hpow_lt : G.γ ^ (k + 1) < τ * (1 - G.γ) / (2 * D₀) := lt_of_le_of_lt hpow_le hK
    have hterm : (2 * G.γ ^ (k + 1) * D₀) / (1 - G.γ) ≤ τ := by
      rw [div_le_iff₀ h1mg]
      have hmul : G.γ ^ (k + 1) * (2 * D₀) < τ * (1 - G.γ) := by
        exact (lt_div_iff₀ (by positivity : (0 : ℝ) < 2 * D₀)).mp hpow_lt
      linarith
    linarith

/-- Theorem 1B-ii (1-Step Bellman Lookahead / Q-Approximator Greedy Suboptimality):
    if `Q_hat` approximates the exact optimal Q-values `Q_{V*}` within `ε` on all legal actions,
    then an `ε_pol`-near-greedy policy satisfies `‖V* - V^π‖ ≤ (2 * ε + ε_pol) / (1 - γ)`
    (in particular `2 * ε / (1 - γ)` for exact greedy `ε_pol = 0`). -/
theorem lookahead_greedy_suboptimality
    (controlled : S → Bool) (π : S → Act) {Q_hat : S → Act → ℝ} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hQ : ∀ s, ∀ a ∈ G.actions s, |Q_hat s a - G.qValue (G.optimalValue hγ1) s a| ≤ ε)
    (hlegal : ∀ s, controlled s = true → π s ∈ G.actions s)
    (hgreedy : ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, Q_hat s a ≤ Q_hat s (π s) + ε_pol) :
    ‖G.optimalValue hγ1 - G.policyValue controlled π hγ1‖ ≤
      (2 * ε + ε_pol) / (1 - G.γ) := by
  set Vstar := G.optimalValue hγ1
  set Vpi := G.policyValue controlled π hγ1
  have h1mg : 0 < 1 - G.γ := by linarith
  have hstep_bound : ∀ s, |Vstar s - Vpi s| ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    intro s
    have hVstar_eq : Vstar s = G.bellman Vstar s :=
      (congrFun (G.optimalValue_isFixedPt hγ1) s).symm
    have hVpi_eq : Vpi s = G.policyBellman controlled π Vpi s :=
      (congrFun (G.policyValue_isFixedPt controlled π hγ1) s).symm
    rw [hVstar_eq, hVpi_eq]
    have htri := abs_sub_le (G.bellman Vstar s) (G.policyBellman controlled π Vstar s)
      (G.policyBellman controlled π Vpi s)
    have hdiff_bound : ∀ x, |Vstar x - Vpi x| ≤ ‖Vstar - Vpi‖ := fun x => by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm (Vstar - Vpi) x
    have hcontr : |G.policyBellman controlled π Vstar s - G.policyBellman controlled π Vpi s| ≤
        G.γ * ‖Vstar - Vpi‖ :=
      G.policyBellman_contraction_pointwise controlled π hdiff_bound s
    have hone : |G.bellman Vstar s - G.policyBellman controlled π Vstar s| ≤
        2 * ε + ε_pol := by
      unfold policyBellman
      cases hc : controlled s
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        linarith
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions s, |G.qValue Vstar s a - Q_hat s a| ≤ ε := fun a ha => by
          rw [abs_sub_comm]
          exact hQ s a ha
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty s) (hlegal s hc)
          hqdiff (hgreedy s hc)
        unfold bellman
        rw [abs_of_nonneg hloss.1]
        exact hloss.2
    linarith
  have hnorm_le : ‖Vstar - Vpi‖ ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    have hnonneg : 0 ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
      nlinarith [G.γ_nonneg, norm_nonneg (Vstar - Vpi)]
    rw [pi_norm_le_iff_of_nonneg hnonneg]
    intro s
    simpa [Real.norm_eq_abs] using hstep_bound s
  have hrearr : (1 - G.γ) * ‖Vstar - Vpi‖ ≤ 2 * ε + ε_pol := by linarith
  exact (le_div_iff₀ h1mg).mpr (by linarith)

/-- Sign / dominance property of two-player zero-sum exploitability:
    whenever `opp` matches a side assignment `isHero : S → Bool` (so `opp s a = true` iff
    control changes sides, allowing arbitrary mid-turn same-side resets), fixing Hero's policy
    `π` against a best-responding opponent can never exceed the minimax value `V*` at Hero
    states (`V^π(s) ≤ V*(s)`) and can only help Opponent at Opponent states (`V*(s) ≤ V^π(s)`). -/
theorem policyValue_le_optimalValue_of_consistent
    (isHero : S → Bool) (π : S → Act) (hγ1 : G.γ < 1)
    (hconsistent : ∀ s a, G.opp s a = (isHero (G.step s a) != isHero s))
    (hlegal : ∀ s, isHero s = true → π s ∈ G.actions s) :
    (∀ s, isHero s = true → G.policyValue isHero π hγ1 s ≤ G.optimalValue hγ1 s) ∧
    (∀ s, isHero s = false → G.optimalValue hγ1 s ≤ G.policyValue isHero π hγ1 s) := by
  -- View both operators in Hero's perspective: W(s) = +V(s) if Hero, -V(s) if Opponent.
  let toHero : (S → ℝ) → (S → ℝ) := fun V s => edgeSign (!isHero s) (V s)
  have hmono_q : ∀ {U V : S → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ s a, edgeSign (!isHero s) (G.qValue U s a) ≤ edgeSign (!isHero s) (G.qValue V s a) := by
    intro U V hUV s a
    have heq : ∀ W : S → ℝ,
        edgeSign (!isHero s) (G.qValue W s a) =
        edgeSign (!isHero s) (G.reward s a) + G.γ * toHero W (G.step s a) := by
      intro W
      unfold qValue
      cases hs : isHero s
      · simp only [Bool.not_false, edgeSign, ↓reduceIte, toHero]
        have hstep_eq : G.opp s a = isHero (G.step s a) := by
          rw [hconsistent s a, hs]; cases isHero (G.step s a) <;> rfl
        rw [hstep_eq]
        cases isHero (G.step s a) <;> simp <;> ring
      · simp only [Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte, toHero]
        have hstep_eq : G.opp s a = !isHero (G.step s a) := by
          rw [hconsistent s a, hs]; cases isHero (G.step s a) <;> rfl
        rw [hstep_eq]
    rw [heq U, heq V]
    have hmul := mul_le_mul_of_nonneg_left (hUV (G.step s a)) G.γ_nonneg
    linarith
  have hmono_Tpi : ∀ {U V : S → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ s, toHero (G.policyBellman isHero π U) s ≤ toHero (G.policyBellman isHero π V) s := by
    intro U V hUV s
    simp only [toHero, policyBellman]
    cases hs : isHero s
    · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, edgeSign, bellman]
      rw [neg_le_neg_iff]
      refine Finset.sup'_le (G.actions_nonempty s) _ fun a ha => ?_
      have hqa := hmono_q hUV s a
      simp only [hs, Bool.not_false, edgeSign, ↓reduceIte] at hqa
      have hsup : G.qValue U s a ≤ (G.actions s).sup' (G.actions_nonempty s) (G.qValue U s) :=
        Finset.le_sup' (f := G.qValue U s) ha
      linarith
    · simp only [Bool.not_true, ↓reduceIte]
      have hqa := hmono_q hUV s (π s)
      simpa [hs] using hqa
  have hstep_le : ∀ s,
      toHero (G.policyBellman isHero π (G.optimalValue hγ1)) s ≤
      toHero (G.optimalValue hγ1) s := by
    intro s
    have hfix : G.optimalValue hγ1 s = G.bellman (G.optimalValue hγ1) s :=
      (congrFun (G.optimalValue_isFixedPt hγ1) s).symm
    show edgeSign (!isHero s) (G.policyBellman isHero π (G.optimalValue hγ1) s) ≤
      edgeSign (!isHero s) (G.optimalValue hγ1 s)
    rw [hfix]
    unfold policyBellman
    cases hs : isHero s
    · simp
    · simp only [Bool.not_true, ↓reduceIte, edgeSign, Bool.false_eq_true, bellman]
      exact Finset.le_sup' (f := G.qValue (G.optimalValue hγ1) s) (hlegal s hs)
  have hiter : ∀ n s,
      toHero ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) s ≤
      toHero (G.optimalValue hγ1) s := by
    intro n
    induction n with
    | zero => intro s; exact le_rfl
    | succ n ih =>
      intro s
      rw [Function.iterate_succ_apply']
      exact (hmono_Tpi ih s).trans (hstep_le s)
  have htend := (G.policyBellman_contracting isHero π hγ1).tendsto_iterate_fixedPoint
    (G.optimalValue hγ1)
  have hmain : ∀ s, toHero (G.policyValue isHero π hγ1) s ≤ toHero (G.optimalValue hγ1) s := by
    intro s
    have htend_s : Filter.Tendsto
        (fun n => ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) s)
        Filter.atTop (nhds (G.policyValue isHero π hγ1 s)) :=
      (continuous_apply s).continuousAt.tendsto.comp htend
    have htend_hero : Filter.Tendsto
        (fun n => toHero ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) s)
        Filter.atTop (nhds (toHero (G.policyValue isHero π hγ1) s)) := by
      simp only [toHero, edgeSign]
      split_ifs
      · exact htend_s.neg
      · exact htend_s
    exact le_of_tendsto htend_hero (Filter.Eventually.of_forall fun n => hiter n s)
  constructor
  · intro s hs
    have h := hmain s
    simpa [toHero, hs, edgeSign] using h
  · intro s hs
    have h := hmain s
    simp only [toHero, hs, Bool.not_false, edgeSign, ↓reduceIte] at h
    linarith

end FiniteState

/-! ### 2. Finite-Horizon Exact `ε → δ` Bound & `d`-Stage Factored Lattice Turn Bound -/

/-- Exact finite-horizon minimax value function starting from terminal payoff `V_base`.
    Supports undiscounted games (`γ = 1`, e.g. Minions with `turn_cap = 70`). -/
def finiteHorizonOptimal (G : Game S Act) (V_base : S → ℝ) : ℕ → S → ℝ
  | 0 => V_base
  | h + 1 => G.bellman (finiteHorizonOptimal G V_base h)

/-- Exact finite-horizon value of a (possibly non-stationary) policy `π` played on `controlled`
    states against a best-responding opponent on uncontrolled states. -/
def finiteHorizonPolicyValue (G : Game S Act) (controlled : S → Bool) (V_base : S → ℝ)
    (π : ℕ → S → Act) : ℕ → S → ℝ
  | 0 => V_base
  | h + 1 => G.policyBellman controlled (π h) (finiteHorizonPolicyValue G controlled V_base π h)

/-- Theorem 2A-i (Finite-Horizon Value Error): for `γ ≤ 1` (including undiscounted `γ = 1`),
    if each horizon backup incurs approximation + search error `≤ ε`, then at horizon `h ≤ H`
    the value error is at most `h * ε`. -/
theorem finite_horizon_value_error {V_base : S → ℝ} {Vhat : ℕ → S → ℝ} {H : ℕ} {ε : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε)
    (h0 : ∀ s, Vhat 0 s = V_base s)
    (hstep : ∀ h < H, ∀ s, |Vhat (h + 1) s - G.bellman (Vhat h) s| ≤ ε) :
    ∀ h ≤ H, ∀ s, |Vhat h s - G.finiteHorizonOptimal V_base h s| ≤ (h : ℝ) * ε := by
  intro h
  induction h with
  | zero =>
    intro _ s
    simp [finiteHorizonOptimal, h0 s]
  | succ h ih =>
    intro hh s
    have hlt : h < H := Nat.lt_of_succ_le hh
    have ih' := ih (Nat.le_of_lt hlt)
    have h1 := hstep h hlt s
    have h2 := G.bellman_contraction_pointwise ih' s
    have hγ_le : G.γ * ((h : ℝ) * ε) ≤ (h : ℝ) * ε := by
      have hhe : 0 ≤ (h : ℝ) * ε := mul_nonneg (Nat.cast_nonneg h) hε
      nlinarith
    have htri := abs_sub_le (Vhat (h + 1) s) (G.bellman (Vhat h) s)
      (G.bellman (G.finiteHorizonOptimal V_base h) s)
    simp only [finiteHorizonOptimal, Nat.cast_succ]
    linarith

/-- Theorem 2A-ii (Finite-Horizon Greedy Strategy Suboptimality `δ ≤ 2 * H * ε`):
    if at each remaining horizon `h < H`, the turn evaluator `Qhat h` approximates the exact
    Q-value `Q_{V*_h}` within `ε` on all legal actions and `π h` is `ε_pol`-near-greedy w.r.t.
    `Qhat h`, then playing `π` against a best-responding opponent satisfies
    `|V*_h(s) - V^π_h(s)| ≤ h * (2 * ε + ε_pol)` (hence `δ ≤ 2 * H * ε` for exact greedy). -/
theorem finite_horizon_greedy_suboptimality
    (controlled : S → Bool) {V_base : S → ℝ} {Qhat : ℕ → S → Act → ℝ}
    {π : ℕ → S → Act} {H : ℕ} {ε ε_pol : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hQ : ∀ h < H, ∀ s, ∀ a ∈ G.actions s,
      |Qhat h s a - G.qValue (G.finiteHorizonOptimal V_base h) s a| ≤ ε)
    (hlegal : ∀ h < H, ∀ s, controlled s = true → π h s ∈ G.actions s)
    (hgreedy : ∀ h < H, ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, Qhat h s a ≤ Qhat h s (π h s) + ε_pol) :
    ∀ h ≤ H, ∀ s,
      |G.finiteHorizonOptimal V_base h s -
        G.finiteHorizonPolicyValue controlled V_base π h s| ≤
      (h : ℝ) * (2 * ε + ε_pol) := by
  intro h
  induction h with
  | zero =>
    intro _ s
    simp [finiteHorizonOptimal, finiteHorizonPolicyValue]
  | succ h ih =>
    intro hh s
    have hlt : h < H := Nat.lt_of_succ_le hh
    have ih' := ih (Nat.le_of_lt hlt)
    set Vstar_h := G.finiteHorizonOptimal V_base h
    set Vpi_h := G.finiteHorizonPolicyValue controlled V_base π h
    have hcontr : |G.policyBellman controlled (π h) Vstar_h s -
        G.policyBellman controlled (π h) Vpi_h s| ≤ G.γ * ((h : ℝ) * (2 * ε + ε_pol)) :=
      G.policyBellman_contraction_pointwise controlled (π h) ih' s
    have hγ_le : G.γ * ((h : ℝ) * (2 * ε + ε_pol)) ≤ (h : ℝ) * (2 * ε + ε_pol) := by
      have hnonneg : 0 ≤ (h : ℝ) * (2 * ε + ε_pol) := by positivity
      nlinarith
    have hone : |G.bellman Vstar_h s - G.policyBellman controlled (π h) Vstar_h s| ≤
        2 * ε + ε_pol := by
      unfold policyBellman
      cases hc : controlled s
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        linarith
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions s, |G.qValue Vstar_h s a - Qhat h s a| ≤ ε := fun a ha => by
          rw [abs_sub_comm]
          exact hQ h hlt s a ha
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty s)
          (hlegal h hlt s hc) hqdiff (hgreedy h hlt s hc)
        unfold bellman
        rw [abs_of_nonneg hloss.1]
        exact hloss.2
    have htri := abs_sub_le (G.bellman Vstar_h s)
      (G.policyBellman controlled (π h) Vstar_h s)
      (G.policyBellman controlled (π h) Vpi_h s)
    simp only [finiteHorizonOptimal, finiteHorizonPolicyValue, Nat.cast_succ]
    linarith

/-- Combined finite-horizon exact `ε → δ` bound at horizon `H`:
    (1) recursive approximate backups with per-turn error `≤ ε` have value error `≤ H * ε`, and
    (2) exact greedy play from per-turn Q-evaluations with error `≤ ε` has suboptimality
    `δ ≤ 2 * H * ε`. -/
theorem finite_horizon_approx_bound
    (controlled : S → Bool) {V_base : S → ℝ} {Vhat : ℕ → S → ℝ}
    {Qhat : ℕ → S → Act → ℝ} {π : ℕ → S → Act} {H : ℕ} {ε : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε)
    (h0 : ∀ s, Vhat 0 s = V_base s)
    (hstep : ∀ h < H, ∀ s, |Vhat (h + 1) s - G.bellman (Vhat h) s| ≤ ε)
    (hQ : ∀ h < H, ∀ s, ∀ a ∈ G.actions s,
      |Qhat h s a - G.qValue (G.finiteHorizonOptimal V_base h) s a| ≤ ε)
    (hlegal : ∀ h < H, ∀ s, controlled s = true → π h s ∈ G.actions s)
    (hgreedy : ∀ h < H, ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, Qhat h s a ≤ Qhat h s (π h s)) :
    (∀ s, |Vhat H s - G.finiteHorizonOptimal V_base H s| ≤ (H : ℝ) * ε) ∧
    (∀ s, |G.finiteHorizonOptimal V_base H s -
      G.finiteHorizonPolicyValue controlled V_base π H s| ≤ 2 * (H : ℝ) * ε) := by
  refine ⟨G.finite_horizon_value_error hγ1 hε h0 hstep H le_rfl, ?_⟩
  intro s
  have h := G.finite_horizon_greedy_suboptimality controlled hγ1 hε le_rfl hQ hlegal
    (fun k hk x hx a ha => by simpa using hgreedy k hk x hx a ha) H le_rfl s
  linarith

/-- Backward-DP corollary: if `π h` is exact-greedy with respect to the recursively accumulated
    approximate value function `Vhat h` (which has error `≤ h * ε`), the horizon-`H` policy
    suboptimality is bounded by `H * (H - 1) * ε` (summing `2 * h * ε` over `h = 0 .. H - 1`). -/
theorem finite_horizon_recursive_greedy_suboptimality
    (controlled : S → Bool) {V_base : S → ℝ} {Vhat : ℕ → S → ℝ} {π : ℕ → S → Act} {H : ℕ} {ε : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε)
    (h0 : ∀ s, Vhat 0 s = V_base s)
    (hstep : ∀ h < H, ∀ s, |Vhat (h + 1) s - G.bellman (Vhat h) s| ≤ ε)
    (hlegal : ∀ h < H, ∀ s, controlled s = true → π h s ∈ G.actions s)
    (hgreedy : ∀ h < H, ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, G.qValue (Vhat h) s a ≤ G.qValue (Vhat h) s (π h s)) :
    ∀ h ≤ H, ∀ s,
      |G.finiteHorizonOptimal V_base h s -
        G.finiteHorizonPolicyValue controlled V_base π h s| ≤
      (h : ℝ) * ((h : ℝ) - 1) * ε := by
  have hval := G.finite_horizon_value_error hγ1 hε h0 hstep
  intro h
  induction h with
  | zero =>
    intro _ s
    simp [finiteHorizonOptimal, finiteHorizonPolicyValue]
  | succ h ih =>
    intro hh s
    have hlt : h < H := Nat.lt_of_succ_le hh
    have ih' := ih (Nat.le_of_lt hlt)
    set Vstar_h := G.finiteHorizonOptimal V_base h
    set Vpi_h := G.finiteHorizonPolicyValue controlled V_base π h
    have hcontr : |G.policyBellman controlled (π h) Vstar_h s -
        G.policyBellman controlled (π h) Vpi_h s| ≤ G.γ * ((h : ℝ) * ((h : ℝ) - 1) * ε) :=
      G.policyBellman_contraction_pointwise controlled (π h) ih' s
    have hhh_nonneg : 0 ≤ (h : ℝ) * ((h : ℝ) - 1) * ε := by
      cases h with
      | zero => simp
      | succ m =>
        have : (0 : ℝ) ≤ ((m + 1 : ℕ) : ℝ) - 1 := by
          push_cast; linarith [Nat.cast_nonneg (α := ℝ) m]
        exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) this) hε
    have hγ_le : G.γ * ((h : ℝ) * ((h : ℝ) - 1) * ε) ≤ (h : ℝ) * ((h : ℝ) - 1) * ε := by
      nlinarith
    have hone : |G.bellman Vstar_h s - G.policyBellman controlled (π h) Vstar_h s| ≤
        2 * (h : ℝ) * ε := by
      unfold policyBellman
      cases hc : controlled s
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        positivity
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions s, |G.qValue Vstar_h s a - G.qValue (Vhat h) s a| ≤
            (h : ℝ) * ε := by
          intro a _
          rw [G.abs_qValue_sub, abs_sub_comm]
          have hv := hval h (Nat.le_of_lt hlt) (G.step s a)
          have hmul := mul_le_mul_of_nonneg_left hv G.γ_nonneg
          have hhe : 0 ≤ (h : ℝ) * ε := mul_nonneg (Nat.cast_nonneg h) hε
          nlinarith
        have hloss := sup'_sub_le_of_near_greedy (ε_pol := 0) (G.actions_nonempty s)
          (hlegal h hlt s hc) hqdiff (fun a ha => by simpa using hgreedy h hlt s hc a ha)
        unfold bellman
        rw [abs_of_nonneg hloss.1]
        linarith [hloss.2]
    have htri := abs_sub_le (G.bellman Vstar_h s)
      (G.policyBellman controlled (π h) Vstar_h s)
      (G.policyBellman controlled (π h) Vpi_h s)
    simp only [finiteHorizonOptimal, finiteHorizonPolicyValue, Nat.cast_succ]
    have halg : (h : ℝ) * ((h : ℝ) - 1) * ε + 2 * (h : ℝ) * ε =
        ((h : ℝ) + 1) * (((h : ℝ) + 1) - 1) * ε := by ring
    linarith

end Game

/-- Composition of `d` sequential stage Bellman operators (e.g., Minions' `d = 3` factored
    turn stages: `Fates → Moves → Spawns`). -/
def composeStages {S : Type*} (T_stage : ℕ → (S → ℝ) → (S → ℝ)) : ℕ → (S → ℝ) → (S → ℝ)
  | 0, V => V
  | j + 1, V => T_stage j (composeStages T_stage j V)

/-- Every `Game.bellman` with `γ ≤ 1` is non-expansive in sup-norm, so any finite-action stage
    (Fates, Moves, or Spawns) satisfies the non-expansiveness hypothesis of `factored_stage_error`. -/
lemma Game.bellman_nonexpansive {S Act : Type*} (G : Game S Act) (hγ1 : G.γ ≤ 1)
    {U V : S → ℝ} {B : ℝ} (hB : 0 ≤ B) (hUV : ∀ s, |U s - V s| ≤ B) :
    ∀ s, |G.bellman U s - G.bellman V s| ≤ B := by
  intro s
  have h := G.bellman_contraction_pointwise hUV s
  nlinarith

/-- Theorem 2B (`d`-Stage Factored Lattice Turn Bound):
    if a single game turn is factored into `d` sequential non-expansive micro-stages
    (`Fates → Moves → Spawns`, `d = 3`) and each stage evaluation incurs NN + search error
    `≤ ε_stage`, then the composed turn Bellman error is at most `d * ε_stage`. -/
theorem factored_stage_error {S : Type*}
    (T_stage : ℕ → (S → ℝ) → (S → ℝ)) (V : S → ℝ) (W : ℕ → S → ℝ) {d : ℕ} {ε_stage : ℝ}
    (hε : 0 ≤ ε_stage)
    (hnonexp : ∀ j < d, ∀ U₁ U₂ : S → ℝ, ∀ B ≥ 0,
      (∀ s, |U₁ s - U₂ s| ≤ B) → ∀ s, |T_stage j U₁ s - T_stage j U₂ s| ≤ B)
    (hW0 : ∀ s, W 0 s = V s)
    (hWstep : ∀ j < d, ∀ s, |W (j + 1) s - T_stage j (W j) s| ≤ ε_stage) :
    ∀ j ≤ d, ∀ s, |W j s - composeStages T_stage j V s| ≤ (j : ℝ) * ε_stage := by
  intro j
  induction j with
  | zero =>
    intro _ s
    simp [composeStages, hW0 s]
  | succ j ih =>
    intro hj s
    have hlt : j < d := Nat.lt_of_succ_le hj
    have ih' := ih (Nat.le_of_lt hlt)
    have h1 := hWstep j hlt s
    have h2 := hnonexp j hlt (W j) (composeStages T_stage j V) ((j : ℝ) * ε_stage)
      (mul_nonneg (Nat.cast_nonneg j) hε) ih' s
    have htri := abs_sub_le (W (j + 1) s) (T_stage j (W j) s)
      (T_stage j (composeStages T_stage j V) s)
    simp only [composeStages, Nat.cast_succ]
    linarith

/-- Corollary 2B (Horizon-`H`, `d`-Stage Factored Turn Bound):
    combining `factored_stage_error` (`ε_turn = d * ε_stage`) with `finite_horizon_approx_bound`
    over `H` turns yields value error `≤ H * d * ε_stage` and greedy strategy suboptimality
    `δ ≤ 2 * H * d * ε_stage` (for Minions' `d = 3` stages: `δ ≤ 6 * H * ε_stage`). -/
theorem factored_turn_horizon_suboptimality {S Act : Type*} (G : Game S Act)
    (controlled : S → Bool) {V_base : S → ℝ} {Vhat : ℕ → S → ℝ}
    {Qhat : ℕ → S → Act → ℝ} {π : ℕ → S → Act} {H d : ℕ} {ε_stage : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε_stage)
    (h0 : ∀ s, Vhat 0 s = V_base s)
    (hstep : ∀ h < H, ∀ s, |Vhat (h + 1) s - G.bellman (Vhat h) s| ≤ (d : ℝ) * ε_stage)
    (hQ : ∀ h < H, ∀ s, ∀ a ∈ G.actions s,
      |Qhat h s a - G.qValue (G.finiteHorizonOptimal V_base h) s a| ≤ (d : ℝ) * ε_stage)
    (hlegal : ∀ h < H, ∀ s, controlled s = true → π h s ∈ G.actions s)
    (hgreedy : ∀ h < H, ∀ s, controlled s = true →
      ∀ a ∈ G.actions s, Qhat h s a ≤ Qhat h s (π h s)) :
    (∀ s, |Vhat H s - G.finiteHorizonOptimal V_base H s| ≤
      (H : ℝ) * (d : ℝ) * ε_stage) ∧
    (∀ s, |G.finiteHorizonOptimal V_base H s -
      G.finiteHorizonPolicyValue controlled V_base π H s| ≤
      2 * (H : ℝ) * (d : ℝ) * ε_stage) := by
  have hε_turn : 0 ≤ (d : ℝ) * ε_stage := mul_nonneg (Nat.cast_nonneg d) hε
  have hmain := G.finite_horizon_approx_bound controlled hγ1 hε_turn h0 hstep hQ hlegal hgreedy
  constructor
  · intro s; have := hmain.1 s; linarith
  · intro s; have := hmain.2 s; linarith

/-! ### 3. PUCT Finite-Budget Exploration Floor Guarantee -/

/-- Exact PUCT selection score: `Q + c_puct * P * √N / (1 + n)`. -/
noncomputable def puctScore (q p c_puct : ℝ) (N n : ℕ) : ℝ :=
  q + c_puct * p * Real.sqrt (N : ℝ) / (1 + (n : ℝ))

/-- Visit count of action `a` after `t` selections in trajectory `sel : ℕ → Act`. -/
def visitCount {Act : Type*} [DecidableEq Act] (sel : ℕ → Act) : ℕ → Act → ℕ
  | 0, _ => 0
  | t + 1, a => visitCount sel t a + if sel t = a then 1 else 0

lemma visitCount_mono {Act : Type*} [DecidableEq Act] (sel : ℕ → Act) (a : Act)
    {t₁ t₂ : ℕ} (h : t₁ ≤ t₂) :
    visitCount sel t₁ a ≤ visitCount sel t₂ a := by
  induction h with
  | refl => exact le_rfl
  | step _ ih =>
    simp only [visitCount]
    omega

lemma sum_visitCount {Act : Type*} [DecidableEq Act] {A : Finset Act}
    (sel : ℕ → Act) (hmem : ∀ t, sel t ∈ A) (t : ℕ) :
    ∑ a ∈ A, visitCount sel t a = t := by
  induction t with
  | zero => simp [visitCount]
  | succ t ih =>
    simp only [visitCount, Finset.sum_add_distrib, ih]
    have hsum : (∑ a ∈ A, if sel t = a then 1 else 0) = 1 := by
      simp [Finset.sum_ite_eq, hmem t]
    omega

lemma exists_last_visit {Act : Type*} [DecidableEq Act] (sel : ℕ → Act) (b : Act)
    {t₀ T : ℕ} (hle : t₀ ≤ T) (hlt : visitCount sel t₀ b < visitCount sel T b) :
    ∃ t, t₀ ≤ t ∧ t < T ∧ sel t = b ∧ visitCount sel T b = visitCount sel t b + 1 := by
  induction T with
  | zero =>
    have : t₀ = 0 := by omega
    subst this
    omega
  | succ T ih =>
    by_cases hsel : sel T = b
    · have ht0 : t₀ ≤ T := by
        by_contra hgt
        have : t₀ = T + 1 := by omega
        subst this
        omega
      refine ⟨T, ht0, Nat.lt_succ_self T, hsel, ?_⟩
      simp [visitCount, hsel]
    · have hveq : visitCount sel (T + 1) b = visitCount sel T b := by
        simp [visitCount, hsel]
      have ht0 : t₀ ≤ T := by
        by_contra hgt
        have : t₀ = T + 1 := by omega
        subst this
        omega
      rw [hveq] at hlt
      obtain ⟨t, ht1, ht2, ht3, ht4⟩ := ih ht0 hlt
      exact ⟨t, ht1, Nat.lt_succ_of_lt ht2, ht3, by rw [hveq, ht4]⟩

/-- Single-step dominance lemma: once `2 * Δ < c_puct * p_min * √t`, an unvisited action `a`
    (`n_a = 0`, `P(a) ≥ p_min`) strictly beats any action `b` whose visit count satisfies
    `1 + n_b ≥ 2 * P(b) / p_min`. -/
lemma puct_unvisited_beats_saturated
    {qa qb pa pb c_puct p_min Δ : ℝ} {t nb : ℕ}
    (hc : 0 < c_puct) (hp_min : 0 < p_min) (ht : 0 < t)
    (hpa : p_min ≤ pa) (hQ : qb - qa ≤ Δ)
    (ht_large : 2 * Δ < c_puct * p_min * Real.sqrt (t : ℝ))
    (hsat : 2 * pb / p_min ≤ 1 + (nb : ℝ)) :
    puctScore qb pb c_puct t nb < puctScore qa pa c_puct t 0 := by
  unfold puctScore
  have hsqrt_pos : 0 < Real.sqrt (t : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr ht)
  have hnb_pos : (0 : ℝ) < 1 + (nb : ℝ) := by positivity
  have hpb_bound : pb / (1 + (nb : ℝ)) ≤ p_min / 2 := by
    rw [div_le_div_iff₀ hnb_pos (by norm_num : (0 : ℝ) < 2)]
    have hmul := (div_le_iff₀ hp_min).mp hsat
    linarith
  have hbonus_b : c_puct * pb * Real.sqrt (t : ℝ) / (1 + (nb : ℝ)) ≤
      c_puct * (p_min / 2) * Real.sqrt (t : ℝ) := by
    have h1 : c_puct * pb * Real.sqrt (t : ℝ) / (1 + (nb : ℝ)) =
        c_puct * Real.sqrt (t : ℝ) * (pb / (1 + (nb : ℝ))) := by ring
    have h2 : c_puct * (p_min / 2) * Real.sqrt (t : ℝ) =
        c_puct * Real.sqrt (t : ℝ) * (p_min / 2) := by ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left hpb_bound (mul_nonneg hc.le hsqrt_pos.le)
  have hbonus_a : c_puct * p_min * Real.sqrt (t : ℝ) ≤
      c_puct * pa * Real.sqrt (t : ℝ) / (1 + ((0 : ℕ) : ℝ)) := by
    simp only [Nat.cast_zero, add_zero, div_one]
    have h1 : c_puct * p_min * Real.sqrt (t : ℝ) = (c_puct * Real.sqrt (t : ℝ)) * p_min := by ring
    have h2 : c_puct * pa * Real.sqrt (t : ℝ) = (c_puct * Real.sqrt (t : ℝ)) * pa := by ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left hpa (mul_nonneg hc.le hsqrt_pos.le)
  linarith

/-- Theorem 3 (PUCT Finite-Budget Exploration Floor Guarantee for a Single Action):
    if action `a ∈ A` has positive prior `P(a) ≥ p_min > 0` (with `P ≥ 0`, `∑_{b ∈ A} P(b) ≤ 1`),
    bounded Q-value spread `Q_t(b) - Q_t(a) ≤ Δ` across all steps `t`, and `c_puct > 0`, then
    for any total simulation budget
    `T > (2 * Δ / (c_puct * p_min))^2 + 1 + 2 * (1 - p_min) / p_min`,
    PUCT MUST visit action `a` at least once (`1 ≤ visitCount sel T a`). -/
theorem puct_visits_action {Act : Type*} [DecidableEq Act]
    {A : Finset Act} {P : Act → ℝ} {Q : ℕ → Act → ℝ} {sel : ℕ → Act}
    {c_puct p_min Δ : ℝ} {T : ℕ} {a : Act}
    (ha : a ∈ A)
    (hmem : ∀ t, sel t ∈ A)
    (hpuct : ∀ t, ∀ x ∈ A,
      puctScore (Q t x) (P x) c_puct t (visitCount sel t x) ≤
      puctScore (Q t (sel t)) (P (sel t)) c_puct t (visitCount sel t (sel t)))
    (hc : 0 < c_puct) (hp_min : 0 < p_min) (hΔ : 0 ≤ Δ)
    (hP_nonneg : ∀ b ∈ A, 0 ≤ P b)
    (hP_sum : ∑ b ∈ A, P b ≤ 1)
    (hPa : p_min ≤ P a)
    (hQ : ∀ t, ∀ b ∈ A, Q t b - Q t a ≤ Δ)
    (hT : (2 * Δ / (c_puct * p_min)) ^ 2 + 1 + 2 * (1 - p_min) / p_min < (T : ℝ)) :
    1 ≤ visitCount sel T a := by
  by_contra hzero
  have hna_zero : visitCount sel T a = 0 := by omega
  -- Choose the burn-in threshold t₀ = ⌊(2Δ / (c_puct * p_min))²⌋ + 1 ≥ 1.
  set r : ℝ := 2 * Δ / (c_puct * p_min)
  have hr_nonneg : 0 ≤ r := div_nonneg (by linarith) (mul_nonneg hc.le hp_min.le)
  set t₀ : ℕ := Nat.floor (r ^ 2) + 1
  have ht₀_pos : 0 < t₀ := Nat.succ_pos _
  have hr2_lt : r ^ 2 < (t₀ : ℝ) := by
    simp only [t₀, Nat.cast_add, Nat.cast_one]
    exact Nat.lt_floor_add_one (r ^ 2)
  have ht₀_le : (t₀ : ℝ) ≤ r ^ 2 + 1 := by
    simp only [t₀, Nat.cast_add, Nat.cast_one]
    linarith [Nat.floor_le (sq_nonneg r)]
  have hp_min_le_one : p_min ≤ 1 := by
    have h1 : P a ≤ ∑ b ∈ A, P b :=
      Finset.single_le_sum (fun b hb => hP_nonneg b hb) ha
    linarith
  have htail_nonneg : 0 ≤ 2 * (1 - p_min) / p_min :=
    div_nonneg (by linarith) hp_min.le
  have ht₀_lt_T_real : (t₀ : ℝ) < (T : ℝ) := by linarith
  have ht₀_le_T : t₀ ≤ T := by
    exact_mod_cast ht₀_lt_T_real.le
  -- At every step t ≥ t₀, we have 2 * Δ < c_puct * p_min * √t.
  have ht_large : ∀ t, t₀ ≤ t → 2 * Δ < c_puct * p_min * Real.sqrt (t : ℝ) := by
    intro t ht
    have hr_lt_sqrt : r < Real.sqrt (t : ℝ) := by
      have h1 : r ^ 2 < (t : ℝ) := lt_of_lt_of_le hr2_lt (Nat.cast_le.mpr ht)
      have h2 := Real.sqrt_lt_sqrt (sq_nonneg r) h1
      rwa [Real.sqrt_sq hr_nonneg] at h2
    have hmul : r * (c_puct * p_min) < Real.sqrt (t : ℝ) * (c_puct * p_min) :=
      mul_lt_mul_of_pos_right hr_lt_sqrt (mul_pos hc hp_min)
    have hrc : r * (c_puct * p_min) = 2 * Δ := by
      simp only [r]
      field_simp [hc.ne', hp_min.ne']
    linarith
  -- Every action b ∈ A gains at most 2 * P(b) / p_min visits during [t₀, T).
  have hgain : ∀ b ∈ A,
      ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ)) ≤ 2 * P b / p_min := by
    intro b hb
    by_cases hinc : visitCount sel t₀ b < visitCount sel T b
    · obtain ⟨t, ht1, ht2, hsel, hlast⟩ := exists_last_visit sel b ht₀_le_T hinc
      -- At step t, action a is still unvisited and b beat a under PUCT.
      have hna_t : visitCount sel t a = 0 := by
        have hle := visitCount_mono sel a (Nat.le_of_lt ht2)
        omega
      have hbeat : puctScore (Q t a) (P a) c_puct t 0 ≤
          puctScore (Q t b) (P b) c_puct t (visitCount sel t b) := by
        have hp := hpuct t a ha
        rwa [hna_t, hsel] at hp
      have hunsat : 1 + (visitCount sel t b : ℝ) < 2 * P b / p_min := by
        by_contra hsat
        push Not at hsat
        have hstrict := puct_unvisited_beats_saturated hc hp_min
          (lt_of_lt_of_le ht₀_pos ht1) hPa (hQ t b hb) (ht_large t ht1) hsat
        linarith
      have hcast : (visitCount sel T b : ℝ) = 1 + (visitCount sel t b : ℝ) := by
        rw [hlast]; push_cast; ring
      have hnonneg : (0 : ℝ) ≤ (visitCount sel t₀ b : ℝ) := Nat.cast_nonneg _
      linarith
    · have hmono := visitCount_mono sel b ht₀_le_T
      have heq : visitCount sel T b = visitCount sel t₀ b := by omega
      rw [heq, sub_self]
      exact div_nonneg (by linarith [hP_nonneg b hb]) hp_min.le
  -- Action a itself gained 0 visits.
  have hgain_a : (visitCount sel T a : ℝ) - (visitCount sel t₀ a : ℝ) = 0 := by
    have hle := visitCount_mono sel a ht₀_le_T
    have hz : visitCount sel t₀ a = 0 := by omega
    simp [hna_zero, hz]
  -- Sum gains over A \ {a} and apply pigeonhole.
  have hsum_lhs :
      ∑ b ∈ A, ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ)) = (T : ℝ) - (t₀ : ℝ) := by
    rw [Finset.sum_sub_distrib]
    have hTsum : ∑ b ∈ A, (visitCount sel T b : ℝ) = (T : ℝ) := by
      exact_mod_cast sum_visitCount sel hmem T
    have ht0sum : ∑ b ∈ A, (visitCount sel t₀ b : ℝ) = (t₀ : ℝ) := by
      exact_mod_cast sum_visitCount sel hmem t₀
    rw [hTsum, ht0sum]
  have hsum_erase :
      ∑ b ∈ A, ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ)) =
      ∑ b ∈ A.erase a, ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ)) := by
    rw [← Finset.add_sum_erase _ _ ha, hgain_a, zero_add]
  have hsum_rhs :
      ∑ b ∈ A.erase a, ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ)) ≤
      2 * (1 - p_min) / p_min := by
    calc
      ∑ b ∈ A.erase a, ((visitCount sel T b : ℝ) - (visitCount sel t₀ b : ℝ))
          ≤ ∑ b ∈ A.erase a, (2 * P b / p_min) :=
            Finset.sum_le_sum fun b hb => hgain b (Finset.mem_of_mem_erase hb)
      _ = (2 / p_min) * ∑ b ∈ A.erase a, P b := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun b _ => by ring
      _ = (2 / p_min) * ((∑ b ∈ A, P b) - P a) := by
            rw [← Finset.add_sum_erase _ _ ha]; ring
      _ ≤ (2 / p_min) * (1 - p_min) := by
            apply mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (by norm_num) hp_min.le)
      _ = 2 * (1 - p_min) / p_min := by ring
  linarith

/-- Theorem 3 (Full-Support Exploration Under Positive Prior Floor):
    if EVERY legal action `a ∈ A` (including rare tactical actions like `MOVE_EXILE`) has prior
    `P(a) ≥ p_min > 0`, then any PUCT budget exceeding
    `(2 * Δ / (c_puct * p_min))^2 + 1 + 2 * (1 - p_min) / p_min`
    guarantees EVERY legal action is visited at least once. -/
theorem puct_visits_every_action {Act : Type*} [DecidableEq Act]
    {A : Finset Act} {P : Act → ℝ} {Q : ℕ → Act → ℝ} {sel : ℕ → Act}
    {c_puct p_min Δ : ℝ} {T : ℕ}
    (hmem : ∀ t, sel t ∈ A)
    (hpuct : ∀ t, ∀ x ∈ A,
      puctScore (Q t x) (P x) c_puct t (visitCount sel t x) ≤
      puctScore (Q t (sel t)) (P (sel t)) c_puct t (visitCount sel t (sel t)))
    (hc : 0 < c_puct) (hp_min : 0 < p_min) (hΔ : 0 ≤ Δ)
    (hP_sum : ∑ b ∈ A, P b ≤ 1)
    (hP_floor : ∀ a ∈ A, p_min ≤ P a)
    (hQ : ∀ t, ∀ a ∈ A, ∀ b ∈ A, Q t b - Q t a ≤ Δ)
    (hT : (2 * Δ / (c_puct * p_min)) ^ 2 + 1 + 2 * (1 - p_min) / p_min < (T : ℝ)) :
    ∀ a ∈ A, 1 ≤ visitCount sel T a := by
  intro a ha
  exact puct_visits_action ha hmem hpuct hc hp_min hΔ
    (fun b hb => le_trans hp_min.le (hP_floor b hb))
    hP_sum (hP_floor a ha) (fun t b hb => hQ t a ha b hb) hT

/-- Specialization of Theorem 3 to standard `[0, 1]`-bounded Q-values (`Δ = 1`), with the
    explicit threshold `T > 4 / (c_puct * p_min)^2 + 2 / p_min - 1`. -/
theorem puct_visits_every_action_unit {Act : Type*} [DecidableEq Act]
    {A : Finset Act} {P : Act → ℝ} {Q : ℕ → Act → ℝ} {sel : ℕ → Act}
    {c_puct p_min : ℝ} {T : ℕ}
    (hmem : ∀ t, sel t ∈ A)
    (hpuct : ∀ t, ∀ x ∈ A,
      puctScore (Q t x) (P x) c_puct t (visitCount sel t x) ≤
      puctScore (Q t (sel t)) (P (sel t)) c_puct t (visitCount sel t (sel t)))
    (hc : 0 < c_puct) (hp_min : 0 < p_min)
    (hP_sum : ∑ b ∈ A, P b ≤ 1)
    (hP_floor : ∀ a ∈ A, p_min ≤ P a)
    (hQ : ∀ t, ∀ x ∈ A, 0 ≤ Q t x ∧ Q t x ≤ 1)
    (hT : 4 / (c_puct * p_min) ^ 2 + 2 / p_min - 1 < (T : ℝ)) :
    ∀ a ∈ A, 1 ≤ visitCount sel T a := by
  refine puct_visits_every_action hmem hpuct hc hp_min (by norm_num : (0 : ℝ) ≤ 1)
    hP_sum hP_floor ?_ ?_
  · intro t a ha b hb
    linarith [(hQ t a ha).1, (hQ t b hb).2]
  · have heq :
        (2 * (1 : ℝ) / (c_puct * p_min)) ^ 2 + 1 + 2 * (1 - p_min) / p_min =
        4 / (c_puct * p_min) ^ 2 + 2 / p_min - 1 := by
      field_simp [hc.ne', hp_min.ne']
      ring
    linarith

/-! ### 4. Exploration Starvation Counterexample -/

/-- States of the 2-action starvation trap: decision state `root` and terminal absorbing `done`. -/
inductive TrapState
  | root
  | done
  deriving DecidableEq

instance : Fintype TrapState :=
  ⟨{TrapState.root, TrapState.done}, fun s => by cases s <;> simp⟩

/-- Actions of the 2-action starvation trap: suboptimal `stay` (value 0) vs optimal `exile` (1). -/
inductive TrapAct
  | stay
  | exile
  deriving DecidableEq

instance : Fintype TrapAct :=
  ⟨{TrapAct.stay, TrapAct.exile}, fun a => by cases a <;> simp⟩

/-- Concrete 2-action game where `exile` at `root` achieves reward `1` and `stay` achieves `0`. -/
def trapGame (γ : ℝ) (hγ : 0 ≤ γ) : Game TrapState TrapAct where
  actions _ := Finset.univ
  actions_nonempty _ := ⟨TrapAct.stay, Finset.mem_univ _⟩
  step _ _ := TrapState.done
  reward s a := match s, a with
    | TrapState.root, TrapAct.exile => 1
    | _, _ => 0
  opp _ _ := false
  γ := γ
  γ_nonneg := hγ

/-- Exact optimal value function of `trapGame`: `V*(root) = 1`, `V*(done) = 0`. -/
def trapOptimalValue : TrapState → ℝ
  | TrapState.root => 1
  | TrapState.done => 0

lemma trapOptimalValue_isFixedPt (γ : ℝ) (hγ : 0 ≤ γ) :
    (trapGame γ hγ).bellman trapOptimalValue = trapOptimalValue := by
  funext s
  cases s with
  | root =>
    unfold Game.bellman Game.qValue trapGame trapOptimalValue
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      cases a <;> simp [edgeSign]
    · have hmem : TrapAct.exile ∈ (Finset.univ : Finset TrapAct) := Finset.mem_univ _
      have hle := Finset.le_sup' (f := fun a =>
        (match TrapState.root, a with | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
        γ * edgeSign false 0) hmem
      have h1 : (1 : ℝ) =
          (match TrapState.root, TrapAct.exile with
            | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
          γ * edgeSign false 0 := by simp [edgeSign]
      exact h1.le.trans hle
  | done =>
    unfold Game.bellman Game.qValue trapGame trapOptimalValue
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      cases a <;> simp [edgeSign]
    · have hmem : TrapAct.stay ∈ (Finset.univ : Finset TrapAct) := Finset.mem_univ _
      have hle := Finset.le_sup' (f := fun a =>
        (match TrapState.done, a with | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
        γ * edgeSign false 0) hmem
      have h0 : (0 : ℝ) =
          (match TrapState.done, TrapAct.stay with
            | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
          γ * edgeSign false 0 := by simp [edgeSign]
      exact h0.le.trans hle

lemma trapGame_optimalValue_eq (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    (trapGame γ hγ).optimalValue hγ1 = trapOptimalValue :=
  ((trapGame γ hγ).optimalValue_unique hγ1 (trapOptimalValue_isFixedPt γ hγ)).symm

/-- Single-generation starvation lemma: in an `N`-simulation PUCT search at `root` where `stay`
    evaluates to `0` and unvisited `exile` has first-play urgency `Q_init < 0`, if
    `c_puct * P(exile) * √N < -Q_init` (which holds whenever `P(exile) = 0`, or whenever
    `P(exile) > 0` is starved below the budget threshold), then PUCT selects `stay` at EVERY
    step `t < N` and NEVER visits `exile`. -/
theorem trap_puct_never_visits_exile
    {P : TrapAct → ℝ} {Q : ℕ → TrapAct → ℝ} {sel : ℕ → TrapAct}
    {c_puct Q_init : ℝ} {N : ℕ}
    (hc : 0 ≤ c_puct)
    (hP_stay : 0 ≤ P TrapAct.stay)
    (hP_exile : 0 ≤ P TrapAct.exile)
    (hstarve : c_puct * P TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init)
    (hQ_stay : ∀ t < N, Q t TrapAct.stay = 0)
    (hQ_exile : ∀ t < N, visitCount sel t TrapAct.exile = 0 → Q t TrapAct.exile = Q_init)
    (hpuct : ∀ t < N, ∀ x : TrapAct,
      puctScore (Q t x) (P x) c_puct t (visitCount sel t x) ≤
      puctScore (Q t (sel t)) (P (sel t)) c_puct t (visitCount sel t (sel t))) :
    (∀ t < N, sel t = TrapAct.stay) ∧
    visitCount sel N TrapAct.exile = 0 ∧
    visitCount sel N TrapAct.stay = N := by
  have hprefix : ∀ t ≤ N, visitCount sel t TrapAct.exile = 0 ∧ visitCount sel t TrapAct.stay = t := by
    intro t
    induction t with
    | zero => intro _; simp [visitCount]
    | succ t ih =>
      intro ht
      have hlt : t < N := Nat.lt_of_succ_le ht
      obtain ⟨hex0, hst_t⟩ := ih (Nat.le_of_lt hlt)
      have hsel_stay : sel t = TrapAct.stay := by
        cases hcur : sel t with
        | stay => rfl
        | exile =>
          have hbeat := hpuct t hlt TrapAct.stay
          rw [hcur, hQ_stay t hlt, hQ_exile t hlt hex0, hex0] at hbeat
          unfold puctScore at hbeat
          have hsqrt_le : Real.sqrt (t : ℝ) ≤ Real.sqrt (N : ℝ) :=
            Real.sqrt_le_sqrt (Nat.cast_le.mpr (Nat.le_of_lt hlt))
          have hstay_nonneg :
              0 ≤ 0 + c_puct * P TrapAct.stay * Real.sqrt (t : ℝ) /
                (1 + (visitCount sel t TrapAct.stay : ℝ)) := by
            positivity
          have hex_lt :
              Q_init + c_puct * P TrapAct.exile * Real.sqrt (t : ℝ) / (1 + ((0 : ℕ) : ℝ)) < 0 := by
            simp only [Nat.cast_zero, add_zero, div_one]
            have hmul : c_puct * P TrapAct.exile * Real.sqrt (t : ℝ) ≤
                c_puct * P TrapAct.exile * Real.sqrt (N : ℝ) :=
              mul_le_mul_of_nonneg_left hsqrt_le (mul_nonneg hc hP_exile)
            linarith
          linarith
      refine ⟨?_, ?_⟩
      · simp [visitCount, hsel_stay, hex0]
      · simp [visitCount, hsel_stay, hst_t]
  have hN := hprefix N le_rfl
  refine ⟨?_, hN.1, hN.2⟩
  intro t ht
  have ht0 := (hprefix t (Nat.le_of_lt ht)).1
  cases hcur : sel t with
  | stay => rfl
  | exile =>
    have ht1 := (hprefix (t + 1) (Nat.succ_le_of_lt ht)).1
    simp [visitCount, hcur] at ht1

/-- Theorem 4 (Exploration Starvation Counterexample — Permanent Failure Even at `ε = 0`):
    In `trapGame` (`{stay, exile}` with `V*(root) = 1`), consider an EXACT (`ε = 0`) value +
    policy training loop with finite PUCT budget `N ≥ 1`, negative FPU `Q_init < 0`, and initial
    prior satisfying `c_puct * P_0(exile) * √N < -Q_init` (including `P_0(exile) = 0`).
    If search only updates targets from visited actions and the exact (`ε = 0`) NN fits the
    visited-action value target and empirical visit distribution `visitCount / N` at every
    generation `k`, then for ALL `k : ℕ`:
    1. `exile` is NEVER visited (`visitCount (sel k) N exile = 0`),
    2. `V_k(root) = 0` and `V_k(done) = 0`,
    3. `V*(root) - V_k(root) = 1` forever (zero progress toward `V*` despite `ε = 0`!), and
    4. for any `γ < 1`, the greedy/visit policy `π_k _ = stay` suffers permanent suboptimality
       `V*(root) - V^{π_k}(root) = 1`. -/
theorem starvation_trap_counterexample
    {γ c_puct Q_init : ℝ} {N : ℕ}
    {V : ℕ → TrapState → ℝ} {P : ℕ → TrapAct → ℝ}
    {Q : ℕ → ℕ → TrapAct → ℝ} {sel : ℕ → ℕ → TrapAct}
    (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hc : 0 ≤ c_puct) (hQ_init : Q_init < 0) (hN : 0 < N)
    -- Initial state: V_0 = 0 and starved initial prior on `exile`.
    (hV0 : ∀ s, V 0 s = 0)
    (hP0_stay : 0 ≤ P 0 TrapAct.stay)
    (hP0_exile : 0 ≤ P 0 TrapAct.exile)
    (hP0_starve : c_puct * P 0 TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init)
    -- At each generation k, PUCT runs N simulations at `root`:
    -- visited `stay` evaluates exact Q(root, stay) = 0 + γ * V_k(done), unvisited `exile` stays Q_init.
    (hQ_stay : ∀ k, ∀ t < N, Q k t TrapAct.stay = (trapGame γ hγ).qValue (V k) TrapState.root TrapAct.stay)
    (hQ_exile : ∀ k, ∀ t < N, visitCount (sel k) t TrapAct.exile = 0 → Q k t TrapAct.exile = Q_init)
    (hpuct : ∀ k, ∀ t < N, ∀ x : TrapAct,
      puctScore (Q k t x) (P k x) c_puct t (visitCount (sel k) t x) ≤
      puctScore (Q k t (sel k t)) (P k (sel k t)) c_puct t (visitCount (sel k) t (sel k t)))
    -- Exact (`ε = 0`) universal function approximator fit to visited-action targets:
    (hV_fit_root : ∀ k, visitCount (sel k) N TrapAct.exile = 0 →
      V (k + 1) TrapState.root = (trapGame γ hγ).qValue (V k) TrapState.root TrapAct.stay)
    (hV_fit_done : ∀ k, V (k + 1) TrapState.done = 0)
    (hP_fit : ∀ k a, P (k + 1) a = (visitCount (sel k) N a : ℝ) / (N : ℝ)) :
    (∀ k, visitCount (sel k) N TrapAct.exile = 0) ∧
    (∀ k, V k TrapState.root = 0 ∧ V k TrapState.done = 0) ∧
    (∀ k, (trapGame γ hγ).optimalValue hγ1 TrapState.root - V k TrapState.root = 1) ∧
    ((trapGame γ hγ).optimalValue hγ1 TrapState.root -
      (trapGame γ hγ).policyValue (fun _ => true) (fun _ => TrapAct.stay) hγ1 TrapState.root = 1) := by
  have hinv : ∀ k,
      (V k TrapState.root = 0 ∧ V k TrapState.done = 0) ∧
      0 ≤ P k TrapAct.stay ∧ 0 ≤ P k TrapAct.exile ∧
      c_puct * P k TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init ∧
      visitCount (sel k) N TrapAct.exile = 0 := by
    intro k
    induction k with
    | zero =>
      have hQ0_stay : ∀ t < N, Q 0 t TrapAct.stay = 0 := by
        intro t ht
        rw [hQ_stay 0 t ht]
        simp [Game.qValue, trapGame, edgeSign, hV0]
      have hrun := trap_puct_never_visits_exile hc hP0_stay hP0_exile hP0_starve
        hQ0_stay (hQ_exile 0) (hpuct 0)
      exact ⟨⟨hV0 TrapState.root, hV0 TrapState.done⟩, hP0_stay, hP0_exile, hP0_starve, hrun.2.1⟩
    | succ k ih =>
      obtain ⟨⟨_, hVk_done⟩, _, _, _, hex_k⟩ := ih
      have hVk1_root : V (k + 1) TrapState.root = 0 := by
        rw [hV_fit_root k hex_k]
        simp [Game.qValue, trapGame, edgeSign, hVk_done]
      have hVk1_done : V (k + 1) TrapState.done = 0 := hV_fit_done k
      have hPk1_stay : 0 ≤ P (k + 1) TrapAct.stay := by
        rw [hP_fit k TrapAct.stay]; positivity
      have hPk1_exile_eq : P (k + 1) TrapAct.exile = 0 := by
        rw [hP_fit k TrapAct.exile, hex_k]; simp
      have hPk1_exile : 0 ≤ P (k + 1) TrapAct.exile := by rw [hPk1_exile_eq]
      have hPk1_starve : c_puct * P (k + 1) TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init := by
        rw [hPk1_exile_eq]
        simpa using neg_pos.mpr hQ_init
      have hQk1_stay : ∀ t < N, Q (k + 1) t TrapAct.stay = 0 := by
        intro t ht
        rw [hQ_stay (k + 1) t ht]
        simp [Game.qValue, trapGame, edgeSign, hVk1_done]
      have hrun := trap_puct_never_visits_exile hc hPk1_stay hPk1_exile hPk1_starve
        hQk1_stay (hQ_exile (k + 1)) (hpuct (k + 1))
      exact ⟨⟨hVk1_root, hVk1_done⟩, hPk1_stay, hPk1_exile, hPk1_starve, hrun.2.1⟩
  have hopt_root : (trapGame γ hγ).optimalValue hγ1 TrapState.root = 1 := by
    rw [trapGame_optimalValue_eq γ hγ hγ1]; rfl
  have hpol_zero : (trapGame γ hγ).policyValue (fun _ => true) (fun _ => TrapAct.stay) hγ1 =
      fun _ => 0 := by
    symm
    apply (trapGame γ hγ).policyValue_unique (fun _ => true) (fun _ => TrapAct.stay) hγ1
    funext s
    cases s <;> simp [Game.policyBellman, Game.qValue, trapGame, edgeSign]
  refine ⟨fun k => (hinv k).2.2.2.2, fun k => (hinv k).1, ?_, ?_⟩
  · intro k
    rw [hopt_root, (hinv k).1.1]
    norm_num
  · rw [hopt_root, hpol_zero]
    norm_num

/-! ### 5. Prior-Floor Mixture & Fast-Focus Bound -/

/-- Prior-floor mixture: blends a neural-network prior `P` with the uniform distribution over
    legal actions `A` with exploration weight `η ∈ [0, 1]`. -/
noncomputable def priorFloor {Act : Type*} (P : Act → ℝ) (η : ℝ) (A : Finset Act) (a : Act) : ℝ :=
  (1 - η) * P a + η / (A.card : ℝ)

lemma priorFloor_nonneg {Act : Type*} {P : Act → ℝ} {η : ℝ} {A : Finset Act} {a : Act}
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (hP : 0 ≤ P a) :
    0 ≤ priorFloor P η A a := by
  unfold priorFloor
  have h1 : 0 ≤ (1 - η) * P a := mul_nonneg (by linarith) hP
  have h2 : 0 ≤ η / (A.card : ℝ) := div_nonneg hη0 (Nat.cast_nonneg _)
  linarith

lemma priorFloor_sum_eq_one {Act : Type*} {P : Act → ℝ} {η : ℝ} {A : Finset Act}
    (hA : A.Nonempty) (hP_sum : ∑ a ∈ A, P a = 1) :
    ∑ a ∈ A, priorFloor P η A a = 1 := by
  unfold priorFloor
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hP_sum, Finset.sum_const, nsmul_eq_mul]
  have hcard : (A.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hA.card_pos.ne'
  field_simp [hcard]
  ring

lemma priorFloor_sum_le_one {Act : Type*} {P : Act → ℝ} {η : ℝ} {A : Finset Act}
    (hA : A.Nonempty) (hη1 : η ≤ 1) (hP_sum : ∑ a ∈ A, P a ≤ 1) :
    ∑ a ∈ A, priorFloor P η A a ≤ 1 := by
  unfold priorFloor
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
  have hcard : (A.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hA.card_pos.ne'
  have h1 : (A.card : ℝ) * (η / (A.card : ℝ)) = η := mul_div_cancel₀ η hcard
  rw [h1]
  nlinarith

/-- Uniform worst-case floor: even if the NN assigns `P a = 0`, `priorFloor P η A a ≥ η / |A|`. -/
lemma priorFloor_ge {Act : Type*} {P : Act → ℝ} {η : ℝ} {A : Finset Act} {a : Act}
    (hη1 : η ≤ 1) (hP : 0 ≤ P a) :
    η / (A.card : ℝ) ≤ priorFloor P η A a := by
  unfold priorFloor
  have h1 : 0 ≤ (1 - η) * P a := mul_nonneg (by linarith) hP
  linarith

/-- Fast-focus bound: `priorFloor` preserves strong NN priors up to only the multiplicative
    factor `1 - η`. -/
lemma priorFloor_preserves_top {Act : Type*} {P : Act → ℝ} {η : ℝ} {A : Finset Act} {a : Act}
    (hη0 : 0 ≤ η) :
    (1 - η) * P a ≤ priorFloor P η A a := by
  unfold priorFloor
  have h2 : 0 ≤ η / (A.card : ℝ) := div_nonneg hη0 (Nat.cast_nonneg _)
  linarith

/-- Theorem 5 (PUCT Full-Support Exploration Under Prior-Floor Mixture):
    for ANY nonnegative NN prior `P` with `∑_{b ∈ A} P(b) ≤ 1` (even adversarially poisoned
    with `P(a) = 0`), running PUCT on `[0, 1]`-bounded Q-values with `priorFloor P η A`
    (`0 < η ≤ 1`) visits EVERY legal action `a ∈ A` within explicit finite budget
    `T > 4 * |A|² / (c_puct * η)² + 2 * |A| / η - 1`. -/
theorem puct_visits_every_action_priorFloor {Act : Type*} [DecidableEq Act]
    {A : Finset Act} {P : Act → ℝ} {Q : ℕ → Act → ℝ} {sel : ℕ → Act}
    {c_puct η : ℝ} {T : ℕ}
    (hmem : ∀ t, sel t ∈ A)
    (hpuct : ∀ t, ∀ x ∈ A,
      puctScore (Q t x) (priorFloor P η A x) c_puct t (visitCount sel t x) ≤
      puctScore (Q t (sel t)) (priorFloor P η A (sel t)) c_puct t (visitCount sel t (sel t)))
    (hc : 0 < c_puct) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hP_nonneg : ∀ b ∈ A, 0 ≤ P b)
    (hP_sum : ∑ b ∈ A, P b ≤ 1)
    (hQ : ∀ t, ∀ x ∈ A, 0 ≤ Q t x ∧ Q t x ≤ 1)
    (hT : 4 * (A.card : ℝ) ^ 2 / (c_puct * η) ^ 2 + 2 * (A.card : ℝ) / η - 1 < (T : ℝ)) :
    ∀ a ∈ A, 1 ≤ visitCount sel T a := by
  have hA : A.Nonempty := ⟨sel 0, hmem 0⟩
  have hcard_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA.card_pos
  have hp_min : 0 < η / (A.card : ℝ) := div_pos hη0 hcard_pos
  refine puct_visits_every_action_unit (P := priorFloor P η A) (p_min := η / (A.card : ℝ))
    hmem hpuct hc hp_min
    (priorFloor_sum_le_one hA hη1 hP_sum)
    (fun a ha => priorFloor_ge hη1 (hP_nonneg a ha))
    hQ ?_
  have heq :
      4 / (c_puct * (η / (A.card : ℝ))) ^ 2 + 2 / (η / (A.card : ℝ)) - 1 =
      4 * (A.card : ℝ) ^ 2 / (c_puct * η) ^ 2 + 2 * (A.card : ℝ) / η - 1 := by
    field_simp [hc.ne', hη0.ne', hcard_pos.ne']
  linarith

/-! ### 6. Multi-Step Trajectory Ergodicity, Zero Perpetual Avoidance, & Boltzmann-Q Speed Advantage -/

/-- Boltzmann (softmax) action-selection probability at temperature `τ` over legal actions `A`. -/
noncomputable def boltzmannProb {Act : Type*} (Q : Act → ℝ) (τ : ℝ) (A : Finset Act) (a : Act) : ℝ :=
  Real.exp (Q a / τ) / ∑ b ∈ A, Real.exp (Q b / τ)

lemma boltzmannProb_pos {Act : Type*} {Q : Act → ℝ} {τ : ℝ} {A : Finset Act}
    (hA : A.Nonempty) (a : Act) :
    0 < boltzmannProb Q τ A a := by
  unfold boltzmannProb
  exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun b _ => Real.exp_pos _) hA)

lemma boltzmannProb_le_one {Act : Type*} {Q : Act → ℝ} {τ : ℝ} {A : Finset Act} {a : Act}
    (ha : a ∈ A) :
    boltzmannProb Q τ A a ≤ 1 := by
  unfold boltzmannProb
  have hsum_pos : 0 < ∑ b ∈ A, Real.exp (Q b / τ) :=
    Finset.sum_pos (fun b _ => Real.exp_pos _) ⟨a, ha⟩
  rw [div_le_one hsum_pos]
  exact Finset.single_le_sum (f := fun b => Real.exp (Q b / τ))
    (fun b _ => (Real.exp_pos _).le) ha

lemma boltzmannProb_sum_eq_one {Act : Type*} {Q : Act → ℝ} {τ : ℝ} {A : Finset Act}
    (hA : A.Nonempty) :
    ∑ a ∈ A, boltzmannProb Q τ A a = 1 := by
  unfold boltzmannProb
  rw [← Finset.sum_div]
  have hsum_pos : 0 < ∑ b ∈ A, Real.exp (Q b / τ) :=
    Finset.sum_pos (fun b _ => Real.exp_pos _) hA
  exact div_self hsum_pos.ne'

/-- Theorem 6A (Boltzmann-Q Lower Bound): if `0 < τ` and `∀ b ∈ A, Q b - Q a ≤ δ` (where `δ` is
    either the action's local suboptimality gap `δ_a` or the global spread `Δ`), then
    `exp(-δ / τ) / |A| ≤ boltzmannProb Q τ A a`. -/
theorem boltzmannProb_lower_bound {Act : Type*} {Q : Act → ℝ} {τ δ : ℝ} {A : Finset Act} {a : Act}
    (hA : A.Nonempty) (hτ : 0 < τ) (hgap : ∀ b ∈ A, Q b - Q a ≤ δ) :
    Real.exp (-δ / τ) / (A.card : ℝ) ≤ boltzmannProb Q τ A a := by
  unfold boltzmannProb
  have hcard_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA.card_pos
  have hsum_pos : 0 < ∑ b ∈ A, Real.exp (Q b / τ) :=
    Finset.sum_pos (fun b _ => Real.exp_pos _) hA
  have hterm : ∀ b ∈ A, Real.exp (Q b / τ) ≤ Real.exp (Q a / τ) * Real.exp (δ / τ) := by
    intro b hb
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hle : Q b ≤ Q a + δ := by linarith [hgap b hb]
    have hdiv : Q b / τ ≤ (Q a + δ) / τ := div_le_div_of_nonneg_right hle hτ.le
    linarith [add_div (Q a) δ τ]
  have hsum_le : ∑ b ∈ A, Real.exp (Q b / τ) ≤
      (A.card : ℝ) * (Real.exp (Q a / τ) * Real.exp (δ / τ)) := by
    calc
      ∑ b ∈ A, Real.exp (Q b / τ)
          ≤ ∑ _b ∈ A, (Real.exp (Q a / τ) * Real.exp (δ / τ)) := Finset.sum_le_sum hterm
      _ = (A.card : ℝ) * (Real.exp (Q a / τ) * Real.exp (δ / τ)) := by
            rw [Finset.sum_const, nsmul_eq_mul]
  rw [div_le_div_iff₀ hcard_pos hsum_pos]
  have hexp_inv : Real.exp (-δ / τ) * Real.exp (δ / τ) = 1 := by
    rw [← Real.exp_add]
    have hzero : -δ / τ + δ / τ = 0 := by ring
    rw [hzero, Real.exp_zero]
  have hmul : Real.exp (-δ / τ) * ∑ b ∈ A, Real.exp (Q b / τ) ≤
      Real.exp (-δ / τ) * ((A.card : ℝ) * (Real.exp (Q a / τ) * Real.exp (δ / τ))) :=
    mul_le_mul_of_nonneg_left hsum_le (Real.exp_pos _).le
  have hrhs : Real.exp (-δ / τ) * ((A.card : ℝ) * (Real.exp (Q a / τ) * Real.exp (δ / τ))) =
      Real.exp (Q a / τ) * (A.card : ℝ) := by
    calc
      Real.exp (-δ / τ) * ((A.card : ℝ) * (Real.exp (Q a / τ) * Real.exp (δ / τ)))
          = (Real.exp (-δ / τ) * Real.exp (δ / τ)) * (Real.exp (Q a / τ) * (A.card : ℝ)) := by ring
      _ = 1 * (Real.exp (Q a / τ) * (A.card : ℝ)) := by rw [hexp_inv]
      _ = Real.exp (Q a / τ) * (A.card : ℝ) := one_mul _
  linarith

/-- Corollary 6A (Boltzmann-Q Near-Optimal Speed Advantage vs. Worst-Case Floor):
    under temperature `τ > 0` and global Q-spread `Δ`:
    1. EVERY legal action `c ∈ A` (even severely mis-evaluated with gap `Δ`) retains the strictly
       positive floor `0 < exp(-Δ / τ) / |A| ≤ boltzmannProb Q τ A c`,
    2. any near-optimal alternative `a` with local gap `δ` (`∀ b ∈ A, Q b - Q a ≤ δ`) gets
       probability `≥ exp(-δ / τ) / |A|`, and
    3. whenever uniform `ε`-exploration has `ε < exp(-δ / τ)`, Boltzmann-Q strictly beats the
       uniform exploration probability: `ε / |A| < boltzmannProb Q τ A a`. -/
theorem boltzmann_near_optimal_vs_worst {Act : Type*} {Q : Act → ℝ} {τ δ Δ ε : ℝ}
    {A : Finset Act} {a : Act}
    (hA : A.Nonempty) (hτ : 0 < τ)
    (hΔ : ∀ b ∈ A, ∀ c ∈ A, Q b - Q c ≤ Δ)
    (hδ : ∀ b ∈ A, Q b - Q a ≤ δ)
    (hε : ε < Real.exp (-δ / τ)) :
    (∀ c ∈ A, 0 < Real.exp (-Δ / τ) / (A.card : ℝ) ∧
      Real.exp (-Δ / τ) / (A.card : ℝ) ≤ boltzmannProb Q τ A c) ∧
    Real.exp (-δ / τ) / (A.card : ℝ) ≤ boltzmannProb Q τ A a ∧
    ε / (A.card : ℝ) < boltzmannProb Q τ A a := by
  have hcard_pos : (0 : ℝ) < (A.card : ℝ) := Nat.cast_pos.mpr hA.card_pos
  have ha_bound : Real.exp (-δ / τ) / (A.card : ℝ) ≤ boltzmannProb Q τ A a :=
    boltzmannProb_lower_bound hA hτ hδ
  refine ⟨fun c hc => ⟨div_pos (Real.exp_pos _) hcard_pos,
      boltzmannProb_lower_bound hA hτ (fun b hb => hΔ b hb c hc)⟩,
    ha_bound, ?_⟩
  have hlt : ε / (A.card : ℝ) < Real.exp (-δ / τ) / (A.card : ℝ) :=
    div_lt_div_of_pos_right hε hcard_pos
  linarith

/-- Multi-step path hit probability lower bound: if every step `i : Fin L` along a finite
    deterministic path has behavior probability `π i ≥ ρ ≥ 0`, then the single-game hit
    probability satisfies `ρ ^ L ≤ ∏ i : Fin L, π i`. -/
theorem path_hit_prob_ge {L : ℕ} {π : Fin L → ℝ} {ρ : ℝ}
    (hρ : 0 ≤ ρ) (hπ : ∀ i : Fin L, ρ ≤ π i) :
    ρ ^ L ≤ ∏ i : Fin L, π i := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [pow_succ, Fin.prod_univ_succ]
    have hmul := mul_le_mul (hπ 0) (ih (fun i => hπ i.succ))
      (pow_nonneg hρ L) (le_trans hρ (hπ 0))
    linarith

lemma fin_prod_le_one {L : ℕ} {π : Fin L → ℝ}
    (h0 : ∀ i : Fin L, 0 ≤ π i) (h1 : ∀ i : Fin L, π i ≤ 1) :
    ∏ i : Fin L, π i ≤ 1 := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Fin.prod_univ_succ]
    have htail : ∏ i : Fin L, π i.succ ≤ 1 := ih (fun i => h0 i.succ) (fun i => h1 i.succ)
    have htail0 : 0 ≤ ∏ i : Fin L, π i.succ := Finset.prod_nonneg (fun i _ => h0 i.succ)
    have hmul := mul_le_mul (h1 0) htail htail0 (by norm_num : (0 : ℝ) ≤ 1)
    linarith

/-- Single-game trajectory hit probability in a deterministic `Game`: along any legal length-`L`
    path `(s_0, a_0), ..., (s_{L-1}, a_{L-1})`, if behavior policy `π_beh` assigns probability in
    `[ρ, 1]` (`ρ > 0`) to every legal action at each visited state, then the single-game hit
    probability satisfies `0 < ρ ^ L ≤ ∏ i, π_beh (s i) (a i) ≤ 1`. -/
theorem trajectory_hit_prob_bounds {S Act : Type*} (G : Game S Act) {L : ℕ}
    (s : Fin L → S) (a : Fin L → Act) (π_beh : S → Act → ℝ) {ρ : ℝ}
    (hρ0 : 0 < ρ)
    (hlegal : ∀ i : Fin L, a i ∈ G.actions (s i))
    (hfloor : ∀ i : Fin L, ∀ b ∈ G.actions (s i), ρ ≤ π_beh (s i) b)
    (hle1 : ∀ i : Fin L, ∀ b ∈ G.actions (s i), π_beh (s i) b ≤ 1) :
    0 < ρ ^ L ∧
    ρ ^ L ≤ ∏ i : Fin L, π_beh (s i) (a i) ∧
    ∏ i : Fin L, π_beh (s i) (a i) ≤ 1 := by
  refine ⟨pow_pos hρ0 L,
    path_hit_prob_ge hρ0.le (fun i => hfloor i (a i) (hlegal i)), ?_⟩
  exact fin_prod_le_one (fun i => le_trans hρ0.le (hfloor i (a i) (hlegal i)))
    (fun i => hle1 i (a i) (hlegal i))

/-- Theorem 6B (Multi-Game Avoidance Decay Bound):
    across `M` independent self-play games, the probability `(1 - p)^M` of avoiding a reachable
    target style/trajectory with single-game hit probability `p ≥ ρ ^ L` (`0 < ρ ≤ 1`, `p ≤ 1`)
    satisfies `(1 - p) ^ M ≤ (1 - ρ ^ L) ^ M ≤ exp(-M * ρ ^ L)`. -/
theorem avoidance_prob_le_exp {L M : ℕ} {p ρ : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1) (hp_ge : ρ ^ L ≤ p) (hp_le : p ≤ 1) :
    (1 - p) ^ M ≤ (1 - ρ ^ L) ^ M ∧
    (1 - ρ ^ L) ^ M ≤ Real.exp (-(M : ℝ) * ρ ^ L) := by
  have h1mp : 0 ≤ 1 - p := by linarith
  have h1mρ : 0 ≤ 1 - ρ ^ L := by
    have : ρ ^ L ≤ 1 := pow_le_one₀ hρ0.le hρ1
    linarith
  constructor
  · exact pow_le_pow_left₀ h1mp (by linarith) M
  · have hexp1 : 1 - ρ ^ L ≤ Real.exp (-(ρ ^ L)) := by
      have h := Real.add_one_le_exp (-(ρ ^ L))
      linarith
    calc
      (1 - ρ ^ L) ^ M ≤ (Real.exp (-(ρ ^ L))) ^ M := pow_le_pow_left₀ h1mρ hexp1 M
      _ = Real.exp ((M : ℝ) * (-(ρ ^ L))) := (Real.exp_nat_mul (-(ρ ^ L)) M).symm
      _ = Real.exp (-(M : ℝ) * ρ ^ L) := by ring_nf

/-- Theorem 6C (Zero Perpetual Avoidance):
    for any reachable style/trajectory with strictly positive single-game hit probability
    `0 < p ≤ 1`, the avoidance probability `(1 - p) ^ M` converges to `0` as `M → ∞`. -/
theorem avoidance_prob_tendsto_zero {p : ℝ} (hp0 : 0 < p) (hp1 : p ≤ 1) :
    Filter.Tendsto (fun M : ℕ => (1 - p) ^ M) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)

/-- Corollary 6C (End-to-End Boltzmann-Q Trajectory Ergodicity):
    under Boltzmann-Q behavior selection (`τ > 0`) on a deterministic `Game` with branching factor
    `|A(s_i)| ≤ K` (`K ≥ 1`) and Q-spread `≤ Δ` (`Δ ≥ 0`), EVERY legal length-`L` trajectory
    `(s_0, a_0), ..., (s_{L-1}, a_{L-1})` has single-game hit probability `p ≥ ρ ^ L > 0`
    (`ρ = exp(-Δ / τ) / K`), multi-game avoidance probability `≤ exp(-M * ρ ^ L)`, and zero
    asymptotic avoidance probability `(1 - p) ^ M → 0` as `M → ∞`. -/
theorem boltzmann_trajectory_zero_avoidance {S Act : Type*} (G : Game S Act) {L : ℕ}
    (s : Fin L → S) (a : Fin L → Act) (Q : S → Act → ℝ) {τ Δ : ℝ} {K : ℕ}
    (hτ : 0 < τ) (hΔ0 : 0 ≤ Δ) (hK : 1 ≤ K)
    (hlegal : ∀ i : Fin L, a i ∈ G.actions (s i))
    (hcard : ∀ i : Fin L, (G.actions (s i)).card ≤ K)
    (hspread : ∀ i : Fin L, ∀ b ∈ G.actions (s i), ∀ c ∈ G.actions (s i),
      Q (s i) b - Q (s i) c ≤ Δ) :
    let ρ := Real.exp (-Δ / τ) / (K : ℝ)
    let p := ∏ i : Fin L, boltzmannProb (Q (s i)) τ (G.actions (s i)) (a i)
    0 < ρ ∧ ρ ≤ 1 ∧ ρ ^ L ≤ p ∧ p ≤ 1 ∧
    (∀ M : ℕ, (1 - p) ^ M ≤ Real.exp (-(M : ℝ) * ρ ^ L)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p) ^ M) Filter.atTop (nhds 0) := by
  dsimp only
  set ρ : ℝ := Real.exp (-Δ / τ) / (K : ℝ)
  set p : ℝ := ∏ i : Fin L, boltzmannProb (Q (s i)) τ (G.actions (s i)) (a i)
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hK)
  have hK_ge1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hρ0 : 0 < ρ := div_pos (Real.exp_pos _) hK_pos
  have hρ1 : ρ ≤ 1 := by
    have hexp_le1 : Real.exp (-Δ / τ) ≤ 1 := by
      rw [← Real.exp_zero]
      apply Real.exp_le_exp.mpr
      have : 0 ≤ Δ / τ := div_nonneg hΔ0 hτ.le
      linarith [neg_div τ Δ]
    rw [div_le_one hK_pos]
    linarith
  have hfloor : ∀ i : Fin L, ∀ b ∈ G.actions (s i),
      ρ ≤ boltzmannProb (Q (s i)) τ (G.actions (s i)) b := by
    intro i b hb
    have hcard_pos : (0 : ℝ) < ((G.actions (s i)).card : ℝ) :=
      Nat.cast_pos.mpr (G.actions_nonempty (s i)).card_pos
    have hcard_le : ((G.actions (s i)).card : ℝ) ≤ (K : ℝ) := by exact_mod_cast hcard i
    have hdiv_le : ρ ≤ Real.exp (-Δ / τ) / ((G.actions (s i)).card : ℝ) :=
      div_le_div_of_nonneg_left (Real.exp_pos _).le hcard_pos hcard_le
    exact le_trans hdiv_le
      (boltzmannProb_lower_bound (G.actions_nonempty (s i)) hτ (fun c hc => hspread i c hc b hb))
  have hbounds := trajectory_hit_prob_bounds G s a
    (fun st act => boltzmannProb (Q st) τ (G.actions st) act)
    hρ0 hlegal hfloor (fun i b hb => boltzmannProb_le_one hb)
  have hp0 : 0 < p := lt_of_lt_of_le hbounds.1 hbounds.2.1
  refine ⟨hρ0, hρ1, hbounds.2.1, hbounds.2.2, ?_, avoidance_prob_tendsto_zero hp0 hbounds.2.2⟩
  intro M
  have hexp := avoidance_prob_le_exp (M := M) hρ0 hρ1 hbounds.2.1 hbounds.2.2
  exact le_trans hexp.1 hexp.2

/-! ### 7. Off-Policy Outcome Pollution vs. Clean Bellman Fixed Point -/

namespace Game

variable {S Act : Type*} (G : Game S Act)

/-- Mixed outcome + Bellman operator `T_mix w V_beh V s = (1 - w) * T V(s) + w * V_beh(s)`,
    modeling value training that blends clean minimax Bellman backups with unmasked exploratory
    behavior-policy game outcomes `V_beh = V^{π_beh}` at mixing weight `w ∈ [0, 1)`. -/
def mixedBellman (w : ℝ) (V_beh : S → ℝ) (V : S → ℝ) (s : S) : ℝ :=
  (1 - w) * G.bellman V s + w * V_beh s

/-- Pointwise `(1 - w) * γ`-contraction of `G.mixedBellman w V_beh`. -/
theorem mixedBellman_contraction_pointwise (w : ℝ) (V_beh : S → ℝ) (hw1 : w ≤ 1)
    {U V : S → ℝ} {B : ℝ} (hUV : ∀ s, |U s - V s| ≤ B) :
    ∀ s, |G.mixedBellman w V_beh U s - G.mixedBellman w V_beh V s| ≤ ((1 - w) * G.γ) * B := by
  intro s
  unfold mixedBellman
  have hsub :
      ((1 - w) * G.bellman U s + w * V_beh s) - ((1 - w) * G.bellman V s + w * V_beh s) =
      (1 - w) * (G.bellman U s - G.bellman V s) := by ring
  rw [hsub, abs_mul, abs_of_nonneg (by linarith)]
  have hbell := G.bellman_contraction_pointwise hUV s
  have hmul := mul_le_mul_of_nonneg_left hbell (by linarith : 0 ≤ 1 - w)
  linarith

section FiniteStateMixed

variable [Fintype S]

/-- Theorem 7A (Contraction of the Mixed Outcome + Bellman Operator):
    for `0 ≤ w < 1` and `γ < 1`, `G.mixedBellman w V_beh` is a `((1 - w) * γ)`-contraction in
    sup-norm on `S → ℝ`. -/
theorem mixedBellman_contracting (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1) :
    ContractingWith ⟨(1 - w) * G.γ, mul_nonneg (by linarith) G.γ_nonneg⟩
      (G.mixedBellman w V_beh) := by
  have hk_lt : (1 - w) * G.γ < 1 := by nlinarith [G.γ_nonneg]
  refine ⟨by exact_mod_cast hk_lt, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.mixedBellman w V_beh U - G.mixedBellman w V_beh V‖ ≤ ((1 - w) * G.γ) * ‖U - V‖
  have hnonneg : 0 ≤ ((1 - w) * G.γ) * ‖U - V‖ :=
    mul_nonneg (mul_nonneg (by linarith) G.γ_nonneg) (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro s
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.mixedBellman_contraction_pointwise w V_beh hw1.le hbound s

/-- Unique fixed point `V_mix` of the mixed outcome + Bellman operator `T_mix`. -/
noncomputable def mixedValue (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1) : S → ℝ :=
  (G.mixedBellman_contracting w V_beh hw0 hw1 hγ1).fixedPoint (G.mixedBellman w V_beh)

theorem mixedValue_isFixedPt (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1) :
    G.mixedBellman w V_beh (G.mixedValue w V_beh hw0 hw1 hγ1) =
      G.mixedValue w V_beh hw0 hw1 hγ1 :=
  (G.mixedBellman_contracting w V_beh hw0 hw1 hγ1).fixedPoint_isFixedPt

theorem mixedValue_unique (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1)
    {V : S → ℝ} (hV : G.mixedBellman w V_beh V = V) :
    V = G.mixedValue w V_beh hw0 hw1 hγ1 :=
  (G.mixedBellman_contracting w V_beh hw0 hw1 hγ1).fixedPoint_unique hV

/-- Theorem 7B (Clean Bellman-Only Fallback Has Zero Exploration Bias):
    masking exploratory game outcomes (`w = 0`) recovers the exact optimal minimax value
    function `V*` for ANY exploratory behavior value `V_beh`. -/
theorem mixedValue_zero_eq_optimalValue (V_beh : S → ℝ) (hγ1 : G.γ < 1) :
    G.mixedValue 0 V_beh le_rfl zero_lt_one hγ1 = G.optimalValue hγ1 := by
  symm
  apply G.mixedValue_unique 0 V_beh le_rfl zero_lt_one hγ1
  funext s
  have hfix := congrFun (G.optimalValue_isFixedPt hγ1) s
  simp [mixedBellman, hfix]

/-- Theorem 7C (Two-Sided General Off-Policy Bias Characterization):
    for ANY discounted zero-sum game `G` (`γ < 1`), ANY behavior value `V_beh`, and ANY mixing
    weight `0 ≤ w < 1`, the fixed point `V_mix` satisfies
    `w / (1 + (1 - w) * γ) * ‖V_beh - V*‖ ≤ ‖V_mix - V*‖ ≤ w / (1 - (1 - w) * γ) * ‖V_beh - V*‖`. -/
theorem mixedValue_bias_bounds (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1) :
    w / (1 + (1 - w) * G.γ) * ‖V_beh - G.optimalValue hγ1‖ ≤
      ‖G.mixedValue w V_beh hw0 hw1 hγ1 - G.optimalValue hγ1‖ ∧
    ‖G.mixedValue w V_beh hw0 hw1 hγ1 - G.optimalValue hγ1‖ ≤
      w / (1 - (1 - w) * G.γ) * ‖V_beh - G.optimalValue hγ1‖ := by
  set Vmix := G.mixedValue w V_beh hw0 hw1 hγ1
  set Vstar := G.optimalValue hγ1
  have h1mw : 0 ≤ 1 - w := by linarith
  have hk_nonneg : 0 ≤ (1 - w) * G.γ := mul_nonneg h1mw G.γ_nonneg
  have hk_lt1 : (1 - w) * G.γ < 1 := by nlinarith [G.γ_nonneg]
  have hden_pos1 : 0 < 1 + (1 - w) * G.γ := by linarith
  have hden_pos2 : 0 < 1 - (1 - w) * G.γ := by linarith
  have hident : ∀ s,
      Vmix s - Vstar s =
      (1 - w) * (G.bellman Vmix s - G.bellman Vstar s) + w * (V_beh s - Vstar s) := by
    intro s
    have hm : Vmix s = (1 - w) * G.bellman Vmix s + w * V_beh s :=
      (congrFun (G.mixedValue_isFixedPt w V_beh hw0 hw1 hγ1) s).symm
    have hs : G.bellman Vstar s = Vstar s := congrFun (G.optimalValue_isFixedPt hγ1) s
    rw [hm, hs]
    ring
  have hdiff_bound : ∀ x, |Vmix x - Vstar x| ≤ ‖Vmix - Vstar‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (Vmix - Vstar) x
  have hbell_bound : ∀ s, |G.bellman Vmix s - G.bellman Vstar s| ≤ G.γ * ‖Vmix - Vstar‖ :=
    fun s => G.bellman_contraction_pointwise hdiff_bound s
  constructor
  · by_cases hw : w = 0
    · rw [hw, zero_div, zero_mul]
      exact norm_nonneg _
    · have hw_pos : 0 < w := lt_of_le_of_ne hw0 (Ne.symm hw)
      have hbeh_le : ‖V_beh - Vstar‖ ≤ ((1 + (1 - w) * G.γ) / w) * ‖Vmix - Vstar‖ := by
        have hnonneg : 0 ≤ ((1 + (1 - w) * G.γ) / w) * ‖Vmix - Vstar‖ :=
          mul_nonneg (div_nonneg hden_pos1.le hw_pos.le) (norm_nonneg _)
        rw [pi_norm_le_iff_of_nonneg hnonneg]
        intro s
        have hrew : w * (V_beh s - Vstar s) =
            (Vmix s - Vstar s) - (1 - w) * (G.bellman Vmix s - G.bellman Vstar s) := by
          linarith [hident s]
        have habs : w * |V_beh s - Vstar s| ≤ (1 + (1 - w) * G.γ) * ‖Vmix - Vstar‖ := by
          calc
            w * |V_beh s - Vstar s| = |w * (V_beh s - Vstar s)| := by
              rw [abs_mul, abs_of_nonneg hw0]
            _ = |(Vmix s - Vstar s) - (1 - w) * (G.bellman Vmix s - G.bellman Vstar s)| := by
              rw [hrew]
            _ ≤ |Vmix s - Vstar s| + |(1 - w) * (G.bellman Vmix s - G.bellman Vstar s)| :=
              abs_sub _ _
            _ = |Vmix s - Vstar s| + (1 - w) * |G.bellman Vmix s - G.bellman Vstar s| := by
              rw [abs_mul, abs_of_nonneg h1mw]
            _ ≤ ‖Vmix - Vstar‖ + (1 - w) * (G.γ * ‖Vmix - Vstar‖) := by
              have := mul_le_mul_of_nonneg_left (hbell_bound s) h1mw
              linarith [hdiff_bound s]
            _ = (1 + (1 - w) * G.γ) * ‖Vmix - Vstar‖ := by ring
        change |V_beh s - Vstar s| ≤ ((1 + (1 - w) * G.γ) / w) * ‖Vmix - Vstar‖
        rw [div_mul_eq_mul_div, le_div_iff₀ hw_pos]
        linarith
      have hmul := mul_le_mul_of_nonneg_left hbeh_le (div_nonneg hw0 hden_pos1.le)
      have hcancel : w / (1 + (1 - w) * G.γ) * (((1 + (1 - w) * G.γ) / w) * ‖Vmix - Vstar‖) =
          ‖Vmix - Vstar‖ := by
        field_simp [hw_pos.ne', hden_pos1.ne']
      linarith
  · have hnorm_le : ‖Vmix - Vstar‖ ≤ ((1 - w) * G.γ) * ‖Vmix - Vstar‖ + w * ‖V_beh - Vstar‖ := by
      have hnonneg : 0 ≤ ((1 - w) * G.γ) * ‖Vmix - Vstar‖ + w * ‖V_beh - Vstar‖ :=
        add_nonneg (mul_nonneg hk_nonneg (norm_nonneg _)) (mul_nonneg hw0 (norm_nonneg _))
      rw [pi_norm_le_iff_of_nonneg hnonneg]
      intro s
      have hbeh_s : |V_beh s - Vstar s| ≤ ‖V_beh - Vstar‖ := by
        simpa [Real.norm_eq_abs] using norm_le_pi_norm (V_beh - Vstar) s
      change |Vmix s - Vstar s| ≤ ((1 - w) * G.γ) * ‖Vmix - Vstar‖ + w * ‖V_beh - Vstar‖
      calc
        |Vmix s - Vstar s|
            = |(1 - w) * (G.bellman Vmix s - G.bellman Vstar s) + w * (V_beh s - Vstar s)| := by
              rw [hident s]
        _ ≤ |(1 - w) * (G.bellman Vmix s - G.bellman Vstar s)| + |w * (V_beh s - Vstar s)| :=
              abs_add_le _ _
        _ = (1 - w) * |G.bellman Vmix s - G.bellman Vstar s| + w * |V_beh s - Vstar s| := by
              rw [abs_mul, abs_of_nonneg h1mw, abs_mul, abs_of_nonneg hw0]
        _ ≤ (1 - w) * (G.γ * ‖Vmix - Vstar‖) + w * ‖V_beh - Vstar‖ := by
              have h1 := mul_le_mul_of_nonneg_left (hbell_bound s) h1mw
              have h2 := mul_le_mul_of_nonneg_left hbeh_s hw0
              linarith
        _ = ((1 - w) * G.γ) * ‖Vmix - Vstar‖ + w * ‖V_beh - Vstar‖ := by ring
    have hrearr : (1 - (1 - w) * G.γ) * ‖Vmix - Vstar‖ ≤ w * ‖V_beh - Vstar‖ := by linarith
    rw [div_mul_eq_mul_div, le_div_iff₀ hden_pos2]
    linarith

/-- Corollary 7C (Permanent Off-Policy Pollution Whenever `w > 0` and `V_beh ≠ V*`):
    mixing any suboptimal exploratory behavior value `V_beh ≠ V*` with any positive weight
    `0 < w < 1` strictly moves the unique fixed point away from `V*`. -/
theorem mixedValue_ne_optimalValue (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 < w) (hw1 : w < 1) (hγ1 : G.γ < 1)
    (hneq : V_beh ≠ G.optimalValue hγ1) :
    G.mixedValue w V_beh hw0.le hw1 hγ1 ≠ G.optimalValue hγ1 := by
  intro heq
  have hlb := (G.mixedValue_bias_bounds w V_beh hw0.le hw1 hγ1).1
  rw [heq, sub_self, norm_zero] at hlb
  have hden : 0 < 1 + (1 - w) * G.γ := by nlinarith [G.γ_nonneg]
  have hcoef : 0 < w / (1 + (1 - w) * G.γ) := div_pos hw0 hden
  have hnorm_pos : 0 < ‖V_beh - G.optimalValue hγ1‖ := norm_sub_pos_iff.mpr hneq
  have hprod_pos : 0 < w / (1 + (1 - w) * G.γ) * ‖V_beh - G.optimalValue hγ1‖ :=
    mul_pos hcoef hnorm_pos
  linarith

/-- Pointwise off-policy bias identity: at any state `s` where `T V_mix(s) = V*(s)`, the mixed
    fixed point incurs exact bias `V*(s) - V_mix(s) = w * (V*(s) - V_beh(s))`. -/
theorem mixedValue_pointwise_bias (w : ℝ) (V_beh : S → ℝ)
    (hw0 : 0 ≤ w) (hw1 : w < 1) (hγ1 : G.γ < 1) (s : S)
    (hbell : G.bellman (G.mixedValue w V_beh hw0 hw1 hγ1) s = G.optimalValue hγ1 s) :
    G.optimalValue hγ1 s - G.mixedValue w V_beh hw0 hw1 hγ1 s =
      w * (G.optimalValue hγ1 s - V_beh s) := by
  have hm : G.mixedValue w V_beh hw0 hw1 hγ1 s =
      (1 - w) * G.bellman (G.mixedValue w V_beh hw0 hw1 hγ1) s + w * V_beh s :=
    (congrFun (G.mixedValue_isFixedPt w V_beh hw0 hw1 hγ1) s).symm
  rw [hm, hbell]
  ring

end FiniteStateMixed

end Game

/-- Exploratory behavior-policy value on `trapGame` when `π_beh` plays suboptimal `stay` with
    probability `q` and optimal `exile` with probability `1 - q`:
    `V_beh(root) = 1 - q`, `V_beh(done) = 0`. -/
def trapBehValue (q : ℝ) : TrapState → ℝ
  | TrapState.root => 1 - q
  | TrapState.done => 0

/-- Exact fixed point of the mixed outcome + Bellman operator on `trapGame`:
    `V_mix(root) = 1 - w * q`, `V_mix(done) = 0`. -/
def trapMixedValue (w q : ℝ) : TrapState → ℝ
  | TrapState.root => 1 - w * q
  | TrapState.done => 0

lemma trapGame_mixedValue_eq (γ w q : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1)
    (hw0 : 0 ≤ w) (hw1 : w < 1) :
    (trapGame γ hγ).mixedValue w (trapBehValue q) hw0 hw1 hγ1 = trapMixedValue w q := by
  symm
  apply (trapGame γ hγ).mixedValue_unique w (trapBehValue q) hw0 hw1 hγ1
  funext s
  cases s with
  | root =>
    have hbell : (trapGame γ hγ).bellman (trapMixedValue w q) TrapState.root = 1 := by
      unfold Game.bellman Game.qValue trapGame trapMixedValue
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun a _ => ?_
        cases a <;> simp [edgeSign]
      · have hmem : TrapAct.exile ∈ (Finset.univ : Finset TrapAct) := Finset.mem_univ _
        have hle := Finset.le_sup' (f := fun a =>
          (match TrapState.root, a with | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
          γ * edgeSign false 0) hmem
        have h1 : (1 : ℝ) =
            (match TrapState.root, TrapAct.exile with
              | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
            γ * edgeSign false 0 := by simp [edgeSign]
        exact h1.le.trans hle
    unfold Game.mixedBellman
    rw [hbell]
    simp [trapBehValue, trapMixedValue]
    ring
  | done =>
    have hbell : (trapGame γ hγ).bellman (trapMixedValue w q) TrapState.done = 0 := by
      unfold Game.bellman Game.qValue trapGame trapMixedValue
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun a _ => ?_
        cases a <;> simp [edgeSign]
      · have hmem : TrapAct.stay ∈ (Finset.univ : Finset TrapAct) := Finset.mem_univ _
        have hle := Finset.le_sup' (f := fun a =>
          (match TrapState.done, a with | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
          γ * edgeSign false 0) hmem
        have h0 : (0 : ℝ) =
            (match TrapState.done, TrapAct.stay with
              | TrapState.root, TrapAct.exile => (1 : ℝ) | _, _ => 0) +
            γ * edgeSign false 0 := by simp [edgeSign]
        exact h0.le.trans hle
    unfold Game.mixedBellman
    rw [hbell]
    simp [trapBehValue, trapMixedValue]

/-- Theorem 7D (Concrete Off-Policy Outcome Pollution on `trapGame` vs. Clean Bellman Masking):
    on `trapGame`, suppose exploratory self-play plays suboptimal `stay` with probability `q > 0`,
    giving `V_beh(root) = 1 - q < 1 = V*(root)`. Then:
    1. Training with unmasked exploratory outcomes at ANY positive mixing weight `0 < w < 1`
       converges to `V_mix(root) = 1 - w * q < 1 = V*(root)` (permanent bias `w * q > 0`), while
    2. Masking exploratory outcomes (`w = 0`, clean Bellman-only fallback) preserves the exact
       optimal value `V_clean(root) = 1 = V*(root)` with zero bias. -/
theorem trapGame_offpolicy_outcome_pollution (γ w q : ℝ)
    (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hw0 : 0 < w) (hw1 : w < 1) (hq : 0 < q) :
    trapBehValue q TrapState.root < (trapGame γ hγ).optimalValue hγ1 TrapState.root ∧
    (trapGame γ hγ).mixedValue w (trapBehValue q) hw0.le hw1 hγ1 TrapState.root = 1 - w * q ∧
    (trapGame γ hγ).mixedValue w (trapBehValue q) hw0.le hw1 hγ1 TrapState.root <
      (trapGame γ hγ).optimalValue hγ1 TrapState.root ∧
    (trapGame γ hγ).optimalValue hγ1 TrapState.root -
      (trapGame γ hγ).mixedValue w (trapBehValue q) hw0.le hw1 hγ1 TrapState.root = w * q ∧
    (trapGame γ hγ).mixedValue 0 (trapBehValue q) le_rfl zero_lt_one hγ1 TrapState.root =
      (trapGame γ hγ).optimalValue hγ1 TrapState.root := by
  have hopt : (trapGame γ hγ).optimalValue hγ1 TrapState.root = 1 := by
    rw [trapGame_optimalValue_eq γ hγ hγ1]; rfl
  have hmix : (trapGame γ hγ).mixedValue w (trapBehValue q) hw0.le hw1 hγ1 TrapState.root =
      1 - w * q := by
    rw [trapGame_mixedValue_eq γ w q hγ hγ1 hw0.le hw1]; rfl
  have hclean : (trapGame γ hγ).mixedValue 0 (trapBehValue q) le_rfl zero_lt_one hγ1 TrapState.root =
      (trapGame γ hγ).optimalValue hγ1 TrapState.root :=
    congrFun ((trapGame γ hγ).mixedValue_zero_eq_optimalValue (trapBehValue q) hγ1) TrapState.root
  have hwq : 0 < w * q := mul_pos hw0 hq
  refine ⟨?_, hmix, ?_, ?_, hclean⟩
  · simp only [trapBehValue, hopt]; linarith
  · rw [hmix, hopt]; linarith
  · rw [hmix, hopt]; ring

/-! ### 8. Decided-Turn Dual Q Gate (`decided_turn_ok`, `is_decided_turn`, `--decided-rooted-prob 0.10`)

Formal verification that the updated decided-turn early-stop / rooted-skip gate in
`crates/games/minions/src/latgen.rs` (`decided_turn_ok` + `is_decided_turn` dual Q gate +
`--decided-rooted-prob 0.10`) preserves the convergence and zero-avoidance invariants above:

* `decidedTurnOk`: requires `board_turn = state.turn - board_start_turn ≥ decided_min_turn` uniformly
  across 1-pt and multi-point boards regardless of `turn_cap` (`decidedTurnOk_iff`).
* `dualQGate`: requires BOTH `|root_q - even_q| ≥ margin * eq_slope` AND `|root_q - 1/2| ≥ margin`,
  which is strictly more conservative than either single gate alone (`dualQGate_strictly_conservative`),
  blocks even multi-point boards (`dualQGate_blocks_even_board`) and close-match multi-point boards
  (`dualQGate_blocks_close_match`), and reduces identically to `|root_q - 1/2| ≥ margin` on 1-pt boards
  (`dualQGate_one_pt_iff`).
* Retaining rooted-Q evaluation on decided turns with strictly positive probability `p_rooted > 0`
  (specifically `p_rooted = 1 / 10` for `--decided-rooted-prob 0.10`) preserves a strictly positive
  per-step rooted coverage floor `p_rooted * ρ > 0`, so avoidance probability still vanishes exponentially
  and tends to `0` (`decided_rooted_prob_preserves_zero_avoidance`). -/

/-- Per-board turn gate (`latgen.rs::decided_turn_ok`): eligible iff `decidedMinTurn = 0` or
    `stateTurn - boardStartTurn ≥ decidedMinTurn` (saturating subtraction in `ℕ`). -/
def decidedTurnOk (stateTurn boardStartTurn decidedMinTurn : ℕ) : Bool :=
  decidedMinTurn == 0 || decidedMinTurn ≤ stateTurn - boardStartTurn

theorem decidedTurnOk_zero (stateTurn boardStartTurn : ℕ) :
    decidedTurnOk stateTurn boardStartTurn 0 = true := by
  simp [decidedTurnOk]

theorem decidedTurnOk_iff (stateTurn boardStartTurn decidedMinTurn : ℕ) (hpos : 0 < decidedMinTurn) :
    decidedTurnOk stateTurn boardStartTurn decidedMinTurn = true ↔
      decidedMinTurn ≤ stateTurn - boardStartTurn := by
  have hne : decidedMinTurn ≠ 0 := Nat.ne_of_gt hpos
  simp [decidedTurnOk, hne]

theorem decidedTurnOk_blocks_early (stateTurn boardStartTurn decidedMinTurn : ℕ)
    (hpos : 0 < decidedMinTurn) (hearly : stateTurn - boardStartTurn < decidedMinTurn) :
    decidedTurnOk stateTurn boardStartTurn decidedMinTurn = false := by
  have hne : decidedMinTurn ≠ 0 := Nat.ne_of_gt hpos
  have hnot : ¬ (decidedMinTurn ≤ stateTurn - boardStartTurn) := Nat.not_le_of_lt hearly
  simp [decidedTurnOk, hne, hnot]

/-- Single-criterion board-equity gate alone (`|rootQ - evenQ| ≥ margin * eqSlope`). -/
def boardOnlyGate (rootQ evenQ margin eqSlope : ℝ) : Prop :=
  margin * eqSlope ≤ |rootQ - evenQ|

/-- Single-criterion match-equity gate alone (`|rootQ - 1/2| ≥ margin`). -/
def matchOnlyGate (rootQ margin : ℝ) : Prop :=
  margin ≤ |rootQ - (1 / 2 : ℝ)|

/-- Dual Q gate (`latgen.rs::is_decided_turn`): decisive for BOTH the current board
    (`|rootQ - evenQ| ≥ margin * eqSlope`) AND the overall match (`|rootQ - 1/2| ≥ margin`). -/
def dualQGate (rootQ evenQ margin eqSlope : ℝ) : Prop :=
  boardOnlyGate rootQ evenQ margin eqSlope ∧ matchOnlyGate rootQ margin

/-- `dualQGate` is **strictly** more conservative than either single gate alone:
    (1) it implies both `boardOnlyGate` and `matchOnlyGate`,
    (2) there exist parameters passing `matchOnlyGate` that fail `dualQGate` (e.g., even 2-pt `1-0` board
        `rootQ = evenQ = 0.75, margin = 0.23, eqSlope = 0.50`), and
    (3) there exist parameters passing `boardOnlyGate` that fail `dualQGate` (e.g., close-match 2-pt `1-0`
        board `rootQ = 0.60, evenQ = 0.75, margin = 0.23, eqSlope = 0.50`). -/
theorem dualQGate_strictly_conservative :
    (∀ rootQ evenQ margin eqSlope,
      dualQGate rootQ evenQ margin eqSlope →
        boardOnlyGate rootQ evenQ margin eqSlope ∧ matchOnlyGate rootQ margin) ∧
    (∃ rootQ evenQ margin eqSlope,
      matchOnlyGate rootQ margin ∧ ¬ dualQGate rootQ evenQ margin eqSlope) ∧
    (∃ rootQ evenQ margin eqSlope,
      boardOnlyGate rootQ evenQ margin eqSlope ∧ ¬ dualQGate rootQ evenQ margin eqSlope) := by
  refine ⟨fun _ _ _ _ h => h, ?_, ?_⟩
  · refine ⟨3 / 4, 3 / 4, 23 / 100, 1 / 2, ?_, ?_⟩
    · simp only [matchOnlyGate]
      norm_num
    · simp only [dualQGate, boardOnlyGate, not_and]
      intro h1 _
      norm_num at h1
  · refine ⟨6 / 10, 3 / 4, 23 / 100, 1 / 2, ?_, ?_⟩
    · simp only [boardOnlyGate]
      norm_num
    · simp only [dualQGate, matchOnlyGate, not_and]
      intro _ h2
      norm_num at h2

/-- Even multi-point boards (`rootQ = evenQ`, e.g., `0.75` at 2-pt `1-0`) never trigger `dualQGate`. -/
theorem dualQGate_blocks_even_board (evenQ margin eqSlope : ℝ) (hm : 0 < margin) (hs : 0 < eqSlope) :
    ¬ dualQGate evenQ evenQ margin eqSlope := by
  intro h
  have h1 : margin * eqSlope ≤ |evenQ - evenQ| := h.1
  rw [sub_self, abs_zero] at h1
  have hprod : 0 < margin * eqSlope := mul_pos hm hs
  linarith

/-- Close-match multi-point boards (`|rootQ - 1/2| < margin`, e.g., `rootQ = 0.60` at 2-pt `1-0`
    heading to deciding `1-1` with `margin = 0.23`) never trigger `dualQGate`. -/
theorem dualQGate_blocks_close_match (rootQ evenQ margin eqSlope : ℝ)
    (hclose : |rootQ - (1 / 2 : ℝ)| < margin) :
    ¬ dualQGate rootQ evenQ margin eqSlope := fun h => by
  have h2 : margin ≤ |rootQ - (1 / 2 : ℝ)| := h.2
  linarith

/-- On 1-pt boards (`evenQ = 1/2`, `eqSlope = 1`), `dualQGate` reduces identically to `|rootQ - 1/2| ≥ margin`. -/
theorem dualQGate_one_pt_iff (rootQ margin : ℝ) :
    dualQGate rootQ (1 / 2 : ℝ) margin 1 ↔ margin ≤ |rootQ - (1 / 2 : ℝ)| := by
  simp [dualQGate, boardOnlyGate, matchOnlyGate]

/-- Theorem 8A (Positive `--decided-rooted-prob` Preserves Zero Perpetual Avoidance):
    When decided turns (`decidedTurnOk ∧ dualQGate`) still retain rooted-Q evaluation with probability
    `0 < p_rooted ≤ 1` (e.g. `p_rooted = 1 / 10` for `--decided-rooted-prob 0.10`), while non-decided
    turns retain rooted-Q with probability `1`, the per-step rooted hit probability along any reachable
    length-`L` trajectory with policy floor `0 < ρ ≤ 1` is at least `(p_rooted * ρ) ^ L > 0`, so the
    multi-game avoidance probability decays exponentially and tends to `0` as `M → ∞`. -/
theorem decided_rooted_prob_preserves_zero_avoidance {L : ℕ} {p_rooted ρ p : ℝ}
    (hp_r0 : 0 < p_rooted) (hp_r1 : p_rooted ≤ 1)
    (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1)
    (hp_ge : (p_rooted * ρ) ^ L ≤ p) (hp_le : p ≤ 1) :
    0 < p_rooted * ρ ∧ p_rooted * ρ ≤ 1 ∧
    (∀ M : ℕ, (1 - p) ^ M ≤ Real.exp (-(M : ℝ) * (p_rooted * ρ) ^ L)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p) ^ M) Filter.atTop (nhds 0) := by
  have hprod0 : 0 < p_rooted * ρ := mul_pos hp_r0 hρ0
  have hprod1 : p_rooted * ρ ≤ 1 := by nlinarith
  have hp0 : 0 < p := lt_of_lt_of_le (pow_pos hprod0 L) hp_ge
  refine ⟨hprod0, hprod1, fun M => ?_, avoidance_prob_tendsto_zero hp0 hp_le⟩
  have h := avoidance_prob_le_exp (M := M) hprod0 hprod1 hp_ge hp_le
  exact le_trans h.1 h.2

/-- Concrete instantiation for production `--decided-rooted-prob 0.10` (`p_rooted = 1 / 10`). -/
theorem decided_rooted_prob_010_zero_avoidance {L : ℕ} {ρ p : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1)
    (hp_ge : ((1 / 10 : ℝ) * ρ) ^ L ≤ p) (hp_le : p ≤ 1) :
    (∀ M : ℕ, (1 - p) ^ M ≤ Real.exp (-(M : ℝ) * ((1 / 10 : ℝ) * ρ) ^ L)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p) ^ M) Filter.atTop (nhds 0) := by
  have h := decided_rooted_prob_preserves_zero_avoidance
    (by norm_num : (0 : ℝ) < 1 / 10) (by norm_num : (1 / 10 : ℝ) ≤ 1) hρ0 hρ1 hp_ge hp_le
  exact ⟨h.2.2.1, h.2.2.2⟩

end Minions.Convergence
