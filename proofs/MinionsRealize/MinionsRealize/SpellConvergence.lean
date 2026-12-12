import MinionsRealize.Convergence
import MinionsRealize.SpellPipelineComplete

/-!
# Full-46 Spell-Era Memoryless-Belief Stochastic Self-Play Convergence

Formal machine-checked convergence theory for **single-turn optimal play under memoryless Markov
beliefs** in Full-46 Spell-Era Minions (both players observe the public board state plus their own
private spell hand, and share the same memoryless belief `μ(· | obs)` over the opponent's hidden
hand and random deck / Offer-3 draws; memory-ful inter-turn Nash equilibrium / CFR is explicitly
out of scope and left as future work).

## Main results

1. **Memoryless-Belief Stochastic Zero-Sum Game (`StochasticBeliefGame`)**:
   - `StochasticBeliefGame`: finite observation/state space `Obs`, finite hidden-world / chance
     space `World`, memoryless Markov belief `μ(o) ∈ Δ(World)` (covering both opponent hidden hand
     resampling and random deck/Offer-3 draws), general turn-flip `opp` via `edgeSign`.
   - `expectimaxBellman` (`T_mem`): takes `max_{a ∈ A(o)}` over legal mover actions **before**
     taking `E_{w ~ μ(o)}` over hidden worlds / chance outcomes:
     `T_mem(V)(o) = max_{a ∈ A(o)} ∑_w μ(o, w) * (R(o, w, a) + γ * edgeSign(opp, V(next(o, w, a))))`.
   - `expectimaxBellman_contracting`, `optimalValue` (`V*_mem`), `approx_value_iter_bound`,
     `approx_value_iter_from_search_and_nn`: sup-norm `γ`-contraction, unique fixed point `V*_mem`,
     and approximate value iteration bound `‖V_k - V*_mem‖ ≤ γ^k ‖V_0 - V*_mem‖ + ε / (1 - γ)`.
   - `greedy_policy_suboptimality`, `approx_vi_greedy_suboptimality`,
     `approx_vi_asymptotic_suboptimality`, `lookahead_greedy_suboptimality`,
     `policyValue_le_optimalValue_of_consistent`: near-greedy suboptimality
     `‖V*_mem - V^π_mem‖ ≤ (2 * γ * η + ε_pol) / (1 - γ)` against a best-responding memoryless
     opponent (and `≤ (2 * ε + ε_pol) / (1 - γ)` for 1-step Q-lookahead).
   - **Undiscounted Finite-Horizon (`γ ≤ 1`) `d`-Stage Factored Bound & Pareto Dominance**:
     - `finite_horizon_value_error`, `finite_horizon_greedy_suboptimality`,
       `finite_horizon_approx_bound`, `factored_spell_turn_error`,
       `factored_spell_horizon_suboptimality` (`≤ 2 * H * d * ε_stage`), instantiated for the
       6-stage (`spell_6stage_horizon_suboptimality`, `12 * H * ε_stage`) and 8-stage
       (`spell_8stage_horizon_suboptimality`, `16 * H * ε_stage`) Full-46 spell pipelines.
     - `dominance_complete_expectimaxBellman_eq`, `pareto_6stage_dominance_value_ge`,
       `pareto_pipeline_global_horizon_suboptimality`: composing with
       `Minions.SpellPipelineComplete.pipeline_6stage_pareto_dominance_complete` proves that
       restricting to Pareto-minimal 6-stage realizations incurs **zero** dominance-pruning loss
       for any dominance-monotone continuation value, yielding global horizon suboptimality
       `≤ 2 * H * d * ε_stage` against the unrestricted operational game.

2. **Clairvoyance / Strategy-Fusion Bias vs. Unbiased Belief-Averaged Search**:
   - **Jensen / Clairvoyance Overestimation Theorem**:
     - `expectimaxBellman_le_clairvoyantBellman`: `T_mem(V)(o) ≤ T_clair(V)(o)` pointwise for ALL
       `StochasticBeliefGame`s and ALL `V`.
     - `optimalValue_le_clairvoyantValue_of_monotone`: `V*_mem ≤ V*_clair` pointwise whenever
       transitions are same-side (`opp = false`).
     - `optimalValue_le_heroClairvoyantValue`: in general two-player zero-sum games with arbitrary
       `opp` matching `isHero`, giving Hero clairvoyance against a memoryless opponent strictly
       weakens the bound upward: `V*_mem(o) ≤ V*_{clair,hero}(o)` at every Hero observation.
   - **Strict Clairvoyance / Hedging Failure Counterexample (`hedgeGame`)**:
     - Explicit 2-world (`oppHasWard`, `oppHasRemoval`), 3-action (`allInSpell`, `greedyBoard`,
       `safeHedge`) spell game where `V*_mem(root) = 3/4 < 1 = V*_clair(root)`,
       `safeHedge` is the unique optimal memoryless action, yet omniscient / single-world peeking
       (`argmax_a Q(root, w, a)`) NEVER selects `safeHedge` in ANY world `w` and suffers permanent
       exploitability gap `1/4 > 0` even with an exact (`ε = 0`) neural network!
   - **Root-Averaged Determinization (`K`-world PIMC) vs. Majority-Vote Counterexample**:
     - `rootAvgPIMC_suboptimality`, `rootAvgPIMC_policy_suboptimality`,
       `rootAvgPIMC_finite_horizon_suboptimality`: root-averaged `K`-world Q-evaluation
       `Q_hat(a) = (1/K) ∑ Q(o, w_i, a)` incurs per-step loss `≤ 2 * ε_det` (global discounted
       `≤ 2 * ε_det / (1 - γ)`, finite-horizon `≤ 2 * H * ε_det`).
     - `majorityVote_vs_rootAvg_counterexample`: explicit 3-world (`K = 3`), 2-action counterexample
       where majority-vote-of-argmax picks strictly suboptimal `risky` (2 votes to 1, expected value
       `2/5`) while root-averaged Q picks the exact optimum `hedge` (expected value `1/2`, gap
       `1/10 > 0`).
     - `visitWeightedPIMC_survival_bias_counterexample`: explicit 4-world (`K = 4`) counterexample
       showing visit-weighted Q aggregation (`(∑ n_i Q_i)/(∑ n_i)`) suffers survival bias
       (`903/1030 > 1/2`) and picks strictly suboptimal `risky` (true mean `3/10`) over `hedge`
       (`1/2`), whereas unweighted `rootAvgQ` picks the exact optimum.
   - **Zero-Leakage Observation Regression Lemma**:
     - `obs_regression_pythagorean_pointwise`, `obs_regression_pythagorean`,
       `obs_regression_minimizer`: conditional expectation `E[Y | o]` uniquely minimizes squared
       error over observation-only functions `f : Obs → ℝ` (`E[(Y - f(o))^2] = E[(Y - E[Y|o])^2] +
       E[(E[Y|o] - f(o))^2]`).
     - `unbiased_target_recovers_expectimax` & `clairvoyant_target_recovers_biased_clair`:
       training a zero-leakage observation-only value head on unbiased targets recovers `T_mem(V)`
       (converging to `V*_mem`), whereas training the SAME zero-leakage network on clairvoyant
       search targets converges to the biased `T_clair(V)` / `V*_clair`!

3. **Multi-Stage Spell Pipeline Non-Starvation & Stage-Weight Necessity**:
   - `multistage_puct_visits_every_action`,
     `multistage_spell_pipeline_zero_avoidance`, `spell_6stage_zero_avoidance`,
     `spell_8stage_zero_avoidance`: lifting `puct_visits_every_action_priorFloor` across all `d`
     sequential spell stages (`d = 6` or `8`) proves strictly positive single-turn hit probability
     and zero perpetual avoidance `(1 - p)^M → 0` for every legal spell turn.
   - `single_stage_starvation_counterexample` & `zero_stage_weight_starvation`: if even ONE spell
     stage (e.g., `CombatSpells` or `S0_ALT_CARD`) lacks a positive prior floor (with `P_0 = 0` and
     negative FPU) or receives zero training weight / budget, the winning spell line has zero hit
     probability (`(1 - 0)^M = 1` forever) and `V*_mem(root) - V_k(root) = Δ > 0` for all `k : ℕ`,
     even when all other stages have exact (`ε = 0`) convergence!
-/

namespace Minions.SpellConvergence

open scoped BigOperators NNReal
open Minions.Convergence
open Minions.SpellPipelineComplete

/-! ### 1. Memoryless-Belief Stochastic Zero-Sum Game (`StochasticBeliefGame`) -/

/-- A finite-action two-player zero-sum game with memoryless Markov beliefs `belief o ∈ Δ(World)`.
    Each observation `o : Obs` summarizes the public board state plus the active mover's private
    spell hand; `belief o w` is the shared memoryless probability of hidden world / chance outcome
    `w : World` (jointly modeling opponent's hidden hand and random deck / Offer-3 draws).
    General turn flips (`opp o w a = true` flips perspective via `edgeSign`, `false` preserves the
    mover's perspective for mid-turn stages or Necromancer-kill resets). -/
structure StochasticBeliefGame (Obs World Act : Type*) [Fintype World] where
  actions : Obs → Finset Act
  actions_nonempty : ∀ o, (actions o).Nonempty
  belief : Obs → World → ℝ
  belief_nonneg : ∀ o w, 0 ≤ belief o w
  belief_sum_one : ∀ o, ∑ w : World, belief o w = 1
  step : Obs → World → Act → Obs
  reward : Obs → World → Act → ℝ
  opp : Obs → World → Act → Bool
  γ : ℝ
  γ_nonneg : 0 ≤ γ

namespace StochasticBeliefGame

variable {Obs World Act : Type*} [Fintype World] (G : StochasticBeliefGame Obs World Act)

/-- World-conditioned state-action value `Q_V(o, w, a)`. -/
def worldQ (V : Obs → ℝ) (o : Obs) (w : World) (a : Act) : ℝ :=
  G.reward o w a + G.γ * edgeSign (G.opp o w a) (V (G.step o w a))

/-- Memoryless-belief expected action value `E_{w ~ μ(o)}[Q_V(o, w, a)]`. -/
def expectedQ (V : Obs → ℝ) (o : Obs) (a : Act) : ℝ :=
  ∑ w : World, G.belief o w * G.worldQ V o w a

/-- Memoryless-belief expectimax Bellman operator `T_mem`: takes `max_{a ∈ A(o)}` over legal
    mover actions BEFORE taking expectation over hidden worlds / chance outcomes. -/
def expectimaxBellman (V : Obs → ℝ) (o : Obs) : ℝ :=
  (G.actions o).sup' (G.actions_nonempty o) (G.expectedQ V o)

/-- Policy-vs-best-response memoryless Bellman operator `T_mem^π`: controlled observations play
    `π o`, while uncontrolled observations (a best-responding memoryless opponent) maximize
    `expectedQ V o a` over all legal actions `A(o)`. -/
def policyBellman (controlled : Obs → Bool) (π : Obs → Act) (V : Obs → ℝ) (o : Obs) : ℝ :=
  if controlled o then G.expectedQ V o (π o) else G.expectimaxBellman V o

lemma abs_worldQ_sub (U V : Obs → ℝ) (o : Obs) (w : World) (a : Act) :
    |G.worldQ U o w a - G.worldQ V o w a| = G.γ * |U (G.step o w a) - V (G.step o w a)| := by
  unfold worldQ
  have hsub :
      (G.reward o w a + G.γ * edgeSign (G.opp o w a) (U (G.step o w a))) -
      (G.reward o w a + G.γ * edgeSign (G.opp o w a) (V (G.step o w a))) =
      G.γ * (edgeSign (G.opp o w a) (U (G.step o w a)) -
             edgeSign (G.opp o w a) (V (G.step o w a))) := by ring
  rw [hsub, abs_mul, abs_of_nonneg G.γ_nonneg, abs_edgeSign_sub]

lemma abs_expectedQ_sub_le {U V : Obs → ℝ} {B : ℝ}
    (hUV : ∀ o, |U o - V o| ≤ B) (o : Obs) (a : Act) :
    |G.expectedQ U o a - G.expectedQ V o a| ≤ G.γ * B := by
  unfold expectedQ
  rw [← Finset.sum_sub_distrib]
  have hrew :
      ∑ w : World, (G.belief o w * G.worldQ U o w a - G.belief o w * G.worldQ V o w a) =
      ∑ w : World, G.belief o w * (G.worldQ U o w a - G.worldQ V o w a) := by
    refine Finset.sum_congr rfl fun w _ => by ring
  rw [hrew]
  calc
    |∑ w : World, G.belief o w * (G.worldQ U o w a - G.worldQ V o w a)|
        ≤ ∑ w : World, |G.belief o w * (G.worldQ U o w a - G.worldQ V o w a)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ = ∑ w : World, G.belief o w * |G.worldQ U o w a - G.worldQ V o w a| := by
          refine Finset.sum_congr rfl fun w _ => ?_
          rw [abs_mul, abs_of_nonneg (G.belief_nonneg o w)]
    _ ≤ ∑ w : World, G.belief o w * (G.γ * B) := by
          refine Finset.sum_le_sum fun w _ => ?_
          apply mul_le_mul_of_nonneg_left _ (G.belief_nonneg o w)
          rw [G.abs_worldQ_sub]
          exact mul_le_mul_of_nonneg_left (hUV (G.step o w a)) G.γ_nonneg
    _ = (∑ w : World, G.belief o w) * (G.γ * B) := (Finset.sum_mul _ _ _).symm
    _ = G.γ * B := by rw [G.belief_sum_one o, one_mul]

/-- Pointwise `γ`-contraction of the memoryless-belief expectimax Bellman operator `T_mem`. -/
theorem expectimaxBellman_contraction_pointwise {U V : Obs → ℝ} {B : ℝ}
    (hUV : ∀ o, |U o - V o| ≤ B) :
    ∀ o, |G.expectimaxBellman U o - G.expectimaxBellman V o| ≤ G.γ * B := by
  intro o
  apply abs_sup'_sub_sup'_le (G.actions_nonempty o)
  intro a _
  exact G.abs_expectedQ_sub_le hUV o a

/-- Pointwise `γ`-contraction of the memoryless policy-vs-best-response operator `T_mem^π`. -/
theorem policyBellman_contraction_pointwise (controlled : Obs → Bool) (π : Obs → Act)
    {U V : Obs → ℝ} {B : ℝ} (hUV : ∀ o, |U o - V o| ≤ B) :
    ∀ o, |G.policyBellman controlled π U o - G.policyBellman controlled π V o| ≤ G.γ * B := by
  intro o
  unfold policyBellman
  cases controlled o
  · simpa using G.expectimaxBellman_contraction_pointwise hUV o
  · simp only [↓reduceIte]
    exact G.abs_expectedQ_sub_le hUV o (π o)

/-- Non-expansiveness of `T_mem` whenever `γ ≤ 1` (including undiscounted `γ = 1`). -/
lemma expectimaxBellman_nonexpansive (hγ1 : G.γ ≤ 1)
    {U V : Obs → ℝ} {B : ℝ} (hB : 0 ≤ B) (hUV : ∀ o, |U o - V o| ≤ B) :
    ∀ o, |G.expectimaxBellman U o - G.expectimaxBellman V o| ≤ B := by
  intro o
  have h := G.expectimaxBellman_contraction_pointwise hUV o
  nlinarith

/-- Exact finite-`k` geometric error bound for approximate memoryless expectimax value iteration. -/
theorem approx_value_iter_pointwise_exact {Vstar : Obs → ℝ} {V : ℕ → Obs → ℝ} {D₀ ε : ℝ}
    (hγ1 : G.γ < 1)
    (hfix : G.expectimaxBellman Vstar = Vstar)
    (hinit : ∀ o, |V 0 o - Vstar o| ≤ D₀)
    (hstep : ∀ k o, |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε) :
    ∀ k o, |V k o - Vstar o| ≤ G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ) := by
  intro k
  induction k with
  | zero =>
    intro o
    simpa using hinit o
  | succ k ih =>
    intro o
    have h1 : |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε := hstep k o
    have h2 : |G.expectimaxBellman (V k) o - G.expectimaxBellman Vstar o| ≤
        G.γ * (G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ)) :=
      G.expectimaxBellman_contraction_pointwise ih o
    have htri : |V (k + 1) o - Vstar o| ≤
        |V (k + 1) o - G.expectimaxBellman (V k) o| +
        |G.expectimaxBellman (V k) o - G.expectimaxBellman Vstar o| := by
      have hVstar : G.expectimaxBellman Vstar o = Vstar o := congrFun hfix o
      rw [hVstar]
      exact abs_sub_le (V (k + 1) o) (G.expectimaxBellman (V k) o) (Vstar o)
    have h1mg : 1 - G.γ ≠ 0 := by linarith
    have halg :
        ε + G.γ * (G.γ ^ k * D₀ + ε * (1 - G.γ ^ k) / (1 - G.γ)) =
        G.γ ^ (k + 1) * D₀ + ε * (1 - G.γ ^ (k + 1)) / (1 - G.γ) := by
      field_simp [h1mg]
      ring
    linarith

/-- Pointwise asymptotic-form error bound for approximate expectimax value iteration. -/
theorem approx_value_iter_pointwise {Vstar : Obs → ℝ} {V : ℕ → Obs → ℝ} {D₀ ε : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε)
    (hfix : G.expectimaxBellman Vstar = Vstar)
    (hinit : ∀ o, |V 0 o - Vstar o| ≤ D₀)
    (hstep : ∀ k o, |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε) :
    ∀ k o, |V k o - Vstar o| ≤ G.γ ^ k * D₀ + ε / (1 - G.γ) := by
  intro k o
  have hex := G.approx_value_iter_pointwise_exact hγ1 hfix hinit hstep k o
  have hpow : 0 ≤ G.γ ^ k := pow_nonneg G.γ_nonneg k
  have h1mg : 0 < 1 - G.γ := by linarith
  have hdiv : ε * (1 - G.γ ^ k) / (1 - G.γ) ≤ ε / (1 - G.γ) := by
    apply div_le_div_of_nonneg_right _ h1mg.le
    nlinarith
  linarith

section FiniteObs

variable [Fintype Obs]

/-- Theorem 1A (Sup-norm `γ`-Contraction of `T_mem`): on a finite observation space `Obs`,
    the memoryless-belief expectimax Bellman operator is `ContractingWith ⟨γ, _⟩` in sup-norm. -/
theorem expectimaxBellman_contracting (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ G.expectimaxBellman := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.expectimaxBellman U - G.expectimaxBellman V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro o
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.expectimaxBellman_contraction_pointwise hbound o

/-- Unique optimal memoryless-belief value function `V*_mem` via Banach's fixed-point theorem. -/
noncomputable def optimalValue (hγ1 : G.γ < 1) : Obs → ℝ :=
  (G.expectimaxBellman_contracting hγ1).fixedPoint G.expectimaxBellman

theorem optimalValue_isFixedPt (hγ1 : G.γ < 1) :
    G.expectimaxBellman (G.optimalValue hγ1) = G.optimalValue hγ1 :=
  (G.expectimaxBellman_contracting hγ1).fixedPoint_isFixedPt

theorem optimalValue_unique (hγ1 : G.γ < 1) {V : Obs → ℝ} (hV : G.expectimaxBellman V = V) :
    V = G.optimalValue hγ1 :=
  (G.expectimaxBellman_contracting hγ1).fixedPoint_unique hV

/-- Sup-norm `γ`-contraction of the policy-vs-best-response memoryless operator `T_mem^π`. -/
theorem policyBellman_contracting (controlled : Obs → Bool) (π : Obs → Act) (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ (G.policyBellman controlled π) := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.policyBellman controlled π U - G.policyBellman controlled π V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro o
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.policyBellman_contraction_pointwise controlled π hbound o

/-- Unique value function `V^π_mem` of memoryless policy `π` played on `controlled` observations
    against a best-responding memoryless opponent on uncontrolled observations. -/
noncomputable def policyValue (controlled : Obs → Bool) (π : Obs → Act) (hγ1 : G.γ < 1) :
    Obs → ℝ :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint (G.policyBellman controlled π)

theorem policyValue_isFixedPt (controlled : Obs → Bool) (π : Obs → Act) (hγ1 : G.γ < 1) :
    G.policyBellman controlled π (G.policyValue controlled π hγ1) =
      G.policyValue controlled π hγ1 :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint_isFixedPt

theorem policyValue_unique (controlled : Obs → Bool) (π : Obs → Act) (hγ1 : G.γ < 1)
    {V : Obs → ℝ} (hV : G.policyBellman controlled π V = V) :
    V = G.policyValue controlled π hγ1 :=
  (G.policyBellman_contracting controlled π hγ1).fixedPoint_unique hV

/-- Theorem 1B (Approximate Value Iteration Bound):
    `‖V_k - V*_mem‖ ≤ γ^k * ‖V_0 - V*_mem‖ + ε / (1 - γ)`. -/
theorem approx_value_iter_bound {V : ℕ → Obs → ℝ} {ε : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε)
    (hstep : ∀ k o, |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε) (k : ℕ) :
    ‖V k - G.optimalValue hγ1‖ ≤
      G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + ε / (1 - G.γ) := by
  have h1mg : 0 < 1 - G.γ := by linarith
  have hnonneg : 0 ≤ G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + ε / (1 - G.γ) :=
    add_nonneg (mul_nonneg (pow_nonneg G.γ_nonneg k) (norm_nonneg _))
      (div_nonneg hε h1mg.le)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro o
  have hinit : ∀ x, |V 0 x - G.optimalValue hγ1 x| ≤ ‖V 0 - G.optimalValue hγ1‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (V 0 - G.optimalValue hγ1) x
  simpa [Real.norm_eq_abs] using
    G.approx_value_iter_pointwise hγ1 hε (G.optimalValue_isFixedPt hγ1) hinit hstep k o

/-- Search + NN error decomposition for approximate memoryless expectimax value iteration:
    if belief-averaged search approximates `expectedQ (V k) o a` within `ε_search` and the
    observation-only NN fits the backup within `ε_nn`, then
    `‖V_k - V*_mem‖ ≤ γ^k * ‖V_0 - V*_mem‖ + (ε_nn + ε_search) / (1 - γ)`. -/
theorem approx_value_iter_from_search_and_nn
    {V : ℕ → Obs → ℝ} {Q_search : ℕ → Obs → Act → ℝ} {ε_nn ε_search : ℝ}
    (hγ1 : G.γ < 1) (hε_nn : 0 ≤ ε_nn) (hε_search : 0 ≤ ε_search)
    (hsearch : ∀ k o, ∀ a ∈ G.actions o, |Q_search k o a - G.expectedQ (V k) o a| ≤ ε_search)
    (hnn : ∀ k o,
      |V (k + 1) o - (G.actions o).sup' (G.actions_nonempty o) (Q_search k o)| ≤ ε_nn)
    (k : ℕ) :
    ‖V k - G.optimalValue hγ1‖ ≤
      G.γ ^ k * ‖V 0 - G.optimalValue hγ1‖ + (ε_nn + ε_search) / (1 - G.γ) := by
  refine G.approx_value_iter_bound hγ1 (add_nonneg hε_nn hε_search) ?_ k
  intro j o
  have ht1 := hnn j o
  have ht2 :
      |(G.actions o).sup' (G.actions_nonempty o) (Q_search j o) - G.expectimaxBellman (V j) o| ≤
      ε_search :=
    abs_sup'_sub_sup'_le (G.actions_nonempty o) (hsearch j o)
  have htri := abs_sub_le (V (j + 1) o)
    ((G.actions o).sup' (G.actions_nonempty o) (Q_search j o)) (G.expectimaxBellman (V j) o)
  linarith

/-- Theorem 1C (Greedy / Near-Greedy Policy Suboptimality vs. Best-Responding Memoryless Opponent):
    if `‖V_hat - V*_mem‖ ≤ η` and `π` is `ε_pol`-near-greedy w.r.t. `expectedQ V_hat` on every
    controlled observation, then `‖V*_mem - V^π_mem‖ ≤ (2 * γ * η + ε_pol) / (1 - γ)`. -/
theorem greedy_policy_suboptimality
    (controlled : Obs → Bool) (π : Obs → Act) {V_hat : Obs → ℝ} {η ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hη : 0 ≤ η) (hε_pol : 0 ≤ ε_pol)
    (hV : ‖V_hat - G.optimalValue hγ1‖ ≤ η)
    (hlegal : ∀ o, controlled o = true → π o ∈ G.actions o)
    (hgreedy : ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, G.expectedQ V_hat o a ≤ G.expectedQ V_hat o (π o) + ε_pol) :
    ‖G.optimalValue hγ1 - G.policyValue controlled π hγ1‖ ≤
      (2 * G.γ * η + ε_pol) / (1 - G.γ) := by
  set Vstar := G.optimalValue hγ1
  set Vpi := G.policyValue controlled π hγ1
  have h1mg : 0 < 1 - G.γ := by linarith
  have hstep_bound : ∀ o, |Vstar o - Vpi o| ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    intro o
    have hVstar_eq : Vstar o = G.expectimaxBellman Vstar o :=
      (congrFun (G.optimalValue_isFixedPt hγ1) o).symm
    have hVpi_eq : Vpi o = G.policyBellman controlled π Vpi o :=
      (congrFun (G.policyValue_isFixedPt controlled π hγ1) o).symm
    rw [hVstar_eq, hVpi_eq]
    have htri := abs_sub_le (G.expectimaxBellman Vstar o) (G.policyBellman controlled π Vstar o)
      (G.policyBellman controlled π Vpi o)
    have hdiff_bound : ∀ x, |Vstar x - Vpi x| ≤ ‖Vstar - Vpi‖ := fun x => by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm (Vstar - Vpi) x
    have hcontr : |G.policyBellman controlled π Vstar o - G.policyBellman controlled π Vpi o| ≤
        G.γ * ‖Vstar - Vpi‖ :=
      G.policyBellman_contraction_pointwise controlled π hdiff_bound o
    have hone : |G.expectimaxBellman Vstar o - G.policyBellman controlled π Vstar o| ≤
        2 * G.γ * η + ε_pol := by
      unfold policyBellman
      cases hc : controlled o
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        nlinarith [G.γ_nonneg]
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions o, |G.expectedQ Vstar o a - G.expectedQ V_hat o a| ≤
            G.γ * η := by
          intro a _
          refine G.abs_expectedQ_sub_le (fun x => ?_) o a
          rw [abs_sub_comm]
          have h1 : |V_hat x - Vstar x| ≤ ‖V_hat - Vstar‖ := by
            simpa [Real.norm_eq_abs] using norm_le_pi_norm (V_hat - Vstar) x
          linarith
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty o) (hlegal o hc)
          hqdiff (hgreedy o hc)
        unfold expectimaxBellman
        rw [abs_of_nonneg hloss.1]
        linarith [hloss.2]
    linarith
  have hnorm_le : ‖Vstar - Vpi‖ ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    have hnonneg : 0 ≤ (2 * G.γ * η + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
      nlinarith [G.γ_nonneg, norm_nonneg (Vstar - Vpi)]
    rw [pi_norm_le_iff_of_nonneg hnonneg]
    intro o
    simpa [Real.norm_eq_abs] using hstep_bound o
  have hrearr : (1 - G.γ) * ‖Vstar - Vpi‖ ≤ 2 * G.γ * η + ε_pol := by linarith
  exact (le_div_iff₀ h1mg).mpr (by linarith)

/-- End-to-end finite-generation `ε → δ` suboptimality for memoryless approximate value iteration. -/
theorem approx_vi_greedy_suboptimality
    (controlled : Obs → Bool) {V : ℕ → Obs → ℝ} {π : ℕ → Obs → Act} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hstep : ∀ k o, |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε)
    (hlegal : ∀ k o, controlled o = true → π k o ∈ G.actions o)
    (hgreedy : ∀ k o, controlled o = true →
      ∀ a ∈ G.actions o, G.expectedQ (V k) o a ≤ G.expectedQ (V k) o (π k o) + ε_pol)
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

/-- Explicit asymptotic `ε → δ` convergence for memoryless approximate value iteration. -/
theorem approx_vi_asymptotic_suboptimality
    (controlled : Obs → Bool) {V : ℕ → Obs → ℝ} {π : ℕ → Obs → Act} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hstep : ∀ k o, |V (k + 1) o - G.expectimaxBellman (V k) o| ≤ ε)
    (hlegal : ∀ k o, controlled o = true → π k o ∈ G.actions o)
    (hgreedy : ∀ k o, controlled o = true →
      ∀ a ∈ G.actions o, G.expectedQ (V k) o a ≤ G.expectedQ (V k) o (π k o) + ε_pol)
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
      have hmul : G.γ ^ (k + 1) * (2 * D₀) < τ * (1 - G.γ) :=
        (lt_div_iff₀ (by positivity : (0 : ℝ) < 2 * D₀)).mp hpow_lt
      linarith
    linarith

/-- 1-Step Belief-Averaged Q-Lookahead Greedy Suboptimality:
    if `Q_hat` approximates `expectedQ V*_mem` within `ε` on all legal actions, then an
    `ε_pol`-near-greedy policy satisfies `‖V*_mem - V^π_mem‖ ≤ (2 * ε + ε_pol) / (1 - γ)`. -/
theorem lookahead_greedy_suboptimality
    (controlled : Obs → Bool) (π : Obs → Act) {Q_hat : Obs → Act → ℝ} {ε ε_pol : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hQ : ∀ o, ∀ a ∈ G.actions o, |Q_hat o a - G.expectedQ (G.optimalValue hγ1) o a| ≤ ε)
    (hlegal : ∀ o, controlled o = true → π o ∈ G.actions o)
    (hgreedy : ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Q_hat o a ≤ Q_hat o (π o) + ε_pol) :
    ‖G.optimalValue hγ1 - G.policyValue controlled π hγ1‖ ≤
      (2 * ε + ε_pol) / (1 - G.γ) := by
  set Vstar := G.optimalValue hγ1
  set Vpi := G.policyValue controlled π hγ1
  have h1mg : 0 < 1 - G.γ := by linarith
  have hstep_bound : ∀ o, |Vstar o - Vpi o| ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    intro o
    have hVstar_eq : Vstar o = G.expectimaxBellman Vstar o :=
      (congrFun (G.optimalValue_isFixedPt hγ1) o).symm
    have hVpi_eq : Vpi o = G.policyBellman controlled π Vpi o :=
      (congrFun (G.policyValue_isFixedPt controlled π hγ1) o).symm
    rw [hVstar_eq, hVpi_eq]
    have htri := abs_sub_le (G.expectimaxBellman Vstar o) (G.policyBellman controlled π Vstar o)
      (G.policyBellman controlled π Vpi o)
    have hdiff_bound : ∀ x, |Vstar x - Vpi x| ≤ ‖Vstar - Vpi‖ := fun x => by
      simpa [Real.norm_eq_abs] using norm_le_pi_norm (Vstar - Vpi) x
    have hcontr : |G.policyBellman controlled π Vstar o - G.policyBellman controlled π Vpi o| ≤
        G.γ * ‖Vstar - Vpi‖ :=
      G.policyBellman_contraction_pointwise controlled π hdiff_bound o
    have hone : |G.expectimaxBellman Vstar o - G.policyBellman controlled π Vstar o| ≤
        2 * ε + ε_pol := by
      unfold policyBellman
      cases hc : controlled o
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        linarith
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions o, |G.expectedQ Vstar o a - Q_hat o a| ≤ ε := fun a ha => by
          rw [abs_sub_comm]
          exact hQ o a ha
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty o) (hlegal o hc)
          hqdiff (hgreedy o hc)
        unfold expectimaxBellman
        rw [abs_of_nonneg hloss.1]
        exact hloss.2
    linarith
  have hnorm_le : ‖Vstar - Vpi‖ ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
    have hnonneg : 0 ≤ (2 * ε + ε_pol) + G.γ * ‖Vstar - Vpi‖ := by
      nlinarith [G.γ_nonneg, norm_nonneg (Vstar - Vpi)]
    rw [pi_norm_le_iff_of_nonneg hnonneg]
    intro o
    simpa [Real.norm_eq_abs] using hstep_bound o
  have hrearr : (1 - G.γ) * ‖Vstar - Vpi‖ ≤ 2 * ε + ε_pol := by linarith
  exact (le_div_iff₀ h1mg).mpr (by linarith)

/-- Sign / dominance property of two-player zero-sum exploitability in a `StochasticBeliefGame`:
    whenever `opp o w a` matches a side assignment `isHero : Obs → Bool`, fixing Hero's policy
    `π` against a best-responding memoryless opponent satisfies `V^π_mem(o) ≤ V*_mem(o)` at every
    Hero observation and `V*_mem(o) ≤ V^π_mem(o)` at every Opponent observation. -/
theorem policyValue_le_optimalValue_of_consistent
    (isHero : Obs → Bool) (π : Obs → Act) (hγ1 : G.γ < 1)
    (hconsistent : ∀ o w a, G.opp o w a = (isHero (G.step o w a) != isHero o))
    (hlegal : ∀ o, isHero o = true → π o ∈ G.actions o) :
    (∀ o, isHero o = true → G.policyValue isHero π hγ1 o ≤ G.optimalValue hγ1 o) ∧
    (∀ o, isHero o = false → G.optimalValue hγ1 o ≤ G.policyValue isHero π hγ1 o) := by
  let toHero : (Obs → ℝ) → (Obs → ℝ) := fun V o => edgeSign (!isHero o) (V o)
  have hmono_worldQ : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o w a, edgeSign (!isHero o) (G.worldQ U o w a) ≤
        edgeSign (!isHero o) (G.worldQ V o w a) := by
    intro U V hUV o w a
    have heq : ∀ W : Obs → ℝ,
        edgeSign (!isHero o) (G.worldQ W o w a) =
        edgeSign (!isHero o) (G.reward o w a) + G.γ * toHero W (G.step o w a) := by
      intro W
      unfold worldQ
      cases ho : isHero o
      · simp only [Bool.not_false, edgeSign, ↓reduceIte, toHero]
        have hstep_eq : G.opp o w a = isHero (G.step o w a) := by
          rw [hconsistent o w a, ho]; cases isHero (G.step o w a) <;> rfl
        rw [hstep_eq]
        cases isHero (G.step o w a) <;> simp <;> ring
      · simp only [Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte, toHero]
        have hstep_eq : G.opp o w a = !isHero (G.step o w a) := by
          rw [hconsistent o w a, ho]; cases isHero (G.step o w a) <;> rfl
        rw [hstep_eq]
    rw [heq U, heq V]
    have hmul := mul_le_mul_of_nonneg_left (hUV (G.step o w a)) G.γ_nonneg
    linarith
  have hmono_expQ : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o a, edgeSign (!isHero o) (G.expectedQ U o a) ≤
        edgeSign (!isHero o) (G.expectedQ V o a) := by
    intro U V hUV o a
    have hlin : ∀ W : Obs → ℝ,
        edgeSign (!isHero o) (G.expectedQ W o a) =
        ∑ w : World, G.belief o w * edgeSign (!isHero o) (G.worldQ W o w a) := by
      intro W
      unfold expectedQ
      cases isHero o
      · simp only [Bool.not_false, edgeSign, ↓reduceIte, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun w _ => by ring
      · simp only [Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte]
    rw [hlin U, hlin V]
    refine Finset.sum_le_sum fun w _ =>
      mul_le_mul_of_nonneg_left (hmono_worldQ hUV o w a) (G.belief_nonneg o w)
  have hmono_Tpi : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o, toHero (G.policyBellman isHero π U) o ≤ toHero (G.policyBellman isHero π V) o := by
    intro U V hUV o
    simp only [toHero, policyBellman]
    cases ho : isHero o
    · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, edgeSign, expectimaxBellman]
      rw [neg_le_neg_iff]
      refine Finset.sup'_le (G.actions_nonempty o) _ fun a ha => ?_
      have hqa := hmono_expQ hUV o a
      simp only [ho, Bool.not_false, edgeSign, ↓reduceIte] at hqa
      have hsup : G.expectedQ U o a ≤
          (G.actions o).sup' (G.actions_nonempty o) (G.expectedQ U o) :=
        Finset.le_sup' (f := G.expectedQ U o) ha
      linarith
    · simp only [Bool.not_true, ↓reduceIte]
      have hqa := hmono_expQ hUV o (π o)
      simpa [ho] using hqa
  have hstep_le : ∀ o,
      toHero (G.policyBellman isHero π (G.optimalValue hγ1)) o ≤
      toHero (G.optimalValue hγ1) o := by
    intro o
    have hfix : G.optimalValue hγ1 o = G.expectimaxBellman (G.optimalValue hγ1) o :=
      (congrFun (G.optimalValue_isFixedPt hγ1) o).symm
    show edgeSign (!isHero o) (G.policyBellman isHero π (G.optimalValue hγ1) o) ≤
      edgeSign (!isHero o) (G.optimalValue hγ1 o)
    rw [hfix]
    unfold policyBellman
    cases ho : isHero o
    · simp
    · simp only [Bool.not_true, ↓reduceIte, edgeSign, Bool.false_eq_true, expectimaxBellman]
      exact Finset.le_sup' (f := G.expectedQ (G.optimalValue hγ1) o) (hlegal o ho)
  have hiter : ∀ n o,
      toHero ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) o ≤
      toHero (G.optimalValue hγ1) o := by
    intro n
    induction n with
    | zero => intro o; exact le_rfl
    | succ n ih =>
      intro o
      rw [Function.iterate_succ_apply']
      exact (hmono_Tpi ih o).trans (hstep_le o)
  have htend := (G.policyBellman_contracting isHero π hγ1).tendsto_iterate_fixedPoint
    (G.optimalValue hγ1)
  have hmain : ∀ o, toHero (G.policyValue isHero π hγ1) o ≤ toHero (G.optimalValue hγ1) o := by
    intro o
    have htend_o : Filter.Tendsto
        (fun n => ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) o)
        Filter.atTop (nhds (G.policyValue isHero π hγ1 o)) :=
      (continuous_apply o).continuousAt.tendsto.comp htend
    have htend_hero : Filter.Tendsto
        (fun n => toHero ((G.policyBellman isHero π)^[n] (G.optimalValue hγ1)) o)
        Filter.atTop (nhds (toHero (G.policyValue isHero π hγ1) o)) := by
      simp only [toHero, edgeSign]
      split_ifs
      · exact htend_o.neg
      · exact htend_o
    exact le_of_tendsto htend_hero (Filter.Eventually.of_forall fun n => hiter n o)
  constructor
  · intro o ho
    have h := hmain o
    simpa [toHero, ho, edgeSign] using h
  · intro o ho
    have h := hmain o
    simp only [toHero, ho, Bool.not_false, edgeSign, ↓reduceIte] at h
    linarith

end FiniteObs

/-! ### 1B. Undiscounted Finite-Horizon (`γ ≤ 1`) & `d`-Stage Factored Spell Pipeline Bounds -/

/-- Exact finite-horizon memoryless-belief optimal value function (supports `γ = 1`). -/
def finiteHorizonOptimal (G : StochasticBeliefGame Obs World Act) (V_base : Obs → ℝ) :
    ℕ → Obs → ℝ
  | 0 => V_base
  | h + 1 => G.expectimaxBellman (finiteHorizonOptimal G V_base h)

/-- Exact finite-horizon value of a (possibly non-stationary) memoryless policy `π` against a
    best-responding memoryless opponent. -/
def finiteHorizonPolicyValue (G : StochasticBeliefGame Obs World Act)
    (controlled : Obs → Bool) (V_base : Obs → ℝ) (π : ℕ → Obs → Act) : ℕ → Obs → ℝ
  | 0 => V_base
  | h + 1 => G.policyBellman controlled (π h)
      (finiteHorizonPolicyValue G controlled V_base π h)

/-- Finite-horizon value error for `γ ≤ 1`: per-turn error `≤ ε` yields error `≤ h * ε`. -/
theorem finite_horizon_value_error {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ} {H : ℕ} {ε : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε)
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o, |Vhat (h + 1) o - G.expectimaxBellman (Vhat h) o| ≤ ε) :
    ∀ h ≤ H, ∀ o, |Vhat h o - G.finiteHorizonOptimal V_base h o| ≤ (h : ℝ) * ε := by
  intro h
  induction h with
  | zero =>
    intro _ o
    simp [finiteHorizonOptimal, h0 o]
  | succ h ih =>
    intro hh o
    have hlt : h < H := Nat.lt_of_succ_le hh
    have ih' := ih (Nat.le_of_lt hlt)
    have h1 := hstep h hlt o
    have h2 := G.expectimaxBellman_contraction_pointwise ih' o
    have hγ_le : G.γ * ((h : ℝ) * ε) ≤ (h : ℝ) * ε := by
      have hhe : 0 ≤ (h : ℝ) * ε := mul_nonneg (Nat.cast_nonneg h) hε
      nlinarith
    have htri := abs_sub_le (Vhat (h + 1) o) (G.expectimaxBellman (Vhat h) o)
      (G.expectimaxBellman (G.finiteHorizonOptimal V_base h) o)
    simp only [finiteHorizonOptimal, Nat.cast_succ]
    linarith

/-- Finite-horizon greedy strategy suboptimality for `γ ≤ 1` (including undiscounted `γ = 1`):
    per-turn expected-Q error `≤ ε` yields suboptimality `≤ h * (2 * ε + ε_pol)`. -/
theorem finite_horizon_greedy_suboptimality
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Qhat : ℕ → Obs → Act → ℝ}
    {π : ℕ → Obs → Act} {H : ℕ} {ε ε_pol : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε) (hε_pol : 0 ≤ ε_pol)
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |Qhat h o a - G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ ε)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Qhat h o a ≤ Qhat h o (π h o) + ε_pol) :
    ∀ h ≤ H, ∀ o,
      |G.finiteHorizonOptimal V_base h o -
        G.finiteHorizonPolicyValue controlled V_base π h o| ≤
      (h : ℝ) * (2 * ε + ε_pol) := by
  intro h
  induction h with
  | zero =>
    intro _ o
    simp [finiteHorizonOptimal, finiteHorizonPolicyValue]
  | succ h ih =>
    intro hh o
    have hlt : h < H := Nat.lt_of_succ_le hh
    have ih' := ih (Nat.le_of_lt hlt)
    set Vstar_h := G.finiteHorizonOptimal V_base h
    set Vpi_h := G.finiteHorizonPolicyValue controlled V_base π h
    have hcontr : |G.policyBellman controlled (π h) Vstar_h o -
        G.policyBellman controlled (π h) Vpi_h o| ≤ G.γ * ((h : ℝ) * (2 * ε + ε_pol)) :=
      G.policyBellman_contraction_pointwise controlled (π h) ih' o
    have hγ_le : G.γ * ((h : ℝ) * (2 * ε + ε_pol)) ≤ (h : ℝ) * (2 * ε + ε_pol) := by
      have hnonneg : 0 ≤ (h : ℝ) * (2 * ε + ε_pol) := by positivity
      nlinarith
    have hone : |G.expectimaxBellman Vstar_h o - G.policyBellman controlled (π h) Vstar_h o| ≤
        2 * ε + ε_pol := by
      unfold policyBellman
      cases hc : controlled o
      · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
        linarith
      · simp only [↓reduceIte]
        have hqdiff : ∀ a ∈ G.actions o, |G.expectedQ Vstar_h o a - Qhat h o a| ≤ ε :=
          fun a ha => by
            rw [abs_sub_comm]
            exact hQ h hlt o a ha
        have hloss := sup'_sub_le_of_near_greedy (G.actions_nonempty o)
          (hlegal h hlt o hc) hqdiff (hgreedy h hlt o hc)
        unfold expectimaxBellman
        rw [abs_of_nonneg hloss.1]
        exact hloss.2
    have htri := abs_sub_le (G.expectimaxBellman Vstar_h o)
      (G.policyBellman controlled (π h) Vstar_h o)
      (G.policyBellman controlled (π h) Vpi_h o)
    simp only [finiteHorizonOptimal, finiteHorizonPolicyValue, Nat.cast_succ]
    linarith

/-- Combined undiscounted finite-horizon bound (`H * ε` value error, `2 * H * ε` greedy loss). -/
theorem finite_horizon_approx_bound
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ}
    {Qhat : ℕ → Obs → Act → ℝ} {π : ℕ → Obs → Act} {H : ℕ} {ε : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε)
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o, |Vhat (h + 1) o - G.expectimaxBellman (Vhat h) o| ≤ ε)
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |Qhat h o a - G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ ε)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Qhat h o a ≤ Qhat h o (π h o)) :
    (∀ o, |Vhat H o - G.finiteHorizonOptimal V_base H o| ≤ (H : ℝ) * ε) ∧
    (∀ o, |G.finiteHorizonOptimal V_base H o -
      G.finiteHorizonPolicyValue controlled V_base π H o| ≤ 2 * (H : ℝ) * ε) := by
  refine ⟨G.finite_horizon_value_error hγ1 hε h0 hstep H le_rfl, ?_⟩
  intro o
  have h := G.finite_horizon_greedy_suboptimality controlled hγ1 hε le_rfl hQ hlegal
    (fun k hk x hx a ha => by simpa using hgreedy k hk x hx a ha) H le_rfl o
  linarith

end StochasticBeliefGame

/-- Theorem 1D (`d`-Stage Factored Spell Turn Error):
    composing `d` sequential non-expansive memoryless-belief spell stages (with per-stage error
    `≤ ε_stage`) yields composed turn Bellman error `≤ d * ε_stage`. -/
theorem factored_spell_turn_error {Obs : Type*}
    (T_stage : ℕ → (Obs → ℝ) → (Obs → ℝ)) (V : Obs → ℝ) (W : ℕ → Obs → ℝ) {d : ℕ} {ε_stage : ℝ}
    (hε : 0 ≤ ε_stage)
    (hnonexp : ∀ j < d, ∀ U₁ U₂ : Obs → ℝ, ∀ B ≥ 0,
      (∀ o, |U₁ o - U₂ o| ≤ B) → ∀ o, |T_stage j U₁ o - T_stage j U₂ o| ≤ B)
    (hW0 : ∀ o, W 0 o = V o)
    (hWstep : ∀ j < d, ∀ o, |W (j + 1) o - T_stage j (W j) o| ≤ ε_stage) :
    ∀ o, |W d o - composeStages T_stage d V o| ≤ (d : ℝ) * ε_stage :=
  factored_stage_error T_stage V W hε hnonexp hW0 hWstep d le_rfl

/-- Theorem 1E (Undiscounted Finite-Horizon `d`-Stage Factored Spell Bound):
    if each Full-46 turn factors into `d` sequential stages with per-stage error `≤ ε_stage`,
    then over horizon `H` (including undiscounted `γ = 1`):
    - value error is `≤ H * d * ε_stage`, and
    - greedy policy suboptimality is `≤ 2 * H * d * ε_stage`. -/
theorem factored_spell_horizon_suboptimality {Obs World Act : Type*} [Fintype World]
    (G : StochasticBeliefGame Obs World Act)
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ}
    {Qhat : ℕ → Obs → Act → ℝ} {π : ℕ → Obs → Act} {H d : ℕ} {ε_stage : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε_stage)
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o, |Vhat (h + 1) o - G.expectimaxBellman (Vhat h) o| ≤ (d : ℝ) * ε_stage)
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |Qhat h o a - G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ (d : ℝ) * ε_stage)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Qhat h o a ≤ Qhat h o (π h o)) :
    (∀ o, |Vhat H o - G.finiteHorizonOptimal V_base H o| ≤ (H : ℝ) * (d : ℝ) * ε_stage) ∧
    (∀ o, |G.finiteHorizonOptimal V_base H o -
      G.finiteHorizonPolicyValue controlled V_base π H o| ≤ 2 * (H : ℝ) * (d : ℝ) * ε_stage) := by
  have hε_turn : 0 ≤ (d : ℝ) * ε_stage := mul_nonneg (Nat.cast_nonneg d) hε
  have hmain := G.finite_horizon_approx_bound controlled hγ1 hε_turn h0 hstep hQ hlegal hgreedy
  constructor
  · intro o; have := hmain.1 o; linarith
  · intro o; have := hmain.2 o; linarith

/-- Explicit 6-stage Full-46 spell pipeline instantiation (`d = 6`:
    `PreSpell → Combat → CombatSpells → PostCombatBoard → EndDurations → CardSettlement`),
    giving horizon-`H` value error `≤ 6 * H * ε_stage` and greedy suboptimality
    `≤ 12 * H * ε_stage`. -/
theorem spell_6stage_horizon_suboptimality {Obs World Act : Type*} [Fintype World]
    (G : StochasticBeliefGame Obs World Act)
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ}
    {Qhat : ℕ → Obs → Act → ℝ} {π : ℕ → Obs → Act} {H : ℕ} {ε_stage : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε_stage)
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o, |Vhat (h + 1) o - G.expectimaxBellman (Vhat h) o| ≤ 6 * ε_stage)
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |Qhat h o a - G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ 6 * ε_stage)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Qhat h o a ≤ Qhat h o (π h o)) :
    (∀ o, |Vhat H o - G.finiteHorizonOptimal V_base H o| ≤ 6 * (H : ℝ) * ε_stage) ∧
    (∀ o, |G.finiteHorizonOptimal V_base H o -
      G.finiteHorizonPolicyValue controlled V_base π H o| ≤ 12 * (H : ℝ) * ε_stage) := by
  have hmain := factored_spell_horizon_suboptimality G controlled (d := 6) hγ1 hε h0
    (fun h hh o => by simpa using hstep h hh o)
    (fun h hh o a ha => by simpa using hQ h hh o a ha)
    hlegal hgreedy
  constructor
  · intro o; have := hmain.1 o; norm_num at this; linarith
  · intro o; have := hmain.2 o; norm_num at this; linarith

/-- Explicit 8-stage Full-46 T2 lattice instantiation (`d = 8`:
    `Fates → CombatSpells → CombatMoves → Spawns → PostCombatBoard → EndDurations → CardSettlement → PickNecro`),
    giving horizon-`H` value error `≤ 8 * H * ε_stage` and greedy suboptimality
    `≤ 16 * H * ε_stage`. -/
theorem spell_8stage_horizon_suboptimality {Obs World Act : Type*} [Fintype World]
    (G : StochasticBeliefGame Obs World Act)
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ}
    {Qhat : ℕ → Obs → Act → ℝ} {π : ℕ → Obs → Act} {H : ℕ} {ε_stage : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε_stage)
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o, |Vhat (h + 1) o - G.expectimaxBellman (Vhat h) o| ≤ 8 * ε_stage)
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |Qhat h o a - G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ 8 * ε_stage)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G.actions o, Qhat h o a ≤ Qhat h o (π h o)) :
    (∀ o, |Vhat H o - G.finiteHorizonOptimal V_base H o| ≤ 8 * (H : ℝ) * ε_stage) ∧
    (∀ o, |G.finiteHorizonOptimal V_base H o -
      G.finiteHorizonPolicyValue controlled V_base π H o| ≤ 16 * (H : ℝ) * ε_stage) := by
  have hmain := factored_spell_horizon_suboptimality G controlled (d := 8) hγ1 hε h0
    (fun h hh o => by simpa using hstep h hh o)
    (fun h hh o a ha => by simpa using hQ h hh o a ha)
    hlegal hgreedy
  constructor
  · intro o; have := hmain.1 o; norm_num at this; linarith
  · intro o; have := hmain.2 o; norm_num at this; linarith

/-- **Dominance-Complete Bellman Preservation**:
    if a restricted pipeline action set `A_pipe(o) ⊆ A_full(o)` dominates every full operational
    action (every `a ∈ A_full(o)` admits `a' ∈ A_pipe(o)` with `expectedQ V o a ≤ expectedQ V o a'`),
    then restricting the expectimax Bellman operator to `A_pipe` incurs **ZERO** pruning loss. -/
theorem dominance_complete_expectimaxBellman_eq {Obs World Act : Type*} [Fintype World]
    (G_full G_pipe : StochasticBeliefGame Obs World Act)
    (hsub : ∀ o, G_pipe.actions o ⊆ G_full.actions o)
    (hsameQ : ∀ V o a, G_pipe.expectedQ V o a = G_full.expectedQ V o a)
    {V : Obs → ℝ}
    (hdom : ∀ o, ∀ a ∈ G_full.actions o, ∃ a' ∈ G_pipe.actions o,
      G_full.expectedQ V o a ≤ G_full.expectedQ V o a') :
    G_pipe.expectimaxBellman V = G_full.expectimaxBellman V := by
  funext o
  unfold StochasticBeliefGame.expectimaxBellman
  apply le_antisymm
  · refine Finset.sup'_le (G_pipe.actions_nonempty o) _ fun a ha => ?_
    rw [hsameQ V o a]
    exact Finset.le_sup' (f := G_full.expectedQ V o) (hsub o ha)
  · refine Finset.sup'_le (G_full.actions_nonempty o) _ fun a ha => ?_
    obtain ⟨a', ha', hle⟩ := hdom o a ha
    have hsup : G_pipe.expectedQ V o a' ≤
        (G_pipe.actions o).sup' (G_pipe.actions_nonempty o) (G_pipe.expectedQ V o) :=
      Finset.le_sup' (f := G_pipe.expectedQ V o) ha'
    rw [hsameQ V o a'] at hsup
    exact le_trans hle hsup

/-- **Bridge to `pipeline_6stage_pareto_dominance_complete` (Zero Dominance-Pruning Loss)**:
    for ANY Full-46 turn instance `I`, ANY legal operational turn `(T_acts, s_end)`, and ANY
    dominance-monotone continuation evaluation `eval : EndOfTurnSummary E H T → ℝ`
    (`Dominates s₁ s₂ → eval s₂ ≤ eval s₁`), the Pareto-minimal 6-stage pipeline produces a
    legal 6-stage realization `(r ∈ ParetoMin C_econ, s6)` whose continuation value is at least
    `eval (eotSummary I s_end)`! -/
theorem pareto_6stage_dominance_value_ge {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {T_acts : List (FullAct U E S H T)} {s_end : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s_end)
    (hlegal : LegalEndTurn s_end)
    (C_econ : Finset CardRealization)
    (hReal : ∀ r ∈ C_econ, ∃ (D : Pipeline6Decl U E H T)
      (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
      (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
      Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 ∧
      BoardEquivState I s6 s_end ∧ s6.hand = I.initHand - r.spent ∧ s6.mana = I.initMana + r.manaDelta)
    (hMem : ∃ (r0 : CardRealization) (D : Pipeline6Decl U E H T)
      (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
      (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
      Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 ∧
      Dominates (eotSummary I s6) (eotSummary I s_end) ∧
      r0 ∈ C_econ ∧ s6.hand = I.initHand - r0.spent ∧ s6.mana = I.initMana + r0.manaDelta)
    (eval : EndOfTurnSummary E H T → ℝ)
    (hmono : ∀ s₁ s₂, Dominates s₁ s₂ → eval s₂ ≤ eval s₁) :
    ∃ r ∈ ParetoMin C_econ,
      ∃ (D : Pipeline6Decl U E H T)
        (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
        (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
        Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 ∧
        s6.hand = I.initHand - r.spent ∧ s6.mana = I.initMana + r.manaDelta ∧
        eval (eotSummary I s_end) ≤ eval (eotSummary I s6) := by
  obtain ⟨r, hrP, D, tp, tc, tcs, tpcb, te, ts, s1, s2, s3, s4, s5, s6, hR, hh, hm, hdom⟩ :=
    pipeline_6stage_pareto_dominance_complete I hexec hlegal C_econ hReal hMem
  exact ⟨r, hrP, D, tp, tc, tcs, tpcb, te, ts, s1, s2, s3, s4, s5, s6, hR, hh, hm,
    hmono _ _ hdom⟩

/-- **Theorem 1F (Pareto-Dominance-Complete Factored Spell Pipeline Global Horizon Bound)**:
    when the Pareto-minimal `d`-stage spell pipeline `G_pipe` (`d = 6` or `8`) is dominance-complete
    within the full unrestricted operational spell game `G_full` (so every full operational action
    is dominated by a legal pipeline action at every horizon value), then ANY policy `π` planned
    within the `d`-stage pipeline with per-stage error `≤ ε_stage` achieves global horizon-`H`
    suboptimality `≤ 2 * H * d * ε_stage` against a best-responding opponent playing the FULL
    unrestricted operational game `G_full`! -/
theorem pareto_pipeline_global_horizon_suboptimality {Obs World Act : Type*} [Fintype World]
    (G_full G_pipe : StochasticBeliefGame Obs World Act)
    (controlled : Obs → Bool) {V_base : Obs → ℝ} {Vhat : ℕ → Obs → ℝ}
    {Qhat : ℕ → Obs → Act → ℝ} {π : ℕ → Obs → Act} {H d : ℕ} {ε_stage : ℝ}
    (hγ1 : G_full.γ ≤ 1) (hε : 0 ≤ ε_stage)
    (hsub : ∀ o, G_pipe.actions o ⊆ G_full.actions o)
    (hsameQ : ∀ V o a, G_pipe.expectedQ V o a = G_full.expectedQ V o a)
    (hdom : ∀ h < H, ∀ o, ∀ a ∈ G_full.actions o, ∃ a' ∈ G_pipe.actions o,
      G_full.expectedQ (G_full.finiteHorizonOptimal V_base h) o a ≤
      G_full.expectedQ (G_full.finiteHorizonOptimal V_base h) o a')
    (h0 : ∀ o, Vhat 0 o = V_base o)
    (hstep : ∀ h < H, ∀ o,
      |Vhat (h + 1) o - G_pipe.expectimaxBellman (Vhat h) o| ≤ (d : ℝ) * ε_stage)
    (hdomVhat : ∀ h < H, ∀ o, ∀ a ∈ G_full.actions o, ∃ a' ∈ G_pipe.actions o,
      G_full.expectedQ (Vhat h) o a ≤ G_full.expectedQ (Vhat h) o a')
    (hQ : ∀ h < H, ∀ o, ∀ a ∈ G_pipe.actions o,
      |Qhat h o a - G_pipe.expectedQ (G_pipe.finiteHorizonOptimal V_base h) o a| ≤
        (d : ℝ) * ε_stage)
    (hlegal_pipe : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G_pipe.actions o)
    (hgreedy_pipe : ∀ h < H, ∀ o, controlled o = true →
      ∀ a ∈ G_pipe.actions o, Qhat h o a ≤ Qhat h o (π h o)) :
    (∀ h ≤ H, G_pipe.finiteHorizonOptimal V_base h = G_full.finiteHorizonOptimal V_base h) ∧
    (∀ o, |Vhat H o - G_full.finiteHorizonOptimal V_base H o| ≤ (H : ℝ) * (d : ℝ) * ε_stage) ∧
    (∀ o, |G_full.finiteHorizonOptimal V_base H o -
      G_full.finiteHorizonPolicyValue controlled V_base π H o| ≤
      2 * (H : ℝ) * (d : ℝ) * ε_stage) := by
  have hopt_eq : ∀ h ≤ H,
      G_pipe.finiteHorizonOptimal V_base h = G_full.finiteHorizonOptimal V_base h := by
    intro h
    induction h with
    | zero => intro _; rfl
    | succ h ih =>
      intro hh
      have hlt : h < H := Nat.lt_of_succ_le hh
      have ih' := ih (Nat.le_of_lt hlt)
      simp only [StochasticBeliefGame.finiteHorizonOptimal, ih']
      exact dominance_complete_expectimaxBellman_eq G_full G_pipe hsub hsameQ (hdom h hlt)
  have hstep_full : ∀ h < H, ∀ o,
      |Vhat (h + 1) o - G_full.expectimaxBellman (Vhat h) o| ≤ (d : ℝ) * ε_stage := by
    intro h hh o
    have heq := congrFun
      (dominance_complete_expectimaxBellman_eq G_full G_pipe hsub hsameQ (hdomVhat h hh)) o
    rw [← heq]
    exact hstep h hh o
  have hval := G_full.finite_horizon_value_error hγ1 (mul_nonneg (Nat.cast_nonneg d) hε)
    h0 hstep_full H le_rfl
  -- Prove policy suboptimality against G_full directly by induction on h ≤ H.
  have hpol : ∀ h ≤ H, ∀ o,
      |G_full.finiteHorizonOptimal V_base h o -
        G_full.finiteHorizonPolicyValue controlled V_base π h o| ≤
      (h : ℝ) * (2 * ((d : ℝ) * ε_stage)) := by
    intro h
    induction h with
    | zero =>
      intro _ o
      simp [StochasticBeliefGame.finiteHorizonOptimal,
        StochasticBeliefGame.finiteHorizonPolicyValue]
    | succ h ih =>
      intro hh o
      have hlt : h < H := Nat.lt_of_succ_le hh
      have ih' := ih (Nat.le_of_lt hlt)
      set Vstar_h := G_full.finiteHorizonOptimal V_base h
      set Vpi_h := G_full.finiteHorizonPolicyValue controlled V_base π h
      have hcontr := G_full.policyBellman_contraction_pointwise controlled (π h) ih' o
      have hnonneg : 0 ≤ (h : ℝ) * (2 * ((d : ℝ) * ε_stage)) := by positivity
      have hγ_le : G_full.γ * ((h : ℝ) * (2 * ((d : ℝ) * ε_stage))) ≤
          (h : ℝ) * (2 * ((d : ℝ) * ε_stage)) := by nlinarith
      have hone : |G_full.expectimaxBellman Vstar_h o -
          G_full.policyBellman controlled (π h) Vstar_h o| ≤ 2 * ((d : ℝ) * ε_stage) := by
        unfold StochasticBeliefGame.policyBellman
        cases hc : controlled o
        · simp only [Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
          positivity
        · simp only [↓reduceIte]
          have hbell_eq : G_pipe.expectimaxBellman Vstar_h o = G_full.expectimaxBellman Vstar_h o :=
            congrFun (dominance_complete_expectimaxBellman_eq G_full G_pipe hsub hsameQ (hdom h hlt)) o
          rw [← hbell_eq, ← hsameQ Vstar_h o (π h o)]
          have hqdiff : ∀ a ∈ G_pipe.actions o,
              |G_pipe.expectedQ Vstar_h o a - Qhat h o a| ≤ (d : ℝ) * ε_stage := by
            intro a ha
            rw [abs_sub_comm]
            have := hQ h hlt o a ha
            rwa [hopt_eq h (Nat.le_of_lt hlt)] at this
          have hloss := sup'_sub_le_of_near_greedy (ε_pol := 0) (G_pipe.actions_nonempty o)
            (hlegal_pipe h hlt o hc) hqdiff
            (fun a ha => by simpa using hgreedy_pipe h hlt o hc a ha)
          unfold StochasticBeliefGame.expectimaxBellman
          rw [abs_of_nonneg hloss.1]
          linarith [hloss.2]
      have htri := abs_sub_le (G_full.expectimaxBellman Vstar_h o)
        (G_full.policyBellman controlled (π h) Vstar_h o)
        (G_full.policyBellman controlled (π h) Vpi_h o)
      simp only [StochasticBeliefGame.finiteHorizonOptimal,
        StochasticBeliefGame.finiteHorizonPolicyValue, Nat.cast_succ]
      linarith
  refine ⟨hopt_eq, fun o => by have := hval o; linarith, fun o => by have := hpol H le_rfl o; linarith⟩

/-! ### 2. Clairvoyance / Strategy-Fusion Bias vs. Unbiased Belief-Averaged Search -/

namespace StochasticBeliefGame

variable {Obs World Act : Type*} [Fintype World] (G : StochasticBeliefGame Obs World Act)

/-- Omniscient / peeking (clairvoyant) Bellman operator `T_clair`:
    peeks at the realized hidden world `w` BEFORE choosing `max_{a ∈ A(o)} Q_V(o, w, a)`. -/
def clairvoyantBellman (V : Obs → ℝ) (o : Obs) : ℝ :=
  ∑ w : World, G.belief o w *
    ((G.actions o).sup' (G.actions_nonempty o) (fun a => G.worldQ V o w a))

/-- One-sided clairvoyant operator `T_{clair,hero}`: Hero peeks on `isHero o = true` observations
    while Opponent plays under memoryless belief `T_mem` on `isHero o = false` observations. -/
def heroClairvoyantBellman (isHero : Obs → Bool) (V : Obs → ℝ) (o : Obs) : ℝ :=
  if isHero o then G.clairvoyantBellman V o else G.expectimaxBellman V o

/-- **Theorem 2A (Jensen / Clairvoyance Overestimation Theorem — Operator Level)**:
    for EVERY `StochasticBeliefGame`, EVERY continuation value `V`, and EVERY observation `o`,
    the memoryless expectimax operator is pointwise bounded above by the clairvoyant operator:
    `T_mem(V)(o) ≤ T_clair(V)(o)`. -/
theorem expectimaxBellman_le_clairvoyantBellman (V : Obs → ℝ) (o : Obs) :
    G.expectimaxBellman V o ≤ G.clairvoyantBellman V o := by
  unfold expectimaxBellman clairvoyantBellman expectedQ
  refine Finset.sup'_le (G.actions_nonempty o) _ fun a ha => ?_
  refine Finset.sum_le_sum fun w _ => ?_
  apply mul_le_mul_of_nonneg_left _ (G.belief_nonneg o w)
  exact Finset.le_sup' (f := fun b => G.worldQ V o w b) ha

/-- Pointwise `γ`-contraction of `T_clair`. -/
theorem clairvoyantBellman_contraction_pointwise {U V : Obs → ℝ} {B : ℝ}
    (hUV : ∀ o, |U o - V o| ≤ B) :
    ∀ o, |G.clairvoyantBellman U o - G.clairvoyantBellman V o| ≤ G.γ * B := by
  intro o
  unfold clairvoyantBellman
  rw [← Finset.sum_sub_distrib]
  have hrew :
      ∑ w : World,
        (G.belief o w * (G.actions o).sup' (G.actions_nonempty o) (G.worldQ U o w) -
         G.belief o w * (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w)) =
      ∑ w : World,
        G.belief o w *
          ((G.actions o).sup' (G.actions_nonempty o) (G.worldQ U o w) -
           (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w)) := by
    refine Finset.sum_congr rfl fun w _ => by ring
  rw [hrew]
  calc
    |∑ w : World, G.belief o w *
        ((G.actions o).sup' (G.actions_nonempty o) (G.worldQ U o w) -
         (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w))|
        ≤ ∑ w : World, |G.belief o w *
            ((G.actions o).sup' (G.actions_nonempty o) (G.worldQ U o w) -
             (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w))| :=
          Finset.abs_sum_le_sum_abs _ _
    _ = ∑ w : World, G.belief o w *
          |(G.actions o).sup' (G.actions_nonempty o) (G.worldQ U o w) -
           (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w)| := by
          refine Finset.sum_congr rfl fun w _ => ?_
          rw [abs_mul, abs_of_nonneg (G.belief_nonneg o w)]
    _ ≤ ∑ w : World, G.belief o w * (G.γ * B) := by
          refine Finset.sum_le_sum fun w _ => ?_
          apply mul_le_mul_of_nonneg_left _ (G.belief_nonneg o w)
          apply abs_sup'_sub_sup'_le (G.actions_nonempty o)
          intro a _
          rw [G.abs_worldQ_sub]
          exact mul_le_mul_of_nonneg_left (hUV (G.step o w a)) G.γ_nonneg
    _ = (∑ w : World, G.belief o w) * (G.γ * B) := (Finset.sum_mul _ _ _).symm
    _ = G.γ * B := by rw [G.belief_sum_one o, one_mul]

/-- Pointwise `γ`-contraction of `T_{clair,hero}`. -/
theorem heroClairvoyantBellman_contraction_pointwise (isHero : Obs → Bool)
    {U V : Obs → ℝ} {B : ℝ} (hUV : ∀ o, |U o - V o| ≤ B) :
    ∀ o, |G.heroClairvoyantBellman isHero U o - G.heroClairvoyantBellman isHero V o| ≤ G.γ * B := by
  intro o
  unfold heroClairvoyantBellman
  cases isHero o
  · simpa using G.expectimaxBellman_contraction_pointwise hUV o
  · simpa using G.clairvoyantBellman_contraction_pointwise hUV o

section FiniteObsClair

variable [Fintype Obs]

/-- Sup-norm `γ`-contraction of `T_clair`. -/
theorem clairvoyantBellman_contracting (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ G.clairvoyantBellman := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.clairvoyantBellman U - G.clairvoyantBellman V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro o
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.clairvoyantBellman_contraction_pointwise hbound o

/-- Unique clairvoyant fixed point `V*_clair`. -/
noncomputable def clairvoyantValue (hγ1 : G.γ < 1) : Obs → ℝ :=
  (G.clairvoyantBellman_contracting hγ1).fixedPoint G.clairvoyantBellman

theorem clairvoyantValue_isFixedPt (hγ1 : G.γ < 1) :
    G.clairvoyantBellman (G.clairvoyantValue hγ1) = G.clairvoyantValue hγ1 :=
  (G.clairvoyantBellman_contracting hγ1).fixedPoint_isFixedPt

theorem clairvoyantValue_unique (hγ1 : G.γ < 1) {V : Obs → ℝ} (hV : G.clairvoyantBellman V = V) :
    V = G.clairvoyantValue hγ1 :=
  (G.clairvoyantBellman_contracting hγ1).fixedPoint_unique hV

/-- Sup-norm `γ`-contraction of `T_{clair,hero}`. -/
theorem heroClairvoyantBellman_contracting (isHero : Obs → Bool) (hγ1 : G.γ < 1) :
    ContractingWith ⟨G.γ, G.γ_nonneg⟩ (G.heroClairvoyantBellman isHero) := by
  refine ⟨by exact_mod_cast hγ1, ?_⟩
  refine LipschitzWith.of_dist_le_mul fun U V => ?_
  rw [dist_eq_norm, dist_eq_norm]
  change ‖G.heroClairvoyantBellman isHero U - G.heroClairvoyantBellman isHero V‖ ≤ G.γ * ‖U - V‖
  have hnonneg : 0 ≤ G.γ * ‖U - V‖ := mul_nonneg G.γ_nonneg (norm_nonneg _)
  rw [pi_norm_le_iff_of_nonneg hnonneg]
  intro o
  have hbound : ∀ x, |U x - V x| ≤ ‖U - V‖ := fun x => by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (U - V) x
  simpa [Real.norm_eq_abs] using G.heroClairvoyantBellman_contraction_pointwise isHero hbound o

/-- Unique fixed point `V*_{clair,hero}` of one-sided clairvoyant Hero vs. memoryless Opponent. -/
noncomputable def heroClairvoyantValue (isHero : Obs → Bool) (hγ1 : G.γ < 1) : Obs → ℝ :=
  (G.heroClairvoyantBellman_contracting isHero hγ1).fixedPoint (G.heroClairvoyantBellman isHero)

/-- **Theorem 2A-ii (Fixed-Point Clairvoyance Overestimation — Monotone / Same-Side Case)**:
    whenever transitions preserve perspective (`opp = false`, e.g., within a spell turn or against
    a fixed opponent), `T_mem ≤ T_clair` lifts to fixed points:
    `V*_mem(o) ≤ V*_clair(o)` for ALL observations `o`. -/
theorem optimalValue_le_clairvoyantValue_of_monotone (hγ1 : G.γ < 1)
    (hopp : ∀ o w a, G.opp o w a = false) :
    ∀ o, G.optimalValue hγ1 o ≤ G.clairvoyantValue hγ1 o := by
  have hmono_clair : ∀ {U V : Obs → ℝ}, (∀ x, U x ≤ V x) →
      ∀ o, G.clairvoyantBellman U o ≤ G.clairvoyantBellman V o := by
    intro U V hUV o
    unfold clairvoyantBellman
    refine Finset.sum_le_sum fun w _ => ?_
    apply mul_le_mul_of_nonneg_left _ (G.belief_nonneg o w)
    refine Finset.sup'_le (G.actions_nonempty o) _ fun a ha => ?_
    have hq : G.worldQ U o w a ≤ G.worldQ V o w a := by
      unfold worldQ
      rw [hopp o w a]
      simp only [edgeSign, Bool.false_eq_true, ↓reduceIte]
      have := mul_le_mul_of_nonneg_left (hUV (G.step o w a)) G.γ_nonneg
      linarith
    exact le_trans hq (Finset.le_sup' (f := G.worldQ V o w) ha)
  have hiter : ∀ n o, G.optimalValue hγ1 o ≤
      (G.clairvoyantBellman^[n] (G.optimalValue hγ1)) o := by
    intro n
    induction n with
    | zero => intro o; exact le_rfl
    | succ n ih =>
      intro o
      rw [Function.iterate_succ_apply']
      have h1 : G.optimalValue hγ1 o = G.expectimaxBellman (G.optimalValue hγ1) o :=
        (congrFun (G.optimalValue_isFixedPt hγ1) o).symm
      have h2 : G.expectimaxBellman (G.optimalValue hγ1) o ≤
          G.clairvoyantBellman (G.optimalValue hγ1) o :=
        G.expectimaxBellman_le_clairvoyantBellman (G.optimalValue hγ1) o
      have h3 := hmono_clair ih o
      linarith
  have htend := (G.clairvoyantBellman_contracting hγ1).tendsto_iterate_fixedPoint
    (G.optimalValue hγ1)
  intro o
  have htend_o : Filter.Tendsto
      (fun n => (G.clairvoyantBellman^[n] (G.optimalValue hγ1)) o)
      Filter.atTop (nhds (G.clairvoyantValue hγ1 o)) :=
    (continuous_apply o).continuousAt.tendsto.comp htend
  exact ge_of_tendsto htend_o (Filter.Eventually.of_forall fun n => hiter n o)

/-- **Theorem 2A-iii (Fixed-Point Clairvoyance Overestimation — General Two-Player Zero-Sum Case)**:
    in ANY two-player zero-sum `StochasticBeliefGame` with turn-flips matching `isHero`, giving
    Hero clairvoyant peaking against a memoryless Opponent satisfies
    `V*_mem(o) ≤ V*_{clair,hero}(o)` at EVERY Hero observation (and `V*_{clair,hero}(o) ≤ V*_mem(o)`
    at every Opponent observation). -/
theorem optimalValue_le_heroClairvoyantValue
    (isHero : Obs → Bool) (hγ1 : G.γ < 1)
    (hconsistent : ∀ o w a, G.opp o w a = (isHero (G.step o w a) != isHero o)) :
    (∀ o, isHero o = true → G.optimalValue hγ1 o ≤ G.heroClairvoyantValue isHero hγ1 o) ∧
    (∀ o, isHero o = false → G.heroClairvoyantValue isHero hγ1 o ≤ G.optimalValue hγ1 o) := by
  let toHero : (Obs → ℝ) → (Obs → ℝ) := fun V o => edgeSign (!isHero o) (V o)
  have hmono_worldQ : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o w a, edgeSign (!isHero o) (G.worldQ U o w a) ≤
        edgeSign (!isHero o) (G.worldQ V o w a) := by
    intro U V hUV o w a
    have heq : ∀ W : Obs → ℝ,
        edgeSign (!isHero o) (G.worldQ W o w a) =
        edgeSign (!isHero o) (G.reward o w a) + G.γ * toHero W (G.step o w a) := by
      intro W
      unfold worldQ
      cases ho : isHero o
      · simp only [Bool.not_false, edgeSign, ↓reduceIte, toHero]
        have hstep_eq : G.opp o w a = isHero (G.step o w a) := by
          rw [hconsistent o w a, ho]; cases isHero (G.step o w a) <;> rfl
        rw [hstep_eq]
        cases isHero (G.step o w a) <;> simp <;> ring
      · simp only [Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte, toHero]
        have hstep_eq : G.opp o w a = !isHero (G.step o w a) := by
          rw [hconsistent o w a, ho]; cases isHero (G.step o w a) <;> rfl
        rw [hstep_eq]
    rw [heq U, heq V]
    have hmul := mul_le_mul_of_nonneg_left (hUV (G.step o w a)) G.γ_nonneg
    linarith
  have hmono_expQ : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o a, edgeSign (!isHero o) (G.expectedQ U o a) ≤
        edgeSign (!isHero o) (G.expectedQ V o a) := by
    intro U V hUV o a
    have hlin : ∀ W : Obs → ℝ,
        edgeSign (!isHero o) (G.expectedQ W o a) =
        ∑ w : World, G.belief o w * edgeSign (!isHero o) (G.worldQ W o w a) := by
      intro W
      unfold expectedQ
      cases isHero o
      · simp only [Bool.not_false, edgeSign, ↓reduceIte, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun w _ => by ring
      · simp only [Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte]
    rw [hlin U, hlin V]
    refine Finset.sum_le_sum fun w _ =>
      mul_le_mul_of_nonneg_left (hmono_worldQ hUV o w a) (G.belief_nonneg o w)
  have hmono_T : ∀ {U V : Obs → ℝ}, (∀ x, toHero U x ≤ toHero V x) →
      ∀ o, toHero (G.heroClairvoyantBellman isHero U) o ≤
        toHero (G.heroClairvoyantBellman isHero V) o := by
    intro U V hUV o
    simp only [toHero, heroClairvoyantBellman]
    cases ho : isHero o
    · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, edgeSign, expectimaxBellman]
      rw [neg_le_neg_iff]
      refine Finset.sup'_le (G.actions_nonempty o) _ fun a ha => ?_
      have hqa := hmono_expQ hUV o a
      simp only [ho, Bool.not_false, edgeSign, ↓reduceIte] at hqa
      have hsup : G.expectedQ U o a ≤
          (G.actions o).sup' (G.actions_nonempty o) (G.expectedQ U o) :=
        Finset.le_sup' (f := G.expectedQ U o) ha
      linarith
    · simp only [Bool.not_true, ↓reduceIte, edgeSign, Bool.false_eq_true, clairvoyantBellman]
      refine Finset.sum_le_sum fun w _ => ?_
      apply mul_le_mul_of_nonneg_left _ (G.belief_nonneg o w)
      refine Finset.sup'_le (G.actions_nonempty o) _ fun a ha => ?_
      have hqa := hmono_worldQ hUV o w a
      simp only [ho, Bool.not_true, edgeSign, Bool.false_eq_true, ↓reduceIte] at hqa
      exact le_trans hqa (Finset.le_sup' (f := G.worldQ V o w) ha)
  have hstep_le : ∀ o,
      toHero (G.optimalValue hγ1) o ≤
      toHero (G.heroClairvoyantBellman isHero (G.optimalValue hγ1)) o := by
    intro o
    have hfix : G.optimalValue hγ1 o = G.expectimaxBellman (G.optimalValue hγ1) o :=
      (congrFun (G.optimalValue_isFixedPt hγ1) o).symm
    show edgeSign (!isHero o) (G.optimalValue hγ1 o) ≤
      edgeSign (!isHero o) (G.heroClairvoyantBellman isHero (G.optimalValue hγ1) o)
    rw [hfix]
    unfold heroClairvoyantBellman
    cases ho : isHero o
    · simp
    · simp only [Bool.not_true, ↓reduceIte, edgeSign, Bool.false_eq_true]
      exact G.expectimaxBellman_le_clairvoyantBellman (G.optimalValue hγ1) o
  have hiter : ∀ n o,
      toHero (G.optimalValue hγ1) o ≤
      toHero ((G.heroClairvoyantBellman isHero)^[n] (G.optimalValue hγ1)) o := by
    intro n
    induction n with
    | zero => intro o; exact le_rfl
    | succ n ih =>
      intro o
      rw [Function.iterate_succ_apply']
      exact (hstep_le o).trans (hmono_T ih o)
  have htend := (G.heroClairvoyantBellman_contracting isHero hγ1).tendsto_iterate_fixedPoint
    (G.optimalValue hγ1)
  have hmain : ∀ o, toHero (G.optimalValue hγ1) o ≤
      toHero (G.heroClairvoyantValue isHero hγ1) o := by
    intro o
    have htend_o : Filter.Tendsto
        (fun n => ((G.heroClairvoyantBellman isHero)^[n] (G.optimalValue hγ1)) o)
        Filter.atTop (nhds (G.heroClairvoyantValue isHero hγ1 o)) :=
      (continuous_apply o).continuousAt.tendsto.comp htend
    have htend_hero : Filter.Tendsto
        (fun n => toHero ((G.heroClairvoyantBellman isHero)^[n] (G.optimalValue hγ1)) o)
        Filter.atTop (nhds (toHero (G.heroClairvoyantValue isHero hγ1) o)) := by
      simp only [toHero, edgeSign]
      split_ifs
      · exact htend_o.neg
      · exact htend_o
    exact ge_of_tendsto htend_hero (Filter.Eventually.of_forall fun n => hiter n o)
  constructor
  · intro o ho
    have h := hmain o
    simpa [toHero, ho, edgeSign] using h
  · intro o ho
    have h := hmain o
    simp only [toHero, ho, Bool.not_false, edgeSign, ↓reduceIte] at h
    linarith

end FiniteObsClair

end StochasticBeliefGame

/-! ### 2B. Strict Clairvoyance / Hedging Failure Counterexample (`hedgeGame`) -/

/-- Observations of the 2-world, 3-action spell hedging counterexample. -/
inductive HedgeObs
  | root
  | done
  deriving DecidableEq

instance : Fintype HedgeObs :=
  ⟨{HedgeObs.root, HedgeObs.done}, fun o => by cases o <;> simp⟩

/-- Hidden opponent-hand worlds: Opponent hides Counter/Ward vs. hard Removal. -/
inductive HedgeWorld
  | oppHasWard
  | oppHasRemoval
  deriving DecidableEq

instance : Fintype HedgeWorld :=
  ⟨{HedgeWorld.oppHasWard, HedgeWorld.oppHasRemoval}, fun w => by cases w <;> simp⟩

/-- Three legal spell-turn lines at `root`:
    - `allInSpell`: wins (`1`) vs Removal, loses (`0`) vs Ward;
    - `greedyBoard`: wins (`1`) vs Ward, loses (`0`) vs Removal;
    - `safeHedge`: scores `3/4` uniformly against BOTH hidden hands! -/
inductive HedgeAct
  | allInSpell
  | greedyBoard
  | safeHedge
  deriving DecidableEq

instance : Fintype HedgeAct :=
  ⟨{HedgeAct.allInSpell, HedgeAct.greedyBoard, HedgeAct.safeHedge}, fun a => by cases a <;> simp⟩

/-- Concrete 2-world, 3-action spell hedging game with uniform belief `(1/2, 1/2)`. -/
noncomputable def hedgeGame (γ : ℝ) (hγ : 0 ≤ γ) :
    StochasticBeliefGame HedgeObs HedgeWorld HedgeAct where
  actions _ := Finset.univ
  actions_nonempty _ := ⟨HedgeAct.safeHedge, Finset.mem_univ _⟩
  belief _ _ := (1 / 2 : ℝ)
  belief_nonneg _ _ := by norm_num
  belief_sum_one _ := by
    have huniv : (Finset.univ : Finset HedgeWorld) =
        {HedgeWorld.oppHasWard, HedgeWorld.oppHasRemoval} := rfl
    rw [huniv, Finset.sum_pair (by decide)]
    norm_num
  step _ _ _ := HedgeObs.done
  reward o w a := match o, w, a with
    | HedgeObs.root, HedgeWorld.oppHasWard, HedgeAct.allInSpell => 0
    | HedgeObs.root, HedgeWorld.oppHasWard, HedgeAct.greedyBoard => 1
    | HedgeObs.root, HedgeWorld.oppHasWard, HedgeAct.safeHedge => 3 / 4
    | HedgeObs.root, HedgeWorld.oppHasRemoval, HedgeAct.allInSpell => 1
    | HedgeObs.root, HedgeWorld.oppHasRemoval, HedgeAct.greedyBoard => 0
    | HedgeObs.root, HedgeWorld.oppHasRemoval, HedgeAct.safeHedge => 3 / 4
    | HedgeObs.done, _, _ => 0
  opp _ _ _ := false
  γ := γ
  γ_nonneg := hγ

/-- Exact memoryless-belief optimal value of `hedgeGame`: `V*_mem(root) = 3/4`, `V*_mem(done) = 0`. -/
noncomputable def hedgeMemValue : HedgeObs → ℝ
  | HedgeObs.root => 3 / 4
  | HedgeObs.done => 0

/-- Exact clairvoyant value of `hedgeGame`: `V*_clair(root) = 1`, `V*_clair(done) = 0`. -/
def hedgeClairValue : HedgeObs → ℝ
  | HedgeObs.root => 1
  | HedgeObs.done => 0

private lemma hedgeWorld_sum (f : HedgeWorld → ℝ) :
    ∑ w : HedgeWorld, f w = f HedgeWorld.oppHasWard + f HedgeWorld.oppHasRemoval := by
  have huniv : (Finset.univ : Finset HedgeWorld) =
      {HedgeWorld.oppHasWard, HedgeWorld.oppHasRemoval} := rfl
  rw [huniv, Finset.sum_pair (by decide)]

lemma hedgeGame_expectedQ_zero (γ : ℝ) (hγ : 0 ≤ γ) (V : HedgeObs → ℝ) (hVd : V HedgeObs.done = 0) :
    (hedgeGame γ hγ).expectedQ V HedgeObs.root HedgeAct.allInSpell = 1 / 2 ∧
    (hedgeGame γ hγ).expectedQ V HedgeObs.root HedgeAct.greedyBoard = 1 / 2 ∧
    (hedgeGame γ hγ).expectedQ V HedgeObs.root HedgeAct.safeHedge = 3 / 4 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    (unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ hedgeGame;
     rw [hedgeWorld_sum]; simp [edgeSign, hVd]; try norm_num)

lemma hedgeGame_optimalValue_eq (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    (hedgeGame γ hγ).optimalValue hγ1 = hedgeMemValue := by
  symm
  apply (hedgeGame γ hγ).optimalValue_unique hγ1
  funext o
  cases o with
  | root =>
    have hQ := hedgeGame_expectedQ_zero γ hγ hedgeMemValue rfl
    unfold StochasticBeliefGame.expectimaxBellman
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      cases a
      · rw [hQ.1]; norm_num [hedgeMemValue]
      · rw [hQ.2.1]; norm_num [hedgeMemValue]
      · rw [hQ.2.2]; norm_num [hedgeMemValue]
    · have hle := Finset.le_sup' (f := (hedgeGame γ hγ).expectedQ hedgeMemValue HedgeObs.root)
        (Finset.mem_univ HedgeAct.safeHedge)
      rw [hQ.2.2] at hle
      exact hle
  | done =>
    unfold StochasticBeliefGame.expectimaxBellman
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ hedgeGame
      rw [hedgeWorld_sum]; simp [edgeSign, hedgeMemValue]
    · have hle := Finset.le_sup' (f := (hedgeGame γ hγ).expectedQ hedgeMemValue HedgeObs.done)
        (Finset.mem_univ HedgeAct.safeHedge)
      have h0 : (hedgeGame γ hγ).expectedQ hedgeMemValue HedgeObs.done HedgeAct.safeHedge = 0 := by
        unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ hedgeGame
        rw [hedgeWorld_sum]; simp [edgeSign, hedgeMemValue]
      rw [h0] at hle
      exact hle

lemma hedgeGame_clairvoyantValue_eq (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    (hedgeGame γ hγ).clairvoyantValue hγ1 = hedgeClairValue := by
  symm
  apply (hedgeGame γ hγ).clairvoyantValue_unique hγ1
  funext o
  cases o with
  | root =>
    unfold StochasticBeliefGame.clairvoyantBellman
    rw [hedgeWorld_sum]
    have hw1 :
        ((hedgeGame γ hγ).actions HedgeObs.root).sup' ((hedgeGame γ hγ).actions_nonempty _)
          (fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasWard a) = 1 := by
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun a _ => ?_
        cases a <;> (unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]; try norm_num)
      · have hle := Finset.le_sup'
          (f := fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasWard a)
          (Finset.mem_univ HedgeAct.greedyBoard)
        have h1 : (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasWard
            HedgeAct.greedyBoard = 1 := by
          unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]
        rw [← h1]
        exact hle
    have hw2 :
        ((hedgeGame γ hγ).actions HedgeObs.root).sup' ((hedgeGame γ hγ).actions_nonempty _)
          (fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasRemoval a) = 1 := by
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun a _ => ?_
        cases a <;> (unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]; try norm_num)
      · have hle := Finset.le_sup'
          (f := fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasRemoval a)
          (Finset.mem_univ HedgeAct.allInSpell)
        have h1 : (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.root HedgeWorld.oppHasRemoval
            HedgeAct.allInSpell = 1 := by
          unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]
        rw [← h1]
        exact hle
    rw [hw1, hw2]
    simp [hedgeGame, hedgeClairValue]
    norm_num
  | done =>
    unfold StochasticBeliefGame.clairvoyantBellman
    rw [hedgeWorld_sum]
    have hwd : ∀ w : HedgeWorld,
        ((hedgeGame γ hγ).actions HedgeObs.done).sup' ((hedgeGame γ hγ).actions_nonempty _)
          (fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.done w a) = 0 := by
      intro w
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun a _ => ?_
        unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]
      · have hle := Finset.le_sup'
          (f := fun a => (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.done w a)
          (Finset.mem_univ HedgeAct.safeHedge)
        have h0 : (hedgeGame γ hγ).worldQ hedgeClairValue HedgeObs.done w HedgeAct.safeHedge = 0 := by
          unfold StochasticBeliefGame.worldQ hedgeGame; simp [edgeSign, hedgeClairValue]
        rw [← h0]
        exact hle
    rw [hwd HedgeWorld.oppHasWard, hwd HedgeWorld.oppHasRemoval]
    simp [hedgeGame, hedgeClairValue]

/-- **Theorem 2B (Strict Clairvoyance / Hedging Failure Counterexample — Permanent Gap at `ε = 0`)**:
    In `hedgeGame` (2 hidden opponent hands, 3 spell lines):
    1. `V*_mem(root) = 3/4 < 1 = V*_clair(root)` (strict clairvoyance overestimation gap `1/4`);
    2. `safeHedge` is the UNIQUE memoryless optimal action (`expectedQ(safeHedge) = 3/4 > 1/2`);
    3. For EVERY hidden world `w`, omniscient / single-world-peeking argmax NEVER selects
       `safeHedge` (in `oppHasWard`, `greedyBoard` strictly beats `safeHedge`; in `oppHasRemoval`,
       `allInSpell` strictly beats `safeHedge`);
    4. Therefore ANY deterministic memoryless policy `π` picking an omniscient world-argmax
       (either `greedyBoard` or `allInSpell`) achieves value `V^π(root) = 1/2`, suffering a
       permanent exploitability gap `V*_mem(root) - V^π(root) = 1/4 > 0` EVEN with an exact
       (`ε = 0`) neural network! -/
theorem strict_clairvoyance_hedging_failure (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    let G := hedgeGame γ hγ
    let Vmem := G.optimalValue hγ1
    let Vclair := G.clairvoyantValue hγ1
    Vmem HedgeObs.root = 3 / 4 ∧
    Vclair HedgeObs.root = 1 ∧
    Vmem HedgeObs.root < Vclair HedgeObs.root ∧
    (∀ a : HedgeAct, a ≠ HedgeAct.safeHedge →
      G.expectedQ Vmem HedgeObs.root a < G.expectedQ Vmem HedgeObs.root HedgeAct.safeHedge) ∧
    (∀ (w : HedgeWorld) (a_peek : HedgeAct),
      (∀ a : HedgeAct, G.worldQ Vmem HedgeObs.root w a ≤ G.worldQ Vmem HedgeObs.root w a_peek) →
      a_peek ≠ HedgeAct.safeHedge ∧
      Vmem HedgeObs.root - G.policyValue (fun _ => true) (fun _ => a_peek) hγ1 HedgeObs.root = 1 / 4) := by
  dsimp only
  have hmem : (hedgeGame γ hγ).optimalValue hγ1 = hedgeMemValue :=
    hedgeGame_optimalValue_eq γ hγ hγ1
  have hclair : (hedgeGame γ hγ).clairvoyantValue hγ1 = hedgeClairValue :=
    hedgeGame_clairvoyantValue_eq γ hγ hγ1
  have hQ := hedgeGame_expectedQ_zero γ hγ ((hedgeGame γ hγ).optimalValue hγ1) (by rw [hmem]; rfl)
  refine ⟨by rw [hmem]; rfl, by rw [hclair]; rfl, ?_, ?_, ?_⟩
  · rw [hmem, hclair]; norm_num [hedgeMemValue, hedgeClairValue]
  · intro a hne
    cases a with
    | allInSpell => rw [hQ.1, hQ.2.2]; norm_num
    | greedyBoard => rw [hQ.2.1, hQ.2.2]; norm_num
    | safeHedge => exact absurd rfl hne
  · intro w a_peek harg
    have hnot_hedge : a_peek ≠ HedgeAct.safeHedge := by
      intro heq
      subst heq
      cases w with
      | oppHasWard =>
        have h := harg HedgeAct.greedyBoard
        rw [hmem] at h
        unfold StochasticBeliefGame.worldQ hedgeGame at h
        simp [edgeSign, hedgeMemValue] at h
        norm_num at h
      | oppHasRemoval =>
        have h := harg HedgeAct.allInSpell
        rw [hmem] at h
        unfold StochasticBeliefGame.worldQ hedgeGame at h
        simp [edgeSign, hedgeMemValue] at h
        norm_num at h
    refine ⟨hnot_hedge, ?_⟩
    have hpol :
        (hedgeGame γ hγ).policyValue (fun _ => true) (fun _ => a_peek) hγ1 =
        fun o => match o with | HedgeObs.root => (1 / 2 : ℝ) | HedgeObs.done => 0 := by
      symm
      apply (hedgeGame γ hγ).policyValue_unique (fun _ => true) (fun _ => a_peek) hγ1
      funext o
      cases o with
      | root =>
        unfold StochasticBeliefGame.policyBellman
        simp only [↓reduceIte]
        have hQp := hedgeGame_expectedQ_zero γ hγ
          (fun x => match x with | HedgeObs.root => (1 / 2 : ℝ) | HedgeObs.done => 0) rfl
        cases a_peek with
        | allInSpell => exact hQp.1
        | greedyBoard => exact hQp.2.1
        | safeHedge => exact absurd rfl hnot_hedge
      | done =>
        unfold StochasticBeliefGame.policyBellman StochasticBeliefGame.expectedQ
          StochasticBeliefGame.worldQ hedgeGame
        simp only [↓reduceIte]
        rw [hedgeWorld_sum]; simp [edgeSign]
    rw [hmem, hpol]
    norm_num [hedgeMemValue]

/-! ### 2C. Root-Averaged Determinization (`K`-World PIMC) vs. Majority-Vote Counterexample -/

/-- Root-averaged `K`-world PIMC Q-estimate: averages `Q_world (w i) a` across `K` sampled worlds
    `w : Fin K → World` BEFORE taking `argmax_a`. -/
noncomputable def rootAvgQ {World Act : Type*} {K : ℕ}
    (Q_world : World → Act → ℝ) (w : Fin K → World) (a : Act) : ℝ :=
  (∑ i : Fin K, Q_world (w i) a) / (K : ℝ)

/-- **Theorem 2C (Root-Averaged `K`-World PIMC Single-Step Consistency / Suboptimality Bound)**:
    if `Q_hat(a) = (1/K) ∑_{i=1}^K Q(w_i, a)` approximates the true belief-averaged Q-value
    `Q_true(a)` within `ε_det` uniformly over legal actions `a ∈ A`, then any `ε_pol`-near-greedy
    action `a_hat ∈ A` w.r.t. `Q_hat` suffers suboptimality at most `2 * ε_det + ε_pol`
    (`≤ 2 * ε_det` for exact argmax). -/
theorem rootAvgPIMC_suboptimality {World Act : Type*} {K : ℕ}
    {A : Finset Act} (hA : A.Nonempty)
    {Q_world : World → Act → ℝ} {w : Fin K → World} {Q_true : Act → ℝ}
    {a_hat : Act} {ε_det ε_pol : ℝ}
    (ha_hat : a_hat ∈ A)
    (herr : ∀ a ∈ A, |rootAvgQ Q_world w a - Q_true a| ≤ ε_det)
    (hgreedy : ∀ a ∈ A, rootAvgQ Q_world w a ≤ rootAvgQ Q_world w a_hat + ε_pol) :
    0 ≤ A.sup' hA Q_true - Q_true a_hat ∧
    A.sup' hA Q_true - Q_true a_hat ≤ 2 * ε_det + ε_pol := by
  refine sup'_sub_le_of_near_greedy hA ha_hat ?_ hgreedy
  intro a ha
  rw [abs_sub_comm]
  exact herr a ha

/-- **Corollary 2C-i (Global Discounted Root-Averaged PIMC Policy Suboptimality)**:
    playing exact root-averaged `K`-world PIMC with empirical mean error `≤ ε_det` on every
    controlled observation achieves global suboptimality `‖V*_mem - V^π_mem‖ ≤ 2 * ε_det / (1 - γ)`
    against a best-responding memoryless opponent. -/
theorem rootAvgPIMC_policy_suboptimality {Obs World Act : Type*} [Fintype Obs] [Fintype World]
    (G : StochasticBeliefGame Obs World Act) (controlled : Obs → Bool)
    {K : ℕ} (w : Obs → Fin K → World) (π : Obs → Act) {ε_det : ℝ}
    (hγ1 : G.γ < 1) (hε : 0 ≤ ε_det)
    (herr : ∀ o, ∀ a ∈ G.actions o,
      |rootAvgQ (G.worldQ (G.optimalValue hγ1) o) (w o) a -
        G.expectedQ (G.optimalValue hγ1) o a| ≤ ε_det)
    (hlegal : ∀ o, controlled o = true → π o ∈ G.actions o)
    (hgreedy : ∀ o, controlled o = true → ∀ a ∈ G.actions o,
      rootAvgQ (G.worldQ (G.optimalValue hγ1) o) (w o) a ≤
      rootAvgQ (G.worldQ (G.optimalValue hγ1) o) (w o) (π o)) :
    ‖G.optimalValue hγ1 - G.policyValue controlled π hγ1‖ ≤ 2 * ε_det / (1 - G.γ) := by
  have h := G.lookahead_greedy_suboptimality controlled π
    (Q_hat := fun o a => rootAvgQ (G.worldQ (G.optimalValue hγ1) o) (w o) a)
    hγ1 hε le_rfl herr hlegal (fun o ho a ha => by simpa using hgreedy o ho a ha)
  simpa using h

/-- **Corollary 2C-ii (Finite-Horizon Undiscounted Root-Averaged PIMC Suboptimality)**:
    over horizon `H` (including undiscounted `γ = 1`), root-averaged `K`-world PIMC with empirical
    mean error `≤ ε_det` achieves strategy suboptimality `≤ 2 * H * ε_det`. -/
theorem rootAvgPIMC_finite_horizon_suboptimality {Obs World Act : Type*} [Fintype World]
    (G : StochasticBeliefGame Obs World Act) (controlled : Obs → Bool)
    {V_base : Obs → ℝ} {K H : ℕ} (w : ℕ → Obs → Fin K → World) (π : ℕ → Obs → Act) {ε_det : ℝ}
    (hγ1 : G.γ ≤ 1) (hε : 0 ≤ ε_det)
    (herr : ∀ h < H, ∀ o, ∀ a ∈ G.actions o,
      |rootAvgQ (G.worldQ (G.finiteHorizonOptimal V_base h) o) (w h o) a -
        G.expectedQ (G.finiteHorizonOptimal V_base h) o a| ≤ ε_det)
    (hlegal : ∀ h < H, ∀ o, controlled o = true → π h o ∈ G.actions o)
    (hgreedy : ∀ h < H, ∀ o, controlled o = true → ∀ a ∈ G.actions o,
      rootAvgQ (G.worldQ (G.finiteHorizonOptimal V_base h) o) (w h o) a ≤
      rootAvgQ (G.worldQ (G.finiteHorizonOptimal V_base h) o) (w h o) (π h o)) :
    ∀ o, |G.finiteHorizonOptimal V_base H o -
      G.finiteHorizonPolicyValue controlled V_base π H o| ≤ 2 * (H : ℝ) * ε_det := by
  intro o
  have h := G.finite_horizon_greedy_suboptimality controlled
    (Qhat := fun h o a => rootAvgQ (G.worldQ (G.finiteHorizonOptimal V_base h) o) (w h o) a)
    hγ1 hε le_rfl herr hlegal (fun h hh x hx a ha => by simpa using hgreedy h hh x hx a ha)
    H le_rfl o
  linarith

/-- Actions for the 3-world majority-vote vs. root-averaged Q counterexample. -/
inductive VoteAct
  | risky
  | hedge
  deriving DecidableEq

/-- Per-world exact Q-values on `K = 3` equally likely determinized worlds (`Fin 3`):
    - Worlds `0, 1`: `risky ↦ 3/5`, `hedge ↦ 1/2` (`risky` wins 2 of 3 per-world argmax votes);
    - World `2`:     `risky ↦ 0`,   `hedge ↦ 1/2` (`hedge` wins 1 of 3 votes, avoids catastrophe). -/
noncomputable def voteWorldQ (i : Fin 3) (a : VoteAct) : ℝ :=
  match a with
  | VoteAct.risky => if i.val < 2 then 3 / 5 else 0
  | VoteAct.hedge => 1 / 2

/-- Unique per-world argmax in each of the 3 determinized worlds. -/
def votePerWorldArgmax (i : Fin 3) : VoteAct :=
  if i.val < 2 then VoteAct.risky else VoteAct.hedge

/-- Majority-vote count across `Fin 3` determinized worlds. -/
def voteCount (a : VoteAct) : ℕ :=
  (Finset.univ.filter fun i : Fin 3 => votePerWorldArgmax i = a).card

/-- **Theorem 2D (Majority-Vote-of-Argmax Failure vs. Root-Averaged Q Optimality)**:
    Across `K = 3` equally-likely determinized worlds:
    1. `votePerWorldArgmax i` is the strict unique argmax of `voteWorldQ i` in every world `i`;
    2. Majority-vote counts give `risky` **2** votes vs. `hedge` **1** vote (so majority-vote
       selects `risky`);
    3. Root-averaged Q-values satisfy `rootAvgQ(risky) = 2/5 < 1/2 = rootAvgQ(hedge)` (gap `1/10`);
    4. Thus majority-vote-of-argmax selects a strictly suboptimal action while root-averaged Q
       selects the exact optimum `hedge`! -/
theorem majorityVote_vs_rootAvg_counterexample :
    (∀ i : Fin 3, ∀ a : VoteAct, a ≠ votePerWorldArgmax i →
      voteWorldQ i a < voteWorldQ i (votePerWorldArgmax i)) ∧
    voteCount VoteAct.risky = 2 ∧
    voteCount VoteAct.hedge = 1 ∧
    voteCount VoteAct.hedge < voteCount VoteAct.risky ∧
    rootAvgQ voteWorldQ id VoteAct.risky = 2 / 5 ∧
    rootAvgQ voteWorldQ id VoteAct.hedge = 1 / 2 ∧
    rootAvgQ voteWorldQ id VoteAct.risky < rootAvgQ voteWorldQ id VoteAct.hedge := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i a hne
    fin_cases i <;> cases a <;>
      first | (simp [votePerWorldArgmax] at hne; done) | (simp [voteWorldQ, votePerWorldArgmax]; try norm_num)
  · decide
  · decide
  · decide
  · simp only [rootAvgQ, Fin.sum_univ_three, id_eq]
    simp [voteWorldQ]
    norm_num
  · simp only [rootAvgQ, Fin.sum_univ_three, id_eq]
    simp [voteWorldQ]
    try norm_num
  · simp only [rootAvgQ, Fin.sum_univ_three, id_eq]
    simp [voteWorldQ]
    norm_num

/-- Visit-weighted Q aggregation `(∑_i n_i * Q(w_i, a)) / (∑_i n_i)` across `K` determinized
    worlds (models `stepsp.rs:2140-2150`'s visit-weighted / missing-world-omitted `e.1 / e.0`). -/
noncomputable def visitWeightedQ {World Act : Type*} {K : ℕ}
    (Q_world : World → Act → ℝ) (visits : Fin K → Act → ℝ) (w : Fin K → World) (a : Act) : ℝ :=
  (∑ i : Fin K, visits i a * Q_world (w i) a) / (∑ i : Fin K, visits i a)

/-- 4-world survival-bias payoffs:
    - `risky` scores `9/10` in world 0 and `1/10` in worlds 1, 2, 3 (true mean `3/10`);
    - `hedge` scores `1/2` uniformly across all 4 worlds (true mean `1/2`). -/
noncomputable def survWorldQ (i : Fin 4) (a : VoteAct) : ℝ :=
  match a with
  | VoteAct.risky => if i.val = 0 then 9 / 10 else 1 / 10
  | VoteAct.hedge => 1 / 2

/-- Visit allocation across 4 determinized trees: in world 0, PUCT concentrates `100` visits on
    `risky`, while in worlds 1, 2, 3 `risky` gets only `1` visit (or `0` if unwidened); `hedge`
    gets `25` visits in every world. -/
def survVisits (i : Fin 4) (a : VoteAct) : ℝ :=
  match a with
  | VoteAct.risky => if i.val = 0 then 100 else 1
  | VoteAct.hedge => 25

/-- **Theorem 2D-ii (Visit-Weighted / Survival-Bias PIMC Failure vs. Unweighted Root-Averaged Q)**:
    Directly formalizes the `stepsp.rs:2123-2165` PIMC aggregation bias:
    even when every world has positive visits (`n ≥ 1`), weighting world Q-values by per-world
    visit counts `n_i` inflates `risky`'s estimate from its true mean `3/10` to `903/1030 > 1/2`,
    causing visit-weighted PIMC to pick strictly suboptimal `risky` over `hedge` (losing `1/5`
    expected value), whereas unweighted `rootAvgQ` picks the exact optimum `hedge`! -/
theorem visitWeightedPIMC_survival_bias_counterexample :
    rootAvgQ survWorldQ id VoteAct.risky = 3 / 10 ∧
    rootAvgQ survWorldQ id VoteAct.hedge = 1 / 2 ∧
    rootAvgQ survWorldQ id VoteAct.risky < rootAvgQ survWorldQ id VoteAct.hedge ∧
    visitWeightedQ survWorldQ survVisits id VoteAct.risky = 903 / 1030 ∧
    visitWeightedQ survWorldQ survVisits id VoteAct.hedge = 1 / 2 ∧
    visitWeightedQ survWorldQ survVisits id VoteAct.hedge <
      visitWeightedQ survWorldQ survVisits id VoteAct.risky := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp only [rootAvgQ, visitWeightedQ, Fin.sum_univ_four, id_eq];
     simp [survWorldQ, survVisits]; try norm_num)

/-! ### 2D. Zero-Leakage Observation Regression Lemma -/

/-- Conditional expectation `E[Y | o] = ∑_w μ(o, w) * Y(o, w)` over hidden worlds `w`. -/
def condExp {Obs World : Type*} [Fintype World]
    (μ : Obs → World → ℝ) (Y : Obs → World → ℝ) (o : Obs) : ℝ :=
  ∑ w : World, μ o w * Y o w

/-- Pointwise conditional squared error at observation `o`: `E_{w ~ μ(o)}[(Y(o, w) - f(o))^2]`. -/
def condMSE {Obs World : Type*} [Fintype World]
    (μ : Obs → World → ℝ) (Y : Obs → World → ℝ) (f : Obs → ℝ) (o : Obs) : ℝ :=
  ∑ w : World, μ o w * (Y o w - f o) ^ 2

/-- Total expected squared error over `(o, w) ~ p_O(o) * μ(o, w)` for an observation-only predictor
    `f : Obs → ℝ`. -/
def totalMSE {Obs World : Type*} [Fintype Obs] [Fintype World]
    (pO : Obs → ℝ) (μ : Obs → World → ℝ) (Y : Obs → World → ℝ) (f : Obs → ℝ) : ℝ :=
  ∑ o : Obs, pO o * condMSE μ Y f o

/-- **Theorem 2E-i (Pointwise Conditional Pythagorean Identity)**:
    at every observation `o` with `∑_w μ(o, w) = 1`:
    `E[(Y - f(o))^2 | o] = E[(Y - E[Y | o])^2 | o] + (E[Y | o] - f(o))^2`. -/
theorem obs_regression_pythagorean_pointwise {Obs World : Type*} [Fintype World]
    (μ : Obs → World → ℝ) (Y : Obs → World → ℝ) (f : Obs → ℝ) (o : Obs)
    (hsum : ∑ w : World, μ o w = 1) :
    condMSE μ Y f o =
      condMSE μ Y (condExp μ Y) o + (condExp μ Y o - f o) ^ 2 := by
  unfold condMSE
  set m := condExp μ Y o
  have hexpand : ∀ w : World,
      μ o w * (Y o w - f o) ^ 2 =
      μ o w * (Y o w - m) ^ 2 + 2 * (m - f o) * (μ o w * (Y o w - m)) +
      μ o w * (m - f o) ^ 2 := fun w => by ring
  calc
    ∑ w : World, μ o w * (Y o w - f o) ^ 2
        = ∑ w : World, (μ o w * (Y o w - m) ^ 2 +
            2 * (m - f o) * (μ o w * (Y o w - m)) +
            μ o w * (m - f o) ^ 2) := Finset.sum_congr rfl fun w _ => hexpand w
    _ = (∑ w : World, μ o w * (Y o w - m) ^ 2) +
        (∑ w : World, 2 * (m - f o) * (μ o w * (Y o w - m))) +
        (∑ w : World, μ o w * (m - f o) ^ 2) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = (∑ w : World, μ o w * (Y o w - m) ^ 2) +
        2 * (m - f o) * (∑ w : World, μ o w * (Y o w - m)) +
        (∑ w : World, μ o w) * (m - f o) ^ 2 := by
          rw [← Finset.mul_sum, ← Finset.sum_mul]
    _ = (∑ w : World, μ o w * (Y o w - m) ^ 2) + (m - f o) ^ 2 := by
          have hcross : ∑ w : World, μ o w * (Y o w - m) = 0 := by
            have h1 : ∑ w : World, μ o w * (Y o w - m) =
                (∑ w : World, μ o w * Y o w) - (∑ w : World, μ o w) * m := by
              rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun w _ => by ring
            rw [h1, hsum, one_mul]
            change condExp μ Y o - m = 0
            ring
          rw [hcross, hsum]
          ring

/-- **Theorem 2E-ii (Global Zero-Leakage Observation Regression Pythagorean Identity)**:
    for any observation marginal `pO` and normalized beliefs `μ`,
    `E[(Y - f(o))^2] = E[(Y - E[Y | o])^2] + E[(E[Y | o] - f(o))^2]`. -/
theorem obs_regression_pythagorean {Obs World : Type*} [Fintype Obs] [Fintype World]
    (pO : Obs → ℝ) (μ : Obs → World → ℝ) (Y : Obs → World → ℝ) (f : Obs → ℝ)
    (hsum : ∀ o, ∑ w : World, μ o w = 1) :
    totalMSE pO μ Y f =
      totalMSE pO μ Y (condExp μ Y) + ∑ o : Obs, pO o * (condExp μ Y o - f o) ^ 2 := by
  unfold totalMSE
  have hterm : ∀ o : Obs,
      pO o * condMSE μ Y f o =
      pO o * condMSE μ Y (condExp μ Y) o + pO o * (condExp μ Y o - f o) ^ 2 := fun o => by
    rw [obs_regression_pythagorean_pointwise μ Y f o (hsum o)]
    ring
  rw [Finset.sum_congr rfl fun o _ => hterm o, Finset.sum_add_distrib]

/-- **Theorem 2E-iii (Uniqueness of Conditional Expectation as MSE Minimizer)**:
    `f* = condExp μ Y` minimizes `totalMSE` over all observation-only functions `f : Obs → ℝ`,
    and any minimizer `f` agrees with `condExp μ Y` on every observation with `pO o > 0`. -/
theorem obs_regression_minimizer {Obs World : Type*} [Fintype Obs] [Fintype World]
    (pO : Obs → ℝ) (μ : Obs → World → ℝ) (Y : Obs → World → ℝ)
    (hpO : ∀ o, 0 ≤ pO o) (hsum : ∀ o, ∑ w : World, μ o w = 1) :
    (∀ f : Obs → ℝ, totalMSE pO μ Y (condExp μ Y) ≤ totalMSE pO μ Y f) ∧
    (∀ f : Obs → ℝ, totalMSE pO μ Y f ≤ totalMSE pO μ Y (condExp μ Y) →
      ∀ o, 0 < pO o → f o = condExp μ Y o) := by
  constructor
  · intro f
    rw [obs_regression_pythagorean pO μ Y f hsum]
    have hnonneg : 0 ≤ ∑ o : Obs, pO o * (condExp μ Y o - f o) ^ 2 :=
      Finset.sum_nonneg fun o _ => mul_nonneg (hpO o) (sq_nonneg _)
    linarith
  · intro f hle o hpos
    rw [obs_regression_pythagorean pO μ Y f hsum] at hle
    have hsum_le : ∑ x : Obs, pO x * (condExp μ Y x - f x) ^ 2 ≤ 0 := by linarith
    have hterm_le : pO o * (condExp μ Y o - f o) ^ 2 ≤
        ∑ x : Obs, pO x * (condExp μ Y x - f x) ^ 2 :=
      Finset.single_le_sum (f := fun x => pO x * (condExp μ Y x - f x) ^ 2)
        (fun x _ => mul_nonneg (hpO x) (sq_nonneg _)) (Finset.mem_univ o)
    have hprod_le : pO o * (condExp μ Y o - f o) ^ 2 ≤ 0 := le_trans hterm_le hsum_le
    by_contra hne
    have hsq_pos : 0 < (condExp μ Y o - f o) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hne))
    have hprod_pos : 0 < pO o * (condExp μ Y o - f o) ^ 2 := mul_pos hpos hsq_pos
    linarith

/-- **Corollary 2E-a (Unbiased Targets Recover `T_mem`)**:
    when self-play supplies unbiased belief-averaged targets (`condExp G.belief Y = G.expectimaxBellman V`),
    MSE regression over zero-leakage observation-only functions uniquely recovers `T_mem(V)` on the
    support of `pO`. -/
theorem unbiased_target_recovers_expectimax {Obs World Act : Type*} [Fintype Obs] [Fintype World]
    (G : StochasticBeliefGame Obs World Act) (pO : Obs → ℝ) (V : Obs → ℝ)
    (Y : Obs → World → ℝ) (f : Obs → ℝ)
    (hpO : ∀ o, 0 ≤ pO o)
    (hunbiased : ∀ o, condExp G.belief Y o = G.expectimaxBellman V o)
    (hmin : totalMSE pO G.belief Y f ≤ totalMSE pO G.belief Y (G.expectimaxBellman V)) :
    ∀ o, 0 < pO o → f o = G.expectimaxBellman V o := by
  have hce : condExp G.belief Y = G.expectimaxBellman V := funext hunbiased
  rw [← hce] at hmin
  intro o hpos
  rw [← hunbiased o]
  exact (obs_regression_minimizer pO G.belief Y hpO G.belief_sum_one).2 f hmin o hpos

/-- **Corollary 2E-b (Clairvoyant Self-Play Targets Bias Even a Zero-Leakage Observation-Only NN!)**:
    if self-play generates omniscient / peeking targets `Y(o, w) = max_a Q_V(o, w, a)`, then EVEN A
    STRICTLY ZERO-LEAKAGE observation-only value head trained by MSE converges to the biased
    clairvoyant operator `T_clair(V)` (and on `hedgeGame` with `V = V*_clair`, strictly
    overestimates `V*_mem(root) = 3/4` as `f(root) = 1`)! -/
theorem clairvoyant_target_recovers_biased_clair {Obs World Act : Type*} [Fintype Obs] [Fintype World]
    (G : StochasticBeliefGame Obs World Act) (pO : Obs → ℝ) (V : Obs → ℝ) (f : Obs → ℝ)
    (hpO : ∀ o, 0 ≤ pO o)
    (hmin : totalMSE pO G.belief
      (fun o w => (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w)) f ≤
      totalMSE pO G.belief
      (fun o w => (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w))
      (G.clairvoyantBellman V)) :
    ∀ o, 0 < pO o → f o = G.clairvoyantBellman V o := by
  have hce :
      condExp G.belief (fun o w => (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w)) =
      G.clairvoyantBellman V := by
    funext o; rfl
  rw [← hce] at hmin
  intro o hpos
  have := (obs_regression_minimizer pO G.belief
    (fun o w => (G.actions o).sup' (G.actions_nonempty o) (G.worldQ V o w))
    hpO G.belief_sum_one).2 f hmin o hpos
  rwa [congrFun hce o] at this

/-! ### 3. Multi-Stage Spell Pipeline Non-Starvation & Stage-Weight Necessity -/

/-- **Theorem 3A (Multi-Stage Spell Pipeline PUCT Exploration Guarantee)**:
    in a `d`-stage sequential spell pipeline (e.g., `d = 6` or `8`), if EVERY stage `j : Fin d`
    applies a positive prior floor `0 < η j ≤ 1` and receives PUCT budget
    `T j > 4 * |A j|² / (c_puct * η j)² + 2 * |A j| / η j - 1`, then EVERY legal action `a ∈ A j`
    at EVERY stage `j : Fin d` is visited at least once (`1 ≤ visitCount (sel j) (T j) a`),
    giving strictly positive empirical visit probability `1 / T j ≤ visitCount / T j`. -/
theorem multistage_puct_visits_every_action {d : ℕ} {Act : Fin d → Type*}
    [∀ j, DecidableEq (Act j)]
    (A : ∀ j : Fin d, Finset (Act j))
    (P : ∀ j : Fin d, Act j → ℝ)
    (Q : ∀ j : Fin d, ℕ → Act j → ℝ)
    (sel : ∀ j : Fin d, ℕ → Act j)
    (c_puct : ℝ) (η : Fin d → ℝ) (T : Fin d → ℕ)
    (hc : 0 < c_puct)
    (hη0 : ∀ j, 0 < η j) (hη1 : ∀ j, η j ≤ 1)
    (hmem : ∀ j t, sel j t ∈ A j)
    (hpuct : ∀ j t, ∀ x ∈ A j,
      puctScore (Q j t x) (priorFloor (P j) (η j) (A j) x) c_puct t (visitCount (sel j) t x) ≤
      puctScore (Q j t (sel j t)) (priorFloor (P j) (η j) (A j) (sel j t)) c_puct t
        (visitCount (sel j) t (sel j t)))
    (hP_nonneg : ∀ j, ∀ b ∈ A j, 0 ≤ P j b)
    (hP_sum : ∀ j, ∑ b ∈ A j, P j b ≤ 1)
    (hQ : ∀ j t, ∀ x ∈ A j, 0 ≤ Q j t x ∧ Q j t x ≤ 1)
    (hT : ∀ j, 4 * ((A j).card : ℝ) ^ 2 / (c_puct * η j) ^ 2 +
      2 * ((A j).card : ℝ) / η j - 1 < (T j : ℝ)) :
    (∀ j, ∀ a ∈ A j, 1 ≤ visitCount (sel j) (T j) a) ∧
    (∀ j, 0 < (T j : ℝ)) ∧
    (∀ j, ∀ a ∈ A j, 1 / (T j : ℝ) ≤ (visitCount (sel j) (T j) a : ℝ) / (T j : ℝ)) := by
  have hvis : ∀ j, ∀ a ∈ A j, 1 ≤ visitCount (sel j) (T j) a := fun j =>
    puct_visits_every_action_priorFloor (hmem j) (hpuct j) hc (hη0 j) (hη1 j)
      (hP_nonneg j) (hP_sum j) (hQ j) (hT j)
  have hTpos : ∀ j, 0 < (T j : ℝ) := by
    intro j
    have hA : (A j).Nonempty := ⟨sel j 0, hmem j 0⟩
    have hcard_ge1 : (1 : ℝ) ≤ ((A j).card : ℝ) := by exact_mod_cast hA.card_pos
    have h2 : 1 ≤ 2 * ((A j).card : ℝ) / η j := by
      rw [le_div_iff₀ (hη0 j)]
      nlinarith [hη1 j]
    have hsq : 0 < 4 * ((A j).card : ℝ) ^ 2 / (c_puct * η j) ^ 2 := by
      have hcard_pos : (0 : ℝ) < ((A j).card : ℝ) := lt_of_lt_of_le zero_lt_one hcard_ge1
      have hden_pos : 0 < (c_puct * η j) ^ 2 := pow_pos (mul_pos hc (hη0 j)) 2
      exact div_pos (by positivity) hden_pos
    linarith [hT j]
  refine ⟨hvis, hTpos, ?_⟩
  intro j a ha
  apply div_le_div_of_nonneg_right _ (hTpos j).le
  exact_mod_cast hvis j a ha

private lemma fin_prod_le_prod {d : ℕ} {f g : Fin d → ℝ}
    (hf : ∀ j : Fin d, 0 ≤ f j) (hfg : ∀ j : Fin d, f j ≤ g j) :
    ∏ j : Fin d, f j ≤ ∏ j : Fin d, g j := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [Fin.prod_univ_succ, Fin.prod_univ_succ]
    exact mul_le_mul (hfg 0) (ih (fun j => hf j.succ) (fun j => hfg j.succ))
      (Finset.prod_nonneg fun j _ => hf j.succ) (le_trans (hf 0) (hfg 0))

/-- **Theorem 3B (Multi-Stage Spell Pipeline Zero Perpetual Avoidance)**:
    given a `d`-stage sequential spell pipeline where EVERY stage `j : Fin d` satisfies the
    prior-floor PUCT budget bound (Theorem 3A) and selects stage actions with probability at least
    the empirical visit fraction `visitCount (sel j) (T j) a / T j` (bounded in `[0, 1]`),
    ANY legal `d`-stage turn tuple `a : ∀ j, Act j` (including every Pareto-minimal 6-stage spell
    turn) has strictly positive single-turn hit probability `p_turn ≥ ∏ j, (1 / T j) > 0`,
    exponential avoidance decay `(1 - p_turn)^M ≤ exp(-M * ∏ j, (1 / T j))`, and zero perpetual
    avoidance `(1 - p_turn)^M → 0` as `M → ∞`. -/
theorem multistage_spell_pipeline_zero_avoidance {d : ℕ} {Act : Fin d → Type*}
    [∀ j, DecidableEq (Act j)]
    (A : ∀ j : Fin d, Finset (Act j))
    (P : ∀ j : Fin d, Act j → ℝ)
    (Q : ∀ j : Fin d, ℕ → Act j → ℝ)
    (sel : ∀ j : Fin d, ℕ → Act j)
    (π_stage : ∀ j : Fin d, Act j → ℝ)
    (a_turn : ∀ j : Fin d, Act j)
    (c_puct : ℝ) (η : Fin d → ℝ) (T : Fin d → ℕ)
    (hc : 0 < c_puct)
    (hη0 : ∀ j, 0 < η j) (hη1 : ∀ j, η j ≤ 1)
    (hmem : ∀ j t, sel j t ∈ A j)
    (hpuct : ∀ j t, ∀ x ∈ A j,
      puctScore (Q j t x) (priorFloor (P j) (η j) (A j) x) c_puct t (visitCount (sel j) t x) ≤
      puctScore (Q j t (sel j t)) (priorFloor (P j) (η j) (A j) (sel j t)) c_puct t
        (visitCount (sel j) t (sel j t)))
    (hP_nonneg : ∀ j, ∀ b ∈ A j, 0 ≤ P j b)
    (hP_sum : ∀ j, ∑ b ∈ A j, P j b ≤ 1)
    (hQ : ∀ j t, ∀ x ∈ A j, 0 ≤ Q j t x ∧ Q j t x ≤ 1)
    (hT : ∀ j, 4 * ((A j).card : ℝ) ^ 2 / (c_puct * η j) ^ 2 +
      2 * ((A j).card : ℝ) / η j - 1 < (T j : ℝ))
    (hlegal : ∀ j, a_turn j ∈ A j)
    (hπ_ge : ∀ j, ∀ x ∈ A j, (visitCount (sel j) (T j) x : ℝ) / (T j : ℝ) ≤ π_stage j x)
    (hπ_le : ∀ j, ∀ x ∈ A j, π_stage j x ≤ 1) :
    let p_min : ℝ := ∏ j : Fin d, (1 / (T j : ℝ))
    let p_turn : ℝ := ∏ j : Fin d, π_stage j (a_turn j)
    0 < p_min ∧ p_min ≤ p_turn ∧ p_turn ≤ 1 ∧
    (∀ M : ℕ, (1 - p_turn) ^ M ≤ Real.exp (-(M : ℝ) * p_min)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p_turn) ^ M) Filter.atTop (nhds 0) := by
  dsimp only
  obtain ⟨_, hTpos, hfrac⟩ := multistage_puct_visits_every_action A P Q sel c_puct η T
    hc hη0 hη1 hmem hpuct hP_nonneg hP_sum hQ hT
  set p_min : ℝ := ∏ j : Fin d, (1 / (T j : ℝ))
  set p_turn : ℝ := ∏ j : Fin d, π_stage j (a_turn j)
  have hstep_pos : ∀ j : Fin d, 0 < 1 / (T j : ℝ) := fun j => div_pos one_pos (hTpos j)
  have hstep_le : ∀ j : Fin d, 1 / (T j : ℝ) ≤ π_stage j (a_turn j) := fun j =>
    le_trans (hfrac j (a_turn j) (hlegal j)) (hπ_ge j (a_turn j) (hlegal j))
  have hp_min_pos : 0 < p_min := Finset.prod_pos fun j _ => hstep_pos j
  have hp_min_le_turn : p_min ≤ p_turn :=
    fin_prod_le_prod (fun j => (hstep_pos j).le) hstep_le
  have hp_turn_le_one : p_turn ≤ 1 := by
    have h1 : p_turn ≤ ∏ _j : Fin d, (1 : ℝ) :=
      fin_prod_le_prod
        (fun j => le_trans (hstep_pos j).le (hstep_le j))
        (fun j => hπ_le j (a_turn j) (hlegal j))
    simpa using h1
  have hp_min_le_one : p_min ≤ 1 := le_trans hp_min_le_turn hp_turn_le_one
  have hp_turn_pos : 0 < p_turn := lt_of_lt_of_le hp_min_pos hp_min_le_turn
  refine ⟨hp_min_pos, hp_min_le_turn, hp_turn_le_one, ?_,
    avoidance_prob_tendsto_zero hp_turn_pos hp_turn_le_one⟩
  intro M
  have hpow := avoidance_prob_le_exp (L := 1) (M := M) hp_min_pos hp_min_le_one
    (by simpa using hp_min_le_turn) hp_turn_le_one
  have h := le_trans hpow.1 hpow.2
  simpa using h

/-- Explicit 6-stage Full-46 spell pipeline non-starvation & zero-avoidance corollary (`d = 6`). -/
theorem spell_6stage_zero_avoidance {Act : Fin 6 → Type*} [∀ j, DecidableEq (Act j)]
    (A : ∀ j : Fin 6, Finset (Act j))
    (P : ∀ j : Fin 6, Act j → ℝ)
    (Q : ∀ j : Fin 6, ℕ → Act j → ℝ)
    (sel : ∀ j : Fin 6, ℕ → Act j)
    (π_stage : ∀ j : Fin 6, Act j → ℝ)
    (a_turn : ∀ j : Fin 6, Act j)
    (c_puct : ℝ) (η : Fin 6 → ℝ) (T : Fin 6 → ℕ)
    (hc : 0 < c_puct)
    (hη0 : ∀ j, 0 < η j) (hη1 : ∀ j, η j ≤ 1)
    (hmem : ∀ j t, sel j t ∈ A j)
    (hpuct : ∀ j t, ∀ x ∈ A j,
      puctScore (Q j t x) (priorFloor (P j) (η j) (A j) x) c_puct t (visitCount (sel j) t x) ≤
      puctScore (Q j t (sel j t)) (priorFloor (P j) (η j) (A j) (sel j t)) c_puct t
        (visitCount (sel j) t (sel j t)))
    (hP_nonneg : ∀ j, ∀ b ∈ A j, 0 ≤ P j b)
    (hP_sum : ∀ j, ∑ b ∈ A j, P j b ≤ 1)
    (hQ : ∀ j t, ∀ x ∈ A j, 0 ≤ Q j t x ∧ Q j t x ≤ 1)
    (hT : ∀ j, 4 * ((A j).card : ℝ) ^ 2 / (c_puct * η j) ^ 2 +
      2 * ((A j).card : ℝ) / η j - 1 < (T j : ℝ))
    (hlegal : ∀ j, a_turn j ∈ A j)
    (hπ_ge : ∀ j, ∀ x ∈ A j, (visitCount (sel j) (T j) x : ℝ) / (T j : ℝ) ≤ π_stage j x)
    (hπ_le : ∀ j, ∀ x ∈ A j, π_stage j x ≤ 1) :
    let p_min : ℝ := ∏ j : Fin 6, (1 / (T j : ℝ))
    let p_turn : ℝ := ∏ j : Fin 6, π_stage j (a_turn j)
    0 < p_min ∧ p_min ≤ p_turn ∧ p_turn ≤ 1 ∧
    (∀ M : ℕ, (1 - p_turn) ^ M ≤ Real.exp (-(M : ℝ) * p_min)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p_turn) ^ M) Filter.atTop (nhds 0) :=
  multistage_spell_pipeline_zero_avoidance A P Q sel π_stage a_turn c_puct η T
    hc hη0 hη1 hmem hpuct hP_nonneg hP_sum hQ hT hlegal hπ_ge hπ_le

/-- Explicit 8-stage Full-46 T2 lattice non-starvation & zero-avoidance corollary (`d = 8`). -/
theorem spell_8stage_zero_avoidance {Act : Fin 8 → Type*} [∀ j, DecidableEq (Act j)]
    (A : ∀ j : Fin 8, Finset (Act j))
    (P : ∀ j : Fin 8, Act j → ℝ)
    (Q : ∀ j : Fin 8, ℕ → Act j → ℝ)
    (sel : ∀ j : Fin 8, ℕ → Act j)
    (π_stage : ∀ j : Fin 8, Act j → ℝ)
    (a_turn : ∀ j : Fin 8, Act j)
    (c_puct : ℝ) (η : Fin 8 → ℝ) (T : Fin 8 → ℕ)
    (hc : 0 < c_puct)
    (hη0 : ∀ j, 0 < η j) (hη1 : ∀ j, η j ≤ 1)
    (hmem : ∀ j t, sel j t ∈ A j)
    (hpuct : ∀ j t, ∀ x ∈ A j,
      puctScore (Q j t x) (priorFloor (P j) (η j) (A j) x) c_puct t (visitCount (sel j) t x) ≤
      puctScore (Q j t (sel j t)) (priorFloor (P j) (η j) (A j) (sel j t)) c_puct t
        (visitCount (sel j) t (sel j t)))
    (hP_nonneg : ∀ j, ∀ b ∈ A j, 0 ≤ P j b)
    (hP_sum : ∀ j, ∑ b ∈ A j, P j b ≤ 1)
    (hQ : ∀ j t, ∀ x ∈ A j, 0 ≤ Q j t x ∧ Q j t x ≤ 1)
    (hT : ∀ j, 4 * ((A j).card : ℝ) ^ 2 / (c_puct * η j) ^ 2 +
      2 * ((A j).card : ℝ) / η j - 1 < (T j : ℝ))
    (hlegal : ∀ j, a_turn j ∈ A j)
    (hπ_ge : ∀ j, ∀ x ∈ A j, (visitCount (sel j) (T j) x : ℝ) / (T j : ℝ) ≤ π_stage j x)
    (hπ_le : ∀ j, ∀ x ∈ A j, π_stage j x ≤ 1) :
    let p_min : ℝ := ∏ j : Fin 8, (1 / (T j : ℝ))
    let p_turn : ℝ := ∏ j : Fin 8, π_stage j (a_turn j)
    0 < p_min ∧ p_min ≤ p_turn ∧ p_turn ≤ 1 ∧
    (∀ M : ℕ, (1 - p_turn) ^ M ≤ Real.exp (-(M : ℝ) * p_min)) ∧
    Filter.Tendsto (fun M : ℕ => (1 - p_turn) ^ M) Filter.atTop (nhds 0) :=
  multistage_spell_pipeline_zero_avoidance A P Q sel π_stage a_turn c_puct η T
    hc hη0 hη1 hmem hpuct hP_nonneg hP_sum hQ hT hlegal hπ_ge hπ_le

/-! ### 3B. Single-Stage Starvation & Zero-Stage-Weight Counterexamples -/

/-- Observations for the `d`-stage single-stage starvation counterexample: `root` and `done`. -/
inductive StageStarveObs
  | root
  | done
  deriving DecidableEq

instance : Fintype StageStarveObs :=
  ⟨{StageStarveObs.root, StageStarveObs.done}, fun o => by cases o <;> simp⟩

/-- A `d`-stage turn tuple `(a_0, ..., a_{d-1})` where each stage chooses from `TrapAct`
    (`stay` = pass/default vs. `exile` = winning spell line, e.g., in `CombatSpells` or
    `S0_ALT_CARD`). -/
abbrev StageTurnAct (d : ℕ) := Fin d → TrapAct

/-- Concrete `d`-stage memoryless stochastic game with a designated critical spell stage `j_star`:
    the winning full-turn spell line requires choosing `TrapAct.exile` at `j_star` (earning payoff
    `Δ > 0`), whereas choosing `TrapAct.stay` at `j_star` earns `0` regardless of the other stages. -/
def singleStageStarveGame (d : ℕ) (j_star : Fin d) (Δ γ : ℝ) (hγ : 0 ≤ γ) :
    StochasticBeliefGame StageStarveObs Unit (StageTurnAct d) where
  actions _ := Finset.univ
  actions_nonempty _ := ⟨fun _ => TrapAct.stay, Finset.mem_univ _⟩
  belief _ _ := 1
  belief_nonneg _ _ := by norm_num
  belief_sum_one _ := by simp
  step _ _ _ := StageStarveObs.done
  reward o _ a := match o, a j_star with
    | StageStarveObs.root, TrapAct.exile => Δ
    | _, _ => 0
  opp _ _ _ := false
  γ := γ
  γ_nonneg := hγ

/-- Exact optimal memoryless value of `singleStageStarveGame`: `V*_mem(root) = Δ`, `V*_mem(done) = 0`. -/
def stageStarveOptVal (Δ : ℝ) : StageStarveObs → ℝ
  | StageStarveObs.root => Δ
  | StageStarveObs.done => 0

lemma singleStageStarveGame_optimalValue_eq (d : ℕ) (j_star : Fin d) {Δ γ : ℝ}
    (hΔ : 0 ≤ Δ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    (singleStageStarveGame d j_star Δ γ hγ).optimalValue hγ1 = stageStarveOptVal Δ := by
  symm
  apply (singleStageStarveGame d j_star Δ γ hγ).optimalValue_unique hγ1
  funext o
  cases o with
  | root =>
    unfold StochasticBeliefGame.expectimaxBellman
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ singleStageStarveGame
      cases ha : a j_star <;> simp [ha, edgeSign, stageStarveOptVal, hΔ]
    · let a_win : StageTurnAct d := fun _ => TrapAct.exile
      have hle := Finset.le_sup'
        (f := (singleStageStarveGame d j_star Δ γ hγ).expectedQ (stageStarveOptVal Δ)
          StageStarveObs.root)
        (Finset.mem_univ a_win)
      have hval : (singleStageStarveGame d j_star Δ γ hγ).expectedQ (stageStarveOptVal Δ)
          StageStarveObs.root a_win = Δ := by
        unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ singleStageStarveGame
        simp [a_win, edgeSign, stageStarveOptVal]
      rw [hval] at hle
      exact hle
  | done =>
    unfold StochasticBeliefGame.expectimaxBellman
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun a _ => ?_
      unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ singleStageStarveGame
      simp [edgeSign, stageStarveOptVal]
    · have hle := Finset.le_sup'
        (f := (singleStageStarveGame d j_star Δ γ hγ).expectedQ (stageStarveOptVal Δ)
          StageStarveObs.done)
        (Finset.mem_univ (fun _ => TrapAct.stay))
      have h0 : (singleStageStarveGame d j_star Δ γ hγ).expectedQ (stageStarveOptVal Δ)
          StageStarveObs.done (fun _ => TrapAct.stay) = 0 := by
        unfold StochasticBeliefGame.expectedQ StochasticBeliefGame.worldQ singleStageStarveGame
        simp [edgeSign, stageStarveOptVal]
      rw [h0] at hle
      exact hle

/-- **Theorem 3C (Single-Stage Starvation Counterexample in a `d`-Stage Spell Pipeline)**:
    Even if all `d - 1` other stages have full exploration and `ε = 0` exact learning, if even
    ONE critical spell stage `j_star : Fin d` (e.g., `CombatSpells` or `S0_ALT_CARD`) lacks a
    positive prior floor (`η_{j_star} = 0`), starts with `P_0(exile) = 0` (or
    `c_puct * P_0(exile) * √N < -Q_init`), and runs finite PUCT budget `N ≥ 1` with negative FPU
    `Q_init < 0`, then for ALL generations `k : ℕ`:
    1. The winning spell action `exile` at stage `j_star` is NEVER visited (`visitCount = 0`),
    2. The joint `d`-stage turn sampling probability of ANY winning turn (`a j_star = exile`) is
       identically `0` (perpetual avoidance `(1 - 0)^M = 1` for all `M : ℕ`), and
    3. `V*_mem(root) - V_k(root) = Δ > 0` FOREVER despite `ε = 0` on all visited actions! -/
theorem single_stage_starvation_counterexample {d : ℕ} (j_star : Fin d)
    {Δ γ c_puct Q_init : ℝ} {N : ℕ}
    {V : ℕ → StageStarveObs → ℝ}
    {P_j : ℕ → TrapAct → ℝ}
    {Q_j : ℕ → ℕ → TrapAct → ℝ}
    {sel_j : ℕ → ℕ → TrapAct}
    (π_other : ℕ → Fin d → TrapAct → ℝ)
    (hΔ : 0 < Δ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hc : 0 ≤ c_puct) (hQ_init : Q_init < 0) (hN : 0 < N)
    (hV0 : ∀ o, V 0 o = 0)
    (hP0_stay : 0 ≤ P_j 0 TrapAct.stay)
    (hP0_exile : 0 ≤ P_j 0 TrapAct.exile)
    -- Starved initial prior at stage `j_star` (no prior floor, e.g. `P_j 0 exile = 0`):
    (hP0_starve : c_puct * P_j 0 TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init)
    (hQ_stay : ∀ k, ∀ t < N, Q_j k t TrapAct.stay = 0 + γ * V k StageStarveObs.done)
    (hQ_exile : ∀ k, ∀ t < N, visitCount (sel_j k) t TrapAct.exile = 0 → Q_j k t TrapAct.exile = Q_init)
    (hpuct : ∀ k, ∀ t < N, ∀ x : TrapAct,
      puctScore (Q_j k t x) (P_j k x) c_puct t (visitCount (sel_j k) t x) ≤
      puctScore (Q_j k t (sel_j k t)) (P_j k (sel_j k t)) c_puct t
        (visitCount (sel_j k) t (sel_j k t)))
    -- Exact (`ε = 0`) value & policy updates on visited actions:
    (hV_fit_root : ∀ k, visitCount (sel_j k) N TrapAct.exile = 0 →
      V (k + 1) StageStarveObs.root = 0 + γ * V k StageStarveObs.done)
    (hV_fit_done : ∀ k, V (k + 1) StageStarveObs.done = 0)
    (hP_fit : ∀ k a, P_j (k + 1) a = (visitCount (sel_j k) N a : ℝ) / (N : ℝ)) :
    let G := singleStageStarveGame d j_star Δ γ hγ
    (∀ k, visitCount (sel_j k) N TrapAct.exile = 0) ∧
    (∀ k, P_j (k + 1) TrapAct.stay = 1) ∧
    (∀ k (a_win : StageTurnAct d), a_win j_star = TrapAct.exile →
      let p_turn := ∏ j : Fin d,
        if j = j_star then (visitCount (sel_j k) N (a_win j) : ℝ) / (N : ℝ)
        else π_other k j (a_win j)
      p_turn = 0 ∧ ∀ M : ℕ, (1 - p_turn) ^ M = 1) ∧
    (∀ k, G.optimalValue hγ1 StageStarveObs.root - V k StageStarveObs.root = Δ) := by
  dsimp only
  have hinv : ∀ k,
      (V k StageStarveObs.root = 0 ∧ V k StageStarveObs.done = 0) ∧
      0 ≤ P_j k TrapAct.stay ∧ 0 ≤ P_j k TrapAct.exile ∧
      c_puct * P_j k TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init ∧
      visitCount (sel_j k) N TrapAct.exile = 0 ∧
      visitCount (sel_j k) N TrapAct.stay = N := by
    intro k
    induction k with
    | zero =>
      have hQ0_stay : ∀ t < N, Q_j 0 t TrapAct.stay = 0 := fun t ht => by
        rw [hQ_stay 0 t ht, hV0 StageStarveObs.done]; ring
      have hrun := trap_puct_never_visits_exile hc hP0_stay hP0_exile hP0_starve
        hQ0_stay (hQ_exile 0) (hpuct 0)
      exact ⟨⟨hV0 StageStarveObs.root, hV0 StageStarveObs.done⟩,
        hP0_stay, hP0_exile, hP0_starve, hrun.2.1, hrun.2.2⟩
    | succ k ih =>
      obtain ⟨⟨_, hVk_done⟩, _, _, _, hex_k, _⟩ := ih
      have hVk1_root : V (k + 1) StageStarveObs.root = 0 := by
        rw [hV_fit_root k hex_k, hVk_done]; ring
      have hVk1_done : V (k + 1) StageStarveObs.done = 0 := hV_fit_done k
      have hPk1_stay : 0 ≤ P_j (k + 1) TrapAct.stay := by
        rw [hP_fit k TrapAct.stay]; positivity
      have hPk1_exile_eq : P_j (k + 1) TrapAct.exile = 0 := by
        rw [hP_fit k TrapAct.exile, hex_k]; simp
      have hPk1_exile : 0 ≤ P_j (k + 1) TrapAct.exile := by rw [hPk1_exile_eq]
      have hPk1_starve : c_puct * P_j (k + 1) TrapAct.exile * Real.sqrt (N : ℝ) < -Q_init := by
        rw [hPk1_exile_eq]
        simpa using neg_pos.mpr hQ_init
      have hQk1_stay : ∀ t < N, Q_j (k + 1) t TrapAct.stay = 0 := fun t ht => by
        rw [hQ_stay (k + 1) t ht, hVk1_done]; ring
      have hrun := trap_puct_never_visits_exile hc hPk1_stay hPk1_exile hPk1_starve
        hQk1_stay (hQ_exile (k + 1)) (hpuct (k + 1))
      exact ⟨⟨hVk1_root, hVk1_done⟩, hPk1_stay, hPk1_exile, hPk1_starve, hrun.2.1, hrun.2.2⟩
  have hopt_root : (singleStageStarveGame d j_star Δ γ hγ).optimalValue hγ1 StageStarveObs.root = Δ := by
    rw [singleStageStarveGame_optimalValue_eq d j_star hΔ.le hγ hγ1]; rfl
  refine ⟨fun k => (hinv k).2.2.2.2.1, fun k => ?_, ?_, ?_⟩
  · rw [hP_fit k TrapAct.stay, (hinv k).2.2.2.2.2]
    have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hN)
    exact div_self hN_ne
  · intro k a_win hwin
    have hzero_factor :
        (if j_star = j_star then (visitCount (sel_j k) N (a_win j_star) : ℝ) / (N : ℝ)
         else π_other k j_star (a_win j_star)) = 0 := by
      simp [hwin, (hinv k).2.2.2.2.1]
    have hprod_zero :
        (∏ j : Fin d,
          if j = j_star then (visitCount (sel_j k) N (a_win j) : ℝ) / (N : ℝ)
          else π_other k j (a_win j)) = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ j_star) hzero_factor
    refine ⟨hprod_zero, fun M => by rw [hprod_zero]; simp⟩
  · intro k
    rw [hopt_root, (hinv k).1.1]
    ring

/-- **Theorem 3D (Zero Stage-Budget / Zero Stage-Weight Necessity Counterexample)**:
    if stage `j_star` receives zero search budget (`N_{j_star} = 0`) OR zero training weight
    (`w_{j_star} = 0`, freezing `P_k = P_0` at `P_0(exile) = 0`), then `V*_mem(root) - V_k(root) = Δ > 0`
    forever even if all other stages have exact (`ε = 0`) updates! -/
theorem zero_stage_weight_starvation {d : ℕ} (j_star : Fin d)
    {Δ γ : ℝ} {V : ℕ → StageStarveObs → ℝ}
    {P_j : ℕ → TrapAct → ℝ}
    (hΔ : 0 < Δ) (hγ : 0 ≤ γ) (hγ1 : γ < 1)
    (hV0 : ∀ o, V 0 o = 0)
    -- Zero training weight `w_{j_star} = 0` freezes stage `j_star`'s policy at `P_0(exile) = 0`
    -- and prevents stage `j_star` winning-line backups from entering `V_{k+1}`:
    (hP0 : P_j 0 TrapAct.exile = 0)
    (hP_frozen : ∀ k a, P_j (k + 1) a = P_j k a)
    (hV_frozen : ∀ k, P_j k TrapAct.exile = 0 →
      V (k + 1) StageStarveObs.root = γ * V k StageStarveObs.done ∧
      V (k + 1) StageStarveObs.done = 0) :
    let G := singleStageStarveGame d j_star Δ γ hγ
    (∀ k, P_j k TrapAct.exile = 0) ∧
    (∀ k, V k StageStarveObs.root = 0) ∧
    (∀ k, G.optimalValue hγ1 StageStarveObs.root - V k StageStarveObs.root = Δ) := by
  dsimp only
  have hPzero : ∀ k, P_j k TrapAct.exile = 0 := by
    intro k
    induction k with
    | zero => exact hP0
    | succ k ih => rw [hP_frozen k TrapAct.exile, ih]
  have hVzero : ∀ k, V k StageStarveObs.root = 0 ∧ V k StageStarveObs.done = 0 := by
    intro k
    induction k with
    | zero => exact ⟨hV0 StageStarveObs.root, hV0 StageStarveObs.done⟩
    | succ k ih =>
      have h := hV_frozen k (hPzero k)
      refine ⟨?_, h.2⟩
      rw [h.1, ih.2]; ring
  have hopt_root : (singleStageStarveGame d j_star Δ γ hγ).optimalValue hγ1 StageStarveObs.root = Δ := by
    rw [singleStageStarveGame_optimalValue_eq d j_star hΔ.le hγ hγ1]; rfl
  refine ⟨hPzero, fun k => (hVzero k).1, fun k => ?_⟩
  rw [hopt_root, (hVzero k).1]
  ring

end Minions.SpellConvergence
