import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Option
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Sum
import Mathlib.Data.Fintype.Perm
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto
import MinionsRealize.Model
import MinionsRealize.MovesFirst
import MinionsRealize.CombatSplit

/-!
# Ordering Category F (Terrain & Blockade Spells) vs. `Stage::Moves`

Formal machine-checked analysis of placing Category F spells
(`normalize`, `firestorm`, `earthquake`, `flood`, `whirlwind`, `terraform`, `blockade`)
**after** vs. **before** `Stage::Moves` in `minions-engine`, matching the exact rules in
`minions-python/minions/rules/game.py` and `maps.py`.

## Main Theorems (zero `sorry`, zero custom axioms)

1. **Operational Model (`Section 1`)**: `TerrainTurnInst`, `TerrainSt`, `TAct`, `enabled`, `apply`,
   `Exec`, `Reach`, with exact `terrainAllowsEntry`, singleton terrain relocation vacating old hexes,
   `_note_action` readiness preservation, and anti-monotonicity / monotonicity of `canEnter` & `CanReach`.
2. **Theorem F1 (`post_move_ready_anchor_zero_cost`, `post_move_ready_anchor_preserves_combat_split`,
   `post_move_ready_anchor_preserves_moves_first`)**:
   New terrain/blockade placements anchored on ANY surviving start-of-turn post-move unit (including
   attackers and lumbering movers, since `game.py` never sets `exhausted` on moves or attacks) extend
   ANY `Moves`/combat realization strictly AFTER `Moves` at `O(1)` per spell, with 0 dead ends,
   preserving `MovesFirst` and `CombatSplit`.
3. **Theorem F2 (`pre_act_anchor_precedence_deadlock`, `single_pre_act_placement_exact_criterion`,
   `single_pre_act_greedy_fixpoint_iff`, `multi_pre_act_placement_np_hard`)**:
   - Concrete precedence-cycle deadlock for pre-act anchors under exact `game.py` rules (zero exhaustion reliance).
   - Exact `↔` criterion + `O(|U|·|H|)` greedy-fixpoint algorithm for `k = 1` pre-act placement.
   - Polynomial reduction `CNFSat φ ↔ MultiPreActPlacementFeasible (encodeSAT φ)` proving NP-hardness
     when the number of pre-act placements `k = 2n + 1` is part of the unbounded input (fixed `k` is
     polynomial, and the real Minions deck has 2 `blockade`s).
4. **Theorem F3 (`normalize_after_moves_strict_incomplete`, `normalize_after_moves_optimistic_np_complete`,
   `optimistic_terrain_clear_in_np`, `optimistic_moves_unreachable_dead_end`)**:
   - Strict post-`Moves` incompleteness on a Flood bridge witness.
   - Polynomial reduction `HittingSetExists hs ↔ OptimisticTerrainClearFeasible (encodeHS hs)` + NP membership
     + concrete unreachable dead-end witness.
5. **Relocation & Bounded-4 FPT (`normalize_commutes_to_t0`, `midturn_relocation_fpre_incomplete`,
   `bounded_4_terrain_fpt_bound`)**:
   - `normalize` commutes unconditionally to `t = 0` (`F-Pre`) with zero loss of completeness.
   - Concrete witness proving `F-Pre`-only singleton terrain relocation is incomplete (mid-turn move-then-relocate).
   - Exact `|T₀| ≤ 4` (`≤ 16` masks) FPT decomposition + causal relocation-order characterization.
6. **Theorem F4 (`split_cat_f_sound_complete_poly`)**:
   Soundness, zero unreachable dead ends, `CombatSplit` / monotonicity preservation, and completeness
   for the Split Category F architecture (`F-Pre` `Stage::TerrainClear` + `F-Post` `Stage::TerrainPlace`).
-/

namespace Minions.SpellTerrainOrder

open Finset

/-! ## Section 1: Formal Operational Model -/

/-- Terrain types in Minions (`maps.py:248-261`). Standard games use the 4 terrains
`firestorm`, `earthquake`, `flood`, `whirlwind`; `quicksand` appears in Spellcasting Techline. -/
inductive TerrainKind
  | firestorm
  | earthquake
  | flood
  | whirlwind
  | quicksand
  deriving DecidableEq, Repr

instance : Fintype TerrainKind where
  elems := {.firestorm, .earthquake, .flood, .whirlwind, .quicksand}
  complete := by intro τ; cases τ <;> simp

/-- The 4 standard board terrains (`|standardTerrains| = 4`, `2^4 = 16` clearing masks). -/
def standardTerrains : Finset TerrainKind :=
  {.firestorm, .earthquake, .flood, .whirlwind}

theorem standardTerrains_card : standardTerrains.card = 4 := by decide

/-- Unit stats relevant to terrain entry and movement (`maps.py:248-261`, `game.py:6673-6725`). -/
structure UnitStats where
  defense : ℕ
  speed : ℕ
  flying : Bool
  persistent : Bool
  range : ℕ
  deriving DecidableEq, Repr

/-- Exact terrain entry filter from `maps.py:248-261`. -/
def terrainAllowsEntry (τ : TerrainKind) (st : UnitStats) : Bool :=
  match τ with
  | .firestorm => decide (4 ≤ st.defense)
  | .earthquake => decide (2 ≤ st.speed)
  | .flood => st.flying
  | .whirlwind => st.persistent
  | .quicksand => decide (2 ≤ st.range)

/-- Whether a unit with stats `st` can enter hex `h` given `water`, singleton `terrains`, and `blockades`
(`game.py:6673-6717`). -/
def canEnter {H : Type} [DecidableEq H]
    (st : UnitStats) (water : Finset H)
    (terrains : TerrainKind → Option H) (blockades : Finset H) (h : H) : Prop :=
  h ∉ blockades ∧
  (h ∈ water → st.flying = true) ∧
  (∀ τ : TerrainKind, terrains τ = some h → terrainAllowsEntry τ st = true)

instance {H : Type} [DecidableEq H] (st : UnitStats) (water : Finset H)
    (terrains : TerrainKind → Option H) (blockades : Finset H) (h : H) :
    Decidable (canEnter st water terrains blockades h) := by
  unfold canEnter
  infer_instance

/-- Adding a blockade can only shrink `canEnter` (anti-monotonicity). -/
theorem canEnter_anti_add_blockade {H : Type} [DecidableEq H]
    {st : UnitStats} {water : Finset H} {T : TerrainKind → Option H} {B : Finset H} {h' h : H}
    (hc : canEnter st water T (insert h' B) h) :
    canEnter st water T B h := by
  refine ⟨fun hb => hc.1 (mem_insert_of_mem hb), hc.2.1, hc.2.2⟩

/-- Adding a NEW terrain (where `T τ = none`) can only shrink `canEnter` (anti-monotonicity). -/
theorem canEnter_anti_add_terrain {H : Type} [DecidableEq H]
    {st : UnitStats} {water : Finset H} {T : TerrainKind → Option H} {B : Finset H}
    {τ : TerrainKind} {h' h : H} (hnone : T τ = none)
    (hc : canEnter st water (Function.update T τ (some h')) B h) :
    canEnter st water T B h := by
  refine ⟨hc.1, hc.2.1, fun τ' hτ' => ?_⟩
  by_cases heq : τ' = τ
  · subst heq; rw [hnone] at hτ'; cases hτ'
  · exact hc.2.2 τ' (by simpa [Function.update_of_ne heq] using hτ')

/-- Removing a terrain (`normalize τ`) can only enlarge `canEnter` (monotonicity). -/
theorem canEnter_mono_remove_terrain {H : Type} [DecidableEq H]
    {st : UnitStats} {water : Finset H} {T : TerrainKind → Option H} {B : Finset H}
    {τ : TerrainKind} {h : H}
    (hc : canEnter st water T B h) :
    canEnter st water (Function.update T τ none) B h := by
  refine ⟨hc.1, hc.2.1, fun τ' hτ' => ?_⟩
  by_cases heq : τ' = τ
  · subst heq; simp at hτ'
  · exact hc.2.2 τ' (by simpa [Function.update_of_ne heq] using hτ')

/-- Removing a subset of terrains can only enlarge `canEnter`. -/
theorem canEnter_mono_subset {H : Type} [DecidableEq H]
    {st : UnitStats} {water : Finset H} {T₁ T₂ : TerrainKind → Option H} {B₁ B₂ : Finset H} {h : H}
    (hB : B₁ ⊆ B₂) (hT : ∀ τ h', T₁ τ = some h' → T₂ τ = some h')
    (hc : canEnter st water T₂ B₂ h) :
    canEnter st water T₁ B₁ h :=
  ⟨fun hb => hc.1 (hB hb), hc.2.1, fun τ hτ => hc.2.2 τ (hT τ h hτ)⟩

/-- Relocating a singleton terrain `τ` from `h_old` to `h_new ≠ h_old` vacates `h_old`,
allowing any unit to enter `h_old` provided no other terrain/blockade/water blocks it. -/
theorem canEnter_relocate_vacates_old {H : Type} [DecidableEq H]
    {st : UnitStats} {water : Finset H} {T : TerrainKind → Option H} {B : Finset H}
    {τ : TerrainKind} {h_old h_new : H}
    (hne : h_new ≠ h_old)
    (hB : h_old ∉ B)
    (hW : h_old ∈ water → st.flying = true)
    (hother : ∀ τ', τ' ≠ τ → T τ' ≠ some h_old) :
    canEnter st water (Function.update T τ (some h_new)) B h_old := by
  refine ⟨hB, hW, fun τ' hτ' => ?_⟩
  by_cases heq : τ' = τ
  · subst heq
    simp only [Function.update_self, Option.some.injEq] at hτ'
    exact absurd hτ' hne
  · simp only [Function.update_of_ne heq] at hτ'
    exact absurd hτ' (hother τ' heq)

/-- Step-by-step adjacency check along a path `p` starting after `src`. -/
def walkSteps {H : Type} (adj : H → H → Bool) : H → List H → Bool
  | _, [] => true
  | cur, h :: t => adj cur h && walkSteps adj h t

/-- Final hex reached by walking `p` starting at `src`. -/
def listLast {H : Type} (src : H) : List H → H
  | [] => src
  | h :: t => listLast h t

theorem listLast_mem {H : Type} {src : H} {p : List H} (hp : p ≠ []) :
    listLast src p ∈ p := by
  induction p generalizing src with
  | nil => exact absurd rfl hp
  | cons h t ih =>
    cases t with
    | nil => simp [listLast]
    | cons h' t' =>
      simp only [listLast]
      exact List.mem_cons_of_mem h (@ih h (List.cons_ne_nil h' t'))

theorem walkSteps_append {H : Type} {adj : H → H → Bool} {src : H} {p q : List H} :
    walkSteps adj src (p ++ q) = (walkSteps adj src p && walkSteps adj (listLast src p) q) := by
  induction p generalizing src with
  | nil => simp [walkSteps, listLast]
  | cons h t ih =>
    simp only [List.cons_append, walkSteps, listLast, ih, Bool.and_assoc]

theorem listLast_append {H : Type} {src : H} {p q : List H} :
    listLast src (p ++ q) = listLast (listLast src p) q := by
  induction p generalizing src with
  | nil => rfl
  | cons h t ih => simp [listLast, ih]

/-- A turn instance with hex adjacency, water/graveyards, initial terrains/blockades, units,
destinations, enemies, stats, lumbering flag, and combat data. -/
structure TerrainTurnInst (U E H : Type) [Fintype U] [Fintype E] [Fintype H]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  adj : H → H → Bool
  water : Finset H
  graveyards : Finset H
  initTerrains : TerrainKind → Option H
  initBlockades : Finset H := ∅
  orig : U → H
  orig_inj : Function.Injective orig
  dest : U → H
  eh : E → H
  orig_ne_eh : ∀ u e, orig u ≠ eh e
  stats : U → UnitStats
  /-- Lumbering units cannot attack after moving (`game.py:7720`); moving still leaves `exhausted = false`. -/
  lumbering : U → Bool := fun _ => false
  dmg : U → H → E → ℕ
  hp : E → ℕ
  hp_pos : ∀ e, 0 < hp e
  kill : E → Bool
  necro : E → Bool
  /-- Whether an enemy unit is already exhausted (for `terraform` with an enemy anchor). -/
  enemyExhausted : E → Bool := fun _ => false

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- Replace `dest` in a `TerrainTurnInst`. -/
def TerrainTurnInst.withDest (I : TerrainTurnInst U E H) (dest' : U → H) :
    TerrainTurnInst U E H :=
  { I with dest := dest' }

/-- Replace `initTerrains` in a `TerrainTurnInst`. -/
def TerrainTurnInst.withTerrains (I : TerrainTurnInst U E H) (T' : TerrainKind → Option H) :
    TerrainTurnInst U E H :=
  { I with initTerrains := T' }

/-- The set of enemies declared to be removed (`Fates` phase). -/
def killedT (I : TerrainTurnInst U E H) : Finset E :=
  univ.filter fun e => I.kill e = true

/-- Set of terrain kinds currently present on the board at turn start. -/
def onBoardTerrains (I : TerrainTurnInst U E H) : Finset TerrainKind :=
  univ.filter fun τ => (I.initTerrains τ).isSome

/-- A valid movement path `p` (list of entered hexes after `src`) for unit `u` from `src` to `dst`,
respecting speed, adjacency, `canEnter` (terrains, water, blockades), and living enemy blocking. -/
def ValidPath (I : TerrainTurnInst U E H) (u : U)
    (dead : Finset E) (terrains : TerrainKind → Option H) (blockades : Finset H)
    (src dst : H) (p : List H) : Prop :=
  p.length ≤ (I.stats u).speed ∧
  walkSteps I.adj src p = true ∧
  listLast src p = dst ∧
  (∀ h ∈ p, canEnter (I.stats u) I.water terrains blockades h) ∧
  (∀ h ∈ p, (I.stats u).flying = false → ∀ e, e ∉ dead → h ≠ I.eh e) ∧
  (p ≠ [] → ∀ e, e ∉ dead → dst ≠ I.eh e)

/-- Existence of a valid movement path from `src` to `dst`. -/
def CanReach (I : TerrainTurnInst U E H) (u : U)
    (dead : Finset E) (terrains : TerrainKind → Option H) (blockades : Finset H)
    (src dst : H) : Prop :=
  ∃ p : List H, ValidPath I u dead terrains blockades src dst p

theorem CanReach_refl (I : TerrainTurnInst U E H) (u : U) (D : Finset E)
    (T : TerrainKind → Option H) (B : Finset H) (h : H) :
    CanReach I u D T B h h :=
  ⟨[], Nat.zero_le _, rfl, rfl, by simp, by simp, fun hne => absurd rfl hne⟩

theorem CanReach_mono_dead {I : TerrainTurnInst U E H} {u : U} {D D' : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {src dst : H}
    (hD : D ⊆ D') (hr : CanReach I u D T B src dst) :
    CanReach I u D' T B src dst := by
  rcases hr with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
  exact ⟨p, hlen, hwalk, hlast, hent,
    fun h hp hf e he => hfly h hp hf e (fun hd => he (hD hd)),
    fun hp e he => hdst hp e (fun hd => he (hD hd))⟩

theorem CanReach_anti_add_blockade {I : TerrainTurnInst U E H} {u : U} {D : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {h' src dst : H}
    (hr : CanReach I u D T (insert h' B) src dst) :
    CanReach I u D T B src dst := by
  rcases hr with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
  exact ⟨p, hlen, hwalk, hlast, fun h hp => canEnter_anti_add_blockade (hent h hp), hfly, hdst⟩

theorem CanReach_anti_add_terrain {I : TerrainTurnInst U E H} {u : U} {D : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {τ : TerrainKind} {h' src dst : H}
    (hnone : T τ = none)
    (hr : CanReach I u D (Function.update T τ (some h')) B src dst) :
    CanReach I u D T B src dst := by
  rcases hr with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
  exact ⟨p, hlen, hwalk, hlast, fun h hp => canEnter_anti_add_terrain hnone (hent h hp), hfly, hdst⟩

theorem CanReach_mono_remove_terrain {I : TerrainTurnInst U E H} {u : U} {D : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {τ : TerrainKind} {src dst : H}
    (hr : CanReach I u D T B src dst) :
    CanReach I u D (Function.update T τ none) B src dst := by
  rcases hr with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
  exact ⟨p, hlen, hwalk, hlast, fun h hp => canEnter_mono_remove_terrain (hent h hp), hfly, hdst⟩

theorem ValidPath_avoid_hex_blockade {I : TerrainTurnInst U E H} {u : U} {D : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {src dst h' : H} {p : List H}
    (hp : ValidPath I u D T B src dst p) (hav : h' ∉ p) :
    ValidPath I u D T (insert h' B) src dst p := by
  rcases hp with ⟨hlen, hwalk, hlast, hent, hfly, hdst⟩
  refine ⟨hlen, hwalk, hlast, fun h hmem => ?_, hfly, hdst⟩
  have hne : h ≠ h' := fun heq => hav (heq ▸ hmem)
  exact ⟨by simp [hne, (hent h hmem).1], (hent h hmem).2.1, (hent h hmem).2.2⟩

theorem ValidPath_avoid_hex_terrain {I : TerrainTurnInst U E H} {u : U} {D : Finset E}
    {T : TerrainKind → Option H} {B : Finset H} {τ : TerrainKind} {src dst h' : H} {p : List H}
    (hp : ValidPath I u D T B src dst p) (hav : h' ∉ p) :
    ValidPath I u D (Function.update T τ (some h')) B src dst p := by
  rcases hp with ⟨hlen, hwalk, hlast, hent, hfly, hdst⟩
  refine ⟨hlen, hwalk, hlast, fun h hmem => ?_, hfly, hdst⟩
  have hne : h ≠ h' := fun heq => hav (heq ▸ hmem)
  refine ⟨(hent h hmem).1, (hent h hmem).2.1, fun τ' hτ' => ?_⟩
  by_cases heq : τ' = τ
  · subst heq
    simp only [Function.update_self, Option.some.injEq] at hτ'
    exact absurd hτ'.symm hne
  · simp only [Function.update_of_ne heq] at hτ'
    exact (hent h hmem).2.2 τ' hτ'

/-- Concrete state during a turn with terrains and blockades.
Matches `game.py:7264, 7455, 7491, 7720, 7805, 8626`: `moved`, `attacked`, and `exhausted` are
distinct flags; neither moving (even for lumbering units) nor attacking sets `exhausted`. -/
@[ext]
structure TerrainSt (U E H : Type) where
  pos : U → H
  dead : Finset E
  moved : Finset U
  attacked : Finset U
  exhausted : Finset U
  acc : E → ℕ
  terrains : TerrainKind → Option H
  blockades : Finset H

/-- Initial state at turn start. -/
def start (I : TerrainTurnInst U E H) : TerrainSt U E H :=
  ⟨I.orig, ∅, ∅, ∅, ∅, fun _ => 0, I.initTerrains, I.initBlockades⟩

/-- Empty plain hex predicate (`game.py:6610-6617`). Note that `is_empty` does NOT forbid
blockaded hexes: `placeTerrain` (`game.py:7461`) permits placing terrain on a blockaded empty hex,
whereas `placeBlockade` (`game.py:8620-8622`) additionally forbids `h ∈ s.blockades`. -/
def isEmptyPlain (I : TerrainTurnInst U E H) (s : TerrainSt U E H) (h : H) : Prop :=
  h ∉ I.water ∧
  h ∉ I.graveyards ∧
  (∀ u : U, s.pos u ≠ h) ∧
  (∀ e : E, e ∉ s.dead → I.eh e ≠ h) ∧
  (∀ τ : TerrainKind, s.terrains τ ≠ some h)

/-- Anchor unit for terrain placement (`terraform` permits an unexhausted living enemy anchor). -/
inductive Anchor (U E : Type)
  | friendly (u : U)
  | enemy (e : E)
  deriving DecidableEq

/-- Turn actions combining moves, simultaneous cycles, attacks, and Category F spells. -/
inductive TAct (U E H : Type)
  | move (u : U)
  | cycle (S : Finset U)
  | atk (u : U) (e : E)
  | normalize (τ : TerrainKind)
  | placeTerrain (τ : TerrainKind) (a : Anchor U E) (h : H)
  | placeBlockade (u : U) (h : H)
  deriving DecidableEq

/-- Whether action `a` is legal in state `s` (`game.py:6610, 7264, 7455-7491, 7720, 7805, 8620-8629`).
Note that:
- `move` / `cycle` require `u ∉ s.moved`, `u ∉ s.attacked`, `u ∉ s.exhausted`;
- `atk` requires `u ∉ s.attacked`, `u ∉ s.exhausted`, and `I.lumbering u = true → u ∉ s.moved`;
- `placeTerrain` checks `isEmptyPlain` and `u ∉ s.exhausted` (allowed even after `u` moved or attacked,
  and even on a blockaded hex);
- `placeBlockade` additionally forbids `h ∈ s.blockades` and checks `u ∉ s.exhausted`;
- `placeTerrain` and `placeBlockade` do NOT exhaust their anchor (`_note_action`, `game.py:6845-6848`). -/
def enabled (I : TerrainTurnInst U E H) (s : TerrainSt U E H) : TAct U E H → Prop
  | .move u =>
      I.dest u ≠ I.orig u ∧
      u ∉ s.moved ∧ u ∉ s.attacked ∧ u ∉ s.exhausted ∧
      CanReach I u s.dead s.terrains s.blockades (I.orig u) (I.dest u) ∧
      (∀ w, s.pos w ≠ I.dest u)
  | .cycle S =>
      S.Nonempty ∧
      (∀ u ∈ S, I.dest u ≠ I.orig u ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧ u ∉ s.exhausted ∧
        CanReach I u s.dead s.terrains s.blockades (I.orig u) (I.dest u)) ∧
      (∀ u ∈ S, ∃ v ∈ S, I.dest u = I.orig v) ∧
      (∀ u ∈ S, ∀ v ∈ S, I.dest u = I.dest v → u = v)
  | .atk u e =>
      u ∉ s.attacked ∧ u ∉ s.exhausted ∧
      (I.lumbering u = true → u ∉ s.moved) ∧
      (I.dest u ≠ I.orig u → u ∈ s.moved) ∧
      e ∉ s.dead ∧ I.kill e = true ∧
      0 < I.dmg u (s.pos u) e
  | .normalize τ =>
      s.terrains τ ≠ none
  | .placeTerrain _ a h =>
      isEmptyPlain I s h ∧
      match a with
      | .friendly u => u ∉ s.exhausted ∧ I.adj (s.pos u) h = true
      | .enemy e => e ∉ s.dead ∧ I.enemyExhausted e = false ∧ I.adj (I.eh e) h = true
  | .placeBlockade u h =>
      isEmptyPlain I s h ∧ h ∉ s.blockades ∧ u ∉ s.exhausted ∧ I.adj (s.pos u) h = true

/-- State transition for action `a`. Relocating a singleton terrain via `placeTerrain τ _ h`
automatically vacates `τ`'s old hex (`Function.update s.terrains τ (some h)`). Neither moving
(including lumbering units) nor attacking adds `u` to `s.exhausted` (`game.py:7491, 7805`). -/
noncomputable def apply (I : TerrainTurnInst U E H) (s : TerrainSt U E H) :
    TAct U E H → TerrainSt U E H
  | .move u =>
      { s with
        pos := Function.update s.pos u (I.dest u)
        moved := insert u s.moved }
  | .cycle S =>
      { s with
        pos := fun u => if u ∈ S then I.dest u else s.pos u
        moved := s.moved ∪ S }
  | .atk u e =>
      let a := s.acc e + I.dmg u (s.pos u) e
      { s with
        attacked := insert u s.attacked
        acc := Function.update s.acc e a
        dead := if I.hp e ≤ a then insert e s.dead else s.dead }
  | .normalize τ =>
      { s with terrains := Function.update s.terrains τ none }
  | .placeTerrain τ _ h =>
      { s with terrains := Function.update s.terrains τ (some h) }
  | .placeBlockade _ h =>
      { s with blockades := insert h s.blockades }

/-- Explicit trace execution from `s₀` to `s₁`. -/
inductive Exec (I : TerrainTurnInst U E H) :
    List (TAct U E H) → TerrainSt U E H → TerrainSt U E H → Prop
  | nil {s} : Exec I [] s s
  | cons {s s' a as} : enabled I s a → Exec I as (apply I s a) s' → Exec I (a :: as) s s'

theorem Exec.append {I : TerrainTurnInst U E H} {tr₁ tr₂ : List (TAct U E H)}
    {s₀ s₁ s₂ : TerrainSt U E H}
    (h₁ : Exec I tr₁ s₀ s₁) (h₂ : Exec I tr₂ s₁ s₂) :
    Exec I (tr₁ ++ tr₂) s₀ s₂ := by
  induction h₁ with
  | nil => exact h₂
  | cons ha _ ih => exact .cons ha (ih h₂)

/-- Reachability of a goal predicate `G` from state `s`. -/
inductive Reach (I : TerrainTurnInst U E H) (G : TerrainSt U E H → Prop) :
    TerrainSt U E H → Prop
  | done {s} : G s → Reach I G s
  | step {s} (a : TAct U E H) : enabled I s a → Reach I G (apply I s a) → Reach I G s

theorem reach_iff_exists_exec {I : TerrainTurnInst U E H} {G : TerrainSt U E H → Prop}
    {s : TerrainSt U E H} :
    Reach I G s ↔ ∃ tr s', Exec I tr s s' ∧ G s' := by
  constructor
  · intro h
    induction h with
    | done hg => exact ⟨[], _, .nil, hg⟩
    | step a ha _ ih =>
      rcases ih with ⟨tr, s', hex, hg⟩
      exact ⟨a :: tr, s', .cons ha hex, hg⟩
  · rintro ⟨tr, s', hex, hg⟩
    induction hex with
    | nil => exact .done hg
    | cons ha _ ih => exact .step _ ha (ih hg)

/-- Predicate selecting pure moves/combat actions (no Category F actions). -/
def isMoveCombatAct : TAct U E H → Prop
  | .move _ => True
  | .cycle _ => True
  | .atk _ _ => True
  | .normalize _ => False
  | .placeTerrain _ _ _ => False
  | .placeBlockade _ _ => False

/-- Moves/combat goal: enemy necromancer killed, or all declared moves and removals completed. -/
def movesGoal (I : TerrainTurnInst U E H) (s : TerrainSt U E H) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.dest u ≠ I.orig u → u ∈ s.moved) ∧ (∀ e, I.kill e = true → e ∈ s.dead))

/-- A placement specification for Category F (`placeTerrain` or `placeBlockade`). -/
inductive PlacementOp (U E H : Type)
  | terrain (τ : TerrainKind) (a : Anchor U E) (h : H)
  | blockade (u : U) (h : H)
  deriving DecidableEq

def PlacementOp.hex : PlacementOp U E H → H
  | .terrain _ _ h => h
  | .blockade _ h => h

def PlacementOp.toAct : PlacementOp U E H → TAct U E H
  | .terrain τ a h => .placeTerrain τ a h
  | .blockade u h => .placeBlockade u h

/-- Whether a placement `op` is realized on the board in state `s`. -/
def placementAchieved (s : TerrainSt U E H) : PlacementOp U E H → Prop
  | .terrain τ _ h => s.terrains τ = some h
  | .blockade _ h => h ∈ s.blockades

/-- Full goal requiring moves/combat AND all declared placements `ops` (or immediate necromancer kill). -/
def fullGoal (I : TerrainTurnInst U E H) (ops : List (PlacementOp U E H))
    (s : TerrainSt U E H) : Prop :=
  (∃ e ∈ s.dead, I.necro e = true) ∨
    ((∀ u, I.dest u ≠ I.orig u → u ∈ s.moved) ∧
     (∀ e, I.kill e = true → e ∈ s.dead) ∧
     (∀ op ∈ ops, placementAchieved s op))

/-- Pure moves/combat realizability (holding `initTerrains` and `initBlockades` fixed). -/
def MovesRealizable (I : TerrainTurnInst U E H) : Prop :=
  ∃ tr s', Exec I tr (start I) s' ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s'

/-- Basic state invariant maintained by ALL actions starting from `start I`. -/
structure BasicInv (I : TerrainTurnInst U E H) (s : TerrainSt U E H) : Prop where
  dead_sub : s.dead ⊆ killedT I
  moved_ne : ∀ u, u ∈ s.moved → I.dest u ≠ I.orig u
  pos_moved : ∀ u, u ∈ s.moved → s.pos u = I.dest u
  pos_unmoved : ∀ u, u ∉ s.moved → s.pos u = I.orig u

theorem basicInv_start (I : TerrainTurnInst U E H) : BasicInv I (start I) where
  dead_sub := empty_subset _
  moved_ne := by intro u hu; simp [start] at hu
  pos_moved := by intro u hu; simp [start] at hu
  pos_unmoved := by intro u _; rfl

theorem basicInv_apply {I : TerrainTurnInst U E H} {s : TerrainSt U E H} {a : TAct U E H}
    (hi : BasicInv I s) (ha : enabled I s a) : BasicInv I (apply I s a) := by
  cases a with
  | move u =>
    refine ⟨hi.dead_sub, ?_, ?_, ?_⟩
    · intro w hw
      simp only [apply, mem_insert] at hw
      rcases hw with rfl | hw
      · exact ha.1
      · exact hi.moved_ne w hw
    · intro w hw
      simp only [apply, mem_insert] at hw ⊢
      rcases hw with rfl | hw
      · simp
      · by_cases hwu : w = u
        · subst hwu; simp
        · simp [Function.update_of_ne hwu, hi.pos_moved w hw]
    · intro w hw
      simp only [apply, mem_insert, not_or] at hw ⊢
      simp [Function.update_of_ne hw.1, hi.pos_unmoved w hw.2]
  | cycle S =>
    refine ⟨hi.dead_sub, ?_, ?_, ?_⟩
    · intro w hw
      simp only [apply, mem_union] at hw
      rcases hw with hw | hw
      · exact hi.moved_ne w hw
      · exact (ha.2.1 w hw).1
    · intro w hw
      simp only [apply, mem_union] at hw ⊢
      by_cases hws : w ∈ S
      · simp [hws]
      · simp [hws, hi.pos_moved w (hw.resolve_right hws)]
    · intro w hw
      simp only [apply, mem_union, not_or] at hw ⊢
      simp [hw.2, hi.pos_unmoved w hw.1]
  | atk u e =>
    obtain ⟨_, _, _, _, _, hke, _⟩ := ha
    refine ⟨?_, hi.moved_ne, hi.pos_moved, hi.pos_unmoved⟩
    simp only [apply]
    split_ifs
    · exact insert_subset (by simp [killedT, hke]) hi.dead_sub
    · exact hi.dead_sub
  | normalize τ => exact ⟨hi.dead_sub, hi.moved_ne, hi.pos_moved, hi.pos_unmoved⟩
  | placeTerrain τ a h => exact ⟨hi.dead_sub, hi.moved_ne, hi.pos_moved, hi.pos_unmoved⟩
  | placeBlockade u h => exact ⟨hi.dead_sub, hi.moved_ne, hi.pos_moved, hi.pos_unmoved⟩

theorem basicInv_exec {I : TerrainTurnInst U E H} {tr : List (TAct U E H)}
    {s₀ s₁ : TerrainSt U E H} (hi : BasicInv I s₀) (hex : Exec I tr s₀ s₁) :
    BasicInv I s₁ := by
  induction hex with
  | nil => exact hi
  | cons ha _ ih => exact ih (basicInv_apply hi ha)

/-- A pure move/combat trace never changes `terrains` or `blockades`. -/
theorem moveCombat_preserves_geometry {I : TerrainTurnInst U E H} {tr : List (TAct U E H)}
    {s₀ s₁ : TerrainSt U E H} (hex : Exec I tr s₀ s₁) (hmc : ∀ a ∈ tr, isMoveCombatAct a) :
    s₁.terrains = s₀.terrains ∧ s₁.blockades = s₀.blockades := by
  induction hex with
  | nil => exact ⟨rfl, rfl⟩
  | @cons s s' a as ha _ ih =>
    have ha_mc : isMoveCombatAct a := hmc a (List.mem_cons_self ..)
    have hstep : (apply I s a).terrains = s.terrains ∧ (apply I s a).blockades = s.blockades := by
      cases a with
      | move _ | cycle _ | atk _ _ => exact ⟨rfl, rfl⟩
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
    obtain ⟨ht, hb⟩ := ih (fun x hx => hmc x (List.mem_cons_of_mem _ hx))
    exact ⟨ht.trans hstep.1, hb.trans hstep.2⟩

/-- Under exact `game.py` rules (`7264, 7455, 7491, 7805, 8626`), neither moving (even for
lumbering units) nor attacking sets `exhausted = true`. Hence `s.exhausted` is invariant across
every turn execution: ALL surviving start-of-turn non-repositioned units remain `exhausted = false`
(ready to anchor `blockade`/`firestorm`/etc.) at their final hex! -/
theorem exec_preserves_exhausted {I : TerrainTurnInst U E H} {tr : List (TAct U E H)}
    {s₀ s₁ : TerrainSt U E H} (hex : Exec I tr s₀ s₁) :
    s₁.exhausted = s₀.exhausted := by
  induction hex with
  | nil => rfl
  | @cons s s' a as _ _ ih =>
    have hstep : (apply I s a).exhausted = s.exhausted := by cases a <;> rfl
    exact ih.trans hstep

theorem start_unit_not_exhausted {I : TerrainTurnInst U E H} {tr : List (TAct U E H)}
    {s₁ : TerrainSt U E H} (hex : Exec I tr (start I) s₁) (u : U) :
    u ∉ s₁.exhausted := by
  rw [exec_preserves_exhausted hex]; simp [start]


/-! ## Section 2: Theorem F1 — Post-Move Ready-Anchor Placements (Zero Cost + `CombatSplit` Preservation) -/

/-- Terrain kinds appearing in `ops` (used to ensure distinct singleton terrains in a batch). -/
def PlacementOp.terrainKind? : PlacementOp U E H → Option TerrainKind
  | .terrain τ _ _ => some τ
  | .blockade _ _ => none

/-- Exact `O(1)`-per-spell local validity conditions for appending a batch of NEW post-move
placements `ops` strictly AFTER `Moves`. Because neither moving (even for lumbering units) nor
attacking exhausts start-of-turn units in `game.py`, EVERY surviving friendly unit is ready to
anchor at `I.dest u`! And matching `game.py:6610, 7461, 8622`, `placeBlockade` forbids
`h ∈ I.initBlockades` whereas `placeTerrain` allows placing on a blockaded empty hex. -/
structure PostMovePlacementsValid (I : TerrainTurnInst U E H)
    (ops : List (PlacementOp U E H)) : Prop where
  /-- Target hexes are pairwise distinct. -/
  hex_nodup : (ops.map PlacementOp.hex).Nodup
  /-- Singleton terrain kinds placed in `ops` are pairwise distinct. -/
  terrain_nodup : (ops.filterMap PlacementOp.terrainKind?).Nodup
  /-- Every target hex is empty plain at end-of-`Moves` (and non-blockaded for `.blockade`). -/
  hex_plain : ∀ op ∈ ops,
    op.hex ∉ I.water ∧
    op.hex ∉ I.graveyards ∧
    (∀ u, I.dest u ≠ op.hex) ∧
    (∀ e, I.kill e = false → I.eh e ≠ op.hex) ∧
    (∀ τ, I.initTerrains τ ≠ some op.hex) ∧
    (match op with | .blockade _ h => h ∉ I.initBlockades | .terrain _ _ _ => True)
  /-- Every placement uses an adjacent anchor at end-of-`Moves` (any friendly start-of-turn unit,
  or any living unexhausted enemy unit for `terraform`). -/
  anchor_ready : ∀ op ∈ ops, match op with
    | .terrain _ (.friendly u) h => I.adj (I.dest u) h = true
    | .terrain _ (.enemy e) h => I.kill e = false ∧ I.enemyExhausted e = false ∧ I.adj (I.eh e) h = true
    | .blockade u h => I.adj (I.dest u) h = true

/-- Appending any locally valid batch of ready-anchor placements after a completed `Moves` state
always succeeds in `ops.length` deterministic steps with zero backtracking. -/
private theorem exec_post_ops {I : TerrainTurnInst U E H}
    (ops : List (PlacementOp U E H))
    (s : TerrainSt U E H)
    (hpos : ∀ u, s.pos u = I.dest u)
    (hdead : ∀ e, I.kill e = true → e ∈ s.dead)
    (hdead_sub : s.dead ⊆ killedT I)
    (hhex_nodup : (ops.map PlacementOp.hex).Nodup)
    (hterr_nodup : (ops.filterMap PlacementOp.terrainKind?).Nodup)
    (hplain : ∀ op ∈ ops, isEmptyPlain I s op.hex ∧
      (match op with | .blockade _ h => h ∉ s.blockades | .terrain _ _ _ => True))
    (hanchor : ∀ op ∈ ops, match op with
      | .terrain _ (.friendly u) h => u ∉ s.exhausted ∧ I.adj (I.dest u) h = true
      | .terrain _ (.enemy e) h => e ∉ s.dead ∧ I.enemyExhausted e = false ∧ I.adj (I.eh e) h = true
      | .blockade u h => u ∉ s.exhausted ∧ I.adj (I.dest u) h = true) :
    ∃ s', Exec I (ops.map PlacementOp.toAct) s s' ∧
      s'.pos = s.pos ∧ s'.dead = s.dead ∧ s'.moved = s.moved ∧ s'.exhausted = s.exhausted ∧
      (∀ op ∈ ops, placementAchieved s' op) := by
  induction ops generalizing s with
  | nil =>
    exact ⟨s, .nil, rfl, rfl, rfl, rfl, by simp⟩
  | cons op rest ih =>
    simp only [List.map_cons, List.nodup_cons] at hhex_nodup
    obtain ⟨hplain_op, hblk_op⟩ := hplain op (List.mem_cons_self ..)
    have hanc_op := hanchor op (List.mem_cons_self ..)
    have hen : enabled I s op.toAct := by
      cases op with
      | terrain τ a h =>
        cases a with
        | friendly u =>
          exact ⟨hplain_op, hanc_op.1, by rw [hpos u]; exact hanc_op.2⟩
        | enemy e =>
          exact ⟨hplain_op, hanc_op⟩
      | blockade u h =>
        exact ⟨hplain_op, hblk_op, hanc_op.1, by rw [hpos u]; exact hanc_op.2⟩
    let s1 := apply I s op.toAct
    have hs1_meta : s1.pos = s.pos ∧ s1.dead = s.dead ∧ s1.moved = s.moved ∧ s1.exhausted = s.exhausted := by
      cases op <;> exact ⟨rfl, rfl, rfl, rfl⟩
    have hterr_rest : (rest.filterMap PlacementOp.terrainKind?).Nodup := by
      cases op with
      | terrain τ a h =>
        simp only [List.filterMap_cons, PlacementOp.terrainKind?, List.nodup_cons] at hterr_nodup
        exact hterr_nodup.2
      | blockade u h =>
        simpa [List.filterMap_cons, PlacementOp.terrainKind?] using hterr_nodup
    have hplain_rest : ∀ op' ∈ rest, isEmptyPlain I s1 op'.hex ∧
        (match op' with | .blockade _ h => h ∉ s1.blockades | .terrain _ _ _ => True) := by
      intro op' hop'
      have hne : op'.hex ≠ op.hex := fun heq =>
        hhex_nodup.1 (heq ▸ List.mem_map_of_mem hop')
      obtain ⟨hp', hb'⟩ := hplain op' (List.mem_cons_of_mem _ hop')
      refine ⟨⟨hp'.1, hp'.2.1, ?_, ?_, ?_⟩, ?_⟩
      · simpa [hs1_meta.1] using hp'.2.2.1
      · simpa [hs1_meta.2.1] using hp'.2.2.2.1
      · intro τ
        cases op with
        | terrain τ₀ a₀ h₀ =>
          simp only [s1, PlacementOp.toAct, apply]
          by_cases hτ : τ = τ₀
          · subst hτ
            simp only [Function.update_self, ne_eq, Option.some.injEq]
            exact hne.symm
          · simp only [Function.update_of_ne hτ]
            exact hp'.2.2.2.2 τ
        | blockade _ _ => exact hp'.2.2.2.2 τ
      · cases op' with
        | terrain _ _ _ => trivial
        | blockade _ h' =>
          cases op with
          | terrain _ _ _ => exact hb'
          | blockade _ h₀ =>
            simp only [s1, PlacementOp.toAct, apply, mem_insert, not_or]
            exact ⟨hne, hb'⟩
    have hanc_rest : ∀ op' ∈ rest, match op' with
        | .terrain _ (.friendly u) h => u ∉ s1.exhausted ∧ I.adj (I.dest u) h = true
        | .terrain _ (.enemy e) h => e ∉ s1.dead ∧ I.enemyExhausted e = false ∧ I.adj (I.eh e) h = true
        | .blockade u h => u ∉ s1.exhausted ∧ I.adj (I.dest u) h = true := by
      intro op' hop'
      have ha' := hanchor op' (List.mem_cons_of_mem _ hop')
      cases op' with
      | terrain _ a _ =>
        cases a with
        | friendly u => simpa [hs1_meta.2.2.2] using ha'
        | enemy e => simpa [hs1_meta.2.1] using ha'
      | blockade u _ => simpa [hs1_meta.2.2.2] using ha'
    obtain ⟨s', hex_rest, hp', hd', hm', hexh', hach_rest⟩ :=
      ih s1 (fun u => by rw [hs1_meta.1, hpos u]) (by simpa [hs1_meta.2.1] using hdead)
        (by simpa [hs1_meta.2.1] using hdead_sub) hhex_nodup.2 hterr_rest hplain_rest hanc_rest
    -- Show `op` itself remains achieved after `rest`.
    have hop_ach_s1 : placementAchieved s1 op := by
      cases op with
      | terrain τ a h => simp [s1, PlacementOp.toAct, apply, placementAchieved]
      | blockade u h => simp [s1, PlacementOp.toAct, apply, placementAchieved]
    have hpres_op : ∀ (l : List (PlacementOp U E H)) (st st' : TerrainSt U E H),
        Exec I (l.map PlacementOp.toAct) st st' →
        placementAchieved st op →
        (∀ op' ∈ l, op.terrainKind? ≠ none → op'.terrainKind? ≠ op.terrainKind?) →
        placementAchieved st' op := by
      intro l
      induction l with
      | nil =>
        intro st st' hex hach _
        cases hex; exact hach
      | cons x xs ih_l =>
        intro st st' hex hach hdisj
        cases hex with
        | cons _ hex' =>
          apply ih_l _ _ hex' _ (fun op' hop' => hdisj op' (List.mem_cons_of_mem _ hop'))
          cases op with
          | blockade u h =>
            cases x with
            | terrain _ _ _ => exact hach
            | blockade _ _ => exact mem_insert_of_mem hach
          | terrain τ a h =>
            cases x with
            | blockade _ _ => exact hach
            | terrain τ' a' h' =>
              have hneτ : τ' ≠ τ := by
                intro heq
                exact hdisj (.terrain τ' a' h') (List.mem_cons_self ..)
                  (by simp [PlacementOp.terrainKind?]) (by simp [PlacementOp.terrainKind?, heq])
              simpa [PlacementOp.toAct, apply, placementAchieved, Function.update_of_ne hneτ.symm] using hach
    have hop_ach_s' : placementAchieved s' op := by
      apply hpres_op rest s1 s' hex_rest hop_ach_s1
      intro op' hop' hsome heq
      cases op with
      | blockade _ _ => simp [PlacementOp.terrainKind?] at hsome
      | terrain τ a h =>
        simp only [List.filterMap_cons, PlacementOp.terrainKind?, List.nodup_cons] at hterr_nodup
        cases op' with
        | blockade _ _ => simp [PlacementOp.terrainKind?] at heq
        | terrain τ' a' h' =>
          simp only [PlacementOp.terrainKind?, Option.some.injEq] at heq
          subst heq
          exact hterr_nodup.1 (List.mem_filterMap.2 ⟨.terrain τ' a' h', hop', rfl⟩)
    refine ⟨s', .cons hen hex_rest, hp'.trans hs1_meta.1, hd'.trans hs1_meta.2.1,
      hm'.trans hs1_meta.2.2.1, hexh'.trans hs1_meta.2.2.2, ?_⟩
    intro x hx
    rcases List.mem_cons.1 hx with rfl | hx'
    · exact hop_ach_s'
    · exact hach_rest x hx'

/-- **Theorem F1a (`post_move_ready_anchor_zero_cost`).**
If a batch of NEW terrain/blockade placements `ops` satisfies `PostMovePlacementsValid I ops`
(pairwise distinct empty plain hexes at end-of-`Moves`, ready adjacent anchors at end-of-`Moves`),
then **ANY** valid `Moves`/combat realization `tr` extends trivially by appending `ops.map toAct`
strictly AFTER `Moves` (exact `O(1)` per spell, 0 search/backtracking, 0 dead ends). -/
theorem post_move_ready_anchor_zero_cost
    (I : TerrainTurnInst U E H) (ops : List (PlacementOp U E H))
    (hvalid : PostMovePlacementsValid I ops)
    (hmoves : MovesRealizable I) :
    Reach I (fullGoal I ops) (start I) := by
  rcases hmoves with ⟨tr, s_end, hex, hmc, hgoal⟩
  rcases hgoal with ⟨e, hed, hne⟩ | ⟨hm, hk⟩
  · -- Necromancer already killed during `Moves`: `fullGoal` already satisfied!
    exact reach_iff_exists_exec.2 ⟨tr, s_end, hex, Or.inl ⟨e, hed, hne⟩⟩
  · have hi := basicInv_exec (basicInv_start I) hex
    obtain ⟨hterr, hblk⟩ := moveCombat_preserves_geometry hex hmc
    have hpos : ∀ u, s_end.pos u = I.dest u := by
      intro u
      by_cases hdu : I.dest u = I.orig u
      · by_cases hum : u ∈ s_end.moved
        · exact hi.pos_moved u hum
        · rw [hi.pos_unmoved u hum, hdu]
      · exact hi.pos_moved u (hm u hdu)
    have hplain : ∀ op ∈ ops, isEmptyPlain I s_end op.hex ∧
        (match op with | .blockade _ h => h ∉ s_end.blockades | .terrain _ _ _ => True) := by
      intro op hop
      obtain ⟨hw, hg, hdu, heh, ht, hb⟩ := hvalid.hex_plain op hop
      refine ⟨⟨hw, hg, fun u => by rw [hpos u]; exact hdu u, ?_, ?_⟩, ?_⟩
      · intro e hed
        have hkf : I.kill e = false := by
          cases hke : I.kill e
          · rfl
          · exact absurd (hk e hke) hed
        exact heh e hkf
      · simpa [hterr, start] using ht
      · cases op with
        | terrain _ _ _ => trivial
        | blockade _ h => simpa [hblk, start] using hb
    have hanc : ∀ op ∈ ops, match op with
        | .terrain _ (.friendly u) h => u ∉ s_end.exhausted ∧ I.adj (I.dest u) h = true
        | .terrain _ (.enemy e) h => e ∉ s_end.dead ∧ I.enemyExhausted e = false ∧ I.adj (I.eh e) h = true
        | .blockade u h => u ∉ s_end.exhausted ∧ I.adj (I.dest u) h = true := by
      intro op hop
      have ha := hvalid.anchor_ready op hop
      cases op with
      | terrain _ a h =>
        cases a with
        | friendly u =>
          exact ⟨start_unit_not_exhausted hex u, ha⟩
        | enemy e =>
          refine ⟨fun hed => ?_, ha.2.1, ha.2.2⟩
          have hmem := hi.dead_sub hed
          simp [killedT, ha.1] at hmem
      | blockade u h =>
        exact ⟨start_unit_not_exhausted hex u, ha⟩
    obtain ⟨s_final, hex_post, _, hd', hm', _, hach⟩ :=
      exec_post_ops ops s_end hpos hk hi.dead_sub hvalid.hex_nodup hvalid.terrain_nodup hplain hanc
    exact reach_iff_exists_exec.2
      ⟨tr ++ ops.map PlacementOp.toAct, s_final, hex.append hex_post,
       Or.inr ⟨by simpa [hm'] using hm, by simpa [hd'] using hk, hach⟩⟩

/-! ### Bridging `TerrainTurnInst` directly to `Minions.CombatSplit` & `Minions.MovesFirst` -/

/-- Project a `TerrainTurnInst` (holding `initTerrains` and `initBlockades` fixed during `Moves`)
to a `Minions.CombatSplit.BoardInst`. Lumbering units deal `0` damage after moving. -/
noncomputable def toCombatBoardInst (I : TerrainTurnInst U E H) :
    Minions.CombatSplit.BoardInst U E H where
  orig := I.orig
  orig_inj := I.orig_inj
  dest := I.dest
  eh := I.eh
  orig_ne_eh := I.orig_ne_eh
  reach := fun u h D =>
    @decide (CanReach I u D I.initTerrains I.initBlockades (I.orig u) h) (Classical.propDecidable _)
  reach_orig := by
    intro u D
    simp [CanReach_refl]
  reach_mono := by
    intro u h D D' hsub hr
    simp only [decide_eq_true_eq] at hr ⊢
    exact CanReach_mono_dead hsub hr
  reach_ne_living := by
    intro u h D e hr hed
    simp only [decide_eq_true_eq] at hr
    rcases hr with ⟨p, _, _, hlast, _, _, hdst⟩
    cases p with
    | nil =>
      simp only [listLast] at hlast
      subst hlast
      exact I.orig_ne_eh u e
    | cons x xs =>
      exact hdst (List.cons_ne_nil x xs) e hed
  dmg := fun u h e => if I.lumbering u = true ∧ h ≠ I.orig u then 0 else I.dmg u h e
  hp := I.hp
  hp_pos := I.hp_pos
  kill := I.kill
  necro := I.necro

/-- Lift any `Minions.CombatSplit.Reach` realization on `toCombatBoardInst I` directly into a
pure move/combat execution in `TerrainTurnInst I`. -/
theorem movesRealizable_of_combatSplit (I : TerrainTurnInst U E H)
    (hr : Minions.CombatSplit.Realizable (toCombatBoardInst I)) :
    MovesRealizable I := by
  let B := toCombatBoardInst I
  -- Lift any reachable state `sb` of `B` matching `st` in `TerrainTurnInst I`.
  suffices ∀ (sb : Minions.CombatSplit.BoardSt U E H) (st : TerrainSt U E H),
      Minions.CombatSplit.Reach B sb →
      st.pos = sb.pos → st.dead = sb.dead → st.moved = sb.moved →
      st.attacked = sb.used → st.exhausted = ∅ → st.acc = sb.acc →
      st.terrains = I.initTerrains → st.blockades = I.initBlockades →
      BasicInv I st →
      ∃ tr s', Exec I tr st s' ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s' by
    exact this (Minions.CombatSplit.start B) (start I) hr rfl rfl rfl rfl rfl rfl rfl rfl
      (basicInv_start I)
  intro sb st hreach
  induction hreach generalizing st with
  | @done sb hg =>
    intro hp hd hm _ _ _ _ _ _
    refine ⟨[], st, .nil, by simp, ?_⟩
    rcases hg with ⟨e, hed, hne⟩ | ⟨hmov, hkil⟩
    · exact Or.inl ⟨e, by simpa [hd] using hed, hne⟩
    · exact Or.inr ⟨fun u hdu => by simpa [hm] using hmov u hdu, fun e hke => by simpa [hd] using hkil e hke⟩
  | @step sb a ha _ ih =>
    intro hp hd hm hatk hexh hacc hterr hblk hi
    cases a with
    | move u =>
      obtain ⟨hdu, hnm, hnu, hru, hfree⟩ := ha
      simp only [B, toCombatBoardInst, decide_eq_true_eq] at hdu hru hfree
      have hen : enabled I st (.move u) :=
        ⟨hdu, by simpa [hm] using hnm, by simpa [hatk] using hnu, by simp [hexh],
         by simpa [hd, hterr, hblk] using hru, by simpa [hp] using hfree⟩
      obtain ⟨tr, s', hex, hmc, hg⟩ :=
        ih (apply I st (.move u))
          (by simp [apply, Minions.CombatSplit.apply, hp, B, toCombatBoardInst])
          (by simp [apply, Minions.CombatSplit.apply, hd])
          (by simp [apply, Minions.CombatSplit.apply, hm])
          hatk hexh
          (by simp [apply, Minions.CombatSplit.apply, hacc])
          hterr hblk
          (basicInv_apply hi hen)
      exact ⟨.move u :: tr, s', .cons hen hex,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmc x hx',
        hg⟩
    | cycle S =>
      obtain ⟨hne, hS, hring, hinj⟩ := ha
      have hen : enabled I st (.cycle S) := by
        refine ⟨hne, fun u hu => ?_, hring, hinj⟩
        obtain ⟨hdu, hnm, hnu, hru⟩ := hS u hu
        simp only [B, toCombatBoardInst, decide_eq_true_eq] at hdu hru
        exact ⟨hdu, by simpa [hm] using hnm, by simpa [hatk] using hnu, by simp [hexh],
          by simpa [hd, hterr, hblk] using hru⟩
      obtain ⟨tr, s', hex, hmc, hg⟩ :=
        ih (apply I st (.cycle S))
          (by funext w; simp [apply, Minions.CombatSplit.apply, hp, B, toCombatBoardInst])
          (by simp [apply, Minions.CombatSplit.apply, hd])
          (by simp [apply, Minions.CombatSplit.apply, hm])
          hatk hexh
          (by simp [apply, Minions.CombatSplit.apply, hacc])
          hterr hblk
          (basicInv_apply hi hen)
      exact ⟨.cycle S :: tr, s', .cons hen hex,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmc x hx',
        hg⟩
    | atk u e =>
      obtain ⟨hnu, hmv, hnd, hke, hdmg⟩ := ha
      simp only [B, toCombatBoardInst] at hmv hke hdmg
      have hnot_lumb_moved : ¬ (I.lumbering u = true ∧ sb.pos u ≠ I.orig u) := by
        intro hbad
        simp [hbad] at hdmg
      have hnot_lumb_m : I.lumbering u = true → u ∉ st.moved := by
        intro hl hum
        have hposu : sb.pos u = I.dest u := by rw [← hp]; exact hi.pos_moved u hum
        exact hnot_lumb_moved ⟨hl, by rw [hposu]; exact hi.moved_ne u hum⟩
      have hdmg' : 0 < I.dmg u (st.pos u) e := by
        rw [hp]
        simpa [hnot_lumb_moved] using hdmg
      have hen : enabled I st (.atk u e) :=
        ⟨by simpa [hatk] using hnu, by simp [hexh], hnot_lumb_m,
         fun hdu => by simpa [hm] using hmv hdu, by simpa [hd] using hnd, hke, hdmg'⟩
      have hdmg_eq : (if I.lumbering u = true ∧ sb.pos u ≠ I.orig u then 0 else I.dmg u (sb.pos u) e) =
          I.dmg u (st.pos u) e := by
        rw [hp, ite_eq_right_iff.2 (fun h => absurd h hnot_lumb_moved)]
      obtain ⟨tr, s', hex, hmc, hg⟩ :=
        ih (apply I st (.atk u e))
          (by simp [apply, Minions.CombatSplit.apply, hp])
          (by simp [apply, Minions.CombatSplit.apply, hd, hacc, B, toCombatBoardInst, hdmg_eq])
          (by simp [apply, Minions.CombatSplit.apply, hm])
          (by simp [apply, Minions.CombatSplit.apply, hatk])
          hexh
          (by simp [apply, Minions.CombatSplit.apply, hacc, B, toCombatBoardInst, hdmg_eq])
          hterr hblk
          (basicInv_apply hi hen)
      exact ⟨.atk u e :: tr, s', .cons hen hex,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmc x hx',
        hg⟩

/-- **Theorem F1b (`post_move_ready_anchor_preserves_combat_split`).**
Appending ready-anchor Category F placements AFTER `Moves` preserves `Minions.CombatSplit`
100% intact: given ANY combat-relevant set `C` satisfying `CombatSet`, a realizable null-completion
on `C`, ANY valid post-combat non-combat move assignment `dest'`, and ANY locally valid ready-anchor
batch `ops`, the combined turn is guaranteed realizable with ZERO combat/SAT legality checks! -/
theorem post_move_ready_anchor_preserves_combat_split
    (I : TerrainTurnInst U E H) (C : Finset U) (dest' : U → H)
    (ops : List (PlacementOp U E H))
    (hC : Minions.CombatSplit.CombatSet (toCombatBoardInst I) C)
    (hnull : Minions.CombatSplit.Realizable (Minions.CombatSplit.nullOutside (toCombatBoardInst I) C))
    (hV : Minions.CombatSplit.ValidNonCombat (toCombatBoardInst I) C dest')
    (hvalid : PostMovePlacementsValid (I.withDest dest') ops) :
    Reach (I.withDest dest') (fullGoal (I.withDest dest') ops) (start (I.withDest dest')) := by
  have hcb : Minions.CombatSplit.Realizable (toCombatBoardInst (I.withDest dest')) := by
    have heq : toCombatBoardInst (I.withDest dest') =
        Minions.CombatSplit.withDest (toCombatBoardInst I) dest' := rfl
    rw [heq]
    exact Minions.CombatSplit.extend_noncombat_realizable hC hnull hV
  exact post_move_ready_anchor_zero_cost (I.withDest dest') ops hvalid
    (movesRealizable_of_combatSplit (I.withDest dest') hcb)

/-- **Theorem F1c (`post_move_ready_anchor_preserves_moves_first`).**
During the `Moves` phase (with fixed `initTerrains`/`initBlockades` and post-move ready-anchor
placements deferred to `F-Post`), any enabled move (including lumbering moves!) can be played
immediately without losing realizability (`MovesFirst` holds unmodified!), and the resulting
`Moves` realization still extends with `ops` by `post_move_ready_anchor_zero_cost`. -/
theorem post_move_ready_anchor_preserves_moves_first
    (I : TerrainTurnInst U E H)
    (hinj : Function.Injective I.dest)
    {s : TerrainSt U E H} {u : U}
    (hi : BasicInv I s)
    (hm : enabled I s (.move u))
    (hreach : ∃ tr s', Exec I tr s s' ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s') :
    ∃ tr' s', Exec I tr' (apply I s (.move u)) s' ∧ (∀ a ∈ tr', isMoveCombatAct a) ∧ movesGoal I s' := by
  rcases hreach with ⟨tr, s', hex, hmc, hg⟩
  induction hex with
  | @nil s =>
    refine ⟨[], apply I s (.move u), .nil, by simp, ?_⟩
    rcases hg with ⟨e, hed, hne⟩ | ⟨hmov, hkil⟩
    · exact Or.inl ⟨e, hed, hne⟩
    · exact Or.inr ⟨fun w hdw => mem_insert_of_mem (hmov w hdw), hkil⟩
  | @cons s s' a as ha hex_rest ih =>
    have ha_mc : isMoveCombatAct a := hmc a (List.mem_cons_self ..)
    have hmc_rest : ∀ x ∈ as, isMoveCombatAct x := fun x hx => hmc x (List.mem_cons_of_mem _ hx)
    obtain ⟨hdu, hnm_u, hnatk_u, hnex_u, hreach_u, hfree_u⟩ := hm
    cases a with
    | move v =>
      by_cases hvu : v = u
      · subst hvu
        exact ⟨as, s', hex_rest, hmc_rest, hg⟩
      · have hne_uv : u ≠ v := Ne.symm hvu
        obtain ⟨hdv, hnm_v, hnatk_v, hnex_v, hreach_v, hfree_v⟩ := ha
        have ha_orig : enabled I s (.move v) := ⟨hdv, hnm_v, hnatk_v, hnex_v, hreach_v, hfree_v⟩
        have hdest_ne : I.dest v ≠ I.dest u := fun h => hvu (hinj h)
        have hm_after : enabled I (apply I s (.move v)) (.move u) := by
          refine ⟨hdu, by simp [apply, hnm_u, hne_uv], hnatk_u, hnex_u, hreach_u, ?_⟩
          intro w
          simp only [apply]
          by_cases hwv : w = v
          · subst hwv; simpa using hdest_ne
          · simpa [Function.update_of_ne hwv] using hfree_u w
        have hv_after : enabled I (apply I s (.move u)) (.move v) := by
          refine ⟨hdv, by simp [apply, hnm_v, hvu], hnatk_v, hnex_v, hreach_v, ?_⟩
          intro w
          simp only [apply]
          by_cases hwu : w = u
          · subst hwu; simpa using hdest_ne.symm
          · simpa [Function.update_of_ne hwu] using hfree_v w
        have hcomm : apply I (apply I s (.move v)) (.move u) =
            apply I (apply I s (.move u)) (.move v) := by
          ext w
          · simp only [apply]
            by_cases hwu : w = u
            · subst hwu; simp [Function.update_of_ne hne_uv]
            · by_cases hwv : w = v
              · subst hwv; simp [Function.update_of_ne hvu]
              · simp [Function.update_of_ne hwu, Function.update_of_ne hwv]
          · rfl
          · simp [apply, insert_comm]
          · rfl
          · rfl
          · rfl
          · rfl
          · rfl
        obtain ⟨tr', s'', hex', hmc', hg'⟩ := ih (basicInv_apply hi ha_orig) hm_after hmc_rest hg
        rw [hcomm] at hex'
        exact ⟨.move v :: tr', s'', .cons hv_after hex',
          fun x hx => by
            rcases List.mem_cons.1 hx with rfl | hx'
            · exact trivial
            · exact hmc' x hx',
          hg'⟩
    | cycle S =>
      obtain ⟨hneS, hS, hring, hinjS⟩ := ha
      have ha_orig : enabled I s (.cycle S) := ⟨hneS, hS, hring, hinjS⟩
      have hu_not_S : u ∉ S := by
        intro huS
        obtain ⟨v, hvS, heq⟩ := hring u huS
        have hv_nm : v ∉ s.moved := (hS v hvS).2.1
        have hposv : s.pos v = I.dest u := by rw [hi.pos_unmoved v hv_nm]; exact heq.symm
        exact hfree_u v hposv
      have hm_after : enabled I (apply I s (.cycle S)) (.move u) := by
        refine ⟨hdu, by simp [apply, hnm_u, hu_not_S], hnatk_u, hnex_u, hreach_u, ?_⟩
        intro w
        simp only [apply]
        by_cases hwS : w ∈ S
        · simp only [hwS, ↓reduceIte]
          exact fun h => hu_not_S ((hinj h) ▸ hwS)
        · simp only [hwS, ↓reduceIte]
          exact hfree_u w
      have hS_after : enabled I (apply I s (.move u)) (.cycle S) := by
        refine ⟨hneS, fun w hwS => ?_, hring, hinjS⟩
        have hwu : w ≠ u := fun h => hu_not_S (h ▸ hwS)
        obtain ⟨hdw, hnm_w, hnatk_w, hnex_w, hr_w⟩ := hS w hwS
        exact ⟨hdw, by simp [apply, hnm_w, hwu], hnatk_w, hnex_w, hr_w⟩
      have hcomm : apply I (apply I s (.cycle S)) (.move u) =
          apply I (apply I s (.move u)) (.cycle S) := by
        ext w
        · by_cases hwu : w = u
          · subst hwu; simp [apply, hu_not_S]
          · by_cases hwS : w ∈ S <;> simp [apply, hwu, hwS]
        · rfl
        · simp only [apply, mem_insert, mem_union]; tauto
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
      obtain ⟨tr', s'', hex', hmc', hg'⟩ := ih (basicInv_apply hi ha_orig) hm_after hmc_rest hg
      rw [hcomm] at hex'
      exact ⟨.cycle S :: tr', s'', .cons hS_after hex',
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmc' x hx',
        hg'⟩
    | atk v e =>
      obtain ⟨hnatk_v, hnex_v, hlumb_v, hmv_v, hnd_e, hke, hdmg⟩ := ha
      have ha_orig : enabled I s (.atk v e) := ⟨hnatk_v, hnex_v, hlumb_v, hmv_v, hnd_e, hke, hdmg⟩
      have hvu : v ≠ u := by
        rintro rfl
        exact hnm_u (hmv_v hdu)
      have hm_after : enabled I (apply I s (.atk v e)) (.move u) := by
        refine ⟨hdu, hnm_u, by simp [apply, hnatk_u, Ne.symm hvu], hnex_u, ?_, hfree_u⟩
        simp only [apply]
        split_ifs
        · exact CanReach_mono_dead (subset_insert _ _) hreach_u
        · exact hreach_u
      have hatk_after : enabled I (apply I s (.move u)) (.atk v e) := by
        refine ⟨hnatk_v, hnex_v, fun hl => by simp [apply, hvu, hlumb_v hl],
          fun hdv => mem_insert_of_mem (hmv_v hdv), hnd_e, hke, ?_⟩
        simpa [apply, Function.update_of_ne hvu] using hdmg
      have hcomm : apply I (apply I s (.atk v e)) (.move u) =
          apply I (apply I s (.move u)) (.atk v e) := by
        ext w
        · rfl
        · simp [apply, Function.update_of_ne hvu]
        · rfl
        · rfl
        · rfl
        · simp [apply, Function.update_of_ne hvu]
        · rfl
        · rfl
      obtain ⟨tr', s'', hex', hmc', hg'⟩ := ih (basicInv_apply hi ha_orig) hm_after hmc_rest hg
      rw [hcomm] at hex'
      exact ⟨.atk v e :: tr', s'', .cons hatk_after hex',
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmc' x hx',
        hg'⟩
    | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc


/-! ## Section 3: Theorem F2 — Pre-Act Anchor Deadlock, Exact `k = 1` Criterion, and Multi-Placement NP-Hardness -/

/-! ### Theorem F2a: Concrete Pre-Act Anchor Precedence Deadlock -/

/-- Linear 6-hex board `0 - 1 - 2 - 3 - 4 - 5` (embeddable on a straight line of any hex grid)
witnessing the strict precedence cycle `t_place(3) < t_move(0) < t_atk(0, 0) < t_move(1) < t_place(3)`
under exact `game.py` rules (zero reliance on `exhausted` or `lumbering`!):
- Enemy `0` sits at hex `0` (`hp = 1`, `kill = true`, `necro = false`).
- Unit `0` starts at `2` (adjacent to blockade target `3`) and moves to `1` (NON-adjacent to `3`,
  adjacent to enemy `0`) to kill enemy `0` (melee range 1: `dmg 0 h 0 = 1` iff `h = 1`).
- Unit `1` starts at `5` (NON-adjacent to `3`) and moves to `0` (NON-adjacent to `3`, occupied by
  enemy `0` until killed!) via `5 → 4 → 3 → 2 → 1 → 0`. -/
def deadlockAdj (a b : Fin 6) : Bool :=
  decide (a.val + 1 = b.val ∨ b.val + 1 = a.val)

def deadlockInst : TerrainTurnInst (Fin 2) (Fin 1) (Fin 6) where
  adj := deadlockAdj
  water := ∅
  graveyards := ∅
  initTerrains := fun _ => none
  initBlockades := ∅
  orig := fun u => if u = 0 then 2 else 5
  orig_inj := by
    intro a b h
    fin_cases a <;> fin_cases b <;> simp_all
  dest := fun u => if u = 0 then 1 else 0
  eh := fun _ => 0
  orig_ne_eh := by intro u _; fin_cases u <;> decide
  stats := fun u =>
    if u = 0 then ⟨2, 1, false, false, 1⟩ else ⟨2, 5, false, false, 1⟩
  lumbering := fun _ => false
  dmg := fun u h _ => if u = 0 ∧ h = 1 then 1 else 0
  hp := fun _ => 1
  hp_pos := fun _ => Nat.one_pos
  kill := fun _ => true
  necro := fun _ => false

private theorem deadlock_walk_visits_3 :
    ∀ {src : Fin 6} {p : List (Fin 6)},
      4 ≤ src.val → walkSteps deadlockAdj src p = true →
      (listLast src p).val ≤ 2 → (3 : Fin 6) ∈ p := by
  intro src p
  induction p generalizing src with
  | nil =>
    intro hsrc _ hlast
    simp [listLast] at hlast
    omega
  | cons h t ih =>
    intro hsrc hwalk hlast
    simp only [walkSteps, Bool.and_eq_true, listLast] at hwalk hlast
    by_cases hh3 : h = 3
    · exact hh3 ▸ List.mem_cons_self ..
    · have hh4 : 4 ≤ h.val := by
        simp only [deadlockAdj, decide_eq_true_eq] at hwalk
        have hne3 : h.val ≠ 3 := fun heq => hh3 (Fin.ext heq)
        omega
      exact List.mem_cons_of_mem h (ih hh4 hwalk.2 hlast)

/-- **Theorem F2a (`pre_act_anchor_precedence_deadlock`).**
Concrete 6-hex linear board witness (`0-1-2-3-4-5`, zero exhaustion/lumbering tricks!) where:
1. `Moves` alone IS realizable (`[.move 0, .atk 0 0, .move 1]`),
2. `placeBlockade 0 3` at turn-start alone IS enabled,
3. Yet realizing BOTH `Moves` and placing a blockade at hex `3` (under ANY interleaving of all actions,
   even with `exhausted = ∅` for all units at all times!) is **IMPOSSIBLE** due to the strict
   precedence cycle `t_place(3) < t_move(0) < t_atk(0, 0) < t_move(1) < t_place(3)`. -/
theorem pre_act_anchor_precedence_deadlock :
    MovesRealizable deadlockInst ∧
    enabled deadlockInst (start deadlockInst) (.placeBlockade 0 3) ∧
    ¬ Reach deadlockInst (fullGoal deadlockInst [.blockade 0 3]) (start deadlockInst) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Moves alone is realizable: `[.move 0, .atk 0 0, .move 1]`.
    have hm0 : enabled deadlockInst (start deadlockInst) (.move 0) := by
      refine ⟨by decide, by simp [start], by simp [start], by simp [start], ?_, ?_⟩
      · refine ⟨[1], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh
          simp only [List.mem_singleton] at hh; subst hh
          refine ⟨by simp [start, deadlockInst], by simp [deadlockInst],
            by intro τ hτ; simp [start, deadlockInst] at hτ⟩
        · intro h hh _ e _; simp only [List.mem_singleton] at hh; subst hh; fin_cases e; decide
        · intro _ e _; fin_cases e; decide
      · intro w; fin_cases w <;> decide
    let s1 := apply deadlockInst (start deadlockInst) (.move 0)
    have hatk0 : enabled deadlockInst s1 (.atk 0 0) := by
      refine ⟨by simp [s1, apply, start], by simp [s1, apply, start],
        by simp [deadlockInst], fun _ => by simp [s1, apply],
        by simp [s1, apply, start], by simp [deadlockInst], by simp [s1, apply, deadlockInst]⟩
    let s2 := apply deadlockInst s1 (.atk 0 0)
    have h0dead : (0 : Fin 1) ∈ s2.dead := by simp [s2, s1, apply, start, deadlockInst]
    have hm1 : enabled deadlockInst s2 (.move 1) := by
      refine ⟨by decide, by simp [s2, s1, apply, start], by simp [s2, s1, apply, start],
        by simp [s2, s1, apply, start], ?_, ?_⟩
      · refine ⟨[4, 3, 2, 1, 0], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh
          refine ⟨by simp [s2, s1, apply, start, deadlockInst], by simp [deadlockInst],
            by intro τ hτ; simp [s2, s1, apply, start, deadlockInst] at hτ⟩
        · intro _ _ _ e hed; fin_cases e; exact absurd h0dead hed
        · intro _ e hed; fin_cases e; exact absurd h0dead hed
      · intro w
        fin_cases w <;> simp [s2, s1, apply, start, deadlockInst]
    refine ⟨[.move 0, .atk 0 0, .move 1], apply deadlockInst s2 (.move 1),
      .cons hm0 (.cons hatk0 (.cons hm1 .nil)),
      fun a ha => by
        rcases List.mem_cons.1 ha with rfl | ha'
        · exact trivial
        · rcases List.mem_cons.1 ha' with rfl | ha''
          · exact trivial
          · rcases List.mem_cons.1 ha'' with rfl | ha'''
            · exact trivial
            · simp at ha''',
      ?_⟩
    refine Or.inr ⟨?_, ?_⟩
    · intro u _
      fin_cases u <;> simp [s2, s1, apply]
    · intro e _; fin_cases e; simpa [apply] using h0dead
  · -- (2) `placeBlockade 0 3` is enabled at `start`.
    refine ⟨⟨by simp [deadlockInst], by simp [deadlockInst], ?_, ?_,
      by intro τ; simp [start, deadlockInst]⟩,
      by simp [start, deadlockInst], by simp [start], by decide⟩
    · intro u; fin_cases u <;> decide
    · intro e _; fin_cases e; decide
  · -- (3) Combined realization is impossible by state invariant.
    intro hreach
    suffices ∀ s, BasicInv deadlockInst s →
        ((3 : Fin 6) ∈ s.blockades → (1 : Fin 2) ∉ s.moved) →
        ((1 : Fin 2) ∈ s.moved → (0 : Fin 1) ∈ s.dead) →
        ((0 : Fin 1) ∈ s.dead → (0 : Fin 2) ∈ s.moved) →
        ¬ Reach deadlockInst (fullGoal deadlockInst [.blockade 0 3]) s from
      this (start deadlockInst) (basicInv_start _) (by simp [start]) (by simp [start]) (by simp [start]) hreach
    intro s hi hblk h1d h0m hr
    induction hr with
    | @done s hg =>
      rcases hg with ⟨e, _, hne⟩ | ⟨hm, _, hach⟩
      · simp [deadlockInst] at hne
      · have h1m : (1 : Fin 2) ∈ s.moved := hm 1 (by decide)
        have h3b : (3 : Fin 6) ∈ s.blockades := hach (.blockade 0 3) (List.mem_cons_self ..)
        exact hblk h3b h1m
    | @step s a ha _ ih =>
      apply ih (basicInv_apply hi ha)
      · cases a with
        | move u =>
          intro h3b h1m
          simp only [apply, mem_insert] at h1m
          rcases h1m with rfl | h1m
          · rcases ha.2.2.2.2.1 with ⟨p, _, hwalk, hlast, hent, _, _⟩
            have h3p := deadlock_walk_visits_3 (by decide) hwalk (by rw [hlast]; decide)
            exact (hent 3 h3p).1 h3b
          · exact hblk h3b h1m
        | cycle S =>
          obtain ⟨_, hS, _, _⟩ := ha
          intro h3b h1m
          simp only [apply, mem_union] at h1m
          rcases h1m with h1m | h1S
          · exact hblk h3b h1m
          · rcases (hS 1 h1S).2.2.2.2 with ⟨p, _, hwalk, hlast, hent, _, _⟩
            have h3p := deadlock_walk_visits_3 (by decide) hwalk (by rw [hlast]; decide)
            exact (hent 3 h3p).1 h3b
        | atk _ _ => exact hblk
        | normalize _ => exact hblk
        | placeTerrain _ _ _ => exact hblk
        | placeBlockade w h =>
          intro h3b h1m
          simp only [apply, mem_insert] at h3b
          rcases h3b with rfl | h3b
          · obtain ⟨_, _, _, hadj⟩ := ha
            have h0moved : (0 : Fin 2) ∈ s.moved := h0m (h1d h1m)
            fin_cases w
            · have hp0 : s.pos 0 = 1 := hi.pos_moved 0 h0moved
              change deadlockInst.adj (s.pos 0) 3 = true at hadj
              rw [hp0] at hadj
              simp [deadlockInst, deadlockAdj] at hadj
            · have hp1 : s.pos 1 = 0 := hi.pos_moved 1 h1m
              change deadlockInst.adj (s.pos 1) 3 = true at hadj
              rw [hp1] at hadj
              simp [deadlockInst, deadlockAdj] at hadj
          · exact hblk h3b h1m
      · cases a with
        | move u =>
          intro h1m
          simp only [apply, mem_insert] at h1m
          rcases h1m with rfl | h1m
          · rcases ha.2.2.2.2.1 with ⟨p, _, _, hlast, _, _, hdst⟩
            have hpne : p ≠ [] := by
              intro hnil; subst hnil
              simp [listLast, deadlockInst] at hlast
            by_contra h0nd
            exact hdst hpne 0 h0nd rfl
          · exact h1d h1m
        | cycle S =>
          obtain ⟨_, hS, _, _⟩ := ha
          intro h1m
          simp only [apply, mem_union] at h1m
          rcases h1m with h1m | h1S
          · exact h1d h1m
          · rcases (hS 1 h1S).2.2.2.2 with ⟨p, _, _, hlast, _, _, hdst⟩
            have hpne : p ≠ [] := by
              intro hnil; subst hnil
              simp [listLast, deadlockInst] at hlast
            by_contra h0nd
            exact hdst hpne 0 h0nd rfl
        | atk u e =>
          intro h1m
          have h0d := h1d h1m
          simp only [apply]
          split_ifs
          · exact mem_insert_of_mem h0d
          · exact h0d
        | normalize _ => exact h1d
        | placeTerrain _ _ _ => exact h1d
        | placeBlockade _ _ => exact h1d
      · cases a with
        | move u =>
          intro h0d
          exact mem_insert_of_mem (h0m h0d)
        | cycle S =>
          intro h0d
          exact mem_union_left _ (h0m h0d)
        | atk u e =>
          intro h0d
          simp only [apply] at h0d
          split_ifs at h0d
          · rcases mem_insert.1 h0d with heq | h0d'
            · obtain ⟨_, _, _, hmv, _, _, hdmg⟩ := ha
              fin_cases u
              · exact hmv (by decide)
              · simp [deadlockInst] at hdmg
            · exact h0m h0d'
          · exact h0m h0d
        | normalize _ => exact h0m
        | placeTerrain _ _ _ => exact h0m
        | placeBlockade _ _ => exact h0m

/-! ### Theorem F2b: Exact `k = 1` Pre-Act Placement Criterion & `O(|U|·|H|)` Greedy Fixpoint -/

/-- Terrains immediately after applying a single placement `op` to `I.initTerrains`. -/
def opTerrainsAfter (I : TerrainTurnInst U E H) : PlacementOp U E H → (TerrainKind → Option H)
  | .terrain τ _ h => Function.update I.initTerrains τ (some h)
  | .blockade _ _ => I.initTerrains

/-- Blockades immediately after applying a single placement `op` to `I.initBlockades`. -/
def opBlockadesAfter (I : TerrainTurnInst U E H) : PlacementOp U E H → Finset H
  | .terrain _ _ _ => I.initBlockades
  | .blockade _ h => insert h I.initBlockades

/-- Reachability of `v` from `I.orig v` to `I.dest v` on the post-`op` board (with no enemy kills). -/
def CanReachAfterOp (I : TerrainTurnInst U E H) (op : PlacementOp U E H) (v : U) : Prop :=
  CanReach I v ∅ (opTerrainsAfter I op) (opBlockadesAfter I op) (I.orig v) (I.dest v)

/-- Whether unit `v` is blocked from entering `op.hex` once `op` is placed. -/
def opBlocksUnit (I : TerrainTurnInst U E H) (op : PlacementOp U E H) (v : U) : Prop :=
  match op with
  | .blockade _ _ => True
  | .terrain τ _ _ => I.initTerrains τ = none ∧ terrainAllowsEntry τ (I.stats v) = false

/-- For any unit `v` that cannot enter `op.hex` once `op` is placed, `CanReachAfterOp` is
EXACTLY equivalent to having an `op.hex`-avoiding valid path from `I.orig v` to `I.dest v`. -/
theorem canReachAfterOp_iff_avoid_path (I : TerrainTurnInst U E H) (op : PlacementOp U E H) (v : U)
    (hblk : opBlocksUnit I op v) :
    CanReachAfterOp I op v ↔
      ∃ p : List H, ValidPath I v ∅ I.initTerrains I.initBlockades (I.orig v) (I.dest v) p ∧
        op.hex ∉ p := by
  constructor
  · rintro ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
    cases op with
    | blockade u h =>
      refine ⟨p, ⟨hlen, hwalk, hlast, fun x hx => canEnter_anti_add_blockade (hent x hx), hfly, hdst⟩, ?_⟩
      intro hmem
      exact (hent h hmem).1 (mem_insert_self h _)
    | terrain τ a h =>
      obtain ⟨hnone, hdis⟩ := hblk
      refine ⟨p, ⟨hlen, hwalk, hlast, fun x hx => canEnter_anti_add_terrain hnone (hent x hx), hfly, hdst⟩, ?_⟩
      intro hmem
      have hall := (hent h hmem).2.2 τ (by simp [opTerrainsAfter])
      simp [hdis] at hall
  · rintro ⟨p, hp, hav⟩
    cases op with
    | blockade u h => exact ⟨p, ValidPath_avoid_hex_blockade hp hav⟩
    | terrain τ a h => exact ⟨p, ValidPath_avoid_hex_terrain hp hav⟩

/-- Existence of a valid interleaving of a fixed-moves turn with a single pre-act placement `op`
anchored on `u_a` (executed before `u_a` moves or exhausts). -/
def SinglePreActInterleaving (I : TerrainTurnInst U E H) (op : PlacementOp U E H) (u_a : U) : Prop :=
  ∃ tr₁ tr₂ s_mid s_end,
    Exec I tr₁ (start I) s_mid ∧
    (∀ a ∈ tr₁, isMoveCombatAct a) ∧
    u_a ∉ s_mid.moved ∧ u_a ∉ s_mid.exhausted ∧
    enabled I s_mid op.toAct ∧
    Exec I tr₂ (apply I s_mid op.toAct) s_end ∧
    (∀ a ∈ tr₂, isMoveCombatAct a) ∧
    movesGoal I s_end

/-- Suffix mover completion on a static terrain/blockade board (`T`, `B`) when `I.dest` is injective
and there are no enemy kills: all remaining movers can finish via single moves and cycles iff
each remaining mover can reach its destination under `(T, B)`. -/
private theorem finish_remaining_movers_static
    (I : TerrainTurnInst U E H)
    (hinj : Function.Injective I.dest)
    (hnokill : ∀ e, I.kill e = false)
    (s : TerrainSt U E H)
    (hi : BasicInv I s)
    (hdead_empty : s.dead = ∅)
    (hatk_empty : s.attacked = ∅)
    (hexh_empty : s.exhausted = ∅)
    (hreach : ∀ v, I.dest v ≠ I.orig v → v ∉ s.moved →
      CanReach I v ∅ s.terrains s.blockades (I.orig v) (I.dest v)) :
    ∃ tr s', Exec I tr s s' ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s' := by
  let S : Finset U := univ.filter fun v => v ∉ s.moved ∧ I.dest v ≠ I.orig v
  suffices ∀ n (s : TerrainSt U E H),
      (univ.filter fun v => v ∉ s.moved ∧ I.dest v ≠ I.orig v).card = n →
      BasicInv I s → s.dead = ∅ → s.attacked = ∅ → s.exhausted = ∅ →
      (∀ v, I.dest v ≠ I.orig v → v ∉ s.moved →
        CanReach I v ∅ s.terrains s.blockades (I.orig v) (I.dest v)) →
      ∃ tr s', Exec I tr s s' ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s' from
    this S.card s rfl hi hdead_empty hatk_empty hexh_empty hreach
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro s hcard hi hd hatk hexh hr
    let S : Finset U := univ.filter fun v => v ∉ s.moved ∧ I.dest v ≠ I.orig v
    by_cases hSempty : S = ∅
    · refine ⟨[], s, .nil, by simp, Or.inr ⟨?_, fun e hke => by simp [hnokill e] at hke⟩⟩
      intro u hdu
      by_contra hnm
      have huS : u ∈ S := by simp [S, hnm, hdu]
      rw [hSempty] at huS
      exact notMem_empty u huS
    · have hSne : S.Nonempty := nonempty_iff_ne_empty.2 hSempty
      by_cases hfree : ∃ v ∈ S, ∀ w, s.pos w ≠ I.dest v
      · obtain ⟨v, hvS, hvac⟩ := hfree
        have hv : v ∉ s.moved ∧ I.dest v ≠ I.orig v := by simpa [S] using hvS
        have hen : enabled I s (.move v) :=
          ⟨hv.2, hv.1, by simp [hatk], by simp [hexh], by simpa [hd] using hr v hv.2 hv.1, hvac⟩
        let s' := apply I s (.move v)
        let S' : Finset U := univ.filter fun x => x ∉ s'.moved ∧ I.dest x ≠ I.orig x
        have hS'_eq : S' = S.erase v := by
          ext x
          simp only [S', S, s', apply, mem_filter, mem_univ, true_and, mem_erase, mem_insert, not_or]
          tauto
        have hlt : S'.card < n := by
          rw [hS'_eq, card_erase_of_mem hvS, ← hcard]
          exact Nat.sub_lt (card_pos.2 hSne) Nat.one_pos
        obtain ⟨tr, sf, hex_rest, hmc, hg⟩ :=
          ih S'.card hlt s' rfl (basicInv_apply hi hen) hd hatk hexh
            (fun w hdw hnm => hr w hdw (fun hwm => hnm (mem_insert_of_mem hwm)))
        exact ⟨.move v :: tr, sf, .cons hen hex_rest,
          fun x hx => by
            rcases List.mem_cons.1 hx with rfl | hx'
            · exact trivial
            · exact hmc x hx',
          hg⟩
      · push Not at hfree
        have hring : ∀ v ∈ S, ∃ w ∈ S, I.dest v = I.orig w := by
          intro v hvS
          have hv : v ∉ s.moved ∧ I.dest v ≠ I.orig v := by simpa [S] using hvS
          obtain ⟨w, hposw⟩ := hfree v hvS
          have hwnm : w ∉ s.moved := by
            intro hwm
            rw [hi.pos_moved w hwm] at hposw
            exact hv.1 (hinj hposw ▸ hwm)
          have hposw' : I.orig w = I.dest v := by rw [← hi.pos_unmoved w hwnm]; exact hposw
          have hdw : I.dest w ≠ I.orig w := by
            intro hstay
            exact hv.2 (hinj (hstay.trans hposw') ▸ hstay)
          exact ⟨w, by simp [S, hwnm, hdw], hposw'.symm⟩
        have hen : enabled I s (.cycle S) := by
          refine ⟨hSne, fun v hvS => ?_, hring, fun v₁ _ v₂ _ h => hinj h⟩
          have hv : v ∉ s.moved ∧ I.dest v ≠ I.orig v := by simpa [S] using hvS
          exact ⟨hv.2, hv.1, by simp [hatk], by simp [hexh], by simpa [hd] using hr v hv.2 hv.1⟩
        refine ⟨[.cycle S], apply I s (.cycle S), .cons hen .nil,
          fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact trivial,
          Or.inr ⟨?_, fun e hke => by simp [hnokill e] at hke⟩⟩
        intro u hdu
        simp only [apply, mem_union]
        by_cases hum : u ∈ s.moved
        · exact Or.inl hum
        · exact Or.inr (by simp [S, hum, hdu])

/-- **Theorem F2b (`single_pre_act_placement_exact_criterion`).**
For a fixed-moves instance (`I.dest` injective, no kills) and a single pre-act placement
`op` with friendly anchor `u_a`, a valid interleaving exists **if and only if** there exists a valid
moves-only prefix `tr₁` reaching `s_mid` before `u_a` acts at which `op` is enabled (`h_p` empty plain,
`u_a` ready & adjacent) AND every remaining unmoved mover `v ∉ s_mid.moved` satisfies
`CanReachAfterOp I op v` (equivalently has an `op.hex`-avoiding path for non-entering `v`!). -/
theorem single_pre_act_placement_exact_criterion
    (I : TerrainTurnInst U E H)
    (hinj : Function.Injective I.dest)
    (hnokill : ∀ e, I.kill e = false)
    (op : PlacementOp U E H) (u_a : U) :
    SinglePreActInterleaving I op u_a ↔
      ∃ tr₁ s_mid,
        Exec I tr₁ (start I) s_mid ∧
        (∀ a ∈ tr₁, isMoveCombatAct a) ∧
        u_a ∉ s_mid.moved ∧ u_a ∉ s_mid.exhausted ∧
        enabled I s_mid op.toAct ∧
        (∀ v, I.dest v ≠ I.orig v → v ∉ s_mid.moved → CanReachAfterOp I op v) := by
  -- Helper: when `hnokill` holds, any move/combat trace leaves `dead = ∅`, `attacked = ∅`, `exhausted = ∅`.
  have hmc_clean : ∀ {tr s₀ s₁}, Exec I tr s₀ s₁ → (∀ a ∈ tr, isMoveCombatAct a) →
      s₀.dead = ∅ → s₀.attacked = ∅ → s₀.exhausted = ∅ →
      s₁.dead = ∅ ∧ s₁.attacked = ∅ ∧ s₁.exhausted = ∅ := by
    intro tr s₀ s₁ hex hmc hd hatk hexh
    induction hex with
    | nil => exact ⟨hd, hatk, hexh⟩
    | @cons s s' a as ha _ ih =>
      have ha_mc := hmc a (List.mem_cons_self ..)
      have hstep : (apply I s a).dead = ∅ ∧ (apply I s a).attacked = ∅ ∧ (apply I s a).exhausted = ∅ := by
        cases a with
        | move _ => exact ⟨hd, hatk, hexh⟩
        | cycle _ => exact ⟨hd, hatk, hexh⟩
        | atk _ e => exact absurd ha.2.2.2.2.2.1 (by simp [hnokill e])
        | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
      exact ih (fun x hx => hmc x (List.mem_cons_of_mem _ hx)) hstep.1 hstep.2.1 hstep.2.2
  have hop_geom : ∀ s, s.terrains = I.initTerrains → s.blockades = I.initBlockades →
      (apply I s op.toAct).terrains = opTerrainsAfter I op ∧
      (apply I s op.toAct).blockades = opBlockadesAfter I op := by
    intro s ht hb
    cases op with
    | terrain τ a h => exact ⟨by simp [PlacementOp.toAct, apply, opTerrainsAfter, ht], hb⟩
    | blockade u h => exact ⟨ht, by simp [PlacementOp.toAct, apply, opBlockadesAfter, hb]⟩
  constructor
  · rintro ⟨tr₁, tr₂, s_mid, s_end, hex₁, hmc₁, hnm_a, hnex_a, hop_en, hex₂, hmc₂, hgoal⟩
    obtain ⟨ht₁, hb₁⟩ := moveCombat_preserves_geometry hex₁ hmc₁
    obtain ⟨hd₁, hatk₁, hexh₁⟩ := hmc_clean hex₁ hmc₁ rfl rfl rfl
    obtain ⟨ht_after, hb_after⟩ := hop_geom s_mid ht₁ hb₁
    have hd_after : (apply I s_mid op.toAct).dead = ∅ := by cases op <;> exact hd₁
    have hatk_after : (apply I s_mid op.toAct).attacked = ∅ := by cases op <;> exact hatk₁
    have hexh_after : (apply I s_mid op.toAct).exhausted = ∅ := by cases op <;> exact hexh₁
    obtain ⟨hd₂, _, _⟩ := hmc_clean hex₂ hmc₂ hd_after hatk_after hexh_after
    refine ⟨tr₁, s_mid, hex₁, hmc₁, hnm_a, hnex_a, hop_en, ?_⟩
    intro v hdv hnm_v
    have hvm_end : v ∈ s_end.moved := by
      rcases hgoal with ⟨e, hed, _⟩ | ⟨hm, _⟩
      · simp [hd₂] at hed
      · exact hm v hdv
    -- Walk along `hex₂` to find the step where `v` moves.
    have hnm_after : v ∉ (apply I s_mid op.toAct).moved := by cases op <;> exact hnm_v
    suffices ∀ {tr s₀ s₁}, Exec I tr s₀ s₁ → (∀ a ∈ tr, isMoveCombatAct a) →
        s₀.dead = ∅ →
        s₀.terrains = opTerrainsAfter I op → s₀.blockades = opBlockadesAfter I op →
        v ∉ s₀.moved → v ∈ s₁.moved → CanReachAfterOp I op v from
      this hex₂ hmc₂ hd_after ht_after hb_after hnm_after hvm_end
    intro tr s₀ s₁ hex hmc hd₀ ht₀ hb₀ hv0 hv1
    induction hex with
    | nil => exact absurd hv1 hv0
    | @cons s s' a as ha _ ih =>
      have ha_mc := hmc a (List.mem_cons_self ..)
      have hmc_r := fun x hx => hmc x (List.mem_cons_of_mem _ hx)
      cases a with
      | move w =>
        by_cases hvw : v = w
        · subst hvw
          simpa [CanReachAfterOp, hd₀, ht₀, hb₀] using ha.2.2.2.2.1
        · exact ih hmc_r hd₀ ht₀ hb₀ (by simp [apply, hvw, hv0]) hv1
      | cycle S =>
        by_cases hvS : v ∈ S
        · simpa [CanReachAfterOp, hd₀, ht₀, hb₀] using (ha.2.1 v hvS).2.2.2.2
        · exact ih hmc_r hd₀ ht₀ hb₀ (by simp [apply, hv0, hvS]) hv1
      | atk _ e => exact absurd ha.2.2.2.2.2.1 (by simp [hnokill e])
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
  · rintro ⟨tr₁, s_mid, hex₁, hmc₁, hnm_a, hnex_a, hop_en, hreach⟩
    have hi_mid := basicInv_exec (basicInv_start I) hex₁
    obtain ⟨ht₁, hb₁⟩ := moveCombat_preserves_geometry hex₁ hmc₁
    obtain ⟨hd₁, hatk₁, hexh₁⟩ := hmc_clean hex₁ hmc₁ rfl rfl rfl
    obtain ⟨ht_after, hb_after⟩ := hop_geom s_mid ht₁ hb₁
    let s_after := apply I s_mid op.toAct
    have hi_after : BasicInv I s_after := basicInv_apply hi_mid hop_en
    have hd_after : s_after.dead = ∅ := by cases op <;> exact hd₁
    have hatk_after : s_after.attacked = ∅ := by cases op <;> exact hatk₁
    have hexh_after : s_after.exhausted = ∅ := by cases op <;> exact hexh₁
    have hm_after : s_after.moved = s_mid.moved := by cases op <;> rfl
    have hreach_after : ∀ v, I.dest v ≠ I.orig v → v ∉ s_after.moved →
        CanReach I v ∅ s_after.terrains s_after.blockades (I.orig v) (I.dest v) := by
      intro v hdv hnm
      rw [ht_after, hb_after]
      exact hreach v hdv (by simpa [hm_after] using hnm)
    obtain ⟨tr₂, s_end, hex₂, hmc₂, hg₂⟩ :=
      finish_remaining_movers_static I hinj hnokill s_after hi_after hd_after hatk_after hexh_after hreach_after
    exact ⟨tr₁, tr₂, s_mid, s_end, hex₁, hmc₁, hnm_a, hnex_a, hop_en, hex₂, hmc₂, hg₂⟩

/-- Safe pre-act actions that avoid moving anchor `u_a` and avoid landing on `h_p`. -/
def isSafePreAct (I : TerrainTurnInst U E H) (u_a : U) (h_p : H) : TAct U E H → Prop
  | .move v => v ≠ u_a ∧ I.dest v ≠ h_p
  | .cycle S => u_a ∉ S ∧ ∀ w ∈ S, I.dest w ≠ h_p
  | _ => False

theorem isSafePreAct_isMoveCombat {I : TerrainTurnInst U E H} {u_a : U} {h_p : H} {a : TAct U E H}
    (hs : isSafePreAct I u_a h_p a) : isMoveCombatAct a := by
  cases a with
  | move _ | cycle _ => exact trivial
  | atk _ _ | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim hs

/-- **Theorem F2b' (`single_pre_act_greedy_fixpoint_iff` — `O(|U|·|H|)` greedy fixpoint completeness).**
Let `s_max` be ANY state reached from `start I` by greedily executing safe pre-act moves/cycles
(avoiding `u_a` and `{w | I.dest w = op.hex}`) until fixpoint (no safe pre-act move/cycle remains
enabled). Then `s_max.moved` contains `s_mid.moved` for EVERY valid pre-act prefix `tr₁`, so
`SinglePreActInterleaving I op u_a` holds **if and only if** `op` is enabled at `s_max` and every
remaining mover `v ∉ s_max.moved` satisfies `CanReachAfterOp I op v`! -/
theorem single_pre_act_greedy_fixpoint_iff
    (I : TerrainTurnInst U E H)
    (hinj : Function.Injective I.dest)
    (hnokill : ∀ e, I.kill e = false)
    (op : PlacementOp U E H) (u_a : U)
    (hanc_op : match op with | .terrain _ (.friendly u) _ => u = u_a | .blockade u _ => u = u_a | _ => False)
    (tr_max : List (TAct U E H)) (s_max : TerrainSt U E H)
    (hex_max : Exec I tr_max (start I) s_max)
    (hsafe_max : ∀ a ∈ tr_max, isSafePreAct I u_a op.hex a)
    (hfix : ∀ a, isSafePreAct I u_a op.hex a → ¬ enabled I s_max a) :
    SinglePreActInterleaving I op u_a ↔
      enabled I s_max op.toAct ∧
      (∀ v, I.dest v ≠ I.orig v → v ∉ s_max.moved → CanReachAfterOp I op v) := by
  have hmc_max : ∀ a ∈ tr_max, isMoveCombatAct a := fun a ha => isSafePreAct_isMoveCombat (hsafe_max a ha)
  have hi_max := basicInv_exec (basicInv_start I) hex_max
  obtain ⟨ht_max, hb_max⟩ := moveCombat_preserves_geometry hex_max hmc_max
  -- Safe actions never move `u_a`, never land on `op.hex`, never attack, never exhaust, and never kill.
  have hsafe_inv : ∀ {tr s₀ s₁}, Exec I tr s₀ s₁ → (∀ a ∈ tr, isSafePreAct I u_a op.hex a) →
      u_a ∉ s₀.moved → s₀.dead = ∅ → s₀.attacked = ∅ → s₀.exhausted = ∅ →
      (∀ w ∈ s₀.moved, I.dest w ≠ op.hex) →
      u_a ∉ s₁.moved ∧ s₁.dead = ∅ ∧ s₁.attacked = ∅ ∧ s₁.exhausted = ∅ ∧
      (∀ w ∈ s₁.moved, I.dest w ≠ op.hex) := by
    intro tr s₀ s₁ hex hs hua hd hatk hexh hnohp
    induction hex with
    | nil => exact ⟨hua, hd, hatk, hexh, hnohp⟩
    | @cons s s' a as ha _ ih =>
      have hsa := hs a (List.mem_cons_self ..)
      have hsr := fun x hx => hs x (List.mem_cons_of_mem _ hx)
      cases a with
      | move v =>
        obtain ⟨hvu, hvhp⟩ := hsa
        refine ih hsr (by simp [apply, hua, Ne.symm hvu]) hd hatk hexh ?_
        intro w hw
        simp only [apply, mem_insert] at hw
        rcases hw with rfl | hw
        · exact hvhp
        · exact hnohp w hw
      | cycle S =>
        obtain ⟨huaS, hShp⟩ := hsa
        refine ih hsr (by simp [apply, hua, huaS]) hd hatk hexh ?_
        intro w hw
        simp only [apply, mem_union] at hw
        rcases hw with hw | hw
        · exact hnohp w hw
        · exact hShp w hw
      | atk _ _ | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim hsa
  obtain ⟨hua_max, hd_max, hatk_max, hexh_max, hnohp_max⟩ :=
    hsafe_inv hex_max hsafe_max (by simp [start]) rfl rfl rfl (by simp [start])
  rw [single_pre_act_placement_exact_criterion I hinj hnokill op u_a]
  constructor
  · rintro ⟨tr₁, s_mid, hex₁, hmc₁, hnm_a, _, hop_en, hreach⟩
    have hi_mid := basicInv_exec (basicInv_start I) hex₁
    obtain ⟨ht₁, hb₁⟩ := moveCombat_preserves_geometry hex₁ hmc₁
    -- Every unit moved in `tr₁` has `v ≠ u_a` and `I.dest v ≠ op.hex`.
    have hmid_safe_moved : ∀ w ∈ s_mid.moved, w ≠ u_a ∧ I.dest w ≠ op.hex := by
      intro w hwm
      refine ⟨fun heq => hnm_a (heq ▸ hwm), ?_⟩
      have hplain : isEmptyPlain I s_mid op.hex := by cases op <;> exact hop_en.1
      have hposw : s_mid.pos w = I.dest w := hi_mid.pos_moved w hwm
      rw [← hposw]
      exact hplain.2.2.1 w
    -- Key dominance lemma: every unit moved in `tr₁` must already be in `s_max.moved`!
    have hsub : s_mid.moved ⊆ s_max.moved := by
      suffices ∀ {tr s₀ s₁}, Exec I tr s₀ s₁ → (∀ a ∈ tr, isMoveCombatAct a) →
          BasicInv I s₀ → s₀.dead = ∅ → s₀.terrains = I.initTerrains → s₀.blockades = I.initBlockades →
          s₀.moved ⊆ s_max.moved → (∀ w ∈ s₁.moved, w ≠ u_a ∧ I.dest w ≠ op.hex) →
          s₁.moved ⊆ s_max.moved from
        this hex₁ hmc₁ (basicInv_start I) rfl rfl rfl (empty_subset _) hmid_safe_moved
      intro tr s₀ s₁ hex hmc hi₀ hd₀ ht₀ hb₀ hsub₀ hsafe₁
      induction hex with
      | nil => exact hsub₀
      | @cons s s' a as ha hex_r ih =>
        have ha_mc := hmc a (List.mem_cons_self ..)
        have hmc_r := fun x hx => hmc x (List.mem_cons_of_mem _ hx)
        have hmon : ∀ {tr' st st'}, Exec I tr' st st' → (∀ x ∈ tr', isMoveCombatAct x) → st.moved ⊆ st'.moved := by
          intro tr' st st' he hm
          induction he with
          | nil => exact Subset.rfl
          | @cons sa sb x xs _ _ ihe =>
            have hxm := hm x (List.mem_cons_self ..)
            have hsx : sa.moved ⊆ (apply I sa x).moved := by
              cases x with
              | move _ => exact subset_insert _ _
              | cycle _ => exact subset_union_left
              | atk _ _ => exact Subset.rfl
              | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim hxm
            exact hsx.trans (ihe (fun y hy => hm y (List.mem_cons_of_mem _ hy)))
        have hmoved_sub_end : (apply I s a).moved ⊆ s'.moved := hmon hex_r hmc_r
        cases a with
        | move v =>
          have hv_end : v ∈ s'.moved := hmoved_sub_end (mem_insert_self v _)
          obtain ⟨hvu, hvhp⟩ := hsafe₁ v hv_end
          have hv_in_max : v ∈ s_max.moved := by
            by_contra hv_nm
            apply hfix (.move v) ⟨hvu, hvhp⟩
            refine ⟨ha.1, hv_nm, by simp [hatk_max], by simp [hexh_max],
              by simpa [hd_max, ht_max, hb_max, hd₀, ht₀, hb₀, start] using ha.2.2.2.2.1, ?_⟩
            intro w
            by_cases hwm : w ∈ s_max.moved
            · rw [hi_max.pos_moved w hwm]
              exact fun heq => hv_nm (hinj heq ▸ hwm)
            · rw [hi_max.pos_unmoved w hwm]
              have hwnm_s : w ∉ s.moved := fun h => hwm (hsub₀ h)
              have hpos_s : s.pos w = I.orig w := hi₀.pos_unmoved w hwnm_s
              rw [← hpos_s]
              exact ha.2.2.2.2.2 w
          exact ih hmc_r (basicInv_apply hi₀ ha) hd₀ ht₀ hb₀ (insert_subset hv_in_max hsub₀) hsafe₁
        | cycle S =>
          have hS_end : S ⊆ s'.moved := fun w hw => hmoved_sub_end (mem_union_right _ hw)
          have hS_in_max : S ⊆ s_max.moved := by
            let S' := S.filter (fun w => w ∉ s_max.moved)
            by_contra hnot
            have hS'ne : S'.Nonempty := by
              rw [Finset.not_subset] at hnot
              rcases hnot with ⟨w, hwS, hwnm⟩
              exact ⟨w, mem_filter.2 ⟨hwS, hwnm⟩⟩
            by_cases hex_out : ∃ w ∈ S', ∀ z, s_max.pos z ≠ I.dest w
            · obtain ⟨w, hwS', hvac⟩ := hex_out
              have hwS : w ∈ S := (mem_filter.1 hwS').1
              have hwnm : w ∉ s_max.moved := (mem_filter.1 hwS').2
              obtain ⟨hwu, hwhp⟩ := hsafe₁ w (hS_end hwS)
              obtain ⟨hdw, _, _, _, hrw⟩ := ha.2.1 w hwS
              exact hfix (.move w) ⟨hwu, hwhp⟩
                ⟨hdw, hwnm, by simp [hatk_max], by simp [hexh_max],
                 by simpa [hd_max, ht_max, hb_max, hd₀, ht₀, hb₀, start] using hrw, hvac⟩
            · push Not at hex_out
              -- Every `w ∈ S'` has `I.dest w` occupied in `s_max` by some `z ∈ S'` -> `.cycle S'` is enabled!
              have hring' : ∀ w ∈ S', ∃ z ∈ S', I.dest w = I.orig z := by
                intro w hwS'
                have hwS : w ∈ S := (mem_filter.1 hwS').1
                obtain ⟨z, hzS, heq⟩ := ha.2.2.1 w hwS
                have hznm : z ∉ s_max.moved := by
                  intro hzm
                  obtain ⟨q, hposq⟩ := hex_out w hwS'
                  by_cases hqm : q ∈ s_max.moved
                  · rw [hi_max.pos_moved q hqm] at hposq
                    exact (mem_filter.1 hwS').2 (hinj hposq ▸ hqm)
                  · rw [hi_max.pos_unmoved q hqm] at hposq
                    have hqz : q = z := I.orig_inj (hposq.trans heq)
                    exact hqm (hqz ▸ hzm)
                exact ⟨z, mem_filter.2 ⟨hzS, hznm⟩, heq⟩
              have hsafeS' : isSafePreAct I u_a op.hex (.cycle S') :=
                ⟨fun hua => (hsafe₁ u_a (hS_end (mem_filter.1 hua).1)).1 rfl,
                 fun w hw => (hsafe₁ w (hS_end (mem_filter.1 hw).1)).2⟩
              apply hfix (.cycle S') hsafeS'
              refine ⟨hS'ne, fun w hwS' => ?_, hring', fun v₁ _ v₂ _ h => hinj h⟩
              have hwS : w ∈ S := (mem_filter.1 hwS').1
              have hwnm : w ∉ s_max.moved := (mem_filter.1 hwS').2
              obtain ⟨hdw, _, _, _, hrw⟩ := ha.2.1 w hwS
              exact ⟨hdw, hwnm, by simp [hatk_max], by simp [hexh_max],
                by simpa [hd_max, ht_max, hb_max, hd₀, ht₀, hb₀, start] using hrw⟩
          exact ih hmc_r (basicInv_apply hi₀ ha) hd₀ ht₀ hb₀ (union_subset hsub₀ hS_in_max) hsafe₁
        | atk _ e => exact absurd ha.2.2.2.2.2.1 (by simp [hnokill e])
        | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
    -- Now transfer `enabled I s_mid op.toAct` and `hreach` from `s_mid` to `s_max`!
    have hplain_max : isEmptyPlain I s_max op.hex := by
      have hplain_mid : isEmptyPlain I s_mid op.hex := by cases op <;> exact hop_en.1
      refine ⟨hplain_mid.1, hplain_mid.2.1, ?_, ?_, ?_⟩
      · intro w
        by_cases hwm : w ∈ s_max.moved
        · rw [hi_max.pos_moved w hwm]
          exact hnohp_max w hwm
        · rw [hi_max.pos_unmoved w hwm]
          have hwnm_mid : w ∉ s_mid.moved := fun h => hwm (hsub h)
          rw [← hi_mid.pos_unmoved w hwnm_mid]
          exact hplain_mid.2.2.1 w
      · intro e _
        exact hplain_mid.2.2.2.1 e (by
          intro hed
          have := hi_mid.dead_sub hed
          simp [killedT, hnokill e] at this)
      · simpa [ht_max, ht₁] using hplain_mid.2.2.2.2
    have hop_en_max : enabled I s_max op.toAct := by
      cases op with
      | terrain τ a h =>
        cases a with
        | friendly u =>
          simp only at hanc_op; subst hanc_op
          refine ⟨hplain_max, by simp [hexh_max], ?_⟩
          rw [hi_max.pos_unmoved u hua_max]
          have hpos_mid : s_mid.pos u = I.orig u := hi_mid.pos_unmoved u hnm_a
          simpa [hpos_mid] using hop_en.2.2
        | enemy _ => exact False.elim hanc_op
      | blockade u h =>
        simp only at hanc_op; subst hanc_op
        refine ⟨hplain_max, by simpa [hb_max, hb₁] using hop_en.2.1, by simp [hexh_max], ?_⟩
        rw [hi_max.pos_unmoved u hua_max]
        have hpos_mid : s_mid.pos u = I.orig u := hi_mid.pos_unmoved u hnm_a
        simpa [hpos_mid] using hop_en.2.2.2
    exact ⟨hop_en_max, fun v hdv hnm => hreach v hdv (fun hvm => hnm (hsub hvm))⟩
  · rintro ⟨hop_en_max, hreach_max⟩
    exact ⟨tr_max, s_max, hex_max, hmc_max, hua_max, by simp [hexh_max], hop_en_max, hreach_max⟩

/-! ### Theorem F2c: Multi-Placement NP-Hardness (Unbounded `k = 2n + 1` Pre-Act Placements) -/

/-- A CNF formula with `n` variables and `m` clauses (literal `(i, true)` = `x_i`, `(i, false)` = `¬x_i`). -/
abbrev CNFFormula (n m : ℕ) := Fin m → List (Fin n × Bool)

/-- Satisfiability of a CNF formula. -/
def CNFSat {n m : ℕ} (φ : CNFFormula n m) : Prop :=
  ∃ α : Fin n → Bool, ∀ c : Fin m, ∃ l ∈ φ c, l.2 = α l.1

/-- Friendly units in the CNF-SAT reduction (`|U| = 2n + 2m + 2`). -/
inductive SatUnit (n m : ℕ)
  | anchor (i : Fin n) (b : Bool)
  | aMid
  | uBlock
  | relay (c : Fin m)
  | clauseUnit (c : Fin m)
  deriving DecidableEq

/-- Board hexes in the CNF-SAT reduction (`|H| = 7n + 2m + 6 + 4mn`, strictly polynomial in `n, m`).
Every anchor moves away from its initial hex to a destination non-adjacent to its blockade target
(`.litAnchor i b → .litAnchorDest i b`, `.midAnchorOrig → .midAnchorDest`), and `.relay 0` moves
to `.midGate` (non-adjacent to `.mid`), so the reduction relies ZERO on `exhausted` or `lumbering`
and holds under exact `game.py` rules! -/
inductive SatHex (n m : ℕ)
  | mid
  | midAnchorOrig
  | midAnchorDest
  | midGate
  | blockBuf
  | blockDest
  | enemy (i : Fin n)
  | lit (i : Fin n) (b : Bool)
  | litAnchor (i : Fin n) (b : Bool)
  | litAnchorDest (i : Fin n) (b : Bool)
  | relay (c : Fin m)
  | clauseOrig (c : Fin m)
  | buf1 (c : Fin m) (i : Fin n) (b : Bool)
  | buf2 (c : Fin m) (i : Fin n) (b : Bool)
  deriving DecidableEq

instance (n m : ℕ) : Fintype (SatUnit n m) :=
  Fintype.ofEquiv ((Fin n × Bool) ⊕ (Fin 2 ⊕ (Fin m ⊕ Fin m)))
    { toFun := fun
        | .inl (i, b) => .anchor i b
        | .inr (.inl 0) => .aMid
        | .inr (.inl 1) => .uBlock
        | .inr (.inr (.inl c)) => .relay c
        | .inr (.inr (.inr c)) => .clauseUnit c
      invFun := fun
        | .anchor i b => .inl (i, b)
        | .aMid => .inr (.inl 0)
        | .uBlock => .inr (.inl 1)
        | .relay c => .inr (.inr (.inl c))
        | .clauseUnit c => .inr (.inr (.inr c))
      left_inv := by
        rintro (⟨i, b⟩ | ⟨k | c | c⟩)
        · rfl
        · fin_cases k <;> rfl
        · rfl
        · rfl
      right_inv := by intro u; cases u <;> rfl }

instance (n m : ℕ) : Fintype (SatHex n m) :=
  Fintype.ofEquiv
    (Fin 6 ⊕ Fin n ⊕ (Fin n × Bool) ⊕ (Fin n × Bool) ⊕ (Fin n × Bool) ⊕ Fin m ⊕ Fin m ⊕
      (Fin m × Fin n × Bool) ⊕ (Fin m × Fin n × Bool))
    { toFun := fun
        | .inl 0 => .mid
        | .inl 1 => .midAnchorOrig
        | .inl 2 => .midAnchorDest
        | .inl 3 => .midGate
        | .inl 4 => .blockBuf
        | .inl 5 => .blockDest
        | .inr (.inl i) => .enemy i
        | .inr (.inr (.inl (i, b))) => .lit i b
        | .inr (.inr (.inr (.inl (i, b)))) => .litAnchor i b
        | .inr (.inr (.inr (.inr (.inl (i, b))))) => .litAnchorDest i b
        | .inr (.inr (.inr (.inr (.inr (.inl c))))) => .relay c
        | .inr (.inr (.inr (.inr (.inr (.inr (.inl c)))))) => .clauseOrig c
        | .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl (c, i, b)))))))) => .buf1 c i b
        | .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (c, i, b)))))))) => .buf2 c i b
      invFun := fun
        | .mid => .inl 0
        | .midAnchorOrig => .inl 1
        | .midAnchorDest => .inl 2
        | .midGate => .inl 3
        | .blockBuf => .inl 4
        | .blockDest => .inl 5
        | .enemy i => .inr (.inl i)
        | .lit i b => .inr (.inr (.inl (i, b)))
        | .litAnchor i b => .inr (.inr (.inr (.inl (i, b))))
        | .litAnchorDest i b => .inr (.inr (.inr (.inr (.inl (i, b)))))
        | .relay c => .inr (.inr (.inr (.inr (.inr (.inl c)))))
        | .clauseOrig c => .inr (.inr (.inr (.inr (.inr (.inr (.inl c))))))
        | .buf1 c i b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl (c, i, b))))))))
        | .buf2 c i b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (c, i, b))))))))
      left_inv := by
        rintro (k | i | ⟨i, b⟩ | ⟨i, b⟩ | ⟨i, b⟩ | c | c | ⟨c, i, b⟩ | ⟨c, i, b⟩)
        · fin_cases k <;> rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
      right_inv := by intro h; cases h <;> rfl }

/-- Directed edges in the CNF-SAT reduction graph (symmetrized by `satAdj`). -/
def satEdge {n m : ℕ} (φ : CNFFormula n m) : SatHex n m → SatHex n m → Bool
  | .mid, .midAnchorOrig => true
  | .midAnchorOrig, .midAnchorDest => true
  | .mid, .enemy i => decide (i.val = 0)
  | .mid, .blockBuf => decide (n = 0)
  | .enemy i, .enemy j => decide (i.val + 1 = j.val)
  | .enemy i, .blockBuf => decide (i.val + 1 = n)
  | .blockBuf, .blockDest => true
  | .lit i b, .litAnchor i' b' => decide (i = i' ∧ b = b')
  | .litAnchor i b, .litAnchorDest i' b' => decide (i = i' ∧ b = b')
  | .relay c, .midGate => decide (c.val = 0)
  | .relay c, .clauseOrig c' => decide (c'.val + 1 = c.val)
  | .clauseOrig c, .buf1 c' i b => decide (c = c' ∧ (i, b) ∈ φ c)
  | .buf1 c i b, .lit i' b' => decide (i = i' ∧ b = b' ∧ (i, b) ∈ φ c)
  | .lit i b, .buf2 c i' b' => decide (i = i' ∧ b = b' ∧ (i, b) ∈ φ c)
  | .buf2 c i b, .relay c' => decide (c = c' ∧ (i, b) ∈ φ c)
  | _, _ => false

/-- Symmetric adjacency relation for the CNF-SAT reduction board. -/
def satAdj {n m : ℕ} (φ : CNFFormula n m) (a b : SatHex n m) : Bool :=
  satEdge φ a b || satEdge φ b a

def satOrig {n m : ℕ} : SatUnit n m → SatHex n m
  | .anchor i b => .litAnchor i b
  | .aMid => .midAnchorOrig
  | .uBlock => .mid
  | .relay c => .relay c
  | .clauseUnit c => .clauseOrig c

def satDest {n m : ℕ} : SatUnit n m → SatHex n m
  | .anchor i b => .litAnchorDest i b
  | .aMid => .midAnchorDest
  | .uBlock => .blockDest
  | .relay c =>
      if h : c.val = 0 then .midGate
      else .clauseOrig ⟨c.val - 1, by omega⟩
  | .clauseUnit c => .relay c

def satEnemyHex {n m : ℕ} : Option (Fin n) → SatHex n m
  | some i => .enemy i
  | none => .midGate

/-- Polynomial-size `TerrainTurnInst` encoding a CNF formula `φ` under exact `game.py` rules
(zero `lumbering`, zero `exhausted` reliance: every anchor moves away from its blockade target to
a non-adjacent hex before attacking!). -/
def encodeSAT {n m : ℕ} (φ : CNFFormula n m) :
    TerrainTurnInst (SatUnit n m) (Option (Fin n)) (SatHex n m) where
  adj := satAdj φ
  water := ∅
  graveyards := ∅
  initTerrains := fun _ => none
  initBlockades := ∅
  orig := satOrig
  orig_inj := by
    intro u v h
    cases u <;> cases v <;> simp [satOrig] at h <;> simp_all
  dest := satDest
  eh := satEnemyHex
  orig_ne_eh := by intro u e; cases u <;> cases e <;> simp [satOrig, satEnemyHex]
  stats := fun
    | .anchor _ _ => ⟨2, 1, false, false, 1⟩
    | .aMid => ⟨2, 1, false, false, 1⟩
    | .uBlock => ⟨2, n + 2, false, false, 1⟩
    | .relay _ => ⟨2, 1, false, false, 1⟩
    | .clauseUnit _ => ⟨2, 4, false, false, 1⟩
  lumbering := fun _ => false
  dmg := fun u h e =>
    match u, e with
    | .anchor i b, some e' => if i = e' ∧ h = .litAnchorDest i b then 1 else 0
    | .aMid, none => if h = .midAnchorDest then 1 else 0
    | _, _ => 0
  hp := fun _ => 1
  hp_pos := fun _ => Nat.one_pos
  kill := fun _ => true
  necro := fun _ => false

/-- The `k = 2n + 1` required blockade placements in `encodeSAT φ`:
`mid` plus every literal hex `lit i b`. -/
def satRequiredOps (n m : ℕ) : List (PlacementOp (SatUnit n m) (Option (Fin n)) (SatHex n m)) :=
  .blockade .aMid .mid ::
    ((List.finRange n).flatMap fun i =>
      [.blockade (.anchor i true) (.lit i true), .blockade (.anchor i false) (.lit i false)])

/-- Multi-placement feasibility for `encodeSAT φ` (with unbounded `k = 2n + 1` placements). -/
def MultiPreActPlacementFeasible {n m : ℕ} (φ : CNFFormula n m) : Prop :=
  Reach (encodeSAT φ) (fullGoal (encodeSAT φ) (satRequiredOps n m)) (start (encodeSAT φ))

-- Helper lemmas for `encodeSAT φ`:

private def isRightOfEnemy {n m : ℕ} (k : Fin n) : SatHex n m → Prop
  | .blockDest => True
  | .blockBuf => True
  | .enemy j => k.val < j.val
  | _ => False

private theorem sat_no_jump_to_right {n m : ℕ} (φ : CNFFormula n m) (k : Fin n)
    {a b : SatHex n m} (hadj : satAdj φ a b = true)
    (hna : ¬ isRightOfEnemy k a) (hneq : a ≠ .enemy k) :
    ¬ isRightOfEnemy k b := by
  intro hb
  unfold satAdj at hadj
  rw [Bool.or_eq_true] at hadj
  cases b with
  | blockDest =>
    cases a <;> simp [satEdge, isRightOfEnemy] at hadj hna
  | blockBuf =>
    cases a with
    | mid =>
      simp [satEdge] at hadj
      have := k.isLt
      omega
    | enemy j =>
      simp [satEdge] at hadj
      simp [isRightOfEnemy] at hna
      have hjk : j.val ≠ k.val := fun h => hneq (congrArg SatHex.enemy (Fin.ext h))
      omega
    | blockDest => exact hna trivial
    | _ => simp [satEdge] at hadj
  | enemy j =>
    simp only [isRightOfEnemy] at hb
    cases a with
    | mid =>
      simp [satEdge] at hadj
      have := k.isLt
      omega
    | enemy i =>
      simp [satEdge] at hadj
      simp [isRightOfEnemy] at hna
      have hik : i.val ≠ k.val := fun h => hneq (congrArg SatHex.enemy (Fin.ext h))
      omega
    | blockBuf => exact hna trivial
    | _ => simp [satEdge] at hadj
  | _ => exact False.elim hb

private theorem sat_walk_to_right_visits_enemy {n m : ℕ} (φ : CNFFormula n m) (k : Fin n) :
    ∀ {src : SatHex n m} {p : List (SatHex n m)},
      walkSteps (satAdj φ) src p = true →
      ¬ isRightOfEnemy k src → src ≠ .enemy k →
      isRightOfEnemy k (listLast src p) →
      SatHex.enemy k ∈ p := by
  intro src p
  induction p generalizing src with
  | nil =>
    intro _ hnsrc _ hlast
    exact absurd hlast hnsrc
  | cons h t ih =>
    intro hwalk hnsrc hne hlast
    simp only [walkSteps, Bool.and_eq_true] at hwalk
    by_cases hhk : h = .enemy k
    · exact hhk ▸ List.mem_cons_self ..
    · have hnh : ¬ isRightOfEnemy k h := sat_no_jump_to_right φ k hwalk.1 hnsrc hne
      exact List.mem_cons_of_mem h (ih hwalk.2 hnh hhk hlast)

/-- Every 4-step (or shorter) walk from `.clauseOrig c` to `.relay c` must pass through
`.lit i b` for some literal `(i, b) ∈ φ c`. -/
private theorem sat_clause_path_visits_lit {n m : ℕ} (φ : CNFFormula n m) (c : Fin m)
    {p : List (SatHex n m)} (hlen : p.length ≤ 4)
    (hwalk : walkSteps (satAdj φ) (.clauseOrig c) p = true)
    (hlast : listLast (.clauseOrig c) p = .relay c) :
    ∃ l ∈ φ c, SatHex.lit l.1 l.2 ∈ p := by
  have hadj_clauseOrig : ∀ x, satAdj φ (.clauseOrig c) x = true →
      (∃ c' : Fin m, x = .relay c' ∧ c.val + 1 = c'.val) ∨
      (∃ i b, x = .buf1 c i b ∧ (i, b) ∈ φ c) := by
    intro x hx
    cases x <;> simp [satAdj, satEdge] at hx
    · exact Or.inl ⟨_, rfl, hx⟩
    · rcases hx with ⟨rfl, hmem⟩
      exact Or.inr ⟨_, _, rfl, hmem⟩
  have hadj_relay : ∀ (c' : Fin m) x, satAdj φ (.relay c') x = true →
      (x = .midGate ∧ c'.val = 0) ∨
      (∃ c'' : Fin m, x = .clauseOrig c'' ∧ c''.val + 1 = c'.val) ∨
      (∃ i b, x = .buf2 c' i b ∧ (i, b) ∈ φ c') := by
    intro c' x hx
    cases x <;> simp [satAdj, satEdge] at hx
    · exact Or.inl ⟨rfl, hx⟩
    · exact Or.inr (Or.inl ⟨_, rfl, hx⟩)
    · rcases hx with ⟨rfl, hmem⟩
      exact Or.inr (Or.inr ⟨_, _, rfl, hmem⟩)
  have hadj_buf1 : ∀ (c' : Fin m) (i : Fin n) (b : Bool) x,
      satAdj φ (.buf1 c' i b) x = true →
      (x = .clauseOrig c' ∧ (i, b) ∈ φ c') ∨ (x = .lit i b ∧ (i, b) ∈ φ c') := by
    intro c' i b x hx
    cases x <;> simp [satAdj, satEdge] at hx
    · rcases hx with ⟨rfl, rfl, hmem⟩
      exact Or.inr ⟨rfl, hmem⟩
    · rcases hx with ⟨rfl, hmem⟩
      exact Or.inl ⟨rfl, hmem⟩
  have hadj_buf2 : ∀ (c' : Fin m) (i : Fin n) (b : Bool) x,
      satAdj φ (.buf2 c' i b) x = true →
      (x = .lit i b ∧ (i, b) ∈ φ c') ∨ (x = .relay c' ∧ (i, b) ∈ φ c') := by
    intro c' i b x hx
    cases x <;> simp [satAdj, satEdge] at hx
    · rcases hx with ⟨rfl, rfl, hmem⟩
      exact Or.inl ⟨rfl, hmem⟩
    · rcases hx with ⟨rfl, hmem⟩
      exact Or.inr ⟨rfl, hmem⟩
  match p with
  | [] => simp [listLast] at hlast
  | [x₁] =>
    simp only [walkSteps, Bool.and_true, listLast] at hwalk hlast
    subst hlast
    rcases hadj_clauseOrig (.relay c) hwalk with ⟨c', hceq, hlt⟩ | ⟨_, _, hbad, _⟩
    · injection hceq with hceq'; subst hceq'; omega
    · cases hbad
  | [x₁, x₂] =>
    simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast] at hwalk hlast
    subst hlast
    rcases hadj_clauseOrig x₁ hwalk.1 with ⟨c', rfl, hlt⟩ | ⟨i, b, rfl, hmem⟩
    · rcases hadj_relay c' (.relay c) hwalk.2 with ⟨hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ <;> cases hbad
    · rcases hadj_buf1 c i b (.relay c) hwalk.2 with ⟨hbad, _⟩ | ⟨hbad, _⟩ <;> cases hbad
  | [x₁, x₂, x₃] =>
    simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast] at hwalk hlast
    subst hlast
    obtain ⟨h1, h2, h3⟩ := hwalk
    rcases hadj_clauseOrig x₁ h1 with ⟨c', rfl, hlt⟩ | ⟨i, b, rfl, hmem⟩
    · rcases hadj_relay c' x₂ h2 with ⟨rfl, hc'0⟩ | ⟨c'', rfl, hc''⟩ | ⟨i, b, rfl, _⟩
      · omega
      · have hcc : c'' = c := Fin.ext (by omega)
        rw [hcc] at h3
        rcases hadj_clauseOrig (.relay c) h3 with ⟨c₃, hceq, hlt'⟩ | ⟨_, _, hbad, _⟩
        · injection hceq with hceq'; subst hceq'; omega
        · cases hbad
      · rcases hadj_buf2 c' i b (.relay c) h3 with ⟨hbad, _⟩ | ⟨hceq, _⟩
        · cases hbad
        · injection hceq with hceq'; subst hceq'; omega
    · rcases hadj_buf1 c i b x₂ h2 with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · rcases hadj_clauseOrig (.relay c) h3 with ⟨c', hceq, hlt⟩ | ⟨_, _, hbad, _⟩
        · injection hceq with hceq'; subst hceq'; omega
        · cases hbad
      · exact ⟨(i, b), hmem, by simp⟩
  | [x₁, x₂, x₃, x₄] =>
    simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast] at hwalk hlast
    subst hlast
    obtain ⟨h1, h2, h3, h4⟩ := hwalk
    rcases hadj_clauseOrig x₁ h1 with ⟨c', rfl, hlt⟩ | ⟨i, b, rfl, hmem⟩
    · rcases hadj_relay c' x₂ h2 with ⟨rfl, hc'0⟩ | ⟨c'', rfl, hc''⟩ | ⟨i, b, rfl, _⟩
      · omega
      · have hcc : c'' = c := Fin.ext (by omega)
        rw [hcc] at h3
        rcases hadj_clauseOrig x₃ h3 with ⟨c₃, rfl, _⟩ | ⟨i, b, rfl, _⟩
        · rcases hadj_relay c₃ (.relay c) h4 with ⟨hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ <;> cases hbad
        · rcases hadj_buf1 c i b (.relay c) h4 with ⟨hbad, _⟩ | ⟨hbad, _⟩ <;> cases hbad
      · rcases hadj_buf2 c' i b x₃ h3 with ⟨rfl, _⟩ | ⟨rfl, _⟩
        · simp [satAdj, satEdge] at h4
        · rcases hadj_relay c' (.relay c) h4 with ⟨hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ <;> cases hbad
    · rcases hadj_buf1 c i b x₂ h2 with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · rcases hadj_clauseOrig x₃ h3 with ⟨c', rfl, _⟩ | ⟨i', b', rfl, _⟩
        · rcases hadj_relay c' (.relay c) h4 with ⟨hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ <;> cases hbad
        · rcases hadj_buf1 c i' b' (.relay c) h4 with ⟨hbad, _⟩ | ⟨hbad, _⟩ <;> cases hbad
      · exact ⟨(i, b), hmem, by simp⟩
  | _ :: _ :: _ :: _ :: _ :: _ =>
    simp at hlen

/-- Build the corridor path `[enemy 0, ..., enemy (n-1), blockBuf, blockDest]` for `uBlock`. -/
private def satCorridorPath (n m : ℕ) : List (SatHex n m) :=
  (List.finRange n).map SatHex.enemy ++ [.blockBuf, .blockDest]

private theorem satCorridorPath_len (n m : ℕ) : (satCorridorPath n m).length = n + 2 := by
  simp [satCorridorPath]

private theorem satCorridorPath_last (n m : ℕ) :
    listLast (.mid : SatHex n m) (satCorridorPath n m) = .blockDest := by
  simp [satCorridorPath, listLast_append, listLast]

private theorem walkSteps_enemies {n m : ℕ} (φ : CNFFormula n m) :
    ∀ (k : ℕ) (hk : k ≤ n) (hpos : 0 < k),
      walkSteps (satAdj φ) (.mid : SatHex n m)
        ((List.finRange k).map fun j => SatHex.enemy ⟨j.val, by omega⟩) = true ∧
      listLast (.mid : SatHex n m)
        ((List.finRange k).map fun j => SatHex.enemy ⟨j.val, by omega⟩) =
          .enemy ⟨k - 1, by omega⟩ := by
  intro k
  induction k with
  | zero => intro _ hpos; omega
  | succ k ih =>
    intro hk _
    cases k with
    | zero =>
      simp [List.finRange_succ, walkSteps, listLast, satAdj, satEdge]
    | succ k' =>
      have hsplit : (List.finRange (k' + 2)).map (fun j : Fin (k' + 2) => SatHex.enemy (m := m) ⟨j.val, Nat.lt_of_lt_of_le j.isLt hk⟩) =
          (List.finRange (k' + 1)).map (fun j : Fin (k' + 1) => SatHex.enemy (m := m) ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_of_succ_le hk)⟩) ++
            [SatHex.enemy (m := m) ⟨k' + 1, hk⟩] := by
        rw [List.finRange_succ_last, List.map_append, List.map_map, List.map_singleton]
        rfl
      rw [hsplit, walkSteps_append, listLast_append]
      obtain ⟨hw, hl⟩ := ih (Nat.le_of_succ_le hk) (Nat.succ_pos k')
      rw [hw, hl]
      refine ⟨?_, rfl⟩
      simp [walkSteps, satAdj, satEdge]

private theorem satCorridorPath_walk {n m : ℕ} (φ : CNFFormula n m) :
    walkSteps (satAdj φ) (.mid : SatHex n m) (satCorridorPath n m) = true := by
  unfold satCorridorPath
  rw [walkSteps_append]
  cases n with
  | zero =>
    simp [walkSteps, listLast, satAdj, satEdge]
  | succ n' =>
    have hmap : (List.finRange (n' + 1)).map (SatHex.enemy (m := m)) =
        (List.finRange (n' + 1)).map (fun j : Fin (n' + 1) => SatHex.enemy (m := m) ⟨j.val, j.isLt⟩) := rfl
    rw [hmap]
    obtain ⟨hw, hl⟩ := walkSteps_enemies (m := m) φ (n' + 1) (le_refl _) (Nat.succ_pos _)
    rw [hw, hl]
    simp [walkSteps, satAdj, satEdge]

-- Small, fast structural lemmas on `satOrig`, `satDest`, `satAdj` (avoiding giant local contexts).

private theorem satOrig_ne_lit {n m : ℕ} (u : SatUnit n m) (i : Fin n) (b : Bool) :
    satOrig u ≠ .lit i b := by cases u <;> simp [satOrig]

private theorem satDest_ne_lit {n m : ℕ} (u : SatUnit n m) (i : Fin n) (b : Bool) :
    satDest u ≠ .lit i b := by
  cases u with
  | relay c => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satOrig_ne_buf1 {n m : ℕ} (u : SatUnit n m) (c : Fin m) (i : Fin n) (b : Bool) :
    satOrig u ≠ .buf1 c i b := by cases u <;> simp [satOrig]

private theorem satDest_ne_buf1 {n m : ℕ} (u : SatUnit n m) (c : Fin m) (i : Fin n) (b : Bool) :
    satDest u ≠ .buf1 c i b := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satOrig_ne_buf2 {n m : ℕ} (u : SatUnit n m) (c : Fin m) (i : Fin n) (b : Bool) :
    satOrig u ≠ .buf2 c i b := by cases u <;> simp [satOrig]

private theorem satDest_ne_buf2 {n m : ℕ} (u : SatUnit n m) (c : Fin m) (i : Fin n) (b : Bool) :
    satDest u ≠ .buf2 c i b := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satOrig_ne_blockBuf {n m : ℕ} (u : SatUnit n m) :
    satOrig u ≠ .blockBuf := by cases u <;> simp [satOrig]

private theorem satDest_ne_blockBuf {n m : ℕ} (u : SatUnit n m) :
    satDest u ≠ .blockBuf := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satDest_ne_enemy {n m : ℕ} (u : SatUnit n m) (i : Fin n) :
    satDest u ≠ .enemy i := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satDest_ne_litAnchor {n m : ℕ} (u : SatUnit n m) (i : Fin n) (b : Bool) :
    satDest u ≠ .litAnchor i b := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satDest_ne_midAnchorOrig {n m : ℕ} (u : SatUnit n m) :
    satDest u ≠ .midAnchorOrig := by
  cases u with
  | relay c' => simp only [satDest]; split_ifs <;> simp
  | _ => simp [satDest]

private theorem satAdj_lit_cases {n m : ℕ} (φ : CNFFormula n m) (i : Fin n) (b : Bool)
    (x : SatHex n m) (hx : satAdj φ x (.lit i b) = true) :
    x = .litAnchor i b ∨ (∃ c, x = .buf1 c i b) ∨ (∃ c, x = .buf2 c i b) := by
  cases x <;> simp [satAdj, satEdge] at hx
  · exact Or.inl (by rw [hx.1, hx.2])
  · exact Or.inr (Or.inl ⟨_, by rw [hx.1, hx.2.1]⟩)
  · exact Or.inr (Or.inr ⟨_, by rw [hx.1, hx.2.1]⟩)

private theorem satAdj_mid_cases {n m : ℕ} (φ : CNFFormula n m)
    (x : SatHex n m) (hx : satAdj φ x .mid = true) :
    x = .midAnchorOrig ∨ x = .blockBuf ∨ (∃ i : Fin n, x = .enemy i) := by
  cases x <;> simp [satAdj, satEdge] at hx
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr ⟨_, rfl⟩)

private theorem sat_exec_mono {n m : ℕ} (φ : CNFFormula n m)
    {t : List (TAct (SatUnit n m) (Option (Fin n)) (SatHex n m))}
    {s₀ s₁ : TerrainSt (SatUnit n m) (Option (Fin n)) (SatHex n m)}
    (h : Exec (encodeSAT φ) t s₀ s₁) :
    s₀.dead ⊆ s₁.dead ∧ s₀.moved ⊆ s₁.moved ∧ s₀.blockades ⊆ s₁.blockades := by
  induction h with
  | nil => exact ⟨Subset.rfl, Subset.rfl, Subset.rfl⟩
  | @cons s s' a as ha _ ih =>
    have hstep : s.dead ⊆ (apply (encodeSAT φ) s a).dead ∧ s.moved ⊆ (apply (encodeSAT φ) s a).moved ∧
        s.blockades ⊆ (apply (encodeSAT φ) s a).blockades := by
      cases a with
      | move _ => exact ⟨Subset.rfl, subset_insert _ _, Subset.rfl⟩
      | cycle _ => exact ⟨Subset.rfl, subset_union_left, Subset.rfl⟩
      | atk _ _ =>
        refine ⟨?_, Subset.rfl, Subset.rfl⟩
        simp only [apply]; split_ifs
        · exact subset_insert _ _
        · exact Subset.rfl
      | normalize _ | placeTerrain _ _ _ => exact ⟨Subset.rfl, Subset.rfl, Subset.rfl⟩
      | placeBlockade _ _ => exact ⟨Subset.rfl, Subset.rfl, subset_insert _ _⟩
    exact ⟨hstep.1.trans ih.1, hstep.2.1.trans ih.2.1, hstep.2.2.trans ih.2.2⟩

private theorem encodeSAT_forward_phase1 {n m : ℕ} (φ : CNFFormula n m) (α : Fin n → Bool) :
    ∀ (k : ℕ), k ≤ n →
      ∃ tr s, Exec (encodeSAT φ) tr (start (encodeSAT φ)) s ∧
        BasicInv (encodeSAT φ) s ∧
        s.terrains = (fun _ => none) ∧ s.exhausted = ∅ ∧
        (∀ e : Option (Fin n), e ∈ s.dead ↔ ∃ i : Fin n, i.val < k ∧ e = some i) ∧
        (∀ u : SatUnit n m, u ∈ s.moved ↔ ∃ i : Fin n, i.val < k ∧ u = .anchor i (!α i)) ∧
        (∀ u : SatUnit n m, u ∈ s.attacked ↔ ∃ i : Fin n, i.val < k ∧ u = .anchor i (!α i)) ∧
        (∀ h : SatHex n m, h ∈ s.blockades ↔ ∃ i : Fin n, i.val < k ∧ h = .lit i (!α i)) := by
  intro k
  induction k with
  | zero =>
    intro _hk
    exact ⟨[], start (encodeSAT φ), .nil, basicInv_start _, rfl, rfl,
      by intro e; simp [start], by intro u; simp [start], by intro u; simp [start],
      by intro h; simp [start, encodeSAT]⟩
  | succ k ih =>
    intro hk
    obtain ⟨tr, s, hex, his, hterr, hexh, hdead, hmov, hatk, hblk⟩ := ih (Nat.le_of_succ_le hk)
    let i₀ : Fin n := ⟨k, hk⟩
    have hi₀_val : i₀.val = k := rfl
    have hanc_nm : SatUnit.anchor i₀ (!α i₀) ∉ s.moved := by
      rw [hmov]; rintro ⟨i, hi, heq⟩; injection heq with hi' _; subst hi'; omega
    have hanc_na : SatUnit.anchor i₀ (!α i₀) ∉ s.attacked := by
      rw [hatk]; rintro ⟨i, hi, heq⟩; injection heq with hi' _; subst hi'; omega
    have hplain_lit : isEmptyPlain (encodeSAT φ) s (.lit i₀ (!α i₀)) := by
      refine ⟨by simp [encodeSAT], by simp [encodeSAT], ?_, fun e _ => by cases e <;> simp [encodeSAT, satEnemyHex],
        fun τ => by simp [hterr]⟩
      intro u
      by_cases hum : u ∈ s.moved
      · rw [his.pos_moved u hum]; exact satDest_ne_lit u _ _
      · rw [his.pos_unmoved u hum]; exact satOrig_ne_lit u _ _
    have hlit_nb : SatHex.lit i₀ (!α i₀) ∉ s.blockades := by
      rw [hblk]; rintro ⟨i, hi, heq⟩; injection heq with hi' _; subst hi'; omega
    have hplace_en : enabled (encodeSAT φ) s (.placeBlockade (.anchor i₀ (!α i₀)) (.lit i₀ (!α i₀))) :=
      ⟨hplain_lit, hlit_nb, by simp [hexh], by rw [his.pos_unmoved _ hanc_nm]; simp [encodeSAT, satOrig, satAdj, satEdge]⟩
    let s1 := apply (encodeSAT φ) s (.placeBlockade (.anchor i₀ (!α i₀)) (.lit i₀ (!α i₀)))
    have his1 := basicInv_apply his hplace_en
    have hmove_en : enabled (encodeSAT φ) s1 (.move (.anchor i₀ (!α i₀))) := by
      refine ⟨by simp [encodeSAT, satOrig, satDest], hanc_nm, hanc_na, by simp [s1, apply, hexh], ?_, ?_⟩
      · refine ⟨[.litAnchorDest i₀ (!α i₀)], by simp [encodeSAT],
          by simp [encodeSAT, satOrig, walkSteps, satAdj, satEdge], rfl, ?_, ?_, ?_⟩
        · intro h hh; simp only [List.mem_singleton] at hh; subst hh
          refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [s1, apply, hterr] at hτ⟩
          simp only [s1, apply, mem_insert, hblk]
          rintro (h | ⟨_, _, h⟩) <;> cases h
        · intro h hh _ e _; simp only [List.mem_singleton] at hh; subst hh
          cases e <;> simp [encodeSAT, satEnemyHex]
        · intro _ e _; cases e <;> simp [encodeSAT, satEnemyHex, satDest]
      · intro w
        by_cases hwm : w ∈ s.moved
        · rw [his1.pos_moved w hwm]
          rcases (hmov w).1 hwm with ⟨i, hi, rfl⟩
          simp only [encodeSAT, satDest]
          intro heq; injection heq with hi' _; subst hi'; omega
        · rw [his1.pos_unmoved w hwm]; cases w <;> simp [encodeSAT, satOrig, satDest]
    let s2 := apply (encodeSAT φ) s1 (.move (.anchor i₀ (!α i₀)))
    have his2 := basicInv_apply his1 hmove_en
    have hatk_en : enabled (encodeSAT φ) s2 (.atk (.anchor i₀ (!α i₀)) (some i₀)) := by
      refine ⟨hanc_na, by simp [s2, s1, apply, hexh], by simp [encodeSAT],
        fun _ => by simp [s2, s1, apply], ?_, by simp [encodeSAT], ?_⟩
      · change some i₀ ∉ s.dead; rw [hdead]; rintro ⟨i, hi, heq⟩; injection heq with hi'; subst hi'; omega
      · rw [his2.pos_moved _ (by simp [apply])]; simp [encodeSAT, satDest]
    let s3 := apply (encodeSAT φ) s2 (.atk (.anchor i₀ (!α i₀)) (some i₀))
    have hkill_ge : (encodeSAT φ).hp (some i₀) ≤
        s2.acc (some i₀) + (encodeSAT φ).dmg (.anchor i₀ (!α i₀)) (s2.pos (.anchor i₀ (!α i₀))) (some i₀) := by
      rw [his2.pos_moved _ (by simp [apply])]; simp [encodeSAT, satDest]
    refine ⟨tr ++ [.placeBlockade (.anchor i₀ (!α i₀)) (.lit i₀ (!α i₀)),
        .move (.anchor i₀ (!α i₀)), .atk (.anchor i₀ (!α i₀)) (some i₀)],
      s3, hex.append (.cons hplace_en (.cons hmove_en (.cons hatk_en .nil))),
      basicInv_apply his2 hatk_en, hterr, hexh, ?_, ?_, ?_, ?_⟩
    · intro e
      have hs3_dead : s3.dead = insert (some i₀) s.dead := by
        simp only [s3, apply]; exact ite_eq_left_iff.2 fun h => absurd hkill_ge h
      rw [hs3_dead, mem_insert, hdead]
      constructor
      · rintro (rfl | ⟨i, hi, rfl⟩)
        · exact ⟨i₀, by omega, rfl⟩
        · exact ⟨i, by omega, rfl⟩
      · rintro ⟨i, hi, rfl⟩
        by_cases heq : i.val = k
        · have hii₀ : i = i₀ := Fin.ext (by omega)
          subst hii₀; exact Or.inl rfl
        · exact Or.inr ⟨i, by omega, rfl⟩
    · intro u
      simp only [s3, s2, s1, apply, mem_insert, hmov]
      constructor
      · rintro (rfl | ⟨i, hi, rfl⟩)
        · exact ⟨i₀, by omega, rfl⟩
        · exact ⟨i, by omega, rfl⟩
      · rintro ⟨i, hi, rfl⟩
        by_cases heq : i.val = k
        · have hii₀ : i = i₀ := Fin.ext (by omega)
          subst hii₀; exact Or.inl rfl
        · exact Or.inr ⟨i, by omega, rfl⟩
    · intro u
      simp only [s3, s2, s1, apply, mem_insert, hatk]
      constructor
      · rintro (rfl | ⟨i, hi, rfl⟩)
        · exact ⟨i₀, by omega, rfl⟩
        · exact ⟨i, by omega, rfl⟩
      · rintro ⟨i, hi, rfl⟩
        by_cases heq : i.val = k
        · have hii₀ : i = i₀ := Fin.ext (by omega)
          subst hii₀; exact Or.inl rfl
        · exact Or.inr ⟨i, by omega, rfl⟩
    · intro h
      simp only [s3, s2, s1, apply, mem_insert, hblk]
      constructor
      · rintro (rfl | ⟨i, hi, rfl⟩)
        · exact ⟨i₀, by omega, rfl⟩
        · exact ⟨i, by omega, rfl⟩
      · rintro ⟨i, hi, rfl⟩
        by_cases heq : i.val = k
        · have hii₀ : i = i₀ := Fin.ext (by omega)
          subst hii₀; exact Or.inl rfl
        · exact Or.inr ⟨i, by omega, rfl⟩

private theorem encodeSAT_forward_phase2d {n m : ℕ} (φ : CNFFormula n m) (α : Fin n → Bool)
    (hα : ∀ c : Fin m, ∃ l ∈ φ c, l.2 = α l.1)
    (s5 : TerrainSt (SatUnit n m) (Option (Fin n)) (SatHex n m))
    (hdead5 : ∀ e : Option (Fin n), e ∈ s5.dead)
    (hterr5 : s5.terrains = fun _ => none)
    (hexh5 : s5.exhausted = ∅)
    (hblk5 : ∀ h : SatHex n m, h ∈ s5.blockades ↔ h = .mid ∨ ∃ i : Fin n, h = .lit i (!α i))
    (hatk5 : ∀ u : SatUnit n m, u ∈ s5.attacked → u = .aMid ∨ ∃ i : Fin n, u = .anchor i (!α i))
    (hmov5 : ∀ u : SatUnit n m, u ∈ s5.moved ↔ u = .uBlock ∨ u = .aMid ∨ ∃ i : Fin n, u = .anchor i (!α i))
    (his5 : BasicInv (encodeSAT φ) s5) :
    ∀ (k : ℕ), k ≤ m →
      ∃ tr s, Exec (encodeSAT φ) tr s5 s ∧
        s.dead = s5.dead ∧ s.terrains = s5.terrains ∧ s.blockades = s5.blockades ∧
        s.attacked = s5.attacked ∧ s.exhausted = s5.exhausted ∧
        (∀ u : SatUnit n m, u ∈ s.moved ↔
          u = .uBlock ∨ u = .aMid ∨ (∃ i : Fin n, u = .anchor i (!α i)) ∨
          (∃ c : Fin m, c.val < k ∧ (u = .relay c ∨ u = .clauseUnit c))) ∧
        BasicInv (encodeSAT φ) s := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨[], s5, .nil, rfl, rfl, rfl, rfl, rfl, fun u => by simp [hmov5], his5⟩
  | succ k ih =>
    intro hk
    obtain ⟨tr, s, hex, hds, hts, hbs, hatks, hexhs, hmovs, his⟩ := ih (Nat.le_of_succ_le hk)
    let c₀ : Fin m := ⟨k, hk⟩
    have hc₀_val : c₀.val = k := rfl
    have hrel_nm : SatUnit.relay c₀ ∉ s.moved := by
      rw [hmovs]; rintro (h | h | ⟨_, h⟩ | ⟨c, hc, h | h⟩)
      · cases h
      · cases h
      · cases h
      · injection h with heq; subst heq; omega
      · cases h
    have hrel_na : SatUnit.relay c₀ ∉ s.attacked := by
      rw [hatks]; intro h; rcases hatk5 _ h with h' | ⟨_, h'⟩ <;> cases h'
    have hdest_rel_free : ∀ w, s.pos w ≠ satDest (.relay c₀) := by
      intro w
      by_cases hwm : w ∈ s.moved
      · rw [his.pos_moved w hwm]
        rcases (hmovs w).1 hwm with rfl | rfl | ⟨_, rfl⟩ | ⟨c, hc, rfl | rfl⟩
        · simp only [encodeSAT, satDest]; split_ifs <;> simp
        · simp only [encodeSAT, satDest]; split_ifs <;> simp
        · simp only [encodeSAT, satDest]; split_ifs <;> simp
        · simp only [encodeSAT, satDest]
          split_ifs with h1 h2
          · omega
          · simp
          · simp
          · intro heq; injection heq with heq'
            have hv := congrArg Fin.val heq'; simp only [hc₀_val] at hv; omega
        · simp only [encodeSAT, satDest]; split_ifs <;> simp
      · rw [his.pos_unmoved w hwm]
        cases w with
        | anchor _ _ => simp only [encodeSAT, satOrig, satDest]; split_ifs <;> simp
        | aMid => simp only [encodeSAT, satOrig, satDest]; split_ifs <;> simp
        | uBlock => simp only [encodeSAT, satOrig, satDest]; split_ifs <;> simp
        | relay _ => simp only [encodeSAT, satOrig, satDest]; split_ifs <;> simp
        | clauseUnit c =>
          simp only [encodeSAT, satOrig, satDest]
          split_ifs with h0
          · simp
          · intro heq; injection heq with heq'
            have hclt : c.val < k := by
              have hv := congrArg Fin.val heq'; simp only [hc₀_val] at hv; omega
            exact hwm ((hmovs (.clauseUnit c)).2 (Or.inr (Or.inr (Or.inr ⟨c, hclt, Or.inr rfl⟩))))
    have hrel_en : enabled (encodeSAT φ) s (.move (.relay c₀)) := by
      refine ⟨by simp only [encodeSAT, satOrig, satDest]; split_ifs <;> simp,
        hrel_nm, hrel_na, by simp [hexhs, hexh5], ?_, hdest_rel_free⟩
      refine ⟨[satDest (.relay c₀)], by simp [encodeSAT], ?_, rfl, ?_, ?_, ?_⟩
      · simp only [encodeSAT, satOrig, satDest, walkSteps, Bool.and_true]
        split_ifs with h0
        · simp [satAdj, satEdge, h0]
        · simp only [satAdj, satEdge, Bool.or_eq_true, decide_eq_true_eq]
          left; simp only [hc₀_val] at h0 ⊢; omega
      · intro h hh
        simp only [List.mem_singleton] at hh; subst hh
        refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [hts, hterr5] at hτ⟩
        rw [hbs, hblk5]
        simp only [satDest]; split_ifs <;> (rintro (h | ⟨_, h⟩) <;> cases h)
      · intro _ _ _ e hed; rw [hds] at hed; exact absurd (hdead5 e) hed
      · intro _ e hed; rw [hds] at hed; exact absurd (hdead5 e) hed
    let s' := apply (encodeSAT φ) s (.move (.relay c₀))
    have his' := basicInv_apply his hrel_en
    obtain ⟨⟨i_t, b_t⟩, hl_mem, hl_true⟩ := hα c₀
    dsimp only at hl_true
    have hcl_nm : SatUnit.clauseUnit c₀ ∉ s'.moved := by
      simp only [s', apply, mem_insert, hmovs]
      rintro (h | h | h | ⟨_, h⟩ | ⟨c, hc, h | h⟩)
      · cases h
      · cases h
      · cases h
      · cases h
      · cases h
      · injection h with heq; subst heq; omega
    have hcl_na : SatUnit.clauseUnit c₀ ∉ s'.attacked := by
      change SatUnit.clauseUnit c₀ ∉ s.attacked
      rw [hatks]; intro h; rcases hatk5 _ h with h' | ⟨_, h'⟩ <;> cases h'
    have hcl_en : enabled (encodeSAT φ) s' (.move (.clauseUnit c₀)) := by
      refine ⟨by simp [encodeSAT, satOrig, satDest], hcl_nm, hcl_na, by simp [s', apply, hexhs, hexh5], ?_, ?_⟩
      · refine ⟨[.buf1 c₀ i_t b_t, .lit i_t b_t, .buf2 c₀ i_t b_t, .relay c₀],
          by simp [encodeSAT], ?_, rfl, ?_, ?_, ?_⟩
        · simp [encodeSAT, satOrig, walkSteps, satAdj, satEdge, hl_mem]
        · intro h hh
          refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [s', apply, hts, hterr5] at hτ⟩
          simp only [s', apply, hbs, hblk5]
          rcases List.mem_cons.1 hh with rfl | hh
          · rintro (h | ⟨_, h⟩) <;> cases h
          · rcases List.mem_cons.1 hh with rfl | hh
            · rintro (h | ⟨j, heq⟩)
              · cases h
              · injection heq with hij hb; subst hij
                rw [hl_true] at hb; cases α i_t <;> simp at hb
            · rcases List.mem_cons.1 hh with rfl | hh
              · rintro (h | ⟨_, h⟩) <;> cases h
              · simp only [List.mem_singleton] at hh; subst hh
                rintro (h | ⟨_, h⟩) <;> cases h
        · intro _ _ _ e hed; change e ∉ s.dead at hed; rw [hds] at hed; exact absurd (hdead5 e) hed
        · intro _ e hed; change e ∉ s.dead at hed; rw [hds] at hed; exact absurd (hdead5 e) hed
      · intro w
        by_cases hwm : w ∈ s'.moved
        · rw [his'.pos_moved w hwm]
          simp only [s', apply, mem_insert, hmovs] at hwm
          rcases hwm with rfl | rfl | rfl | ⟨_, rfl⟩ | ⟨c, hc, rfl | rfl⟩
          · simp only [encodeSAT, satDest]; split_ifs <;> simp
          · simp [encodeSAT, satDest]
          · simp [encodeSAT, satDest]
          · simp [encodeSAT, satDest]
          · simp only [encodeSAT, satDest]; split_ifs <;> simp
          · simp only [encodeSAT, satDest]
            intro heq; injection heq with heq'; subst heq'; omega
        · rw [his'.pos_unmoved w hwm]
          cases w with
          | relay c =>
            simp only [encodeSAT, satOrig, satDest]
            intro heq; injection heq with heq'; subst heq'
            exact hwm (by simp [s', apply])
          | _ => simp [encodeSAT, satOrig, satDest]
    let s'' := apply (encodeSAT φ) s' (.move (.clauseUnit c₀))
    refine ⟨tr ++ [.move (.relay c₀), .move (.clauseUnit c₀)], s'',
      hex.append (.cons hrel_en (.cons hcl_en .nil)), hds, hts, hbs, hatks, hexhs, ?_,
      basicInv_apply his' hcl_en⟩
    intro u
    simp only [s'', s', apply, mem_insert, hmovs]
    constructor
    · rintro (rfl | rfl | rfl | rfl | ⟨i, rfl⟩ | ⟨c, hc, h⟩)
      · exact Or.inr (Or.inr (Or.inr ⟨c₀, by omega, Or.inr rfl⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨c₀, by omega, Or.inl rfl⟩))
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl ⟨i, rfl⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨c, by omega, h⟩))
    · rintro (rfl | rfl | ⟨i, rfl⟩ | ⟨c, hc, rfl | rfl⟩)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨i, rfl⟩))))
      · by_cases heq : c.val = k
        · have hcc₀ : c = c₀ := Fin.ext (by omega)
          subst hcc₀; exact Or.inr (Or.inl rfl)
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, by omega, Or.inl rfl⟩))))
      · by_cases heq : c.val = k
        · have hcc₀ : c = c₀ := Fin.ext (by omega)
          subst hcc₀; exact Or.inl rfl
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, by omega, Or.inr rfl⟩))))

private theorem encodeSAT_forward_phase3 {n m : ℕ} (φ : CNFFormula n m) (α : Fin n → Bool)
    (s6 : TerrainSt (SatUnit n m) (Option (Fin n)) (SatHex n m))
    (hdead6 : ∀ e : Option (Fin n), e ∈ s6.dead)
    (hterr6 : s6.terrains = fun _ => none)
    (hexh6 : s6.exhausted = ∅)
    (hblk6 : ∀ h : SatHex n m, h ∈ s6.blockades ↔ h = .mid ∨ ∃ i : Fin n, h = .lit i (!α i))
    (hatk6 : ∀ u : SatUnit n m, u ∈ s6.attacked → u = .aMid ∨ ∃ i : Fin n, u = .anchor i (!α i))
    (hmov6 : ∀ u : SatUnit n m, u ∈ s6.moved ↔
      u = .uBlock ∨ u = .aMid ∨ (∃ i : Fin n, u = .anchor i (!α i)) ∨
      (∃ c : Fin m, u = .relay c ∨ u = .clauseUnit c))
    (his6 : BasicInv (encodeSAT φ) s6) :
    ∀ (k : ℕ), k ≤ n →
      ∃ tr s, Exec (encodeSAT φ) tr s6 s ∧
        BasicInv (encodeSAT φ) s ∧
        s.dead = s6.dead ∧ s.attacked = s6.attacked ∧ s.exhausted = s6.exhausted ∧
        s.terrains = s6.terrains ∧
        (∀ u : SatUnit n m, u ∈ s.moved ↔
          u ∈ s6.moved ∨ ∃ i : Fin n, i.val < k ∧ u = .anchor i (α i)) ∧
        (∀ h : SatHex n m, h ∈ s.blockades ↔
          h ∈ s6.blockades ∨ ∃ i : Fin n, i.val < k ∧ h = .lit i (α i)) := by
  intro k
  induction k with
  | zero =>
    intro _hk
    exact ⟨[], s6, .nil, his6, rfl, rfl, rfl, rfl, by intro u; simp, by intro h; simp⟩
  | succ k ih =>
    intro hk
    obtain ⟨tr, s, hex, his, hd, hatk, hexh, ht, hmov, hblk⟩ := ih (Nat.le_of_succ_le hk)
    let i₀ : Fin n := ⟨k, hk⟩
    have hi₀_val : i₀.val = k := rfl
    have hanc_nm : SatUnit.anchor i₀ (α i₀) ∉ s.moved := by
      rw [hmov]; rintro (h6 | ⟨j, hj, heq⟩)
      · rw [hmov6] at h6
        rcases h6 with h | h | ⟨j, heq⟩ | ⟨_, h | h⟩
        · cases h
        · cases h
        · injection heq with hij hb; subst hij; cases α i₀ <;> simp at hb
        · cases h
        · cases h
      · injection heq with hij _; subst hij; omega
    have hanc_na : SatUnit.anchor i₀ (α i₀) ∉ s.attacked := by
      rw [hatk]; intro h
      rcases hatk6 _ h with h' | ⟨j, heq⟩
      · cases h'
      · injection heq with hij hb; subst hij; cases α i₀ <;> simp at hb
    have hplain_t : isEmptyPlain (encodeSAT φ) s (.lit i₀ (α i₀)) := by
      refine ⟨by simp [encodeSAT], by simp [encodeSAT], ?_,
        fun e hed => absurd (hdead6 e) (hd ▸ hed), fun τ => by simp [ht, hterr6]⟩
      intro u
      by_cases hum : u ∈ s.moved
      · rw [his.pos_moved u hum]; exact satDest_ne_lit u _ _
      · rw [his.pos_unmoved u hum]; exact satOrig_ne_lit u _ _
    have hlit_nb : SatHex.lit i₀ (α i₀) ∉ s.blockades := by
      rw [hblk]; rintro (h6 | ⟨j, hj, heq⟩)
      · rw [hblk6] at h6
        rcases h6 with hbad | ⟨j, heq⟩
        · cases hbad
        · injection heq with hij hb; subst hij; cases α i₀ <;> simp at hb
      · injection heq with hij _; subst hij; omega
    have hplace_t : enabled (encodeSAT φ) s (.placeBlockade (.anchor i₀ (α i₀)) (.lit i₀ (α i₀))) := by
      refine ⟨hplain_t, hlit_nb, by simp [hexh, hexh6], ?_⟩
      rw [his.pos_unmoved _ hanc_nm]; simp [encodeSAT, satOrig, satAdj, satEdge]
    let s1 := apply (encodeSAT φ) s (.placeBlockade (.anchor i₀ (α i₀)) (.lit i₀ (α i₀)))
    have his1 := basicInv_apply his hplace_t
    have hmove_t : enabled (encodeSAT φ) s1 (.move (.anchor i₀ (α i₀))) := by
      refine ⟨by simp [encodeSAT, satOrig, satDest], hanc_nm, hanc_na, by simp [s1, apply, hexh, hexh6], ?_, ?_⟩
      · refine ⟨[.litAnchorDest i₀ (α i₀)], by simp [encodeSAT],
          by simp [encodeSAT, satOrig, walkSteps, satAdj, satEdge], rfl, ?_,
          fun _ _ _ e hed => absurd (hdead6 e) (hd ▸ hed),
          fun _ e hed => absurd (hdead6 e) (hd ▸ hed)⟩
        intro h hh; simp only [List.mem_singleton] at hh; subst hh
        refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [s1, apply, ht, hterr6] at hτ⟩
        simp only [s1, apply, mem_insert, hblk, hblk6]
        rintro (h | (h | ⟨_, h⟩) | ⟨_, _, h⟩) <;> cases h
      · intro w
        by_cases hwm : w ∈ s.moved
        · rw [his1.pos_moved w hwm]
          rcases (hmov w).1 hwm with h6 | ⟨j, hj, rfl⟩
          · rcases (hmov6 w).1 h6 with rfl | rfl | ⟨j, rfl⟩ | ⟨c, rfl | rfl⟩
            · simp [encodeSAT, satDest]
            · simp [encodeSAT, satDest]
            · simp only [encodeSAT, satDest]
              intro heq; injection heq with hij hb; subst hij; cases α i₀ <;> simp at hb
            · simp only [encodeSAT, satDest]; split_ifs <;> simp
            · simp [encodeSAT, satDest]
          · simp only [encodeSAT, satDest]
            intro heq; injection heq with hij _; subst hij; omega
        · rw [his1.pos_unmoved w hwm]; cases w <;> simp [encodeSAT, satOrig, satDest]
    let s2 := apply (encodeSAT φ) s1 (.move (.anchor i₀ (α i₀)))
    refine ⟨tr ++ [.placeBlockade (.anchor i₀ (α i₀)) (.lit i₀ (α i₀)), .move (.anchor i₀ (α i₀))],
      s2, hex.append (.cons hplace_t (.cons hmove_t .nil)),
      basicInv_apply his1 hmove_t, hd, hatk, hexh, ht, ?_, ?_⟩
    · intro u
      simp only [s2, s1, apply, mem_insert, hmov]
      constructor
      · rintro (rfl | h6 | ⟨j, hj, rfl⟩)
        · exact Or.inr ⟨i₀, by omega, rfl⟩
        · exact Or.inl h6
        · exact Or.inr ⟨j, by omega, rfl⟩
      · rintro (h6 | ⟨j, hj, rfl⟩)
        · exact Or.inr (Or.inl h6)
        · by_cases heq : j.val = k
          · have hji₀ : j = i₀ := Fin.ext (by omega)
            subst hji₀; exact Or.inl rfl
          · exact Or.inr (Or.inr ⟨j, by omega, rfl⟩)
    · intro h
      simp only [s2, s1, apply, mem_insert, hblk]
      constructor
      · rintro (rfl | h6 | ⟨j, hj, rfl⟩)
        · exact Or.inr ⟨i₀, by omega, rfl⟩
        · exact Or.inl h6
        · exact Or.inr ⟨j, by omega, rfl⟩
      · rintro (h6 | ⟨j, hj, rfl⟩)
        · exact Or.inr (Or.inl h6)
        · by_cases heq : j.val = k
          · have hji₀ : j = i₀ := Fin.ext (by omega)
            subst hji₀; exact Or.inl rfl
          · exact Or.inr (Or.inr ⟨j, by omega, rfl⟩)

private theorem encodeSAT_forward {n m : ℕ} (φ : CNFFormula n m) (hsat : CNFSat φ) :
    MultiPreActPlacementFeasible φ := by
  rcases hsat with ⟨α, hα⟩
  rw [MultiPreActPlacementFeasible, reach_iff_exists_exec]
  obtain ⟨tr1, s1, hex1, his1, hterr1, hexh1, hdead1, hmov1, hatk1, hblk1⟩ :=
    encodeSAT_forward_phase1 φ α n (le_refl n)
  have huBlock_nm : SatUnit.uBlock ∉ s1.moved := by rw [hmov1]; rintro ⟨_, _, h⟩; cases h
  have huBlock_na : SatUnit.uBlock ∉ s1.attacked := by rw [hatk1]; rintro ⟨_, _, h⟩; cases h
  have huBlock_en : enabled (encodeSAT φ) s1 (.move .uBlock) := by
    refine ⟨by simp [encodeSAT, satOrig, satDest], huBlock_nm, huBlock_na, by simp [hexh1], ?_, ?_⟩
    · refine ⟨satCorridorPath n m, by simp [satCorridorPath_len, encodeSAT],
        satCorridorPath_walk φ, satCorridorPath_last n m, ?_, ?_, ?_⟩
      · intro h hh
        refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [hterr1] at hτ⟩
        rw [hblk1]; rintro ⟨i, _, rfl⟩; simp [satCorridorPath] at hh
      · intro h hh _ e hed
        cases e with
        | some i => exact absurd ((hdead1 (some i)).2 ⟨i, i.isLt, rfl⟩) hed
        | none => intro heq; rw [heq] at hh; simp [encodeSAT, satEnemyHex, satCorridorPath] at hh
      · intro _ e hed
        cases e with
        | some i => exact absurd ((hdead1 (some i)).2 ⟨i, i.isLt, rfl⟩) hed
        | none => simp [encodeSAT, satEnemyHex, satDest]
    · intro w
      by_cases hwm : w ∈ s1.moved
      · rw [his1.pos_moved w hwm]; rcases (hmov1 w).1 hwm with ⟨_, _, rfl⟩; simp [encodeSAT, satDest]
      · rw [his1.pos_unmoved w hwm]; cases w <;> simp [encodeSAT, satOrig, satDest]
  let s2 := apply (encodeSAT φ) s1 (.move .uBlock)
  have his2 := basicInv_apply his1 huBlock_en
  have haMid_nm2 : SatUnit.aMid ∉ s2.moved := by
    simp only [s2, apply, mem_insert, hmov1]; rintro (h | ⟨_, _, h⟩) <;> cases h
  have haMid_na2 : SatUnit.aMid ∉ s2.attacked := by
    change SatUnit.aMid ∉ s1.attacked; rw [hatk1]; rintro ⟨_, _, h⟩; cases h
  have hmid_place_en : enabled (encodeSAT φ) s2 (.placeBlockade .aMid .mid) := by
    refine ⟨⟨by simp [encodeSAT], by simp [encodeSAT], ?_, ?_, fun τ => by simp [s2, apply, hterr1]⟩,
      ?_, by simp [s2, apply, hexh1], ?_⟩
    · intro u
      by_cases hum : u ∈ s2.moved
      · rw [his2.pos_moved u hum]
        simp only [s2, apply, mem_insert, hmov1] at hum
        rcases hum with rfl | ⟨_, _, rfl⟩ <;> simp [encodeSAT, satDest]
      · rw [his2.pos_unmoved u hum]
        cases u with
        | uBlock => exact absurd (by simp [s2, apply]) hum
        | _ => simp [encodeSAT, satOrig]
    · intro e _; cases e <;> simp [encodeSAT, satEnemyHex]
    · simp only [s2, apply, hblk1]; rintro ⟨_, _, h⟩; cases h
    · rw [his2.pos_unmoved .aMid haMid_nm2]; simp [encodeSAT, satOrig, satAdj, satEdge]
  let s3 := apply (encodeSAT φ) s2 (.placeBlockade .aMid .mid)
  have his3 := basicInv_apply his2 hmid_place_en
  have haMid_en : enabled (encodeSAT φ) s3 (.move .aMid) := by
    refine ⟨by simp [encodeSAT, satOrig, satDest], haMid_nm2, haMid_na2, by simp [s3, s2, apply, hexh1], ?_, ?_⟩
    · refine ⟨[.midAnchorDest], by simp [encodeSAT], by simp [encodeSAT, satOrig, walkSteps, satAdj, satEdge],
        rfl, ?_,
        fun h hh _ e _ => by simp only [List.mem_singleton] at hh; subst hh; cases e <;> simp [encodeSAT, satEnemyHex],
        fun _ e _ => by cases e <;> simp [encodeSAT, satEnemyHex, satDest]⟩
      intro h hh; simp only [List.mem_singleton] at hh; subst hh
      refine ⟨?_, by simp [encodeSAT], fun τ hτ => by simp [s3, s2, apply, hterr1] at hτ⟩
      simp only [s3, s2, apply, mem_insert, hblk1]; rintro (h | ⟨_, _, h⟩) <;> cases h
    · intro w
      by_cases hwm : w ∈ s3.moved
      · rw [his3.pos_moved w hwm]
        simp only [s3, s2, apply, mem_insert, hmov1] at hwm
        rcases hwm with rfl | ⟨_, _, rfl⟩ <;> simp [encodeSAT, satDest]
      · rw [his3.pos_unmoved w hwm]; cases w <;> simp [encodeSAT, satOrig, satDest]
  let s4 := apply (encodeSAT φ) s3 (.move .aMid)
  have his4 := basicInv_apply his3 haMid_en
  have haMid_atk_en : enabled (encodeSAT φ) s4 (.atk .aMid none) := by
    refine ⟨haMid_na2, by simp [s4, s3, s2, apply, hexh1], by simp [encodeSAT],
      fun _ => by simp [s4, s3, s2, apply], ?_, by simp [encodeSAT], ?_⟩
    · change none ∉ s1.dead; rw [hdead1]; rintro ⟨_, _, h⟩; cases h
    · rw [his4.pos_moved .aMid (by simp [apply])]; simp [encodeSAT, satDest]
  let s5 := apply (encodeSAT φ) s4 (.atk .aMid none)
  have hex_s5 : Exec (encodeSAT φ)
      (tr1 ++ [.move .uBlock, .placeBlockade .aMid .mid, .move .aMid, .atk .aMid none])
      (start (encodeSAT φ)) s5 :=
    hex1.append (.cons huBlock_en (.cons hmid_place_en (.cons haMid_en (.cons haMid_atk_en .nil))))
  have hkill_mid : (encodeSAT φ).hp none ≤
      s4.acc none + (encodeSAT φ).dmg .aMid (s4.pos .aMid) none := by
    rw [his4.pos_moved .aMid (by simp [apply])]; simp [encodeSAT, satDest]
  have hs5_dead_eq : s5.dead = insert none s1.dead := by
    simp only [s5, apply]; exact ite_eq_left_iff.2 fun h => absurd hkill_mid h
  have hdead5 : ∀ e : Option (Fin n), e ∈ s5.dead := by
    intro e; rw [hs5_dead_eq, mem_insert]
    cases e with
    | none => exact Or.inl rfl
    | some i => exact Or.inr ((hdead1 (some i)).2 ⟨i, i.isLt, rfl⟩)
  have hblk5 : ∀ h : SatHex n m, h ∈ s5.blockades ↔ h = .mid ∨ ∃ i : Fin n, h = .lit i (!α i) := by
    intro h; simp only [s5, s4, s3, s2, apply, mem_insert, hblk1]
    constructor
    · rintro (rfl | ⟨i, _, rfl⟩)
      · exact Or.inl rfl
      · exact Or.inr ⟨i, rfl⟩
    · rintro (rfl | ⟨i, rfl⟩)
      · exact Or.inl rfl
      · exact Or.inr ⟨i, i.isLt, rfl⟩
  have hatk5 : ∀ u : SatUnit n m, u ∈ s5.attacked → u = .aMid ∨ ∃ i : Fin n, u = .anchor i (!α i) := by
    intro u hu
    simp only [s5, s4, s3, s2, apply, mem_insert, hatk1] at hu
    rcases hu with rfl | ⟨i, _, rfl⟩
    · exact Or.inl rfl
    · exact Or.inr ⟨i, rfl⟩
  have hmov5 : ∀ u : SatUnit n m, u ∈ s5.moved ↔ u = .uBlock ∨ u = .aMid ∨ ∃ i : Fin n, u = .anchor i (!α i) := by
    intro u; simp only [s5, s4, s3, s2, apply, mem_insert, hmov1]
    constructor
    · rintro (rfl | rfl | ⟨i, _, rfl⟩)
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl rfl
      · exact Or.inr (Or.inr ⟨i, rfl⟩)
    · rintro (rfl | rfl | ⟨i, rfl⟩)
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl rfl
      · exact Or.inr (Or.inr ⟨i, i.isLt, rfl⟩)
  obtain ⟨tr2d, s6, hex2d, hds6, hts6, hbs6, hatks6, hexhs6, hmov6, his6⟩ :=
    encodeSAT_forward_phase2d φ α hα s5 hdead5 hterr1 hexh1 hblk5 hatk5 hmov5
      (basicInv_exec (basicInv_start _) hex_s5) m (le_refl m)
  have hmov6' : ∀ u : SatUnit n m, u ∈ s6.moved ↔
      u = .uBlock ∨ u = .aMid ∨ (∃ i : Fin n, u = .anchor i (!α i)) ∨
      (∃ c : Fin m, u = .relay c ∨ u = .clauseUnit c) := by
    intro u; rw [hmov6]
    constructor
    · rintro (h | h | h | ⟨c, _, h⟩)
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr ⟨c, h⟩))
    · rintro (h | h | h | ⟨c, h⟩)
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr ⟨c, c.isLt, h⟩))
  obtain ⟨tr3, s_final, hex3, _, hd_fin, _, _, _, hm_fin, hblk_fin⟩ :=
    encodeSAT_forward_phase3 φ α s6 (by simpa [hds6] using hdead5) (hts6.trans hterr1)
      (hexhs6.trans hexh1) (by simpa [hbs6] using hblk5) (by simpa [hatks6] using hatk5)
      hmov6' his6 n (le_refl n)
  refine ⟨(tr1 ++ [.move .uBlock, .placeBlockade .aMid .mid, .move .aMid, .atk .aMid none]) ++ tr2d ++ tr3,
    s_final, (hex_s5.append hex2d).append hex3, Or.inr ⟨?_, ?_, ?_⟩⟩
  · intro u _; rw [hm_fin, hmov6']
    cases u with
    | anchor i b =>
      cases hαi : α i <;> cases b
      · exact Or.inr ⟨i, i.isLt, by simp [hαi]⟩
      · exact Or.inl (Or.inr (Or.inr (Or.inl ⟨i, by simp [hαi]⟩)))
      · exact Or.inl (Or.inr (Or.inr (Or.inl ⟨i, by simp [hαi]⟩)))
      · exact Or.inr ⟨i, i.isLt, by simp [hαi]⟩
    | aMid => exact Or.inl (Or.inr (Or.inl rfl))
    | uBlock => exact Or.inl (Or.inl rfl)
    | relay c => exact Or.inl (Or.inr (Or.inr (Or.inr ⟨c, Or.inl rfl⟩)))
    | clauseUnit c => exact Or.inl (Or.inr (Or.inr (Or.inr ⟨c, Or.inr rfl⟩)))
  · intro e _; rw [hd_fin, hds6]; exact hdead5 e
  · intro op hop
    simp only [satRequiredOps, List.mem_cons] at hop
    rcases hop with rfl | hop'
    · simp [placementAchieved, hblk_fin, hbs6, hblk5]
    · rw [List.mem_flatMap] at hop'
      rcases hop' with ⟨i, _, hmem⟩
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with hop_eq | hop_eq
      · rw [hop_eq]; simp only [placementAchieved, hblk_fin]
        cases hαi : α i
        · left; rw [hbs6, hblk5]; exact Or.inr ⟨i, by simp [hαi]⟩
        · right; exact ⟨i, i.isLt, by simp [hαi]⟩
      · rw [hop_eq]; simp only [placementAchieved, hblk_fin]
        cases hαi : α i
        · right; exact ⟨i, i.isLt, by simp [hαi]⟩
        · left; rw [hbs6, hblk5]; exact Or.inr ⟨i, by simp [hαi]⟩

/-- Once `.anchor i b` has moved away from `.litAnchor i b` to `.litAnchorDest i b`, NO unit can
ever occupy any neighbor of `.lit i b`, so `.lit i b` can NEVER be blockaded afterwards! -/
private theorem encodeSAT_backward_hlit_only {n m : ℕ} (φ : CNFFormula n m) (i : Fin n) (b : Bool) :
    ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ → BasicInv (encodeSAT φ) s₀ →
      SatUnit.anchor i b ∈ s₀.moved →
      SatHex.lit i b ∉ s₀.blockades → SatHex.lit i b ∉ s₁.blockades := by
  intro t s₀ s₁ h
  induction h with
  | nil => intro _ _ hnb; exact hnb
  | @cons s s' a as ha _ ih =>
    intro hi₀ hmov₀ hnb₀
    have hmov' : SatUnit.anchor i b ∈ (apply (encodeSAT φ) s a).moved :=
      (sat_exec_mono φ (.cons ha .nil)).2.1 hmov₀
    apply ih (basicInv_apply hi₀ ha) hmov'
    cases a with
    | placeBlockade w h_p =>
      simp only [apply, mem_insert, not_or]
      refine ⟨?_, hnb₀⟩
      rintro rfl
      obtain ⟨_, _, _, hadj⟩ := ha
      have hpos_adj : s.pos w = .litAnchor i b := by
        rcases satAdj_lit_cases φ i b (s.pos w) hadj with h1 | ⟨c, hbuf⟩ | ⟨c, hbuf⟩
        · exact h1
        · exfalso; by_cases hwm : w ∈ s.moved
          · rw [hi₀.pos_moved w hwm] at hbuf; exact satDest_ne_buf1 w c i b hbuf
          · rw [hi₀.pos_unmoved w hwm] at hbuf; exact satOrig_ne_buf1 w c i b hbuf
        · exfalso; by_cases hwm : w ∈ s.moved
          · rw [hi₀.pos_moved w hwm] at hbuf; exact satDest_ne_buf2 w c i b hbuf
          · rw [hi₀.pos_unmoved w hwm] at hbuf; exact satOrig_ne_buf2 w c i b hbuf
      by_cases hwm : w ∈ s.moved
      · rw [hi₀.pos_moved w hwm] at hpos_adj
        exact satDest_ne_litAnchor w i b hpos_adj
      · rw [hi₀.pos_unmoved w hwm] at hpos_adj
        cases w with
        | anchor i' b' =>
          simp [encodeSAT, satOrig] at hpos_adj
          rcases hpos_adj with ⟨rfl, rfl⟩
          exact hwm hmov₀
        | _ => simp [encodeSAT, satOrig] at hpos_adj
    | move _ | cycle _ | atk _ _ | normalize _ | placeTerrain _ _ _ => exact hnb₀

private theorem encodeSAT_backward {n m : ℕ} (φ : CNFFormula n m)
    (hreach : MultiPreActPlacementFeasible φ) : CNFSat φ := by
  rw [MultiPreActPlacementFeasible, reach_iff_exists_exec] at hreach
  rcases hreach with ⟨tr, s_final, hex, hgoal⟩
  have hgoal_body : (∀ u, (encodeSAT φ).dest u ≠ (encodeSAT φ).orig u → u ∈ s_final.moved) ∧
      (∀ e, (encodeSAT φ).kill e = true → e ∈ s_final.dead) ∧
      (∀ op ∈ satRequiredOps n m, placementAchieved s_final op) := by
    rcases hgoal with ⟨e, _, hne⟩ | hbody
    · simp [encodeSAT] at hne
    · exact hbody
  obtain ⟨hm_fin, _, hach_fin⟩ := hgoal_body
  have hmid_fin : SatHex.mid ∈ s_final.blockades :=
    hach_fin (.blockade .aMid .mid) (List.mem_cons_self ..)
  have hlit_fin : ∀ (i : Fin n) (b : Bool), SatHex.lit i b ∈ s_final.blockades := by
    intro i b; cases b
    · exact hach_fin (.blockade (.anchor i false) (.lit i false))
        (List.mem_cons_of_mem _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩))
    · exact hach_fin (.blockade (.anchor i true) (.lit i true))
        (List.mem_cons_of_mem _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩))
  have hsplit_mid : ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ →
      SatHex.mid ∉ s₀.blockades → SatHex.mid ∈ s₁.blockades →
      ∃ tr₁ tr₂ s_pre w, Exec (encodeSAT φ) tr₁ s₀ s_pre ∧
        enabled (encodeSAT φ) s_pre (.placeBlockade w .mid) ∧
        Exec (encodeSAT φ) tr₂ (apply (encodeSAT φ) s_pre (.placeBlockade w .mid)) s₁ := by
    intro t s₀ s₁ h
    induction h with
    | nil => intro h0 h1; exact absurd h1 h0
    | @cons s s' a as ha hex_r ih =>
      intro h0 h1
      by_cases hnow : SatHex.mid ∈ (apply (encodeSAT φ) s a).blockades
      · cases a with
        | placeBlockade w h =>
          simp only [apply, mem_insert] at hnow
          rcases hnow with rfl | hmem
          · exact ⟨[], as, s, w, .nil, ha, hex_r⟩
          · exact absurd hmem h0
        | move _ | cycle _ | atk _ _ | normalize _ | placeTerrain _ _ _ => exact absurd hnow h0
      · obtain ⟨tr₁, tr₂, s_pre, w, h1', hen, h2'⟩ := ih hnow h1
        exact ⟨a :: tr₁, tr₂, s_pre, w, .cons ha h1', hen, h2'⟩
  obtain ⟨tr₁, tr₂, s_pre, w_mid, hex₁, hmid_en, hex₂⟩ :=
    hsplit_mid hex (by simp [start, encodeSAT]) hmid_fin
  have hi_pre := basicInv_exec (basicInv_start (encodeSAT φ)) hex₁
  have hdead_imp_anc_moved : ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ →
      (∀ i : Fin n, some i ∈ s₀.dead → ∃ b, SatUnit.anchor i b ∈ s₀.moved) →
      (∀ i : Fin n, some i ∈ s₁.dead → ∃ b, SatUnit.anchor i b ∈ s₁.moved) := by
    intro t s₀ s₁ h
    induction h with
    | nil => intro h0; exact h0
    | @cons s s' a as ha _ ih =>
      intro h0; apply ih; intro i hi_d
      cases a with
      | atk u e =>
        simp only [apply] at hi_d
        split_ifs at hi_d
        · rcases mem_insert.1 hi_d with heq | hi_d
          · subst heq
            obtain ⟨_, _, _, hmv, _, _, hdmg⟩ := ha
            cases u with
            | anchor j b =>
              simp only [encodeSAT] at hdmg
              split_ifs at hdmg with hcond
              · rcases hcond with ⟨rfl, _⟩
                exact ⟨b, hmv (by simp [encodeSAT, satOrig, satDest])⟩
              · omega
            | _ => simp [encodeSAT] at hdmg
          · exact h0 i hi_d
        · exact h0 i hi_d
      | move _ =>
        obtain ⟨b, hb⟩ := h0 i hi_d; exact ⟨b, mem_insert_of_mem hb⟩
      | cycle _ =>
        obtain ⟨b, hb⟩ := h0 i hi_d; exact ⟨b, mem_union_left _ hb⟩
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact h0 i hi_d
  have huBlock_imp_all_dead : ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ →
      (SatUnit.uBlock ∈ s₀.moved → ∀ i : Fin n, some i ∈ s₀.dead) →
      (SatUnit.uBlock ∈ s₁.moved → ∀ i : Fin n, some i ∈ s₁.dead) := by
    intro t s₀ s₁ h
    induction h with
    | nil => intro h0; exact h0
    | @cons s s' a as ha _ ih =>
      intro h0; apply ih; intro hub i
      cases a with
      | move u =>
        simp only [apply, mem_insert] at hub
        rcases hub with rfl | hub
        · rcases ha.2.2.2.2.1 with ⟨p, _, hwalk, hlast, _, hfly, _⟩
          have hmem_e := sat_walk_to_right_visits_enemy φ i hwalk
            (by simp [encodeSAT, satOrig, isRightOfEnemy]) (by simp [encodeSAT, satOrig])
            (by rw [hlast]; simp [encodeSAT, satDest, isRightOfEnemy])
          by_contra hid; exact hfly (.enemy i) hmem_e rfl (some i) hid rfl
        · exact h0 hub i
      | cycle S =>
        simp only [apply, mem_union] at hub
        rcases hub with hub | huS
        · exact h0 hub i
        · rcases (ha.2.1 .uBlock huS).2.2.2.2 with ⟨p, _, hwalk, hlast, _, hfly, _⟩
          have hmem_e := sat_walk_to_right_visits_enemy φ i hwalk
            (by simp [encodeSAT, satOrig, isRightOfEnemy]) (by simp [encodeSAT, satOrig])
            (by rw [hlast]; simp [encodeSAT, satDest, isRightOfEnemy])
          by_contra hid; exact hfly (.enemy i) hmem_e rfl (some i) hid rfl
      | atk _ _ =>
        have hid := h0 hub i; simp only [apply]; split_ifs
        · exact mem_insert_of_mem hid
        · exact hid
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact h0 hub i
  have hfact1 : ∀ i : Fin n, ∃ b : Bool, SatHex.lit i b ∈ s_pre.blockades := by
    intro i
    have hub_moved : SatUnit.uBlock ∈ s_pre.moved := by
      by_contra hnm
      exact hmid_en.1.2.2.1 .uBlock (hi_pre.pos_unmoved .uBlock hnm)
    have hi_dead : some i ∈ s_pre.dead := huBlock_imp_all_dead hex₁ (by simp [start]) hub_moved i
    obtain ⟨b, hb_mov⟩ := hdead_imp_anc_moved hex₁ (by simp [start]) i hi_dead
    refine ⟨b, ?_⟩
    by_contra hnb
    exact encodeSAT_backward_hlit_only φ i b (.cons hmid_en hex₂) hi_pre hb_mov hnb (hlit_fin i b)
  have haMid_nm_pre : SatUnit.aMid ∉ s_pre.moved := by
    obtain ⟨_, _, _, hadj⟩ := hmid_en
    have hpos_mid : s_pre.pos w_mid = .midAnchorOrig := by
      rcases satAdj_mid_cases φ (s_pre.pos w_mid) hadj with h1 | hbad | ⟨i, hbad⟩
      · exact h1
      · exfalso; by_cases hwm : w_mid ∈ s_pre.moved
        · rw [hi_pre.pos_moved w_mid hwm] at hbad; exact satDest_ne_blockBuf w_mid hbad
        · rw [hi_pre.pos_unmoved w_mid hwm] at hbad; exact satOrig_ne_blockBuf w_mid hbad
      · exfalso; by_cases hwm : w_mid ∈ s_pre.moved
        · rw [hi_pre.pos_moved w_mid hwm] at hbad; exact satDest_ne_enemy w_mid i hbad
        · rw [hi_pre.pos_unmoved w_mid hwm] at hbad; exact (encodeSAT φ).orig_ne_eh w_mid (some i) hbad
    by_cases hwm : w_mid ∈ s_pre.moved
    · rw [hi_pre.pos_moved w_mid hwm] at hpos_mid
      exact absurd hpos_mid (satDest_ne_midAnchorOrig w_mid)
    · rw [hi_pre.pos_unmoved w_mid hwm] at hpos_mid
      cases w_mid with
      | aMid => exact hwm
      | _ => simp [encodeSAT, satOrig] at hpos_mid
  have hchain_inv : ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ → BasicInv (encodeSAT φ) s₀ →
      ((none ∈ s₀.dead → SatUnit.aMid ∈ s₀.moved) ∧
       (∀ c : Fin m, c.val = 0 → SatUnit.relay c ∈ s₀.moved → none ∈ s₀.dead) ∧
       (∀ c : Fin m, SatUnit.clauseUnit c ∈ s₀.moved → SatUnit.relay c ∈ s₀.moved) ∧
       (∀ (c c' : Fin m), c'.val + 1 = c.val → SatUnit.relay c ∈ s₀.moved → SatUnit.clauseUnit c' ∈ s₀.moved)) →
      ((none ∈ s₁.dead → SatUnit.aMid ∈ s₁.moved) ∧
       (∀ c : Fin m, c.val = 0 → SatUnit.relay c ∈ s₁.moved → none ∈ s₁.dead) ∧
       (∀ c : Fin m, SatUnit.clauseUnit c ∈ s₁.moved → SatUnit.relay c ∈ s₁.moved) ∧
       (∀ (c c' : Fin m), c'.val + 1 = c.val → SatUnit.relay c ∈ s₁.moved → SatUnit.clauseUnit c' ∈ s₁.moved)) := by
    intro t s₀ s₁ h
    induction h with
    | nil => intro _ h0; exact h0
    | @cons s s' a as ha _ ih =>
      intro hi₀ ⟨h0d, h0a, h0b, h0c⟩
      apply ih (basicInv_apply hi₀ ha)
      cases a with
      | move u =>
        refine ⟨fun hd => mem_insert_of_mem (h0d hd), ?_, ?_, ?_⟩
        · intro c hc0 hcm; simp only [apply, mem_insert] at hcm
          rcases hcm with rfl | hcm
          · rcases ha.2.2.2.2.1 with ⟨p, _, _, hlast, _, _, hdst⟩
            have hpne : p ≠ [] := by
              intro hnil; subst hnil; simp [listLast, encodeSAT, satOrig, satDest, hc0] at hlast
            by_contra hnd
            exact hdst hpne none hnd (by simp [encodeSAT, satDest, satEnemyHex, hc0])
          · exact h0a c hc0 hcm
        · intro c hcm; simp only [apply, mem_insert] at hcm ⊢
          rcases hcm with rfl | hcm
          · right; by_contra hnm
            exact ha.2.2.2.2.2 (.relay c) (by rw [hi₀.pos_unmoved (.relay c) hnm]; simp [encodeSAT, satOrig, satDest])
          · exact Or.inr (h0b c hcm)
        · intro c c' hcc hcm; simp only [apply, mem_insert] at hcm ⊢
          rcases hcm with rfl | hcm
          · right; by_contra hnm
            have hne0 : c.val ≠ 0 := by omega
            have hfin : (⟨c.val - 1, by omega⟩ : Fin m) = c' := Fin.ext (by dsimp; omega)
            exact ha.2.2.2.2.2 (.clauseUnit c')
              (by rw [hi₀.pos_unmoved (.clauseUnit c') hnm]; simp [encodeSAT, satOrig, satDest, hne0, hfin])
          · exact Or.inr (h0c c c' hcc hcm)
      | cycle S =>
        obtain ⟨_, _, hring, _⟩ := ha
        have hchain_not_S : ∀ k (hk : k < m),
            SatUnit.relay ⟨k, hk⟩ ∉ S ∧ SatUnit.clauseUnit ⟨k, hk⟩ ∉ S := by
          intro k
          induction k using Nat.strong_induction_on with
          | h k ihk =>
            intro hk
            have hrel_not : SatUnit.relay ⟨k, hk⟩ ∉ S := by
              intro hmem; obtain ⟨v, hvS, hv⟩ := hring (.relay ⟨k, hk⟩) hmem
              cases k with
              | zero =>
                cases v <;> simp [encodeSAT, satOrig, satDest] at hv
              | succ k' =>
                cases v with
                | clauseUnit c' =>
                  simp only [encodeSAT, satOrig, satDest, Nat.add_eq_zero_iff, one_ne_zero,
                    and_false, ↓reduceDIte] at hv
                  injection hv with hceq
                  have hck : c' = ⟨k', by omega⟩ := Fin.ext (by simpa using congrArg Fin.val hceq.symm)
                  rw [hck] at hvS; exact (ihk k' (Nat.lt_succ_self k') (by omega)).2 hvS
                | _ => simp [encodeSAT, satOrig, satDest] at hv
            refine ⟨hrel_not, ?_⟩
            intro hmem; obtain ⟨v, hvS, hv⟩ := hring (.clauseUnit ⟨k, hk⟩) hmem
            cases v with
            | relay c' =>
              simp only [encodeSAT, satOrig, satDest] at hv
              injection hv with hceq; subst hceq; exact hrel_not hvS
            | _ => simp [encodeSAT, satOrig, satDest] at hv
        refine ⟨fun hd => mem_union_left _ (h0d hd), ?_, ?_, ?_⟩
        · intro c hc0 hcm; simp only [apply, mem_union] at hcm
          rcases hcm with hcm | hcS
          · exact h0a c hc0 hcm
          · exact absurd hcS (hchain_not_S c.val c.isLt).1
        · intro c hcm; simp only [apply, mem_union] at hcm ⊢
          rcases hcm with hcm | hcS
          · exact Or.inl (h0b c hcm)
          · exact absurd hcS (hchain_not_S c.val c.isLt).2
        · intro c c' hcc hcm; simp only [apply, mem_union] at hcm ⊢
          rcases hcm with hcm | hcS
          · exact Or.inl (h0c c c' hcc hcm)
          · exact absurd hcS (hchain_not_S c.val c.isLt).1
      | atk u e =>
        refine ⟨?_, ?_, h0b, h0c⟩
        · intro hd
          simp only [apply] at hd
          split_ifs at hd
          · rcases mem_insert.1 hd with heq | hd'
            · subst heq
              obtain ⟨_, _, _, hmv, _, _, hdmg⟩ := ha
              cases u with
              | aMid => exact hmv (by simp [encodeSAT, satOrig, satDest])
              | _ => simp [encodeSAT] at hdmg
            · exact h0d hd'
          · exact h0d hd
        · intro c hc0 hcm
          have hd := h0a c hc0 hcm
          simp only [apply]; split_ifs
          · exact mem_insert_of_mem hd
          · exact hd
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact ⟨h0d, h0a, h0b, h0c⟩
  obtain ⟨hc_d, hc_a, hc_b, hc_c⟩ :=
    hchain_inv hex₁ (basicInv_start _) ⟨by simp [start], by simp [start], by simp [start], by simp [start]⟩
  have hfact2 : ∀ c : Fin m, SatUnit.clauseUnit c ∉ s_pre.moved := by
    have hboth : ∀ k (hk : k < m),
        SatUnit.relay ⟨k, hk⟩ ∉ s_pre.moved ∧ SatUnit.clauseUnit ⟨k, hk⟩ ∉ s_pre.moved := by
      intro k
      induction k using Nat.strong_induction_on with
      | h k ihk =>
        intro hk
        have hrel_nm : SatUnit.relay ⟨k, hk⟩ ∉ s_pre.moved := by
          intro hmem
          cases k with
          | zero => exact haMid_nm_pre (hc_d (hc_a ⟨0, hk⟩ rfl hmem))
          | succ k' => exact (ihk k' (Nat.lt_succ_self k') (by omega)).2 (hc_c ⟨k' + 1, hk⟩ ⟨k', by omega⟩ rfl hmem)
        exact ⟨hrel_nm, fun hmem => hrel_nm (hc_b ⟨k, hk⟩ hmem)⟩
    intro c; exact (hboth c.val c.isLt).2
  let α : Fin n → Bool := fun i => decide (SatHex.lit i true ∉ s_pre.blockades)
  refine ⟨α, fun c => ?_⟩
  have hcl_fin : SatUnit.clauseUnit c ∈ s_final.moved :=
    hm_fin (.clauseUnit c) (by simp [encodeSAT, satOrig, satDest])
  have hfind_clause_move : ∀ {t s₀ s₁}, Exec (encodeSAT φ) t s₀ s₁ →
      s_pre.blockades ⊆ s₀.blockades →
      SatUnit.clauseUnit c ∉ s₀.moved → SatUnit.clauseUnit c ∈ s₁.moved →
      ∃ l ∈ φ c, SatHex.lit l.1 l.2 ∉ s_pre.blockades := by
    intro t s₀ s₁ h
    induction h with
    | nil => intro _ h0 h1; exact absurd h1 h0
    | @cons s s' a as ha _ ih =>
      intro hbsub hnm hfin
      cases a with
      | move u =>
        by_cases hu : u = .clauseUnit c
        · subst hu
          rcases ha.2.2.2.2.1 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
          obtain ⟨l, hlmem, hlp⟩ := sat_clause_path_visits_lit φ c hlen hwalk hlast
          exact ⟨l, hlmem, fun hb => (hent (.lit l.1 l.2) hlp).1 (hbsub hb)⟩
        · exact ih hbsub (by simp [apply, Ne.symm hu, hnm]) hfin
      | cycle S =>
        by_cases hcS : SatUnit.clauseUnit c ∈ S
        · rcases (ha.2.1 (.clauseUnit c) hcS).2.2.2.2 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
          obtain ⟨l, hlmem, hlp⟩ := sat_clause_path_visits_lit φ c hlen hwalk hlast
          exact ⟨l, hlmem, fun hb => (hent (.lit l.1 l.2) hlp).1 (hbsub hb)⟩
        · exact ih hbsub (by simp [apply, hnm, hcS]) hfin
      | atk _ _ | normalize _ | placeTerrain _ _ _ => exact ih hbsub hnm hfin
      | placeBlockade _ _ => exact ih (hbsub.trans (subset_insert _ _)) hnm hfin
  obtain ⟨⟨i, b⟩, hl_mem, hnb⟩ :=
    hfind_clause_move hex₂ (subset_insert _ _) (hfact2 c) hcl_fin
  refine ⟨(i, b), hl_mem, ?_⟩
  cases b
  · obtain ⟨b', hb'⟩ := hfact1 i
    cases b'
    · exact absurd hb' hnb
    · simp [α, hb']
  · simp [α, hnb]

/-- **Theorem F2c (`multi_pre_act_placement_np_hard`).**
Polynomial-time reduction from `CNF-SAT` directly into multi-placement realizability under exact
`game.py` rules (`encodeSAT φ` has `|U| = 2n + 2m + 2`, `|E| = n + 1`, `|H| = 7n + 2m + 6 + 4mn`,
zero `lumbering`, zero `exhausted` reliance):
`φ` is satisfiable **if and only if** the `k = 2n + 1` pre-act blockade placements and fixed moves
of `encodeSAT φ` admit a valid interleaving!
*(Note: `k = 2n + 1` grows with the input size `n`; for any fixed constant `k`, enumerating the
placement schedule is polynomial, and the real Minions deck contains 2 copies of `blockade`.)* -/
theorem multi_pre_act_placement_np_hard {n m : ℕ} (φ : CNFFormula n m) :
    CNFSat φ ↔ MultiPreActPlacementFeasible φ :=
  ⟨encodeSAT_forward φ, encodeSAT_backward φ⟩


/-! ## Section 4: Theorem F3 — Strict Post-`Moves` Incompleteness & Optimistic Deferred Clearing NP-Completeness -/

/-! ### Theorem F3a: Strict Post-`Moves` Incompleteness on a Flood Bridge Witness -/

/-- 4-hex linear board `3 - 0 - 1 - 2`: ground attacker `0` starts at `0`, Flood blocks bridge `1`,
enemy Necromancer sits at `2`, and empty plain hex `3` is adjacent to `0` (for relocation). -/
def bridgeAdj (a b : Fin 4) : Bool :=
  match a.val, b.val with
  | 3, 0 | 0, 3 => true
  | 0, 1 | 1, 0 => true
  | 1, 2 | 2, 1 => true
  | _, _ => false

def bridgeInst : TerrainTurnInst (Fin 1) (Fin 1) (Fin 4) where
  adj := bridgeAdj
  water := ∅
  graveyards := ∅
  initTerrains := fun τ => if τ = .flood then some 1 else none
  initBlockades := ∅
  orig := fun _ => 0
  orig_inj := by intro a b _; exact Subsingleton.elim a b
  dest := fun _ => 1
  eh := fun _ => 2
  orig_ne_eh := by intro _ _; decide
  stats := fun _ => ⟨2, 1, false, false, 1⟩
  lumbering := fun _ => false
  dmg := fun _ h _ => if h = 1 then 1 else 0
  hp := fun _ => 1
  hp_pos := fun _ => Nat.one_pos
  kill := fun _ => true
  necro := fun _ => true

/-- **Theorem F3a (`normalize_after_moves_strict_incomplete`).**
On `bridgeInst` (Flood blocking the sole melee bridge hex `1` to the enemy Necromancer at `2`):
1. Under strict post-`Moves` Cat F (holding `initTerrains` fixed during `Moves`), for **EVERY**
   destination declaration `dest : Fin 1 → Fin 4`, `¬ MovesRealizable (bridgeInst.withDest dest)`
   (ZERO legal winning move declarations exist!).
2. Yet a legal winning turn EXISTS using `normalize .flood` before moving
   (`[.normalize .flood, .move 0, .atk 0 0]`), AND ALSO using singleton terrain relocation
   (`[.placeTerrain .flood (.friendly 0) 3, .move 0, .atk 0 0]`)! -/
theorem normalize_after_moves_strict_incomplete :
    (∀ dest : Fin 1 → Fin 4, ¬ MovesRealizable (bridgeInst.withDest dest)) ∧
    (∃ s₁, Exec bridgeInst [.normalize .flood, .move 0, .atk 0 0] (start bridgeInst) s₁ ∧
      movesGoal bridgeInst s₁) ∧
    (∃ s₂, Exec bridgeInst [.placeTerrain .flood (.friendly 0) 3, .move 0, .atk 0 0] (start bridgeInst) s₂ ∧
      movesGoal bridgeInst s₂) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) No `dest` is `MovesRealizable` while `.flood` sits at hex `1`.
    intro dest hmoves
    rcases hmoves with ⟨tr, s_end, hex, hmc, hgoal⟩
    let J := bridgeInst.withDest dest
    suffices ∀ {t s₀ s₁}, Exec J t s₀ s₁ → (∀ a ∈ t, isMoveCombatAct a) →
        s₀.terrains .flood = some 1 → s₀.pos 0 ≠ 1 → s₀.dead = ∅ →
        s₁.pos 0 ≠ 1 ∧ s₁.dead = ∅ by
      have ⟨_, hd_end⟩ := this hex hmc (by simp [start, bridgeInst, TerrainTurnInst.withDest])
        (by simp [start, bridgeInst, TerrainTurnInst.withDest]) rfl
      rcases hgoal with ⟨e, hed, _⟩ | ⟨_, hk⟩
      · simp [hd_end] at hed
      · have h0d := hk 0 rfl
        simp [hd_end] at h0d
    intro t s₀ s₁ h
    induction h with
    | nil => intro _ _ hp hd; exact ⟨hp, hd⟩
    | @cons s s' a as ha _ ih =>
      intro hmc ht hp hd
      have ha_mc := hmc a (List.mem_cons_self ..)
      have hmc_r := fun x hx => hmc x (List.mem_cons_of_mem _ hx)
      cases a with
      | move u =>
        have hu0 : u = 0 := Subsingleton.elim u 0
        subst hu0
        have hdest_ne1 : dest 0 ≠ 1 := by
          intro hdest1
          rcases ha.2.2.2.2.1 with ⟨p, _, _, hlast, hent, _, _⟩
          have hpne : p ≠ [] := by
            intro hnil; subst hnil
            simp only [listLast, J, bridgeInst, TerrainTurnInst.withDest] at hlast
            exact absurd (hlast.trans hdest1) (by decide)
          have h1mem : (1 : Fin 4) ∈ p := by
            have := @listLast_mem _ (J.orig 0) _ hpne
            rw [hlast] at this
            simpa [J, TerrainTurnInst.withDest, hdest1] using this
          have hall := (hent 1 h1mem).2.2 .flood ht
          simp [J, bridgeInst, TerrainTurnInst.withDest, terrainAllowsEntry] at hall
        exact ih hmc_r ht (by simpa [apply, J, TerrainTurnInst.withDest] using hdest_ne1) hd
      | cycle S =>
        obtain ⟨hneS, hS, _, _⟩ := ha
        have h0S : (0 : Fin 1) ∈ S := by
          rcases hneS with ⟨w, hw⟩
          exact (Subsingleton.elim w 0) ▸ hw
        have hdest_ne1 : dest 0 ≠ 1 := by
          intro hdest1
          rcases (hS 0 h0S).2.2.2.2 with ⟨p, _, _, hlast, hent, _, _⟩
          have hpne : p ≠ [] := by
            intro hnil; subst hnil
            simp only [listLast, J, bridgeInst, TerrainTurnInst.withDest] at hlast
            exact absurd (hlast.trans hdest1) (by decide)
          have h1mem : (1 : Fin 4) ∈ p := by
            have := @listLast_mem _ (J.orig 0) _ hpne
            rw [hlast] at this
            simpa [J, TerrainTurnInst.withDest, hdest1] using this
          have hall := (hent 1 h1mem).2.2 .flood ht
          simp [J, bridgeInst, TerrainTurnInst.withDest, terrainAllowsEntry] at hall
        exact ih hmc_r ht (by simpa [apply, h0S, J, TerrainTurnInst.withDest] using hdest_ne1) hd
      | atk u e =>
        have hu0 : u = 0 := Subsingleton.elim u 0
        subst hu0
        have hdmg := ha.2.2.2.2.2.2
        simp [J, bridgeInst, TerrainTurnInst.withDest, hp] at hdmg
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
  · -- (2) `[.normalize .flood, .move 0, .atk 0 0]` wins!
    have h1 : enabled bridgeInst (start bridgeInst) (.normalize .flood) := by
      simp [enabled, start, bridgeInst]
    let s1 := apply bridgeInst (start bridgeInst) (.normalize .flood)
    have h2 : enabled bridgeInst s1 (.move 0) := by
      refine ⟨by decide, by simp [s1, apply, start], by simp [s1, apply, start], by simp [s1, apply, start], ?_, ?_⟩
      · refine ⟨[1], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh
          simp only [List.mem_singleton] at hh; subst hh
          refine ⟨by simp [s1, apply, start, bridgeInst], by simp [bridgeInst], fun τ hτ => ?_⟩
          cases τ <;> simp [s1, apply, start, bridgeInst] at hτ
        · intro h hh _ e _; simp only [List.mem_singleton] at hh; subst hh; fin_cases e; decide
        · intro _ e _; fin_cases e; decide
      · intro w; have : w = 0 := Subsingleton.elim w 0; subst this; decide
    let s2 := apply bridgeInst s1 (.move 0)
    have h3 : enabled bridgeInst s2 (.atk 0 0) := by
      refine ⟨by simp [s2, s1, apply, start], by simp [s2, s1, apply, start],
        by simp [bridgeInst], fun _ => by simp [s2, s1, apply],
        by simp [s2, s1, apply, start], by simp [bridgeInst], by simp [s2, s1, apply, bridgeInst]⟩
    refine ⟨apply bridgeInst s2 (.atk 0 0), .cons h1 (.cons h2 (.cons h3 .nil)), Or.inl ⟨0, ?_, rfl⟩⟩
    simp [s2, s1, apply, start, bridgeInst]
  · -- (3) `[.placeTerrain .flood (.friendly 0) 3, .move 0, .atk 0 0]` ALSO wins!
    have h1 : enabled bridgeInst (start bridgeInst) (.placeTerrain .flood (.friendly 0) 3) := by
      refine ⟨⟨by simp [bridgeInst], by simp [bridgeInst], ?_, ?_, ?_⟩,
        by simp [start], by decide⟩
      · intro u; have : u = 0 := Subsingleton.elim u 0; subst this; decide
      · intro e _; fin_cases e; decide
      · intro τ; cases τ <;> simp [start, bridgeInst]
    let s1 := apply bridgeInst (start bridgeInst) (.placeTerrain .flood (.friendly 0) 3)
    have h2 : enabled bridgeInst s1 (.move 0) := by
      refine ⟨by decide, by simp [s1, apply, start], by simp [s1, apply, start], by simp [s1, apply, start], ?_, ?_⟩
      · refine ⟨[1], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh
          simp only [List.mem_singleton] at hh; subst hh
          refine ⟨by simp [s1, apply, start, bridgeInst], by simp [bridgeInst], fun τ hτ => ?_⟩
          cases τ <;> simp [s1, apply, start, bridgeInst] at hτ
        · intro h hh _ e _; simp only [List.mem_singleton] at hh; subst hh; fin_cases e; decide
        · intro _ e _; fin_cases e; decide
      · intro w; have : w = 0 := Subsingleton.elim w 0; subst this; decide
    let s2 := apply bridgeInst s1 (.move 0)
    have h3 : enabled bridgeInst s2 (.atk 0 0) := by
      refine ⟨by simp [s2, s1, apply, start], by simp [s2, s1, apply, start],
        by simp [bridgeInst], fun _ => by simp [s2, s1, apply],
        by simp [s2, s1, apply, start], by simp [bridgeInst], by simp [s2, s1, apply, bridgeInst]⟩
    refine ⟨apply bridgeInst s2 (.atk 0 0), .cons h1 (.cons h2 (.cons h3 .nil)), Or.inl ⟨0, ?_, rfl⟩⟩
    simp [s2, s1, apply, start, bridgeInst]

/-! ### Theorem F3b: Optimistic Post-`Moves` + Deferred Terrain Clearing is NP-Complete -/

/-- A Hitting Set instance: universe `V`, family of sets `sets : C → Finset V`, budget `k`. -/
structure HittingSetInst (V C : Type) [Fintype V] [Fintype C] [DecidableEq V] [DecidableEq C] where
  sets : C → Finset V
  budget : ℕ

/-- Whether `hs` has a hitting set `S` of size `≤ hs.budget`. -/
def HittingSetExists {V C : Type} [Fintype V] [Fintype C] [DecidableEq V] [DecidableEq C]
    (hs : HittingSetInst V C) : Prop :=
  ∃ S : Finset V, S.card ≤ hs.budget ∧ ∀ c : C, ∃ v ∈ hs.sets c, v ∈ S

/-- Optimistic terrain-clearing feasibility instance: movers `U` walk a hex graph `H` containing
clearable terrain tiles `T` (each `t : T` blocks hex `tileHex t` unless cleared in `S`), subject
to clearing budget `budget`. -/
structure OptimisticTerrainClearInst (U H T : Type)
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T] where
  adj : H → H → Bool
  tileHex : T → H
  tileHex_inj : Function.Injective tileHex
  orig : U → H
  dest : U → H
  speed : U → ℕ
  budget : ℕ

/-- Mover `u` can reach `dest u` after clearing terrain subset `S ⊆ T`. -/
def CanReachWithCleared {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) (S : Finset T) (u : U) : Prop :=
  ∃ p : List H,
    p.length ≤ inst.speed u ∧
    walkSteps inst.adj (inst.orig u) p = true ∧
    listLast (inst.orig u) p = inst.dest u ∧
    (∀ h ∈ p, ∀ t : T, inst.tileHex t = h → t ∈ S)

/-- Feasibility of an optimistic `Moves` node with deferred terrain clearing budget `budget`. -/
def OptimisticTerrainClearFeasible {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) : Prop :=
  ∃ S : Finset T, S.card ≤ inst.budget ∧ ∀ u : U, CanReachWithCleared inst S u

/-- Polynomial-time BFS/DP reachability check for NP membership certificate verification. -/
def stepReachable {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) (S : Finset T) (cur : Finset H) : Finset H :=
  cur ∪ univ.filter fun h =>
    (∃ x ∈ cur, inst.adj x h = true) ∧ (∀ t : T, inst.tileHex t = h → t ∈ S)

def reachableInSteps {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) (S : Finset T) (src : H) : ℕ → Finset H
  | 0 => {src}
  | k + 1 => stepReachable inst S (reachableInSteps inst S src k)

private theorem mem_reachableInSteps_iff {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) (S : Finset T) (src : H) :
    ∀ k dst, dst ∈ reachableInSteps inst S src k ↔
      ∃ p : List H, p.length ≤ k ∧ walkSteps inst.adj src p = true ∧
        listLast src p = dst ∧ (∀ h ∈ p, ∀ t : T, inst.tileHex t = h → t ∈ S) := by
  intro k
  induction k with
  | zero =>
    intro dst
    simp only [reachableInSteps, mem_singleton]
    constructor
    · rintro rfl; exact ⟨[], le_refl 0, rfl, rfl, by simp⟩
    · rintro ⟨p, hlen, _, hlast, _⟩
      cases p with
      | nil => exact hlast.symm
      | cons _ _ => simp at hlen
  | succ k ih =>
    intro dst
    simp only [reachableInSteps, stepReachable, mem_union, mem_filter, mem_univ, true_and]
    constructor
    · rintro (hcur | ⟨⟨x, hx, hadj⟩, hclr⟩)
      · obtain ⟨p, hlen, hwalk, hlast, hp⟩ := (ih dst).1 hcur
        exact ⟨p, Nat.le_succ_of_le hlen, hwalk, hlast, hp⟩
      · obtain ⟨p, hlen, hwalk, hlast, hp⟩ := (ih x).1 hx
        refine ⟨p ++ [dst], by simp; omega, ?_, ?_, ?_⟩
        · rw [walkSteps_append, hwalk, hlast]
          simp [walkSteps, hadj]
        · rw [listLast_append, hlast]; rfl
        · intro h hh t ht
          rcases List.mem_append.1 hh with hp' | hsing
          · exact hp h hp' t ht
          · simp only [List.mem_singleton] at hsing; subst hsing
            exact hclr t ht
    · rintro ⟨p, hlen, hwalk, hlast, hp⟩
      by_cases hle : p.length ≤ k
      · exact Or.inl ((ih dst).2 ⟨p, hle, hwalk, hlast, hp⟩)
      · rcases List.eq_nil_or_concat p with rfl | ⟨q, y, rfl⟩
        · simp at hle
        · rw [List.concat_eq_append] at hlen hwalk hlast hp
          have hy : y = dst := by simpa [listLast_append, listLast] using hlast
          subst hy
          rw [walkSteps_append] at hwalk
          simp only [Bool.and_eq_true, walkSteps, Bool.and_true] at hwalk
          right
          refine ⟨⟨listLast src q, (ih (listLast src q)).2 ⟨q, by simp at hlen; omega, hwalk.1, rfl,
            fun h hh => hp h (List.mem_append_left [y] hh)⟩, hwalk.2⟩,
            fun t ht => hp y (List.mem_append_right q (List.mem_singleton_self y)) t ht⟩

/-- Explicit decidable polynomial-time verifier for a clearing-set certificate `S : Finset T`. -/
def verifyClearCert {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) (S : Finset T) : Bool :=
  decide (S.card ≤ inst.budget ∧ ∀ u : U, inst.dest u ∈ reachableInSteps inst S (inst.orig u) (inst.speed u))

/-- **NP Membership (`optimistic_terrain_clear_in_np`)**: `OptimisticTerrainClearFeasible` admits an
explicit polynomial-time decidable certificate verifier (`verifyClearCert`). -/
theorem optimistic_terrain_clear_in_np {U H T : Type}
    [Fintype U] [Fintype H] [Fintype T] [DecidableEq U] [DecidableEq H] [DecidableEq T]
    (inst : OptimisticTerrainClearInst U H T) :
    OptimisticTerrainClearFeasible inst ↔ ∃ S : Finset T, verifyClearCert inst S = true := by
  simp only [OptimisticTerrainClearFeasible, verifyClearCert, decide_eq_true_eq,
    mem_reachableInSteps_iff, CanReachWithCleared]

/-- Board hexes for the HittingSet reduction (`|H| = 2|C| + |V|`, strictly linear size!). -/
inductive HSHex (V C : Type)
  | orig (c : C)
  | dest (c : C)
  | tile (v : V)
  deriving DecidableEq

instance {V C : Type} [Fintype V] [Fintype C] : Fintype (HSHex V C) :=
  Fintype.ofEquiv (C ⊕ C ⊕ V)
    { toFun := fun
        | .inl c => .orig c
        | .inr (.inl c) => .dest c
        | .inr (.inr v) => .tile v
      invFun := fun
        | .orig c => .inl c
        | .dest c => .inr (.inl c)
        | .tile v => .inr (.inr v)
      left_inv := by rintro (c | c | v) <;> rfl
      right_inv := by intro h; cases h <;> rfl }

/-- Linear-size reduction from `HittingSetInst V C` to `OptimisticTerrainClearInst`. -/
def encodeHS {V C : Type} [Fintype V] [Fintype C] [DecidableEq V] [DecidableEq C]
    (hs : HittingSetInst V C) : OptimisticTerrainClearInst C (HSHex V C) V where
  adj := fun a b =>
    match a, b with
    | .orig c, .tile v | .tile v, .orig c => decide (v ∈ hs.sets c)
    | .tile v, .dest c | .dest c, .tile v => decide (v ∈ hs.sets c)
    | _, _ => false
  tileHex := HSHex.tile
  tileHex_inj := fun _ _ h => by injection h
  orig := HSHex.orig
  dest := HSHex.dest
  speed := fun _ => 2
  budget := hs.budget

/-- **Theorem F3b (`normalize_after_moves_optimistic_np_complete`).**
Exact linear-size polynomial reduction from `HittingSet` into `OptimisticTerrainClearFeasible`:
deciding whether an optimistic `Moves` node has a budget-feasible deferred terrain clearing set is
**NP-complete** (together with `optimistic_terrain_clear_in_np`)! -/
theorem normalize_after_moves_optimistic_np_complete
    {V C : Type} [Fintype V] [Fintype C] [DecidableEq V] [DecidableEq C]
    (hs : HittingSetInst V C) :
    HittingSetExists hs ↔ OptimisticTerrainClearFeasible (encodeHS hs) := by
  constructor
  · rintro ⟨S, hcard, hhit⟩
    refine ⟨S, hcard, fun c => ?_⟩
    obtain ⟨v, hv_set, hv_S⟩ := hhit c
    refine ⟨[.tile v, .dest c], le_refl 2, ?_, rfl, ?_⟩
    · simp [encodeHS, walkSteps, hv_set]
    · intro h hh t ht
      simp only [encodeHS] at ht
      rcases List.mem_cons.1 hh with rfl | hh'
      · injection ht with htv; subst htv; exact hv_S
      · simp only [List.mem_singleton] at hh'; subst hh'; cases ht
  · rintro ⟨S, hcard, hreach⟩
    refine ⟨S, hcard, fun c => ?_⟩
    obtain ⟨p, hlen, hwalk, hlast, hclr⟩ := hreach c
    match p with
    | [] => simp [listLast, encodeHS] at hlast
    | [x] =>
      simp only [walkSteps, Bool.and_true, listLast, encodeHS] at hwalk hlast
      subst hlast; simp at hwalk
    | [x, y] =>
      simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast, encodeHS] at hwalk hlast
      subst hlast
      cases x with
      | tile v =>
        simp only [decide_eq_true_eq] at hwalk
        exact ⟨v, hwalk.1, hclr (.tile v) (List.mem_cons_self ..) v rfl⟩
      | orig _ => simp at hwalk
      | dest _ => simp at hwalk
    | _ :: _ :: _ :: _ => simp [encodeHS] at hlen

/-! ### Unreachable Dead-End Witness for Optimistic `Moves` (`Firestorm` + `Flood`, Budget = 1) -/

/-- Two disjoint 3-hex corridors: `0-1-2` blocked by `Firestorm` at `1`, and `3-4-5` blocked by
`Flood` at `4`. Each mover is individually clearable within budget `1`, yet BOTH together hit an
unreachable dead end when budget `= 1`! -/
def deadEndAdj (a b : Fin 6) : Bool :=
  match a.val, b.val with
  | 0, 1 | 1, 0 | 1, 2 | 2, 1 => true
  | 3, 4 | 4, 3 | 4, 5 | 5, 4 => true
  | _, _ => false

def deadEndInst : TerrainTurnInst (Fin 2) (Fin 0) (Fin 6) where
  adj := deadEndAdj
  water := ∅
  graveyards := ∅
  initTerrains := fun
    | .firestorm => some 1
    | .flood => some 4
    | _ => none
  initBlockades := ∅
  orig := fun u => if u = 0 then 0 else 3
  orig_inj := by intro a b h; fin_cases a <;> fin_cases b <;> simp_all
  dest := fun u => if u = 0 then 2 else 5
  eh := fun e => Fin.elim0 e
  orig_ne_eh := fun _ e => Fin.elim0 e
  stats := fun _ => ⟨1, 2, false, false, 1⟩
  lumbering := fun _ => false
  dmg := fun _ _ e => Fin.elim0 e
  hp := fun e => Fin.elim0 e
  hp_pos := fun e => Fin.elim0 e
  kill := fun e => Fin.elim0 e
  necro := fun e => Fin.elim0 e

/-- Count of `normalize` actions in a trace `tr`. -/
def countNormalize (tr : List (TAct U E H)) : ℕ :=
  tr.countP fun | .normalize _ => true | _ => false

/-- Actions allowed in a normalize-only turn (moves, cycles, attacks, and `normalize`). -/
def isMoveCombatOrNormalize : TAct U E H → Prop
  | .move _ | .cycle _ | .atk _ _ | .normalize _ => True
  | .placeTerrain _ _ _ | .placeBlockade _ _ => False

/-- **Concrete Unreachable Dead End (`optimistic_moves_unreachable_dead_end`).**
With clearing budget `1` (`countNormalize tr ≤ 1`):
1. Mover `0` alone IS realizable (`[.normalize .firestorm, .move 0]`),
2. Mover `1` alone IS realizable (`[.normalize .flood, .move 1]`),
3. Yet the optimistic joint `Moves` node (both mover `0` and mover `1` moving) is **UNREALIZABLE**
   with `≤ 1` `normalize` spell! -/
theorem optimistic_moves_unreachable_dead_end :
    (∃ tr s, Exec deadEndInst tr (start deadEndInst) s ∧
      (∀ a ∈ tr, isMoveCombatOrNormalize a) ∧ countNormalize tr ≤ 1 ∧ (0 : Fin 2) ∈ s.moved) ∧
    (∃ tr s, Exec deadEndInst tr (start deadEndInst) s ∧
      (∀ a ∈ tr, isMoveCombatOrNormalize a) ∧ countNormalize tr ≤ 1 ∧ (1 : Fin 2) ∈ s.moved) ∧
    (¬ ∃ tr s, Exec deadEndInst tr (start deadEndInst) s ∧
      (∀ a ∈ tr, isMoveCombatOrNormalize a) ∧ countNormalize tr ≤ 1 ∧ movesGoal deadEndInst s) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Mover 0 alone succeeds with 1 normalize.
    have h1 : enabled deadEndInst (start deadEndInst) (.normalize .firestorm) := by
      simp [enabled, start, deadEndInst]
    let s1 := apply deadEndInst (start deadEndInst) (.normalize .firestorm)
    have h2 : enabled deadEndInst s1 (.move 0) := by
      refine ⟨by decide, by simp [s1, apply, start], by simp [s1, apply, start], by simp [s1, apply, start], ?_, ?_⟩
      · refine ⟨[1, 2], by decide, by decide, rfl, ?_, fun _ _ _ e => Fin.elim0 e, fun _ e => Fin.elim0 e⟩
        intro h hh
        refine ⟨by simp [s1, apply, start, deadEndInst], by simp [deadEndInst], fun τ hτ => ?_⟩
        rcases List.mem_cons.1 hh with rfl | hh'
        · cases τ <;> simp [s1, apply, start, deadEndInst] at hτ
        · simp only [List.mem_singleton] at hh'; subst hh'
          cases τ <;> simp [s1, apply, start, deadEndInst] at hτ
      · intro w; fin_cases w <;> decide
    exact ⟨[.normalize .firestorm, .move 0], apply deadEndInst s1 (.move 0),
      .cons h1 (.cons h2 .nil),
      fun a ha => by
        rcases List.mem_cons.1 ha with rfl | ha'
        · exact trivial
        · simp only [List.mem_singleton] at ha'; subst ha'; exact trivial,
      by decide, by simp [apply]⟩
  · -- (2) Mover 1 alone succeeds with 1 normalize.
    have h1 : enabled deadEndInst (start deadEndInst) (.normalize .flood) := by
      simp [enabled, start, deadEndInst]
    let s1 := apply deadEndInst (start deadEndInst) (.normalize .flood)
    have h2 : enabled deadEndInst s1 (.move 1) := by
      refine ⟨by decide, by simp [s1, apply, start], by simp [s1, apply, start], by simp [s1, apply, start], ?_, ?_⟩
      · refine ⟨[4, 5], by decide, by decide, rfl, ?_, fun _ _ _ e => Fin.elim0 e, fun _ e => Fin.elim0 e⟩
        intro h hh
        refine ⟨by simp [s1, apply, start, deadEndInst], by simp [deadEndInst], fun τ hτ => ?_⟩
        rcases List.mem_cons.1 hh with rfl | hh'
        · cases τ <;> simp [s1, apply, start, deadEndInst] at hτ
        · simp only [List.mem_singleton] at hh'; subst hh'
          cases τ <;> simp [s1, apply, start, deadEndInst] at hτ
      · intro w; fin_cases w <;> decide
    exact ⟨[.normalize .flood, .move 1], apply deadEndInst s1 (.move 1),
      .cons h1 (.cons h2 .nil),
      fun a ha => by
        rcases List.mem_cons.1 ha with rfl | ha'
        · exact trivial
        · simp only [List.mem_singleton] at ha'; subst ha'; exact trivial,
      by decide, by simp [apply]⟩
  · -- (3) Both together require ≥ 2 normalizes!
    rintro ⟨tr, s_end, hex, hok, hcnt, hgoal⟩
    have hpath0 : ∀ p : List (Fin 6), p.length ≤ 2 → walkSteps deadEndAdj 0 p = true →
        listLast (0 : Fin 6) p = 2 → (1 : Fin 6) ∈ p := by
      intro p hlen hwalk hlast
      match p with
      | [] => simp [listLast] at hlast
      | [a] => simp only [walkSteps, Bool.and_true, listLast] at hwalk hlast; subst hlast; simp [deadEndAdj] at hwalk
      | [a, b] =>
        simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast] at hwalk hlast
        subst hlast; fin_cases a <;> simp [deadEndAdj] at hwalk; simp
      | _ :: _ :: _ :: _ => simp at hlen
    have hpath1 : ∀ p : List (Fin 6), p.length ≤ 2 → walkSteps deadEndAdj 3 p = true →
        listLast (3 : Fin 6) p = 5 → (4 : Fin 6) ∈ p := by
      intro p hlen hwalk hlast
      match p with
      | [] => simp [listLast] at hlast
      | [a] => simp only [walkSteps, Bool.and_true, listLast] at hwalk hlast; subst hlast; simp [deadEndAdj] at hwalk
      | [a, b] =>
        simp only [walkSteps, Bool.and_true, Bool.and_eq_true, listLast] at hwalk hlast
        subst hlast; fin_cases a <;> simp [deadEndAdj] at hwalk; simp
      | _ :: _ :: _ :: _ => simp at hlen
    -- Track: `countNormalize` must be at least the number of `{firestorm, flood}` cleared,
    -- and mover 0 requires `firestorm` cleared, mover 1 requires `flood` cleared!
    let cleared (s : TerrainSt (Fin 2) (Fin 0) (Fin 6)) : ℕ :=
      (if s.terrains .firestorm = none then 1 else 0) + (if s.terrains .flood = none then 1 else 0)
    have hinv : ∀ {t s₀ s₁}, Exec deadEndInst t s₀ s₁ → (∀ a ∈ t, isMoveCombatOrNormalize a) →
        ((0 : Fin 2) ∈ s₀.moved → s₀.terrains .firestorm = none) →
        ((1 : Fin 2) ∈ s₀.moved → s₀.terrains .flood = none) →
        (s₀.terrains .firestorm = some 1 ∨ s₀.terrains .firestorm = none) →
        (s₀.terrains .flood = some 4 ∨ s₀.terrains .flood = none) →
        ((0 : Fin 2) ∈ s₁.moved → s₁.terrains .firestorm = none) ∧
        ((1 : Fin 2) ∈ s₁.moved → s₁.terrains .flood = none) ∧
        cleared s₁ ≤ cleared s₀ + countNormalize t := by
      intro t s₀ s₁ h
      induction h with
      | nil => intro _ h0 h1 _ _; exact ⟨h0, h1, by simp [countNormalize]⟩
      | @cons s s' a as ha _ ih =>
        intro hok h0 h1 hf hfl
        have ha_ok := hok a (List.mem_cons_self ..)
        have hok_r := fun x hx => hok x (List.mem_cons_of_mem _ hx)
        cases a with
        | move u =>
          have h0' : (0 : Fin 2) ∈ (apply deadEndInst s (.move u)).moved → s.terrains .firestorm = none := by
            intro hm; simp only [apply, mem_insert] at hm
            rcases hm with rfl | hm
            · rcases ha.2.2.2.2.1 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
              have h1p := hpath0 p hlen hwalk hlast
              rcases hf with hfs | hfn
              · have hall := (hent 1 h1p).2.2 .firestorm hfs
                simp [deadEndInst, terrainAllowsEntry] at hall
              · exact hfn
            · exact h0 hm
          have h1' : (1 : Fin 2) ∈ (apply deadEndInst s (.move u)).moved → s.terrains .flood = none := by
            intro hm; simp only [apply, mem_insert] at hm
            rcases hm with rfl | hm
            · rcases ha.2.2.2.2.1 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
              have h4p := hpath1 p hlen hwalk hlast
              rcases hfl with hfs | hfn
              · have hall := (hent 4 h4p).2.2 .flood hfs
                simp [deadEndInst, terrainAllowsEntry] at hall
              · exact hfn
            · exact h1 hm
          obtain ⟨r0, r1, rc⟩ := ih hok_r h0' h1' hf hfl
          exact ⟨r0, r1, by simpa [countNormalize, cleared, apply] using rc⟩
        | cycle S =>
          have h0' : (0 : Fin 2) ∈ (apply deadEndInst s (.cycle S)).moved → s.terrains .firestorm = none := by
            intro hm; simp only [apply, mem_union] at hm
            rcases hm with hm | h0S
            · exact h0 hm
            · rcases (ha.2.1 0 h0S).2.2.2.2 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
              have h1p := hpath0 p hlen hwalk hlast
              rcases hf with hfs | hfn
              · have hall := (hent 1 h1p).2.2 .firestorm hfs
                simp [deadEndInst, terrainAllowsEntry] at hall
              · exact hfn
          have h1' : (1 : Fin 2) ∈ (apply deadEndInst s (.cycle S)).moved → s.terrains .flood = none := by
            intro hm; simp only [apply, mem_union] at hm
            rcases hm with hm | h1S
            · exact h1 hm
            · rcases (ha.2.1 1 h1S).2.2.2.2 with ⟨p, hlen, hwalk, hlast, hent, _, _⟩
              have h4p := hpath1 p hlen hwalk hlast
              rcases hfl with hfs | hfn
              · have hall := (hent 4 h4p).2.2 .flood hfs
                simp [deadEndInst, terrainAllowsEntry] at hall
              · exact hfn
          obtain ⟨r0, r1, rc⟩ := ih hok_r h0' h1' hf hfl
          exact ⟨r0, r1, by simpa [countNormalize, cleared, apply] using rc⟩
        | atk _ e => exact Fin.elim0 e
        | normalize τ =>
          have hf' : (apply deadEndInst s (.normalize τ)).terrains .firestorm = some 1 ∨
              (apply deadEndInst s (.normalize τ)).terrains .firestorm = none := by
            cases τ <;> simp [apply, hf]
          have hfl' : (apply deadEndInst s (.normalize τ)).terrains .flood = some 4 ∨
              (apply deadEndInst s (.normalize τ)).terrains .flood = none := by
            cases τ <;> simp [apply, hfl]
          have h0' : (0 : Fin 2) ∈ s.moved → (apply deadEndInst s (.normalize τ)).terrains .firestorm = none := by
            intro hm; cases τ <;> simp [apply, h0 hm]
          have h1' : (1 : Fin 2) ∈ s.moved → (apply deadEndInst s (.normalize τ)).terrains .flood = none := by
            intro hm; cases τ <;> simp [apply, h1 hm]
          have hstep_clr : cleared (apply deadEndInst s (.normalize τ)) ≤ cleared s + 1 := by
            cases τ with
            | firestorm =>
              simp only [cleared, apply, Function.update_self,
                Function.update_of_ne (show TerrainKind.flood ≠ .firestorm by decide)]
              split_ifs <;> omega
            | flood =>
              simp only [cleared, apply, Function.update_self,
                Function.update_of_ne (show TerrainKind.firestorm ≠ .flood by decide)]
              split_ifs <;> omega
            | earthquake =>
              simp only [cleared, apply,
                Function.update_of_ne (show TerrainKind.firestorm ≠ .earthquake by decide),
                Function.update_of_ne (show TerrainKind.flood ≠ .earthquake by decide)]
              omega
            | whirlwind =>
              simp only [cleared, apply,
                Function.update_of_ne (show TerrainKind.firestorm ≠ .whirlwind by decide),
                Function.update_of_ne (show TerrainKind.flood ≠ .whirlwind by decide)]
              omega
            | quicksand =>
              simp only [cleared, apply,
                Function.update_of_ne (show TerrainKind.firestorm ≠ .quicksand by decide),
                Function.update_of_ne (show TerrainKind.flood ≠ .quicksand by decide)]
              omega
          obtain ⟨r0, r1, rc⟩ := ih hok_r h0' h1' hf' hfl'
          refine ⟨r0, r1, ?_⟩
          have hcnt_cons : countNormalize (.normalize τ :: as) = countNormalize as + 1 := by
            simp [countNormalize]
          omega
        | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_ok
    obtain ⟨r0, r1, rc⟩ := hinv hex hok (by simp [start]) (by simp [start])
      (Or.inl rfl) (Or.inl rfl)
    rcases hgoal with ⟨e, _, _⟩ | ⟨hm, _⟩
    · exact Fin.elim0 e
    · have hf0 : s_end.terrains .firestorm = none := r0 (hm 0 (by decide))
      have hfl1 : s_end.terrains .flood = none := r1 (hm 1 (by decide))
      have hclr_end : cleared s_end = 2 := by simp [cleared, hf0, hfl1]
      have hclr_start : cleared (start deadEndInst) = 0 := by simp [cleared, start, deadEndInst]
      omega


/-! ## Section 5: `normalize` Commutation, Mid-Turn Relocation Incompleteness, & `blockade` Anti-Monotonicity -/

/-- Whether action `a` does not modify terrain kind `τ`. -/
def doesNotTouchTerrain (τ : TerrainKind) : TAct U E H → Prop
  | .normalize τ' => τ' ≠ τ
  | .placeTerrain τ' _ _ => τ' ≠ τ
  | _ => True

/-- Single-step left-commutation of `normalize τ` past any action `a` not touching `τ`. -/
theorem normalize_commutes_left {I : TerrainTurnInst U E H} {s : TerrainSt U E H}
    {τ : TerrainKind} {a : TAct U E H}
    (hpres : s.terrains τ ≠ none) (hnt : doesNotTouchTerrain τ a) (ha : enabled I s a) :
    enabled I s (.normalize τ) ∧
    enabled I (apply I s (.normalize τ)) a ∧
    apply I (apply I s (.normalize τ)) a = apply I (apply I s a) (.normalize τ) := by
  refine ⟨hpres, ?_, ?_⟩
  · cases a with
    | move u =>
      exact ⟨ha.1, ha.2.1, ha.2.2.1, ha.2.2.2.1, CanReach_mono_remove_terrain ha.2.2.2.2.1, ha.2.2.2.2.2⟩
    | cycle S =>
      refine ⟨ha.1, fun u hu => ?_, ha.2.2.1, ha.2.2.2⟩
      obtain ⟨h1, h2, h3, h4, h5⟩ := ha.2.1 u hu
      exact ⟨h1, h2, h3, h4, CanReach_mono_remove_terrain h5⟩
    | atk u e => exact ha
    | normalize τ' =>
      have hne : τ' ≠ τ := hnt
      simpa [enabled, apply, Function.update_of_ne hne] using ha
    | placeTerrain τ' anc h =>
      obtain ⟨hpl, hanc⟩ := ha
      refine ⟨⟨hpl.1, hpl.2.1, hpl.2.2.1, hpl.2.2.2.1, fun τ'' => ?_⟩, hanc⟩
      simp only [apply]
      by_cases heq : τ'' = τ
      · subst heq; simp
      · simp [Function.update_of_ne heq, hpl.2.2.2.2 τ'']
    | placeBlockade u h =>
      obtain ⟨hpl, hnb, hnex, hadj⟩ := ha
      refine ⟨⟨hpl.1, hpl.2.1, hpl.2.2.1, hpl.2.2.2.1, fun τ'' => ?_⟩, hnb, hnex, hadj⟩
      simp only [apply]
      by_cases heq : τ'' = τ
      · subst heq; simp
      · simp [Function.update_of_ne heq, hpl.2.2.2.2 τ'']
  · cases a with
    | move _ | cycle _ | atk _ _ | placeBlockade _ _ => rfl
    | normalize τ' =>
      have hne : τ' ≠ τ := hnt
      ext <;> simp [apply, Function.update_comm hne]
    | placeTerrain τ' anc h =>
      have hne : τ' ≠ τ := hnt
      ext <;> simp [apply, Function.update_comm hne]

/-- **Addendum Theorem 1 (`normalize_commutes_to_t0`).**
Because `normalize τ` has NO anchor/destination precondition and only enlarges `canEnter` and
`isEmptyPlain`, ANY valid turn trace normalizing an initially on-board terrain `τ` (without
previously relocating `τ`) commutes `.normalize τ` all the way to `t = 0` (`F-Pre`) reaching the
**EXACT SAME FINAL STATE `s_final`** — zero loss of completeness! -/
theorem normalize_commutes_to_t0
    (I : TerrainTurnInst U E H) (τ : TerrainKind)
    {tr₁ tr₂ : List (TAct U E H)} {s_final : TerrainSt U E H}
    (hon : I.initTerrains τ ≠ none)
    (hnt : ∀ a ∈ tr₁, doesNotTouchTerrain τ a)
    (hex : Exec I (tr₁ ++ [.normalize τ] ++ tr₂) (start I) s_final) :
    Exec I (.normalize τ :: (tr₁ ++ tr₂)) (start I) s_final := by
  suffices ∀ (t : List (TAct U E H)) {s₀ : TerrainSt U E H},
      s₀.terrains τ ≠ none →
      (∀ a ∈ t, doesNotTouchTerrain τ a) →
      Exec I (t ++ [.normalize τ] ++ tr₂) s₀ s_final →
      Exec I (.normalize τ :: (t ++ tr₂)) s₀ s_final from
    this tr₁ hon hnt hex
  intro t
  induction t with
  | nil =>
    intro s₀ _ _ h
    simpa using h
  | cons a as ih =>
    intro s₀ hpres hnt_cur h
    simp only [List.cons_append] at h ⊢
    cases h with
    | cons ha hex_rest =>
      have hnt_a : doesNotTouchTerrain τ a := hnt_cur a (List.mem_cons_self ..)
      have hnt_as : ∀ x ∈ as, doesNotTouchTerrain τ x := fun x hx => hnt_cur x (List.mem_cons_of_mem _ hx)
      have hpres' : (apply I s₀ a).terrains τ ≠ none := by
        cases a with
        | move _ | cycle _ | atk _ _ | placeBlockade _ _ => exact hpres
        | normalize τ' =>
          have hne : τ' ≠ τ := hnt_a
          simpa [apply, Function.update_of_ne hne.symm] using hpres
        | placeTerrain τ' _ _ =>
          have hne : τ' ≠ τ := hnt_a
          simpa [apply, Function.update_of_ne hne.symm] using hpres
      have hrec := ih hpres' hnt_as hex_rest
      cases hrec with
      | cons _ hex_tail =>
        obtain ⟨hnorm, ha_after, hcomm⟩ := normalize_commutes_left hpres hnt_a ha
        rw [← hcomm] at hex_tail
        exact .cons hnorm (.cons ha_after hex_tail)

/-! ### Addendum Theorem 2: Mid-Turn Singleton Terrain Relocation (`F-Pre` Incompleteness) -/

/-- 6-hex witness:
- `0 - 1 - 2` where `1 ∈ water` (NOT empty plain!), `2` is the ONLY empty plain hex on the board
  (adjacent ONLY to `1`), and flying unit `0` starts at `0` (`dest 0 = 1`).
- `3 - 4 - 5` where `.flood` sits at `4`, ground attacker `1` starts at `3` (`dest 1 = 4`,
  `dmg 1 4 0 = 1`), and enemy Necromancer `0` sits at `5` (exhausted).
At `t = 0`, NO `placeTerrain` is enabled (even for `terraform`), and NO pure `Moves` wins;
yet `[.move 0, .placeTerrain .flood (.friendly 0) 2, .move 1, .atk 1 0]` WINS! -/
def midturnAdj (a b : Fin 6) : Bool :=
  match a.val, b.val with
  | 0, 1 | 1, 0 | 1, 2 | 2, 1 => true
  | 3, 4 | 4, 3 | 4, 5 | 5, 4 => true
  | _, _ => false

def midturnInst : TerrainTurnInst (Fin 2) (Fin 1) (Fin 6) where
  adj := midturnAdj
  water := {1}
  graveyards := ∅
  initTerrains := fun τ => if τ = .flood then some 4 else none
  initBlockades := ∅
  orig := fun u => if u = 0 then 0 else 3
  orig_inj := by intro a b h; fin_cases a <;> fin_cases b <;> simp_all
  dest := fun u => if u = 0 then 1 else 4
  eh := fun _ => 5
  orig_ne_eh := by intro u e; fin_cases u <;> decide
  stats := fun u =>
    if u = 0 then ⟨2, 1, true, false, 1⟩ else ⟨2, 1, false, false, 1⟩
  lumbering := fun _ => false
  dmg := fun u h _ => if u = 1 ∧ h = 4 then 1 else 0
  hp := fun _ => 1
  hp_pos := fun _ => Nat.one_pos
  kill := fun _ => true
  necro := fun _ => true
  enemyExhausted := fun _ => true

/-- **Addendum Theorem 2 (`midturn_relocation_fpre_incomplete`).**
Putting singleton terrain relocation strictly in `F-Pre` (before `Moves`) is **incomplete**:
1. At `t = 0`, ZERO `placeTerrain` actions (friendly OR enemy anchor!) are enabled on `midturnInst`.
2. Without relocating `.flood`, for EVERY `dest : Fin 2 → Fin 6`, `¬ MovesRealizable (midturnInst.withDest dest)`.
3. Yet the mid-turn move-then-relocate-then-combat trace
   `[.move 0, .placeTerrain .flood (.friendly 0) 2, .move 1, .atk 1 0]` is legal and kills the enemy Necromancer! -/
theorem midturn_relocation_fpre_incomplete :
    (∀ τ a h, ¬ enabled midturnInst (start midturnInst) (.placeTerrain τ a h)) ∧
    (∀ dest : Fin 2 → Fin 6, ¬ MovesRealizable (midturnInst.withDest dest)) ∧
    (∃ s_win, Exec midturnInst [.move 0, .placeTerrain .flood (.friendly 0) 2, .move 1, .atk 1 0]
      (start midturnInst) s_win ∧ movesGoal midturnInst s_win) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) No `placeTerrain` is enabled at `t = 0`.
    intro τ a h hen
    obtain ⟨hplain, hanc⟩ := hen
    fin_cases h
    · exact hplain.2.2.1 0 rfl
    · exact hplain.1 (by simp [midturnInst])
    · cases a with
      | friendly u =>
        have hadj := hanc.2
        fin_cases u <;> simp [start, midturnInst, midturnAdj] at hadj
      | enemy e =>
        have hexh := hanc.2.1
        simp [midturnInst] at hexh
    · exact hplain.2.2.1 1 rfl
    · exact hplain.2.2.2.2 .flood (by simp [start, midturnInst])
    · exact hplain.2.2.2.1 0 (by simp [start]) rfl
  · -- (2) No pure-`Moves` declaration can win while `.flood` remains at `4`.
    intro dest hmoves
    rcases hmoves with ⟨tr, s_end, hex, hmc, hgoal⟩
    let J := midturnInst.withDest dest
    suffices ∀ {t s₀ s₁}, Exec J t s₀ s₁ → (∀ a ∈ t, isMoveCombatAct a) →
        s₀.terrains .flood = some 4 → s₀.pos 1 ≠ 4 → s₀.dead = ∅ →
        s₁.pos 1 ≠ 4 ∧ s₁.dead = ∅ by
      have ⟨_, hd_end⟩ := this hex hmc (by simp [start, midturnInst, TerrainTurnInst.withDest])
        (by simp [start, midturnInst, TerrainTurnInst.withDest]) rfl
      rcases hgoal with ⟨e, hed, _⟩ | ⟨_, hk⟩
      · simp [hd_end] at hed
      · have h0d := hk 0 rfl
        simp [hd_end] at h0d
    intro t s₀ s₁ h
    induction h with
    | nil => intro _ _ hp hd; exact ⟨hp, hd⟩
    | @cons s s' a as ha _ ih =>
      intro hmc ht hp hd
      have ha_mc := hmc a (List.mem_cons_self ..)
      have hmc_r := fun x hx => hmc x (List.mem_cons_of_mem _ hx)
      cases a with
      | move u =>
        by_cases hu1 : u = 1
        · subst hu1
          have hdest_ne4 : dest 1 ≠ 4 := by
            intro hdest4
            rcases ha.2.2.2.2.1 with ⟨p, _, _, hlast, hent, _, _⟩
            have hpne : p ≠ [] := by
              intro hnil; subst hnil
              simp only [listLast, J, midturnInst, TerrainTurnInst.withDest] at hlast
              exact absurd (hlast.trans hdest4) (by decide)
            have h4mem : (4 : Fin 6) ∈ p := by
              have := @listLast_mem _ (J.orig 1) _ hpne; rw [hlast] at this
              simpa [J, TerrainTurnInst.withDest, hdest4] using this
            have hall := (hent 4 h4mem).2.2 .flood ht
            simp [J, midturnInst, TerrainTurnInst.withDest, terrainAllowsEntry] at hall
          exact ih hmc_r ht (by simpa [apply, J, TerrainTurnInst.withDest] using hdest_ne4) hd
        · exact ih hmc_r ht (by simpa [apply, Function.update_of_ne (Ne.symm hu1)] using hp) hd
      | cycle S =>
        by_cases h1S : (1 : Fin 2) ∈ S
        · have hdest_ne4 : dest 1 ≠ 4 := by
            intro hdest4
            rcases (ha.2.1 1 h1S).2.2.2.2 with ⟨p, _, _, hlast, hent, _, _⟩
            have hpne : p ≠ [] := by
              intro hnil; subst hnil
              simp only [listLast, J, midturnInst, TerrainTurnInst.withDest] at hlast
              exact absurd (hlast.trans hdest4) (by decide)
            have h4mem : (4 : Fin 6) ∈ p := by
              have := @listLast_mem _ (J.orig 1) _ hpne; rw [hlast] at this
              simpa [J, TerrainTurnInst.withDest, hdest4] using this
            have hall := (hent 4 h4mem).2.2 .flood ht
            simp [J, midturnInst, TerrainTurnInst.withDest, terrainAllowsEntry] at hall
          exact ih hmc_r ht (by simpa [apply, h1S, J, TerrainTurnInst.withDest] using hdest_ne4) hd
        · exact ih hmc_r ht (by simpa [apply, h1S] using hp) hd
      | atk u e =>
        have hdmg := ha.2.2.2.2.2.2
        fin_cases u
        · simp [J, midturnInst, TerrainTurnInst.withDest] at hdmg
        · simp [J, midturnInst, TerrainTurnInst.withDest, hp] at hdmg
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_mc
  · -- (3) Mid-turn move-then-relocate-then-combat WINS!
    have hm0 : enabled midturnInst (start midturnInst) (.move 0) := by
      refine ⟨by decide, by simp [start], by simp [start], by simp [start], ?_, ?_⟩
      · refine ⟨[1], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh; simp only [List.mem_singleton] at hh; subst hh
          refine ⟨by simp [start, midturnInst], by simp [midturnInst], fun τ hτ => ?_⟩
          cases τ <;> simp [start, midturnInst] at hτ
        · intro _ _ hfly; simp [midturnInst] at hfly
        · intro _ e _; fin_cases e; decide
      · intro w; fin_cases w <;> decide
    let s1 := apply midturnInst (start midturnInst) (.move 0)
    have hrel : enabled midturnInst s1 (.placeTerrain .flood (.friendly 0) 2) := by
      refine ⟨⟨by simp [midturnInst], by simp [midturnInst], ?_, ?_, ?_⟩,
        by simp [s1, apply, start, midturnInst], by simp [s1, apply, midturnInst, midturnAdj]⟩
      · intro u; fin_cases u <;> simp [s1, apply, start, midturnInst]
      · intro e _; fin_cases e; decide
      · intro τ; cases τ <;> simp [s1, apply, start, midturnInst]
    let s2 := apply midturnInst s1 (.placeTerrain .flood (.friendly 0) 2)
    have hm1 : enabled midturnInst s2 (.move 1) := by
      refine ⟨by decide, by simp [s2, s1, apply, start], by simp [s2, s1, apply, start],
        by simp [s2, s1, apply, start], ?_, ?_⟩
      · refine ⟨[4], by decide, by decide, rfl, ?_, ?_, ?_⟩
        · intro h hh; simp only [List.mem_singleton] at hh; subst hh
          refine ⟨by simp [s2, s1, apply, start, midturnInst], by simp [midturnInst], fun τ hτ => ?_⟩
          cases τ <;> simp [s2, s1, apply, start, midturnInst] at hτ
        · intro h hh _ e _; simp only [List.mem_singleton] at hh; subst hh; fin_cases e; decide
        · intro _ e _; fin_cases e; decide
      · intro w; fin_cases w <;> simp [s2, s1, apply, start, midturnInst]
    let s3 := apply midturnInst s2 (.move 1)
    have hatk : enabled midturnInst s3 (.atk 1 0) := by
      refine ⟨by simp [s3, s2, s1, apply, start], by simp [s3, s2, s1, apply, start],
        by simp [midturnInst], fun _ => by simp [s3, s2, s1, apply],
        by simp [s3, s2, s1, apply, start], by simp [midturnInst], by simp [s3, s2, s1, apply, midturnInst]⟩
    refine ⟨apply midturnInst s3 (.atk 1 0), .cons hm0 (.cons hrel (.cons hm1 (.cons hatk .nil))),
      Or.inl ⟨0, ?_, rfl⟩⟩
    simp [s3, s2, s1, apply, start, midturnInst]

/-! ### Why `blockade` Lives Cleanly in Cat G / `EndSpells` (`blockade_never_unblocks`) -/

/-- Whether an action is move/combat or `placeBlockade`. -/
def isMoveCombatOrBlockade : TAct U E H → Prop
  | .move _ | .cycle _ | .atk _ _ | .placeBlockade _ _ => True
  | .normalize _ | .placeTerrain _ _ _ => False

/-- **Theorem (`blockade_never_unblocks`).**
Unlike singleton terrains (`firestorm`/`earthquake`/`flood`/`whirlwind`), `blockade` is strictly
anti-monotone (it NEVER removes or relocates any existing obstacle):
1. Dropping every `.placeBlockade` action from any move/combat+blockade execution yields a valid
   pure move/combat execution reaching the exact same unit positions, dead enemies, and `movesGoal`
   (`blockade` can NEVER unblock a move or enable an attack!).
2. Consequently, `blockade` NEVER needs `F-Pre` and lives cleanly in Cat G / `EndSpells`
   (`O(1)` per ready post-move anchor via Theorem F1, or optional `O(|U|·|H|)` for a single
   pre-act anchor via Theorem F2b). -/
theorem blockade_never_unblocks (I : TerrainTurnInst U E H) :
    (∀ tr s_end, Exec I tr (start I) s_end → (∀ a ∈ tr, isMoveCombatOrBlockade a) →
      movesGoal I s_end → MovesRealizable I) ∧
    (∀ ops : List (PlacementOp U E H), PostMovePlacementsValid I ops →
      MovesRealizable I → Reach I (fullGoal I ops) (start I)) := by
  refine ⟨?_, fun ops hv hm => post_move_ready_anchor_zero_cost I ops hv hm⟩
  intro tr s_end hex hok hgoal
  -- Strip every `.placeBlockade` from `tr` while maintaining `s_clean.blockades ⊆ s_orig.blockades`
  -- and identical `pos`, `dead`, `moved`, `attacked`, `exhausted`, `acc`, `terrains`!
  suffices ∀ {t s₀ s₁ sc₀}, Exec I t s₀ s₁ → (∀ a ∈ t, isMoveCombatOrBlockade a) →
      sc₀.pos = s₀.pos → sc₀.dead = s₀.dead → sc₀.moved = s₀.moved →
      sc₀.attacked = s₀.attacked → sc₀.exhausted = s₀.exhausted →
      sc₀.acc = s₀.acc → sc₀.terrains = s₀.terrains →
      sc₀.blockades ⊆ s₀.blockades →
      ∃ tc sc₁, Exec I tc sc₀ sc₁ ∧ (∀ a ∈ tc, isMoveCombatAct a) ∧
        sc₁.pos = s₁.pos ∧ sc₁.dead = s₁.dead ∧ sc₁.moved = s₁.moved by
    obtain ⟨tc, sc₁, hexc, hmcc, _, hd, hm⟩ :=
      this hex hok rfl rfl rfl rfl rfl rfl rfl Subset.rfl
    refine ⟨tc, sc₁, hexc, hmcc, ?_⟩
    rcases hgoal with ⟨e, hed, hne⟩ | ⟨hmov, hkil⟩
    · exact Or.inl ⟨e, by simpa [hd] using hed, hne⟩
    · exact Or.inr ⟨fun u hdu => by simpa [hm] using hmov u hdu, fun e hke => by simpa [hd] using hkil e hke⟩
  intro t s₀ s₁ sc₀ h
  induction h generalizing sc₀ with
  | nil =>
    intro _ hp hd hm _ _ _ _ _
    exact ⟨[], sc₀, .nil, by simp, hp, hd, hm⟩
  | @cons s s' a as ha _ ih =>
    intro hok hp hd hm hatk hexh hacc ht hb
    have ha_ok := hok a (List.mem_cons_self ..)
    have hok_r := fun x hx => hok x (List.mem_cons_of_mem _ hx)
    cases a with
    | placeBlockade _ h_b =>
      exact ih hok_r hp hd hm hatk hexh hacc ht (hb.trans (subset_insert h_b _))
    | move u =>
      have hreach' : CanReach I u sc₀.dead sc₀.terrains sc₀.blockades (I.orig u) (I.dest u) := by
        rw [hd, ht]
        rcases ha.2.2.2.2.1 with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
        exact ⟨p, hlen, hwalk, hlast, fun x hx => canEnter_mono_subset hb (fun _ _ h => h) (hent x hx), hfly, hdst⟩
      have hen : enabled I sc₀ (.move u) :=
        ⟨ha.1, by simpa [hm] using ha.2.1, by simpa [hatk] using ha.2.2.1,
         by simpa [hexh] using ha.2.2.2.1, hreach', by simpa [hp] using ha.2.2.2.2.2⟩
      obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
        @ih (apply I sc₀ (.move u)) hok_r (by simp [apply, hp]) hd (by simp [apply, hm]) hatk hexh hacc ht hb
      exact ⟨.move u :: tc, sc₁, .cons hen hexc,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmcc x hx',
        hp', hd', hm'⟩
    | cycle S =>
      have hen : enabled I sc₀ (.cycle S) := by
        refine ⟨ha.1, fun u hu => ?_, ha.2.2.1, ha.2.2.2⟩
        obtain ⟨h1, h2, h3, h4, h5⟩ := ha.2.1 u hu
        refine ⟨h1, by simpa [hm] using h2, by simpa [hatk] using h3, by simpa [hexh] using h4, ?_⟩
        rw [hd, ht]
        rcases h5 with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
        exact ⟨p, hlen, hwalk, hlast, fun x hx => canEnter_mono_subset hb (fun _ _ h => h) (hent x hx), hfly, hdst⟩
      obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
        @ih (apply I sc₀ (.cycle S)) hok_r (by funext w; simp [apply, hp]) hd (by simp [apply, hm]) hatk hexh hacc ht hb
      exact ⟨.cycle S :: tc, sc₁, .cons hen hexc,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmcc x hx',
        hp', hd', hm'⟩
    | atk u e =>
      have hen : enabled I sc₀ (.atk u e) :=
        ⟨by simpa [hatk] using ha.1, by simpa [hexh] using ha.2.1,
         fun hl => by simpa [hm] using ha.2.2.1 hl, fun hdu => by simpa [hm] using ha.2.2.2.1 hdu,
         by simpa [hd] using ha.2.2.2.2.1, ha.2.2.2.2.2.1, by simpa [hp] using ha.2.2.2.2.2.2⟩
      obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
        @ih (apply I sc₀ (.atk u e)) hok_r hp (by simp [apply, hd, hacc, hp]) hm (by simp [apply, hatk]) hexh (by simp [apply, hacc, hp]) ht hb
      exact ⟨.atk u e :: tc, sc₁, .cons hen hexc,
        fun x hx => by
          rcases List.mem_cons.1 hx with rfl | hx'
          · exact trivial
          · exact hmcc x hx',
        hp', hd', hm'⟩
    | normalize _ | placeTerrain _ _ _ => exact False.elim ha_ok


/-! ## Section 6: Theorem F4 — Split Category F Architecture (`F-Pre` + `F-Post`) -/

/-- Pre-move terrain-clearing operations allowed in `F-Pre` (`Stage::TerrainClear`). -/
inductive PreClearOp (U E H : Type)
  | normalize (τ : TerrainKind)
  | relocate (τ : TerrainKind) (a : Anchor U E) (h : H)
  deriving DecidableEq

def PreClearOp.toAct : PreClearOp U E H → TAct U E H
  | .normalize τ => .normalize τ
  | .relocate τ a h => .placeTerrain τ a h

def PreClearOp.terrain : PreClearOp U E H → TerrainKind
  | .normalize τ => τ
  | .relocate τ _ _ => τ

/-- Resulting terrain map after applying `clears` in `F-Pre`. -/
def applyPreClearTerrains (T : TerrainKind → Option H) :
    List (PreClearOp U E H) → (TerrainKind → Option H)
  | [] => T
  | .normalize τ :: rest => applyPreClearTerrains (Function.update T τ none) rest
  | .relocate τ _ h :: rest => applyPreClearTerrains (Function.update T τ (some h)) rest

/-- Instance obtained after `F-Pre` fixes terrain geometry `applyPreClearTerrains I.initTerrains clears`. -/
def afterPreClear (I : TerrainTurnInst U E H) (clears : List (PreClearOp U E H)) :
    TerrainTurnInst U E H :=
  I.withTerrains (applyPreClearTerrains I.initTerrains clears)

/-- Validity of an `F-Pre` clearing prefix starting from `start I`: every operation acts on an
initially on-board terrain and executes legally at `t = 0` without moving or exhausting any unit. -/
def PreClearValid (I : TerrainTurnInst U E H) (clears : List (PreClearOp U E H)) : Prop :=
  (∀ op ∈ clears, op.terrain ∈ onBoardTerrains I) ∧
  Exec I (clears.map PreClearOp.toAct) (start I) (start (afterPreClear I clears))

/-- A Split Category F plan: `F-Pre` clearings, `Moves` destinations `dest'`, and `F-Post` placements. -/
structure SplitCatFPlan (U E H : Type) where
  clears : List (PreClearOp U E H)
  dest' : U → H
  postOps : List (PlacementOp U E H)

/-- Lift an execution on `I.withTerrains T'` from a state with `s.terrains = T'` into `I`
(identical transitions because `enabled` and `apply` read `s.terrains`, not `I.initTerrains`!). -/
theorem exec_withTerrains_iff {I : TerrainTurnInst U E H} {T' : TerrainKind → Option H}
    {tr : List (TAct U E H)} {s₀ s₁ : TerrainSt U E H} :
    Exec (I.withTerrains T') tr s₀ s₁ ↔ Exec I tr s₀ s₁ := by
  have hen_eq : ∀ s a, enabled (I.withTerrains T') s a ↔ enabled I s a := by
    intro s a; cases a <;> rfl
  have happ_eq : ∀ s a, apply (I.withTerrains T') s a = apply I s a := by
    intro s a; cases a <;> rfl
  constructor
  · intro h
    induction h with
    | nil => exact .nil
    | cons ha _ ih => exact .cons ((hen_eq _ _).1 ha) (by simpa [happ_eq] using ih)
  · intro h
    induction h with
    | nil => exact .nil
    | cons ha _ ih => exact .cons ((hen_eq _ _).2 ha) (by simpa [happ_eq] using ih)

/-- If the board has NO initial terrains (`onBoardTerrains I = ∅`), `Stage::TerrainClear` (`F-Pre`)
is completely inactive (only `clears = []` is valid — zero extra branching!). -/
theorem f_pre_inactive_when_no_terrains (I : TerrainTurnInst U E H)
    (hnone : onBoardTerrains I = ∅) (clears : List (PreClearOp U E H))
    (hv : PreClearValid I clears) : clears = [] := by
  cases clears with
  | nil => rfl
  | cons op _ =>
    have hmem := hv.1 op (List.mem_cons_self ..)
    rw [hnone] at hmem
    exact absurd hmem (notMem_empty _)

/-- Pure `normalize` operations in `F-Pre` strictly monotonically open `CanReach`. -/
theorem f_pre_normalize_monotone_opening (I : TerrainTurnInst U E H)
    (norms : List TerrainKind) (u : U) (D : Finset E) (B : Finset H) (src dst : H)
    (hr : CanReach I u D I.initTerrains B src dst) :
    CanReach I u D (applyPreClearTerrains I.initTerrains (norms.map (@PreClearOp.normalize U E H))) B src dst := by
  suffices ∀ (T : TerrainKind → Option H), CanReach I u D T B src dst →
      CanReach I u D (applyPreClearTerrains T (norms.map (@PreClearOp.normalize U E H))) B src dst from
    this I.initTerrains hr
  induction norms with
  | nil => intro T h; exact h
  | cons τ rest ih =>
    intro T h
    exact ih (Function.update T τ none) (CanReach_mono_remove_terrain h)

/-- **Theorem F4 (`split_cat_f_sound_complete_poly`).**
Master soundness, zero-dead-end, `CombatSplit` preservation, and completeness theorem for the
Split Category F Architecture (`F-Pre` `Stage::TerrainClear` + `F-Post` `Stage::TerrainPlace`):
1. **Soundness (Ready-Anchor `F-Post`):** Every valid `(clears, dest', postOps)` plan compiles to a
   legal `Reach` execution in `I.withDest dest'`.
2. **Zero Unreachable Dead Ends:** For ANY valid `F-Pre` clearing `clears`, EVERY realizable
   `Moves` node (`MovesRealizable ((afterPreClear I clears).withDest dest')`) has a valid `Skip`
   (`postOps = []`) completion in `F-Post`.
3. **Monotonicity & `CombatSplit` Preservation:** After `F-Pre` commits `clears`, terrain geometry
   remains static across all of `Fates`/`Moves`, so `Minions.CombatSplit.extend_noncombat_realizable`
   applies verbatim to `I_mid := afterPreClear I clears` and extends with any ready-anchor `postOps`.
4. **Completeness (Ready-Anchor & `k = 1` Pre-Act):**
   - Any turn trace consisting of valid `F-Pre` clearings + pure moves/combat + ready-anchor `F-Post`
     placements is realized by the Split Category F architecture.
   - Any fixed-moves turn trace with `F-Pre` clearings + `k = 1` pre-act placement is decided in
     `O(|U|·|H|)` by Theorem F2b (`single_pre_act_placement_exact_criterion`). -/
theorem split_cat_f_sound_complete_poly (I : TerrainTurnInst U E H) :
    -- (1) Soundness of Split Cat F with ready-anchor F-Post
    (∀ (plan : SplitCatFPlan U E H),
      let I' := I.withDest plan.dest'
      let I_mid := afterPreClear I' plan.clears
      PreClearValid I' plan.clears →
      MovesRealizable I_mid →
      PostMovePlacementsValid I_mid plan.postOps →
      Reach I' (fullGoal I' plan.postOps) (start I')) ∧
    -- (2) Zero unreachable dead ends (every `Moves` node after `F-Pre` has a valid `Skip` completion)
    (∀ (clears : List (PreClearOp U E H)) (dest' : U → H),
      let I' := I.withDest dest'
      PreClearValid I' clears →
      MovesRealizable (afterPreClear I' clears) →
      Reach I' (fullGoal I' []) (start I')) ∧
    -- (3) `CombatSplit` preservation after `F-Pre`
    (∀ (clears : List (PreClearOp U E H)) (C : Finset U) (dest' : U → H)
       (postOps : List (PlacementOp U E H)),
      let I_mid := afterPreClear I clears
      PreClearValid (I.withDest dest') clears →
      Minions.CombatSplit.CombatSet (toCombatBoardInst I_mid) C →
      Minions.CombatSplit.Realizable (Minions.CombatSplit.nullOutside (toCombatBoardInst I_mid) C) →
      Minions.CombatSplit.ValidNonCombat (toCombatBoardInst I_mid) C dest' →
      PostMovePlacementsValid (I_mid.withDest dest') postOps →
      Reach (I.withDest dest') (fullGoal (I.withDest dest') postOps) (start (I.withDest dest'))) ∧
    -- (4) Completeness for pre-clear + ready-anchor post-place (and `k = 1` pre-act via F2b)
    (∀ (clears : List (PreClearOp U E H)) (ops : List (PlacementOp U E H)),
      PreClearValid I clears →
      (∃ tr_m s_mid s_end,
        Exec I tr_m (start (afterPreClear I clears)) s_mid ∧
        (∀ a ∈ tr_m, isMoveCombatAct a) ∧
        movesGoal I s_mid ∧
        Exec I (ops.map PlacementOp.toAct) s_mid s_end ∧
        fullGoal I ops s_end) →
      MovesRealizable (afterPreClear I clears) ∧ Reach I (fullGoal I ops) (start I)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- (1) Soundness
    intro plan I' I_mid hpre hmoves hpost
    have hreach_mid := post_move_ready_anchor_zero_cost I_mid plan.postOps hpost hmoves
    rw [reach_iff_exists_exec] at hreach_mid ⊢
    obtain ⟨tr_rest, s_end, hex_rest, hg_end⟩ := hreach_mid
    have hex_rest' : Exec I' tr_rest (start I_mid) s_end := exec_withTerrains_iff.1 hex_rest
    exact ⟨plan.clears.map PreClearOp.toAct ++ tr_rest, s_end, hpre.2.append hex_rest', hg_end⟩
  · -- (2) Zero unreachable dead ends (`postOps = []`)
    intro clears dest' I' hpre hmoves
    have hpost_nil : PostMovePlacementsValid (afterPreClear I' clears) [] :=
      ⟨List.nodup_nil, List.nodup_nil, by simp, by simp⟩
    have hreach_mid := post_move_ready_anchor_zero_cost (afterPreClear I' clears) [] hpost_nil hmoves
    rw [reach_iff_exists_exec] at hreach_mid ⊢
    obtain ⟨tr_rest, s_end, hex_rest, hg_end⟩ := hreach_mid
    exact ⟨clears.map PreClearOp.toAct ++ tr_rest, s_end,
      hpre.2.append (exec_withTerrains_iff.1 hex_rest), hg_end⟩
  · -- (3) `CombatSplit` preservation after `F-Pre`
    intro clears C dest' postOps I_mid hpre hC hnull hV hpost
    have hreach_mid :=
      post_move_ready_anchor_preserves_combat_split I_mid C dest' postOps hC hnull hV hpost
    rw [reach_iff_exists_exec] at hreach_mid ⊢
    obtain ⟨tr_rest, s_end, hex_rest, hg_end⟩ := hreach_mid
    have hcomm_inst : I_mid.withDest dest' = afterPreClear (I.withDest dest') clears := rfl
    rw [hcomm_inst] at hex_rest hg_end
    exact ⟨clears.map PreClearOp.toAct ++ tr_rest, s_end,
      hpre.2.append (exec_withTerrains_iff.1 hex_rest), hg_end⟩
  · -- (4) Completeness
    intro clears ops hpre hex_full
    obtain ⟨tr_m, s_mid, s_end, hex_m, hmc_m, hg_m, hex_p, hg_end⟩ := hex_full
    refine ⟨⟨tr_m, s_mid, exec_withTerrains_iff.2 hex_m, hmc_m, hg_m⟩, ?_⟩
    exact reach_iff_exists_exec.2
      ⟨clears.map PreClearOp.toAct ++ tr_m ++ ops.map PlacementOp.toAct, s_end,
       (hpre.2.append hex_m).append hex_p, hg_end⟩


/-! ## Section 7: Theorem F5 — Bounded `|T₀| ≤ 4` FPT & Exact Post-`Moves` Relocation Validation -/

/-- Exact mask cardinality bound: on any real Minions board (`T₀ ⊆ standardTerrains`, `|T₀| ≤ 4`),
there are at most `2^4 = 16` clearing subsets `S ⊆ T₀`. -/
theorem standard_terrain_masks_card_le_16 (T₀ : Finset TerrainKind)
    (hsub : T₀ ⊆ standardTerrains) :
    T₀.powerset.card ≤ 16 := by
  rw [Finset.card_powerset]
  have hle : T₀.card ≤ 4 := (Finset.card_le_card hsub).trans (by rw [standardTerrains_card])
  exact (Nat.pow_le_pow_right (by norm_num) hle).trans (by norm_num)

/-- Exact permutation cardinality bound: for any relocated terrain subset `S_reloc ⊆ standardTerrains`
(`|S_reloc| ≤ 4`), there are at most `4! = 24` causal relocation orderings! -/
theorem standard_terrain_orders_card_le_24 (S_reloc : Finset TerrainKind)
    (hsub : S_reloc ⊆ standardTerrains) :
    Nat.factorial S_reloc.card ≤ 24 := by
  have hle : S_reloc.card ≤ 4 := (Finset.card_le_card hsub).trans (by rw [standardTerrains_card])
  have hmono : ∀ a b, a ≤ b → Nat.factorial a ≤ Nat.factorial b := fun _ _ h => Nat.factorial_le h
  exact (hmono _ 4 hle).trans (by decide)

/-- Terrain map obtained by clearing (normalizing) every terrain in mask `S`. -/
def clearTerrainMask (T : TerrainKind → Option H) (S : Finset TerrainKind) :
    TerrainKind → Option H :=
  fun τ => if τ ∈ S then none else T τ

private theorem exec_normalize_list (I : TerrainTurnInst U E H) :
    ∀ (l : List TerrainKind) (T : TerrainKind → Option H),
      l.Nodup → (∀ τ ∈ l, T τ ≠ none) →
      Exec I (l.map TAct.normalize)
        { start I with terrains := T }
        { start I with terrains := clearTerrainMask T l.toFinset } := by
  intro l
  induction l with
  | nil =>
    intro T _ _
    have heq : clearTerrainMask T (∅ : Finset TerrainKind) = T := by
      funext τ; simp [clearTerrainMask]
    simpa [heq] using Exec.nil
  | cons τ rest ih =>
    intro T hnodup hne
    simp only [List.nodup_cons] at hnodup
    have hen : enabled I { start I with terrains := T } (.normalize τ) :=
      hne τ (List.mem_cons_self ..)
    have hne_rest : ∀ τ' ∈ rest, Function.update T τ none τ' ≠ none := by
      intro τ' hτ'
      have hdiff : τ' ≠ τ := fun heq => hnodup.1 (heq ▸ hτ')
      simpa [Function.update_of_ne hdiff] using hne τ' (List.mem_cons_of_mem _ hτ')
    have hrec := ih (Function.update T τ none) hnodup.2 hne_rest
    have hfinal : clearTerrainMask (Function.update T τ none) rest.toFinset =
        clearTerrainMask T (τ :: rest).toFinset := by
      funext τ'
      simp only [clearTerrainMask, List.toFinset_cons, mem_insert]
      by_cases h1 : τ' = τ
      · subst h1; simp
      · simp [h1]
    rw [hfinal] at hrec
    exact .cons hen hrec

/-- **Addendum Theorem 3 (`bounded_4_terrain_fpt_bound`).**
Contrasting general `|T₀|` NP-completeness (Theorem F3b) with the real Minions board bound
`|T₀| ≤ 4`:
1. `(onBoardTerrains I).powerset.card ≤ 16` (`≤ 16` clearing masks).
2. For normalize-only clearing within budget `k`, feasibility is **EXACTLY** equivalent to a
   disjunction over the `≤ 16` static-terrain subproblems `MovesRealizable (I.withTerrains (clearTerrainMask I.initTerrains S))`! -/
theorem bounded_4_terrain_fpt_bound
    (I : TerrainTurnInst U E H)
    (hstd : onBoardTerrains I ⊆ standardTerrains)
    (budget : ℕ) :
    (onBoardTerrains I).powerset.card ≤ 16 ∧
    ((∃ tr s_end, Exec I tr (start I) s_end ∧
        (∀ a ∈ tr, isMoveCombatOrNormalize a) ∧
        countNormalize tr ≤ budget ∧
        movesGoal I s_end) ↔
     (∃ S ∈ (onBoardTerrains I).powerset,
        S.card ≤ budget ∧
        MovesRealizable (I.withTerrains (clearTerrainMask I.initTerrains S)))) := by
  refine ⟨standard_terrain_masks_card_le_16 (onBoardTerrains I) hstd, ?_⟩
  constructor
  · -- `(→)` Extract the set `S` of normalized on-board terrains and push all normalizes to `t = 0`!
    rintro ⟨tr, s_end, hex, hok, hcnt, hgoal⟩
    -- Collect the finset `S` of terrains normalized in `tr` that started on-board.
    let normSet (t : List (TAct U E H)) : Finset TerrainKind :=
      (t.filterMap fun | .normalize τ => some τ | _ => none).toFinset
    -- Bound `(normSet tr).card ≤ countNormalize tr` and show every `τ ∈ normSet tr` was on-board.
    have hcard_le : ∀ t : List (TAct U E H), (normSet t).card ≤ countNormalize t := by
      intro t
      induction t with
      | nil => simp [normSet, countNormalize]
      | cons a as ih =>
        cases a with
        | normalize τ =>
          simp only [normSet, countNormalize, List.filterMap_cons, List.toFinset_cons, List.countP_cons]
          exact (Finset.card_insert_le _ _).trans (Nat.add_le_add_right ih 1)
        | move _ | cycle _ | atk _ _ | placeTerrain _ _ _ | placeBlockade _ _ =>
          simpa [normSet, countNormalize, List.filterMap_cons, List.countP_cons] using ih
    have hsub_onboard : ∀ {t s₀ s₁}, Exec I t s₀ s₁ → (∀ a ∈ t, isMoveCombatOrNormalize a) →
        (∀ τ ∈ normSet t, (s₀.terrains τ).isSome) := by
      intro t s₀ s₁ h
      induction h with
      | nil => intro _ τ hτ; simp [normSet] at hτ
      | @cons s s' a as ha _ ih =>
        intro hok τ hτ
        have ha_ok := hok a (List.mem_cons_self ..)
        have hok_r := fun x hx => hok x (List.mem_cons_of_mem _ hx)
        cases a with
        | normalize τ₀ =>
          simp only [normSet, List.filterMap_cons, List.toFinset_cons, mem_insert] at hτ
          rcases hτ with rfl | hτ'
          · exact Option.isSome_iff_ne_none.2 ha
          · have hrec := ih hok_r τ hτ'
            by_cases heq : τ = τ₀
            · subst heq; exact Option.isSome_iff_ne_none.2 ha
            · simpa [apply, Function.update_of_ne heq] using hrec
        | move _ | cycle _ | atk _ _ =>
          exact ih hok_r τ (by simpa [normSet] using hτ)
        | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_ok
    let S := normSet tr
    have hS_sub : S ⊆ onBoardTerrains I := by
      intro τ hτ
      simp only [onBoardTerrains, mem_filter, mem_univ, true_and]
      exact hsub_onboard hex hok τ hτ
    -- Strip all `.normalize` from `tr` starting from `clearTerrainMask I.initTerrains S`!
    have hstrip' : ∀ {t s₀ s₁ sc₀}, Exec I t s₀ s₁ → (∀ a ∈ t, isMoveCombatOrNormalize a) →
        sc₀.pos = s₀.pos → sc₀.dead = s₀.dead → sc₀.moved = s₀.moved →
        sc₀.attacked = s₀.attacked → sc₀.exhausted = s₀.exhausted →
        sc₀.acc = s₀.acc → sc₀.blockades = s₀.blockades →
        (∀ τ h, sc₀.terrains τ = some h → s₀.terrains τ = some h) →
        (∀ τ ∈ normSet t, sc₀.terrains τ = none) →
        ∃ tc sc₁, Exec (I.withTerrains (clearTerrainMask I.initTerrains S)) tc sc₀ sc₁ ∧
          (∀ a ∈ tc, isMoveCombatAct a) ∧
          sc₁.pos = s₁.pos ∧ sc₁.dead = s₁.dead ∧ sc₁.moved = s₁.moved := by
      intro t s₀ s₁ sc₀ h
      induction h generalizing sc₀ with
      | nil =>
        intro _ hp hd hm _ _ _ _ _ _
        exact ⟨[], sc₀, .nil, by simp, hp, hd, hm⟩
      | @cons s s' a as ha _ ih =>
        intro hok hp hd hm hatk hexh hacc hb ht hclr_t
        have ha_ok := hok a (List.mem_cons_self ..)
        have hok_r := fun x hx => hok x (List.mem_cons_of_mem _ hx)
        cases a with
        | normalize τ₀ =>
          have hτ0_none : sc₀.terrains τ₀ = none :=
            hclr_t τ₀ (by simp [normSet])
          have ht' : ∀ τ h, sc₀.terrains τ = some h → (apply I s (.normalize τ₀)).terrains τ = some h := by
            intro τ h hτ
            by_cases heq : τ = τ₀
            · subst heq; rw [hτ0_none] at hτ; cases hτ
            · simp only [apply, Function.update_of_ne heq]; exact ht τ h hτ
          have hclr_r : ∀ τ ∈ normSet as, sc₀.terrains τ = none := fun τ hτ =>
            hclr_t τ (by simp [normSet, hτ])
          exact ih hok_r hp hd hm hatk hexh hacc hb ht' hclr_r
        | move u =>
          have hreach' : CanReach (I.withTerrains (clearTerrainMask I.initTerrains S)) u
              sc₀.dead sc₀.terrains sc₀.blockades (I.orig u) (I.dest u) := by
            rw [hd, hb]
            rcases ha.2.2.2.2.1 with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
            exact ⟨p, hlen, hwalk, hlast, fun x hx => canEnter_mono_subset Subset.rfl ht (hent x hx), hfly, hdst⟩
          have hen : enabled (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.move u) :=
            ⟨ha.1, by simpa [hm] using ha.2.1, by simpa [hatk] using ha.2.2.1,
             by simpa [hexh] using ha.2.2.2.1, hreach',
             by simpa [hp, TerrainTurnInst.withTerrains] using ha.2.2.2.2.2⟩
          obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
            @ih (apply (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.move u))
              hok_r (by simp [apply, TerrainTurnInst.withTerrains, hp]) hd (by simp [apply, hm])
              hatk hexh hacc hb ht
              (fun τ hτ => hclr_t τ (by simpa [normSet] using hτ))
          exact ⟨.move u :: tc, sc₁, .cons hen hexc,
            fun x hx => by
              rcases List.mem_cons.1 hx with rfl | hx'
              · exact trivial
              · exact hmcc x hx',
            hp', hd', hm'⟩
        | cycle C =>
          have hen : enabled (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.cycle C) := by
            refine ⟨ha.1, fun u hu => ?_, ha.2.2.1, ha.2.2.2⟩
            obtain ⟨h1, h2, h3, h4, h5⟩ := ha.2.1 u hu
            refine ⟨h1, by simpa [hm] using h2, by simpa [hatk] using h3, by simpa [hexh] using h4, ?_⟩
            rw [hd, hb]
            rcases h5 with ⟨p, hlen, hwalk, hlast, hent, hfly, hdst⟩
            exact ⟨p, hlen, hwalk, hlast, fun x hx => canEnter_mono_subset Subset.rfl ht (hent x hx), hfly, hdst⟩
          obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
            @ih (apply (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.cycle C))
              hok_r (by funext w; simp [apply, TerrainTurnInst.withTerrains, hp]) hd (by simp [apply, hm])
              hatk hexh hacc hb ht
              (fun τ hτ => hclr_t τ (by simpa [normSet] using hτ))
          exact ⟨.cycle C :: tc, sc₁, .cons hen hexc,
            fun x hx => by
              rcases List.mem_cons.1 hx with rfl | hx'
              · exact trivial
              · exact hmcc x hx',
            hp', hd', hm'⟩
        | atk u e =>
          have hen : enabled (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.atk u e) :=
            ⟨by simpa [hatk] using ha.1, by simpa [hexh] using ha.2.1,
             fun hl => by simpa [hm] using ha.2.2.1 hl, fun hdu => by simpa [hm] using ha.2.2.2.1 hdu,
             by simpa [hd] using ha.2.2.2.2.1, ha.2.2.2.2.2.1,
             by simpa [hp, TerrainTurnInst.withTerrains] using ha.2.2.2.2.2.2⟩
          obtain ⟨tc, sc₁, hexc, hmcc, hp', hd', hm'⟩ :=
            @ih (apply (I.withTerrains (clearTerrainMask I.initTerrains S)) sc₀ (.atk u e))
              hok_r hp (by simp [apply, TerrainTurnInst.withTerrains, hd, hacc, hp]) hm
              (by simp [apply, hatk]) hexh
              (by simp [apply, TerrainTurnInst.withTerrains, hacc, hp]) hb ht
              (fun τ hτ => hclr_t τ (by simpa [normSet] using hτ))
          exact ⟨.atk u e :: tc, sc₁, .cons hen hexc,
            fun x hx => by
              rcases List.mem_cons.1 hx with rfl | hx'
              · exact trivial
              · exact hmcc x hx',
            hp', hd', hm'⟩
        | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim ha_ok
    obtain ⟨tc, sc₁, hexc, hmcc, _, hd', hm'⟩ :=
      @hstrip' tr (start I) s_end (start (I.withTerrains (clearTerrainMask I.initTerrains S)))
        hex hok rfl rfl rfl rfl rfl rfl rfl
        (fun τ h hτ => by
          simp only [start, TerrainTurnInst.withTerrains, clearTerrainMask] at hτ ⊢
          by_cases hτS : τ ∈ S
          · simp [hτS] at hτ
          · simpa [hτS] using hτ)
        (fun τ hτ => by simp [start, TerrainTurnInst.withTerrains, clearTerrainMask, S, hτ])
    refine ⟨S, Finset.mem_powerset.2 hS_sub, (hcard_le tr).trans hcnt, tc, sc₁, hexc, hmcc, ?_⟩
    rcases hgoal with ⟨e, hed, hne⟩ | ⟨hmov, hkil⟩
    · exact Or.inl ⟨e, by simpa [hd'] using hed, hne⟩
    · exact Or.inr ⟨fun u hdu => by simpa [hm'] using hmov u hdu, fun e hke => by simpa [hd'] using hkil e hke⟩
  · -- `(←)` Given `S ⊆ onBoardTerrains I` with `S.card ≤ budget` and `MovesRealizable (clearTerrainMask S)`:
    -- execute `normalize` for each `τ ∈ S.toList` first, then run the pure move/combat trace!
    rintro ⟨S, hS_pow, hScard, tr_m, s_end, hex_m, hmc_m, hg_m⟩
    have hS_sub : S ⊆ onBoardTerrains I := Finset.mem_powerset.1 hS_pow
    let l := S.toList
    have hnodup : l.Nodup := Finset.nodup_toList S
    have htoFinset : l.toFinset = S := Finset.toList_toFinset S
    have hne : ∀ τ ∈ l, I.initTerrains τ ≠ none := by
      intro τ hτ
      have hmem : τ ∈ onBoardTerrains I := hS_sub (Finset.mem_toList.1 hτ)
      simp only [onBoardTerrains, mem_filter, mem_univ, true_and] at hmem
      exact Option.isSome_iff_ne_none.1 hmem
    have hex_norm : Exec I (l.map TAct.normalize) (start I)
        (start (I.withTerrains (clearTerrainMask I.initTerrains S))) := by
      have h := exec_normalize_list I l I.initTerrains hnodup hne
      simpa [htoFinset, start, TerrainTurnInst.withTerrains] using h
    have hex_m' : Exec I tr_m (start (I.withTerrains (clearTerrainMask I.initTerrains S))) s_end :=
      exec_withTerrains_iff.1 hex_m
    have hcnt_norm : countNormalize (l.map (@TAct.normalize U E H)) = l.length := by
      simp [countNormalize]
    have hcnt_mc : ∀ t : List (TAct U E H), (∀ a ∈ t, isMoveCombatAct a) → countNormalize t = 0 := by
      intro t ht
      rw [countNormalize, List.countP_eq_zero]
      intro a ha
      have hmc := ht a ha
      cases a with
      | move _ | cycle _ | atk _ _ => simp
      | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim hmc
    have hcnt_app : ∀ t₁ t₂ : List (TAct U E H), countNormalize (t₁ ++ t₂) = countNormalize t₁ + countNormalize t₂ := by
      intro t₁ t₂; simp [countNormalize, List.countP_append]
    refine ⟨l.map TAct.normalize ++ tr_m, s_end, hex_norm.append hex_m', ?_, ?_, hg_m⟩
    · intro a ha
      rcases List.mem_append.1 ha with h1 | h2
      · rcases List.mem_map.1 h1 with ⟨τ, _, rfl⟩; exact trivial
      · cases a with
        | move _ | cycle _ | atk _ _ => exact trivial
        | normalize _ | placeTerrain _ _ _ | placeBlockade _ _ => exact False.elim (hmc_m _ h2)
    · rw [hcnt_app, hcnt_norm, hcnt_mc tr_m hmc_m, Nat.add_zero]
      simpa [l] using hScard

/-! ### Theorem F5: Exact End-of-Turn Post-`Moves` Relocation Validation (`validate_post_move_relocations_iff` & `bounded_4_terrain_post_moves_exact`) -/

/-- A declared singleton terrain relocation `(τ, anchor, h_new)`. -/
structure RelocDecl (U E H : Type) where
  terrain : TerrainKind
  anchor : Anchor U E
  hex : H
  deriving DecidableEq

def RelocDecl.toAct (r : RelocDecl U E H) : TAct U E H :=
  .placeTerrain r.terrain r.anchor r.hex

/-- Whether a trace `tr` interleaves pure move/combat actions with an exact permutation of
`relocs : Fin k → RelocDecl U E H` (each executed once) reaching `movesGoal I`. -/
def RelocInterleavingValid (I : TerrainTurnInst U E H) {k : ℕ}
    (relocs : Fin k → RelocDecl U E H) : Prop :=
  ∃ tr s_end,
    Exec I tr (start I) s_end ∧
    (∀ a ∈ tr, isMoveCombatAct a ∨ ∃ i : Fin k, a = (relocs i).toAct) ∧
    (∀ i : Fin k, tr.countP (fun a => decide (a = (relocs i).toAct)) = 1) ∧
    movesGoal I s_end

/-- Recursive execution of a causal schedule of `r` relocations in order `seq : List (RelocDecl U E H)`:
between consecutive relocations, only pure move/combat actions execute, and each relocation is
enabled at the intermediate state reached using only previously relocated terrains! -/
def CausalRelocChain (I : TerrainTurnInst U E H) :
    List (RelocDecl U E H) → TerrainSt U E H → Prop
  | [], s =>
      ∃ tr s_end, Exec I tr s s_end ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧ movesGoal I s_end
  | r :: rest, s =>
      ∃ tr s_mid, Exec I tr s s_mid ∧ (∀ a ∈ tr, isMoveCombatAct a) ∧
        enabled I s_mid r.toAct ∧ CausalRelocChain I rest (apply I s_mid r.toAct)

/-- Exact permutation-and-prefix schedule characterization (`≤ k! ≤ 24` permutations for `k ≤ 4`). -/
def RelocCausalScheduleValid (I : TerrainTurnInst U E H) {k : ℕ}
    (relocs : Fin k → RelocDecl U E H) : Prop :=
  ∃ π : Equiv.Perm (Fin k),
    CausalRelocChain I ((List.finRange k).map fun j => relocs (π j)) (start I)

/-- Helper: extract the ordered list of relocation indices from a trace where each `relocs i` occurs once. -/
private theorem split_trace_at_first_reloc {I : TerrainTurnInst U E H}
    {k : ℕ} {relocs : Fin k → RelocDecl U E H}
    (_hdistinct : Function.Injective fun i => (relocs i).toAct)
    {tr : List (TAct U E H)} {s₀ s_end : TerrainSt U E H}
    (hex : Exec I tr s₀ s_end)
    (honly : ∀ a ∈ tr, isMoveCombatAct a ∨ ∃ i : Fin k, a = (relocs i).toAct)
    (hhas : ∃ i : Fin k, (relocs i).toAct ∈ tr) :
    ∃ tr_pre, ∃ i₀ : Fin k, ∃ tr_post s_mid,
      tr = tr_pre ++ (relocs i₀).toAct :: tr_post ∧
      Exec I tr_pre s₀ s_mid ∧ (∀ a ∈ tr_pre, isMoveCombatAct a) ∧
      enabled I s_mid (relocs i₀).toAct ∧
      Exec I tr_post (apply I s_mid (relocs i₀).toAct) s_end := by
  induction hex with
  | nil =>
    rcases hhas with ⟨_, h⟩; simp at h
  | @cons s s' a as ha hex_r ih =>
    rcases honly a (List.mem_cons_self ..) with hmc_a | ⟨i₀, rfl⟩
    · have hhas_as : ∃ i : Fin k, (relocs i).toAct ∈ as := by
        rcases hhas with ⟨i, hi⟩
        rcases List.mem_cons.1 hi with heq | hi'
        · exfalso; rw [← heq] at hmc_a; exact hmc_a
        · exact ⟨i, hi'⟩
      obtain ⟨tr_pre, i₀, tr_post, s_mid, htr_eq, hpre_ex, hpre_mc, hen_i₀, hpost_ex⟩ :=
        ih (fun x hx => honly x (List.mem_cons_of_mem _ hx)) hhas_as
      refine ⟨a :: tr_pre, i₀, tr_post, s_mid, by simp [htr_eq], .cons ha hpre_ex, ?_, hen_i₀, hpost_ex⟩
      intro x hx
      rcases List.mem_cons.1 hx with rfl | hx'
      · exact hmc_a
      · exact hpre_mc x hx'
    · exact ⟨[], i₀, as, s, rfl, .nil, by simp, ha, hex_r⟩

/-- **Theorem F5a (`validate_post_move_relocations_iff`).**
Given a fixed `Moves` declaration `I` and `k` distinct declared singleton terrain relocations
`relocs : Fin k → RelocDecl U E H` (e.g. `k ≤ 4`), a valid interleaving exists **if and only if**
there exists a permutation `π : Equiv.Perm (Fin k)` (`≤ k! ≤ 24` permutations!) and a causal chain
of move/combat prefixes `tr₀, ..., tr_k` such that at step `j`, anchor `relocs(π j).anchor` is
ready and adjacent to empty plain `relocs(π j).hex` using only terrains relocated in `{π 0, ..., π(j-1)}`,
and each subsequent prefix respects all currently active terrains! -/
theorem validate_post_move_relocations_iff
    (I : TerrainTurnInst U E H) {k : ℕ}
    (relocs : Fin k → RelocDecl U E H)
    (hdistinct : Function.Injective fun i => (relocs i).toAct) :
    RelocInterleavingValid I relocs ↔ RelocCausalScheduleValid I relocs := by
  -- Helper: prove equivalence for any `Nodup` list of indices `idxs : List (Fin k)` of length `r`.
  have hchain_to_exec : ∀ (seq : List (Fin k)) (s : TerrainSt U E H),
      seq.Nodup →
      CausalRelocChain I (seq.map relocs) s →
      ∃ tr s_end, Exec I tr s s_end ∧
        (∀ a ∈ tr, isMoveCombatAct a ∨ ∃ i ∈ seq, a = (relocs i).toAct) ∧
        (∀ i : Fin k, tr.countP (fun a => decide (a = (relocs i).toAct)) = if i ∈ seq then 1 else 0) ∧
        movesGoal I s_end := by
    intro seq
    induction seq with
    | nil =>
      intro s _ hch
      rcases hch with ⟨tr, s_end, hex, hmc, hg⟩
      refine ⟨tr, s_end, hex, fun a ha => Or.inl (hmc a ha), fun i => ?_, hg⟩
      simp only [List.not_mem_nil, ↓reduceIte, List.countP_eq_zero]
      intro a ha heq
      rw [decide_eq_true_eq] at heq
      have h1 := hmc a ha; rw [heq] at h1; exact h1
    | cons i₀ rest ih =>
      intro s hnodup hch
      simp only [List.nodup_cons] at hnodup
      rcases hch with ⟨tr_pre, s_mid, hex_pre, hmc_pre, hen_i₀, hch_rest⟩
      obtain ⟨tr_post, s_end, hex_post, honly_post, hcnt_post, hg_end⟩ :=
        ih (apply I s_mid (relocs i₀).toAct) hnodup.2 hch_rest
      refine ⟨tr_pre ++ (relocs i₀).toAct :: tr_post, s_end,
        hex_pre.append (.cons hen_i₀ hex_post), ?_, ?_, hg_end⟩
      · intro a ha
        rcases List.mem_append.1 ha with h1 | h2
        · exact Or.inl (hmc_pre a h1)
        · rcases List.mem_cons.1 h2 with rfl | h3
          · exact Or.inr ⟨i₀, List.mem_cons_self .., rfl⟩
          · rcases honly_post a h3 with hm | ⟨j, hj, rfl⟩
            · exact Or.inl hm
            · exact Or.inr ⟨j, List.mem_cons_of_mem _ hj, rfl⟩
      · intro i
        have hcnt_pre : tr_pre.countP (fun a => decide (a = (relocs i).toAct)) = 0 := by
          rw [List.countP_eq_zero]
          intro a ha heq; rw [decide_eq_true_eq] at heq
          have h1 := hmc_pre a ha; rw [heq] at h1; exact h1
        rw [List.countP_append, List.countP_cons, hcnt_pre, hcnt_post i]
        by_cases hii₀ : i = i₀
        · subst hii₀
          simp [hnodup.1]
        · have hne_act : (relocs i₀).toAct ≠ (relocs i).toAct := fun h => hii₀ (hdistinct h).symm
          simp [hii₀, hne_act]
  have hexec_to_chain : ∀ (r : ℕ) (S : Finset (Fin k)) (s : TerrainSt U E H) (tr : List (TAct U E H))
      (s_end : TerrainSt U E H),
      S.card = r →
      Exec I tr s s_end →
      (∀ a ∈ tr, isMoveCombatAct a ∨ ∃ i ∈ S, a = (relocs i).toAct) →
      (∀ i : Fin k, tr.countP (fun a => decide (a = (relocs i).toAct)) = if i ∈ S then 1 else 0) →
      movesGoal I s_end →
      ∃ seq : List (Fin k), seq.Nodup ∧ (∀ i, i ∈ seq ↔ i ∈ S) ∧ CausalRelocChain I (seq.map relocs) s := by
    intro r
    induction r with
    | zero =>
      intro S s tr s_end hcard hex honly _ hg
      have hSempty : S = ∅ := Finset.card_eq_zero.1 hcard
      refine ⟨[], List.nodup_nil, by simp [hSempty], tr, s_end, hex, ?_, hg⟩
      intro a ha
      rcases honly a ha with hm | ⟨i, hi, _⟩
      · exact hm
      · rw [hSempty] at hi; exact absurd hi (notMem_empty _)
    | succ r ih =>
      intro S s tr s_end hcard hex honly hcnt hg
      have hSne : S.Nonempty := Finset.card_pos.1 (by omega)
      rcases hSne with ⟨i_any, hi_any⟩
      have hhas : ∃ i : Fin k, (relocs i).toAct ∈ tr := by
        refine ⟨i_any, ?_⟩
        have hc := hcnt i_any
        simp only [hi_any, ↓reduceIte] at hc
        have hpos : 0 < tr.countP (fun a => decide (a = (relocs i_any).toAct)) := by omega
        obtain ⟨a, ha, hdec⟩ := List.countP_pos_iff.1 hpos
        rw [decide_eq_true_eq] at hdec
        exact hdec ▸ ha
      obtain ⟨tr_pre, i₀, tr_post, s_mid, htr_eq, hpre_ex, hpre_mc, hen_i₀, hpost_ex⟩ :=
        split_trace_at_first_reloc hdistinct hex
          (fun a ha => by
            rcases honly a ha with hm | ⟨i, _, hi⟩
            · exact Or.inl hm
            · exact Or.inr ⟨i, hi⟩)
          hhas
      have hi₀_in_S : i₀ ∈ S := by
        have hmem : (relocs i₀).toAct ∈ tr := by rw [htr_eq]; simp
        rcases honly _ hmem with hm | ⟨j, hj, heq⟩
        · exact False.elim hm
        · exact (hdistinct heq) ▸ hj
      have hcnt_pre_zero : ∀ i : Fin k, tr_pre.countP (fun a => decide (a = (relocs i).toAct)) = 0 := by
        intro i; rw [List.countP_eq_zero]
        intro a ha heq; rw [decide_eq_true_eq] at heq
        have h1 := hpre_mc a ha; rw [heq] at h1; exact h1
      have hcnt_post : ∀ i : Fin k,
          tr_post.countP (fun a => decide (a = (relocs i).toAct)) = if i ∈ S.erase i₀ then 1 else 0 := by
        intro i
        have hc := hcnt i
        rw [htr_eq, List.countP_append, List.countP_cons, hcnt_pre_zero i, Nat.zero_add] at hc
        by_cases hii₀ : i = i₀
        · subst hii₀
          simp only [hi₀_in_S, ↓reduceIte, decide_true, mem_erase, ne_eq, not_true_eq_false,
            false_and] at hc ⊢
          omega
        · have hne_act : (relocs i₀).toAct ≠ (relocs i).toAct := fun h => hii₀ (hdistinct h).symm
          simp only [hne_act, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero,
            mem_erase, ne_eq, hii₀, not_false_eq_true, true_and] at hc ⊢
          exact hc
      have honly_post : ∀ a ∈ tr_post, isMoveCombatAct a ∨ ∃ i ∈ S.erase i₀, a = (relocs i).toAct := by
        intro a ha
        have hmem_tr : a ∈ tr := by rw [htr_eq]; exact List.mem_append_right _ (List.mem_cons_of_mem _ ha)
        rcases honly a hmem_tr with hm | ⟨i, hi, rfl⟩
        · exact Or.inl hm
        · by_cases hii₀ : i = i₀
          · subst hii₀
            exfalso
            have hc := hcnt_post i
            simp only [mem_erase, ne_eq, not_true_eq_false, false_and, ↓reduceIte,
              List.countP_eq_zero] at hc
            exact hc _ ha (by simp)
          · exact Or.inr ⟨i, mem_erase.2 ⟨hii₀, hi⟩, rfl⟩
      have hcard' : (S.erase i₀).card = r := by rw [card_erase_of_mem hi₀_in_S, hcard]; omega
      obtain ⟨rest, hnod_r, hmem_r, hch_r⟩ :=
        ih (S.erase i₀) (apply I s_mid (relocs i₀).toAct) tr_post s_end hcard' hpost_ex honly_post hcnt_post hg
      refine ⟨i₀ :: rest, List.nodup_cons.2 ⟨fun h => (mem_erase.1 ((hmem_r i₀).1 h)).1 rfl, hnod_r⟩, ?_, ?_⟩
      · intro i
        simp only [List.mem_cons, hmem_r i, mem_erase]
        constructor
        · rintro (rfl | ⟨_, hiS⟩)
          · exact hi₀_in_S
          · exact hiS
        · intro hiS
          by_cases hii₀ : i = i₀
          · exact Or.inl hii₀
          · exact Or.inr ⟨hii₀, hiS⟩
      · exact ⟨tr_pre, s_mid, hpre_ex, hpre_mc, hen_i₀, hch_r⟩
  constructor
  · rintro ⟨tr, s_end, hex, honly, hcnt, hg⟩
    obtain ⟨seq, hnod, hmem, hch⟩ :=
      hexec_to_chain k univ (start I) tr s_end (by simp) hex
        (fun a ha => by
          rcases honly a ha with hm | ⟨i, hi⟩
          · exact Or.inl hm
          · exact Or.inr ⟨i, mem_univ i, hi⟩)
        (fun i => by simpa using hcnt i) hg
    have hlen : seq.length = k := by
      have h1 : seq.toFinset = univ := by ext i; simp [hmem i]
      have h2 := List.toFinset_card_of_nodup hnod
      rw [h1, Finset.card_univ, Fintype.card_fin] at h2
      exact h2.symm
    -- Build the permutation `π : Equiv.Perm (Fin k)` from `seq` (`seq[j]`)!
    let f : Fin k → Fin k := fun j => seq.get (j.cast hlen.symm)
    have hf_inj : Function.Injective f := by
      intro j₁ j₂ heq
      have hidx := (List.nodup_iff_injective_get.1 hnod) heq
      exact Fin.ext (by simpa using congrArg Fin.val hidx)
    let π : Equiv.Perm (Fin k) := Equiv.ofBijective f (Finite.injective_iff_bijective.1 hf_inj)
    have hmap_eq : (List.finRange k).map (fun j => relocs (π j)) = seq.map relocs := by
      apply List.ext_getElem
      · simp [hlen]
      · intro n h1 h2
        simp [π, f]
    exact ⟨π, by rw [hmap_eq]; exact hch⟩
  · rintro ⟨π, hch⟩
    let seq := (List.finRange k).map π
    have hnod : seq.Nodup := (List.nodup_finRange k).map π.injective
    have hmap : seq.map relocs = (List.finRange k).map (fun j => relocs (π j)) := by
      simp [seq, List.map_map, Function.comp_def]
    rw [← hmap] at hch
    obtain ⟨tr, s_end, hex, honly, hcnt, hg⟩ := hchain_to_exec seq (start I) hnod hch
    refine ⟨tr, s_end, hex, fun a ha => ?_, fun i => ?_, hg⟩
    · rcases honly a ha with hm | ⟨i, _, hi⟩
      · exact Or.inl hm
      · exact Or.inr ⟨i, hi⟩
    · have hi_mem : i ∈ seq := List.mem_map.2 ⟨π.symm i, List.mem_finRange _, by simp⟩
      simpa [hi_mem] using hcnt i

/-- **Theorem F5b (`post_move_f_deadend_free`) & Master Theorem F5 (`bounded_4_terrain_post_moves_exact`).**
Because the real Minions board has `|T₀| ≤ 4`:
1. At most `2^4 = 16` terrain-clearing subsets `S ⊆ T₀` and at most `4! = 24` causal relocation
   orderings (`Fintype.card (Equiv.Perm (Fin k)) ≤ 24` for `k ≤ 4`) exist!
2. End-of-turn post-`Moves` validation of declared relocations is EXACTLY equivalent to checking
   the `≤ 24` causal permutations (`validate_post_move_relocations_iff`).
3. **Zero-Dead-End Invariant (`post_move_f_deadend_free`):** Whenever `Stage::Moves` maintains that
   at least one valid `(S_norm, relocs)` witness exists (`RelocCausalScheduleValid`), `Stage::Moves`
   NEVER enters an unreachable dead end for the post-`Moves` Category F phase — AND strictly
   subsumes `F-Pre` (capturing mid-turn move-then-relocate chains like `midturnInst`!). -/
theorem post_move_f_deadend_free
    (I : TerrainTurnInst U E H) {k : ℕ}
    (relocs : Fin k → RelocDecl U E H)
    (hdistinct : Function.Injective fun i => (relocs i).toAct)
    (hwit : RelocCausalScheduleValid I relocs) :
    RelocInterleavingValid I relocs :=
  (validate_post_move_relocations_iff I relocs hdistinct).2 hwit

theorem bounded_4_terrain_post_moves_exact
    (I : TerrainTurnInst U E H)
    (hstd : onBoardTerrains I ⊆ standardTerrains) :
    -- (1) Bounded mask count `≤ 16` and bounded relocation permutation count `≤ 24`
    ((onBoardTerrains I).powerset.card ≤ 16 ∧
     ∀ k ≤ 4, Fintype.card (Equiv.Perm (Fin k)) ≤ 24) ∧
    -- (2) Exact end-of-turn post-`Moves` relocation validation `↔` causal permutation schedule
    (∀ (k : ℕ) (relocs : Fin k → RelocDecl U E H),
      Function.Injective (fun i => (relocs i).toAct) →
      (RelocInterleavingValid I relocs ↔ RelocCausalScheduleValid I relocs)) ∧
    -- (3) Strictly more complete than `F-Pre`: captures mid-turn move-then-relocate on `midturnInst`!
    (∃ (relocs : Fin 1 → RelocDecl (Fin 2) (Fin 1) (Fin 6)),
      RelocCausalScheduleValid midturnInst relocs ∧
      (∀ τ a h, ¬ enabled midturnInst (start midturnInst) (.placeTerrain τ a h))) := by
  refine ⟨⟨standard_terrain_masks_card_le_16 (onBoardTerrains I) hstd, ?_⟩,
    fun _ relocs hdist => validate_post_move_relocations_iff I relocs hdist, ?_⟩
  · intro k hk
    rw [Fintype.card_perm, Fintype.card_fin]
    exact (Nat.factorial_le hk).trans (by decide)
  · refine ⟨fun _ => ⟨.flood, .friendly 0, 2⟩, ⟨Equiv.refl (Fin 1), ?_⟩,
      midturn_relocation_fpre_incomplete.1⟩
    obtain ⟨s_win, hex_win, hg_win⟩ := midturn_relocation_fpre_incomplete.2.2
    cases hex_win with
    | cons hm0 hex1 =>
      cases hex1 with
      | cons hrel hex2 =>
        cases hex2 with
        | cons hm1 hex3 =>
          cases hex3 with
          | cons hatk hex4 =>
            cases hex4 with
            | nil =>
              simp only [List.finRange_succ, List.finRange_zero, List.map_cons, List.map_nil,
                CausalRelocChain]
              refine ⟨[.move 0], apply midturnInst (start midturnInst) (.move 0),
                .cons hm0 .nil,
                fun a ha => by simp only [List.mem_singleton] at ha; subst ha; exact trivial,
                hrel,
                [.move 1, .atk 1 0], _, .cons hm1 (.cons hatk .nil),
                fun a ha => by
                  rcases List.mem_cons.1 ha with rfl | ha'
                  · exact trivial
                  · simp only [List.mem_singleton] at ha'; subst ha'; exact trivial,
                hg_win⟩


/-! ## Section 8: Category E Separate Spawn-Cover Solver (`cat_e_spawn_cover_exact`) -/

/-- Post-`Moves` Category E spawn-cover instance (`spawn`, `lesser_spawn`, `farspawn`, `raise_zombie`).
`lesser_spawn` is Cantrip (`0` mana-potential cost); `spawn`, `farspawn`, `raise_zombie` cost `1` `Φ` each.
Matching `game.py:7355-7361, 8454-8468`, `raise_zombie` (`free=True, via_spell=True, require_spawn=False`)
grants its OWN adjacent-minion spawn permission on its target hex `h ∈ Z` without double-charging a
second spawn-permission spell (`spawn`/`lesser_spawn`/`farspawn`), and `H_zombie ⊆ H_extra ∪ H_nat`. -/
structure CatEInst (U H : Type) [Fintype U] [Fintype H] [DecidableEq U] [DecidableEq H] where
  U_ready : Finset U
  U_minion : Finset U
  minion_sub : U_minion ⊆ U_ready
  H_nat : Finset H
  H_extra : Finset H
  extra_disj_nat : Disjoint H_extra H_nat
  H_zombie : Finset H
  zombie_sub : H_zombie ⊆ H_extra ∪ H_nat
  adj : U → H → Bool
  dist2 : U → H → Bool
  /-- Distance 1 implies distance ≤ 2. -/
  adj_imp_dist2 : ∀ u ∈ U_minion, ∀ h, adj u h = true → dist2 u h = true
  c_spawn : ℕ
  c_lesser : ℕ
  c_far : ℕ
  c_raise : ℕ
  raise_need : ℕ
  phi_rem : ℕ

/-- Hexes adjacent to at least one anchor in `A`. -/
def anchorNeighbors (inst : CatEInst U H) (A : Finset U) : Finset H :=
  univ.filter fun h => ∃ u ∈ A, inst.adj u h = true

/-- Whether hex `h` is adjacent to some ready friendly minion. -/
def adjToMinion (inst : CatEInst U H) (h : H) : Prop :=
  ∃ u ∈ inst.U_minion, inst.adj u h = true

instance (inst : CatEInst U H) (h : H) : Decidable (adjToMinion inst h) := by
  unfold adjToMinion; infer_instance

/-- Whether hex `h` is within distance 2 of some ready friendly unit. -/
def dist2ToReady (inst : CatEInst U H) (h : H) : Prop :=
  ∃ u ∈ inst.U_ready, inst.dist2 u h = true

instance (inst : CatEInst U H) (h : H) : Decidable (dist2ToReady inst h) := by
  unfold dist2ToReady; infer_instance

/-- Existence of a legal Category E casting assignment `(A, L, F, Z)` covering `H_extra`
(with `raise_need ≤ Z.card ≤ c_raise` `raise_zombie` hexes in `H_zombie`, self-granting their own
adjacent-minion spawn permission so `H_extra ⊆ anchorNeighbors inst A ∪ L ∪ F ∪ Z`, and `L, F, Z`
pairwise disjoint) within remaining mana potential `phi_rem` (`game.py:7355-7361, 8454-8468`). -/
def CatECoverExists (inst : CatEInst U H) : Prop :=
  ∃ (A : Finset U) (L F Z : Finset H),
    A ⊆ inst.U_minion ∧ A.card ≤ inst.c_spawn ∧
    L ⊆ inst.H_extra ∧ L.card ≤ inst.c_lesser ∧ (∀ h ∈ L, adjToMinion inst h) ∧
    F ⊆ inst.H_extra ∧ F.card ≤ inst.c_far ∧ (∀ h ∈ F, dist2ToReady inst h) ∧
    Z ⊆ inst.H_zombie ∧ inst.raise_need ≤ Z.card ∧ Z.card ≤ inst.c_raise ∧ (∀ h ∈ Z, adjToMinion inst h) ∧
    Disjoint L F ∧ Disjoint L Z ∧ Disjoint F Z ∧
    inst.H_extra ⊆ anchorNeighbors inst A ∪ L ∪ F ∪ Z ∧
    A.card + F.card + Z.card ≤ inst.phi_rem

/-- Exact closed-form algebraic criterion over candidate `spawn`-anchor sets `A ⊆ U_minion` (`|A| ≤ c_spawn`),
accounting for `raise_zombie` hexes `Z` both fulfilling `raise_need` and self-granting adjacent-minion
spawn permission on `R₁z = R₁ ∩ H_zombie` without double-charging! -/
def CatEAnchorCriterion (inst : CatEInst U H) : Prop :=
  ∃ A ⊆ inst.U_minion, A.card ≤ inst.c_spawn ∧
    let R := inst.H_extra \ anchorNeighbors inst A
    let R₂ := R.filter fun h => ¬ adjToMinion inst h
    let R₁ := R.filter fun h => adjToMinion inst h
    let R₁z := R₁ ∩ inst.H_zombie
    let Z_all := inst.H_zombie.filter fun h => adjToMinion inst h
    let z_max := min R₁z.card inst.c_raise
    let z_out := Z_all.card - R₁z.card
    let z_min := inst.raise_need - z_out
    let l_star := min (R₁.card - z_min) inst.c_lesser
    let z_star := min (R₁.card - l_star) z_max
    (∀ h ∈ R₂, dist2ToReady inst h) ∧
    R₂.card ≤ inst.c_far ∧
    inst.raise_need ≤ inst.c_raise ∧
    inst.raise_need ≤ Z_all.card ∧
    R.card ≤ inst.c_lesser + z_max + inst.c_far ∧
    A.card + (R.card - l_star) + (inst.raise_need - z_star) ≤ inst.phi_rem

/-- Polynomial search-space bound for real deck (`c_spawn ≤ 2`): at most `1 + |U| + |U|^2` subsets `A`! -/
theorem cat_e_anchor_search_space_bound {U : Type} [DecidableEq U] (U_m : Finset U) :
    (U_m.powerset.filter fun A => A.card ≤ 2).card ≤ 1 + U_m.card + U_m.card ^ 2 := by
  have hsub : (U_m.powerset.filter fun A => A.card ≤ 2) ⊆
      U_m.powersetCard 0 ∪ (U_m.powersetCard 1 ∪ U_m.powersetCard 2) := by
    intro A hA
    simp only [mem_filter, mem_powerset, mem_union, mem_powersetCard] at hA ⊢
    rcases hA with ⟨hsubA, hle⟩
    match hcard : A.card with
    | 0 => exact Or.inl ⟨hsubA, rfl⟩
    | 1 => exact Or.inr (Or.inl ⟨hsubA, rfl⟩)
    | 2 => exact Or.inr (Or.inr ⟨hsubA, rfl⟩)
    | _ + 3 => omega
  have h1 := Finset.card_le_card hsub
  have h2 := Finset.card_union_le (U_m.powersetCard 0) (U_m.powersetCard 1 ∪ U_m.powersetCard 2)
  have h3 := Finset.card_union_le (U_m.powersetCard 1) (U_m.powersetCard 2)
  rw [Finset.card_powersetCard] at h2
  rw [Finset.card_powersetCard, Finset.card_powersetCard] at h3
  have hc0 : Nat.choose U_m.card 0 = 1 := Nat.choose_zero_right _
  have hc1 : Nat.choose U_m.card 1 = U_m.card := Nat.choose_one_right _
  have hc2 : Nat.choose U_m.card 2 ≤ U_m.card ^ 2 := by
    rw [Nat.choose_two_right]
    have hmul : U_m.card * (U_m.card - 1) ≤ U_m.card * U_m.card :=
      Nat.mul_le_mul_left _ (Nat.sub_le _ _)
    calc U_m.card * (U_m.card - 1) / 2 ≤ U_m.card * (U_m.card - 1) := Nat.div_le_self _ _
      _ ≤ U_m.card * U_m.card := hmul
      _ = U_m.card ^ 2 := (sq U_m.card).symm
  omega

/-- **Theorem (`cat_e_spawn_cover_exact`).**
Exact `↔` characterization of Category E (`spawn`, `lesser_spawn`, `farspawn`, `raise_zombie`)
coverage within remaining mana potential `Φ_rem` (with `raise_zombie` self-granting adjacent-minion
spawn permission on `Z` and `L, F, Z` pairwise disjoint), plus the `O(|U|^2)` anchor search bound
for the real deck (`c_spawn ≤ 2`), proving Category E is 100% solver-absorbed inside `Stage::Spawns`
in polynomial time and exact card selection defers cleanly to post-`Spawns`! -/
theorem cat_e_spawn_cover_exact (inst : CatEInst U H) :
    (CatECoverExists inst ↔ CatEAnchorCriterion inst) ∧
    (inst.c_spawn ≤ 2 →
      (inst.U_minion.powerset.filter fun A => A.card ≤ inst.c_spawn).card ≤
        1 + inst.U_minion.card + inst.U_minion.card ^ 2) := by
  refine ⟨?_, fun hc => ?_⟩
  · constructor
    · rintro ⟨A, L, F, Z, hAsub, hAcard, hLsub, hLcard, hLadj, hFsub, hFcard, hFdist,
        hZsub, hZge, hZcard, hZadj, hLF, hLZ, hFZ, hcov, hphi⟩
      refine ⟨A, hAsub, hAcard, ?_⟩
      dsimp only
      set R := inst.H_extra \ anchorNeighbors inst A
      set R₂ := R.filter fun h => ¬ adjToMinion inst h
      set R₁ := R.filter fun h => adjToMinion inst h
      set R₁z := R₁ ∩ inst.H_zombie
      set Z_all := inst.H_zombie.filter fun h => adjToMinion inst h
      set z_max := min R₁z.card inst.c_raise
      set z_out := Z_all.card - R₁z.card
      set z_min := inst.raise_need - z_out
      set l_star := min (R₁.card - z_min) inst.c_lesser
      set z_star := min (R₁.card - l_star) z_max
      have hR_split : R₁.card + R₂.card = R.card := by
        have hdisj : Disjoint R₁ R₂ :=
          Finset.disjoint_filter.2 fun _ _ h1 h2 => h2 h1
        have hun : R₁ ∪ R₂ = R := by
          ext x; simp only [R₁, R₂, mem_union, mem_filter]
          by_cases hx : adjToMinion inst x <;> simp [hx]
        rw [← Finset.card_union_of_disjoint hdisj, hun]
      have hR₁z_sub_R₁ : R₁z ⊆ R₁ := inter_subset_left
      have hR₁z_sub_Zall : R₁z ⊆ Z_all := by
        intro h hh
        rcases mem_inter.1 hh with ⟨h1, hz⟩
        exact mem_filter.2 ⟨hz, (mem_filter.1 h1).2⟩
      have hZ_sub_Zall : Z ⊆ Z_all := by
        intro h hh; exact mem_filter.2 ⟨hZsub hh, hZadj h hh⟩
      set L₁ := L ∩ R₁
      set Z₁ := Z ∩ R₁z
      set Z₂ := Z \ R₁z
      have hZ_split : Z₁.card + Z₂.card = Z.card := by
        have hdisj : Disjoint Z₁ Z₂ :=
          Finset.disjoint_left.2 fun h h1 h2 => (mem_sdiff.1 h2).2 (mem_inter.1 h1).2
        have hun : Z₁ ∪ Z₂ = Z := by
          ext x; simp only [Z₁, Z₂, mem_union, mem_inter, mem_sdiff]
          by_cases hx : x ∈ R₁z <;> simp [hx]
        rw [← Finset.card_union_of_disjoint hdisj, hun]
      have hZ₂_sub : Z₂ ⊆ Z_all \ R₁z := sdiff_subset_sdiff hZ_sub_Zall Subset.rfl
      have hZout_card : (Z_all \ R₁z).card = z_out := by
        rw [Finset.card_sdiff, Finset.inter_eq_left.2 hR₁z_sub_Zall]
      have hZ₂_le : Z₂.card ≤ z_out := by
        rw [← hZout_card]; exact Finset.card_le_card hZ₂_sub
      have hZ₁_ge_zmin : z_min ≤ Z₁.card := by omega
      have hZ₁_le_zmax : Z₁.card ≤ z_max := by
        have h1 : Z₁.card ≤ R₁z.card := Finset.card_le_card inter_subset_right
        have h2 : Z₁.card ≤ Z.card := Finset.card_le_card inter_subset_left
        omega
      have hL₁_disj_Z₁ : Disjoint L₁ Z₁ :=
        hLZ.mono inter_subset_left inter_subset_left
      have hL₁Z₁_le_R₁ : L₁.card + Z₁.card ≤ R₁.card := by
        rw [← Finset.card_union_of_disjoint hL₁_disj_Z₁]
        exact Finset.card_le_card (union_subset inter_subset_right (inter_subset_right.trans hR₁z_sub_R₁))
      have hL₁_le_c : L₁.card ≤ inst.c_lesser :=
        (Finset.card_le_card inter_subset_left).trans hLcard
      have hL₁_le_lstar : L₁.card ≤ l_star := by omega
      have hR₁z_le_R₁ : R₁z.card ≤ R₁.card := Finset.card_le_card hR₁z_sub_R₁
      have hL₁Z₁_le_star : L₁.card + Z₁.card ≤ l_star + z_star := by omega
      have hR_sub_L₁Z₁F : R ⊆ (L₁ ∪ Z₁) ∪ F := by
        intro h hh
        rcases mem_sdiff.1 hh with ⟨hhe, hna⟩
        have hc := hcov hhe
        simp only [mem_union] at hc ⊢
        rcases hc with ((ha | hl) | hf) | hz
        · exact absurd ha hna
        · exact Or.inl (Or.inl (mem_inter.2 ⟨hl, mem_filter.2 ⟨hh, hLadj h hl⟩⟩))
        · exact Or.inr hf
        · exact Or.inl (Or.inr (mem_inter.2 ⟨hz, mem_inter.2 ⟨mem_filter.2 ⟨hh, hZadj h hz⟩, hZsub hz⟩⟩))
      have hR₂_sub_F : R₂ ⊆ F := by
        intro h hh
        have hhR := (mem_filter.1 hh).1
        have hna := (mem_filter.1 hh).2
        rcases mem_union.1 (hR_sub_L₁Z₁F hhR) with hlz | hf
        · rcases mem_union.1 hlz with hl | hz
          · exact absurd (hLadj h (mem_inter.1 hl).1) hna
          · exact absurd (hZadj h (mem_inter.1 hz).1) hna
        · exact hf
      have hR_le_L₁Z₁F : R.card ≤ L₁.card + Z₁.card + F.card := by
        calc R.card ≤ ((L₁ ∪ Z₁) ∪ F).card := Finset.card_le_card hR_sub_L₁Z₁F
          _ ≤ (L₁ ∪ Z₁).card + F.card := Finset.card_union_le _ _
          _ = L₁.card + Z₁.card + F.card := by rw [Finset.card_union_of_disjoint hL₁_disj_Z₁]
      have hZ_le_Zall : Z.card ≤ Z_all.card := Finset.card_le_card hZ_sub_Zall
      refine ⟨fun h hh => hFdist h (hR₂_sub_F hh),
        (Finset.card_le_card hR₂_sub_F).trans hFcard,
        by omega,
        by omega,
        by omega,
        by omega⟩
    · rintro ⟨A, hAsub, hAcard, hdist2, hd2_le, hr_le_c, hr_le_z, hR_le, hphi⟩
      set R := inst.H_extra \ anchorNeighbors inst A
      set R₂ := R.filter fun h => ¬ adjToMinion inst h
      set R₁ := R.filter fun h => adjToMinion inst h
      set R₁z := R₁ ∩ inst.H_zombie
      set Z_all := inst.H_zombie.filter fun h => adjToMinion inst h
      set z_max := min R₁z.card inst.c_raise
      set z_out := Z_all.card - R₁z.card
      set z_min := inst.raise_need - z_out
      set l_star := min (R₁.card - z_min) inst.c_lesser
      set z_star := min (R₁.card - l_star) z_max
      have hR_split : R₁.card + R₂.card = R.card := by
        have hdisj : Disjoint R₁ R₂ :=
          Finset.disjoint_filter.2 fun _ _ h1 h2 => h2 h1
        have hun : R₁ ∪ R₂ = R := by
          ext x; simp only [R₁, R₂, mem_union, mem_filter]
          by_cases hx : adjToMinion inst x <;> simp [hx]
        rw [← Finset.card_union_of_disjoint hdisj, hun]
      have hR₁z_sub_R₁ : R₁z ⊆ R₁ := inter_subset_left
      have hR₁z_sub_Zall : R₁z ⊆ Z_all := by
        intro h hh
        rcases mem_inter.1 hh with ⟨h1, hz⟩
        exact mem_filter.2 ⟨hz, (mem_filter.1 h1).2⟩
      have hR₁z_le_R₁ : R₁z.card ≤ R₁.card := Finset.card_le_card hR₁z_sub_R₁
      have hR₁z_le_Zall : R₁z.card ≤ Z_all.card := Finset.card_le_card hR₁z_sub_Zall
      have hzstar_le_R₁z : z_star ≤ R₁z.card := by omega
      obtain ⟨Z_in, hZin_sub, hZin_card⟩ := Finset.exists_subset_card_eq hzstar_le_R₁z
      have hZout_card : (Z_all \ R₁z).card = z_out := by
        rw [Finset.card_sdiff, Finset.inter_eq_left.2 hR₁z_sub_Zall]
      have hzex_le_out : inst.raise_need - z_star ≤ (Z_all \ R₁z).card := by
        rw [hZout_card]; omega
      obtain ⟨Z_ex, hZex_sub, hZex_card⟩ := Finset.exists_subset_card_eq hzex_le_out
      have hZin_disj_Zex : Disjoint Z_in Z_ex :=
        Finset.disjoint_left.2 fun h h1 h2 => (mem_sdiff.1 (hZex_sub h2)).2 (hZin_sub h1)
      let Z := Z_in ∪ Z_ex
      have hZ_card : Z.card = z_star + (inst.raise_need - z_star) := by
        rw [Finset.card_union_of_disjoint hZin_disj_Zex, hZin_card, hZex_card]
      have hZin_sub_R₁ : Z_in ⊆ R₁ := hZin_sub.trans hR₁z_sub_R₁
      have hlstar_le_rem : l_star ≤ (R₁ \ Z_in).card := by
        rw [Finset.card_sdiff, Finset.inter_eq_left.2 hZin_sub_R₁, hZin_card]; omega
      obtain ⟨L, hLsub_rem, hLcard⟩ := Finset.exists_subset_card_eq hlstar_le_rem
      have hLsub_R₁ : L ⊆ R₁ := hLsub_rem.trans sdiff_subset
      have hLsub_R : L ⊆ R := hLsub_R₁.trans (filter_subset _ _)
      have hLsub_extra : L ⊆ inst.H_extra := hLsub_R.trans sdiff_subset
      have hZin_sub_R : Z_in ⊆ R := hZin_sub_R₁.trans (filter_subset _ _)
      have hL_disj_Zin : Disjoint L Z_in :=
        Finset.disjoint_left.2 fun h h1 h2 => (mem_sdiff.1 (hLsub_rem h1)).2 h2
      have hZex_disj_R : Disjoint Z_ex R := by
        refine Finset.disjoint_left.2 fun h h1 h2 => ?_
        have h1' := hZex_sub h1
        rcases mem_sdiff.1 h1' with ⟨hzall, hnr1z⟩
        rcases mem_filter.1 hzall with ⟨hz, hadj⟩
        exact hnr1z (mem_inter.2 ⟨mem_filter.2 ⟨h2, hadj⟩, hz⟩)
      have hL_disj_Z : Disjoint L Z :=
        Finset.disjoint_union_right.2 ⟨hL_disj_Zin, hZex_disj_R.symm.mono_left hLsub_R⟩
      let F := R \ (L ∪ Z_in)
      have hFsub_R : F ⊆ R := sdiff_subset
      have hFsub_extra : F ⊆ inst.H_extra := hFsub_R.trans sdiff_subset
      have hFcard : F.card = R.card - (l_star + z_star) := by
        rw [Finset.card_sdiff, Finset.inter_eq_left.2 (union_subset hLsub_R hZin_sub_R),
          Finset.card_union_of_disjoint hL_disj_Zin, hLcard, hZin_card]
      have hL_disj_F : Disjoint L F :=
        Finset.disjoint_left.2 fun h h1 h2 => (mem_sdiff.1 h2).2 (mem_union_left _ h1)
      have hF_disj_Z : Disjoint F Z :=
        Finset.disjoint_union_right.2
          ⟨Finset.disjoint_left.2 fun h h1 h2 => (mem_sdiff.1 h1).2 (mem_union_right _ h2),
           hZex_disj_R.symm.mono_left hFsub_R⟩
      have hZ_sub_Zall : Z ⊆ Z_all := union_subset (hZin_sub.trans hR₁z_sub_Zall) (hZex_sub.trans sdiff_subset)
      refine ⟨A, L, F, Z, hAsub, hAcard, hLsub_extra, by omega,
        fun h hh => (mem_filter.1 (hLsub_R₁ hh)).2,
        hFsub_extra, by omega, ?_,
        hZ_sub_Zall.trans (filter_subset _ _), by omega, by omega,
        fun h hh => (mem_filter.1 (hZ_sub_Zall hh)).2,
        hL_disj_F, hL_disj_Z, hF_disj_Z, ?_, by omega⟩
      · intro h hh
        have hhR := (mem_sdiff.1 hh).1
        by_cases hadj : adjToMinion inst h
        · obtain ⟨u, hum, huadj⟩ := hadj
          exact ⟨u, inst.minion_sub hum, inst.adj_imp_dist2 u hum h huadj⟩
        · exact hdist2 h (mem_filter.2 ⟨hhR, hadj⟩)
      · intro h hh
        simp only [mem_union]
        by_cases hna : h ∈ anchorNeighbors inst A
        · exact Or.inl (Or.inl (Or.inl hna))
        · have hhR : h ∈ R := mem_sdiff.2 ⟨hh, hna⟩
          by_cases hl : h ∈ L
          · exact Or.inl (Or.inl (Or.inr hl))
          · by_cases hzi : h ∈ Z_in
            · exact Or.inr (mem_union_left _ hzi)
            · exact Or.inl (Or.inr (mem_sdiff.2 ⟨hhR, by simp [hl, hzi]⟩))
  · have hsub : (inst.U_minion.powerset.filter fun A => A.card ≤ inst.c_spawn) ⊆
        (inst.U_minion.powerset.filter fun A => A.card ≤ 2) := by
      intro A hA
      simp only [mem_filter] at hA ⊢
      exact ⟨hA.1, hA.2.trans hc⟩
    exact (Finset.card_le_card hsub).trans (cat_e_anchor_search_space_bound inst.U_minion)

end Minions.SpellTerrainOrder


