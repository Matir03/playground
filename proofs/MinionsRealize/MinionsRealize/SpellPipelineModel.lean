import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.Sum
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Multiset.Basic
import Mathlib.Data.Multiset.AddSub
import Mathlib.Data.Multiset.Bind
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Tauto

/-!
# End-of-Turn Dominance-Completeness of the 6-Stage T2 Spell Pipeline (All 46 Spells)

This file formalizes the **faithful operational semantics** of ALL **46** in-scope Minions spells
(`minions-python/minions/rules/spells.py` & `game.py`, including PR #3 enforcing `not source.exhausted`
for non-compelled additional spell attacks `cleave`/`sunder`/`into_the_void`/`unholy_might`, and
`game.py:7264,7455,7491,7805,8626` where moving and attacking do NOT set `exhausted = true` — only
`reposition`, `retreat`, `portal`, and newly spawned units have `exhausted = true`).

It defines `EndOfTurnSummary` (canonical end-of-turn observable state up to indistinguishable
identical-type friendly units with identical active durations) and `Dominates`, formalizes the
**6-Stage T2 Pipeline (`Pipeline6`)** with explicit edge-case hooks and exact complexities, and
machine-checks all 5 core theorems plus concrete necessity witnesses for each edge-case hook:

1. **`eot_type_equiv_invariant`**: Identical-type friendly units with identical active durations are
   observationally indistinguishable after `end_turn` (justifying `PostCombatBoard : H → Option T`).
2. **`combat_spells_preserves_combat_split`**: Non-lethal Cat 2a displacements (`h'`) and Cat 2b
   terrains (`h_new`) in `Stage::CombatSpells` require unoccupied hexes, so neither can land on
   `orig v` for `v ∈ U \ C`, preserving `CombatSplit` null-completion safety for `PostCombatBoard`.
3. **`post_combat_board_extendability_iff`**: Partial placement set `S` is extendable to a legal
   complete `PostCombatBoard` iff the unified flow/matching + Spawn-Cover graph `G(S)` (with
   `cost = 0` Exile sinks for minions, `reposition`/`retreat` edges, `≤ 2` `portal` swaps, and
   pre-exhaustion Cat 3b Spawn-Cover) has a feasible matching — zero unreachable dead ends.
4. **`card_settlement_dominance_complete`**: Deferring Cat 1 / killing-2a / Cat 3 card choices +
   `mana_well` + `repeat` + voluntary discards to `Stage::CardSettlement` (via Pareto-minimal
   `M_combat` and monotone potential `Φ = mana + |hand|`) is 100% dominance-complete; strictly
   dominated card wastes (`unused mana_well`, `unnecessary discard`, `redundant binary duration`,
   `unexploited Keep chip`) are strictly dominated by strictly better resource states.
5. **`pipeline_6stage_dominance_complete`** + **Concrete Necessity Witnesses (Hooks a–f)**:
   Every legal 46-spell operational turn `T` is dominated at `end_turn` by a valid 6-stage
   `Pipeline6` declaration `D` and its legal operational realization `T'`; AND omitting any of
   the 6 genuine `game.py` edge-case hooks (a–f) strictly breaks dominance-completeness!
-/

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

/-! ## Section 1: All 46 In-Scope Minions Spells & Exact Taxonomy -/

/-- The 46 in-scope Minions spells from `spells.py` & `minions_spells_t2_taxonomy.md`,
disjointly partitioned across Categories 1–4. -/
inductive SpellId
  -- Category 1a: Damaged-Enemy Finishers (3)
  | fester
  | dismember
  | unsummon
  -- Category 1b: Attack Multiplier (1)
  | critical_hit
  -- Category 1c: Post-Attack Additional Attacks (4)
  | cleave
  | sunder
  | into_the_void
  | unholy_might
  -- Category 2a: Surviving-Enemy Displacement & Doom (6)
  | stumble
  | double_stumble
  | force_back
  | wild_card
  | trap
  | impending_doom
  -- Category 2b: Terrain (6)
  | normalize
  | firestorm
  | earthquake
  | flood
  | whirlwind
  | terraform
  -- Category 3a: Friendly Positioning (3)
  | reposition
  | portal
  | retreat
  -- Category 3b: Spawn Enablers & Free Spawn (4)
  | spawn
  | lesser_spawn
  | farspawn
  | raise_zombie
  -- Category 4a: EOT Durations — Stat / Keyword Modifiers (10)
  | shield
  | protection
  | persistent
  | weaken
  | nerf
  | ray_of_enfeeblement
  | freeze_ray
  | lumbering
  | shackle
  | wing_clip
  -- Category 4b: EOT Durations — Opponent Economy (1)
  | drain
  -- Category 4c: EOT Durations — Stateful Next-Turn Triggers, Auras & Blockade (6)
  | taunt
  | sticky
  | absorb
  | undying
  | soul_catcher
  | blockade
  -- Category 4d: Economy & Meta (2)
  | mana_well
  | repeat
  deriving DecidableEq, Repr

/-- Complete enumeration of all 46 in-scope spells. -/
def allSpellIds : List SpellId :=
  [ .fester, .dismember, .unsummon, .critical_hit,
    .cleave, .sunder, .into_the_void, .unholy_might,
    .stumble, .double_stumble, .force_back, .wild_card, .trap, .impending_doom,
    .normalize, .firestorm, .earthquake, .flood, .whirlwind, .terraform,
    .reposition, .portal, .retreat,
    .spawn, .lesser_spawn, .farspawn, .raise_zombie,
    .shield, .protection, .persistent, .weaken, .nerf,
    .ray_of_enfeeblement, .freeze_ray, .lumbering, .shackle, .wing_clip,
    .drain,
    .taunt, .sticky, .absorb, .undying, .soul_catcher, .blockade,
    .mana_well, .repeat ]

instance : Fintype SpellId where
  elems := allSpellIds.toFinset
  complete := by intro s; cases s <;> decide

/-- Exact T2 spell subcategories matching `minions_spells_t2_taxonomy.md`. -/
inductive SpellCat
  | cat1a | cat1b | cat1c
  | cat2a | cat2b
  | cat3a | cat3b
  | cat4a | cat4b | cat4c | cat4d
  deriving DecidableEq, Repr

def SpellId.cat : SpellId → SpellCat
  | .fester | .dismember | .unsummon => .cat1a
  | .critical_hit => .cat1b
  | .cleave | .sunder | .into_the_void | .unholy_might => .cat1c
  | .stumble | .double_stumble | .force_back | .wild_card | .trap | .impending_doom => .cat2a
  | .normalize | .firestorm | .earthquake | .flood | .whirlwind | .terraform => .cat2b
  | .reposition | .portal | .retreat => .cat3a
  | .spawn | .lesser_spawn | .farspawn | .raise_zombie => .cat3b
  | .shield | .protection | .persistent | .weaken | .nerf
  | .ray_of_enfeeblement | .freeze_ray | .lumbering | .shackle | .wing_clip => .cat4a
  | .drain => .cat4b
  | .taunt | .sticky | .absorb | .undying | .soul_catcher | .blockade => .cat4c
  | .mana_well | .repeat => .cat4d

/-- Base mana cost (`1` for the 12 Sorceries, `0` for the 24 Normals and 10 Cantrips). -/
def SpellId.manaCost : SpellId → ℕ
  | .dismember | .critical_hit | .sunder | .into_the_void
  | .double_stumble | .wild_card | .trap | .impending_doom
  | .terraform | .freeze_ray | .undying | .repeat => 1
  | _ => 0

/-- Whether the spell is one of the 10 Cantrips (`+1` mana before costs; cannot be discarded). -/
def SpellId.isCantrip : SpellId → Bool
  | .force_back | .normalize | .retreat | .lesser_spawn
  | .weaken | .nerf | .protection | .wing_clip | .drain | .soul_catcher => true
  | _ => false

/-- Whether the spell is one of the 18 Duration spells (lasts through opp's turn; unrepeatable). -/
def SpellId.isDuration : SpellId → Bool
  | .impending_doom
  | .shield | .protection | .persistent | .weaken | .nerf
  | .ray_of_enfeeblement | .freeze_ray | .lumbering | .shackle | .wing_clip
  | .drain
  | .taunt | .sticky | .absorb | .undying | .soul_catcher | .blockade => true
  | _ => false

/-- Whether the spell places a `banner = True` effect (subject to the per-unit 3-banner cap). -/
def SpellId.isBanner : SpellId → Bool
  | .absorb | .undying | .sticky | .impending_doom
  | .soul_catcher | .taunt | .lesser_spawn | .farspawn => true
  | _ => false

/-- Exact deck multiplicity in the standard 132-card spell deck (`5 × 10 + 41 × 2 = 132`). -/
def SpellId.deckCopies : SpellId → ℕ
  | .fester | .unsummon | .stumble | .shield | .reposition => 10
  | _ => 2

theorem spellId_card : Fintype.card SpellId = 46 := by decide
theorem spellId_cantrip_count : (univ.filter (fun s : SpellId => s.isCantrip)).card = 10 := by decide
theorem spellId_sorcery_count : (univ.filter (fun s : SpellId => s.manaCost = 1)).card = 12 := by decide
theorem spellId_normal_count :
    (univ.filter (fun s : SpellId => !s.isCantrip && s.manaCost = 0)).card = 24 := by decide
theorem spellId_duration_count : (univ.filter (fun s : SpellId => s.isDuration)).card = 18 := by decide
theorem spellId_banner_count : (univ.filter (fun s : SpellId => s.isBanner)).card = 8 := by decide
theorem spellId_total_deck_copies : ∑ s : SpellId, s.deckCopies = 132 := by decide

theorem spellId_cantrip_cost_zero (s : SpellId) (h : s.isCantrip = true) : s.manaCost = 0 := by
  cases s <;> simp_all [SpellId.isCantrip, SpellId.manaCost]

/-- The 4 standard permanent singleton terrains (`maps.py:248-261`). -/
inductive Terrain4
  | firestorm
  | earthquake
  | flood
  | whirlwind
  deriving DecidableEq, Repr

instance : Fintype Terrain4 where
  elems := {.firestorm, .earthquake, .flood, .whirlwind}
  complete := by intro τ; cases τ <;> simp

theorem terrain4_card : Fintype.card Terrain4 = 4 := by decide

def Terrain4.spellId : Terrain4 → SpellId
  | .firestorm => .firestorm
  | .earthquake => .earthquake
  | .flood => .flood
  | .whirlwind => .whirlwind

/-- Base stats of a Minions unit type (`units.py` & `game.py:7729-7772`).
`starCount = 0` denotes numeric attack (`attack`); `starCount ∈ {1, 2, 3}` denotes `*`/`**`/`***`
multi-unsummon attacks (`game.py:7729-7752`); `flurry = true` allows splitting numeric attack damage
across multiple strikes (`game.py:7757-7767`). -/
structure UnitStats where
  defense : ℕ
  speed : ℕ
  attack : ℕ
  starCount : ℕ := 0
  flurry : Bool := false
  range : ℕ := 1
  flying : Bool := false
  persistent : Bool := false
  ward : ℕ := 0
  spawn : Bool := false
  lumbering : Bool := false
  isNecro : Bool := false
  rebate : ℕ := 0
  deriving DecidableEq, Repr

/-- Exact terrain entry & spawn filter from `maps.py:248-261`. -/
def terrainAllowsEntry (τ : Terrain4) (st : UnitStats) : Bool :=
  match τ with
  | .firestorm => decide (4 ≤ st.defense)
  | .earthquake => decide (2 ≤ st.speed)
  | .flood => st.flying
  | .whirlwind => st.persistent

/-- Active EOT durations placed this turn on a friendly unit (`Cat 4a/4c`).
Order-sensitive `shield` (`×2` defense, `+1` Ward) and `protection` (`+3` defense) are represented
faithfully via the affine defense transform `d ↦ d * defMult + defAdd` (`units.py:1370-1372`),
so `(d + 3) * 2 ≠ 2 * d + 3` is preserved identically! -/
structure FriendlyDurs where
  defMult : ℕ := 1
  defAdd : ℕ := 0
  wardBonus : ℕ := 0
  persistent : Bool := false
  taunt : Bool := false
  sticky : Bool := false
  absorb : Bool := false
  undying : Bool := false
  soulCatcher : Bool := false
  deriving DecidableEq, Repr

def FriendlyDurs.empty : FriendlyDurs := {}

def FriendlyDurs.bannerCount (d : FriendlyDurs) : ℕ :=
  (if d.taunt then 1 else 0) +
  (if d.sticky then 1 else 0) +
  (if d.absorb then 1 else 0) +
  (if d.undying then 1 else 0) +
  (if d.soulCatcher then 1 else 0)

/-- Active EOT durations placed this turn on an enemy minion (`Cat 2a/4a`). -/
structure EnemyDurs where
  weakenCount : ℕ := 0
  nerfCount : ℕ := 0
  rayOfEnfeeblement : Bool := false
  freezeRay : Bool := false
  lumbering : Bool := false
  shackle : Bool := false
  wingClip : Bool := false
  impendingDoom : Bool := false
  deriving DecidableEq, Repr

def EnemyDurs.empty : EnemyDurs := {}

def EnemyDurs.bannerCount (d : EnemyDurs) : ℕ :=
  if d.impendingDoom then 1 else 0

/-- Effective friendly stats during the caster's turn (`units.py:1370-1375`, `game.py:803-811`):
`shield` updates `(defMult, defAdd, wardBonus) ↦ (2*defMult, 2*defAdd, wardBonus+1)`,
`protection` updates `(defMult, defAdd) ↦ (defMult, defAdd+3)`, `persistent` grants Persistent.
Crucially, these take effect immediately and can unlock `firestorm` / `whirlwind` entry! -/
def effectiveFriendlyStats (base : UnitStats) (d : FriendlyDurs) (spawnGranted : Bool) : UnitStats :=
  { base with
    defense := base.defense * d.defMult + d.defAdd
    ward := base.ward + d.wardBonus
    persistent := base.persistent || d.persistent
    spawn := base.spawn || spawnGranted }

/-- Effective enemy stats during the caster's turn (`game.py:803-820`):
`wing_clip` removes Flying; `shackle` caps speed/range to 1; adjacent friendly `sticky` sets speed 0. -/
def effectiveEnemyStats (base : UnitStats) (d : EnemyDurs) (stickyAdj : Bool) : UnitStats :=
  { base with
    flying := base.flying && !d.wingClip
    speed := if stickyAdj then 0 else if d.shackle then min base.speed 1 else base.speed
    range := if d.shackle then min base.range 1 else base.range }

/-- Enemy fate at end of turn (`Stage::Fates` values). -/
inductive EnemyFate
  | keep
  | kill
  | unsummon
  deriving DecidableEq, Repr

/-! ## Section 2: Faithful 46-Spell Operational Model (`FullTurnInst`, `FullTurnSt`, `FullAct`) -/

/-- Exact hex-entry predicate (`game.py:6673-6717`). -/
def canEnterHex {H : Type} [DecidableEq H]
    (st : UnitStats) (water : Finset H) (terr : Terrain4 → Option H)
    (block : Finset H) (h : H) : Prop :=
  h ∉ block ∧
  (h ∈ water → st.flying = true) ∧
  (∀ τ : Terrain4, terr τ = some h → terrainAllowsEntry τ st = true)

instance {H : Type} [DecidableEq H] (st : UnitStats) (water : Finset H)
    (terr : Terrain4 → Option H) (block : Finset H) (h : H) :
    Decidable (canEnterHex st water terr block h) := by
  unfold canEnterHex; infer_instance

/-- Legal movement path of length `≤ steps` from `h₁` to `h₂` (`game.py:_movement_path`).
Friends never block paths; non-flying units cannot pass through living enemies (`enemyOcc`),
flying units may fly over living enemies but cannot land on an occupied hex (`h₂ ∉ enemyOcc`). -/
inductive WalkPath {H : Type} [DecidableEq H] (adj : H → H → Bool)
    (st : UnitStats) (water : Finset H) (terr : Terrain4 → Option H)
    (block : Finset H) (enemyOcc : Finset H) : ℕ → H → H → Prop
  | refl (k : ℕ) (h : H) : WalkPath adj st water terr block enemyOcc k h h
  | step {k : ℕ} {h₁ h₂ h₃ : H} :
      adj h₁ h₂ = true →
      canEnterHex st water terr block h₂ →
      (st.flying = false → h₂ ∉ enemyOcc) →
      WalkPath adj st water terr block enemyOcc k h₂ h₃ →
      WalkPath adj st water terr block enemyOcc (k + 1) h₁ h₃

/-- `WalkPath` is monotone in available steps. -/
theorem walkPath_mono_steps {H : Type} [DecidableEq H] {adj : H → H → Bool}
    {st : UnitStats} {water : Finset H} {terr : Terrain4 → Option H}
    {block enemyOcc : Finset H} {k₁ k₂ : ℕ} {h₁ h₂ : H}
    (hk : k₁ ≤ k₂) (hp : WalkPath adj st water terr block enemyOcc k₁ h₁ h₂) :
    WalkPath adj st water terr block enemyOcc k₂ h₁ h₂ := by
  induction hp generalizing k₂ with
  | refl _ h => exact .refl k₂ h
  | step hadj hent hfly _ ih =>
    obtain ⟨m, rfl⟩ : ∃ m, k₂ = m + 1 := ⟨k₂ - 1, by omega⟩
    exact .step hadj hent hfly (ih (by omega))

/-- `WalkPath` is anti-monotone in obstacles (`block`, `enemyOcc`, terrains) and monotone in
removing terrains/enemies. -/
theorem walkPath_mono_obstacles {H : Type} [DecidableEq H] {adj : H → H → Bool}
    {st : UnitStats} {water : Finset H} {terr₁ terr₂ : Terrain4 → Option H}
    {block₁ block₂ enemyOcc₁ enemyOcc₂ : Finset H} {k : ℕ} {h₁ h₂ : H}
    (hB : block₁ ⊆ block₂)
    (hE : enemyOcc₁ ⊆ enemyOcc₂)
    (hT : ∀ τ h, terr₁ τ = some h → terr₂ τ = some h)
    (hp : WalkPath adj st water terr₂ block₂ enemyOcc₂ k h₁ h₂) :
    WalkPath adj st water terr₁ block₁ enemyOcc₁ k h₁ h₂ := by
  induction hp with
  | refl k h => exact .refl k h
  | step hadj hent hfly _ ih =>
    refine .step hadj ?_ (fun hf hmem => hfly hf (hE hmem)) ih
    exact ⟨fun hb => hent.1 (hB hb), hent.2.1, fun τ hτ => hent.2.2 τ (hT τ _ hτ)⟩

/-- Friendly unit IDs: `Sum.inl u` for start-of-turn friendly units `U`,
`Sum.inr s` for freshly spawned units from slot pool `S`. -/
abbrev FUnit (U S : Type) := U ⊕ S

/-- Complete, faithful start-of-turn board instance for all 46 Minions spells. -/
structure FullTurnInst (U E S H T : Type)
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T] where
  /-- Default board hex (used only for unspawned slot placeholders outside `fAlive`). -/
  defaultHex : H
  /-- Hex adjacency (symmetric, irreflexive). -/
  adj : H → H → Bool
  adj_symm : ∀ h₁ h₂, adj h₁ h₂ = adj h₂ h₁
  adj_irrefl : ∀ h, adj h h = false
  /-- Hex distance `≤ 2` (for `double_stumble` and `farspawn`). -/
  dist2 : H → H → Bool
  /-- Water hexes (`flying` required to enter; `wing_clip` disallowed). -/
  water : Finset H
  /-- Graveyard hexes (each occupied by a friendly unit at EOT yields income). -/
  graveyards : Finset H
  /-- Souls gained per occupied graveyard at EOT. -/
  incomePerGraveyard : ℕ := 1
  /-- Unit type stats table. -/
  typeStats : T → UnitStats
  /-- Canonical Zombie type (for `raise_zombie`). -/
  zombieType : T
  /-- Attack-range predicate for a unit with stats `st` from `h_u` to `h_e`. -/
  inRange : UnitStats → H → H → Bool
  /-- Start-of-turn friendly units `U`. -/
  orig : U → H
  orig_inj : Function.Injective orig
  uType : U → T
  uInitBanners : U → ℕ := fun _ => 0
  /-- Start-of-turn enemy units `E`. -/
  eh : E → H
  eh_inj : Function.Injective eh
  orig_ne_eh : ∀ u e, orig u ≠ eh e
  eType : E → T
  eHp : E → ℕ
  eHp_pos : ∀ e, 0 < eHp e
  eNecro : E → Bool := fun _ => false
  eInitAbsorb : E → Bool := fun _ => false
  eInitUndying : E → Bool := fun _ => false
  eInitSoulCatcher : E → Bool := fun _ => false
  eInitTaunt : E → Bool := fun _ => false
  eInitSticky : E → Bool := fun _ => false
  eInitBanners : E → ℕ := fun _ => 0
  /-- Initial permanent singleton terrains (`|T₀| ≤ 4`). -/
  initTerrains : Terrain4 → Option H := fun _ => none
  /-- Initial blockades (none at start of our turn, since ours expired, kept general). -/
  initBlockades : Finset H := ∅
  /-- Starting spell hand multiset on this board. -/
  initHand : Multiset SpellId
  /-- Starting reinforcement multiset on this board. -/
  initReinf : Multiset T
  /-- Starting mana (`-mana_drains` from opponent's `drain`). -/
  initMana : ℤ := 0
  /-- Whether Unlimited Mana Necromancer is active. -/
  initInfMana : Bool := false
  /-- Starting souls. -/
  initSouls : ℕ := 0
  /-- Whether voluntary `Exile` is enabled. -/
  allowExile : Bool := true
  /-- Whether simultaneous ring-cycle moves (`MinionsMove::Cycle`, Rust engine
  `crates/games/minions/src/game.rs:30-31, 1681` & `CombatSplit.lean:109`) are enabled.
  Set `false` for strict single-unit Python `game.py:7468` `move_unit` semantics. -/
  allowCycles : Bool := true

/-- Dynamic state during a complete 46-spell Minions turn. -/
@[ext]
structure FullTurnSt (U E S H T : Type) where
  fAlive : Finset (FUnit U S)
  fPos : FUnit U S → H
  fType : FUnit U S → T
  fMoved : Finset (FUnit U S)
  fAttacked : Finset (FUnit U S)
  fExhausted : Finset (FUnit U S)
  fSpawned : Finset (FUnit U S)
  fLastTarget : FUnit U S → Option E
  fDur : FUnit U S → FriendlyDurs
  fSpawnGrant : Finset (FUnit U S)
  fLesserGrant : FUnit U S → ℕ
  fFarGrant : FUnit U S → ℕ
  fMoveRem : FUnit U S → ℕ
  fFlurryRem : FUnit U S → ℕ
  fStarRem : FUnit U S → ℕ
  lastMover : Option (FUnit U S)
  eFate : E → EnemyFate
  ePos : E → H
  eDmg : E → ℕ
  eCrit : E → ℕ
  eForceBack : Finset E
  eAbsorb : Finset E
  eUndying : Finset E
  eSoulCatcher : Finset E
  eTaunt : Finset E
  eSticky : Finset E
  eDur : E → EnemyDurs
  terrains : Terrain4 → Option H
  blockades : Finset H
  oppManaDrains : ℕ
  necroWin : Bool
  hand : Multiset SpellId
  reinf : Multiset T
  mana : ℤ
  infMana : Bool
  repeatActive : Bool
  souls : ℕ

section OperationalSemantics

variable {U E S H T : Type}
variable [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
variable [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]

/-- Initial turn state for instance `I`. -/
def initSt (I : FullTurnInst U E S H T) : FullTurnSt U E S H T where
  fAlive := univ.image Sum.inl
  fPos := fun w => match w with
    | .inl u => I.orig u
    | .inr _ => I.defaultHex
  fType := fun w => match w with
    | .inl u => I.uType u
    | .inr _ => I.zombieType
  fMoved := ∅
  fAttacked := ∅
  fExhausted := ∅
  fSpawned := ∅
  fLastTarget := fun _ => none
  fDur := fun _ => FriendlyDurs.empty
  fSpawnGrant := ∅
  fLesserGrant := fun _ => 0
  fFarGrant := fun _ => 0
  fMoveRem := fun w => match w with
    | .inl u => (I.typeStats (I.uType u)).speed
    | .inr _ => 0
  fFlurryRem := fun w => match w with
    | .inl u => (I.typeStats (I.uType u)).attack
    | .inr _ => 0
  fStarRem := fun w => match w with
    | .inl u => (I.typeStats (I.uType u)).starCount
    | .inr _ => 0
  lastMover := none
  eFate := fun _ => .keep
  ePos := I.eh
  eDmg := fun _ => 0
  eCrit := fun _ => 0
  eForceBack := ∅
  eAbsorb := univ.filter (fun e => I.eInitAbsorb e = true)
  eUndying := univ.filter (fun e => I.eInitUndying e = true)
  eSoulCatcher := univ.filter (fun e => I.eInitSoulCatcher e = true)
  eTaunt := univ.filter (fun e => I.eInitTaunt e = true)
  eSticky := univ.filter (fun e => I.eInitSticky e = true)
  eDur := fun _ => EnemyDurs.empty
  terrains := I.initTerrains
  blockades := I.initBlockades
  oppManaDrains := 0
  necroWin := false
  hand := I.initHand
  reinf := I.initReinf
  mana := I.initMana
  infMana := I.initInfMana
  repeatActive := false
  souls := I.initSouls

end OperationalSemantics

/-- Helper: living enemies in state `s`. -/
def livingEnemies {U E S H T : Type} [Fintype E] [DecidableEq E]
    (s : FullTurnSt U E S H T) : Finset E :=
  univ.filter (fun e => s.eFate e = .keep)

/-- Helper: hexes occupied by living enemies. -/
def enemyHexes {U E S H T : Type} [Fintype E] [DecidableEq E] [DecidableEq H]
    (s : FullTurnSt U E S H T) : Finset H :=
  (livingEnemies s).image s.ePos

/-- Helper: hexes occupied by living friendly units. -/
def friendlyHexes {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    (s : FullTurnSt U E S H T) : Finset H :=
  s.fAlive.image s.fPos

/-- Helper: whether hex `h` is occupied by any living unit (friendly or enemy). -/
def isOccupied {U E S H T : Type} [Fintype E] [DecidableEq U] [DecidableEq S] [DecidableEq E] [DecidableEq H]
    (s : FullTurnSt U E S H T) (h : H) : Prop :=
  (∃ w ∈ s.fAlive, s.fPos w = h) ∨ (∃ e, s.eFate e = .keep ∧ s.ePos e = h)

/-- Helper: whether hex `h` has any terrain. -/
def hasTerrain {H : Type} [DecidableEq H] (terr : Terrain4 → Option H) (h : H) : Prop :=
  ∃ τ : Terrain4, terr τ = some h

/-- Helper: empty plain hex (`is_empty` in `game.py:6610-6617, 7461`: unoccupied, not water,
not a graveyard, and no terrain; note `game.py` allows placing terrain on a blockaded empty plain
hex while `blockade` checks `h ∉ s.blockades` explicitly at `game.py:8622`). -/
def isEmptyPlain {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (h : H) : Prop :=
  ¬ isOccupied s h ∧ h ∉ I.water ∧ h ∉ I.graveyards ∧ ¬ hasTerrain s.terrains h

/-- Effective stats of friendly unit `w` in state `s`. -/
def fStats {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) : UnitStats :=
  effectiveFriendlyStats (I.typeStats (s.fType w)) (s.fDur w) (decide (w ∈ s.fSpawnGrant))

/-- Whether friendly unit `w` is a minion (not our Necromancer). -/
def fIsMinion {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) : Bool :=
  !(I.typeStats (s.fType w)).isNecro

/-- Whether enemy `e` is adjacent to a living friendly unit with `Sticky` (from this turn). -/
def enemyStickyAdj {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) : Bool :=
  decide (∃ w ∈ s.fAlive, (s.fDur w).sticky = true ∧ I.adj (s.fPos w) (s.ePos e) = true)

/-- Effective stats of enemy `e` in state `s`. -/
def eStats {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) : UnitStats :=
  effectiveEnemyStats (I.typeStats (I.eType e)) (s.eDur e) (enemyStickyAdj I s e)

/-- Whether friendly unit `w` is immobilized by an adjacent living enemy with `Sticky`
(dynamic `s.eSticky` so `Undying` revival strips enemy Sticky per `game.py:7543-7547`). -/
def friendlyStickyLocked {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) : Prop :=
  fIsMinion I s w = true ∧
  ∃ e, s.eFate e = .keep ∧ e ∈ s.eSticky ∧ I.adj (s.fPos w) (s.ePos e) = true

/-- Taunt restriction (`game.py:8651-8661`): a friendly minion adjacent to a living enemy with
`Taunt` may only attack adjacent taunting enemies (Necromancers are exempt; dynamic `s.eTaunt`). -/
def tauntAllows {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) (e : E) : Prop :=
  fIsMinion I s w = true →
  (∃ e', s.eFate e' = .keep ∧ e' ∈ s.eTaunt ∧ I.adj (s.fPos w) (s.ePos e') = true) →
  e ∈ s.eTaunt ∧ I.adj (s.fPos w) (s.ePos e) = true

/-- Current total banner count on a friendly unit `w` (`game.py:7871-7878`). -/
def fBannerCount {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) : ℕ :=
  (match w with | .inl u => I.uInitBanners u | .inr _ => 0) +
  (s.fDur w).bannerCount + s.fLesserGrant w + s.fFarGrant w

/-- Current total banner count on an enemy `e` (`game.py:7871-7878`). -/
def eBannerCount {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) : ℕ :=
  I.eInitBanners e + (s.eDur e).bannerCount

/-- Exact `game.py:7890-7975` spell payment legality (`_charge_spell` + Cantrip + Ward + `infMana`).
Note: `remaining_cards = s.hand.card - 1` even when `repeat` returns the card after resolution! -/
def canPaySpell {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wardCost : ℕ) : Prop :=
  sp ∈ s.hand ∧
  let cantripBonus : ℤ := if sp.isCantrip then 1 else 0
  let effCost : ℤ := if s.infMana then 0 else ((sp.manaCost + wardCost : ℕ) : ℤ)
  let manaAfter : ℤ := s.mana + cantripBonus - effCost
  manaAfter ≥ -((s.hand.card - 1 : ℕ) : ℤ)

/-- State update for charging a spell card (including Cantrip `+1`, `infMana`, and `repeat` bounce). -/
def chargeSpell {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wardCost : ℕ) : FullTurnSt U E S H T :=
  let cantripBonus : ℤ := if sp.isCantrip then 1 else 0
  let effCost : ℤ := if s.infMana then 0 else ((sp.manaCost + wardCost : ℕ) : ℤ)
  let repeatThis : Bool := s.repeatActive && !sp.isDuration
  { s with
    mana := s.mana + cantripBonus - effCost
    repeatActive := if repeatThis then false else s.repeatActive
    hand := if repeatThis then s.hand else s.hand.erase sp }

/-- Exact `_note_action` from `game.py:6845-6847`: whenever a different living unit acts,
the previous mover's `fMoveRem` drops to `0`. -/
def noteAction {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (actor : FUnit U S) : FullTurnSt U E S H T :=
  match s.lastMover with
  | some prev =>
      if prev ≠ actor ∧ prev ∈ s.fAlive then
        { s with fMoveRem := Function.update s.fMoveRem prev 0 }
      else s
  | none => s

@[simp] theorem noteAction_fAlive {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fAlive = s.fAlive := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fPos {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fPos = s.fPos := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fType {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fType = s.fType := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fMoved {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fMoved = s.fMoved := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fAttacked {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fAttacked = s.fAttacked := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fExhausted {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fExhausted = s.fExhausted := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fSpawned {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fSpawned = s.fSpawned := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fDur {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fDur = s.fDur := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fSpawnGrant {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fSpawnGrant = s.fSpawnGrant := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fLesserGrant {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fLesserGrant = s.fLesserGrant := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fFarGrant {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).fFarGrant = s.fFarGrant := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_eFate {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).eFate = s.eFate := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_ePos {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).ePos = s.ePos := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_eSticky {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).eSticky = s.eSticky := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_terrains {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).terrains = s.terrains := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_blockades {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).blockades = s.blockades := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_hand {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).hand = s.hand := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_mana {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).mana = s.mana := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_reinf {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).reinf = s.reinf := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_infMana {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).infMana = s.infMana := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_repeatActive {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (a : FUnit U S) : (noteAction s a).repeatActive = s.repeatActive := by
  unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
@[simp] theorem noteAction_fStats {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (a w : FUnit U S) :
    fStats I (noteAction s a) w = fStats I s w := by
  simp [fStats]

/-- Post-`soul_catcher` core of `_kill_unit` (`game.py:7540-7556`):
if `Undying` is active, resummons at 0 damage AND strips ALL of `e`'s own friendly durations
(`eUndying`, `eAbsorb`, `eSoulCatcher`, `eTaunt`, `eSticky`); otherwise kills `e`. -/
def applyKillCore {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (_I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) : FullTurnSt U E S H T :=
  if e ∈ s.eUndying then
    { s with
      eDmg := Function.update s.eDmg e 0
      eUndying := s.eUndying.erase e
      eAbsorb := s.eAbsorb.erase e
      eSoulCatcher := s.eSoulCatcher.erase e
      eTaunt := s.eTaunt.erase e
      eSticky := s.eSticky.erase e }
  else
    { s with eFate := Function.update s.eFate e .kill }

/-- Apply killing damage (`_kill_unit` + `_destroy_doomed_leaving_unit`, `game.py:7513-7568`):
1. Enemy Necromancer → `.kill` + `necroWin := true`;
2. `Soul Catcher` → strips `eSoulCatcher`, then checks `impendingDoom` (stripping `impendingDoom`
   and calling `applyKillCore`, which may trigger `Undying`), else unsummons;
3. Otherwise → `applyKillCore` (`Undying` revival stripping all enemy-owned durations, or `.kill`). -/
def applyKillEnemy {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) : FullTurnSt U E S H T :=
  if I.eNecro e then
    { s with
      eFate := Function.update s.eFate e .kill
      necroWin := true }
  else if e ∈ s.eSoulCatcher then
    let s1 := { s with eSoulCatcher := s.eSoulCatcher.erase e }
    if (s1.eDur e).impendingDoom then
      let s2 := { s1 with eDur := Function.update s1.eDur e { s1.eDur e with impendingDoom := false } }
      applyKillCore I s2 e
    else
      { s1 with eFate := Function.update s1.eFate e .unsummon }
  else
    applyKillCore I s e

/-- Apply direct damage `d` to enemy `e` (bypasses `Absorb` and `Critical Hit`). -/
def applyDirectDmg {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) (d : ℕ) : FullTurnSt U E S H T :=
  let newDmg := s.eDmg e + d
  let s1 := { s with eDmg := Function.update s.eDmg e newDmg }
  if I.eHp e ≤ newDmg then applyKillEnemy I s1 e else s1

/-- Apply `_unsummon_unit` (`game.py:7584-7612`):
- Persistent unit → deals `max 1 persDmg` direct damage (calling `applyKillEnemy` if lethal);
- Non-persistent Enemy Necromancer → adds `+1` damage without `_kill_unit` or crit doubling (`7605-7607`);
- Non-persistent minion with `impending_doom` → strips `impending_doom` and calls `applyKillEnemy` (`7608`);
- Otherwise → unsummons (`eFate := .unsummon`). -/
def applyUnsummonEnemy {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) (persDmg : ℕ := 1) :
    FullTurnSt U E S H T :=
  if (I.typeStats (I.eType e)).persistent then
    applyDirectDmg I s e (max 1 persDmg)
  else if I.eNecro e then
    { s with eDmg := Function.update s.eDmg e (s.eDmg e + 1) }
  else if (s.eDur e).impendingDoom then
    let s1 := { s with eDur := Function.update s.eDur e { s.eDur e with impendingDoom := false } }
    applyKillEnemy I s1 e
  else
    { s with eFate := Function.update s.eFate e .unsummon }

/-- Apply a combat attack (normal or Cat 1c additional attack) from `w` against `e`,
handling `_note_action`, `Absorb`, stackable `Critical Hit` (`eCrit e > 0`), `*` vs numeric damage,
and `fLastTarget`. Does NOT set `fExhausted` (`game.py:7805`). -/
def applyCombatStrike {U E S H T : Type} [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T)
    (w : FUnit U S) (e : E) (dmg : ℕ) (isStar : Bool) : FullTurnSt U E S H T :=
  let sN := noteAction s w
  let hasCrit : Bool := decide (0 < sN.eCrit e)
  let s0 := { sN with
    fAttacked := insert w sN.fAttacked
    fLastTarget := Function.update sN.fLastTarget w (some e)
    eCrit := if hasCrit then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
  if e ∈ s0.eAbsorb then
    { s0 with eAbsorb := s0.eAbsorb.erase e }
  else if isStar then
    applyUnsummonEnemy I s0 e (if hasCrit then 2 else 1)
  else
    applyDirectDmg I s0 e (if hasCrit then 2 * dmg else dmg)

/-- All operational actions of a complete 46-spell Minions turn.
Every single one of the 46 in-scope spells has an explicit constructor.
Note: voluntary non-cantrip `.discard` (`game.py:7943-7947`) is the ONLY deterministic discard
action (no fictitious deterministic `settleDebt`!). -/
inductive FullAct (U E S H T : Type)
  -- Core non-spell board actions
  | move (w : FUnit U S) (h : H) (steps : ℕ)
  | moveCycle (M : Finset (FUnit U S)) (dest : FUnit U S → H)
  | attack (w : FUnit U S) (e : E) (flurryAmt : ℕ := 1)
  | exile (w : FUnit U S)
  | spawnUnit (slot : S) (t : T) (h : H) (anchor : FUnit U S)
  -- Voluntary non-cantrip discard (`game.py:7943-7947`, `+1` mana)
  | discard (sp : SpellId)
  -- Cat 1a (3)
  | castFester (e : E)
  | castDismember (e : E)
  | castUnsummon (e : E)
  -- Cat 1b (1)
  | castCriticalHit (e : E)
  -- Cat 1c (4) — PR #3 enforces `not source.exhausted`
  | castCleave (w : FUnit U S) (e : E)
  | castSunder (w : FUnit U S) (e : E)
  | castIntoTheVoid (w : FUnit U S) (e : E)
  | castUnholyMight (w : FUnit U S) (e : E)
  -- Cat 2a (6, with `wild_card` 3 modes)
  | castStumble (e : E) (h : H)
  | castDoubleStumble (e : E) (h : H)
  | castForceBack (e : E) (h : H)
  | castWildCardDmg (e : E)
  | castWildCardUnsummon (e : E)
  | castWildCardMove (e : E) (h : H)
  | castTrap (e : E) (h : H)
  | castImpendingDoom (e : E)
  -- Cat 2b (6)
  | castNormalize (τ : Terrain4)
  | castTerrain (τ : Terrain4) (anchor : FUnit U S) (h : H)
  | castTerraformFriendly (τ : Terrain4) (anchor : FUnit U S) (h : H)
  | castTerraformEnemy (τ : Terrain4) (anchor : E) (h : H)
  -- Cat 3a (3) — all set `exhausted = true`
  | castReposition (w : FUnit U S) (h : H)
  | castPortal (w₁ w₂ : FUnit U S)
  | castRetreat (w : FUnit U S) (h : H)
  -- Cat 3b (4)
  | castSpawnGrant (w : FUnit U S)
  | castLesserSpawn (w : FUnit U S)
  | castFarspawn (w : FUnit U S)
  | castRaiseZombie (anchor : FUnit U S) (slot : S) (h : H)
  -- Cat 4a (10)
  | castShield (w : FUnit U S)
  | castProtection (w : FUnit U S)
  | castPersistent (w : FUnit U S)
  | castWeaken (e : E)
  | castNerf (e : E)
  | castRayOfEnfeeblement (e : E)
  | castFreezeRay (e : E)
  | castLumbering (e : E)
  | castShackle (e : E)
  | castWingClip (e : E)
  -- Cat 4b (1)
  | castDrain
  -- Cat 4c (6)
  | castTaunt (w : FUnit U S)
  | castSticky (w : FUnit U S)
  | castAbsorb (w : FUnit U S)
  | castUndying (w : FUnit U S)
  | castSoulCatcher (w : FUnit U S)
  | castBlockade (anchor : FUnit U S) (h : H)
  -- Cat 4d (2)
  | castManaWell
  | castRepeat

/-- Exact operational precondition `enabled I s a` matching `game.py` + PR #3. -/
def enabled {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) : FullAct U E S H T → Prop
  | .move w h steps =>
      w ∈ s.fAlive ∧ w ∉ s.fExhausted ∧ w ∉ s.fAttacked ∧ w ∉ s.fSpawned ∧
      ¬ friendlyStickyLocked I s w ∧
      steps ≤ s.fMoveRem w ∧
      WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s) steps (s.fPos w) h ∧
      ¬ isOccupied s h
  | .moveCycle M dest =>
      I.allowCycles = true ∧
      M.Nonempty ∧
      (∀ w ∈ M, w ∈ s.fAlive ∧ w ∉ s.fExhausted ∧ w ∉ s.fAttacked ∧ w ∉ s.fSpawned ∧
        ¬ friendlyStickyLocked I s w ∧
        WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s)
          (s.fMoveRem w) (s.fPos w) (dest w)) ∧
      (∀ w ∈ M, ∃ v ∈ M, dest w = s.fPos v) ∧
      (∀ w₁ ∈ M, ∀ w₂ ∈ M, dest w₁ = dest w₂ → w₁ = w₂)
  | .attack w e flurryAmt =>
      w ∈ s.fAlive ∧ w ∉ s.fExhausted ∧
      (if 0 < (fStats I s w).starCount then
        0 < s.fStarRem w
       else if (fStats I s w).flurry then
        0 < flurryAmt ∧ flurryAmt ≤ s.fFlurryRem w
       else
        w ∉ s.fAttacked ∧ 0 < (fStats I s w).attack) ∧
      s.eFate e = .keep ∧ e ∉ s.eForceBack ∧
      ((fStats I s w).lumbering = true → w ∉ s.fMoved) ∧
      I.inRange (fStats I s w) (s.fPos w) (s.ePos e) = true ∧
      tauntAllows I s w e
  | .exile w =>
      I.allowExile = true ∧ w ∈ s.fAlive ∧ fIsMinion I s w = true
  | .spawnUnit slot t h anchor =>
      Sum.inr slot ∉ s.fAlive ∧ t ∈ s.reinf ∧
      ¬ isOccupied s h ∧ canEnterHex (I.typeStats t) I.water s.terrains s.blockades h ∧
      anchor ∈ s.fAlive ∧ anchor ∉ s.fExhausted ∧
      (((fStats I s anchor).spawn = true ∧ I.adj (s.fPos anchor) h = true) ∨
       (0 < s.fLesserGrant anchor ∧ I.adj (s.fPos anchor) h = true) ∨
       (0 < s.fFarGrant anchor ∧ (I.adj (s.fPos anchor) h = true ∨ I.dist2 (s.fPos anchor) h = true)))
  | .discard sp =>
      sp ∈ s.hand ∧ sp.isCantrip = false
  -- Cat 1a
  | .castFester e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      canPaySpell s .fester (I.typeStats (I.eType e)).ward
  | .castDismember e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      canPaySpell s .dismember (I.typeStats (I.eType e)).ward
  | .castUnsummon e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      canPaySpell s .unsummon (I.typeStats (I.eType e)).ward
  -- Cat 1b
  | .castCriticalHit e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .critical_hit (I.typeStats (I.eType e)).ward
  -- Cat 1c (PR #3: requires `w ∉ s.fExhausted`!)
  | .castCleave w e =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ w ∈ s.fAttacked ∧ w ∉ s.fExhausted ∧
      s.fLastTarget w ≠ some e ∧
      s.eFate e = .keep ∧ I.eNecro e = false ∧ e ∉ s.eForceBack ∧
      ((fStats I s w).attack > 0 ∨ 0 < (fStats I s w).starCount) ∧
      I.inRange (fStats I s w) (s.fPos w) (s.ePos e) = true ∧
      tauntAllows I s w e ∧
      canPaySpell s .cleave (I.typeStats (I.eType e)).ward
  | .castSunder w e =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ w ∈ s.fAttacked ∧ w ∉ s.fExhausted ∧
      s.fLastTarget w ≠ some e ∧
      s.eFate e = .keep ∧ I.eNecro e = false ∧ e ∉ s.eForceBack ∧
      ((fStats I s w).attack > 0 ∨ 0 < (fStats I s w).starCount) ∧
      I.inRange (fStats I s w) (s.fPos w) (s.ePos e) = true ∧
      tauntAllows I s w e ∧
      canPaySpell s .sunder (I.typeStats (I.eType e)).ward
  | .castIntoTheVoid w e =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ w ∈ s.fAttacked ∧ w ∉ s.fExhausted ∧
      s.fLastTarget w ≠ some e ∧
      s.eFate e = .keep ∧ I.eNecro e = false ∧ e ∉ s.eForceBack ∧
      ((fStats I s w).attack > 0 ∨ 0 < (fStats I s w).starCount) ∧
      I.inRange (fStats I s w) (s.fPos w) (s.ePos e) = true ∧
      tauntAllows I s w e ∧
      canPaySpell s .into_the_void (I.typeStats (I.eType e)).ward
  | .castUnholyMight w e =>
      w ∈ s.fAlive ∧ fIsMinion I s w = false ∧ w ∈ s.fAttacked ∧ w ∉ s.fExhausted ∧
      s.fLastTarget w ≠ some e ∧
      s.eFate e = .keep ∧ I.eNecro e = false ∧ e ∉ s.eForceBack ∧
      ((fStats I s w).attack > 0 ∨ 0 < (fStats I s w).starCount) ∧
      I.adj (s.fPos w) (s.ePos e) = true ∧
      I.inRange (fStats I s w) (s.fPos w) (s.ePos e) = true ∧
      canPaySpell s .unholy_might (I.typeStats (I.eType e)).ward
  -- Cat 2a
  | .castStumble e h =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      I.adj (s.ePos e) h = true ∧ ¬ isOccupied s h ∧
      canEnterHex (eStats I s e) I.water s.terrains s.blockades h ∧
      canPaySpell s .stumble (I.typeStats (I.eType e)).ward
  | .castDoubleStumble e h =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      (I.adj (s.ePos e) h = true ∨ I.dist2 (s.ePos e) h = true) ∧ ¬ isOccupied s h ∧
      canEnterHex (eStats I s e) I.water s.terrains s.blockades h ∧
      canPaySpell s .double_stumble (I.typeStats (I.eType e)).ward
  | .castForceBack e h =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      I.adj (s.ePos e) h = true ∧ ¬ isOccupied s h ∧
      canEnterHex (eStats I s e) I.water s.terrains s.blockades h ∧
      canPaySpell s .force_back (I.typeStats (I.eType e)).ward
  | .castWildCardDmg e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      canPaySpell s .wild_card (I.typeStats (I.eType e)).ward
  | .castWildCardUnsummon e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      canPaySpell s .wild_card (I.typeStats (I.eType e)).ward
  | .castWildCardMove e h =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      I.adj (s.ePos e) h = true ∧ ¬ isOccupied s h ∧
      canEnterHex (eStats I s e) I.water s.terrains s.blockades h ∧
      canPaySpell s .wild_card (I.typeStats (I.eType e)).ward
  | .castTrap e h =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      (s.eDmg e + 1 < I.eHp e →
        I.adj (s.ePos e) h = true ∧ ¬ isOccupied s h ∧
        canEnterHex (eStats I s e) I.water s.terrains s.blockades h) ∧
      canPaySpell s .trap (I.typeStats (I.eType e)).ward
  | .castImpendingDoom e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
      eBannerCount I s e < 3 ∧
      canPaySpell s .impending_doom (I.typeStats (I.eType e)).ward
  -- Cat 2b (`normalize` allowed even when terrain is absent in `game.py`)
  | .castNormalize _τ =>
      canPaySpell s .normalize 0
  | .castTerrain τ anchor h =>
      anchor ∈ s.fAlive ∧ anchor ∉ s.fExhausted ∧
      I.adj (s.fPos anchor) h = true ∧ isEmptyPlain I s h ∧
      canPaySpell s τ.spellId 0
  | .castTerraformFriendly _τ anchor h =>
      anchor ∈ s.fAlive ∧ anchor ∉ s.fExhausted ∧
      I.adj (s.fPos anchor) h = true ∧ isEmptyPlain I s h ∧
      canPaySpell s .terraform 0
  | .castTerraformEnemy _τ anchor h =>
      s.eFate anchor = .keep ∧
      I.adj (s.ePos anchor) h = true ∧ isEmptyPlain I s h ∧
      canPaySpell s .terraform (I.typeStats (I.eType anchor)).ward
  -- Cat 3a
  | .castReposition w h =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧
      I.adj (s.fPos w) h = true ∧ ¬ isOccupied s h ∧
      canEnterHex (fStats I s w) I.water s.terrains s.blockades h ∧
      canPaySpell s .reposition 0
  | .castPortal w₁ w₂ =>
      w₁ ∈ s.fAlive ∧ w₂ ∈ s.fAlive ∧ w₁ ≠ w₂ ∧
      fIsMinion I s w₁ = true ∧ fIsMinion I s w₂ = true ∧
      canEnterHex (fStats I s w₁) I.water s.terrains s.blockades (s.fPos w₂) ∧
      canEnterHex (fStats I s w₂) I.water s.terrains s.blockades (s.fPos w₁) ∧
      canPaySpell s .portal 0
  | .castRetreat w h =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ w ∈ s.fAttacked ∧
      I.adj (s.fPos w) h = true ∧ ¬ isOccupied s h ∧
      canEnterHex (fStats I s w) I.water s.terrains s.blockades h ∧
      canPaySpell s .retreat 0
  -- Cat 3b
  | .castSpawnGrant w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ canPaySpell s .spawn 0
  | .castLesserSpawn w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ w ∉ s.fExhausted ∧
      fBannerCount I s w < 3 ∧ canPaySpell s .lesser_spawn 0
  | .castFarspawn w =>
      w ∈ s.fAlive ∧ w ∉ s.fExhausted ∧
      fBannerCount I s w < 3 ∧ canPaySpell s .farspawn 0
  | .castRaiseZombie anchor slot h =>
      Sum.inr slot ∉ s.fAlive ∧
      anchor ∈ s.fAlive ∧ fIsMinion I s anchor = true ∧ anchor ∉ s.fExhausted ∧
      -- `game.py:7358-7361, 8455-8466`: adjacent OR distance 2 consuming a `Farspawn` grant!
      (I.adj (s.fPos anchor) h = true ∨ (0 < s.fFarGrant anchor ∧ I.dist2 (s.fPos anchor) h = true)) ∧
      ¬ isOccupied s h ∧
      canEnterHex (I.typeStats I.zombieType) I.water s.terrains s.blockades h ∧
      canPaySpell s .raise_zombie 0
  -- Cat 4a
  | .castShield w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ canPaySpell s .shield 0
  | .castProtection w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ canPaySpell s .protection 0
  | .castPersistent w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ canPaySpell s .persistent 0
  | .castWeaken e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .weaken (I.typeStats (I.eType e)).ward
  | .castNerf e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .nerf (I.typeStats (I.eType e)).ward
  | .castRayOfEnfeeblement e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .ray_of_enfeeblement (I.typeStats (I.eType e)).ward
  | .castFreezeRay e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .freeze_ray (I.typeStats (I.eType e)).ward
  | .castLumbering e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .lumbering (I.typeStats (I.eType e)).ward
  | .castShackle e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      canPaySpell s .shackle (I.typeStats (I.eType e)).ward
  | .castWingClip e =>
      s.eFate e = .keep ∧ I.eNecro e = false ∧
      s.ePos e ∉ I.water ∧ ¬ hasTerrain s.terrains (s.ePos e) ∧
      canPaySpell s .wing_clip (I.typeStats (I.eType e)).ward
  -- Cat 4b
  | .castDrain => canPaySpell s .drain 0
  -- Cat 4c
  | .castTaunt w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ fBannerCount I s w < 3 ∧ canPaySpell s .taunt 0
  | .castSticky w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ fBannerCount I s w < 3 ∧ canPaySpell s .sticky 0
  | .castAbsorb w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ fBannerCount I s w < 3 ∧ canPaySpell s .absorb 0
  | .castUndying w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ fBannerCount I s w < 3 ∧ canPaySpell s .undying 0
  | .castSoulCatcher w =>
      w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ fBannerCount I s w < 3 ∧ canPaySpell s .soul_catcher 0
  | .castBlockade anchor h =>
      anchor ∈ s.fAlive ∧ anchor ∉ s.fExhausted ∧
      I.adj (s.fPos anchor) h = true ∧ isEmptyPlain I s h ∧ h ∉ s.blockades ∧
      canPaySpell s .blockade 0
  -- Cat 4d
  | .castManaWell => canPaySpell s .mana_well 0
  | .castRepeat => canPaySpell s .repeat 0

/-- Exact operational transition `apply I s a` matching `game.py`. -/
def apply {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) : FullAct U E S H T → FullTurnSt U E S H T
  | .move w h steps =>
      -- Moving does NOT set `fExhausted` (`game.py:7491`), and calls `_note_action` (`7487`)!
      let s0 := noteAction s w
      { s0 with
        fPos := Function.update s0.fPos w h
        fMoved := insert w s0.fMoved
        fMoveRem := Function.update s0.fMoveRem w (s0.fMoveRem w - steps)
        lastMover := some w }
  | .moveCycle M dest =>
      { s with
        fPos := fun w => if w ∈ M then dest w else s.fPos w
        fMoved := s.fMoved ∪ M
        fMoveRem := fun w => if w ∈ M then 0 else if s.lastMover = some w then 0 else s.fMoveRem w
        lastMover := none }
  | .attack w e flurryAmt =>
      let st := fStats I s w
      if 0 < st.starCount then
        let s1 := { s with fStarRem := Function.update s.fStarRem w (s.fStarRem w - 1) }
        applyCombatStrike I s1 w e 1 true
      else if st.flurry then
        let s1 := { s with fFlurryRem := Function.update s.fFlurryRem w (s.fFlurryRem w - flurryAmt) }
        applyCombatStrike I s1 w e flurryAmt false
      else
        applyCombatStrike I s w e st.attack false
  | .exile w =>
      { s with fAlive := s.fAlive.erase w }
  | .spawnUnit slot t h anchor =>
      let w : FUnit U S := Sum.inr slot
      let s0 := noteAction s anchor
      let nativeOk := (fStats I s0 anchor).spawn && I.adj (s0.fPos anchor) h
      let useLesser := !nativeOk && decide (0 < s0.fLesserGrant anchor) && I.adj (s0.fPos anchor) h
      let useFar := !nativeOk && !useLesser
      { s0 with
        fAlive := insert w s0.fAlive
        fPos := Function.update s0.fPos w h
        fType := Function.update s0.fType w t
        fExhausted := insert w s0.fExhausted -- Newly spawned units start exhausted!
        fSpawned := insert anchor s0.fSpawned -- `_freeze_spawner`: anchor cannot move after spawning!
        fDur := Function.update s0.fDur w FriendlyDurs.empty
        fMoveRem := Function.update s0.fMoveRem w 0
        fFlurryRem := Function.update s0.fFlurryRem w 0
        fStarRem := Function.update s0.fStarRem w 0
        reinf := s0.reinf.erase t
        fLesserGrant := if useLesser then Function.update s0.fLesserGrant anchor (s0.fLesserGrant anchor - 1)
                        else s0.fLesserGrant
        fFarGrant := if useFar then Function.update s0.fFarGrant anchor (s0.fFarGrant anchor - 1)
                     else s0.fFarGrant }
  | .discard sp =>
      { s with hand := s.hand.erase sp, mana := s.mana + 1 }
  -- Cat 1a
  | .castFester e =>
      applyDirectDmg I (chargeSpell s .fester (I.typeStats (I.eType e)).ward) e 1
  | .castDismember e =>
      applyDirectDmg I (chargeSpell s .dismember (I.typeStats (I.eType e)).ward) e 3
  | .castUnsummon e =>
      applyUnsummonEnemy I (chargeSpell s .unsummon (I.typeStats (I.eType e)).ward) e 1
  -- Cat 1b (stackable `critical_hit`, `game.py:8370`)
  | .castCriticalHit e =>
      let s1 := chargeSpell s .critical_hit (I.typeStats (I.eType e)).ward
      { s1 with eCrit := Function.update s1.eCrit e (s1.eCrit e + 1) }
  -- Cat 1c
  | .castCleave w e =>
      applyCombatStrike I (chargeSpell s .cleave (I.typeStats (I.eType e)).ward) w e 1 false
  | .castSunder w e =>
      applyCombatStrike I (chargeSpell s .sunder (I.typeStats (I.eType e)).ward) w e 2 false
  | .castIntoTheVoid w e =>
      applyCombatStrike I (chargeSpell s .into_the_void (I.typeStats (I.eType e)).ward) w e 1 true
  | .castUnholyMight w e =>
      applyCombatStrike I (chargeSpell s .unholy_might (I.typeStats (I.eType e)).ward) w e 1 true
  -- Cat 2a
  | .castStumble e h =>
      let s1 := chargeSpell s .stumble (I.typeStats (I.eType e)).ward
      { s1 with ePos := Function.update s1.ePos e h }
  | .castDoubleStumble e h =>
      let s1 := chargeSpell s .double_stumble (I.typeStats (I.eType e)).ward
      { s1 with ePos := Function.update s1.ePos e h }
  | .castForceBack e h =>
      let s1 := chargeSpell s .force_back (I.typeStats (I.eType e)).ward
      { s1 with ePos := Function.update s1.ePos e h, eForceBack := insert e s1.eForceBack }
  | .castWildCardDmg e =>
      applyDirectDmg I (chargeSpell s .wild_card (I.typeStats (I.eType e)).ward) e 1
  | .castWildCardUnsummon e =>
      applyUnsummonEnemy I (chargeSpell s .wild_card (I.typeStats (I.eType e)).ward) e 1
  | .castWildCardMove e h =>
      let s1 := chargeSpell s .wild_card (I.typeStats (I.eType e)).ward
      { s1 with ePos := Function.update s1.ePos e h }
  | .castTrap e h =>
      let s1 := chargeSpell s .trap (I.typeStats (I.eType e)).ward
      if s1.eDmg e + 1 < I.eHp e then
        let s2 := applyDirectDmg I s1 e 1
        { s2 with ePos := Function.update s2.ePos e h }
      else
        applyDirectDmg I s1 e 1
  | .castImpendingDoom e =>
      let s1 := chargeSpell s .impending_doom (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with impendingDoom := true } }
  -- Cat 2b
  | .castNormalize τ =>
      let s1 := chargeSpell s .normalize 0
      { s1 with terrains := Function.update s1.terrains τ none }
  | .castTerrain τ anchor h =>
      let s1 := noteAction (chargeSpell s τ.spellId 0) anchor
      { s1 with terrains := Function.update s1.terrains τ (some h) }
  | .castTerraformFriendly τ anchor h =>
      let s1 := noteAction (chargeSpell s .terraform 0) anchor
      { s1 with terrains := Function.update s1.terrains τ (some h) }
  | .castTerraformEnemy τ anchor h =>
      let s1 := chargeSpell s .terraform (I.typeStats (I.eType anchor)).ward
      { s1 with terrains := Function.update s1.terrains τ (some h) }
  -- Cat 3a (all set `fExhausted`)
  | .castReposition w h =>
      let s1 := chargeSpell s .reposition 0
      { s1 with fPos := Function.update s1.fPos w h, fExhausted := insert w s1.fExhausted }
  | .castPortal w₁ w₂ =>
      let s1 := chargeSpell s .portal 0
      let h₁ := s1.fPos w₁
      let h₂ := s1.fPos w₂
      { s1 with
        fPos := Function.update (Function.update s1.fPos w₁ h₂) w₂ h₁
        fExhausted := insert w₁ (insert w₂ s1.fExhausted) }
  | .castRetreat w h =>
      let s1 := chargeSpell s .retreat 0
      { s1 with fPos := Function.update s1.fPos w h, fExhausted := insert w s1.fExhausted }
  -- Cat 3b
  | .castSpawnGrant w =>
      let s1 := chargeSpell s .spawn 0
      { s1 with fSpawnGrant := insert w s1.fSpawnGrant }
  | .castLesserSpawn w =>
      let s1 := chargeSpell s .lesser_spawn 0
      { s1 with fLesserGrant := Function.update s1.fLesserGrant w (s1.fLesserGrant w + 1) }
  | .castFarspawn w =>
      let s1 := chargeSpell s .farspawn 0
      { s1 with fFarGrant := Function.update s1.fFarGrant w (s1.fFarGrant w + 1) }
  | .castRaiseZombie anchor slot h =>
      let s1 := noteAction (chargeSpell s .raise_zombie 0) anchor
      let w : FUnit U S := Sum.inr slot
      let useFar := !(I.adj (s1.fPos anchor) h)
      { s1 with
        fAlive := insert w s1.fAlive
        fPos := Function.update s1.fPos w h
        fType := Function.update s1.fType w I.zombieType
        fExhausted := insert w s1.fExhausted
        fSpawned := insert anchor s1.fSpawned
        fDur := Function.update s1.fDur w FriendlyDurs.empty
        fMoveRem := Function.update s1.fMoveRem w 0
        fFlurryRem := Function.update s1.fFlurryRem w 0
        fStarRem := Function.update s1.fStarRem w 0
        fFarGrant := if useFar then Function.update s1.fFarGrant anchor (s1.fFarGrant anchor - 1)
                     else s1.fFarGrant }
  -- Cat 4a (order-sensitive affine `shield`/`protection` per `units.py:1370-1372`)
  | .castShield w =>
      let s1 := chargeSpell s .shield 0
      let d := s1.fDur w
      let d' : FriendlyDurs := { d with defMult := 2 * d.defMult, defAdd := 2 * d.defAdd, wardBonus := d.wardBonus + 1 }
      { s1 with fDur := Function.update s1.fDur w d' }
  | .castProtection w =>
      let s1 := chargeSpell s .protection 0
      let d := s1.fDur w
      { s1 with fDur := Function.update s1.fDur w { d with defAdd := d.defAdd + 3 } }
  | .castPersistent w =>
      let s1 := chargeSpell s .persistent 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with persistent := true } }
  | .castWeaken e =>
      let s1 := chargeSpell s .weaken (I.typeStats (I.eType e)).ward
      let d := s1.eDur e
      { s1 with eDur := Function.update s1.eDur e { d with weakenCount := d.weakenCount + 1 } }
  | .castNerf e =>
      let s1 := chargeSpell s .nerf (I.typeStats (I.eType e)).ward
      let d := s1.eDur e
      { s1 with eDur := Function.update s1.eDur e { d with nerfCount := d.nerfCount + 1 } }
  | .castRayOfEnfeeblement e =>
      let s1 := chargeSpell s .ray_of_enfeeblement (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with rayOfEnfeeblement := true } }
  | .castFreezeRay e =>
      let s1 := chargeSpell s .freeze_ray (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with freezeRay := true } }
  | .castLumbering e =>
      let s1 := chargeSpell s .lumbering (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with lumbering := true } }
  | .castShackle e =>
      let s1 := chargeSpell s .shackle (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with shackle := true } }
  | .castWingClip e =>
      let s1 := chargeSpell s .wing_clip (I.typeStats (I.eType e)).ward
      { s1 with eDur := Function.update s1.eDur e { s1.eDur e with wingClip := true } }
  -- Cat 4b
  | .castDrain =>
      let s1 := chargeSpell s .drain 0
      { s1 with oppManaDrains := s1.oppManaDrains + 1 }
  -- Cat 4c
  | .castTaunt w =>
      let s1 := chargeSpell s .taunt 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with taunt := true } }
  | .castSticky w =>
      let s1 := chargeSpell s .sticky 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with sticky := true } }
  | .castAbsorb w =>
      let s1 := chargeSpell s .absorb 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with absorb := true } }
  | .castUndying w =>
      let s1 := chargeSpell s .undying 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with undying := true } }
  | .castSoulCatcher w =>
      let s1 := chargeSpell s .soul_catcher 0
      { s1 with fDur := Function.update s1.fDur w { s1.fDur w with soulCatcher := true } }
  | .castBlockade _anchor h =>
      let s1 := chargeSpell s .blockade 0
      { s1 with blockades := insert h s1.blockades }
  -- Cat 4d
  | .castManaWell =>
      let s1 := chargeSpell s .mana_well 0
      { s1 with infMana := true }
  | .castRepeat =>
      let s1 := chargeSpell s .repeat 0
      { s1 with repeatActive := true }

/-- Multi-step operational execution `FullExec I s acts s'`. -/
inductive FullExec {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) :
    FullTurnSt U E S H T → List (FullAct U E S H T) → FullTurnSt U E S H T → Prop
  | nil (s : FullTurnSt U E S H T) : FullExec I s [] s
  | cons {s₁ s₂ : FullTurnSt U E S H T} {a : FullAct U E S H T} {acts : List (FullAct U E S H T)} :
      enabled I s₁ a →
      FullExec I (apply I s₁ a) acts s₂ →
      FullExec I s₁ (a :: acts) s₂

theorem fullExec_append {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    {I : FullTurnInst U E S H T} {s₁ s₂ s₃ : FullTurnSt U E S H T}
    {l₁ l₂ : List (FullAct U E S H T)}
    (h₁ : FullExec I s₁ l₁ s₂) (h₂ : FullExec I s₂ l₂ s₃) :
    FullExec I s₁ (l₁ ++ l₂) s₃ := by
  induction h₁ with
  | nil _ => exact h₂
  | cons hen _ ih => exact .cons hen (ih h₂)

/-- `FullReach I s₀ s` means `s` is reachable from `s₀` via a legal sequence of `FullAct`s. -/
def FullReach {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s₀ s : FullTurnSt U E S H T) : Prop :=
  ∃ acts, FullExec I s₀ acts s

/-- Legal turn completion requires settled mana debt (`mana ≥ 0`, `game.py:9870`). -/
def LegalEndTurn {U E S H T : Type} (s : FullTurnSt U E S H T) : Prop :=
  0 ≤ s.mana

/-- Well-formed board occupancy: distinct friendly hexes, distinct living enemy hexes,
and no overlap between living friendly and living enemy hexes. -/
def WellFormedPos {U E S H T : Type}
    [DecidableEq U] [DecidableEq S] [DecidableEq E] [DecidableEq H]
    (s : FullTurnSt U E S H T) : Prop :=
  (∀ w₁ ∈ s.fAlive, ∀ w₂ ∈ s.fAlive, s.fPos w₁ = s.fPos w₂ → w₁ = w₂) ∧
  (∀ e₁ e₂, s.eFate e₁ = .keep → s.eFate e₂ = .keep → s.ePos e₁ = s.ePos e₂ → e₁ = e₂) ∧
  (∀ w ∈ s.fAlive, ∀ e, s.eFate e = .keep → s.fPos w ≠ s.ePos e)

/-! ## Section 3: `EndOfTurnSummary`, `Dominates`, and Theorem 1 (`eot_type_equiv_invariant`) -/

/-- End-of-turn cleanup (`game.py:9912-9935`): collects graveyard income, heals all damage to `0`,
and clears all turn-scoped flags (`fMoved`, `fAttacked`, `fExhausted`, `fSpawnGrant`,
`fLesserGrant`, `fFarGrant`, `eCrit`, `eForceBack`, `infMana`, `repeatActive`). -/
def endTurn {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) : FullTurnSt U E S H T :=
  let gyOcc := (s.fAlive.filter (fun w => s.fPos w ∈ I.graveyards)).card
  { s with
    fMoved := ∅
    fAttacked := ∅
    fExhausted := ∅
    fSpawned := ∅
    fLastTarget := fun _ => none
    fSpawnGrant := ∅
    fLesserGrant := fun _ => 0
    fFarGrant := fun _ => 0
    fFlurryRem := fun _ => 0
    fStarRem := fun _ => 0
    lastMover := none
    eDmg := fun _ => 0
    eCrit := fun _ => 0
    eForceBack := ∅
    infMana := false
    repeatActive := false
    souls := s.souls + gyOcc * I.incomePerGraveyard }

/-- Canonical end-of-turn observable state up to indistinguishable identical-type friendly units
with identical active durations (no friendly unit IDs, no turn-scoped flags or damage). -/
@[ext]
structure EndOfTurnSummary (E H T : Type) where
  friendlyAt : H → Option (T × FriendlyDurs)
  enemyFate : E → EnemyFate
  enemyPos : E → H
  enemyDur : E → EnemyDurs
  terrains : Terrain4 → Option H
  blockades : Finset H
  oppManaDrains : ℕ
  necroWin : Bool
  hand : Multiset SpellId
  reinf : Multiset T
  souls : ℕ

/-- Extract the canonical `EndOfTurnSummary` from a turn state `s` (applying `endTurn` first). -/
noncomputable def eotSummary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) : EndOfTurnSummary E H T :=
  let st := endTurn I s
  { friendlyAt := fun h =>
      if hEx : ∃ w ∈ st.fAlive, st.fPos w = h then
        let w := Classical.choose hEx
        some (st.fType w, st.fDur w)
      else none
    enemyFate := st.eFate
    enemyPos := fun e => if st.eFate e = .keep then st.ePos e else I.eh e
    enemyDur := fun e => if st.eFate e = .keep then st.eDur e else EnemyDurs.empty
    terrains := st.terrains
    blockades := st.blockades
    oppManaDrains := st.oppManaDrains
    necroWin := st.necroWin
    hand := st.hand
    reinf := st.reinf
    souls := st.souls }

/-- End-of-turn dominance (`s₁` dominates `s₂`): identical canonical board/tactical state AND
weakly better remaining resources (`s₂.hand ⊆ s₁.hand`, `s₂.reinf ⊆ s₁.reinf`, `s₂.souls ≤ s₁.souls`). -/
def Dominates {E H T : Type} (s₁ s₂ : EndOfTurnSummary E H T) : Prop :=
  s₁.friendlyAt = s₂.friendlyAt ∧
  s₁.enemyFate = s₂.enemyFate ∧
  s₁.enemyPos = s₂.enemyPos ∧
  s₁.enemyDur = s₂.enemyDur ∧
  s₁.terrains = s₂.terrains ∧
  s₁.blockades = s₂.blockades ∧
  s₁.oppManaDrains = s₂.oppManaDrains ∧
  s₁.necroWin = s₂.necroWin ∧
  s₂.hand ≤ s₁.hand ∧
  s₂.reinf ≤ s₁.reinf ∧
  s₂.souls ≤ s₁.souls

/-- Strict end-of-turn dominance (`s₁` dominates `s₂` and `s₂` does not dominate `s₁`). -/
def StrictlyDominates {E H T : Type} (s₁ s₂ : EndOfTurnSummary E H T) : Prop :=
  Dominates s₁ s₂ ∧ ¬ Dominates s₂ s₁

theorem Dominates.refl {E H T : Type} (s : EndOfTurnSummary E H T) : Dominates s s :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, le_rfl, le_rfl, le_rfl⟩

theorem Dominates.trans {E H T : Type} {s₁ s₂ s₃ : EndOfTurnSummary E H T}
    (h₁₂ : Dominates s₁ s₂) (h₂₃ : Dominates s₂ s₃) : Dominates s₁ s₃ :=
  ⟨h₁₂.1.trans h₂₃.1, h₁₂.2.1.trans h₂₃.2.1, h₁₂.2.2.1.trans h₂₃.2.2.1,
   h₁₂.2.2.2.1.trans h₂₃.2.2.2.1, h₁₂.2.2.2.2.1.trans h₂₃.2.2.2.2.1,
   h₁₂.2.2.2.2.2.1.trans h₂₃.2.2.2.2.2.1, h₁₂.2.2.2.2.2.2.1.trans h₂₃.2.2.2.2.2.2.1,
   h₁₂.2.2.2.2.2.2.2.1.trans h₂₃.2.2.2.2.2.2.2.1,
   le_trans h₂₃.2.2.2.2.2.2.2.2.1 h₁₂.2.2.2.2.2.2.2.2.1,
   le_trans h₂₃.2.2.2.2.2.2.2.2.2.1 h₁₂.2.2.2.2.2.2.2.2.2.1,
   le_trans h₂₃.2.2.2.2.2.2.2.2.2.2 h₁₂.2.2.2.2.2.2.2.2.2.2⟩

/-- Two turn states are friendly-type-equivalent if there is a bijection `π` on `FUnit U S`
identifying their living friendly units while preserving `(pos, type, fDur)` and matching all
next-turn-observable non-friendly fields — while allowed to differ arbitrarily on unit IDs
(e.g., original vs newly spawned units of the same type), `fMoved`, `fAttacked`, `fExhausted`,
`fLastTarget`, `fSpawnGrant`, `fLesserGrant`, `fFarGrant`, `eDmg`, `eCrit`, `eForceBack`,
`eAbsorb`, `eUndying`, `infMana`, `repeatActive`, and `mana`. -/
def FriendlyTypeEquiv {U E S H T : Type} (s₁ s₂ : FullTurnSt U E S H T) : Prop :=
  (∃ π : FUnit U S ≃ FUnit U S,
    (∀ w, w ∈ s₁.fAlive ↔ π w ∈ s₂.fAlive) ∧
    (∀ w ∈ s₁.fAlive, s₂.fPos (π w) = s₁.fPos w ∧
                      s₂.fType (π w) = s₁.fType w ∧
                      s₂.fDur (π w) = s₁.fDur w)) ∧
  s₁.eFate = s₂.eFate ∧
  (∀ e, s₁.eFate e = .keep → s₁.ePos e = s₂.ePos e ∧ s₁.eDur e = s₂.eDur e) ∧
  s₁.terrains = s₂.terrains ∧
  s₁.blockades = s₂.blockades ∧
  s₁.oppManaDrains = s₂.oppManaDrains ∧
  s₁.necroWin = s₂.necroWin ∧
  s₁.hand = s₂.hand ∧
  s₁.reinf = s₂.reinf ∧
  s₁.souls = s₂.souls

/-- **Theorem 1 (`eot_type_equiv_invariant`)**:
Identical-type friendly units with identical active durations are observationally indistinguishable
after `end_turn` — even when unit IDs (including original vs spawned units), `moved`, `attacked`,
`exhausted`, non-lethal `eDmg`, `eCrit`, `eForceBack`, spawn grants, `infMana`, and `repeatActive`
differ arbitrarily. This rigorously justifies representing `Stage::PostCombatBoard` purely as
`final : H → Option T`. -/
theorem eot_type_equiv_invariant {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T}
    (_hwf₁ : WellFormedPos s₁) (hwf₂ : WellFormedPos s₂)
    (heq : FriendlyTypeEquiv s₁ s₂) :
    eotSummary I s₁ = eotSummary I s₂ := by
  obtain ⟨⟨π, hmem, hpres⟩, hfate, hekeep, hterr, hblk, hdrain, hwin, hhand, hreinf, hsouls⟩ := heq
  apply EndOfTurnSummary.ext
  · -- friendlyAt
    funext h
    dsimp only [eotSummary, endTurn]
    have hex_iff : (∃ w ∈ s₁.fAlive, s₁.fPos w = h) ↔ (∃ w ∈ s₂.fAlive, s₂.fPos w = h) := by
      constructor
      · rintro ⟨w, hw, hpos⟩
        exact ⟨π w, (hmem w).mp hw, (hpres w hw).1.trans hpos⟩
      · rintro ⟨w, hw, hpos⟩
        have hw1 : π.symm w ∈ s₁.fAlive := (hmem (π.symm w)).mpr (by simpa using hw)
        refine ⟨π.symm w, hw1, ?_⟩
        have hEq := (hpres (π.symm w) hw1).1
        rw [Equiv.apply_symm_apply] at hEq
        exact hEq.symm.trans hpos
    by_cases h1 : ∃ w ∈ s₁.fAlive, s₁.fPos w = h
    · have h2 : ∃ w ∈ s₂.fAlive, s₂.fPos w = h := hex_iff.mp h1
      simp only [h1, h2, ↓reduceDIte]
      set w₁ := Classical.choose h1
      have hw₁ : w₁ ∈ s₁.fAlive ∧ s₁.fPos w₁ = h := Classical.choose_spec h1
      set w₂ := Classical.choose h2
      have hw₂ : w₂ ∈ s₂.fAlive ∧ s₂.fPos w₂ = h := Classical.choose_spec h2
      have hπ_mem : π w₁ ∈ s₂.fAlive := (hmem w₁).mp hw₁.1
      have hπ_pos : s₂.fPos (π w₁) = h := (hpres w₁ hw₁.1).1.trans hw₁.2
      have huniq : π w₁ = w₂ := hwf₂.1 (π w₁) hπ_mem w₂ hw₂.1 (hπ_pos.trans hw₂.2.symm)
      rw [← huniq, (hpres w₁ hw₁.1).2.1, (hpres w₁ hw₁.1).2.2]
    · have h2 : ¬ ∃ w ∈ s₂.fAlive, s₂.fPos w = h := fun hc => h1 (hex_iff.mpr hc)
      simp only [h1, h2, ↓reduceDIte]
  · -- enemyFate
    exact hfate
  · -- enemyPos
    funext e
    dsimp only [eotSummary, endTurn]
    simp only [hfate]
    by_cases hk : s₂.eFate e = .keep
    · simp only [hk, ↓reduceIte]
      exact (hekeep e (hfate.symm ▸ hk)).1
    · simp only [hk, ↓reduceIte]
  · -- enemyDur
    funext e
    dsimp only [eotSummary, endTurn]
    simp only [hfate]
    by_cases hk : s₂.eFate e = .keep
    · simp only [hk, ↓reduceIte]
      exact (hekeep e (hfate.symm ▸ hk)).2
    · simp only [hk, ↓reduceIte]
  · exact hterr
  · exact hblk
  · exact hdrain
  · exact hwin
  · exact hhand
  · exact hreinf
  · -- souls (graveyard occupancy preserved by bijection `π`)
    dsimp only [eotSummary, endTurn]
    rw [hsouls]
    congr 1; congr 1
    refine Finset.card_bij (fun w _ => π w) ?_ ?_ ?_
    · intro w hw
      simp only [mem_filter] at hw ⊢
      exact ⟨(hmem w).mp hw.1, (hpres w hw.1).1.symm ▸ hw.2⟩
    · intro w₁ _ w₂ _ hEq
      exact π.injective hEq
    · intro w₂ hw₂
      simp only [mem_filter] at hw₂
      have hw1 : π.symm w₂ ∈ s₁.fAlive := (hmem (π.symm w₂)).mpr (by simpa using hw₂.1)
      refine ⟨π.symm w₂, ?_, by simp⟩
      simp only [mem_filter]
      refine ⟨hw1, ?_⟩
      have hEq := (hpres (π.symm w₂) hw1).1
      rw [Equiv.apply_symm_apply] at hEq
      exact hEq ▸ hw₂.2

/-- Corollary: All turn-scoped ephemeral fields (`fMoved`, `fAttacked`, `fExhausted`, `fLastTarget`,
`fSpawnGrant`, `fLesserGrant`, `fFarGrant`, `eDmg`, `eCrit`, `eForceBack`, `eAbsorb`, `eUndying`,
`infMana`, `repeatActive`, `mana`) are completely invisible to `eotSummary`. -/
theorem eot_ignores_turn_ephemera {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T)
    (hwf : WellFormedPos s)
    (fMoved' fAttacked' fExhausted' fSpawned' fSpawnGrant' : Finset (FUnit U S))
    (fLastTarget' : FUnit U S → Option E)
    (fLesserGrant' fFarGrant' fMoveRem' fFlurryRem' fStarRem' : FUnit U S → ℕ)
    (lastMover' : Option (FUnit U S))
    (eDmg' eCrit' : E → ℕ) (eForceBack' eAbsorb' eUndying' eSoulCatcher' eTaunt' eSticky' : Finset E)
    (mana' : ℤ) (infMana' repeatActive' : Bool) :
    eotSummary I { s with
      fMoved := fMoved', fAttacked := fAttacked', fExhausted := fExhausted', fSpawned := fSpawned',
      fLastTarget := fLastTarget', fSpawnGrant := fSpawnGrant',
      fLesserGrant := fLesserGrant', fFarGrant := fFarGrant', fMoveRem := fMoveRem',
      fFlurryRem := fFlurryRem', fStarRem := fStarRem', lastMover := lastMover',
      eDmg := eDmg', eCrit := eCrit', eForceBack := eForceBack',
      eAbsorb := eAbsorb', eUndying := eUndying',
      eSoulCatcher := eSoulCatcher', eTaunt := eTaunt', eSticky := eSticky',
      mana := mana', infMana := infMana', repeatActive := repeatActive' } =
    eotSummary I s := by
  apply eot_type_equiv_invariant I hwf hwf
  exact ⟨⟨Equiv.refl _, fun _ => Iff.rfl, fun _ _ => ⟨rfl, rfl, rfl⟩⟩,
         rfl, fun _ _ => ⟨rfl, rfl⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Section 4: `CombatSplit` Invariant & Theorem 2 (`combat_spells_preserves_combat_split`) -/

/-- `CombatSplitInvariant I C s`: every non-combat unit `v ∈ U \ C` is still alive, stationary at
`I.orig v`, unmoved, unattacked, unexhausted, unspawned (not frozen by `_freeze_spawner`), with full
initial `fMoveRem` intact and not `lastMover`, and no other living unit or newly placed terrain
occupies `I.orig v`. This guarantees null-completion safety entering `Stage::PostCombatBoard`. -/
def CombatSplitInvariant {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U) (s : FullTurnSt U E S H T) : Prop :=
  (∀ v : U, v ∉ C →
    Sum.inl v ∈ s.fAlive ∧
    s.fPos (Sum.inl v) = I.orig v ∧
    Sum.inl v ∉ s.fMoved ∧
    Sum.inl v ∉ s.fAttacked ∧
    Sum.inl v ∉ s.fExhausted ∧
    Sum.inl v ∉ s.fSpawned ∧
    s.fMoveRem (Sum.inl v) = (I.typeStats (I.uType v)).speed ∧
    s.lastMover ≠ some (Sum.inl v)) ∧
  (∀ v : U, v ∉ C → ∀ w ∈ s.fAlive, w ≠ Sum.inl v → s.fPos w ≠ I.orig v) ∧
  (∀ v : U, v ∉ C → ∀ e : E, s.eFate e = .keep → s.ePos e ≠ I.orig v) ∧
  (∀ v : U, v ∉ C → ∀ τ : Terrain4, s.terrains τ = some (I.orig v) → I.initTerrains τ = some (I.orig v))

/-- Whether operational action `a` directly touches original friendly unit `v : U` (moving,
attacking, exiling, shifting/portaling, anchoring a spawn/terrain/blockade, or buffing/granting `v`). -/
def actTouchesU {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (v : U) : Bool :=
  match a with
  | .move w _ _ => decide (w = .inl v)
  | .moveCycle M _ => decide (.inl v ∈ M)
  | .attack w _ _ | .exile w => decide (w = .inl v)
  | .spawnUnit _ _ _ anc | .castRaiseZombie anc _ _ => decide (anc = .inl v)
  | .castTerrain _ anc _ | .castTerraformFriendly _ anc _ | .castBlockade anc _ => decide (anc = .inl v)
  | .castCleave w _ | .castSunder w _ | .castIntoTheVoid w _ | .castUnholyMight w _ => decide (w = .inl v)
  | .castReposition w _ | .castRetreat w _ => decide (w = .inl v)
  | .castPortal w₁ w₂ => decide (w₁ = .inl v ∨ w₂ = .inl v)
  | .castSpawnGrant w | .castLesserSpawn w | .castFarspawn w => decide (w = .inl v)
  | .castShield w | .castProtection w | .castPersistent w => decide (w = .inl v)
  | .castTaunt w | .castSticky w | .castAbsorb w | .castUndying w | .castSoulCatcher w => decide (w = .inl v)
  | _ => false

/-- Operational actions belonging to `Stage::CombatSpells`:
non-lethal Cat 2a displacements & `impending_doom`, plus Cat 2b terrain manipulations
(`normalize`, `firestorm`, `earthquake`, `flood`, `whirlwind`, `terraform`). -/
def IsCombatSpellAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castStumble _ _ => True
  | .castDoubleStumble _ _ => True
  | .castForceBack _ _ => True
  | .castWildCardMove _ _ => True
  | .castTrap _ _ => True
  | .castImpendingDoom _ => True
  | .castNormalize _ => True
  | .castTerrain _ _ _ => True
  | .castTerraformFriendly _ _ _ => True
  | .castTerraformEnemy _ _ _ => True
  | _ => False

/-- Helper: `chargeSpell` leaves all board positions, fates, unit sets, and terrains unchanged. -/
theorem chargeSpell_board_eq {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (w : ℕ) :
    (chargeSpell s sp w).fAlive = s.fAlive ∧
    (chargeSpell s sp w).fPos = s.fPos ∧
    (chargeSpell s sp w).fType = s.fType ∧
    (chargeSpell s sp w).fMoved = s.fMoved ∧
    (chargeSpell s sp w).fAttacked = s.fAttacked ∧
    (chargeSpell s sp w).fExhausted = s.fExhausted ∧
    (chargeSpell s sp w).eFate = s.eFate ∧
    (chargeSpell s sp w).ePos = s.ePos ∧
    (chargeSpell s sp w).terrains = s.terrains ∧
    (chargeSpell s sp w).blockades = s.blockades := by
  simp [chargeSpell]

/-- Helper: `noteAction` only modifies `fMoveRem`; all other board fields are identical. -/
theorem noteAction_board_eq {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (actor : FUnit U S) :
    (noteAction s actor).fAlive = s.fAlive ∧
    (noteAction s actor).fPos = s.fPos ∧
    (noteAction s actor).fType = s.fType ∧
    (noteAction s actor).fMoved = s.fMoved ∧
    (noteAction s actor).fAttacked = s.fAttacked ∧
    (noteAction s actor).fExhausted = s.fExhausted ∧
    (noteAction s actor).fSpawned = s.fSpawned ∧
    (noteAction s actor).eFate = s.eFate ∧
    (noteAction s actor).ePos = s.ePos ∧
    (noteAction s actor).terrains = s.terrains ∧
    (noteAction s actor).blockades = s.blockades := by
  unfold noteAction
  cases s.lastMover with
  | none => simp
  | some prev => dsimp only; split_ifs <;> simp

theorem noteAction_preserves_moveRem_lastMover {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (actor w : FUnit U S) (hne : s.lastMover ≠ some w) :
    (noteAction s actor).fMoveRem w = s.fMoveRem w ∧
    (noteAction s actor).lastMover = s.lastMover := by
  unfold noteAction
  cases hlm : s.lastMover with
  | none => simp [hlm]
  | some prev =>
    have hwp : w ≠ prev := fun hEq => hne (by rw [hlm, hEq])
    dsimp only; split_ifs <;> simp [Function.update_of_ne hwp, hlm]

theorem applyDirectDmg_preserves_moveRem_spawned {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) (d : ℕ) :
    (applyDirectDmg I s e d).fSpawned = s.fSpawned ∧
    (applyDirectDmg I s e d).fMoveRem = s.fMoveRem ∧
    (applyDirectDmg I s e d).lastMover = s.lastMover := by
  have hkc : ∀ s0 : FullTurnSt U E S H T,
      (applyKillCore I s0 e).fSpawned = s0.fSpawned ∧
      (applyKillCore I s0 e).fMoveRem = s0.fMoveRem ∧
      (applyKillCore I s0 e).lastMover = s0.lastMover := by
    intro s0; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
  unfold applyDirectDmg applyKillEnemy; dsimp only; split_ifs
  · exact ⟨rfl, rfl, rfl⟩
  · exact hkc _
  · exact ⟨rfl, rfl, rfl⟩
  · exact hkc _
  · exact ⟨rfl, rfl, rfl⟩

/-- Helper: `applyDirectDmg` never alters friendly units, terrains, or enemy positions, and
never revives a dead/unsummoned enemy. -/
theorem applyDirectDmg_preserves_board {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (e : E) (d : ℕ) :
    (applyDirectDmg I s e d).fAlive = s.fAlive ∧
    (applyDirectDmg I s e d).fPos = s.fPos ∧
    (applyDirectDmg I s e d).fMoved = s.fMoved ∧
    (applyDirectDmg I s e d).fAttacked = s.fAttacked ∧
    (applyDirectDmg I s e d).fExhausted = s.fExhausted ∧
    (applyDirectDmg I s e d).ePos = s.ePos ∧
    (applyDirectDmg I s e d).terrains = s.terrains ∧
    (∀ e', (applyDirectDmg I s e d).eFate e' = .keep → s.eFate e' = .keep) := by
  have hcore : ∀ s0 : FullTurnSt U E S H T,
      (applyKillCore I s0 e).fAlive = s0.fAlive ∧
      (applyKillCore I s0 e).fPos = s0.fPos ∧
      (applyKillCore I s0 e).fMoved = s0.fMoved ∧
      (applyKillCore I s0 e).fAttacked = s0.fAttacked ∧
      (applyKillCore I s0 e).fExhausted = s0.fExhausted ∧
      (applyKillCore I s0 e).ePos = s0.ePos ∧
      (applyKillCore I s0 e).terrains = s0.terrains ∧
      (∀ e', (applyKillCore I s0 e).eFate e' = .keep → s0.eFate e' = .keep) := by
    intro s0
    unfold applyKillCore
    split_ifs
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ hk => hk⟩
    · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun e' hk => ?_⟩
      by_cases hEq : e' = e
      · subst hEq; simp at hk
      · simpa [Function.update_of_ne hEq] using hk
  unfold applyDirectDmg applyKillEnemy
  dsimp only
  split_ifs
  · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun e' hk => ?_⟩
    by_cases hEq : e' = e
    · subst hEq; simp at hk
    · simpa [Function.update_of_ne hEq] using hk
  · exact hcore _
  · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun e' hk => ?_⟩
    by_cases hEq : e' = e
    · subst hEq; simp at hk
    · simpa [Function.update_of_ne hEq] using hk
  · exact hcore _
  · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ hk => hk⟩

/-- Single-step preservation of `CombatSplitInvariant` under any enabled `Stage::CombatSpells` action.
Crucially relies on the exact `game.py` unoccupied-hex preconditions (`¬ isOccupied s h` for Cat 2a
displacement and `isEmptyPlain I s h` for Cat 2b terrain placement). -/
theorem combat_spells_step_preserves_combat_split {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U) {s : FullTurnSt U E S H T}
    {a : FullAct U E S H T}
    (hinv : CombatSplitInvariant I C s)
    (hcs : IsCombatSpellAct a)
    (hen : enabled I s a) :
    CombatSplitInvariant I C (apply I s a) := by
  obtain ⟨hnc, hnoF, hnoE, hnoT⟩ := hinv
  have hne_orig_of_unocc : ∀ {h : H}, ¬ isOccupied s h → ∀ v, v ∉ C → h ≠ I.orig v := by
    intro h hunocc v hv heq
    subst heq
    exact hunocc (Or.inl ⟨Sum.inl v, (hnc v hv).1, (hnc v hv).2.1⟩)
  cases a with
  | castStumble e h =>
    obtain ⟨_, _, _, _, hunocc, _, _⟩ := hen
    refine ⟨hnc, hnoF, ?_, hnoT⟩
    intro v hv e' hk
    simp only [apply, chargeSpell] at hk ⊢
    by_cases hEq : e' = e
    · subst hEq; simp only [Function.update_self]; exact hne_orig_of_unocc hunocc v hv
    · simp only [Function.update_of_ne hEq]; exact hnoE v hv e' hk
  | castDoubleStumble e h =>
    obtain ⟨_, _, _, _, hunocc, _, _⟩ := hen
    refine ⟨hnc, hnoF, ?_, hnoT⟩
    intro v hv e' hk
    simp only [apply, chargeSpell] at hk ⊢
    by_cases hEq : e' = e
    · subst hEq; simp only [Function.update_self]; exact hne_orig_of_unocc hunocc v hv
    · simp only [Function.update_of_ne hEq]; exact hnoE v hv e' hk
  | castForceBack e h =>
    obtain ⟨_, _, _, _, hunocc, _, _⟩ := hen
    refine ⟨hnc, hnoF, ?_, hnoT⟩
    intro v hv e' hk
    simp only [apply, chargeSpell] at hk ⊢
    by_cases hEq : e' = e
    · subst hEq; simp only [Function.update_self]; exact hne_orig_of_unocc hunocc v hv
    · simp only [Function.update_of_ne hEq]; exact hnoE v hv e' hk
  | castWildCardMove e h =>
    obtain ⟨_, _, _, _, hunocc, _, _⟩ := hen
    refine ⟨hnc, hnoF, ?_, hnoT⟩
    intro v hv e' hk
    simp only [apply, chargeSpell] at hk ⊢
    by_cases hEq : e' = e
    · subst hEq; simp only [Function.update_self]; exact hne_orig_of_unocc hunocc v hv
    · simp only [Function.update_of_ne hEq]; exact hnoE v hv e' hk
  | castTrap e h =>
    obtain ⟨_, _, _, hnonlethal, _⟩ := hen
    simp only [apply]
    set s1 := chargeSpell s .trap (I.typeStats (I.eType e)).ward
    have hch := chargeSpell_board_eq s .trap (I.typeStats (I.eType e)).ward
    have hdm := applyDirectDmg_preserves_board I s1 e 1
    have hA : (applyDirectDmg I s1 e 1).fAlive = s.fAlive := hdm.1.trans hch.1
    have hP : (applyDirectDmg I s1 e 1).fPos = s.fPos := hdm.2.1.trans hch.2.1
    have hM : (applyDirectDmg I s1 e 1).fMoved = s.fMoved := hdm.2.2.1.trans hch.2.2.2.1
    have hAt : (applyDirectDmg I s1 e 1).fAttacked = s.fAttacked := hdm.2.2.2.1.trans hch.2.2.2.2.1
    have hEx : (applyDirectDmg I s1 e 1).fExhausted = s.fExhausted := hdm.2.2.2.2.1.trans hch.2.2.2.2.2.1
    have hEP : (applyDirectDmg I s1 e 1).ePos = s.ePos := hdm.2.2.2.2.2.1.trans hch.2.2.2.2.2.2.2.1
    have hTr : (applyDirectDmg I s1 e 1).terrains = s.terrains := hdm.2.2.2.2.2.2.1.trans hch.2.2.2.2.2.2.2.2.1
    have hdm2 := applyDirectDmg_preserves_moveRem_spawned I s1 e 1
    have hSp : (applyDirectDmg I s1 e 1).fSpawned = s.fSpawned := hdm2.1
    have hMR : (applyDirectDmg I s1 e 1).fMoveRem = s.fMoveRem := hdm2.2.1
    have hLM : (applyDirectDmg I s1 e 1).lastMover = s.lastMover := hdm2.2.2
    have hKeep : ∀ e', (applyDirectDmg I s1 e 1).eFate e' = .keep → s.eFate e' = .keep :=
      fun e' hk => hch.2.2.2.2.2.2.1 ▸ hdm.2.2.2.2.2.2.2 e' hk
    by_cases hlt : s1.eDmg e + 1 < I.eHp e
    · simp only [hlt, ↓reduceIte]
      have hlt0 : s.eDmg e + 1 < I.eHp e := by simpa [s1, chargeSpell] using hlt
      have hunocc : ¬ isOccupied s h := (hnonlethal hlt0).2.1
      refine ⟨by simpa [hA, hP, hM, hAt, hEx, hSp, hMR, hLM] using hnc,
              by simpa [hA, hP] using hnoF,
              ?_,
              by simpa [hTr] using hnoT⟩
      intro v hv e' hk
      by_cases hEq : e' = e
      · subst hEq; simp only [Function.update_self]; exact hne_orig_of_unocc hunocc v hv
      · simp only [Function.update_of_ne hEq]
        rw [hEP]
        exact hnoE v hv e' (hKeep e' hk)
    · simp only [hlt, ↓reduceIte]
      refine ⟨by simpa [hA, hP, hM, hAt, hEx, hSp, hMR, hLM] using hnc,
              by simpa [hA, hP] using hnoF,
              ?_,
              by simpa [hTr] using hnoT⟩
      intro v hv e' hk
      rw [hEP]
      exact hnoE v hv e' (hKeep e' hk)
  | castImpendingDoom e =>
    exact ⟨hnc, hnoF, hnoE, hnoT⟩
  | castNormalize τ =>
    refine ⟨hnc, hnoF, hnoE, ?_⟩
    intro v hv τ' hτ'
    simp only [apply, chargeSpell] at hτ'
    by_cases hEq : τ' = τ
    · subst hEq; simp at hτ'
    · rw [Function.update_of_ne hEq] at hτ'; exact hnoT v hv τ' hτ'
  | castTerrain τ anchor h =>
    obtain ⟨_, _, _, hemp, _⟩ := hen
    have hna := noteAction_board_eq (chargeSpell s τ.spellId 0) anchor
    have hch := chargeSpell_board_eq s τ.spellId 0
    refine ⟨fun v hv => ?_,
            by simpa [apply, hna.1, hna.2.1, hch.1, hch.2.1] using hnoF,
            by simpa [apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hnoE, ?_⟩
    · have hv0 := hnc v hv
      have hmr := noteAction_preserves_moveRem_lastMover (chargeSpell s τ.spellId 0) anchor (.inl v) hv0.2.2.2.2.2.2.2
      simp only [apply, hna.1, hna.2.1, hna.2.2.2.1, hna.2.2.2.2.1, hna.2.2.2.2.2.1, hna.2.2.2.2.2.2.1, hmr.1, hmr.2]
      exact hv0
    · intro v hv τ' hτ'
      simp only [apply] at hτ'
      by_cases hEq : τ' = τ
      · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ'
        exact absurd hτ' (hne_orig_of_unocc hemp.1 v hv)
      · rw [Function.update_of_ne hEq, hna.2.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.2.1] at hτ'
        exact hnoT v hv τ' hτ'
  | castTerraformFriendly τ anchor h =>
    obtain ⟨_, _, _, hemp, _⟩ := hen
    have hna := noteAction_board_eq (chargeSpell s .terraform 0) anchor
    have hch := chargeSpell_board_eq s .terraform 0
    refine ⟨fun v hv => ?_,
            by simpa [apply, hna.1, hna.2.1, hch.1, hch.2.1] using hnoF,
            by simpa [apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hnoE, ?_⟩
    · have hv0 := hnc v hv
      have hmr := noteAction_preserves_moveRem_lastMover (chargeSpell s .terraform 0) anchor (.inl v) hv0.2.2.2.2.2.2.2
      simp only [apply, hna.1, hna.2.1, hna.2.2.2.1, hna.2.2.2.2.1, hna.2.2.2.2.2.1, hna.2.2.2.2.2.2.1, hmr.1, hmr.2]
      exact hv0
    · intro v hv τ' hτ'
      simp only [apply] at hτ'
      by_cases hEq : τ' = τ
      · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ'
        exact absurd hτ' (hne_orig_of_unocc hemp.1 v hv)
      · rw [Function.update_of_ne hEq, hna.2.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.2.1] at hτ'
        exact hnoT v hv τ' hτ'
  | castTerraformEnemy τ anchor h =>
    obtain ⟨_, _, hemp, _⟩ := hen
    refine ⟨hnc, hnoF, hnoE, ?_⟩
    intro v hv τ' hτ'
    simp only [apply, chargeSpell] at hτ'
    by_cases hEq : τ' = τ
    · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ'
      exact absurd hτ' (hne_orig_of_unocc hemp.1 v hv)
    · rw [Function.update_of_ne hEq] at hτ'; exact hnoT v hv τ' hτ'
  | _ => simp [IsCombatSpellAct] at hcs

/-- **Theorem 2 (`combat_spells_preserves_combat_split`)**:
Any legal sequence of `Stage::CombatSpells` actions (non-lethal Cat 2a displacements &
`impending_doom`, plus Cat 2b `normalize`/terrain placements) preserves `CombatSplitInvariant I C`:
neither a displaced enemy `h'` nor a placed terrain `h_new` can EVER land on `I.orig v` of any
non-combat unit `v ∈ U \ C`, preserving null-completion safety for `Stage::PostCombatBoard`. -/
theorem combat_spells_preserves_combat_split {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hinv : CombatSplitInvariant I C s₁)
    (hcs : ∀ a ∈ acts, IsCombatSpellAct a)
    (hexec : FullExec I s₁ acts s₂) :
    CombatSplitInvariant I C s₂ := by
  induction hexec with
  | nil _ => exact hinv
  | cons hen _ ih =>
    exact ih (combat_spells_step_preserves_combat_split I C hinv (hcs _ List.mem_cons_self) hen)
      (fun a ha => hcs a (List.mem_cons_of_mem _ ha))

/-- `Stage::CombatSpells` also preserves `WellFormedPos` across arbitrary sequences. -/
theorem combat_spells_preserves_wellFormedPos {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hwf : WellFormedPos s₁)
    (hcs : ∀ a ∈ acts, IsCombatSpellAct a)
    (hexec : FullExec I s₁ acts s₂) :
    WellFormedPos s₂ := by
  induction hexec with
  | nil _ => exact hwf
  | @cons s _ a _ hen _ ih =>
    apply ih _ (fun a' ha' => hcs a' (List.mem_cons_of_mem _ ha'))
    have ha := hcs a List.mem_cons_self
    obtain ⟨hff, hee, hfe⟩ := hwf
    have hmoveE : ∀ (e : E) (h : H) (s' : FullTurnSt U E S H T),
        s'.fAlive = s.fAlive → s'.fPos = s.fPos → s'.eFate = s.eFate →
        s'.ePos = Function.update s.ePos e h → ¬ isOccupied s h → WellFormedPos s' := by
      intro e h s' hA hP hF hEP hunocc
      refine ⟨by simpa [hA, hP] using hff, ?_, ?_⟩
      · intro e₁ e₂ hk₁ hk₂ hpos
        rw [hF] at hk₁ hk₂; rw [hEP] at hpos
        by_cases h1 : e₁ = e <;> by_cases h2 : e₂ = e
        · exact h1.trans h2.symm
        · subst h1; simp only [Function.update_self, Function.update_of_ne h2] at hpos
          exact absurd (Or.inr ⟨e₂, hk₂, hpos.symm⟩) hunocc
        · subst h2; simp only [Function.update_self, Function.update_of_ne h1] at hpos
          exact absurd (Or.inr ⟨e₁, hk₁, hpos⟩) hunocc
        · simp only [Function.update_of_ne h1, Function.update_of_ne h2] at hpos
          exact hee e₁ e₂ hk₁ hk₂ hpos
      · intro w hw e' hk hpos
        rw [hA] at hw; rw [hP, hEP] at hpos; rw [hF] at hk
        by_cases h1 : e' = e
        · subst h1; simp only [Function.update_self] at hpos
          exact hunocc (Or.inl ⟨w, hw, hpos⟩)
        · simp only [Function.update_of_ne h1] at hpos
          exact hfe w hw e' hk hpos
    cases a with
    | castStumble e h =>
      exact hmoveE e h _ rfl rfl rfl rfl hen.2.2.2.2.1
    | castDoubleStumble e h =>
      exact hmoveE e h _ rfl rfl rfl rfl hen.2.2.2.2.1
    | castForceBack e h =>
      exact hmoveE e h _ rfl rfl rfl rfl hen.2.2.2.2.1
    | castWildCardMove e h =>
      exact hmoveE e h _ rfl rfl rfl rfl hen.2.2.2.2.1
    | castTrap e h =>
      simp only [apply]
      set s1 := chargeSpell s .trap (I.typeStats (I.eType e)).ward
      have hch := chargeSpell_board_eq s .trap (I.typeStats (I.eType e)).ward
      have hdm := applyDirectDmg_preserves_board I s1 e 1
      have hA : (applyDirectDmg I s1 e 1).fAlive = s.fAlive := hdm.1.trans hch.1
      have hP : (applyDirectDmg I s1 e 1).fPos = s.fPos := hdm.2.1.trans hch.2.1
      have hEP : (applyDirectDmg I s1 e 1).ePos = s.ePos := hdm.2.2.2.2.2.1.trans hch.2.2.2.2.2.2.2.1
      have hKeep : ∀ e', (applyDirectDmg I s1 e 1).eFate e' = .keep → s.eFate e' = .keep :=
        fun e' hk => hch.2.2.2.2.2.2.1 ▸ hdm.2.2.2.2.2.2.2 e' hk
      by_cases hlt : s1.eDmg e + 1 < I.eHp e
      · simp only [hlt, ↓reduceIte]
        have hlt0 : s.eDmg e + 1 < I.eHp e := by simpa [s1, chargeSpell] using hlt
        have hunocc : ¬ isOccupied s h := (hen.2.2.2.1 hlt0).2.1
        refine ⟨by simpa [hA, hP] using hff, ?_, ?_⟩
        · intro e₁ e₂ hk₁ hk₂ hpos
          have hk₁' : s.eFate e₁ = .keep := hKeep e₁ hk₁
          have hk₂' : s.eFate e₂ = .keep := hKeep e₂ hk₂
          by_cases h1 : e₁ = e <;> by_cases h2 : e₂ = e
          · exact h1.trans h2.symm
          · subst h1; simp only [Function.update_self, Function.update_of_ne h2] at hpos
            rw [hEP] at hpos
            exact absurd (Or.inr ⟨e₂, hk₂', hpos.symm⟩) hunocc
          · subst h2; simp only [Function.update_self, Function.update_of_ne h1] at hpos
            rw [hEP] at hpos
            exact absurd (Or.inr ⟨e₁, hk₁', hpos⟩) hunocc
          · simp only [Function.update_of_ne h1, Function.update_of_ne h2] at hpos
            rw [hEP] at hpos
            exact hee e₁ e₂ hk₁' hk₂' hpos
        · intro w hw e' hk hpos
          rw [hA] at hw; rw [hP] at hpos
          have hk' : s.eFate e' = .keep := hKeep e' hk
          by_cases h1 : e' = e
          · subst h1; simp only [Function.update_self] at hpos
            exact hunocc (Or.inl ⟨w, hw, hpos⟩)
          · simp only [Function.update_of_ne h1] at hpos
            rw [hEP] at hpos
            exact hfe w hw e' hk' hpos
      · simp only [hlt, ↓reduceIte]
        refine ⟨by simpa [hA, hP] using hff, ?_, ?_⟩
        · intro e₁ e₂ hk₁ hk₂ hpos
          rw [hEP] at hpos
          exact hee e₁ e₂ (hKeep e₁ hk₁) (hKeep e₂ hk₂) hpos
        · intro w hw e' hk
          rw [hA] at hw; rw [hP, hEP]
          exact hfe w hw e' (hKeep e' hk)
    | castImpendingDoom _ | castNormalize _ | castTerraformEnemy _ _ _ => exact ⟨hff, hee, hfe⟩
    | castTerrain τ anchor _ =>
      have hna := noteAction_board_eq (chargeSpell s τ.spellId 0) anchor
      have hch := chargeSpell_board_eq s τ.spellId 0
      exact ⟨by simpa [apply, hna.1, hna.2.1, hch.1, hch.2.1] using hff,
             by simpa [apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hee,
             by simpa [apply, hna.1, hna.2.1, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.1, hch.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hfe⟩
    | castTerraformFriendly _ anchor _ =>
      have hna := noteAction_board_eq (chargeSpell s .terraform 0) anchor
      have hch := chargeSpell_board_eq s .terraform 0
      exact ⟨by simpa [apply, hna.1, hna.2.1, hch.1, hch.2.1] using hff,
             by simpa [apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hee,
             by simpa [apply, hna.1, hna.2.1, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1, hch.1, hch.2.1, hch.2.2.2.2.2.2.1, hch.2.2.2.2.2.2.2.1] using hfe⟩
    | _ => simp [IsCombatSpellAct] at ha

/-- Full Stage 3 (`CombatSpells`) action class: `IsCombatSpellAct` + Hook (f2) pre-displacement
`wing_clip` (which leaves `fAlive`/`fPos`/`eFate`/`ePos`/`terrains` unchanged, hence preserves
`CombatSplitInvariant` and `WellFormedPos` identically!). -/
def IsStage3CombatSpellAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castWingClip _ => True
  | a => IsCombatSpellAct a

theorem stage3_preserves_combat_split {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hinv : CombatSplitInvariant I C s₁)
    (hcs : ∀ a ∈ acts, IsStage3CombatSpellAct a)
    (hexec : FullExec I s₁ acts s₂) :
    CombatSplitInvariant I C s₂ := by
  induction hexec with
  | nil _ => exact hinv
  | @cons s _ a _ hen _ ih =>
    apply ih _ (fun x hx => hcs x (List.mem_cons_of_mem _ hx))
    have ha := hcs a List.mem_cons_self
    cases a with
    | castWingClip _ => exact hinv
    | _ => exact combat_spells_step_preserves_combat_split I C hinv ha hen

/-- Initial state `initSt I` satisfies the strengthened `CombatSplitInvariant I C` for EVERY `C`. -/
theorem initSt_combat_split {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U) :
    CombatSplitInvariant I C (initSt I) := by
  refine ⟨fun v _ => ⟨by simp [initSt], rfl, by simp [initSt], by simp [initSt], by simp [initSt],
                      by simp [initSt], rfl, by simp [initSt]⟩,
          fun v _ w hw hne => ?_,
          fun v _ e _ => (I.orig_ne_eh v e).symm,
          fun _ _ _ h => h⟩
  simp only [initSt, Finset.mem_image, Finset.mem_univ, true_and] at hw
  obtain ⟨u, rfl⟩ := hw
  exact fun hEq => hne (congrArg Sum.inl (I.orig_inj hEq))

/-- Any `FullExec` whose actions never touch `v ∉ C` (`actTouchesU a v = false`) preserves the
strengthened `CombatSplitInvariant I C` (including `Sum.inl v ∉ fSpawned`, full `fMoveRem`, and
`lastMover ≠ some (.inl v)`!). -/
theorem fullExec_preserves_combat_split {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (C : Finset U)
    {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hinv : CombatSplitInvariant I C s₁)
    (hnt : ∀ a ∈ acts, ∀ v, v ∉ C → actTouchesU a v = false)
    (hex : FullExec I s₁ acts s₂) :
    CombatSplitInvariant I C s₂ := by
  have hstep : ∀ {s : FullTurnSt U E S H T} {a : FullAct U E S H T},
      CombatSplitInvariant I C s → (∀ v, v ∉ C → actTouchesU a v = false) → enabled I s a →
      CombatSplitInvariant I C (apply I s a) := by
    intro s a ⟨hnc, hnoF, hnoE, hnoT⟩ hntA hen
    have hne_orig : ∀ {h : H}, ¬ isOccupied s h → ∀ v, v ∉ C → h ≠ I.orig v := by
      intro h hun v hv hEq; subst hEq; exact hun (Or.inl ⟨.inl v, (hnc v hv).1, (hnc v hv).2.1⟩)
    have hna_cs : ∀ {sa : FullTurnSt U E S H T} (anc : FUnit U S),
        CombatSplitInvariant I C sa → CombatSplitInvariant I C (noteAction sa anc) := by
      intro sa anc ⟨c1, c2, c3, c4⟩
      have hb := noteAction_board_eq sa anc
      refine ⟨fun v hv => ?_,
              by simpa [hb.1, hb.2.1] using c2,
              by simpa [hb.2.2.2.2.2.2.2.1, hb.2.2.2.2.2.2.2.2.1] using c3,
              by simpa [hb.2.2.2.2.2.2.2.2.2.1] using c4⟩
      have hv0 := c1 v hv
      have hmr := noteAction_preserves_moveRem_lastMover sa anc (.inl v) hv0.2.2.2.2.2.2.2
      simp only [hb.1, hb.2.1, hb.2.2.2.1, hb.2.2.2.2.1, hb.2.2.2.2.2.1, hb.2.2.2.2.2.2.1, hmr.1, hmr.2]
      exact hv0
    have hdm_cs : ∀ {sa : FullTurnSt U E S H T} (e : E) (d : ℕ),
        CombatSplitInvariant I C sa → CombatSplitInvariant I C (applyDirectDmg I sa e d) := by
      intro sa e d ⟨c1, c2, c3, c4⟩
      have hb := applyDirectDmg_preserves_board I sa e d
      have hb2 := applyDirectDmg_preserves_moveRem_spawned I sa e d
      exact ⟨by simpa [hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.1, hb.2.2.2.2.1, hb2.1, hb2.2.1, hb2.2.2] using c1,
             by simpa [hb.1, hb.2.1] using c2,
             fun v hv e' hk => hb.2.2.2.2.2.1 ▸ c3 v hv e' (hb.2.2.2.2.2.2.2 e' hk),
             by simpa [hb.2.2.2.2.2.2.1] using c4⟩
    have hke_cs : ∀ {sa : FullTurnSt U E S H T} (e : E),
        CombatSplitInvariant I C sa → CombatSplitInvariant I C (applyKillEnemy I sa e) := by
      intro sa e h0
      have hkc : ∀ s0 : FullTurnSt U E S H T, CombatSplitInvariant I C s0 → CombatSplitInvariant I C (applyKillCore I s0 e) := by
        intro s0 ⟨c1, c2, c3, c4⟩; unfold applyKillCore; split_ifs
        · exact ⟨c1, c2, c3, c4⟩
        · refine ⟨c1, c2, fun v hv e' hk => ?_, c4⟩
          by_cases hEq : e' = e
          · subst hEq; simp at hk
          · simp only [Function.update_of_ne hEq] at hk; exact c3 v hv e' hk
      unfold applyKillEnemy; dsimp only; split_ifs
      · obtain ⟨c1, c2, c3, c4⟩ := h0; refine ⟨c1, c2, fun v hv e' hk => ?_, c4⟩
        by_cases hEq : e' = e
        · subst hEq; simp at hk
        · simp only [Function.update_of_ne hEq] at hk; exact c3 v hv e' hk
      · exact hkc _ h0
      · obtain ⟨c1, c2, c3, c4⟩ := h0; refine ⟨c1, c2, fun v hv e' hk => ?_, c4⟩
        by_cases hEq : e' = e
        · subst hEq; simp at hk
        · simp only [Function.update_of_ne hEq] at hk; exact c3 v hv e' hk
      · exact hkc _ h0
    have hun_cs : ∀ {sa : FullTurnSt U E S H T} (e : E) (p : ℕ),
        CombatSplitInvariant I C sa → CombatSplitInvariant I C (applyUnsummonEnemy I sa e p) := by
      intro sa e p h0; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm_cs e _ h0
      · exact h0
      · exact hke_cs e h0
      · obtain ⟨c1, c2, c3, c4⟩ := h0; refine ⟨c1, c2, fun v hv e' hk => ?_, c4⟩
        by_cases hEq : e' = e
        · subst hEq; simp at hk
        · simp only [Function.update_of_ne hEq] at hk; exact c3 v hv e' hk
    have hcs_cs : ∀ {sa : FullTurnSt U E S H T} (w : FUnit U S) (e : E) (d : ℕ) (isSt : Bool),
        (∀ v, v ∉ C → w ≠ .inl v) → CombatSplitInvariant I C sa →
        CombatSplitInvariant I C (applyCombatStrike I sa w e d isSt) := by
      intro sa w e d isSt hnw h0
      have h1 := hna_cs w h0
      obtain ⟨c1, c2, c3, c4⟩ := h1
      have h2 : CombatSplitInvariant I C { noteAction sa w with
          fAttacked := insert w (noteAction sa w).fAttacked
          fLastTarget := Function.update (noteAction sa w).fLastTarget w (some e)
          eCrit := if decide (0 < (noteAction sa w).eCrit e) then Function.update (noteAction sa w).eCrit e ((noteAction sa w).eCrit e - 1) else (noteAction sa w).eCrit } := by
        refine ⟨fun v hv => ?_, c2, c3, c4⟩
        have hv0 := c1 v hv
        simp only [noteAction_fAttacked] at hv0
        exact ⟨hv0.1, hv0.2.1, hv0.2.2.1, by simp [Finset.mem_insert, Ne.symm (hnw v hv), hv0.2.2.2.1],
               hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2⟩
      unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction sa w).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨h2.1, h2.2.1, h2.2.2.1, h2.2.2.2⟩
      · simp only [hA, ↓reduceIte]
        by_cases hst : isSt = true
        · simp only [hst, ↓reduceIte]; exact hun_cs e _ h2
        · simp only [hst]; exact hdm_cs e _ h2
    cases a with
    | move w h _ =>
      have hnw : ∀ v, v ∉ C → w ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      have hna := hna_cs w ⟨hnc, hnoF, hnoE, hnoT⟩
      obtain ⟨c1, c2, c3, c4⟩ := hna
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, c3, c4⟩
      · have hv0 := c1 v hv
        simp only [noteAction_fPos, noteAction_fMoved] at hv0
        exact ⟨hv0.1, by simp [apply, Function.update_of_ne (Ne.symm (hnw v hv)), hv0.2.1],
               by simp [apply, Finset.mem_insert, Ne.symm (hnw v hv), hv0.2.2.1],
               hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1,
               by simp [apply, Function.update_of_ne (Ne.symm (hnw v hv)), hv0.2.2.2.2.2.2.1],
               by simp [apply, hnw v hv]⟩
      · simp only [apply] at hw' ⊢
        by_cases hEq : w' = w
        · subst hEq; simp only [Function.update_self]; exact hne_orig hen.2.2.2.2.2.2.2 v hv
        · simp only [Function.update_of_ne hEq]; exact c2 v hv w' hw' hne'
    | moveCycle M dest =>
      have hnm : ∀ v, v ∉ C → Sum.inl v ∉ M := fun v hv hm => by have := hntA v hv; simp [actTouchesU, hm] at this
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, hnoE, hnoT⟩
      · have hv0 := hnc v hv
        exact ⟨hv0.1, by simp [apply, hnm v hv, hv0.2.1],
               by simp [apply, Finset.mem_union, hnm v hv, hv0.2.2.1],
               hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1,
               by simp [apply, hnm v hv, hv0.2.2.2.2.2.2.2, hv0.2.2.2.2.2.2.1],
               by simp [apply]⟩
      · simp only [apply]
        by_cases hm : w' ∈ M
        · simp only [hm, ↓reduceIte]
          obtain ⟨u', hu'M, hdest⟩ := hen.2.2.2.1 w' hm
          rw [hdest]
          have hne_u' : u' ≠ .inl v := fun hEq => hnm v hv (hEq ▸ hu'M)
          exact hnoF v hv u' (hen.2.2.1 u' hu'M).1 hne_u'
        · simp only [hm, ↓reduceIte]; exact hnoF v hv w' hw' hne'
    | attack w e fa =>
      have hnw : ∀ v, v ∉ C → w ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      simp only [apply]; split_ifs
      · exact hcs_cs w e 1 true hnw ⟨hnc, hnoF, hnoE, hnoT⟩
      · exact hcs_cs w e fa false hnw ⟨hnc, hnoF, hnoE, hnoT⟩
      · exact hcs_cs w e _ false hnw ⟨hnc, hnoF, hnoE, hnoT⟩
    | exile w =>
      have hnw : ∀ v, v ∉ C → w ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, hnoE, hnoT⟩
      · have hv0 := hnc v hv
        exact ⟨Finset.mem_erase.mpr ⟨Ne.symm (hnw v hv), hv0.1⟩, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1,
               hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2⟩
      · exact hnoF v hv w' (Finset.mem_of_mem_erase hw') hne'
    | spawnUnit slot _ h anc =>
      have hna_ne : ∀ v, v ∉ C → anc ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      have hna := hna_cs anc ⟨hnc, hnoF, hnoE, hnoT⟩
      obtain ⟨c1, c2, c3, c4⟩ := hna
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, c3, c4⟩
      · have hv0 := c1 v hv
        simp only [noteAction_fPos, noteAction_fExhausted, noteAction_fSpawned] at hv0
        exact ⟨Finset.mem_insert_of_mem hv0.1, by simp [apply, Function.update_of_ne, hv0.2.1],
               hv0.2.2.1, hv0.2.2.2.1, by simp [apply, Finset.mem_insert, hv0.2.2.2.2.1],
               by simp [apply, Finset.mem_insert, Ne.symm (hna_ne v hv), hv0.2.2.2.2.2.1],
               by simp [apply, Function.update_of_ne, hv0.2.2.2.2.2.2.1], hv0.2.2.2.2.2.2.2⟩
      · simp only [apply, Finset.mem_insert] at hw' ⊢
        rcases hw' with rfl | hw0
        · simp only [Function.update_self]; exact hne_orig hen.2.2.1 v hv
        · by_cases hEq : w' = Sum.inr slot
          · subst hEq; simp only [Function.update_self]; exact hne_orig hen.2.2.1 v hv
          · simp only [Function.update_of_ne hEq]; exact c2 v hv w' hw0 hne'
    | castRaiseZombie anc slot h =>
      have hna_ne : ∀ v, v ∉ C → anc ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      have hna := hna_cs anc (show CombatSplitInvariant I C (chargeSpell s .raise_zombie 0) from ⟨hnc, hnoF, hnoE, hnoT⟩)
      obtain ⟨c1, c2, c3, c4⟩ := hna
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, c3, c4⟩
      · have hv0 := c1 v hv
        simp only [noteAction_fPos, noteAction_fExhausted, noteAction_fSpawned] at hv0
        exact ⟨Finset.mem_insert_of_mem hv0.1, by simp [apply, Function.update_of_ne, hv0.2.1],
               hv0.2.2.1, hv0.2.2.2.1, by simp [apply, Finset.mem_insert, hv0.2.2.2.2.1],
               by simp [apply, Finset.mem_insert, Ne.symm (hna_ne v hv), hv0.2.2.2.2.2.1],
               by simp [apply, Function.update_of_ne, hv0.2.2.2.2.2.2.1], hv0.2.2.2.2.2.2.2⟩
      · simp only [apply, Finset.mem_insert] at hw' ⊢
        rcases hw' with rfl | hw0
        · simp only [Function.update_self]; exact hne_orig hen.2.2.2.2.2.1 v hv
        · by_cases hEq : w' = Sum.inr slot
          · subst hEq; simp only [Function.update_self]; exact hne_orig hen.2.2.2.2.2.1 v hv
          · simp only [Function.update_of_ne hEq]; exact c2 v hv w' hw0 hne'
    | castFester e => exact hdm_cs e 1 ⟨hnc, hnoF, hnoE, hnoT⟩
    | castDismember e => exact hdm_cs e 3 ⟨hnc, hnoF, hnoE, hnoT⟩
    | castUnsummon e => exact hun_cs e 1 ⟨hnc, hnoF, hnoE, hnoT⟩
    | castWildCardDmg e => exact hdm_cs e 1 ⟨hnc, hnoF, hnoE, hnoT⟩
    | castWildCardUnsummon e => exact hun_cs e 1 ⟨hnc, hnoF, hnoE, hnoT⟩
    | castCleave w e =>
      exact hcs_cs w e 1 false (fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this) ⟨hnc, hnoF, hnoE, hnoT⟩
    | castSunder w e =>
      exact hcs_cs w e 2 false (fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this) ⟨hnc, hnoF, hnoE, hnoT⟩
    | castIntoTheVoid w e =>
      exact hcs_cs w e 1 true (fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this) ⟨hnc, hnoF, hnoE, hnoT⟩
    | castUnholyMight w e =>
      exact hcs_cs w e 1 true (fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this) ⟨hnc, hnoF, hnoE, hnoT⟩
    | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _
    | castTrap _ _ | castImpendingDoom _ | castNormalize _
    | castTerrain _ _ _ | castTerraformFriendly _ _ _ | castTerraformEnemy _ _ _ =>
      exact combat_spells_step_preserves_combat_split I C ⟨hnc, hnoF, hnoE, hnoT⟩ trivial hen
    | castReposition w h =>
      have hnw : ∀ v, v ∉ C → w ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, hnoE, hnoT⟩
      · have hv0 := hnc v hv
        exact ⟨hv0.1, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm (hnw v hv)), hv0.2.1],
               hv0.2.2.1, hv0.2.2.2.1, by simp [apply, chargeSpell, Finset.mem_insert, Ne.symm (hnw v hv), hv0.2.2.2.2.1],
               hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2⟩
      · simp only [apply, chargeSpell] at hw' ⊢
        by_cases hEq : w' = w
        · subst hEq; simp only [Function.update_self]; exact hne_orig hen.2.2.2.1 v hv
        · simp only [Function.update_of_ne hEq]; exact hnoF v hv w' hw' hne'
    | castRetreat w h =>
      have hnw : ∀ v, v ∉ C → w ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, hnoE, hnoT⟩
      · have hv0 := hnc v hv
        exact ⟨hv0.1, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm (hnw v hv)), hv0.2.1],
               hv0.2.2.1, hv0.2.2.2.1, by simp [apply, chargeSpell, Finset.mem_insert, Ne.symm (hnw v hv), hv0.2.2.2.2.1],
               hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2⟩
      · simp only [apply, chargeSpell] at hw' ⊢
        by_cases hEq : w' = w
        · subst hEq; simp only [Function.update_self]; exact hne_orig hen.2.2.2.2.1 v hv
        · simp only [Function.update_of_ne hEq]; exact hnoF v hv w' hw' hne'
    | castPortal w₁ w₂ =>
      have hnw1 : ∀ v, v ∉ C → w₁ ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      have hnw2 : ∀ v, v ∉ C → w₂ ≠ .inl v := fun v hv hEq => by have := hntA v hv; simp [actTouchesU, hEq] at this
      refine ⟨fun v hv => ?_, fun v hv w' hw' hne' => ?_, hnoE, hnoT⟩
      · have hv0 := hnc v hv
        exact ⟨hv0.1, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm (hnw1 v hv)), Function.update_of_ne (Ne.symm (hnw2 v hv)), hv0.2.1],
               hv0.2.2.1, hv0.2.2.2.1, by simp [apply, chargeSpell, Finset.mem_insert, Ne.symm (hnw1 v hv), Ne.symm (hnw2 v hv), hv0.2.2.2.2.1],
               hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2⟩
      · simp only [apply, chargeSpell] at hw' ⊢
        by_cases h2 : w' = w₂
        · subst h2; simp only [Function.update_self]; exact hnoF v hv w₁ hen.1 (hnw1 v hv)
        · simp only [Function.update_of_ne h2]
          by_cases h1 : w' = w₁
          · subst h1; simp only [Function.update_self]; exact hnoF v hv w₂ hen.2.1 (hnw2 v hv)
          · simp only [Function.update_of_ne h1]; exact hnoF v hv w' hw' hne'
    | _ => exact ⟨hnc, hnoF, hnoE, hnoT⟩
  induction hex with
  | nil _ => exact hinv
  | cons hen _ ih =>
    exact ih (hstep hinv (hnt _ List.mem_cons_self) hen) (fun x hx => hnt x (List.mem_cons_of_mem _ hx))


end Minions.SpellPipelineComplete
