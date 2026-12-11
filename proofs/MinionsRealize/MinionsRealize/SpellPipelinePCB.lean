import MinionsRealize.SpellPipelineModel

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

/-! ## Section 5: Pure Operational `PostCombatBoard`, Unified Flow/Matching + Spawn-Cover & Theorem 3 -/

/-- Helper: `WalkPath` of length `0` is reflexive. -/
theorem walkPath_zero_eq {H : Type} [DecidableEq H] {adj : H → H → Bool}
    {st : UnitStats} {water : Finset H} {terr : Terrain4 → Option H}
    {block enemyOcc : Finset H} {h₁ h₂ : H}
    (hp : WalkPath adj st water terr block enemyOcc 0 h₁ h₂) : h₁ = h₂ := by
  cases hp; rfl

/-- Helper: `WalkPath` is transitive (sums step budgets). -/
theorem walkPath_trans {H : Type} [DecidableEq H] {adj : H → H → Bool}
    {st : UnitStats} {water : Finset H} {terr : Terrain4 → Option H}
    {block enemyOcc : Finset H} {k₁ k₂ : ℕ} {h₁ h₂ h₃ : H}
    (p₁ : WalkPath adj st water terr block enemyOcc k₁ h₁ h₂)
    (p₂ : WalkPath adj st water terr block enemyOcc k₂ h₂ h₃) :
    WalkPath adj st water terr block enemyOcc (k₁ + k₂) h₁ h₃ := by
  induction p₁ with
  | refl k h => exact walkPath_mono_steps (Nat.le_add_left k₂ k) p₂
  | step hadj hent hfly _ ih =>
    rw [Nat.succ_add]
    exact .step hadj hent hfly (ih p₂)

/-- Helper: multiset `a ::ₘ m₁ ≤ m₂` implies `m₁ ≤ m₂.erase a`. -/
theorem multiset_le_erase_of_cons_le {α : Type} [DecidableEq α] {a : α} {m₁ m₂ : Multiset α}
    (h : a ::ₘ m₁ ≤ m₂) : m₁ ≤ m₂.erase a :=
  Multiset.le_iff_count.mpr fun x => by
    have hc := Multiset.le_iff_count.mp h x
    by_cases hx : x = a
    · subst hx; rw [Multiset.count_cons_self] at hc; rw [Multiset.count_erase_self]; omega
    · rw [Multiset.count_cons_of_ne hx] at hc; rw [Multiset.count_erase_of_ne hx]; exact hc

/-- Available Cat 3 spell budget entering `Stage::PostCombatBoard`.
In Minions, `portal` has `×2` copies in the deck (`portals ≤ 2`). -/
structure Cat3Budget where
  reposition : ℕ
  retreat : ℕ
  portal : ℕ
  portal_le_two : portal ≤ 2
  spawnGrant : ℕ
  lesserSpawn : ℕ
  farspawn : ℕ
  raiseZombie : ℕ
  deriving DecidableEq, Repr

/-- Exact card multiset required to cover `Cat3Budget`. -/
def Cat3Budget.cardMultiset (b : Cat3Budget) : Multiset SpellId :=
  Multiset.replicate b.reposition .reposition +
  Multiset.replicate b.retreat .retreat +
  Multiset.replicate b.portal .portal +
  Multiset.replicate b.spawnGrant .spawn +
  Multiset.replicate b.lesserSpawn .lesser_spawn +
  Multiset.replicate b.farspawn .farspawn +
  Multiset.replicate b.raiseZombie .raise_zombie

/-- Maximum `Φ`-potential drop across all 7 Cat 3 spells in `b`
(all 7 Cat 3 spells have `manaCost = 0` and `ward = 0`; `retreat` & `lesser_spawn` are Cantrips
with `ΔΦ = 0`, while the other 5 have `ΔΦ = -1`). -/
def Cat3Budget.maxPhiDrop (b : Cat3Budget) : ℕ :=
  b.reposition + b.portal + b.spawnGrant + b.farspawn + b.raiseZombie

/-- Exact link between `Cat3Budget b` and `s_cs.hand` / `s_cs.mana` (`canPaySpell`):
`s_cs` holds all cards in `b.cardMultiset`, `repeatActive = false`, and `Φ(s_cs) ≥ b.maxPhiDrop`. -/
def PCBHandCovers {U E S H T : Type} (s_cs : FullTurnSt U E S H T) (b : Cat3Budget) : Prop :=
  s_cs.repeatActive = false ∧
  b.cardMultiset ≤ s_cs.hand ∧
  (b.maxPhiDrop : ℤ) ≤ s_cs.mana + (s_cs.hand.card : ℤ)

/-- Clean operational entry invariant for `Stage::PostCombatBoard`:
- `I.allowCycles = true` (explicitly documenting our Rust `game.rs:30-31, 1681` / `CombatSplit.lean:109`
  simultaneous ring-cycle move primitive; Python `game.py:7468` uses single-unit `move_unit`),
- `WellFormedPos s_cs`,
- `_note_action` boundary: `s_cs.lastMover` is not a still-able-to-walk PCB unit,
- Cat 3b single-use grants (`fLesserGrant`, `fFarGrant`) start at `0`. -/
def PCBCleanEntry {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T) : Prop :=
  I.allowCycles = true ∧
  WellFormedPos s_cs ∧
  (∀ w, s_cs.lastMover = some w →
    w ∈ s_cs.fExhausted ∨ w ∈ s_cs.fAttacked ∨ w ∈ s_cs.fSpawned ∨ s_cs.fMoveRem w = 0) ∧
  (∀ w, s_cs.fLesserGrant w = 0) ∧
  (∀ w, s_cs.fFarGrant w = 0) ∧
  s_cs.fAttacked ⊆ s_cs.fAlive

/-- Generic Cat 3 spell-payment & `PCBHandCovers` preservation lemma. -/
theorem pcbHandCovers_pay {U E S H T : Type}
    {s : FullTurnSt U E S H T} {b b' : Cat3Budget} {sp : SpellId}
    (hcov : PCBHandCovers s b)
    (hcost : sp.manaCost = 0)
    (hcards : sp ::ₘ b'.cardMultiset = b.cardMultiset)
    (hphi : b'.maxPhiDrop + (if sp.isCantrip then 0 else 1) = b.maxPhiDrop) :
    canPaySpell s sp 0 ∧ PCBHandCovers (chargeSpell s sp 0) b' := by
  obtain ⟨hrep, hle, hph⟩ := hcov
  have hcons_le : sp ::ₘ b'.cardMultiset ≤ s.hand := hcards ▸ hle
  have hmem : sp ∈ s.hand :=
    Multiset.singleton_le.mp (le_trans (Multiset.singleton_le.mpr (by simp)) hcons_le)
  have hcard_pos : 1 ≤ s.hand.card :=
    Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
  have herase_card : ((s.hand.erase sp).card : ℤ) + 1 = (s.hand.card : ℤ) := by
    exact_mod_cast Multiset.card_erase_add_one hmem
  have hcan : canPaySpell s sp 0 := by
    refine ⟨hmem, ?_⟩
    simp only [hcost, add_zero]
    by_cases hc : sp.isCantrip = true <;> by_cases hinf : s.infMana = true <;> simp only [hc, hinf, ↓reduceIte, Bool.false_eq_true] at hphi ⊢ <;> omega
  refine ⟨hcan, ?_, ?_, ?_⟩
  · simp [chargeSpell, hrep]
  · simp only [chargeSpell, hrep, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    exact multiset_le_erase_of_cons_le hcons_le
  · simp only [chargeSpell, hrep, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hcost, add_zero]
    by_cases hc : sp.isCantrip = true <;> by_cases hinf : s.infMana = true <;> simp only [hc, hinf, ↓reduceIte, Bool.false_eq_true] at hphi ⊢ <;> omega

/-- Pure operational subphase action predicates for `Stage::PostCombatBoard`. -/
def IsPCBWalkAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .move _ _ _ => True
  | .moveCycle _ _ => True
  | _ => False

def IsPCBExileAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .exile _ => True
  | _ => False

def IsPCBSpawnAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castSpawnGrant _ => True
  | .castLesserSpawn _ => True
  | .castFarspawn _ => True
  | .spawnUnit _ _ _ _ => True
  | .castRaiseZombie _ _ _ => True
  | _ => False

def IsPCBShiftAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castReposition _ _ => True
  | .castRetreat _ _ => True
  | _ => False

def IsPCBPortalAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castPortal _ _ => True
  | _ => False

def pcbShiftActor {U E S H T : Type} : FullAct U E S H T → Option (FUnit U S)
  | .castReposition w _ => some w
  | .castRetreat w _ => some w
  | _ => none

def pcbPortalActors {U E S H T : Type} : FullAct U E S H T → List (FUnit U S)
  | .castPortal w₁ w₂ => [w₁, w₂]
  | _ => []

/-- Count exact casts of spell `sp` in an operational action list. -/
def pcbCountSpell {U E S H T : Type} (sp : SpellId) : List (FullAct U E S H T) → ℕ
  | [] => 0
  | a :: tl =>
      let inc := match a with
        | .castReposition _ _ => if sp == .reposition then 1 else 0
        | .castRetreat _ _ => if sp == .retreat then 1 else 0
        | .castPortal _ _ => if sp == .portal then 1 else 0
        | .castSpawnGrant _ => if sp == .spawn then 1 else 0
        | .castLesserSpawn _ => if sp == .lesser_spawn then 1 else 0
        | .castFarspawn _ => if sp == .farspawn then 1 else 0
        | .castRaiseZombie _ _ _ => if sp == .raise_zombie then 1 else 0
        | _ => 0
      inc + pcbCountSpell sp tl

theorem pcbCountSpell_append {U E S H T : Type} (sp : SpellId)
    (l₁ l₂ : List (FullAct U E S H T)) :
    pcbCountSpell sp (l₁ ++ l₂) = pcbCountSpell sp l₁ + pcbCountSpell sp l₂ := by
  induction l₁ with
  | nil => simp [pcbCountSpell]
  | cons a tl ih => simp [pcbCountSpell, ih, Nat.add_assoc]

/-- Board-only friendly `(hex → Option T)` view of a state `s`. -/
noncomputable def friendlyHexType {U E S H T : Type}
    [DecidableEq U] [DecidableEq S] [DecidableEq H]
    (s : FullTurnSt U E S H T) (h : H) : Option T :=
  if hEx : ∃ w ∈ s.fAlive, s.fPos w = h then
    some (s.fType (Classical.choose hEx))
  else none

def pcbSpawnSlotFresh {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (alive0 : Finset (FUnit U S)) : FullAct U E S H T → Prop
  | .spawnUnit slot _ _ _ => Sum.inr slot ∉ alive0
  | .castRaiseZombie _ slot _ => Sum.inr slot ∉ alive0
  | _ => True

/-- **Pure Operational `PCBRealizable`** (ZERO `UnifiedGraphWitness` smuggling!):
A complete board `final : H → Option T` is operationally realizable from `s_cs` within Cat 3
budget `b` iff there exists a genuine 6-subphase `FullExec` sequence of `PostCombatBoard` actions
(`walks/cycles → early exiles → Cat 3b spawns → late exiles → reposition/retreat shifts → ≤2 portals`)
whose spell counts obey `b` and whose final board state has `friendlyHexType s_fin = final`. -/
def PCBRealizable {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b : Cat3Budget) (final : H → Option T) : Prop :=
  ∃ (acts_walk acts_ex1 acts_sp acts_ex2 acts_shift acts_port : List (FullAct U E S H T))
    (s_w s_ex1 s_sp s_ex2 s_sh s_fin : FullTurnSt U E S H T),
    FullExec I s_cs acts_walk s_w ∧
    FullExec I s_w acts_ex1 s_ex1 ∧
    FullExec I s_ex1 acts_sp s_sp ∧
    FullExec I s_sp acts_ex2 s_ex2 ∧
    FullExec I s_ex2 acts_shift s_sh ∧
    FullExec I s_sh acts_port s_fin ∧
    (∀ a ∈ acts_walk, IsPCBWalkAct a) ∧
    (∀ a ∈ acts_ex1, IsPCBExileAct a) ∧
    (∀ a ∈ acts_sp, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a) ∧
    (∀ a ∈ acts_ex2, IsPCBExileAct a) ∧
    (∀ a ∈ acts_shift, IsPCBShiftAct a) ∧
    (∀ a ∈ acts_port, IsPCBPortalAct a) ∧
    (acts_shift.filterMap pcbShiftActor).Nodup ∧
    (acts_port.flatMap pcbPortalActors).Nodup ∧
    (∀ w, w ∈ acts_shift.filterMap pcbShiftActor → w ∉ acts_port.flatMap pcbPortalActors) ∧
    (∀ w ∈ acts_port.flatMap pcbPortalActors, w ∈ s_cs.fAlive) ∧
    (∀ a ∈ acts_ex2, ∀ w, a = .exile w → w ∈ s_cs.fAlive) ∧
    pcbCountSpell .reposition acts_shift ≤ b.reposition ∧
    pcbCountSpell .retreat acts_shift ≤ b.retreat ∧
    acts_port.length ≤ b.portal ∧
    pcbCountSpell .spawn acts_sp ≤ b.spawnGrant ∧
    pcbCountSpell .lesser_spawn acts_sp ≤ b.lesserSpawn ∧
    pcbCountSpell .farspawn acts_sp ≤ b.farspawn ∧
    pcbCountSpell .raise_zombie acts_sp ≤ b.raiseZombie ∧
    final = friendlyHexType s_fin

/-- Post-walk Cat 3a / Exile operation on an existing surviving friendly unit `w ∈ s_cs.fAlive`:
- `.none`: stays at `walkHex w` (cost 0)
- `.repo h`: `reposition` 1 hex from `walkHex w` to `h` (cost 1 `reposition`, exhausts `w`)
- `.retreat h`: `retreat` 1 hex from `walkHex w` to `h` (for attacked `C` minions; cost 1 `retreat`,
  absorbs Hook (a) combat-relay survival!)
- `.portal v`: swap `walkHex w` with `walkHex v` (cost 1 `portal` per unordered pair, `≤ 2` pairs)
- `.exile`: `cost = 0` Exile sink edge in `G(S)` (for friendly minions when `allowExile = true`). -/
inductive PostWalkOp (H W : Type)
  | none
  | repo (h : H)
  | retreat (h : H)
  | portal (partner : W)
  | exile
  deriving DecidableEq, Repr

def PostWalkOp.isRepo {H W : Type} : PostWalkOp H W → Bool
  | .repo _ => true
  | _ => false

def PostWalkOp.isRetreat {H W : Type} : PostWalkOp H W → Bool
  | .retreat _ => true
  | _ => false

def PostWalkOp.isPortal {H W : Type} : PostWalkOp H W → Bool
  | .portal _ => true
  | _ => false

/-- Spawn-Cover authorization mode for a freshly spawned unit in `Stage::PostCombatBoard`
(including `raiseZombieFar` for `raise_zombie` at distance 2 via `Farspawn`, `game.py:7358-7361`). -/
inductive SpawnMode
  | native
  | spawnSpell
  | lesserSpawn
  | farspawn
  | raiseZombie
  | raiseZombieFar
  deriving DecidableEq, Repr

/-- A single fresh spawn record in the unified `PostCombatBoard` matching + Spawn-Cover graph,
supporting optional 1-hex `reposition` (`repoHex`) of the newly spawned minion! -/
structure SpawnRecord (S H T W : Type) where
  slot : S
  utype : T
  spawnHex : H
  repoHex : Option H := none
  anchor : W
  mode : SpawnMode
  deriving DecidableEq, Repr

def SpawnRecord.finalHex {S H T W : Type} (r : SpawnRecord S H T W) : H :=
  r.repoHex.getD r.spawnHex

/-- Existing-unit final hex under `op` (or `none` if exiled). -/
def existingFinalHex {H W : Type} (walkHex : W → H) (op : W → PostWalkOp H W) (w : W) : Option H :=
  match op w with
  | .none => some (walkHex w)
  | .repo h | .retreat h => some h
  | .portal v => some (walkHex v)
  | .exile => none

/-- Unified `PostCombatBoard` flow/matching + Spawn-Cover witness for partial placement set
`part : Finset (H × T)` from static post-`CombatSpells` state `s_cs` under Cat 3 budget `b`.
Explicitly includes:
- `cost = 0` Exile sink edges for minions (both early exiles vacating `walkHex` for spawns and
  late exiles after anchoring a spawn!),
- `reposition` / `retreat` edges (absorbing Hook (a) combat-relay survival AND `reposition` of
  newly spawned minions!),
- `≤ 2` `portal` swaps,
- pre-exhaustion Cat 3b Spawn-Cover anchored at `h_ready(a) = walkHex a` (Hook (c)!), including
  distance-2 `raise_zombie` via `Farspawn`,
- topological acyclicity of non-portal vacated-hex shift dependencies (`shiftRank`). -/
structure UnifiedGraphWitness {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b : Cat3Budget) (part : Finset (H × T)) where
  /-- Post-walk (pre-exhaustion) hex of each existing unit `w ∈ s_cs.fAlive`. -/
  walkHex : FUnit U S → H
  /-- Post-walk Cat 3a / Exile op for each existing unit. -/
  op : FUnit U S → PostWalkOp H (FUnit U S)
  /-- Whether an exiled existing unit exiles BEFORE spawning (`true`, vacating `walkHex w` for
  spawns) vs AFTER spawning (`false`, allowing `w` to anchor a spawn first). -/
  exileEarly : FUnit U S → Bool
  /-- Spawn-Cover set of newly spawned units (with optional post-spawn 1-hex `reposition`). -/
  spawns : Finset (SpawnRecord S H T (FUnit U S))
  /-- Existing units that already moved/attacked/exhausted/spawned cannot walk. -/
  walk_valid : ∀ w ∈ s_cs.fAlive,
    walkHex w = s_cs.fPos w ∨
    (w ∉ s_cs.fExhausted ∧ w ∉ s_cs.fAttacked ∧ w ∉ s_cs.fSpawned ∧
     ¬ friendlyStickyLocked I s_cs w ∧
     WalkPath I.adj (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades (enemyHexes s_cs)
       (s_cs.fMoveRem w) (s_cs.fPos w) (walkHex w) ∧
     ∀ e, s_cs.eFate e = .keep → walkHex w ≠ s_cs.ePos e)
  /-- Post-walk hexes are pairwise distinct across `s_cs.fAlive`. -/
  walk_inj : ∀ w₁ ∈ s_cs.fAlive, ∀ w₂ ∈ s_cs.fAlive, walkHex w₁ = walkHex w₂ → w₁ = w₂
  /-- Each `PostWalkOp` satisfies exact `game.py` legality from `walkHex w`. -/
  op_valid : ∀ w ∈ s_cs.fAlive,
    match op w with
    | .none => True
    | .repo h =>
        fIsMinion I s_cs w = true ∧ I.adj (walkHex w) h = true ∧
        canEnterHex (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades h ∧
        ∀ e, s_cs.eFate e = .keep → h ≠ s_cs.ePos e
    | .retreat h =>
        fIsMinion I s_cs w = true ∧ w ∈ s_cs.fAttacked ∧ I.adj (walkHex w) h = true ∧
        canEnterHex (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades h ∧
        ∀ e, s_cs.eFate e = .keep → h ≠ s_cs.ePos e
    | .portal v =>
        v ∈ s_cs.fAlive ∧ v ≠ w ∧ op v = .portal w ∧
        fIsMinion I s_cs w = true ∧ fIsMinion I s_cs v = true ∧
        canEnterHex (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades (walkHex v) ∧
        canEnterHex (fStats I s_cs v) I.water s_cs.terrains s_cs.blockades (walkHex w)
    | .exile =>
        I.allowExile = true ∧ fIsMinion I s_cs w = true
  /-- Spawn-Cover legality (fresh slots, ready pre-exhaustion non-early-exiled anchors `walkHex a`,
  spawning allowed onto hexes vacated by early exiles, exact range & banner cap & `canEnterHex`,
  and optional post-spawn `reposition` legality). -/
  spawns_valid : ∀ r ∈ spawns,
    Sum.inr r.slot ∉ s_cs.fAlive ∧
    r.anchor ∈ s_cs.fAlive ∧ r.anchor ∉ s_cs.fExhausted ∧
    ¬ (op r.anchor = .exile ∧ exileEarly r.anchor = true) ∧
    canEnterHex (I.typeStats r.utype) I.water s_cs.terrains s_cs.blockades r.spawnHex ∧
    (∀ e, s_cs.eFate e = .keep → r.spawnHex ≠ s_cs.ePos e) ∧
    (∀ w ∈ s_cs.fAlive, r.spawnHex = walkHex w → op w = .exile ∧ exileEarly w = true) ∧
    (match r.mode with
     | .native => (fStats I s_cs r.anchor).spawn = true ∧ I.adj (walkHex r.anchor) r.spawnHex = true
     | .spawnSpell => fIsMinion I s_cs r.anchor = true ∧ I.adj (walkHex r.anchor) r.spawnHex = true
     | .lesserSpawn => fIsMinion I s_cs r.anchor = true ∧ fBannerCount I s_cs r.anchor < 3 ∧
         I.adj (walkHex r.anchor) r.spawnHex = true
     | .farspawn => fBannerCount I s_cs r.anchor < 3 ∧
         (I.adj (walkHex r.anchor) r.spawnHex = true ∨ I.dist2 (walkHex r.anchor) r.spawnHex = true)
     | .raiseZombie => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
         I.adj (walkHex r.anchor) r.spawnHex = true
     | .raiseZombieFar => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
         fBannerCount I s_cs r.anchor < 3 ∧
         (I.adj (walkHex r.anchor) r.spawnHex = true ∨ I.dist2 (walkHex r.anchor) r.spawnHex = true)) ∧
    (match r.repoHex with
     | none => True
     | some h' =>
         (I.typeStats r.utype).isNecro = false ∧ I.adj r.spawnHex h' = true ∧
         canEnterHex (I.typeStats r.utype) I.water s_cs.terrains s_cs.blockades h' ∧
         ∀ e, s_cs.eFate e = .keep → h' ≠ s_cs.ePos e)
  /-- Fresh spawn slots, initial spawn hexes, and final hexes are pairwise distinct. -/
  spawns_slot_inj : ∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.slot = r₂.slot → r₁ = r₂
  spawns_spawnHex_inj : ∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.spawnHex = r₂.spawnHex → r₁ = r₂
  spawns_finalHex_inj : ∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.finalHex = r₂.finalHex → r₁ = r₂
  /-- Topological ordering rank on ALL post-spawn shifts (existing `repo`/`retreat` + spawned `repoHex`)
  so destinations are unoccupied when each shift step executes. -/
  shiftRank : FUnit U S → ℕ
  shift_acyclic_exist_exist : ∀ w₁ ∈ s_cs.fAlive, ∀ w₂ ∈ s_cs.fAlive, w₁ ≠ w₂ →
    (match op w₁ with | .repo h | .retreat h => h = walkHex w₂ | _ => False) →
    (match op w₂ with
     | .exile => True
     | .repo _ | .retreat _ => shiftRank w₂ < shiftRank w₁
     | _ => False)
  shift_acyclic_exist_spawn : ∀ w₁ ∈ s_cs.fAlive, ∀ r₂ ∈ spawns,
    (match op w₁ with | .repo h | .retreat h => h = r₂.spawnHex | _ => False) →
    r₂.repoHex.isSome = true ∧ shiftRank (Sum.inr r₂.slot) < shiftRank w₁
  shift_acyclic_spawn_exist : ∀ r₁ ∈ spawns, ∀ h, r₁.repoHex = some h →
    ∀ w₂ ∈ s_cs.fAlive, h = walkHex w₂ →
    (match op w₂ with
     | .exile => True
     | .repo _ | .retreat _ => shiftRank w₂ < shiftRank (Sum.inr r₁.slot)
     | _ => False)
  shift_acyclic_spawn_spawn : ∀ r₁ ∈ spawns, ∀ h, r₁.repoHex = some h →
    ∀ r₂ ∈ spawns, r₁ ≠ r₂ → h = r₂.spawnHex →
    r₂.repoHex.isSome = true ∧ shiftRank (Sum.inr r₂.slot) < shiftRank (Sum.inr r₁.slot)
  /-- Surviving existing final hexes and spawned final hexes are pairwise distinct. -/
  final_disjoint : ∀ w₁ ∈ s_cs.fAlive, ∀ w₂ ∈ s_cs.fAlive, ∀ h₁ h₂,
    existingFinalHex walkHex op w₁ = some h₁ →
    existingFinalHex walkHex op w₂ = some h₂ →
    h₁ = h₂ → w₁ = w₂
  spawn_disjoint_final : ∀ r ∈ spawns, ∀ w ∈ s_cs.fAlive, ∀ h,
    existingFinalHex walkHex op w = some h → r.finalHex ≠ h
  /-- Reinforcement multiset constraint for non-`raiseZombie` spawns. -/
  reinf_ok : ((spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s_cs.reinf
  /-- Cat 3 spell budgets (including newly spawned `reposition`s, `≤ 2` portal swaps, and
  distance-2 `raise_zombie` consuming `farspawn`). -/
  repo_budget : (s_cs.fAlive.filter (fun w => (op w).isRepo)).card +
                (spawns.filter (fun r => r.repoHex.isSome)).card ≤ b.reposition
  retreat_budget : (s_cs.fAlive.filter (fun w => (op w).isRetreat)).card ≤ b.retreat
  portal_budget : (s_cs.fAlive.filter (fun w => (op w).isPortal)).card ≤ 2 * b.portal
  spawnSpell_budget : ((spawns.filter (fun r => r.mode = .spawnSpell)).image SpawnRecord.anchor).card ≤ b.spawnGrant
  lesser_budget : (spawns.filter (fun r => r.mode = .lesserSpawn)).card ≤ b.lesserSpawn
  far_budget : (spawns.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar)).card ≤ b.farspawn
  raise_budget : (spawns.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar)).card ≤ b.raiseZombie
  /-- Coverage of the partial placement commitment `part : Finset (H × T)`. -/
  covers_part : ∀ p ∈ part,
    (∃ w ∈ s_cs.fAlive, s_cs.fType w = p.2 ∧ existingFinalHex walkHex op w = some p.1) ∨
    (∃ r ∈ spawns, r.finalHex = p.1 ∧ r.utype = p.2)

/-- Feasibility predicate of the unified `PostCombatBoard` flow/matching + Spawn-Cover graph `G(part)`. -/
def UnifiedGraphFeasible {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b : Cat3Budget) (part : Finset (H × T)) : Prop :=
  Nonempty (UnifiedGraphWitness I s_cs b part)

/-- Complete board map `H → Option T` realized by a `UnifiedGraphWitness`. -/
noncomputable def UnifiedGraphWitness.finalMap {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    {I : FullTurnInst U E S H T} {s_cs : FullTurnSt U E S H T}
    {b : Cat3Budget} {part : Finset (H × T)}
    (W : UnifiedGraphWitness I s_cs b part) (h : H) : Option T :=
  if hE : ∃ w ∈ s_cs.fAlive, existingFinalHex W.walkHex W.op w = some h then
    some (s_cs.fType (Classical.choose hE))
  else if hS : ∃ r ∈ W.spawns, r.finalHex = h then
    some (Classical.choose hS).utype
  else none

/-! ### Full Operational Realizers for All 6 `PostCombatBoard` Subphases (Direction `←`) -/

/-- **Subphase 4.1 Realizer (`realize_walks_and_cycles`)**:
Any injective post-walk assignment `walkHex` on `s₀.fAlive` is operationally realizable as a legal
`FullExec` sequence of `.move` and `.moveCycle` actions (`I.allowCycles = true`), preserving ALL
non-position fields (`fAttacked`, `fSpawned`, `fExhausted`, `fType`, `fDur`, `fSpawnGrant`,
`fLesserGrant`, `fFarGrant`, `hand`, `mana`, `reinf`, `infMana`, `repeatActive`) and `WellFormedPos`! -/
theorem realize_walks_and_cycles {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s₀ : FullTurnSt U E S H T)
    (hclean : PCBCleanEntry I s₀)
    (walkHex : FUnit U S → H)
    (hvalid : ∀ w ∈ s₀.fAlive,
      walkHex w = s₀.fPos w ∨
      (w ∉ s₀.fExhausted ∧ w ∉ s₀.fAttacked ∧ w ∉ s₀.fSpawned ∧ ¬ friendlyStickyLocked I s₀ w ∧
       WalkPath I.adj (fStats I s₀ w) I.water s₀.terrains s₀.blockades (enemyHexes s₀)
         (s₀.fMoveRem w) (s₀.fPos w) (walkHex w) ∧
       ∀ e, s₀.eFate e = .keep → walkHex w ≠ s₀.ePos e))
    (hinj : ∀ w₁ ∈ s₀.fAlive, ∀ w₂ ∈ s₀.fAlive, walkHex w₁ = walkHex w₂ → w₁ = w₂) :
    ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T),
      FullExec I s₀ acts s' ∧
      (∀ a ∈ acts, IsPCBWalkAct a) ∧
      WellFormedPos s' ∧
      s'.fAlive = s₀.fAlive ∧
      (∀ w ∈ s₀.fAlive, s'.fPos w = walkHex w) ∧
      s'.fExhausted = s₀.fExhausted ∧
      s'.fAttacked = s₀.fAttacked ∧
      s'.fSpawned = s₀.fSpawned ∧
      s'.fType = s₀.fType ∧
      s'.fDur = s₀.fDur ∧
      s'.fSpawnGrant = s₀.fSpawnGrant ∧
      s'.fLesserGrant = s₀.fLesserGrant ∧
      s'.fFarGrant = s₀.fFarGrant ∧
      s'.eFate = s₀.eFate ∧
      s'.ePos = s₀.ePos ∧
      s'.eSticky = s₀.eSticky ∧
      s'.terrains = s₀.terrains ∧
      s'.blockades = s₀.blockades ∧
      s'.hand = s₀.hand ∧
      s'.mana = s₀.mana ∧
      s'.reinf = s₀.reinf ∧
      s'.infMana = s₀.infMana ∧
      s'.repeatActive = s₀.repeatActive := by
  obtain ⟨hcyc, hwf, hlm0, _, _, _⟩ := hclean
  have hlm_init : ∀ w, s₀.lastMover = some w → w ∉ s₀.fAlive.filter (fun u => s₀.fPos u ≠ walkHex u) := by
    intro w hlm hm
    have hm' := Finset.mem_filter.mp hm
    have hv := (hvalid w hm'.1).resolve_left (Ne.symm hm'.2)
    rcases hlm0 w hlm with h1 | h2 | h3 | h4
    · exact hv.1 h1
    · exact hv.2.1 h2
    · exact hv.2.2.1 h3
    · rw [h4] at hv
      exact hm'.2 (walkPath_zero_eq hv.2.2.2.2.1)
  suffices hgen : ∀ n (s : FullTurnSt U E S H T),
      (s.fAlive.filter (fun w => s.fPos w ≠ walkHex w)).card ≤ n →
      WellFormedPos s →
      (∀ w, s.lastMover = some w → w ∉ s.fAlive.filter (fun u => s.fPos u ≠ walkHex u)) →
      s.fAlive = s₀.fAlive →
      s.fExhausted = s₀.fExhausted →
      s.fAttacked = s₀.fAttacked →
      s.fSpawned = s₀.fSpawned →
      s.fType = s₀.fType →
      s.fDur = s₀.fDur →
      s.fSpawnGrant = s₀.fSpawnGrant →
      s.fLesserGrant = s₀.fLesserGrant →
      s.fFarGrant = s₀.fFarGrant →
      s.eFate = s₀.eFate →
      s.ePos = s₀.ePos →
      s.eSticky = s₀.eSticky →
      s.terrains = s₀.terrains →
      s.blockades = s₀.blockades →
      s.hand = s₀.hand →
      s.mana = s₀.mana →
      s.reinf = s₀.reinf →
      s.infMana = s₀.infMana →
      s.repeatActive = s₀.repeatActive →
      (∀ w ∈ s.fAlive, s.fPos w = walkHex w ∨
        (s.fPos w = s₀.fPos w ∧ s.fMoveRem w = s₀.fMoveRem w)) →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T),
        FullExec I s acts s' ∧
        (∀ a ∈ acts, IsPCBWalkAct a) ∧
        WellFormedPos s' ∧
        s'.fAlive = s₀.fAlive ∧
        (∀ w ∈ s₀.fAlive, s'.fPos w = walkHex w) ∧
        s'.fExhausted = s₀.fExhausted ∧
        s'.fAttacked = s₀.fAttacked ∧
        s'.fSpawned = s₀.fSpawned ∧
        s'.fType = s₀.fType ∧
        s'.fDur = s₀.fDur ∧
        s'.fSpawnGrant = s₀.fSpawnGrant ∧
        s'.fLesserGrant = s₀.fLesserGrant ∧
        s'.fFarGrant = s₀.fFarGrant ∧
        s'.eFate = s₀.eFate ∧
        s'.ePos = s₀.ePos ∧
        s'.eSticky = s₀.eSticky ∧
        s'.terrains = s₀.terrains ∧
        s'.blockades = s₀.blockades ∧
        s'.hand = s₀.hand ∧
        s'.mana = s₀.mana ∧
        s'.reinf = s₀.reinf ∧
        s'.infMana = s₀.infMana ∧
        s'.repeatActive = s₀.repeatActive by
    exact hgen (s₀.fAlive.filter (fun w => s₀.fPos w ≠ walkHex w)).card s₀ le_rfl hwf hlm_init
      rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
      (fun _ _ => Or.inr ⟨rfl, rfl⟩)
  intro n
  induction n with
  | zero =>
    intro s hcard hwfS _ hA hEx hAtk hSp hTy hDu hSG hLG hFG hF hEP hSt hT hB hHa hMa hRe hIn hRp _
    have hempty : s.fAlive.filter (fun w => s.fPos w ≠ walkHex w) = ∅ :=
      Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero hcard)
    refine ⟨[], s, .nil s, by simp, hwfS, hA, ?_, hEx, hAtk, hSp, hTy, hDu, hSG, hLG, hFG, hF, hEP, hSt, hT, hB, hHa, hMa, hRe, hIn, hRp⟩
    intro w hw
    have : w ∉ s.fAlive.filter (fun w => s.fPos w ≠ walkHex w) := by rw [hempty]; simp
    simp only [mem_filter, hA, hw, true_and, not_not] at this
    exact this
  | succ m ih =>
    intro s hcard hwfS hlmS hA hEx hAtk hSp hTy hDu hSG hLG hFG hF hEP hSt hT hB hHa hMa hRe hIn hRp hpos
    set R := s.fAlive.filter (fun w => s.fPos w ≠ walkHex w)
    have hstats_eq : ∀ w, fStats I s w = fStats I s₀ w := by
      intro w; simp [fStats, hTy, hDu, hSG]
    have hEhex_eq : enemyHexes s = enemyHexes s₀ := by
      simp [enemyHexes, livingEnemies, hF, hEP]
    have hR_info : ∀ w ∈ R,
        w ∈ s.fAlive ∧ s.fPos w = s₀.fPos w ∧ s.fMoveRem w = s₀.fMoveRem w ∧
        w ∉ s.fExhausted ∧ w ∉ s.fAttacked ∧ w ∉ s.fSpawned ∧ ¬ friendlyStickyLocked I s w ∧
        WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s)
          (s.fMoveRem w) (s.fPos w) (walkHex w) ∧
        (∀ e, s.eFate e = .keep → walkHex w ≠ s.ePos e) := by
      intro w hw
      have hw' := Finset.mem_filter.mp hw
      have hw0 : w ∈ s₀.fAlive := hA ▸ hw'.1
      have horig : s.fPos w = s₀.fPos w ∧ s.fMoveRem w = s₀.fMoveRem w :=
        (hpos w hw'.1).resolve_left hw'.2
      have hne0 : walkHex w ≠ s₀.fPos w := fun hEq => hw'.2 (horig.1.trans hEq.symm)
      have hv := (hvalid w hw0).resolve_left hne0
      refine ⟨hw'.1, horig.1, horig.2, hEx ▸ hv.1, hAtk ▸ hv.2.1, hSp ▸ hv.2.2.1, ?_, ?_, ?_⟩
      · intro hlock
        apply hv.2.2.2.1
        obtain ⟨hm, e, hke, hst, hadj⟩ := hlock
        refine ⟨by simpa [fIsMinion, hTy] using hm, e, hF ▸ hke, hSt ▸ hst, ?_⟩
        simpa [horig.1, hEP] using hadj
      · simpa [horig.1, horig.2, hstats_eq w, hT, hB, hEhex_eq] using hv.2.2.2.2.1
      · intro e hke; simpa [hEP] using hv.2.2.2.2.2 e (hF ▸ hke)
    by_cases hFree : ∃ u ∈ R, ¬ isOccupied s (walkHex u)
    · obtain ⟨u, huR, hunocc⟩ := hFree
      have hu := hR_info u huR
      have hen : enabled I s (.move u (walkHex u) (s.fMoveRem u)) :=
        ⟨hu.1, hu.2.2.2.1, hu.2.2.2.2.1, hu.2.2.2.2.2.1, hu.2.2.2.2.2.2.1, le_rfl,
         hu.2.2.2.2.2.2.2.1, hunocc⟩
      set s1 := apply I s (.move u (walkHex u) (s.fMoveRem u))
      have hna := noteAction_board_eq s u
      have hna_other : (noteAction s u).fType = s.fType ∧ (noteAction s u).fDur = s.fDur ∧
          (noteAction s u).fSpawnGrant = s.fSpawnGrant ∧ (noteAction s u).fLesserGrant = s.fLesserGrant ∧
          (noteAction s u).fFarGrant = s.fFarGrant ∧ (noteAction s u).eSticky = s.eSticky ∧
          (noteAction s u).hand = s.hand ∧ (noteAction s u).mana = s.mana ∧
          (noteAction s u).reinf = s.reinf ∧ (noteAction s u).infMana = s.infMana ∧
          (noteAction s u).repeatActive = s.repeatActive := by
        unfold noteAction; cases s.lastMover <;> [simp; (dsimp only; split_ifs <;> simp)]
      have hR1_sub : s1.fAlive.filter (fun w => s1.fPos w ≠ walkHex w) ⊆ R.erase u := by
        intro w hw
        simp only [mem_filter, mem_erase, s1, apply, hna.1] at hw ⊢
        have hne : w ≠ u := by
          intro hEq; subst hEq; simp at hw
        refine ⟨hne, Finset.mem_filter.mpr ⟨hw.1, ?_⟩⟩
        simpa [Function.update_of_ne hne, hna.2.1] using hw.2
      have hcard1 : (s1.fAlive.filter (fun w => s1.fPos w ≠ walkHex w)).card ≤ m := by
        have hle := Finset.card_le_card hR1_sub
        rw [Finset.card_erase_of_mem huR] at hle
        omega
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, by simpa [s1, apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] using hwfS.2.1, ?_⟩
        · intro w₁ hw₁ w₂ hw₂ hEq
          simp only [s1, apply, hna.1] at hw₁ hw₂ hEq
          by_cases h1 : w₁ = u <;> by_cases h2 : w₂ = u
          · exact h1.trans h2.symm
          · subst h1; simp only [Function.update_self, Function.update_of_ne h2, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₂, hw₂, hEq.symm⟩) hunocc
          · subst h2; simp only [Function.update_self, Function.update_of_ne h1, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₁, hw₁, hEq⟩) hunocc
          · simp only [Function.update_of_ne h1, Function.update_of_ne h2, hna.2.1] at hEq
            exact hwfS.1 w₁ hw₁ w₂ hw₂ hEq
        · intro w hw e hke
          simp only [s1, apply, hna.1, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] at hw hke ⊢
          by_cases h1 : w = u
          · subst h1; simp only [Function.update_self]; exact hu.2.2.2.2.2.2.2.2 e hke
          · simp only [Function.update_of_ne h1, hna.2.1]; exact hwfS.2.2 w hw e hke
      have hlm1 : ∀ w, s1.lastMover = some w → w ∉ s1.fAlive.filter (fun v => s1.fPos v ≠ walkHex v) := by
        intro w hlm hm
        simp only [s1, apply, Option.some.injEq] at hlm
        subst hlm
        have := hR1_sub hm
        simp at this
      have hpos1' : ∀ w ∈ s1.fAlive, s1.fPos w = walkHex w ∨
          (s1.fPos w = s₀.fPos w ∧ s1.fMoveRem w = s₀.fMoveRem w) := by
        intro w hw
        simp only [s1, apply, hna.1] at hw ⊢
        by_cases h1 : w = u
        · subst h1; left; simp
        · simp only [Function.update_of_ne h1, hna.2.1]
          by_cases hdone : s.fPos w = walkHex w
          · exact Or.inl hdone
          · right
            have hwR : w ∈ R := Finset.mem_filter.mpr ⟨hw, hdone⟩
            have hm0 : s.fPos w = s₀.fPos w ∧ s.fMoveRem w = s₀.fMoveRem w := (hpos w hw).resolve_left hdone
            refine ⟨hm0.1, ?_⟩
            unfold noteAction
            cases hlm_eq : s.lastMover with
            | none => exact hm0.2
            | some prev =>
              have hne_prev : w ≠ prev := fun hEq => hlmS prev hlm_eq (hEq ▸ hwR)
              dsimp only; split_ifs
              · dsimp only; rw [Function.update_of_ne hne_prev]; exact hm0.2
              · exact hm0.2
      obtain ⟨acts', s', hex', hwa', hwf', rest⟩ := ih s1 hcard1 hwf1 hlm1
        (by simpa [s1, apply, hna.1] using hA)
        (by simpa [s1, apply, hna.2.2.2.2.2.1] using hEx)
        (by simpa [s1, apply, hna.2.2.2.2.1] using hAtk)
        (by simpa [s1, apply, hna.2.2.2.2.2.2.1] using hSp)
        (by simpa [s1, apply, hna_other.1] using hTy)
        (by simpa [s1, apply, hna_other.2.1] using hDu)
        (by simpa [s1, apply, hna_other.2.2.1] using hSG)
        (by simpa [s1, apply, hna_other.2.2.2.1] using hLG)
        (by simpa [s1, apply, hna_other.2.2.2.2.1] using hFG)
        (by simpa [s1, apply, hna.2.2.2.2.2.2.2.1] using hF)
        (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.1] using hEP)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.1] using hSt)
        (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.2.1] using hT)
        (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.2.2] using hB)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.2.1] using hHa)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.2.2.1] using hMa)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.2.2.2.1] using hRe)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.2.2.2.2.1] using hIn)
        (by simpa [s1, apply, hna_other.2.2.2.2.2.2.2.2.2.2] using hRp)
        hpos1'
      exact ⟨.move u (walkHex u) (s.fMoveRem u) :: acts', s', .cons hen hex',
             by intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; trivial; exact hwa' a ha',
             hwf', rest⟩
    · by_cases hRne : R.Nonempty
      · have hcycle_closed : ∀ u ∈ R, ∃ v ∈ R, walkHex u = s.fPos v := by
          intro u huR
          have hocc : isOccupied s (walkHex u) := by
            by_contra hno; exact hFree ⟨u, huR, hno⟩
          rcases hocc with ⟨v, hvA, hvPos⟩ | ⟨e, hke, hePos⟩
          · refine ⟨v, Finset.mem_filter.mpr ⟨hvA, ?_⟩, hvPos.symm⟩
            intro hveq
            have hvu : v = u := hinj v (hA ▸ hvA) u (hA ▸ (Finset.mem_filter.mp huR).1) (hveq.symm.trans hvPos)
            subst hvu
            exact (Finset.mem_filter.mp huR).2 hveq
          · exact absurd hePos.symm ((hR_info u huR).2.2.2.2.2.2.2.2 e hke)
        have hen : enabled I s (.moveCycle R walkHex) := by
          refine ⟨hcyc, hRne, ?_, hcycle_closed, ?_⟩
          · intro w hw
            have hi := hR_info w hw
            exact ⟨hi.1, hi.2.2.2.1, hi.2.2.2.2.1, hi.2.2.2.2.2.1, hi.2.2.2.2.2.2.1, hi.2.2.2.2.2.2.2.1⟩
          · intro w₁ hw₁ w₂ hw₂ hEq
            exact hinj w₁ (hA ▸ (Finset.mem_filter.mp hw₁).1) w₂ (hA ▸ (Finset.mem_filter.mp hw₂).1) hEq
        set s1 := apply I s (.moveCycle R walkHex)
        have hpos_all : ∀ w ∈ s₀.fAlive, s1.fPos w = walkHex w := by
          intro w hw0
          have hw : w ∈ s.fAlive := hA.symm ▸ hw0
          simp only [s1, apply]
          by_cases hmem : w ∈ R
          · simp only [hmem, ↓reduceIte]
          · simp only [hmem, ↓reduceIte]
            simp only [R, Finset.mem_filter, hw, true_and, not_not] at hmem
            exact hmem
        have hwf1 : WellFormedPos s1 := by
          refine ⟨?_, hwfS.2.1, ?_⟩
          · intro w₁ hw₁ w₂ hw₂ hEq
            have hw1' : w₁ ∈ s₀.fAlive := hA ▸ hw₁
            have hw2' : w₂ ∈ s₀.fAlive := hA ▸ hw₂
            rw [hpos_all w₁ hw1', hpos_all w₂ hw2'] at hEq
            exact hinj w₁ hw1' w₂ hw2' hEq
          · intro w hw e hke
            have hw0 : w ∈ s₀.fAlive := hA ▸ hw
            rw [hpos_all w hw0]
            by_cases hmem : w ∈ R
            · exact (hR_info w hmem).2.2.2.2.2.2.2.2 e hke
            · have hwS : w ∈ s.fAlive := hw
              simp only [R, Finset.mem_filter, hwS, true_and, not_not] at hmem
              rw [← hmem]; exact hwfS.2.2 w hw e hke
        refine ⟨[.moveCycle R walkHex], s1, .cons hen (.nil _), by simp [IsPCBWalkAct],
                hwf1, hA, hpos_all, hEx, hAtk, hSp, hTy, hDu, hSG, hLG, hFG, hF, hEP, hSt, hT, hB,
                hHa, hMa, hRe, hIn, hRp⟩
      · rw [Finset.not_nonempty_iff_eq_empty] at hRne
        refine ⟨[], s, .nil s, by simp, hwfS, hA, ?_, hEx, hAtk, hSp, hTy, hDu, hSG, hLG, hFG, hF, hEP, hSt, hT, hB,
                hHa, hMa, hRe, hIn, hRp⟩
        intro w hw0
        have : w ∉ R := by rw [hRne]; simp
        simp only [R, Finset.mem_filter, hA, hw0, true_and, not_not] at this
        exact this

/-- **Subphases 4.2 & 4.4 Realizer (`realize_exiles`)**:
Execute `.exile` for every minion in `E_ex ⊆ s.fAlive`, leaving all other fields untouched. -/
theorem realize_exiles {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (E_ex : Finset (FUnit U S)) :
    ∀ (s : FullTurnSt U E S H T),
      E_ex ⊆ s.fAlive →
      (E_ex.Nonempty → I.allowExile = true) →
      (∀ w ∈ E_ex, fIsMinion I s w = true) →
      ∃ acts : List (FullAct U E S H T),
        FullExec I s acts { s with fAlive := s.fAlive \ E_ex } ∧
        (∀ a ∈ acts, IsPCBExileAct a) ∧
        (∀ a ∈ acts, ∀ w, a = .exile w → w ∈ E_ex) := by
  induction E_ex using Finset.induction with
  | empty =>
    intro s _ _ _
    refine ⟨[], ?_, by simp, by simp⟩
    have : { s with fAlive := s.fAlive \ ∅ } = s := by simp
    rw [this]; exact .nil s
  | @insert w rest hw_nmem ih =>
    intro s hsub hall hmin
    have hwA : w ∈ s.fAlive := hsub (Finset.mem_insert_self w rest)
    have hallow : I.allowExile = true := hall ⟨w, Finset.mem_insert_self w rest⟩
    have hmw : fIsMinion I s w = true := hmin w (Finset.mem_insert_self w rest)
    have hen : enabled I s (.exile w) := ⟨hallow, hwA, hmw⟩
    set s1 := apply I s (.exile w)
    have hsub1 : rest ⊆ s1.fAlive := by
      intro v hv
      simp only [s1, apply, Finset.mem_erase]
      exact ⟨fun hEq => hw_nmem (hEq ▸ hv), hsub (Finset.mem_insert_of_mem hv)⟩
    obtain ⟨acts', hex', his', hmem'⟩ := ih s1 hsub1 (fun _ => hallow)
      (fun v hv => hmin v (Finset.mem_insert_of_mem hv))
    have hstEq : { s1 with fAlive := s1.fAlive \ rest } = { s with fAlive := s.fAlive \ insert w rest } := by
      simp only [s1, apply]
      congr 1
      ext v
      simp only [Finset.mem_sdiff, Finset.mem_erase, Finset.mem_insert]
      tauto
    rw [hstEq] at hex'
    refine ⟨.exile w :: acts', .cons hen hex', ?_, ?_⟩
    · intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; trivial; exact his' a ha'
    · intro a ha v hv
      rcases List.mem_cons.mp ha with rfl | ha'
      · cases hv; exact Finset.mem_insert_self w rest
      · exact Finset.mem_insert_of_mem (hmem' a ha' v hv)

/-- Helper: `WellFormedPos` is preserved when erasing units from `fAlive`. -/
theorem wellFormedPos_sdiff_fAlive {U E S H T : Type}
    [DecidableEq U] [DecidableEq S] [DecidableEq E] [DecidableEq H]
    {s : FullTurnSt U E S H T} (hwf : WellFormedPos s) (E_ex : Finset (FUnit U S)) :
    WellFormedPos { s with fAlive := s.fAlive \ E_ex } :=
  ⟨fun w₁ h₁ w₂ h₂ hEq => hwf.1 w₁ (Finset.mem_sdiff.mp h₁).1 w₂ (Finset.mem_sdiff.mp h₂).1 hEq,
   hwf.2.1,
   fun w hw e hk => hwf.2.2 w (Finset.mem_sdiff.mp hw).1 e hk⟩

/-- Helper: execute `.castSpawnGrant` for a finite set of distinct minion anchors `A`, updating
`fSpawnGrant := s.fSpawnGrant ∪ A` and consuming `A.card` from `b.spawnGrant`. -/
theorem realize_spawn_grants {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (A : Finset (FUnit U S)) :
    ∀ (s : FullTurnSt U E S H T) (b : Cat3Budget),
      A ⊆ s.fAlive →
      (∀ a ∈ A, fIsMinion I s a = true) →
      A.card ≤ b.spawnGrant →
      PCBHandCovers s b →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T),
        FullExec I s acts s' ∧
        (∀ a ∈ acts, IsPCBSpawnAct a ∧ ∀ al, pcbSpawnSlotFresh al a) ∧
        pcbCountSpell .spawn acts = A.card ∧
        pcbCountSpell .lesser_spawn acts = 0 ∧
        pcbCountSpell .farspawn acts = 0 ∧
        pcbCountSpell .raise_zombie acts = 0 ∧
        PCBHandCovers s' { b with spawnGrant := b.spawnGrant - A.card } ∧
        s' = { s with fSpawnGrant := s.fSpawnGrant ∪ A, hand := s'.hand, mana := s'.mana } := by
  induction A using Finset.induction with
  | empty =>
    intro s b _ _ _ hcov
    exact ⟨[], s, .nil s, by simp, rfl, rfl, rfl, rfl, by simpa using hcov, by simp⟩
  | @insert a rest ha_nmem ih =>
    intro s b hsub hmin hle hcov
    have hpos : 0 < b.spawnGrant := by rw [Finset.card_insert_of_notMem ha_nmem] at hle; omega
    let b1 : Cat3Budget := { b with spawnGrant := b.spawnGrant - 1 }
    have hcards : SpellId.spawn ::ₘ b1.cardMultiset = b.cardMultiset := by
      unfold Cat3Budget.cardMultiset b1
      have hrep : SpellId.spawn ::ₘ Multiset.replicate (b.spawnGrant - 1) .spawn =
          Multiset.replicate b.spawnGrant .spawn := by
        conv_rhs => rw [← Nat.sub_add_cancel hpos, Multiset.replicate_succ]
      dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
    have hphi : b1.maxPhiDrop + (if SpellId.spawn.isCantrip then 0 else 1) = b.maxPhiDrop := by
      simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
    obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcov rfl hcards hphi
    have hen : enabled I s (.castSpawnGrant a) :=
      ⟨hsub (Finset.mem_insert_self a rest), hmin a (Finset.mem_insert_self a rest), hpay⟩
    set s1 := apply I s (.castSpawnGrant a)
    have hle1 : rest.card ≤ b1.spawnGrant := by
      rw [Finset.card_insert_of_notMem ha_nmem] at hle; simp only [b1]; omega
    obtain ⟨acts', s', hex', his', hcs, hcl, hcf, hcr, hcov', hs'⟩ :=
      ih s1 b1 (fun x hx => hsub (Finset.mem_insert_of_mem hx))
        (fun x hx => hmin x (Finset.mem_insert_of_mem hx)) hle1 hcov1
    have hb_eq : { b1 with spawnGrant := b1.spawnGrant - rest.card } =
        { b with spawnGrant := b.spawnGrant - (insert a rest).card } := by
      rw [Finset.card_insert_of_notMem ha_nmem]; simp only [b1]; congr 1; omega
    rw [hb_eq] at hcov'
    refine ⟨.castSpawnGrant a :: acts', s', .cons hen hex',
            by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ⟨trivial, fun _ => trivial⟩; exact his' x hx',
            by simp [pcbCountSpell, hcs, Finset.card_insert_of_notMem ha_nmem, Nat.add_comm],
            by simp [pcbCountSpell, hcl], by simp [pcbCountSpell, hcf], by simp [pcbCountSpell, hcr],
            hcov', ?_⟩
    rw [hs']
    simp only [s1, apply, chargeSpell, hcov.1, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    congr 1
    ext x; simp [Finset.mem_union, Finset.mem_insert, or_comm]

set_option maxHeartbeats 1200000 in
/-- **Subphase 4.3 Realizer (`realize_spawns`)**:
Execute all spawns in `W.spawns` from post-early-exile state `s_ex1` in 5 clean batches
(`native`, `lesserSpawn`, `farspawn`/`raiseZombieFar`, `raiseZombie`, `spawnSpell`), consuming
exact Cat 3b spell counts within `b` and preserving `PCBHandCovers` and `WellFormedPos`! -/
theorem realize_spawns {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b : Cat3Budget) (part : Finset (H × T))
    (W : UnifiedGraphWitness I s_cs b part)
    (s_ex1 : FullTurnSt U E S H T)
    (hclean : PCBCleanEntry I s_cs)
    (hcov : PCBHandCovers s_ex1 b)
    (hwf : WellFormedPos s_ex1)
    (hAlive : s_ex1.fAlive = s_cs.fAlive \ s_cs.fAlive.filter (fun w => W.op w = .exile ∧ W.exileEarly w = true))
    (hPos : ∀ w ∈ s_ex1.fAlive, s_ex1.fPos w = W.walkHex w)
    (hEx : s_ex1.fExhausted = s_cs.fExhausted)
    (hAtk : s_ex1.fAttacked = s_cs.fAttacked)
    (hTy : s_ex1.fType = s_cs.fType)
    (hDu : s_ex1.fDur = s_cs.fDur)
    (hSG : s_ex1.fSpawnGrant = s_cs.fSpawnGrant)
    (hLG : s_ex1.fLesserGrant = s_cs.fLesserGrant)
    (hFG : s_ex1.fFarGrant = s_cs.fFarGrant)
    (hF : s_ex1.eFate = s_cs.eFate)
    (hEP : s_ex1.ePos = s_cs.ePos)
    (hT : s_ex1.terrains = s_cs.terrains)
    (hB : s_ex1.blockades = s_cs.blockades)
    (hRe : s_ex1.reinf = s_cs.reinf) :
    ∃ (acts_sp : List (FullAct U E S H T)) (s_sp : FullTurnSt U E S H T) (b_rem : Cat3Budget),
      FullExec I s_ex1 acts_sp s_sp ∧
      (∀ a ∈ acts_sp, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a) ∧
      WellFormedPos s_sp ∧
      b_rem.reposition = b.reposition ∧
      b_rem.retreat = b.retreat ∧
      b_rem.portal = b.portal ∧
      PCBHandCovers s_sp b_rem ∧
      pcbCountSpell .spawn acts_sp ≤ b.spawnGrant ∧
      pcbCountSpell .lesser_spawn acts_sp ≤ b.lesserSpawn ∧
      pcbCountSpell .farspawn acts_sp ≤ b.farspawn ∧
      pcbCountSpell .raise_zombie acts_sp ≤ b.raiseZombie ∧
      s_sp.fAlive = s_ex1.fAlive ∪ W.spawns.image (fun r => Sum.inr r.slot) ∧
      (∀ w ∈ s_ex1.fAlive, s_sp.fPos w = W.walkHex w ∧ s_sp.fType w = s_cs.fType w ∧
        s_sp.fDur w = s_cs.fDur w ∧ (w ∈ s_sp.fExhausted ↔ w ∈ s_cs.fExhausted)) ∧
      (∀ r ∈ W.spawns, s_sp.fPos (Sum.inr r.slot) = r.spawnHex ∧
        s_sp.fType (Sum.inr r.slot) = r.utype ∧
        s_sp.fDur (Sum.inr r.slot) = FriendlyDurs.empty ∧
        Sum.inr r.slot ∈ s_sp.fExhausted) ∧
      s_sp.fAttacked = s_cs.fAttacked ∧
      s_sp.fSpawnGrant = s_cs.fSpawnGrant ∪ (W.spawns.filter (fun r => r.mode = .spawnSpell)).image SpawnRecord.anchor ∧
      s_sp.eFate = s_cs.eFate ∧
      s_sp.ePos = s_cs.ePos ∧
      s_sp.terrains = s_cs.terrains ∧
      s_sp.blockades = s_cs.blockades := by
  -- Step A: Execute a general subset `S_sub ⊆ W.spawns` one spawn at a time AFTER `.spawnSpell`
  -- grants have been applied (Wait: run non-`spawnSpell` first, THEN grants + `spawnSpell`!).
  -- Define a single-spawn execution helper for any `r ∈ W.spawns` given that `r.mode = .spawnSpell → r.anchor ∈ s.fSpawnGrant`
  -- and all non-`spawnSpell` grants start at 0!
  let execOne : ∀ (s : FullTurnSt U E S H T) (b_cur : Cat3Budget) (done : Finset (SpawnRecord S H T (FUnit U S)))
      (r : SpawnRecord S H T (FUnit U S)),
      done ⊆ W.spawns → r ∈ W.spawns → r ∉ done →
      WellFormedPos s →
      PCBHandCovers s b_cur →
      s.fAlive = s_ex1.fAlive ∪ done.image (fun x => Sum.inr x.slot) →
      (∀ w ∈ s_ex1.fAlive, s.fPos w = W.walkHex w ∧ s.fType w = s_cs.fType w ∧
        s.fDur w = s_cs.fDur w ∧ (w ∈ s.fExhausted ↔ w ∈ s_cs.fExhausted)) →
      (∀ x ∈ done, s.fPos (Sum.inr x.slot) = x.spawnHex ∧ s.fType (Sum.inr x.slot) = x.utype ∧
        s.fDur (Sum.inr x.slot) = FriendlyDurs.empty ∧ Sum.inr x.slot ∈ s.fExhausted) →
      s.fAttacked = s_cs.fAttacked →
      (∀ w, s.fLesserGrant w = 0) →
      (∀ w, s.fFarGrant w = 0) →
      (r.mode = .spawnSpell → r.anchor ∈ s.fSpawnGrant) →
      (r.mode ≠ .spawnSpell → s.fSpawnGrant = s_cs.fSpawnGrant) →
      (r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar → r.utype ∈ s.reinf) →
      (r.mode = .lesserSpawn → 0 < b_cur.lesserSpawn) →
      (r.mode = .farspawn ∨ r.mode = .raiseZombieFar → 0 < b_cur.farspawn) →
      (r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar → 0 < b_cur.raiseZombie) →
      s.eFate = s_cs.eFate → s.ePos = s_cs.ePos →
      s.terrains = s_cs.terrains → s.blockades = s_cs.blockades →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T) (b' : Cat3Budget),
        FullExec I s acts s' ∧
        (∀ a ∈ acts, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a) ∧
        WellFormedPos s' ∧
        PCBHandCovers s' b' ∧
        b'.reposition = b_cur.reposition ∧ b'.retreat = b_cur.retreat ∧
        b'.portal = b_cur.portal ∧ b'.spawnGrant = b_cur.spawnGrant ∧
        b'.lesserSpawn + pcbCountSpell .lesser_spawn acts = b_cur.lesserSpawn ∧
        b'.farspawn + pcbCountSpell .farspawn acts = b_cur.farspawn ∧
        b'.raiseZombie + pcbCountSpell .raise_zombie acts = b_cur.raiseZombie ∧
        pcbCountSpell .lesser_spawn acts ≤ (if r.mode = .lesserSpawn then 1 else 0) ∧
        pcbCountSpell .farspawn acts ≤ (if r.mode = .farspawn ∨ r.mode = .raiseZombieFar then 1 else 0) ∧
        pcbCountSpell .raise_zombie acts ≤ (if r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar then 1 else 0) ∧
        pcbCountSpell .spawn acts = 0 ∧
        s'.fAlive = s_ex1.fAlive ∪ (insert r done).image (fun x => Sum.inr x.slot) ∧
        (∀ w ∈ s_ex1.fAlive, s'.fPos w = W.walkHex w ∧ s'.fType w = s_cs.fType w ∧
          s'.fDur w = s_cs.fDur w ∧ (w ∈ s'.fExhausted ↔ w ∈ s_cs.fExhausted)) ∧
        (∀ x ∈ insert r done, s'.fPos (Sum.inr x.slot) = x.spawnHex ∧ s'.fType (Sum.inr x.slot) = x.utype ∧
          s'.fDur (Sum.inr x.slot) = FriendlyDurs.empty ∧ Sum.inr x.slot ∈ s'.fExhausted) ∧
        s'.fAttacked = s_cs.fAttacked ∧
        s'.fSpawnGrant = s.fSpawnGrant ∧
        (∀ w, s'.fLesserGrant w = 0) ∧
        (∀ w, s'.fFarGrant w = 0) ∧
        s'.reinf = (if r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar then s.reinf.erase r.utype else s.reinf) ∧
        s'.eFate = s_cs.eFate ∧ s'.ePos = s_cs.ePos ∧
        s'.terrains = s_cs.terrains ∧ s'.blockades = s_cs.blockades := by
    intro s b_cur done r hdone_sub hr hr_nmem hwfS hcovS hAl hExKeep hDoneKeep hAtkS hL0 hF0 hSGsp hSGnon hReR hbL hbF hbR hFS hEPS hTS hBS
    have hrv := W.spawns_valid r hr
    have hslot_nmem : Sum.inr r.slot ∉ s.fAlive := by
      rw [hAl, Finset.mem_union, not_or]
      refine ⟨fun h => hrv.1 (hAlive ▸ h |> Finset.mem_sdiff.mp |>.1), ?_⟩
      simp only [Finset.mem_image, not_exists, not_and]
      intro x hx hEq
      have hsr : x.slot = r.slot := Sum.inr.inj hEq
      have hxr : x = r := W.spawns_slot_inj x (hdone_sub hx) r hr hsr
      exact hr_nmem (hxr ▸ hx)
    have hanc_ex1 : r.anchor ∈ s_ex1.fAlive := by
      rw [hAlive, Finset.mem_sdiff, Finset.mem_filter]
      exact ⟨hrv.2.1, fun h => hrv.2.2.2.1 h.2⟩
    have hanc_al : r.anchor ∈ s.fAlive := hAl ▸ Finset.mem_union_left _ hanc_ex1
    have hanc_info := hExKeep r.anchor hanc_ex1
    have hanc_nex : r.anchor ∉ s.fExhausted := fun h => hrv.2.2.1 (hanc_info.2.2.2.mp h)
    have hunocc : ¬ isOccupied s r.spawnHex := by
      rintro (⟨w, hwA, hwP⟩ | ⟨e, hke, heP⟩)
      · rw [hAl, Finset.mem_union] at hwA
        rcases hwA with hw1 | hwD
        · have hwPos : s.fPos w = W.walkHex w := (hExKeep w hw1).1
          have hw_cs : w ∈ s_cs.fAlive := (Finset.mem_sdiff.mp (hAlive ▸ hw1)).1
          have hnoex : ¬ (W.op w = .exile ∧ W.exileEarly w = true) := by
            intro h; have := (Finset.mem_sdiff.mp (hAlive ▸ hw1)).2
            exact this (Finset.mem_filter.mpr ⟨hw_cs, h⟩)
          exact hnoex (hrv.2.2.2.2.2.2.1 w hw_cs (hwP.symm.trans hwPos))
        · rcases Finset.mem_image.mp hwD with ⟨x, hx, rfl⟩
          have hxPos : s.fPos (Sum.inr x.slot) = x.spawnHex := (hDoneKeep x hx).1
          have hxr : x = r := W.spawns_spawnHex_inj x (hdone_sub hx) r hr (hxPos.symm.trans hwP)
          exact hr_nmem (hxr ▸ hx)
      · exact hrv.2.2.2.2.2.1 e (hFS ▸ hke) (heP.symm.trans (by rw [hEPS]))
    have hEnter : canEnterHex (I.typeStats r.utype) I.water s.terrains s.blockades r.spawnHex := by
      simpa [hTS, hBS] using hrv.2.2.2.2.1
    have hban : fBannerCount I s r.anchor = fBannerCount I s_cs r.anchor := by
      simp [fBannerCount, hanc_info.2.2.1, hL0 r.anchor, hF0 r.anchor, hclean.2.2.2.1 r.anchor, hclean.2.2.2.2.1 r.anchor]
    have hmin_anc : fIsMinion I s r.anchor = fIsMinion I s_cs r.anchor := by
      simp [fIsMinion, hanc_info.2.1]
    have hne_slot : ∀ w ∈ s_ex1.fAlive, w ≠ Sum.inr r.slot := by
      intro w hw hEq; subst hEq; exact hslot_nmem (hAl ▸ Finset.mem_union_left _ hw)
    have hne_done : ∀ x ∈ done, Sum.inr x.slot ≠ (Sum.inr r.slot : FUnit U S) := by
      intro x hx hEq
      exact hr_nmem (W.spawns_slot_inj x (hdone_sub hx) r hr (Sum.inr.inj hEq) ▸ hx)
    -- Helper to show `WellFormedPos` after inserting `Sum.inr r.slot` at `r.spawnHex`:
    have hwf_ins : ∀ s_base : FullTurnSt U E S H T,
        WellFormedPos s_base →
        ¬ isOccupied s_base r.spawnHex →
        (∀ e, s_base.eFate e = .keep → r.spawnHex ≠ s_base.ePos e) →
        ∀ s_new : FullTurnSt U E S H T,
          s_new.fAlive = insert (Sum.inr r.slot) s_base.fAlive →
          s_new.fPos = Function.update s_base.fPos (Sum.inr r.slot) r.spawnHex →
          s_new.eFate = s_base.eFate →
          s_new.ePos = s_base.ePos →
          WellFormedPos s_new := by
      intro sb hwfB hunB hneE sn hAn hPn hFn hEPn
      refine ⟨?_, by simpa [hFn, hEPn] using hwfB.2.1, ?_⟩
      · intro w₁ h1 w₂ h2 hEq
        rw [hAn, Finset.mem_insert] at h1 h2; rw [hPn] at hEq
        rcases h1 with rfl | h1' <;> rcases h2 with rfl | h2'
        · rfl
        · by_cases hwe : w₂ = Sum.inr r.slot
          · exact hwe.symm
          · simp only [Function.update_self, Function.update_of_ne hwe] at hEq
            exact absurd (Or.inl ⟨w₂, h2', hEq.symm⟩) hunB
        · by_cases hwe : w₁ = Sum.inr r.slot
          · exact hwe
          · simp only [Function.update_self, Function.update_of_ne hwe] at hEq
            exact absurd (Or.inl ⟨w₁, h1', hEq⟩) hunB
        · by_cases h1e : w₁ = Sum.inr r.slot <;> by_cases h2e : w₂ = Sum.inr r.slot
          · exact h1e.trans h2e.symm
          · subst h1e; simp only [Function.update_self, Function.update_of_ne h2e] at hEq
            exact absurd (Or.inl ⟨w₂, h2', hEq.symm⟩) hunB
          · subst h2e; simp only [Function.update_self, Function.update_of_ne h1e] at hEq
            exact absurd (Or.inl ⟨w₁, h1', hEq⟩) hunB
          · simp only [Function.update_of_ne h1e, Function.update_of_ne h2e] at hEq
            exact hwfB.1 w₁ h1' w₂ h2' hEq
      · intro w hw e hke
        rw [hAn, Finset.mem_insert] at hw; rw [hPn, hEPn]; rw [hFn] at hke
        rcases hw with rfl | hw'
        · simp only [Function.update_self]; exact hneE e hke
        · by_cases hwe : w = Sum.inr r.slot
          · subst hwe; simp only [Function.update_self]; exact hneE e hke
          · simp only [Function.update_of_ne hwe]; exact hwfB.2.2 w hw' e hke
    -- Case split on `r.mode`!
    cases hmode : r.mode with
    | native =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hsp_stat : (fStats I s r.anchor).spawn = true := by
        simpa [fStats, hanc_info.2.1, hanc_info.2.2.1, hSGnon (by simp [hmode])] using hmd.1
      have hadj : I.adj (s.fPos r.anchor) r.spawnHex = true := by rw [hanc_info.1]; exact hmd.2
      have hre_mem : r.utype ∈ s.reinf := hReR (by simp [hmode])
      have hen : enabled I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor) :=
        ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inl ⟨hsp_stat, hadj⟩⟩
      set s' := apply I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
      refine ⟨[.spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b_cur, .cons hen (.nil _),
              by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
              hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                (by simp [s', apply]) (by simp [s', apply])
                (by simp [s', apply]) (by simp [s', apply]),
              by simpa [PCBHandCovers, s', apply] using hcovS,
              rfl, rfl, rfl, rfl, by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell],
              by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
              by simp only [s', apply, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
              ?_, ?_, by simp [s', apply, hAtkS],
              by simp [s', apply],
              by intro w; simp [s', apply, hsp_stat, hadj, hL0],
              by intro w; simp [s', apply, hsp_stat, hadj, hF0],
              by simp [s', apply],
              by simp [s', apply, hFS],
              by simp [s', apply, hEPS],
              by simp [s', apply, hTS],
              by simp [s', apply, hBS]⟩
      · intro w hw
        have hne := hne_slot w hw
        have hi := hExKeep w hw
        simp [s', apply, hne, hi]
      · intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hx'
        · simp [s', apply]
        · have hne := hne_done x hx'
          have hi := hDoneKeep x hx'
          simp [s', apply, Function.update_of_ne hne, hi]
    | spawnSpell =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hsp_stat : (fStats I s r.anchor).spawn = true := by
        simp [fStats, effectiveFriendlyStats, hSGsp hmode]
      have hadj : I.adj (s.fPos r.anchor) r.spawnHex = true := by rw [hanc_info.1]; exact hmd.2
      have hre_mem : r.utype ∈ s.reinf := hReR (by simp [hmode])
      have hen : enabled I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor) :=
        ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inl ⟨hsp_stat, hadj⟩⟩
      set s' := apply I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
      refine ⟨[.spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b_cur, .cons hen (.nil _),
              by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
              hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                (by simp [s', apply]) (by simp [s', apply])
                (by simp [s', apply]) (by simp [s', apply]),
              by simpa [PCBHandCovers, s', apply] using hcovS,
              rfl, rfl, rfl, rfl, by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell],
              by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
              by simp only [s', apply, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
              ?_, ?_, by simp [s', apply, hAtkS],
              by simp [s', apply],
              by intro w; simp [s', apply, hsp_stat, hadj, hL0],
              by intro w; simp [s', apply, hsp_stat, hadj, hF0],
              by simp [s', apply],
              by simp [s', apply, hFS],
              by simp [s', apply, hEPS],
              by simp [s', apply, hTS],
              by simp [s', apply, hBS]⟩
      · intro w hw
        have hne := hne_slot w hw; have hi := hExKeep w hw
        simp [s', apply, hne, hi]
      · intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hx'
        · simp [s', apply]
        · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
          simp [s', apply, Function.update_of_ne hne, hi]
    | lesserSpawn =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hadj : I.adj (s.fPos r.anchor) r.spawnHex = true := by rw [hanc_info.1]; exact hmd.2.2
      have hre_mem : r.utype ∈ s.reinf := hReR (by simp [hmode])
      by_cases hnat0 : (fStats I s r.anchor).spawn = true
      · -- Anchor already has native `spawn` → spawn directly without spending `lesser_spawn`!
        have hen : enabled I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor) :=
          ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inl ⟨hnat0, hadj⟩⟩
        set s' := apply I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
        refine ⟨[.spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b_cur, .cons hen (.nil _),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', apply]) (by simp [s', apply])
                  (by simp [s', apply]) (by simp [s', apply]),
                by simpa [PCBHandCovers, s', apply] using hcovS,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell],
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', apply, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', apply, hAtkS],
                by simp [s', apply],
                by intro w; simp [s', apply, hnat0, hadj, hL0],
                by intro w; simp [s', apply, hnat0, hadj, hF0],
                by simp [s', apply],
                by simp [s', apply, hFS],
                by simp [s', apply, hEPS],
                by simp [s', apply, hTS],
                by simp [s', apply, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', apply, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', apply]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', apply, Function.update_of_ne hne, hi]
      · -- Cast `lesser_spawn`, then immediately `spawnUnit` (grant goes `0 → 1 → 0`)!
        have hposL : 0 < b_cur.lesserSpawn := hbL hmode
        let b1 : Cat3Budget := { b_cur with lesserSpawn := b_cur.lesserSpawn - 1 }
        have hcards : SpellId.lesser_spawn ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.lesser_spawn ::ₘ Multiset.replicate (b_cur.lesserSpawn - 1) .lesser_spawn =
              Multiset.replicate b_cur.lesserSpawn .lesser_spawn := by
            conv_rhs => rw [← Nat.sub_add_cancel hposL, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
        have hphi : b1.maxPhiDrop + (if SpellId.lesser_spawn.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip]
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hen1 : enabled I s (.castLesserSpawn r.anchor) :=
          ⟨hanc_al, hmin_anc ▸ hmd.1, hanc_nex, hban ▸ hmd.2.1, hpay⟩
        set s1 := apply I s (.castLesserSpawn r.anchor)
        have hen2 : enabled I s1 (.spawnUnit r.slot r.utype r.spawnHex r.anchor) := by
          refine ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inr (Or.inl ⟨?_, hadj⟩)⟩
          simp [s1, apply, chargeSpell, hL0]
        set s' := apply I s1 (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
        have hnat_s1 : (fStats I s1 r.anchor).spawn = false := Bool.eq_false_iff.mpr hnat0
        have hpos_s1 : s1.fPos r.anchor = s.fPos r.anchor := rfl
        have hL_s1 : s1.fLesserGrant r.anchor = 1 := by simp [s1, apply, chargeSpell, hL0]
        refine ⟨[.castLesserSpawn r.anchor, .spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b1,
                .cons hen1 (.cons hen2 (.nil _)),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell])
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell]),
                by simpa [PCBHandCovers, s', s1, apply] using hcov1,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell, b1]; omega, by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1],
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', s1, apply, chargeSpell, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', s1, apply, chargeSpell, hAtkS],
                by simp [s', s1, apply, chargeSpell],
                ?_, ?_,
                by simp [s', s1, apply, chargeSpell],
                by simp [s', s1, apply, chargeSpell, hFS],
                by simp [s', s1, apply, chargeSpell, hEPS],
                by simp [s', s1, apply, chargeSpell, hTS],
                by simp [s', s1, apply, chargeSpell, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', s1, apply, chargeSpell, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', s1, apply, chargeSpell]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', s1, apply, chargeSpell, Function.update_of_ne hne, hi]
        · intro w
          simp only [s', apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant,
            hnat_s1, hpos_s1, hL_s1, hadj, Bool.false_and, Bool.not_false,
            Nat.zero_lt_one, decide_true, Bool.and_self, ↓reduceIte]
          by_cases hw : w = r.anchor
          · subst hw; simp [Function.update_self]
          · simp [Function.update_of_ne hw, s1, apply, chargeSpell, hL0]
        · intro w
          simp only [s', apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant, noteAction_fFarGrant,
            hnat_s1, hpos_s1, hL_s1, hadj, Bool.false_and, Bool.not_false,
            Nat.zero_lt_one, decide_true, Bool.and_self, Bool.not_true, Bool.and_false,
            Bool.false_eq_true, ↓reduceIte]
          exact hF0 w
    | farspawn =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hre_mem : r.utype ∈ s.reinf := hReR (by simp [hmode])
      have hrng : I.adj (s.fPos r.anchor) r.spawnHex = true ∨ I.dist2 (s.fPos r.anchor) r.spawnHex = true := by
        rw [hanc_info.1]; exact hmd.2
      by_cases hnat0 : (fStats I s r.anchor).spawn = true ∧ I.adj (s.fPos r.anchor) r.spawnHex = true
      · have hen : enabled I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor) :=
          ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inl hnat0⟩
        set s' := apply I s (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
        refine ⟨[.spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b_cur, .cons hen (.nil _),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', apply]) (by simp [s', apply])
                  (by simp [s', apply]) (by simp [s', apply]),
                by simpa [PCBHandCovers, s', apply] using hcovS,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell],
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', apply, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', apply, hAtkS],
                by simp [s', apply],
                by intro w; simp [s', apply, hnat0.1, hnat0.2, hL0],
                by intro w; simp [s', apply, hnat0.1, hnat0.2, hF0],
                by simp [s', apply],
                by simp [s', apply, hFS],
                by simp [s', apply, hEPS],
                by simp [s', apply, hTS],
                by simp [s', apply, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', apply, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', apply]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', apply, Function.update_of_ne hne, hi]
      · have hposF : 0 < b_cur.farspawn := hbF (Or.inl hmode)
        let b1 : Cat3Budget := { b_cur with farspawn := b_cur.farspawn - 1 }
        have hcards : SpellId.farspawn ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.farspawn ::ₘ Multiset.replicate (b_cur.farspawn - 1) .farspawn =
              Multiset.replicate b_cur.farspawn .farspawn := by
            conv_rhs => rw [← Nat.sub_add_cancel hposF, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
        have hphi : b1.maxPhiDrop + (if SpellId.farspawn.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hen1 : enabled I s (.castFarspawn r.anchor) :=
          ⟨hanc_al, hanc_nex, hban ▸ hmd.1, hpay⟩
        set s1 := apply I s (.castFarspawn r.anchor)
        have hen2 : enabled I s1 (.spawnUnit r.slot r.utype r.spawnHex r.anchor) := by
          refine ⟨hslot_nmem, hre_mem, hunocc, hEnter, hanc_al, hanc_nex, Or.inr (Or.inr ⟨?_, hrng⟩)⟩
          simp [s1, apply, chargeSpell, hF0]
        set s' := apply I s1 (.spawnUnit r.slot r.utype r.spawnHex r.anchor)
        have hnat_s1 : ((fStats I s1 r.anchor).spawn && I.adj (s1.fPos r.anchor) r.spawnHex) = false := by
          change ((fStats I s r.anchor).spawn && I.adj (s.fPos r.anchor) r.spawnHex) = false
          rw [Bool.and_eq_false_iff]; by_cases h1 : (fStats I s r.anchor).spawn = true
          · right; exact Bool.eq_false_iff.mpr (fun h2 => hnat0 ⟨h1, h2⟩)
          · left; exact Bool.eq_false_iff.mpr h1
        have hL_s1 : s1.fLesserGrant r.anchor = 0 := hL0 r.anchor
        have hF_s1 : s1.fFarGrant r.anchor = 1 := by simp [s1, apply, chargeSpell, hF0]
        refine ⟨[.castFarspawn r.anchor, .spawnUnit r.slot r.utype r.spawnHex r.anchor], s', b1,
                .cons hen1 (.cons hen2 (.nil _)),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell])
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell]),
                by simpa [PCBHandCovers, s', s1, apply] using hcov1,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1]; omega, by simp [pcbCountSpell, b1],
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', s1, apply, chargeSpell, noteAction_fAlive, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', s1, apply, chargeSpell, hAtkS],
                by simp [s', s1, apply, chargeSpell],
                ?_, ?_,
                by simp [s', s1, apply, chargeSpell],
                by simp [s', s1, apply, chargeSpell, hFS],
                by simp [s', s1, apply, chargeSpell, hEPS],
                by simp [s', s1, apply, chargeSpell, hTS],
                by simp [s', s1, apply, chargeSpell, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', s1, apply, chargeSpell, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', s1, apply, chargeSpell]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', s1, apply, chargeSpell, Function.update_of_ne hne, hi]
        · intro w
          simp only [s', apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant,
            hnat_s1, hL_s1, lt_self_iff_false, decide_false, Bool.and_false, Bool.false_and,
            Bool.false_eq_true, ↓reduceIte]
          exact hL0 w
        · intro w
          simp only [s', apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant, noteAction_fFarGrant,
            hnat_s1, hL_s1, lt_self_iff_false, decide_false, Bool.and_false, Bool.false_and,
            Bool.not_false, Bool.and_self, ↓reduceIte]
          by_cases hw : w = r.anchor
          · subst hw; simp [Function.update_self, hF_s1]
          · simp [Function.update_of_ne hw, s1, apply, chargeSpell, hF0]
    | raiseZombie =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hposR : 0 < b_cur.raiseZombie := hbR (Or.inl hmode)
      let b1 : Cat3Budget := { b_cur with raiseZombie := b_cur.raiseZombie - 1 }
      have hcards : SpellId.raise_zombie ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
        unfold Cat3Budget.cardMultiset b1
        have hrep : SpellId.raise_zombie ::ₘ Multiset.replicate (b_cur.raiseZombie - 1) .raise_zombie =
            Multiset.replicate b_cur.raiseZombie .raise_zombie := by
          conv_rhs => rw [← Nat.sub_add_cancel hposR, Multiset.replicate_succ]
        dsimp only; rw [← hrep]; simp only [Multiset.add_cons]
      have hphi : b1.maxPhiDrop + (if SpellId.raise_zombie.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
        simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
      obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
      have hadj : I.adj (s.fPos r.anchor) r.spawnHex = true := by rw [hanc_info.1]; exact hmd.2.2
      have hEnterZ : canEnterHex (I.typeStats I.zombieType) I.water s.terrains s.blockades r.spawnHex :=
        hmd.2.1 ▸ hEnter
      have hen : enabled I s (.castRaiseZombie r.anchor r.slot r.spawnHex) :=
        ⟨hslot_nmem, hanc_al, hmin_anc ▸ hmd.1, hanc_nex, Or.inl hadj, hunocc, hEnterZ, hpay⟩
      set s' := apply I s (.castRaiseZombie r.anchor r.slot r.spawnHex)
      refine ⟨[.castRaiseZombie r.anchor r.slot r.spawnHex], s', b1, .cons hen (.nil _),
              by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
              hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                (by simp [s', apply, chargeSpell]) (by simp [s', apply, chargeSpell])
                (by simp [s', apply, chargeSpell]) (by simp [s', apply, chargeSpell]),
              by simpa [PCBHandCovers, s', apply] using hcov1,
              rfl, rfl, rfl, rfl, by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1]; omega,
              by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
              by simp only [s', apply, noteAction_fAlive, chargeSpell, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
              ?_, ?_, by simp [s', apply, chargeSpell, hAtkS],
              by simp [s', apply, chargeSpell],
              by intro w; simp [s', apply, chargeSpell, hL0],
              by intro w; simp [s', apply, chargeSpell, hadj, hF0],
              by simp [s', apply, chargeSpell],
              by simp [s', apply, chargeSpell, hFS],
              by simp [s', apply, chargeSpell, hEPS],
              by simp [s', apply, chargeSpell, hTS],
              by simp [s', apply, chargeSpell, hBS]⟩
      · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
        simp [s', apply, chargeSpell, hne, hi]
      · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
        · simp [s', apply, hmd.2.1]
        · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
          simp [s', apply, chargeSpell, Function.update_of_ne hne, hi]
    | raiseZombieFar =>
      have hmd := hrv.2.2.2.2.2.2.2.1; rw [hmode] at hmd
      have hEnterZ : canEnterHex (I.typeStats I.zombieType) I.water s.terrains s.blockades r.spawnHex :=
        hmd.2.1 ▸ hEnter
      have hposR : 0 < b_cur.raiseZombie := hbR (Or.inr hmode)
      by_cases hadj : I.adj (s.fPos r.anchor) r.spawnHex = true
      · -- Already adjacent → cast `raise_zombie` directly without spending `farspawn`!
        let b1 : Cat3Budget := { b_cur with raiseZombie := b_cur.raiseZombie - 1 }
        have hcards : SpellId.raise_zombie ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.raise_zombie ::ₘ Multiset.replicate (b_cur.raiseZombie - 1) .raise_zombie =
              Multiset.replicate b_cur.raiseZombie .raise_zombie := by
            conv_rhs => rw [← Nat.sub_add_cancel hposR, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.add_cons]
        have hphi : b1.maxPhiDrop + (if SpellId.raise_zombie.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hen : enabled I s (.castRaiseZombie r.anchor r.slot r.spawnHex) :=
          ⟨hslot_nmem, hanc_al, hmin_anc ▸ hmd.1, hanc_nex, Or.inl hadj, hunocc, hEnterZ, hpay⟩
        set s' := apply I s (.castRaiseZombie r.anchor r.slot r.spawnHex)
        refine ⟨[.castRaiseZombie r.anchor r.slot r.spawnHex], s', b1, .cons hen (.nil _),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', apply, chargeSpell]) (by simp [s', apply, chargeSpell])
                  (by simp [s', apply, chargeSpell]) (by simp [s', apply, chargeSpell]),
                by simpa [PCBHandCovers, s', apply] using hcov1,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1], by simp [pcbCountSpell, b1]; omega,
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', apply, noteAction_fAlive, chargeSpell, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', apply, chargeSpell, hAtkS],
                by simp [s', apply, chargeSpell],
                by intro w; simp [s', apply, chargeSpell, hL0],
                by intro w; simp [s', apply, chargeSpell, hadj, hF0],
                by simp [s', apply, chargeSpell],
                by simp [s', apply, chargeSpell, hFS],
                by simp [s', apply, chargeSpell, hEPS],
                by simp [s', apply, chargeSpell, hTS],
                by simp [s', apply, chargeSpell, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', apply, chargeSpell, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', apply, hmd.2.1]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', apply, chargeSpell, Function.update_of_ne hne, hi]
      · -- Not adjacent → must be `dist2`, cast `farspawn` then `raise_zombie` (grant goes `0 → 1 → 0`)!
        have hdist2 : I.dist2 (s.fPos r.anchor) r.spawnHex = true := by
          rw [hanc_info.1]; exact hmd.2.2.2.resolve_left (by simpa [hanc_info.1] using hadj)
        have hposF : 0 < b_cur.farspawn := hbF (Or.inr hmode)
        let b1 : Cat3Budget := { b_cur with farspawn := b_cur.farspawn - 1 }
        have hcards1 : SpellId.farspawn ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.farspawn ::ₘ Multiset.replicate (b_cur.farspawn - 1) .farspawn =
              Multiset.replicate b_cur.farspawn .farspawn := by
            conv_rhs => rw [← Nat.sub_add_cancel hposF, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
        have hphi1 : b1.maxPhiDrop + (if SpellId.farspawn.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay1, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards1 hphi1
        have hen1 : enabled I s (.castFarspawn r.anchor) :=
          ⟨hanc_al, hanc_nex, hban ▸ hmd.2.2.1, hpay1⟩
        set s1 := apply I s (.castFarspawn r.anchor)
        have hposR1 : 0 < b1.raiseZombie := hposR
        let b2 : Cat3Budget := { b1 with raiseZombie := b1.raiseZombie - 1 }
        have hcards2 : SpellId.raise_zombie ::ₘ b2.cardMultiset = b1.cardMultiset := by
          unfold Cat3Budget.cardMultiset b2
          have hrep : SpellId.raise_zombie ::ₘ Multiset.replicate (b1.raiseZombie - 1) .raise_zombie =
              Multiset.replicate b1.raiseZombie .raise_zombie := by
            conv_rhs => rw [← Nat.sub_add_cancel hposR1, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.add_cons]
        have hphi2 : b2.maxPhiDrop + (if SpellId.raise_zombie.isCantrip then 0 else 1) = b1.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b2, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay2, hcov2⟩ := pcbHandCovers_pay (s := s1) (by simpa [PCBHandCovers, s1, apply] using hcov1) rfl hcards2 hphi2
        have hen2 : enabled I s1 (.castRaiseZombie r.anchor r.slot r.spawnHex) := by
          refine ⟨hslot_nmem, hanc_al, hmin_anc ▸ hmd.1, hanc_nex, Or.inr ⟨?_, hdist2⟩, hunocc, hEnterZ, hpay2⟩
          simp [s1, apply, chargeSpell, hF0]
        set s' := apply I s1 (.castRaiseZombie r.anchor r.slot r.spawnHex)
        have hadj_f1 : I.adj (s1.fPos r.anchor) r.spawnHex = false := Bool.eq_false_iff.mpr hadj
        have hF_s1 : s1.fFarGrant r.anchor = 1 := by simp [s1, apply, chargeSpell, hF0]
        refine ⟨[.castFarspawn r.anchor, .castRaiseZombie r.anchor r.slot r.spawnHex], s', b2,
                .cons hen1 (.cons hen2 (.nil _)),
                by simp [IsPCBSpawnAct, pcbSpawnSlotFresh, hrv.1],
                hwf_ins s hwfS hunocc (fun e hke => by simpa [hEPS] using hrv.2.2.2.2.2.1 e (hFS ▸ hke)) s'
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell])
                  (by simp [s', s1, apply, chargeSpell]) (by simp [s', s1, apply, chargeSpell]),
                by simpa [PCBHandCovers, s', apply] using hcov2,
                rfl, rfl, rfl, rfl, by simp [pcbCountSpell, b2, b1], by simp [pcbCountSpell, b2, b1]; omega,
                by simp [pcbCountSpell, b2, b1]; omega,
                by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
                by simp only [s', s1, apply, noteAction_fAlive, chargeSpell, hAl, Finset.image_insert]; ext x; simp [Finset.mem_union, Finset.mem_insert, or_left_comm],
                ?_, ?_, by simp [s', s1, apply, chargeSpell, hAtkS],
                by simp [s', s1, apply, chargeSpell],
                by intro w; simp [s', s1, apply, chargeSpell, hL0], ?_,
                by simp [s', s1, apply, chargeSpell],
                by simp [s', s1, apply, chargeSpell, hFS],
                by simp [s', s1, apply, chargeSpell, hEPS],
                by simp [s', s1, apply, chargeSpell, hTS],
                by simp [s', s1, apply, chargeSpell, hBS]⟩
        · intro w hw; have hne := hne_slot w hw; have hi := hExKeep w hw
          simp [s', s1, apply, chargeSpell, hne, hi]
        · intro x hx; rcases Finset.mem_insert.mp hx with rfl | hx'
          · simp [s', apply, hmd.2.1]
          · have hne := hne_done x hx'; have hi := hDoneKeep x hx'
            simp [s', s1, apply, chargeSpell, Function.update_of_ne hne, hi]
        · intro w
          simp only [s', apply, noteAction_fPos, noteAction_fFarGrant, chargeSpell, hadj_f1,
            Bool.not_false, ↓reduceIte]
          by_cases hw : w = r.anchor
          · subst hw; simp [Function.update_self, hF_s1]
          · simp [Function.update_of_ne hw, s1, apply, chargeSpell, hF0]
  -- Step B: Helper to run an arbitrary subset `todo ⊆ W.spawns` using `execOne` by `Finset.induction`.
  have execBatch : ∀ (todo : Finset (SpawnRecord S H T (FUnit U S)))
      (done : Finset (SpawnRecord S H T (FUnit U S)))
      (s : FullTurnSt U E S H T) (b_cur : Cat3Budget),
      todo ⊆ W.spawns → done ⊆ W.spawns → Disjoint todo done →
      WellFormedPos s → PCBHandCovers s b_cur →
      s.fAlive = s_ex1.fAlive ∪ done.image (fun x => Sum.inr x.slot) →
      (∀ w ∈ s_ex1.fAlive, s.fPos w = W.walkHex w ∧ s.fType w = s_cs.fType w ∧
        s.fDur w = s_cs.fDur w ∧ (w ∈ s.fExhausted ↔ w ∈ s_cs.fExhausted)) →
      (∀ x ∈ done, s.fPos (Sum.inr x.slot) = x.spawnHex ∧ s.fType (Sum.inr x.slot) = x.utype ∧
        s.fDur (Sum.inr x.slot) = FriendlyDurs.empty ∧ Sum.inr x.slot ∈ s.fExhausted) →
      s.fAttacked = s_cs.fAttacked →
      (∀ w, s.fLesserGrant w = 0) → (∀ w, s.fFarGrant w = 0) →
      (∀ r ∈ todo, r.mode = .spawnSpell → r.anchor ∈ s.fSpawnGrant) →
      (∀ r ∈ todo, r.mode ≠ .spawnSpell → s.fSpawnGrant = s_cs.fSpawnGrant) →
      ((todo.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s.reinf →
      (todo.filter (fun r => r.mode = .lesserSpawn)).card ≤ b_cur.lesserSpawn →
      (todo.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar)).card ≤ b_cur.farspawn →
      (todo.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar)).card ≤ b_cur.raiseZombie →
      s.eFate = s_cs.eFate → s.ePos = s_cs.ePos →
      s.terrains = s_cs.terrains → s.blockades = s_cs.blockades →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T) (b' : Cat3Budget),
        FullExec I s acts s' ∧ (∀ a ∈ acts, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a) ∧
        WellFormedPos s' ∧ PCBHandCovers s' b' ∧
        b'.reposition = b_cur.reposition ∧ b'.retreat = b_cur.retreat ∧
        b'.portal = b_cur.portal ∧ b'.spawnGrant = b_cur.spawnGrant ∧
        b'.lesserSpawn + pcbCountSpell .lesser_spawn acts = b_cur.lesserSpawn ∧
        b'.farspawn + pcbCountSpell .farspawn acts = b_cur.farspawn ∧
        b'.raiseZombie + pcbCountSpell .raise_zombie acts = b_cur.raiseZombie ∧
        pcbCountSpell .spawn acts = 0 ∧
        s'.fAlive = s_ex1.fAlive ∪ (todo ∪ done).image (fun x => Sum.inr x.slot) ∧
        (∀ w ∈ s_ex1.fAlive, s'.fPos w = W.walkHex w ∧ s'.fType w = s_cs.fType w ∧
          s'.fDur w = s_cs.fDur w ∧ (w ∈ s'.fExhausted ↔ w ∈ s_cs.fExhausted)) ∧
        (∀ x ∈ todo ∪ done, s'.fPos (Sum.inr x.slot) = x.spawnHex ∧ s'.fType (Sum.inr x.slot) = x.utype ∧
          s'.fDur (Sum.inr x.slot) = FriendlyDurs.empty ∧ Sum.inr x.slot ∈ s'.fExhausted) ∧
        s'.fAttacked = s_cs.fAttacked ∧
        s'.fSpawnGrant = s.fSpawnGrant ∧
        (∀ w, s'.fLesserGrant w = 0) ∧ (∀ w, s'.fFarGrant w = 0) ∧
        s'.reinf = s.reinf - ((todo.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ∧
        s'.eFate = s_cs.eFate ∧ s'.ePos = s_cs.ePos ∧
        s'.terrains = s_cs.terrains ∧ s'.blockades = s_cs.blockades := by
    intro todo
    induction todo using Finset.induction with
    | empty =>
      intro done s b_cur _ _ _ hwfS hcovS hAl hExK hDnK hAtkS hL0 hF0 _ _ _ _ _ _ hFS hEPS hTS hBS
      exact ⟨[], s, b_cur, .nil s, by simp, hwfS, hcovS, rfl, rfl, rfl, rfl,
             by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell], rfl,
             by simpa using hAl, hExK, by simpa using hDnK, hAtkS, rfl, hL0, hF0, by simp,
             hFS, hEPS, hTS, hBS⟩
    | @insert r rest hr_nmem ih =>
      intro done s b_cur hts hds hdisj hwfS hcovS hAl hExK hDnK hAtkS hL0 hF0 hSGsp hSGnon hReS hbL hbF hbR hFS hEPS hTS hBS
      have hrW : r ∈ W.spawns := hts (Finset.mem_insert_self r rest)
      have hr_ndone : r ∉ done := Finset.disjoint_left.mp hdisj (Finset.mem_insert_self r rest)
      have hre_r : r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar → r.utype ∈ s.reinf := by
        intro hnr
        have hmem_f : r ∈ (insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) :=
          Finset.mem_filter.mpr ⟨Finset.mem_insert_self r rest, hnr⟩
        have hmem_m : r.utype ∈ ((insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype :=
          Multiset.mem_map.mpr ⟨r, hmem_f, rfl⟩
        exact Multiset.subset_of_le hReS hmem_m
      have hposL : r.mode = .lesserSpawn → 0 < b_cur.lesserSpawn := by
        intro hm
        have hmem_f : r ∈ (insert r rest).filter (fun x => x.mode = .lesserSpawn) :=
          Finset.mem_filter.mpr ⟨Finset.mem_insert_self r rest, hm⟩
        have h1 : 1 ≤ ((insert r rest).filter (fun x => x.mode = .lesserSpawn)).card :=
          Finset.card_pos.mpr ⟨r, hmem_f⟩
        omega
      have hposF : r.mode = .farspawn ∨ r.mode = .raiseZombieFar → 0 < b_cur.farspawn := by
        intro hm
        have hmem_f : r ∈ (insert r rest).filter (fun x => x.mode = .farspawn ∨ x.mode = .raiseZombieFar) :=
          Finset.mem_filter.mpr ⟨Finset.mem_insert_self r rest, hm⟩
        have h1 : 1 ≤ ((insert r rest).filter (fun x => x.mode = .farspawn ∨ x.mode = .raiseZombieFar)).card :=
          Finset.card_pos.mpr ⟨r, hmem_f⟩
        omega
      have hposR : r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar → 0 < b_cur.raiseZombie := by
        intro hm
        have hmem_f : r ∈ (insert r rest).filter (fun x => x.mode = .raiseZombie ∨ x.mode = .raiseZombieFar) :=
          Finset.mem_filter.mpr ⟨Finset.mem_insert_self r rest, hm⟩
        have h1 : 1 ≤ ((insert r rest).filter (fun x => x.mode = .raiseZombie ∨ x.mode = .raiseZombieFar)).card :=
          Finset.card_pos.mpr ⟨r, hmem_f⟩
        omega
      obtain ⟨acts1, s1, b1, hex1, his1, hwf1, hcov1, hbr1, hbrt1, hbp1, hbsp1,
              hcL1, hcF1, hcR1, hleL1, hleF1, hleR1, hcS1,
              hAl1, hEx1, hDn1, hAtk1, hSG1, hL1, hF1, hRe1, hFS1, hEPS1, hTS1, hBS1⟩ :=
        execOne s b_cur done r hds hrW hr_ndone hwfS hcovS hAl hExK hDnK hAtkS hL0 hF0
          (hSGsp r (Finset.mem_insert_self r rest)) (hSGnon r (Finset.mem_insert_self r rest))
          hre_r hposL hposF hposR hFS hEPS hTS hBS
      have hRe_rest : ((rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s1.reinf := by
        rw [hRe1]
        by_cases hnr : r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar
        · rw [ite_eq_left_iff.mpr (fun h => absurd hnr h)]
          have hfilt : (insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) =
              insert r (rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar)) := by
            rw [Finset.filter_insert]; simp [hnr]
          have hnr_mem : r ∉ rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) :=
            fun h => hr_nmem (Finset.mem_filter.mp h).1
          rw [hfilt, Finset.insert_val_of_notMem hnr_mem, Multiset.map_cons] at hReS
          exact multiset_le_erase_of_cons_le hReS
        · simp only [hnr, ↓reduceIte]
          have hfilt : (insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) =
              rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) := by
            rw [Finset.filter_insert]; simp [hnr]
          rwa [hfilt] at hReS
      have hcard_ins : ∀ (P : SpawnRecord S H T (FUnit U S) → Prop) [DecidablePred P],
          ((insert r rest).filter P).card = (rest.filter P).card + (if P r then 1 else 0) := by
        intro P _
        rw [Finset.filter_insert]
        by_cases hp : P r
        · simp only [hp, ↓reduceIte]
          rw [Finset.card_insert_of_notMem (fun h => hr_nmem (Finset.mem_filter.mp h).1)]
        · simp only [hp, ↓reduceIte, Nat.add_zero]
      have hbL1 : (rest.filter (fun x => x.mode = .lesserSpawn)).card ≤ b1.lesserSpawn := by
        rw [hcard_ins] at hbL
        exact Nat.le_of_add_le_add_right (le_trans (Nat.add_le_add_left hleL1 _) (hcL1.symm ▸ hbL))
      have hbF1 : (rest.filter (fun x => x.mode = .farspawn ∨ x.mode = .raiseZombieFar)).card ≤ b1.farspawn := by
        rw [hcard_ins] at hbF
        exact Nat.le_of_add_le_add_right (le_trans (Nat.add_le_add_left hleF1 _) (hcF1.symm ▸ hbF))
      have hbR1 : (rest.filter (fun x => x.mode = .raiseZombie ∨ x.mode = .raiseZombieFar)).card ≤ b1.raiseZombie := by
        rw [hcard_ins] at hbR
        exact Nat.le_of_add_le_add_right (le_trans (Nat.add_le_add_left hleR1 _) (hcR1.symm ▸ hbR))
      have hdisj1 : Disjoint rest (insert r done) := by
        rw [Finset.disjoint_insert_right]
        exact ⟨hr_nmem, Finset.disjoint_of_subset_left (Finset.subset_insert r rest) hdisj⟩
      obtain ⟨acts2, s2, b2, hex2, his2, hwf2, hcov2, hbr2, hbrt2, hbp2, hbsp2,
              hcL2, hcF2, hcR2, hcS2, hAl2, hEx2, hDn2, hAtk2, hSG2, hL2, hF2, hRe2, hFS2, hEPS2, hTS2, hBS2⟩ :=
        ih (insert r done) s1 b1
          (fun x hx => hts (Finset.mem_insert_of_mem hx))
          (Finset.insert_subset_iff.mpr ⟨hrW, hds⟩)
          hdisj1 hwf1 hcov1 hAl1 hEx1 hDn1 hAtk1 hL1 hF1
          (fun x hx hm => hSG1.symm ▸ hSGsp x (Finset.mem_insert_of_mem hx) hm)
          (fun x hx hm => hSG1.trans (hSGnon x (Finset.mem_insert_of_mem hx) hm))
          hRe_rest hbL1 hbF1 hbR1 hFS1 hEPS1 hTS1 hBS1
      have hunion_eq : rest ∪ insert r done = insert r rest ∪ done := by
        ext x; simp [Finset.mem_union, Finset.mem_insert]
      have hre_final : s2.reinf = s.reinf - (((insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) := by
        rw [hRe2, hRe1]
        by_cases hnr : r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar
        · rw [ite_eq_left_iff.mpr (fun h => absurd hnr h)]
          have hfilt : (insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) =
              insert r (rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar)) := by
            rw [Finset.filter_insert]; simp [hnr]
          have hnr_mem : r ∉ rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) :=
            fun h => hr_nmem (Finset.mem_filter.mp h).1
          rw [hfilt, Finset.insert_val_of_notMem hnr_mem, Multiset.map_cons]
          ext t
          rw [Multiset.count_sub, Multiset.count_sub]
          by_cases ht : t = r.utype
          · subst ht; rw [Multiset.count_erase_self, Multiset.count_cons_self]; omega
          · rw [Multiset.count_erase_of_ne ht, Multiset.count_cons_of_ne ht]
        · simp only [hnr, ↓reduceIte]
          have hfilt : (insert r rest).filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) =
              rest.filter (fun x => x.mode ≠ .raiseZombie ∧ x.mode ≠ .raiseZombieFar) := by
            rw [Finset.filter_insert]; simp [hnr]
          rw [hfilt]
      refine ⟨acts1 ++ acts2, s2, b2, fullExec_append hex1 hex2,
              by intro a ha; rcases List.mem_append.mp ha with h | h; exact his1 a h; exact his2 a h,
              hwf2, hcov2, hbr2.trans hbr1, hbrt2.trans hbrt1, hbp2.trans hbp1, hbsp2.trans hbsp1,
              by rw [pcbCountSpell_append]; omega,
              by rw [pcbCountSpell_append]; omega,
              by rw [pcbCountSpell_append]; omega,
              by rw [pcbCountSpell_append, hcS1, hcS2],
              by simpa [hunion_eq] using hAl2, hEx2, by simpa [hunion_eq] using hDn2,
              hAtk2, hSG2.trans hSG1, hL2, hF2, hre_final, hFS2, hEPS2, hTS2, hBS2⟩
  -- Step C: Run non-`spawnSpell` batch first, then `realize_spawn_grants`, then `spawnSpell` batch!
  set S_non := W.spawns.filter (fun r => r.mode ≠ .spawnSpell)
  set S_sp := W.spawns.filter (fun r => r.mode = .spawnSpell)
  have hpart_union : S_sp ∪ S_non = W.spawns := by
    ext r; simp [S_sp, S_non]; tauto
  have hpart_disj : Disjoint S_sp S_non := by
    rw [Finset.disjoint_left]; intro r h1 h2
    exact (Finset.mem_filter.mp h2).2 (Finset.mem_filter.mp h1).2
  have hre_split : ((S_non.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) +
      ((S_sp.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) =
      ((W.spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) := by
    rw [← Multiset.map_add]
    congr 1
    have hdisjF : Disjoint (S_non.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar))
        (S_sp.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)) :=
      Finset.disjoint_left.mpr fun r h1 h2 =>
        Finset.disjoint_left.mp hpart_disj.symm (Finset.mem_filter.mp h1).1 (Finset.mem_filter.mp h2).1
    have hunionF : S_non.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) ∪
        S_sp.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) =
        W.spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) := by
      ext r; simp [S_non, S_sp]; tauto
    rw [← hunionF, ← Finset.disjUnion_eq_union _ _ hdisjF]; rfl
  have hRe_non : ((S_non.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s_ex1.reinf := by
    rw [hRe]; exact le_trans (Multiset.le_add_right _ _) (hre_split ▸ W.reinf_ok)
  obtain ⟨acts1, s1, b1, hex1, his1, hwf1, hcov1, hbr1, hbrt1, hbp1, hbsp1,
          hcL1, hcF1, hcR1, hcS1, hAl1, hEx1, hDn1, hAtk1, hSG1, hL1, hF1, hRe1, hFS1, hEPS1, hTS1, hBS1⟩ :=
    execBatch S_non ∅ s_ex1 b (Finset.filter_subset _ _) (Finset.empty_subset _) (Finset.disjoint_empty_right _)
      hwf hcov (by simp)
      (fun w hw => ⟨hPos w hw, by rw [hTy], by rw [hDu], by rw [hEx]⟩)
      (by simp) hAtk
      (fun w => by rw [hLG]; exact hclean.2.2.2.1 w)
      (fun w => by rw [hFG]; exact hclean.2.2.2.2.1 w)
      (fun r hr hm => absurd hm (Finset.mem_filter.mp hr).2)
      (fun _ _ _ => hSG)
      hRe_non
      (le_trans (Finset.card_le_card (Finset.filter_subset_filter _ (Finset.filter_subset _ _))) W.lesser_budget)
      (le_trans (Finset.card_le_card (Finset.filter_subset_filter _ (Finset.filter_subset _ _))) W.far_budget)
      (le_trans (Finset.card_le_card (Finset.filter_subset_filter _ (Finset.filter_subset _ _))) W.raise_budget)
      hF hEP hT hB
  -- Step C2: Grant `.spawn` to all anchors of `S_sp`.
  set A_sp := S_sp.image SpawnRecord.anchor
  have hA_sub : A_sp ⊆ s1.fAlive := by
    intro a ha
    rcases Finset.mem_image.mp ha with ⟨r, hr, rfl⟩
    have hrv := W.spawns_valid r (Finset.mem_filter.mp hr).1
    have hmem_ex1 : r.anchor ∈ s_ex1.fAlive := by
      rw [hAlive, Finset.mem_sdiff, Finset.mem_filter]
      exact ⟨hrv.2.1, fun h => hrv.2.2.2.1 h.2⟩
    rw [hAl1]; exact Finset.mem_union_left _ hmem_ex1
  have hA_min : ∀ a ∈ A_sp, fIsMinion I s1 a = true := by
    intro a ha
    rcases Finset.mem_image.mp ha with ⟨r, hr, rfl⟩
    have hrF := Finset.mem_filter.mp hr
    have hrv := W.spawns_valid r hrF.1
    have hmem_ex1 : r.anchor ∈ s_ex1.fAlive := by
      rw [hAlive, Finset.mem_sdiff, Finset.mem_filter]
      exact ⟨hrv.2.1, fun h => hrv.2.2.2.1 h.2⟩
    have hmd := hrv.2.2.2.2.2.2.2.1; rw [hrF.2] at hmd
    simpa [fIsMinion, (hEx1 r.anchor hmem_ex1).2.1] using hmd.1
  obtain ⟨actsG, sG, hexG, hisG, hcSG, hcLG, hcFG, hcRG, hcovG, hsG⟩ :=
    realize_spawn_grants I A_sp s1 b1 hA_sub hA_min (hbsp1.symm ▸ W.spawnSpell_budget) hcov1
  -- Step C3: Execute `S_sp` batch!
  have hRe_sp : ((S_sp.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ sG.reinf := by
    rw [hsG]; dsimp only; rw [hRe1, hRe]
    have htot := hre_split ▸ W.reinf_ok
    exact Multiset.le_iff_count.mpr fun t => by
      have hc := Multiset.le_iff_count.mp htot t
      rw [Multiset.count_add] at hc
      rw [Multiset.count_sub]
      omega
  have hwfG : WellFormedPos sG := by rw [hsG]; exact hwf1
  obtain ⟨acts2, s2, b2, hex2, his2, hwf2, hcov2, hbr2, hbrt2, hbp2, hbsp2,
          hcL2, hcF2, hcR2, hcS2, hAl2, hEx2, hDn2, hAtk2, hSG2, hL2, hF2, hRe2, hFS2, hEPS2, hTS2, hBS2⟩ :=
    execBatch S_sp S_non sG { b1 with spawnGrant := b1.spawnGrant - A_sp.card }
      (Finset.filter_subset _ _) (Finset.filter_subset _ _) hpart_disj
      hwfG hcovG
      (by rw [hsG]; simpa using hAl1)
      (by rw [hsG]; exact hEx1)
      (by rw [hsG]; simpa using hDn1)
      (by rw [hsG]; exact hAtk1)
      (by rw [hsG]; exact hL1)
      (by rw [hsG]; exact hF1)
      (fun r hr _ => by rw [hsG]; exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ hr))
      (fun r hr hne => absurd (Finset.mem_filter.mp hr).2 hne)
      hRe_sp
      (by have : S_sp.filter (fun r => r.mode = .lesserSpawn) = ∅ := by
            ext r; simp [S_sp]; intro _ h; rw [h]; decide
          simp [this])
      (by have : S_sp.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar) = ∅ := by
            ext r; simp [S_sp]; intro _ h; rw [h]; decide
          simp [this])
      (by have : S_sp.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar) = ∅ := by
            ext r; simp [S_sp]; intro _ h; rw [h]; decide
          simp [this])
      (by rw [hsG]; exact hFS1) (by rw [hsG]; exact hEPS1)
      (by rw [hsG]; exact hTS1) (by rw [hsG]; exact hBS1)
  dsimp only at hcL2 hcF2 hcR2
  refine ⟨acts1 ++ actsG ++ acts2, s2, b2,
          fullExec_append (fullExec_append hex1 hexG) hex2,
          by intro a ha; rcases List.mem_append.mp ha with h12 | h3
             · rcases List.mem_append.mp h12 with h1 | h2; exact his1 a h1; exact ⟨(hisG a h2).1, (hisG a h2).2 s_cs.fAlive⟩
             · exact his2 a h3,
          hwf2,
          hbr2.trans hbr1, hbrt2.trans hbrt1, hbp2.trans hbp1, hcov2,
          by rw [pcbCountSpell_append, pcbCountSpell_append, hcS1, hcSG, hcS2]; simp only [zero_add, add_zero]; exact W.spawnSpell_budget,
          by rw [pcbCountSpell_append, pcbCountSpell_append, hcLG]; omega,
          by rw [pcbCountSpell_append, pcbCountSpell_append, hcFG]; omega,
          by rw [pcbCountSpell_append, pcbCountSpell_append, hcRG]; omega,
          by simpa [hpart_union] using hAl2,
          hEx2, by simpa [hpart_union] using hDn2, hAtk2,
          by rw [hSG2, hsG]; dsimp only; rw [hSG1, hSG],
          hFS2, hEPS2, hTS2, hBS2⟩

/-- **Subphase 4.5 Realizer (`realize_shifts`)**:
Execute ALL non-portal shifts (existing `.repo`/`.retreat` + newly spawned `repoHex`) in
topological order of `W.shiftRank`, guaranteeing unoccupied destinations on every step,
`Nodup` shift actors, exact `reposition`/`retreat` counts, and preserved `PCBHandCovers`! -/
theorem realize_shifts {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b b_in : Cat3Budget) (part : Finset (H × T))
    (W : UnifiedGraphWitness I s_cs b part)
    (s_ex2 : FullTurnSt U E S H T)
    (hbr : b_in.reposition = b.reposition)
    (hbrt : b_in.retreat = b.retreat)
    (hbp : b_in.portal = b.portal)
    (hcov : PCBHandCovers s_ex2 b_in)
    (hwf : WellFormedPos s_ex2)
    (hAlive : s_ex2.fAlive = (s_cs.fAlive.filter (fun w => W.op w ≠ .exile)) ∪
        W.spawns.image (fun r => Sum.inr r.slot))
    (hExPos : ∀ w ∈ s_cs.fAlive, W.op w ≠ .exile →
        s_ex2.fPos w = W.walkHex w ∧ s_ex2.fType w = s_cs.fType w ∧ s_ex2.fDur w = s_cs.fDur w)
    (hSpPos : ∀ r ∈ W.spawns,
        s_ex2.fPos (Sum.inr r.slot) = r.spawnHex ∧ s_ex2.fType (Sum.inr r.slot) = r.utype ∧
        s_ex2.fDur (Sum.inr r.slot) = FriendlyDurs.empty)
    (hAtk : s_ex2.fAttacked = s_cs.fAttacked)
    (hF : s_ex2.eFate = s_cs.eFate)
    (hEP : s_ex2.ePos = s_cs.ePos)
    (hT : s_ex2.terrains = s_cs.terrains)
    (hB : s_ex2.blockades = s_cs.blockades) :
    ∃ (acts_sh : List (FullAct U E S H T)) (s_sh : FullTurnSt U E S H T) (b_out : Cat3Budget),
      FullExec I s_ex2 acts_sh s_sh ∧
      (∀ a ∈ acts_sh, IsPCBShiftAct a) ∧
      (acts_sh.filterMap pcbShiftActor).Nodup ∧
      (∀ w ∈ acts_sh.filterMap pcbShiftActor,
        (w ∈ s_cs.fAlive ∧ ((W.op w).isRepo = true ∨ (W.op w).isRetreat = true)) ∨
        (∃ r ∈ W.spawns, w = Sum.inr r.slot ∧ r.repoHex.isSome = true)) ∧
      pcbCountSpell .reposition acts_sh ≤ b.reposition ∧
      pcbCountSpell .retreat acts_sh ≤ b.retreat ∧
      b_out.portal = b.portal ∧
      PCBHandCovers s_sh b_out ∧
      WellFormedPos s_sh ∧
      s_sh.fAlive = s_ex2.fAlive ∧
      s_sh.fType = s_ex2.fType ∧
      s_sh.fDur = s_ex2.fDur ∧
      (∀ w ∈ s_cs.fAlive, W.op w ≠ .exile →
        s_sh.fPos w = match W.op w with | .repo h | .retreat h => h | _ => W.walkHex w) ∧
      (∀ r ∈ W.spawns, s_sh.fPos (Sum.inr r.slot) = r.finalHex) ∧
      s_sh.eFate = s_cs.eFate ∧
      s_sh.ePos = s_cs.ePos ∧
      s_sh.terrains = s_cs.terrains ∧
      s_sh.blockades = s_cs.blockades := by
  let M_ex : Finset (FUnit U S) := s_cs.fAlive.filter (fun w => (W.op w).isRepo = true ∨ (W.op w).isRetreat = true)
  let M_sp : Finset (FUnit U S) := (W.spawns.filter (fun r => r.repoHex.isSome = true)).image (fun r => Sum.inr r.slot)
  let M_all : Finset (FUnit U S) := M_ex ∪ M_sp
  have hM_disj : Disjoint M_ex M_sp := by
    rw [Finset.disjoint_left]
    intro w h1 h2
    rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
    exact (W.spawns_valid r (Finset.mem_filter.mp hr).1).1 (Finset.mem_filter.mp h1).1
  have hM_sub : M_all ⊆ s_ex2.fAlive := by
    intro w hw
    rw [hAlive]
    rcases Finset.mem_union.mp hw with h1 | h2
    · apply Finset.mem_union_left
      have h1' := Finset.mem_filter.mp h1
      refine Finset.mem_filter.mpr ⟨h1'.1, ?_⟩
      intro heq; rw [heq] at h1'; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
    · apply Finset.mem_union_right
      rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
      exact Finset.mem_image_of_mem _ (Finset.mem_filter.mp hr).1
  -- Target final hex function for ALL units in `s_ex2.fAlive`:
  let destOf : FUnit U S → H := fun w =>
    if hw : w ∈ s_cs.fAlive then
      match W.op w with | .repo h | .retreat h => h | _ => W.walkHex w
    else if hr : ∃ r ∈ W.spawns, Sum.inr r.slot = w then
      (Classical.choose hr).finalHex
    else s_ex2.fPos w
  have hdest_ex : ∀ w ∈ s_cs.fAlive, destOf w = match W.op w with | .repo h | .retreat h => h | _ => W.walkHex w := by
    intro w hw; simp [destOf, hw]
  have hdest_sp : ∀ r ∈ W.spawns, destOf (Sum.inr r.slot) = r.finalHex := by
    intro r hr
    have hnot : Sum.inr r.slot ∉ s_cs.fAlive := (W.spawns_valid r hr).1
    have hex : ∃ r' ∈ W.spawns, Sum.inr r'.slot = (Sum.inr r.slot : FUnit U S) := ⟨r, hr, rfl⟩
    simp only [destOf, hnot, ↓reduceDIte, hex]
    have hspec := Classical.choose_spec hex
    have huniq : Classical.choose hex = r := W.spawns_slot_inj _ hspec.1 r hr (Sum.inr.inj hspec.2)
    rw [huniq]
  -- Count identities for repo & retreat budgets on `M_all`:
  let isRetUnit : FUnit U S → Bool := fun w => decide (w ∈ s_cs.fAlive) && (W.op w).isRetreat
  have hcard_ret : (M_all.filter (fun w => isRetUnit w = true)).card ≤ b_in.retreat := by
    rw [hbrt]
    refine le_trans (Finset.card_le_card ?_) W.retreat_budget
    intro w hw
    simp only [Finset.mem_filter, isRetUnit, Bool.and_eq_true, decide_eq_true_eq] at hw ⊢
    exact hw.2
  have hcard_repo : (M_all.filter (fun w => isRetUnit w = false)).card ≤ b_in.reposition := by
    rw [hbr]
    have hsub : M_all.filter (fun w => isRetUnit w = false) ⊆
        s_cs.fAlive.filter (fun w => (W.op w).isRepo = true) ∪ M_sp := by
      intro w hw
      have hw' := Finset.mem_filter.mp hw
      rcases Finset.mem_union.mp hw'.1 with h1 | h2
      · apply Finset.mem_union_left
        have h1' := Finset.mem_filter.mp h1
        refine Finset.mem_filter.mpr ⟨h1'.1, ?_⟩
        rcases h1'.2 with hro | hrt
        · exact hro
        · exfalso; simp [isRetUnit, h1'.1, hrt] at hw'
      · exact Finset.mem_union_right _ h2
    have hle1 := Finset.card_le_card hsub
    have hle2 := Finset.card_union_le (s_cs.fAlive.filter (fun w => (W.op w).isRepo = true)) M_sp
    have hle3 : M_sp.card ≤ (W.spawns.filter (fun r => r.repoHex.isSome = true)).card := Finset.card_image_le
    have hrb := W.repo_budget
    omega
  -- Strong induction on the remaining unshifted subset `rem ⊆ M_all`!
  suffices hgen : ∀ n (rem : Finset (FUnit U S)) (s : FullTurnSt U E S H T) (b_cur : Cat3Budget),
      rem.card ≤ n → rem ⊆ M_all →
      WellFormedPos s → PCBHandCovers s b_cur →
      (rem.filter (fun w => isRetUnit w = false)).card ≤ b_cur.reposition →
      (rem.filter (fun w => isRetUnit w = true)).card ≤ b_cur.retreat →
      s.fAlive = s_ex2.fAlive → s.fType = s_ex2.fType → s.fDur = s_ex2.fDur →
      s.fAttacked = s_cs.fAttacked →
      s.eFate = s_cs.eFate → s.ePos = s_cs.ePos →
      s.terrains = s_cs.terrains → s.blockades = s_cs.blockades →
      (∀ w ∈ s.fAlive, s.fPos w = if w ∈ rem then s_ex2.fPos w else destOf w) →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T) (b' : Cat3Budget),
        FullExec I s acts s' ∧
        (∀ a ∈ acts, IsPCBShiftAct a) ∧
        (acts.filterMap pcbShiftActor).Nodup ∧
        (∀ w ∈ acts.filterMap pcbShiftActor, w ∈ rem) ∧
        pcbCountSpell .reposition acts = (rem.filter (fun w => isRetUnit w = false)).card ∧
        pcbCountSpell .retreat acts = (rem.filter (fun w => isRetUnit w = true)).card ∧
        b'.portal = b_cur.portal ∧
        PCBHandCovers s' b' ∧
        WellFormedPos s' ∧
        s'.fAlive = s_ex2.fAlive ∧ s'.fType = s_ex2.fType ∧ s'.fDur = s_ex2.fDur ∧
        (∀ w ∈ s'.fAlive, s'.fPos w = destOf w) ∧
        s'.eFate = s_cs.eFate ∧ s'.ePos = s_cs.ePos ∧
        s'.terrains = s_cs.terrains ∧ s'.blockades = s_cs.blockades by
    have hpos_init : ∀ w ∈ s_ex2.fAlive, s_ex2.fPos w = if w ∈ M_all then s_ex2.fPos w else destOf w := by
      intro w hw
      by_cases hm : w ∈ M_all
      · simp [hm]
      · simp only [hm, ↓reduceIte]
        rw [hAlive, Finset.mem_union] at hw
        rcases hw with h1 | h2
        · have h1' := Finset.mem_filter.mp h1
          rw [hdest_ex w h1'.1, (hExPos w h1'.1 h1'.2).1]
          have hnot_ex : w ∉ M_ex := fun h => hm (Finset.mem_union_left _ h)
          cases hop : W.op w with
          | none | portal _ | exile => rfl
          | repo _ => exfalso; exact hnot_ex (Finset.mem_filter.mpr ⟨h1'.1, Or.inl (by simp [hop, PostWalkOp.isRepo])⟩)
          | retreat _ => exfalso; exact hnot_ex (Finset.mem_filter.mpr ⟨h1'.1, Or.inr (by simp [hop, PostWalkOp.isRetreat])⟩)
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          rw [hdest_sp r hr, (hSpPos r hr).1]
          have hnot_sp : Sum.inr r.slot ∉ M_sp := fun h => hm (Finset.mem_union_right _ h)
          cases hrh : r.repoHex with
          | none => simp [SpawnRecord.finalHex, hrh]
          | some h' =>
            exfalso; exact hnot_sp (Finset.mem_image_of_mem _ (Finset.mem_filter.mpr ⟨hr, by simp [hrh]⟩))
    obtain ⟨acts, s_sh, b_out, hex, his, hnd, hmem, hcr, hcrt, hbp_out, hcov_out, hwf_out,
            hA_out, hTy_out, hDu_out, hP_out, hF_out, hEP_out, hT_out, hB_out⟩ :=
      hgen M_all.card M_all s_ex2 b_in le_rfl (Finset.Subset.refl _) hwf hcov
        hcard_repo hcard_ret rfl rfl rfl hAtk hF hEP hT hB hpos_init
    refine ⟨acts, s_sh, b_out, hex, his, hnd, ?_, hcr ▸ hbr ▸ hcard_repo, hcrt ▸ hbrt ▸ hcard_ret,
            hbp_out.trans hbp, hcov_out, hwf_out, hA_out, hTy_out, hDu_out, ?_, ?_, hF_out, hEP_out, hT_out, hB_out⟩
    · intro w hw
      rcases Finset.mem_union.mp (hmem w hw) with h1 | h2
      · left; exact Finset.mem_filter.mp h1
      · right; rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
        exact ⟨r, (Finset.mem_filter.mp hr).1, rfl, (Finset.mem_filter.mp hr).2⟩
    · intro w hw hne
      have hwA : w ∈ s_sh.fAlive := hA_out ▸ hAlive ▸ Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hw, hne⟩)
      rw [hP_out w hwA, hdest_ex w hw]
    · intro r hr
      have hrA : Sum.inr r.slot ∈ s_sh.fAlive := hA_out ▸ hAlive ▸ Finset.mem_union_right _ (Finset.mem_image_of_mem _ hr)
      rw [hP_out _ hrA, hdest_sp r hr]
  intro n
  induction n with
  | zero =>
    intro rem s b_cur hcard _ hwfS hcovS _ _ hA hTy hDu _ hFS hEPS hTS hBS hPosS
    have hempty : rem = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero hcard)
    subst hempty
    exact ⟨[], s, b_cur, .nil s, by simp, List.nodup_nil, by simp, rfl, rfl, rfl, hcovS, hwfS,
           hA, hTy, hDu, fun w hw => by simpa using hPosS w hw, hFS, hEPS, hTS, hBS⟩
  | succ m ih =>
    intro rem s b_cur hcard hsub hwfS hcovS hbcR hbcRt hA hTy hDu hAtkS hFS hEPS hTS hBS hPosS
    by_cases hne : rem.Nonempty
    · -- Pick `u ∈ rem` minimizing `W.shiftRank`!
      obtain ⟨u, hu_rem, hu_min⟩ := Finset.exists_min_image rem W.shiftRank hne
      have hu_all : u ∈ M_all := hsub hu_rem
      have hu_al : u ∈ s.fAlive := hA ▸ hM_sub hu_all
      have hu_pos : s.fPos u = s_ex2.fPos u := by simpa [hu_rem] using hPosS u hu_al
      -- Show `¬ isOccupied s (destOf u)` using `hu_min` and `W.shift_acyclic_*`!
      have hu_ne_enemy : ∀ e, s.eFate e = .keep → destOf u ≠ s.ePos e := by
        intro e hke
        rw [hEPS]; rw [hFS] at hke
        rcases Finset.mem_union.mp hu_all with h1 | h2
        · have h1' := Finset.mem_filter.mp h1
          rw [hdest_ex u h1'.1]
          have hov := W.op_valid u h1'.1
          cases hop : W.op u with
          | repo h => rw [hop] at hov; exact hov.2.2.2 e hke
          | retreat h => rw [hop] at hov; exact hov.2.2.2.2 e hke
          | _ => simp [hop, PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          have hr' := Finset.mem_filter.mp hr
          rw [hdest_sp r hr'.1]
          have hrv := W.spawns_valid r hr'.1
          cases hrh : r.repoHex with
          | none => simp [hrh] at hr'
          | some h' =>
            have hrv2 := hrv.2.2.2.2.2.2.2.2; rw [hrh] at hrv2
            simpa [SpawnRecord.finalHex, hrh] using hrv2.2.2.2 e hke
      have hunocc : ¬ isOccupied s (destOf u) := by
        rintro (⟨v, hvA, hvP⟩ | ⟨e, hke, heP⟩)
        · have hv_ex2 : v ∈ s_ex2.fAlive := hA ▸ hvA
          have hv_pos := hPosS v hvA
          rw [hvP] at hv_pos
          by_cases hv_rem : v ∈ rem
          · -- `v` is still at `s_ex2.fPos v = destOf u`!
            simp only [hv_rem, ↓reduceIte] at hv_pos
            -- `v` cannot equal `u` because `I.adj_irrefl` forbids `destOf u = s_ex2.fPos u`!
            have hvu : v ≠ u := by
              intro hEq; subst hEq
              rcases Finset.mem_union.mp hu_all with h1 | h2
              · have h1' := Finset.mem_filter.mp h1
                have hne_ex : W.op v ≠ .exile := by
                  intro he; rw [he] at h1'; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
                have hadj_v : I.adj (W.walkHex v) (destOf v) = true := by
                  rw [hdest_ex v h1'.1]; have hov := W.op_valid v h1'.1
                  cases hop : W.op v with
                  | repo h => rw [hop] at hov; exact hov.2.1
                  | retreat h => rw [hop] at hov; exact hov.2.2.1
                  | _ => simp [hop, PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
                rw [hv_pos, (hExPos v h1'.1 hne_ex).1, I.adj_irrefl] at hadj_v; simp at hadj_v
              · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
                have hr' := Finset.mem_filter.mp hr
                have hrv := (W.spawns_valid r hr'.1).2.2.2.2.2.2.2.2
                cases hrh : r.repoHex with
                | none => simp [hrh] at hr'
                | some h' =>
                  rw [hrh] at hrv
                  have : h' = r.spawnHex := by
                    have h1 := hdest_sp r hr'.1; simp [SpawnRecord.finalHex, hrh] at h1
                    rw [← h1, hv_pos, (hSpPos r hr'.1).1]
                  have hadj_r := hrv.2.1; rw [this, I.adj_irrefl] at hadj_r; cases hadj_r
            -- By `shift_acyclic_*`, `W.shiftRank v < W.shiftRank u`, contradicting `hu_min v hv_rem`!
            have hlt : W.shiftRank v < W.shiftRank u := by
              have hv_sub := hsub hv_rem
              rcases Finset.mem_union.mp hu_all with hu1 | hu2 <;>
              rcases Finset.mem_union.mp (hAlive ▸ hv_ex2) with hv1 | hv2
              · have hu1' := Finset.mem_filter.mp hu1
                have hv1' := Finset.mem_filter.mp hv1
                have heq_pos : destOf u = W.walkHex v := hv_pos.trans (hExPos v hv1'.1 hv1'.2).1
                rw [hdest_ex u hu1'.1] at heq_pos
                have hac := W.shift_acyclic_exist_exist u hu1'.1 v hv1'.1 (Ne.symm hvu)
                cases hopu : W.op u with
                | repo h =>
                  rw [hopu] at heq_pos hac
                  have hac' := hac heq_pos
                  cases hopv : W.op v with
                  | repo _ | retreat _ => rw [hopv] at hac'; exact hac'
                  | exile => exact absurd hopv hv1'.2
                  | _ => rw [hopv] at hac'; exact False.elim hac'
                | retreat h =>
                  rw [hopu] at heq_pos hac
                  have hac' := hac heq_pos
                  cases hopv : W.op v with
                  | repo _ | retreat _ => rw [hopv] at hac'; exact hac'
                  | exile => exact absurd hopv hv1'.2
                  | _ => rw [hopv] at hac'; exact False.elim hac'
                | _ => simp [hopu, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hu1'
              · have hu1' := Finset.mem_filter.mp hu1
                rcases Finset.mem_image.mp hv2 with ⟨r2, hr2, rfl⟩
                have heq_pos : destOf u = r2.spawnHex := hv_pos.trans (hSpPos r2 hr2).1
                rw [hdest_ex u hu1'.1] at heq_pos
                have hac := W.shift_acyclic_exist_spawn u hu1'.1 r2 hr2
                cases hopu : W.op u with
                | repo h => rw [hopu] at heq_pos hac; exact (hac heq_pos).2
                | retreat h => rw [hopu] at heq_pos hac; exact (hac heq_pos).2
                | _ => simp [hopu, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hu1'
              · rcases Finset.mem_image.mp hu2 with ⟨r1, hr1, rfl⟩
                have hr1' := Finset.mem_filter.mp hr1
                have hv1' := Finset.mem_filter.mp hv1
                have heq_pos : destOf (Sum.inr r1.slot) = W.walkHex v := hv_pos.trans (hExPos v hv1'.1 hv1'.2).1
                rw [hdest_sp r1 hr1'.1] at heq_pos
                cases hrh : r1.repoHex with
                | none => simp [hrh] at hr1'
                | some h' =>
                  simp only [SpawnRecord.finalHex, hrh, Option.getD_some] at heq_pos
                  have hac := W.shift_acyclic_spawn_exist r1 hr1'.1 h' hrh v hv1'.1 heq_pos
                  cases hopv : W.op v with
                  | repo _ | retreat _ => rw [hopv] at hac; exact hac
                  | exile => exact absurd hopv hv1'.2
                  | _ => rw [hopv] at hac; exact False.elim hac
              · rcases Finset.mem_image.mp hu2 with ⟨r1, hr1, rfl⟩
                have hr1' := Finset.mem_filter.mp hr1
                rcases Finset.mem_image.mp hv2 with ⟨r2, hr2, rfl⟩
                have hrne : r1 ≠ r2 := fun hEq => hvu (by rw [hEq])
                have heq_pos : destOf (Sum.inr r1.slot) = r2.spawnHex := hv_pos.trans (hSpPos r2 hr2).1
                rw [hdest_sp r1 hr1'.1] at heq_pos
                cases hrh : r1.repoHex with
                | none => simp [hrh] at hr1'
                | some h' =>
                  simp only [SpawnRecord.finalHex, hrh, Option.getD_some] at heq_pos
                  exact (W.shift_acyclic_spawn_spawn r1 hr1'.1 h' hrh r2 hr2 hrne heq_pos).2
            exact absurd hlt (Nat.not_lt.mpr (hu_min v hv_rem))
          · -- `v ∉ rem`: `v` is already at `destOf v = destOf u`! Contradicts disjointness!
            simp only [hv_rem, ↓reduceIte] at hv_pos
            have hvu : v ≠ u := fun hEq => hv_rem (hEq ▸ hu_rem)
            -- Wait: if `v` is a `.portal` partner, `destOf v = walkHex v` (NOT `existingFinalHex`!),
            -- so `v`'s pre-portal hex is `walkHex v`, which is ALSO `W.shift_acyclic`'d!
            rcases Finset.mem_union.mp (hAlive ▸ hv_ex2) with hv1 | hv2
            · have hv1' := Finset.mem_filter.mp hv1
              -- `v` is existing and `v ∉ rem`: either `v ∈ M_ex` (already shifted → at `existingFinalHex v`)
              -- OR `v ∉ M_ex` (`W.op v` is `.none` or `.portal`, so `destOf v = walkHex v`!).
              by_cases hv_ex : v ∈ M_ex
              · -- `v` already shifted to `existingFinalHex v = destOf v`!
                have hfin_v : existingFinalHex W.walkHex W.op v = some (destOf v) := by
                  rw [hdest_ex v hv1'.1]; unfold existingFinalHex
                  have hve := Finset.mem_filter.mp hv_ex
                  cases hopv : W.op v with
                  | repo _ | retreat _ => rfl
                  | _ => simp [hopv, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hve
                rcases Finset.mem_union.mp hu_all with hu1 | hu2
                · have hu1' := Finset.mem_filter.mp hu1
                  have hfin_u : existingFinalHex W.walkHex W.op u = some (destOf u) := by
                    rw [hdest_ex u hu1'.1]; unfold existingFinalHex
                    cases hopu : W.op u with
                    | repo _ | retreat _ => rfl
                    | _ => simp [hopu, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hu1'
                  exact hvu (W.final_disjoint v hv1'.1 u hu1'.1 _ _ hfin_v hfin_u hv_pos.symm)
                · rcases Finset.mem_image.mp hu2 with ⟨r1, hr1, rfl⟩
                  have hr1' := Finset.mem_filter.mp hr1
                  have hdu : destOf (Sum.inr r1.slot) = r1.finalHex := hdest_sp r1 hr1'.1
                  exact W.spawn_disjoint_final r1 hr1'.1 v hv1'.1 _ hfin_v (hdu.symm.trans hv_pos)
              · -- `v ∉ M_ex`, so `W.op v` is `.none` or `.portal`, and `destOf v = W.walkHex v`!
                have hdv : destOf v = W.walkHex v := by
                  rw [hdest_ex v hv1'.1]
                  cases hopv : W.op v with
                  | none | portal _ | exile => rfl
                  | repo _ => exfalso; exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inl (by simp [hopv, PostWalkOp.isRepo])⟩)
                  | retreat _ => exfalso; exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inr (by simp [hopv, PostWalkOp.isRetreat])⟩)
                have heq_pos : destOf u = W.walkHex v := hv_pos.trans hdv
                rcases Finset.mem_union.mp hu_all with hu1 | hu2
                · have hu1' := Finset.mem_filter.mp hu1
                  rw [hdest_ex u hu1'.1] at heq_pos
                  have hac := W.shift_acyclic_exist_exist u hu1'.1 v hv1'.1 (Ne.symm hvu)
                  cases hopu : W.op u with
                  | repo h =>
                    rw [hopu] at heq_pos hac; have hac' := hac heq_pos
                    cases hopv : W.op v with
                    | exile => exact absurd hopv hv1'.2
                    | repo _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inl (by simp [hopv, PostWalkOp.isRepo])⟩)
                    | retreat _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inr (by simp [hopv, PostWalkOp.isRetreat])⟩)
                    | _ => rw [hopv] at hac'; exact hac'
                  | retreat h =>
                    rw [hopu] at heq_pos hac; have hac' := hac heq_pos
                    cases hopv : W.op v with
                    | exile => exact absurd hopv hv1'.2
                    | repo _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inl (by simp [hopv, PostWalkOp.isRepo])⟩)
                    | retreat _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inr (by simp [hopv, PostWalkOp.isRetreat])⟩)
                    | _ => rw [hopv] at hac'; exact hac'
                  | _ => simp [hopu, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hu1'
                · rcases Finset.mem_image.mp hu2 with ⟨r1, hr1, rfl⟩
                  have hr1' := Finset.mem_filter.mp hr1
                  rw [hdest_sp r1 hr1'.1] at heq_pos
                  cases hrh : r1.repoHex with
                  | none => simp [hrh] at hr1'
                  | some h' =>
                    simp only [SpawnRecord.finalHex, hrh, Option.getD_some] at heq_pos
                    have hac := W.shift_acyclic_spawn_exist r1 hr1'.1 h' hrh v hv1'.1 heq_pos
                    cases hopv : W.op v with
                    | exile => exact absurd hopv hv1'.2
                    | repo _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inl (by simp [hopv, PostWalkOp.isRepo])⟩)
                    | retreat _ => exact hv_ex (Finset.mem_filter.mpr ⟨hv1'.1, Or.inr (by simp [hopv, PostWalkOp.isRetreat])⟩)
                    | _ => rw [hopv] at hac; exact hac
            · -- `v = Sum.inr r2.slot` (spawned), `v ∉ rem`, so `destOf v = r2.finalHex`!
              rcases Finset.mem_image.mp hv2 with ⟨r2, hr2, rfl⟩
              have hdv : destOf (Sum.inr r2.slot) = r2.finalHex := hdest_sp r2 hr2
              rcases Finset.mem_union.mp hu_all with hu1 | hu2
              · have hu1' := Finset.mem_filter.mp hu1
                have hfin_u : existingFinalHex W.walkHex W.op u = some (destOf u) := by
                  rw [hdest_ex u hu1'.1]; unfold existingFinalHex
                  cases hopu : W.op u with
                  | repo _ | retreat _ => rfl
                  | _ => simp [hopu, PostWalkOp.isRepo, PostWalkOp.isRetreat] at hu1'
                exact W.spawn_disjoint_final r2 hr2 u hu1'.1 _ hfin_u (hdv.symm.trans hv_pos.symm)
              · rcases Finset.mem_image.mp hu2 with ⟨r1, hr1, rfl⟩
                have hr1' := Finset.mem_filter.mp hr1
                have hdu : destOf (Sum.inr r1.slot) = r1.finalHex := hdest_sp r1 hr1'.1
                have hrEq : r1 = r2 := W.spawns_finalHex_inj r1 hr1'.1 r2 hr2 (hdu.symm.trans (hv_pos.trans hdv))
                exact hvu (by rw [hrEq])
        · exact hu_ne_enemy e hke heP.symm
      -- Now execute `.castRetreat u (destOf u)` if `isRetUnit u = true`, else `.castReposition u (destOf u)`!
      have hmin_u : fIsMinion I s u = true := by
        rcases Finset.mem_union.mp hu_all with h1 | h2
        · have h1' := Finset.mem_filter.mp h1
          have hne_ex : W.op u ≠ .exile := by
            intro he; rw [he] at h1'; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
          have hty_u : s.fType u = s_cs.fType u := by rw [hTy]; exact (hExPos u h1'.1 hne_ex).2.1
          have hov := W.op_valid u h1'.1
          cases hop : W.op u with
          | repo _ => rw [hop] at hov; simpa [fIsMinion, hty_u] using hov.1
          | retreat _ => rw [hop] at hov; simpa [fIsMinion, hty_u] using hov.1
          | _ => simp [hop, PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          have hr' := Finset.mem_filter.mp hr
          have hty_r : s.fType (Sum.inr r.slot) = r.utype := by rw [hTy]; exact (hSpPos r hr'.1).2.1
          have hrv := (W.spawns_valid r hr'.1).2.2.2.2.2.2.2.2
          cases hrh : r.repoHex with
          | none => simp [hrh] at hr'
          | some h' => rw [hrh] at hrv; simp [fIsMinion, hty_r, hrv.1]
      have hadj_u : I.adj (s.fPos u) (destOf u) = true := by
        rw [hu_pos]
        rcases Finset.mem_union.mp hu_all with h1 | h2
        · have h1' := Finset.mem_filter.mp h1
          have hne_ex : W.op u ≠ .exile := by
            intro he; rw [he] at h1'; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
          rw [(hExPos u h1'.1 hne_ex).1, hdest_ex u h1'.1]
          have hov := W.op_valid u h1'.1
          cases hop : W.op u with
          | repo _ => rw [hop] at hov; exact hov.2.1
          | retreat _ => rw [hop] at hov; exact hov.2.2.1
          | _ => simp [hop, PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          have hr' := Finset.mem_filter.mp hr
          rw [(hSpPos r hr'.1).1, hdest_sp r hr'.1]
          have hrv := (W.spawns_valid r hr'.1).2.2.2.2.2.2.2.2
          cases hrh : r.repoHex with
          | none => simp [hrh] at hr'
          | some h' => rw [hrh] at hrv; simpa [SpawnRecord.finalHex, hrh] using hrv.2.1
      have henter_u : canEnterHex (fStats I s u) I.water s.terrains s.blockades (destOf u) := by
        rw [hTS, hBS]
        rcases Finset.mem_union.mp hu_all with h1 | h2
        · have h1' := Finset.mem_filter.mp h1
          have hne_ex : W.op u ≠ .exile := by
            intro he; rw [he] at h1'; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
          have hst_eq : fStats I s u = { fStats I s_cs u with spawn := (fStats I s u).spawn } := by
            simp [fStats, effectiveFriendlyStats, hTy, hDu, (hExPos u h1'.1 hne_ex).2.1, (hExPos u h1'.1 hne_ex).2.2]
          rw [hdest_ex u h1'.1]
          have hov := W.op_valid u h1'.1
          have hce : canEnterHex (fStats I s_cs u) I.water s_cs.terrains s_cs.blockades
              (match W.op u with | .repo h | .retreat h => h | _ => W.walkHex u) := by
            cases hop : W.op u with
            | repo _ => rw [hop] at hov; exact hov.2.2.1
            | retreat _ => rw [hop] at hov; exact hov.2.2.2.1
            | _ => simp [hop, PostWalkOp.isRepo, PostWalkOp.isRetreat] at h1'
          refine ⟨hce.1, ?_, ?_⟩
          · intro hw; rw [hst_eq]; exact hce.2.1 hw
          · intro τ hτ; rw [hst_eq]; have hτ' := hce.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using hτ'
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          have hr' := Finset.mem_filter.mp hr
          rw [hdest_sp r hr'.1]
          have hrv := (W.spawns_valid r hr'.1).2.2.2.2.2.2.2.2
          have hst_eq : fStats I s (Sum.inr r.slot) = { I.typeStats r.utype with spawn := (fStats I s (Sum.inr r.slot)).spawn } := by
            simp [fStats, effectiveFriendlyStats, hTy, hDu, (hSpPos r hr'.1).2.1, (hSpPos r hr'.1).2.2, FriendlyDurs.empty]
          cases hrh : r.repoHex with
          | none => simp [hrh] at hr'
          | some h' =>
            rw [hrh] at hrv; simp only [SpawnRecord.finalHex, hrh, Option.getD_some]
            have hce := hrv.2.2.1
            refine ⟨hce.1, ?_, ?_⟩
            · intro hw; rw [hst_eq]; exact hce.2.1 hw
            · intro τ hτ; rw [hst_eq]; have hτ' := hce.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using hτ'
      have hwf_upd : ∀ s1 : FullTurnSt U E S H T,
          s1.fAlive = s.fAlive → s1.fPos = Function.update s.fPos u (destOf u) →
          s1.eFate = s.eFate → s1.ePos = s.ePos → WellFormedPos s1 := by
        intro s1 hA1 hP1 hF1 hEP1
        refine ⟨?_, by simpa [hF1, hEP1] using hwfS.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          rw [hA1] at h1 h2; rw [hP1] at hEq
          by_cases hw1 : w₁ = u <;> by_cases hw2 : w₂ = u
          · exact hw1.trans hw2.symm
          · subst hw1; simp only [Function.update_self, Function.update_of_ne hw2] at hEq
            exact absurd (Or.inl ⟨w₂, h2, hEq.symm⟩) hunocc
          · subst hw2; simp only [Function.update_self, Function.update_of_ne hw1] at hEq
            exact absurd (Or.inl ⟨w₁, h1, hEq⟩) hunocc
          · simp only [Function.update_of_ne hw1, Function.update_of_ne hw2] at hEq
            exact hwfS.1 w₁ h1 w₂ h2 hEq
        · intro w hw e hke
          rw [hA1] at hw; rw [hP1, hEP1]; rw [hF1] at hke
          by_cases hwu : w = u
          · subst hwu; simp only [Function.update_self]; exact hu_ne_enemy e hke
          · simp only [Function.update_of_ne hwu]; exact hwfS.2.2 w hw e hke
      have hcard_er : (rem.erase u).card ≤ m := by
        rw [Finset.card_erase_of_mem hu_rem]; omega
      by_cases hret : isRetUnit u = true
      · -- Execute `.castRetreat u (destOf u)`!
        have hposRt : 0 < b_cur.retreat := by
          have h1 : 1 ≤ (rem.filter (fun w => isRetUnit w = true)).card :=
            Finset.card_pos.mpr ⟨u, Finset.mem_filter.mpr ⟨hu_rem, hret⟩⟩
          omega
        let b1 : Cat3Budget := { b_cur with retreat := b_cur.retreat - 1 }
        have hcards : SpellId.retreat ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.retreat ::ₘ Multiset.replicate (b_cur.retreat - 1) .retreat =
              Multiset.replicate b_cur.retreat .retreat := by
            conv_rhs => rw [← Nat.sub_add_cancel hposRt, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
        have hphi : b1.maxPhiDrop + (if SpellId.retreat.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip]
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hu_atk : u ∈ s.fAttacked := by
          rw [hAtkS]
          have h1 : u ∈ s_cs.fAlive ∧ (W.op u).isRetreat = true := by
            simpa [isRetUnit, Bool.and_eq_true, decide_eq_true_eq] using hret
          have hov := W.op_valid u h1.1
          cases hop : W.op u with
          | retreat _ => rw [hop] at hov; exact hov.2.1
          | _ => simp [hop, PostWalkOp.isRetreat] at h1
        have hen : enabled I s (.castRetreat u (destOf u)) :=
          ⟨hu_al, hmin_u, hu_atk, hadj_u, hunocc, henter_u, hpay⟩
        set s1 := apply I s (.castRetreat u (destOf u))
        have hfilt_er_rt : ((rem.erase u).filter (fun w => isRetUnit w = true)).card + 1 =
            (rem.filter (fun w => isRetUnit w = true)).card := by
          rw [Finset.filter_erase, Finset.card_erase_add_one (Finset.mem_filter.mpr ⟨hu_rem, hret⟩)]
        have hfilt_er_rp : ((rem.erase u).filter (fun w => isRetUnit w = false)).card =
            (rem.filter (fun w => isRetUnit w = false)).card := by
          rw [Finset.filter_erase, Finset.erase_eq_of_notMem (by simp [hret])]
        obtain ⟨acts', s', b', hex', his', hnd', hmem', hcr', hcrt', hbp', hcov', hwf', hA', hTy', hDu', hP', hF', hEP', hT', hB'⟩ :=
          ih (rem.erase u) s1 b1 hcard_er (Finset.Subset.trans (Finset.erase_subset u rem) hsub)
            (hwf_upd s1 rfl rfl rfl rfl) hcov1
            (by simp only [b1, hfilt_er_rp]; exact hbcR)
            (by simp only [b1]; omega)
            hA hTy hDu hAtkS hFS hEPS hTS hBS
            (fun w hw => by
              simp only [s1, apply, chargeSpell] at hw ⊢
              by_cases hwu : w = u
              · subst hwu; simp
              · simp only [Function.update_of_ne hwu, Finset.mem_erase, hwu, ne_eq, not_false_eq_true, true_and]
                exact hPosS w hw)
        refine ⟨.castRetreat u (destOf u) :: acts', s', b', .cons hen hex',
                by intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; trivial; exact his' a ha',
                by simp only [List.filterMap_cons, pcbShiftActor, List.nodup_cons]
                   exact ⟨fun h => (Finset.mem_erase.mp (hmem' u h)).1 rfl, hnd'⟩,
                by intro w hw; simp only [List.filterMap_cons, pcbShiftActor, List.mem_cons] at hw
                   rcases hw with rfl | hw'; exact hu_rem; exact Finset.mem_of_mem_erase (hmem' w hw'),
                by simp [pcbCountSpell, hcr', hfilt_er_rp],
                by simp [pcbCountSpell, hcrt', ← hfilt_er_rt, Nat.add_comm],
                hbp', hcov', hwf', hA', hTy', hDu', hP', hF', hEP', hT', hB'⟩
      · -- Execute `.castReposition u (destOf u)`!
        have hretF : isRetUnit u = false := Bool.eq_false_iff.mpr hret
        have hposRp : 0 < b_cur.reposition := by
          have h1 : 1 ≤ (rem.filter (fun w => isRetUnit w = false)).card :=
            Finset.card_pos.mpr ⟨u, Finset.mem_filter.mpr ⟨hu_rem, hretF⟩⟩
          omega
        let b1 : Cat3Budget := { b_cur with reposition := b_cur.reposition - 1 }
        have hcards : SpellId.reposition ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.reposition ::ₘ Multiset.replicate (b_cur.reposition - 1) .reposition =
              Multiset.replicate b_cur.reposition .reposition := by
            conv_rhs => rw [← Nat.sub_add_cancel hposRp, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add]
        have hphi : b1.maxPhiDrop + (if SpellId.reposition.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hen : enabled I s (.castReposition u (destOf u)) :=
          ⟨hu_al, hmin_u, hadj_u, hunocc, henter_u, hpay⟩
        set s1 := apply I s (.castReposition u (destOf u))
        have hfilt_er_rp : ((rem.erase u).filter (fun w => isRetUnit w = false)).card + 1 =
            (rem.filter (fun w => isRetUnit w = false)).card := by
          rw [Finset.filter_erase, Finset.card_erase_add_one (Finset.mem_filter.mpr ⟨hu_rem, hretF⟩)]
        have hfilt_er_rt : ((rem.erase u).filter (fun w => isRetUnit w = true)).card =
            (rem.filter (fun w => isRetUnit w = true)).card := by
          rw [Finset.filter_erase, Finset.erase_eq_of_notMem (by simp [hretF])]
        obtain ⟨acts', s', b', hex', his', hnd', hmem', hcr', hcrt', hbp', hcov', hwf', hA', hTy', hDu', hP', hF', hEP', hT', hB'⟩ :=
          ih (rem.erase u) s1 b1 hcard_er (Finset.Subset.trans (Finset.erase_subset u rem) hsub)
            (hwf_upd s1 rfl rfl rfl rfl) hcov1
            (by simp only [b1]; omega)
            (by simp only [b1, hfilt_er_rt]; exact hbcRt)
            hA hTy hDu hAtkS hFS hEPS hTS hBS
            (fun w hw => by
              simp only [s1, apply, chargeSpell] at hw ⊢
              by_cases hwu : w = u
              · subst hwu; simp
              · simp only [Function.update_of_ne hwu, Finset.mem_erase, hwu, ne_eq, not_false_eq_true, true_and]
                exact hPosS w hw)
        refine ⟨.castReposition u (destOf u) :: acts', s', b', .cons hen hex',
                by intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; trivial; exact his' a ha',
                by simp only [List.filterMap_cons, pcbShiftActor, List.nodup_cons]
                   exact ⟨fun h => (Finset.mem_erase.mp (hmem' u h)).1 rfl, hnd'⟩,
                by intro w hw; simp only [List.filterMap_cons, pcbShiftActor, List.mem_cons] at hw
                   rcases hw with rfl | hw'; exact hu_rem; exact Finset.mem_of_mem_erase (hmem' w hw'),
                by simp [pcbCountSpell, hcr', ← hfilt_er_rp, Nat.add_comm],
                by simp [pcbCountSpell, hcrt', hfilt_er_rt],
                hbp', hcov', hwf', hA', hTy', hDu', hP', hF', hEP', hT', hB'⟩
    · rw [Finset.not_nonempty_iff_eq_empty] at hne
      subst hne
      exact ⟨[], s, b_cur, .nil s, by simp, List.nodup_nil, by simp, rfl, rfl, rfl, hcovS, hwfS,
             hA, hTy, hDu, fun w hw => by simpa using hPosS w hw, hFS, hEPS, hTS, hBS⟩

/-- **Subphase 4.6 Realizer (`realize_portals`)**:
Execute all `≤ 2` symmetric `.portal` swaps in `W` through `FullExec`, yielding `Nodup` portal
actors, `acts_port.length ≤ b.portal`, and final positions `friendlyHexType s_fin = W.finalMap`! -/
theorem realize_portals {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (b b_in : Cat3Budget) (part : Finset (H × T))
    (W : UnifiedGraphWitness I s_cs b part)
    (s_sh : FullTurnSt U E S H T)
    (hbp : b_in.portal = b.portal)
    (hcov : PCBHandCovers s_sh b_in)
    (hwf : WellFormedPos s_sh)
    (hAlive : s_sh.fAlive = (s_cs.fAlive.filter (fun w => W.op w ≠ .exile)) ∪
        W.spawns.image (fun r => Sum.inr r.slot))
    (hExTy : ∀ w ∈ s_cs.fAlive, W.op w ≠ .exile → s_sh.fType w = s_cs.fType w ∧ s_sh.fDur w = s_cs.fDur w)
    (hExPos : ∀ w ∈ s_cs.fAlive, W.op w ≠ .exile →
        s_sh.fPos w = match W.op w with | .repo h | .retreat h => h | _ => W.walkHex w)
    (hSpPos : ∀ r ∈ W.spawns, s_sh.fPos (Sum.inr r.slot) = r.finalHex ∧ s_sh.fType (Sum.inr r.slot) = r.utype)
    (hF : s_sh.eFate = s_cs.eFate)
    (hEP : s_sh.ePos = s_cs.ePos)
    (hT : s_sh.terrains = s_cs.terrains)
    (hB : s_sh.blockades = s_cs.blockades) :
    ∃ (acts_port : List (FullAct U E S H T)) (s_fin : FullTurnSt U E S H T),
      FullExec I s_sh acts_port s_fin ∧
      (∀ a ∈ acts_port, IsPCBPortalAct a) ∧
      (acts_port.flatMap pcbPortalActors).Nodup ∧
      (∀ w ∈ acts_port.flatMap pcbPortalActors, w ∈ s_cs.fAlive ∧ (W.op w).isPortal = true) ∧
      acts_port.length ≤ b.portal ∧
      WellFormedPos s_fin ∧
      s_fin.fAlive = s_sh.fAlive ∧
      s_fin.fType = s_sh.fType ∧
      (∀ w ∈ s_cs.fAlive, ∀ h, existingFinalHex W.walkHex W.op w = some h → s_fin.fPos w = h) ∧
      (∀ r ∈ W.spawns, s_fin.fPos (Sum.inr r.slot) = r.finalHex) := by
  let P_all : Finset (FUnit U S) := s_cs.fAlive.filter (fun w => (W.op w).isPortal = true)
  suffices hgen : ∀ n (P : Finset (FUnit U S)) (s : FullTurnSt U E S H T) (b_cur : Cat3Budget),
      P.card ≤ n → P ⊆ P_all →
      (∀ w ∈ P, ∀ v, W.op w = .portal v → v ∈ P) →
      P.card ≤ 2 * b_cur.portal →
      WellFormedPos s → PCBHandCovers s b_cur →
      s.fAlive = s_sh.fAlive → s.fType = s_sh.fType → s.fDur = s_sh.fDur →
      s.eFate = s_cs.eFate → s.ePos = s_cs.ePos →
      s.terrains = s_cs.terrains → s.blockades = s_cs.blockades →
      (∀ w ∈ P, s.fPos w = W.walkHex w) →
      (∀ w ∈ s_cs.fAlive, w ∉ P → ∀ h, existingFinalHex W.walkHex W.op w = some h → s.fPos w = h) →
      (∀ r ∈ W.spawns, s.fPos (Sum.inr r.slot) = r.finalHex) →
      ∃ (acts : List (FullAct U E S H T)) (s' : FullTurnSt U E S H T),
        FullExec I s acts s' ∧
        (∀ a ∈ acts, IsPCBPortalAct a) ∧
        (acts.flatMap pcbPortalActors).Nodup ∧
        (∀ w ∈ acts.flatMap pcbPortalActors, w ∈ P) ∧
        2 * acts.length = P.card ∧
        WellFormedPos s' ∧
        s'.fAlive = s_sh.fAlive ∧ s'.fType = s_sh.fType ∧
        (∀ w ∈ s_cs.fAlive, ∀ h, existingFinalHex W.walkHex W.op w = some h → s'.fPos w = h) ∧
        (∀ r ∈ W.spawns, s'.fPos (Sum.inr r.slot) = r.finalHex) by
    have hP_sym : ∀ w ∈ P_all, ∀ v, W.op w = .portal v → v ∈ P_all := by
      intro w hw v hop
      have hov := W.op_valid w (Finset.mem_filter.mp hw).1; rw [hop] at hov
      exact Finset.mem_filter.mpr ⟨hov.1, by simp [hov.2.2.1, PostWalkOp.isPortal]⟩
    obtain ⟨acts, s_fin, hex, his, hnd, hmem, hlen, hwf', hA', hTy', hExF', hSpF'⟩ :=
      hgen P_all.card P_all s_sh b_in le_rfl (Finset.Subset.refl _) hP_sym
        (hbp.symm ▸ W.portal_budget) hwf hcov rfl rfl rfl hF hEP hT hB
        (fun w hw => by
          have hw' := Finset.mem_filter.mp hw
          have hne : W.op w ≠ .exile := by intro he; rw [he] at hw'; simp [PostWalkOp.isPortal] at hw'
          have hp := hExPos w hw'.1 hne
          cases hop : W.op w with
          | portal _ => simpa [hop] using hp
          | _ => simp [hop, PostWalkOp.isPortal] at hw')
        (fun w hw hnp h hfin => by
          have hne : W.op w ≠ .exile := by intro he; simp [existingFinalHex, he] at hfin
          have hp := hExPos w hw hne
          cases hop : W.op w with
          | none | repo _ | retreat _ =>
            simp only [existingFinalHex, hop, Option.some.injEq] at hfin
            simpa [hop, hfin] using hp
          | exile => exact absurd hop hne
          | portal _ => exfalso; exact hnp (Finset.mem_filter.mpr ⟨hw, by simp [hop, PostWalkOp.isPortal]⟩))
        (fun r hr => (hSpPos r hr).1)
    refine ⟨acts, s_fin, hex, his, hnd, fun w hw => Finset.mem_filter.mp (hmem w hw),
            by dsimp only [P_all] at hlen; have hb := W.portal_budget; omega, hwf', hA', hTy', hExF', hSpF'⟩
  intro n
  induction n with
  | zero =>
    intro P s _ hcard _ _ _ hwfS _ hA hTy _ _ _ _ _ _ hOut hSp
    have hempty : P = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero hcard)
    subst hempty
    exact ⟨[], s, .nil s, by simp, List.nodup_nil, by simp, rfl, hwfS, hA, hTy,
           fun w hw => hOut w hw (by simp), hSp⟩
  | succ m ih =>
    intro P s b_cur hcard hsub hsym hbud hwfS hcovS hA hTy hDu hFS hEPS hTS hBS hIn hOut hSp
    by_cases hne : P.Nonempty
    · obtain ⟨w₁, hw1P⟩ := hne
      have hw1A_cs : w₁ ∈ s_cs.fAlive := (Finset.mem_filter.mp (hsub hw1P)).1
      have hw1_isP : (W.op w₁).isPortal = true := (Finset.mem_filter.mp (hsub hw1P)).2
      cases hop1 : W.op w₁ with
      | portal w₂ =>
        have hov1 := W.op_valid w₁ hw1A_cs; rw [hop1] at hov1
        obtain ⟨hw2A_cs, hne21, hop2, hmin1, hmin2, hce1, hce2⟩ := hov1
        have hw2P : w₂ ∈ P := hsym w₁ hw1P w₂ hop1
        have hposP : 0 < b_cur.portal := by
          have h2 : 2 ≤ P.card := by
            have h12 : ({w₁, w₂} : Finset (FUnit U S)) ⊆ P := by
              intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
              rcases hx with rfl | rfl <;> assumption
            have hc := Finset.card_le_card h12
            rwa [Finset.card_pair (Ne.symm hne21)] at hc
          omega
        let b1 : Cat3Budget := { b_cur with portal := b_cur.portal - 1, portal_le_two := le_trans (Nat.sub_le _ _) b_cur.portal_le_two }
        have hcards : SpellId.portal ::ₘ b1.cardMultiset = b_cur.cardMultiset := by
          unfold Cat3Budget.cardMultiset b1
          have hrep : SpellId.portal ::ₘ Multiset.replicate (b_cur.portal - 1) .portal =
              Multiset.replicate b_cur.portal .portal := by
            conv_rhs => rw [← Nat.sub_add_cancel hposP, Multiset.replicate_succ]
          dsimp only; rw [← hrep]; simp only [Multiset.cons_add, Multiset.add_cons]
        have hphi : b1.maxPhiDrop + (if SpellId.portal.isCantrip then 0 else 1) = b_cur.maxPhiDrop := by
          simp only [Cat3Budget.maxPhiDrop, b1, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte]; omega
        obtain ⟨hpay, hcov1⟩ := pcbHandCovers_pay hcovS rfl hcards hphi
        have hw1_al : w₁ ∈ s.fAlive := hA ▸ hAlive ▸ Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hw1A_cs, by simp [hop1]⟩)
        have hw2_al : w₂ ∈ s.fAlive := hA ▸ hAlive ▸ Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hw2A_cs, by simp [hop2]⟩)
        have hty1 := hExTy w₁ hw1A_cs (by simp [hop1])
        have hty2 := hExTy w₂ hw2A_cs (by simp [hop2])
        have hst1 : fStats I s w₁ = { fStats I s_cs w₁ with spawn := (fStats I s w₁).spawn } := by
          simp [fStats, effectiveFriendlyStats, hTy, hDu, hty1.1, hty1.2]
        have hst2 : fStats I s w₂ = { fStats I s_cs w₂ with spawn := (fStats I s w₂).spawn } := by
          simp [fStats, effectiveFriendlyStats, hTy, hDu, hty2.1, hty2.2]
        have hen : enabled I s (.castPortal w₁ w₂) := by
          refine ⟨hw1_al, hw2_al, Ne.symm hne21, by simpa [fIsMinion, hTy, hty1.1] using hmin1,
                  by simpa [fIsMinion, hTy, hty2.1] using hmin2, ?_, ?_, hpay⟩
          · rw [hIn w₂ hw2P, hTS, hBS]
            refine ⟨hce1.1, fun hw => by rw [hst1]; exact hce1.2.1 hw,
                    fun τ hτ => by rw [hst1]; have h := hce1.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
          · rw [hIn w₁ hw1P, hTS, hBS]
            refine ⟨hce2.1, fun hw => by rw [hst2]; exact hce2.2.1 hw,
                    fun τ hτ => by rw [hst2]; have h := hce2.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
        set s1 := apply I s (.castPortal w₁ w₂)
        set P1 := (P.erase w₁).erase w₂
        have hw2_er1 : w₂ ∈ P.erase w₁ := Finset.mem_erase.mpr ⟨hne21, hw2P⟩
        have hcard1 : P1.card + 2 = P.card := by
          have h1 := Finset.card_erase_add_one hw2_er1
          have h2 := Finset.card_erase_add_one hw1P
          dsimp only [P1]; omega
        have hwf1 : WellFormedPos s1 := by
          refine ⟨?_, hwfS.2.1, ?_⟩
          · intro x hx y hy hEq
            simp only [s1, apply, chargeSpell] at hx hy hEq
            by_cases hx2 : x = w₂ <;> by_cases hx1 : x = w₁ <;>
            by_cases hy2 : y = w₂ <;> by_cases hy1 : y = w₁
            all_goals try exact absurd (hx2.symm.trans hx1) hne21
            all_goals try exact absurd (hy2.symm.trans hy1) hne21
            all_goals simp only [hx2, hx1, hy2, hy1, Ne.symm hne21, Function.update_self, Function.update_of_ne,
              not_false_eq_true, ne_eq] at hEq
            all_goals try exact (by subst_vars; rfl)
            all_goals try exact absurd (hwfS.1 _ hw1_al _ hw2_al hEq) (Ne.symm hne21)
            all_goals try exact absurd (hwfS.1 _ hw2_al _ hw1_al hEq) hne21
            all_goals try exact absurd (hwfS.1 _ hw1_al _ hy hEq) (Ne.symm hy1)
            all_goals try exact absurd (hwfS.1 _ hw2_al _ hy hEq) (Ne.symm hy2)
            all_goals try exact absurd (hwfS.1 _ hx _ hw1_al hEq) hx1
            all_goals try exact absurd (hwfS.1 _ hx _ hw2_al hEq) hx2
            exact hwfS.1 x hx y hy hEq
          · intro x hx e hke
            simp only [s1, apply, chargeSpell] at hx hke ⊢
            by_cases hx2 : x = w₂
            · subst hx2; simp only [Function.update_self]; exact hwfS.2.2 w₁ hw1_al e hke
            · simp only [Function.update_of_ne hx2]
              by_cases hx1 : x = w₁
              · subst hx1; simp only [Function.update_self]; exact hwfS.2.2 w₂ hw2_al e hke
              · simp only [Function.update_of_ne hx1]; exact hwfS.2.2 x hx e hke
        have hsym1 : ∀ w ∈ P1, ∀ v, W.op w = .portal v → v ∈ P1 := by
          intro w hw v hop
          have hwP : w ∈ P := Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hw)
          have hwne2 : w ≠ w₂ := (Finset.mem_erase.mp hw).1
          have hwne1 : w ≠ w₁ := (Finset.mem_erase.mp (Finset.mem_erase.mp hw).2).1
          have hov := W.op_valid w (Finset.mem_filter.mp (hsub hwP)).1; rw [hop] at hov
          refine Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨?_, hsym w hwP v hop⟩⟩
          · intro hEq; subst hEq; have hvv := hov.2.2.1; rw [hop2] at hvv; cases hvv; exact hwne1 rfl
          · intro hEq; subst hEq; have hvv := hov.2.2.1; rw [hop1] at hvv; cases hvv; exact hwne2 rfl
        have hOut1 : ∀ w ∈ s_cs.fAlive, w ∉ P1 → ∀ h, existingFinalHex W.walkHex W.op w = some h → s1.fPos w = h := by
          intro w hw hnp h hfin
          by_cases hw2 : w = w₂
          · subst hw2
            simp only [existingFinalHex, hop2, Option.some.injEq] at hfin
            simp [s1, apply, chargeSpell, hIn w₁ hw1P, hfin]
          · by_cases hw1 : w = w₁
            · subst hw1
              simp only [existingFinalHex, hop1, Option.some.injEq] at hfin
              simp [s1, apply, chargeSpell, Function.update_of_ne (Ne.symm hne21), hIn w₂ hw2P, hfin]
            · have hnp0 : w ∉ P := fun hmem => hnp (Finset.mem_erase.mpr ⟨hw2, Finset.mem_erase.mpr ⟨hw1, hmem⟩⟩)
              simp only [s1, apply, chargeSpell, Function.update_of_ne hw2, Function.update_of_ne hw1]
              exact hOut w hw hnp0 h hfin
        obtain ⟨acts', s', hex', his', hnd', hmem', hlen', hwf', hA', hTy', hExF', hSpF'⟩ :=
          ih P1 s1 b1 (by omega)
            (Finset.Subset.trans (Finset.erase_subset _ _) (Finset.Subset.trans (Finset.erase_subset _ _) hsub))
            hsym1 (by simp only [b1]; omega) hwf1 hcov1 hA hTy hDu hFS hEPS hTS hBS
            (fun w hw => by
              have hw2 : w ≠ w₂ := (Finset.mem_erase.mp hw).1
              have hw1 : w ≠ w₁ := (Finset.mem_erase.mp (Finset.mem_erase.mp hw).2).1
              simp only [s1, apply, chargeSpell, Function.update_of_ne hw2, Function.update_of_ne hw1]
              exact hIn w (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hw)))
            hOut1
            (fun r hr => by
              have hne1 : Sum.inr r.slot ≠ w₁ := fun hEq => (W.spawns_valid r hr).1 (hEq ▸ hw1A_cs)
              have hne2 : Sum.inr r.slot ≠ w₂ := fun hEq => (W.spawns_valid r hr).1 (hEq ▸ hw2A_cs)
              simp only [s1, apply, chargeSpell, Function.update_of_ne hne2, Function.update_of_ne hne1]
              exact hSp r hr)
        refine ⟨.castPortal w₁ w₂ :: acts', s', .cons hen hex',
                by intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; trivial; exact his' a ha',
                by simp only [List.flatMap_cons, pcbPortalActors, List.cons_append, List.nil_append, List.nodup_cons, List.mem_cons, not_or]
                   refine ⟨⟨Ne.symm hne21, fun h => (Finset.mem_erase.mp (Finset.mem_erase.mp (hmem' w₁ h)).2).1 rfl⟩,
                           fun h => (Finset.mem_erase.mp (hmem' w₂ h)).1 rfl, hnd'⟩,
                by intro w hw; simp only [List.flatMap_cons, pcbPortalActors, List.cons_append, List.nil_append, List.mem_cons] at hw
                   rcases hw with rfl | rfl | hw'
                   · exact hw1P
                   · exact hw2P
                   · exact Finset.mem_of_mem_erase (Finset.mem_of_mem_erase (hmem' w hw')),
                by simp only [List.length_cons]; omega,
                hwf', hA', hTy', hExF', hSpF'⟩
      | _ => simp [hop1, PostWalkOp.isPortal] at hw1_isP
    · rw [Finset.not_nonempty_iff_eq_empty] at hne
      subst hne
      exact ⟨[], s, .nil s, by simp, List.nodup_nil, by simp, rfl, hwfS, hA, hTy,
             fun w hw => hOut w hw (by simp), hSp⟩

/-! ### Full Operational Witness Extraction for All 6 `PostCombatBoard` Subphases (Direction `→`) -/

/-- Extract post-walk summary (`walkHex`, `WellFormedPos`, `walk_valid`) from any `IsPCBWalkAct` `FullExec`. -/
theorem extract_walk_summary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₀ s_w : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hwf₀ : WellFormedPos s₀)
    (hwa : ∀ a ∈ acts, IsPCBWalkAct a)
    (hexec : FullExec I s₀ acts s_w) :
    WellFormedPos s_w ∧
    s_w.fAlive = s₀.fAlive ∧
    s_w.fExhausted = s₀.fExhausted ∧
    s_w.fAttacked = s₀.fAttacked ∧
    s_w.fSpawned = s₀.fSpawned ∧
    s_w.fType = s₀.fType ∧
    s_w.fDur = s₀.fDur ∧
    s_w.fSpawnGrant = s₀.fSpawnGrant ∧
    s_w.fLesserGrant = s₀.fLesserGrant ∧
    s_w.fFarGrant = s₀.fFarGrant ∧
    s_w.eFate = s₀.eFate ∧
    s_w.ePos = s₀.ePos ∧
    s_w.eSticky = s₀.eSticky ∧
    s_w.terrains = s₀.terrains ∧
    s_w.blockades = s₀.blockades ∧
    s_w.reinf = s₀.reinf ∧
    (∀ w ∈ s₀.fAlive,
      s_w.fMoveRem w ≤ s₀.fMoveRem w ∧
      (s_w.fPos w = s₀.fPos w ∨
       (w ∉ s₀.fExhausted ∧ w ∉ s₀.fAttacked ∧ w ∉ s₀.fSpawned ∧ ¬ friendlyStickyLocked I s₀ w ∧
        WalkPath I.adj (fStats I s₀ w) I.water s₀.terrains s₀.blockades (enemyHexes s₀)
          (s₀.fMoveRem w - s_w.fMoveRem w) (s₀.fPos w) (s_w.fPos w) ∧
        ∀ e, s₀.eFate e = .keep → s_w.fPos w ≠ s₀.ePos e))) := by
  induction hexec with
  | nil s =>
    refine ⟨hwf₀, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
            fun _ _ => ⟨le_rfl, Or.inl rfl⟩⟩
  | @cons s s_end a tl hen _ ih =>
    have ha := hwa a List.mem_cons_self
    have htl := fun x hx => hwa x (List.mem_cons_of_mem _ hx)
    cases a with
    | move u h steps =>
      obtain ⟨huA, huEx, huAtk, huSp, huSt, hle, hwp, hunocc⟩ := hen
      set s1 := apply I s (.move u h steps)
      have hna := noteAction_board_eq s u
      have hna_r : (noteAction s u).fDur = s.fDur ∧ (noteAction s u).fSpawnGrant = s.fSpawnGrant ∧
          (noteAction s u).fLesserGrant = s.fLesserGrant ∧ (noteAction s u).fFarGrant = s.fFarGrant ∧
          (noteAction s u).eSticky = s.eSticky ∧ (noteAction s u).reinf = s.reinf ∧
          (∀ v, (noteAction s u).fMoveRem v ≤ s.fMoveRem v) ∧
          (noteAction s u).fMoveRem u = s.fMoveRem u := by
        unfold noteAction
        cases s.lastMover with
        | none => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ => le_rfl, rfl⟩
        | some prev =>
          dsimp only; split_ifs with hc
          · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun v => ?_, ?_⟩
            · by_cases hv : v = prev
              · subst hv; simp
              · simp [Function.update_of_ne hv]
            · simp [Function.update_of_ne (Ne.symm hc.1)]
          · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ => le_rfl, rfl⟩
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, by simpa [s1, apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] using hwf₀.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply, hna.1] at h1 h2 hEq
          by_cases hw1 : w₁ = u <;> by_cases hw2 : w₂ = u
          · exact hw1.trans hw2.symm
          · subst hw1; simp only [Function.update_self, Function.update_of_ne hw2, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₂, h2, hEq.symm⟩) hunocc
          · subst hw2; simp only [Function.update_self, Function.update_of_ne hw1, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₁, h1, hEq⟩) hunocc
          · simp only [Function.update_of_ne hw1, Function.update_of_ne hw2, hna.2.1] at hEq
            exact hwf₀.1 w₁ h1 w₂ h2 hEq
        · intro w hw e hke
          simp only [s1, apply, hna.1, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] at hw hke ⊢
          by_cases hwu : w = u
          · subst hwu; simp only [Function.update_self]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · simp only [Function.update_of_ne hwu, hna.2.1]; exact hwf₀.2.2 w hw e hke
      obtain ⟨hwfE, hAE, hExE, hAtkE, hSpE, hTyE, hDuE, hSGE, hLGE, hFGE, hFE, hEPE, hStE, hTE, hBE, hReE, hMvE⟩ :=
        ih hwf1 htl
      have hA1 : s1.fAlive = s.fAlive := hna.1
      have hEx1 : s1.fExhausted = s.fExhausted := hna.2.2.2.2.2.1
      have hAtk1 : s1.fAttacked = s.fAttacked := hna.2.2.2.2.1
      have hSp1 : s1.fSpawned = s.fSpawned := hna.2.2.2.2.2.2.1
      have hTy1 : s1.fType = s.fType := hna.2.2.1
      have hDu1 : s1.fDur = s.fDur := hna_r.1
      have hSG1 : s1.fSpawnGrant = s.fSpawnGrant := hna_r.2.1
      have hF1 : s1.eFate = s.eFate := hna.2.2.2.2.2.2.2.1
      have hEP1 : s1.ePos = s.ePos := hna.2.2.2.2.2.2.2.2.1
      have hSt1 : s1.eSticky = s.eSticky := hna_r.2.2.2.2.1
      have hT1 : s1.terrains = s.terrains := hna.2.2.2.2.2.2.2.2.2.1
      have hB1 : s1.blockades = s.blockades := hna.2.2.2.2.2.2.2.2.2.2
      have hst_eq : ∀ w, fStats I s1 w = fStats I s w := fun w => by simp [fStats, hTy1, hDu1, hSG1]
      have hEh_eq : enemyHexes s1 = enemyHexes s := by simp [enemyHexes, livingEnemies, hF1, hEP1]
      refine ⟨hwfE, hAE.trans hA1, hExE.trans hEx1, hAtkE.trans hAtk1, hSpE.trans hSp1,
              hTyE.trans hTy1, hDuE.trans hDu1, hSGE.trans hSG1, hLGE.trans hna_r.2.2.1,
              hFGE.trans hna_r.2.2.2.1, hFE.trans hF1, hEPE.trans hEP1, hStE.trans hSt1,
              hTE.trans hT1, hBE.trans hB1, hReE.trans hna_r.2.2.2.2.2.1, ?_⟩
      intro w hw
      obtain ⟨hremE, hposE⟩ := hMvE w (hA1.symm ▸ hw)
      by_cases hwu : w = u
      · subst hwu
        have hrem1 : s1.fMoveRem w = s.fMoveRem w - steps := by simp [s1, apply, hna_r.2.2.2.2.2.2.2]
        have hpos1 : s1.fPos w = h := by simp [s1, apply]
        refine ⟨by omega, Or.inr ⟨huEx, huAtk, huSp, huSt, ?_, ?_⟩⟩
        · rcases hposE with heq | hv
          · rw [heq, hpos1]; exact walkPath_mono_steps (by omega) hwp
          · have hwp2 : WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s)
                (s1.fMoveRem w - s_end.fMoveRem w) h (s_end.fPos w) := by
              simpa [hst_eq w, hT1, hB1, hEh_eq, hpos1] using hv.2.2.2.2.1
            exact walkPath_mono_steps (by omega) (walkPath_trans hwp hwp2)
        · intro e hke
          rcases hposE with heq | hv
          · rw [heq, hpos1]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · simpa [hEP1] using hv.2.2.2.2.2 e (hF1.symm ▸ hke)
      · have hrem1 : s1.fMoveRem w ≤ s.fMoveRem w := by
          simp only [s1, apply, Function.update_of_ne hwu]; exact hna_r.2.2.2.2.2.2.1 w
        have hpos1 : s1.fPos w = s.fPos w := by simp [s1, apply, Function.update_of_ne hwu]
        refine ⟨le_trans hremE hrem1, ?_⟩
        rcases hposE with heq | hv
        · exact Or.inl (heq.trans hpos1)
        · right
          refine ⟨hEx1 ▸ hv.1, hAtk1 ▸ hv.2.1, hSp1 ▸ hv.2.2.1, ?_, ?_, ?_⟩
          · intro hlock; apply hv.2.2.2.1
            obtain ⟨hm, e, hke, hst, hadj⟩ := hlock
            exact ⟨by simpa [fIsMinion, hTy1] using hm, e, hF1.symm ▸ hke, hSt1.symm ▸ hst, by simpa [hpos1, hEP1] using hadj⟩
          · have hwp' : WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s)
                (s1.fMoveRem w - s_end.fMoveRem w) (s.fPos w) (s_end.fPos w) := by
              simpa [hst_eq w, hT1, hB1, hEh_eq, hpos1] using hv.2.2.2.2.1
            exact walkPath_mono_steps (by omega) hwp'
          · intro e hke; simpa [hEP1] using hv.2.2.2.2.2 e (hF1.symm ▸ hke)
    | moveCycle M dest =>
      obtain ⟨_, _, hall, hclosed, hinj⟩ := hen
      set s1 := apply I s (.moveCycle M dest)
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, hwf₀.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply] at h1 h2 hEq
          by_cases m1 : w₁ ∈ M <;> by_cases m2 : w₂ ∈ M
          · simp only [m1, m2, ↓reduceIte] at hEq; exact hinj w₁ m1 w₂ m2 hEq
          · simp only [m1, m2, ↓reduceIte] at hEq
            obtain ⟨v, hvM, hvP⟩ := hclosed w₁ m1
            have hvw : v = w₂ := hwf₀.1 v (hall v hvM).1 w₂ h2 (hvP.symm.trans hEq)
            exact absurd (hvw ▸ hvM) m2
          · simp only [m1, m2, ↓reduceIte] at hEq
            obtain ⟨v, hvM, hvP⟩ := hclosed w₂ m2
            have hvw : v = w₁ := hwf₀.1 v (hall v hvM).1 w₁ h1 (hvP.symm.trans hEq.symm)
            exact absurd (hvw ▸ hvM) m1
          · simp only [m1, m2, ↓reduceIte] at hEq; exact hwf₀.1 w₁ h1 w₂ h2 hEq
        · intro w hw e hke
          simp only [s1, apply] at hw hke ⊢
          by_cases hm : w ∈ M
          · simp only [hm, ↓reduceIte]
            obtain ⟨v, hvM, hvP⟩ := hclosed w hm
            rw [hvP]; exact hwf₀.2.2 v (hall v hvM).1 e hke
          · simp only [hm, ↓reduceIte]; exact hwf₀.2.2 w hw e hke
      obtain ⟨hwfE, hAE, hExE, hAtkE, hSpE, hTyE, hDuE, hSGE, hLGE, hFGE, hFE, hEPE, hStE, hTE, hBE, hReE, hMvE⟩ :=
        ih hwf1 htl
      refine ⟨hwfE, hAE, hExE, hAtkE, hSpE, hTyE, hDuE, hSGE, hLGE, hFGE, hFE, hEPE, hStE, hTE, hBE, hReE, ?_⟩
      intro w hw
      obtain ⟨hremE, hposE⟩ := hMvE w hw
      by_cases hm : w ∈ M
      · have hw_info := hall w hm
        have hrem1 : s1.fMoveRem w = 0 := by simp [s1, apply, hm]
        have hremE0 : s_end.fMoveRem w = 0 := by omega
        have hpos1 : s1.fPos w = dest w := by simp [s1, apply, hm]
        refine ⟨by omega, Or.inr ⟨hw_info.2.1, hw_info.2.2.1, hw_info.2.2.2.1, hw_info.2.2.2.2.1, ?_, ?_⟩⟩
        · rcases hposE with heq | hv
          · rw [heq, hpos1, hremE0, Nat.sub_zero]; exact hw_info.2.2.2.2.2
          · rw [hrem1, hremE0, Nat.sub_zero] at hv
            have hEq := walkPath_zero_eq hv.2.2.2.2.1
            rw [← hEq, hpos1, hremE0, Nat.sub_zero]; exact hw_info.2.2.2.2.2
        · intro e hke
          rcases hposE with heq | hv
          · rw [heq, hpos1]
            obtain ⟨v, hvM, hvP⟩ := hclosed w hm
            rw [hvP]; exact hwf₀.2.2 v (hall v hvM).1 e hke
          · exact hv.2.2.2.2.2 e hke
      · have hrem1 : s1.fMoveRem w ≤ s.fMoveRem w := by
          simp only [s1, apply, hm, ↓reduceIte]; split_ifs <;> [exact Nat.zero_le _; exact le_rfl]
        have hpos1 : s1.fPos w = s.fPos w := by simp [s1, apply, hm]
        refine ⟨le_trans hremE hrem1, ?_⟩
        rcases hposE with heq | hv
        · exact Or.inl (heq.trans hpos1)
        · right
          refine ⟨hv.1, hv.2.1, hv.2.2.1, ?_, ?_, hv.2.2.2.2.2⟩
          · intro hlock; apply hv.2.2.2.1
            obtain ⟨hmin, e, hke, hst, hadj⟩ := hlock
            exact ⟨by simpa [s1, apply, fIsMinion] using hmin, e, hke, hst, by rw [hpos1]; exact hadj⟩
          · have hwp' : WalkPath I.adj (fStats I s w) I.water s.terrains s.blockades (enemyHexes s)
                (s1.fMoveRem w - s_end.fMoveRem w) (s.fPos w) (s_end.fPos w) := by
              have h1 := hv.2.2.2.2.1
              have hfs : fStats I s1 w = fStats I s w := rfl
              have heh : enemyHexes s1 = enemyHexes s := rfl
              rw [hfs, heh, hpos1] at h1; exact h1
            exact walkPath_mono_steps (by omega) hwp'
    | _ => simp [IsPCBWalkAct] at ha

/-- Extract exile summary from any `IsPCBExileAct` `FullExec`. -/
theorem extract_exile_summary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₀ s' : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hwf₀ : WellFormedPos s₀)
    (hexA : ∀ a ∈ acts, IsPCBExileAct a)
    (hexec : FullExec I s₀ acts s') :
    WellFormedPos s' ∧
    s' = { s₀ with fAlive := s'.fAlive } ∧
    s'.fAlive ⊆ s₀.fAlive ∧
    (∀ w ∈ s₀.fAlive, w ∉ s'.fAlive → I.allowExile = true ∧ fIsMinion I s₀ w = true) ∧
    (∀ w ∈ s₀.fAlive, w ∉ s'.fAlive → FullAct.exile w ∈ acts) := by
  induction hexec with
  | nil s => exact ⟨hwf₀, rfl, Finset.Subset.refl _, fun _ hw hn => absurd hw hn, fun _ hw hn => absurd hw hn⟩
  | @cons s s_end a tl hen _ ih =>
    have ha := hexA a List.mem_cons_self
    cases a with
    | exile u =>
      obtain ⟨hallow, huA, hmin⟩ := hen
      set s1 := apply I s (.exile u)
      have hwf1 : WellFormedPos s1 :=
        ⟨fun w₁ h1 w₂ h2 hEq => hwf₀.1 w₁ (Finset.mem_of_mem_erase h1) w₂ (Finset.mem_of_mem_erase h2) hEq,
         hwf₀.2.1, fun w hw e hk => hwf₀.2.2 w (Finset.mem_of_mem_erase hw) e hk⟩
      obtain ⟨hwfE, hstE, hsubE, hinfoE, hmemE⟩ := ih hwf1 (fun x hx => hexA x (List.mem_cons_of_mem _ hx))
      refine ⟨hwfE, ?_, Finset.Subset.trans hsubE (Finset.erase_subset u s.fAlive), ?_, ?_⟩
      · rw [hstE]; rfl
      · intro w hw hne
        by_cases hwu : w = u
        · subst hwu; exact ⟨hallow, hmin⟩
        · exact hinfoE w (Finset.mem_erase.mpr ⟨hwu, hw⟩) hne
      · intro w hw hne
        by_cases hwu : w = u
        · subst hwu; exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (hmemE w (Finset.mem_erase.mpr ⟨hwu, hw⟩) hne)
    | _ => simp [IsPCBExileAct] at ha

/-- Extract Cat 3b `spawns : Finset (SpawnRecord S H T (FUnit U S))` (with `repoHex := none`) and
exact budget accounting from any `IsPCBSpawnAct` `FullExec`! -/
theorem extract_spawn_summary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs s_ex1 s_sp : FullTurnSt U E S H T)
    (acts_sp : List (FullAct U E S H T))
    (hclean : PCBCleanEntry I s_cs)
    (hwf1 : WellFormedPos s_ex1)
    (_hsub1 : s_ex1.fAlive ⊆ s_cs.fAlive)
    (_hPos1 : ∀ w ∈ s_ex1.fAlive, s_ex1.fPos w = s_ex1.fPos w) -- witness-free: uses `s_ex1.fPos`!
    (hEx1 : s_ex1.fExhausted = s_cs.fExhausted)
    (hAtk1 : s_ex1.fAttacked = s_cs.fAttacked)
    (hTy1 : s_ex1.fType = s_cs.fType)
    (hDu1 : s_ex1.fDur = s_cs.fDur)
    (hSG1 : s_ex1.fSpawnGrant = s_cs.fSpawnGrant)
    (hLG1 : ∀ w, s_ex1.fLesserGrant w = 0)
    (hFG1 : ∀ w, s_ex1.fFarGrant w = 0)
    (hF1 : s_ex1.eFate = s_cs.eFate)
    (hEP1 : s_ex1.ePos = s_cs.ePos)
    (hT1 : s_ex1.terrains = s_cs.terrains)
    (hB1 : s_ex1.blockades = s_cs.blockades)
    (hRe1 : s_ex1.reinf = s_cs.reinf)
    (hspA : ∀ a ∈ acts_sp, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a)
    (hexec : FullExec I s_ex1 acts_sp s_sp) :
    ∃ spawns : Finset (SpawnRecord S H T (FUnit U S)),
      WellFormedPos s_sp ∧
      s_sp.fAlive = s_ex1.fAlive ∪ spawns.image (fun r => Sum.inr r.slot) ∧
      (∀ w ∈ s_ex1.fAlive, s_sp.fPos w = s_ex1.fPos w ∧ s_sp.fType w = s_cs.fType w ∧
        s_sp.fDur w = s_cs.fDur w) ∧
      (∀ r ∈ spawns, r.repoHex = none ∧
        s_sp.fPos (Sum.inr r.slot) = r.spawnHex ∧
        s_sp.fType (Sum.inr r.slot) = r.utype ∧
        s_sp.fDur (Sum.inr r.slot) = FriendlyDurs.empty ∧
        Sum.inr r.slot ∉ s_cs.fAlive ∧
        r.anchor ∈ s_ex1.fAlive ∧ r.anchor ∉ s_cs.fExhausted ∧
        canEnterHex (I.typeStats r.utype) I.water s_cs.terrains s_cs.blockades r.spawnHex ∧
        (∀ e, s_cs.eFate e = .keep → r.spawnHex ≠ s_cs.ePos e) ∧
        (∀ w ∈ s_ex1.fAlive, r.spawnHex ≠ s_ex1.fPos w) ∧
        (match r.mode with
         | .native => (fStats I s_cs r.anchor).spawn = true ∧ I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
         | .spawnSpell => fIsMinion I s_cs r.anchor = true ∧ I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
         | .lesserSpawn => fIsMinion I s_cs r.anchor = true ∧ fBannerCount I s_cs r.anchor < 3 ∧
             I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
         | .farspawn => fBannerCount I s_cs r.anchor < 3 ∧
             (I.adj (s_ex1.fPos r.anchor) r.spawnHex = true ∨ I.dist2 (s_ex1.fPos r.anchor) r.spawnHex = true)
         | .raiseZombie => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
             I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
         | .raiseZombieFar => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
             fBannerCount I s_cs r.anchor < 3 ∧
             (I.adj (s_ex1.fPos r.anchor) r.spawnHex = true ∨ I.dist2 (s_ex1.fPos r.anchor) r.spawnHex = true))) ∧
      (∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.slot = r₂.slot → r₁ = r₂) ∧
      (∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.spawnHex = r₂.spawnHex → r₁ = r₂) ∧
      ((spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s_cs.reinf ∧
      ((spawns.filter (fun r => r.mode = .spawnSpell)).image SpawnRecord.anchor).card ≤ pcbCountSpell .spawn acts_sp ∧
      (spawns.filter (fun r => r.mode = .lesserSpawn)).card ≤ pcbCountSpell .lesser_spawn acts_sp ∧
      (spawns.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar)).card ≤ pcbCountSpell .farspawn acts_sp ∧
      (spawns.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar)).card ≤ pcbCountSpell .raise_zombie acts_sp ∧
      s_sp.fAttacked = s_cs.fAttacked ∧
      s_sp.eFate = s_cs.eFate ∧ s_sp.ePos = s_cs.ePos ∧
      s_sp.terrains = s_cs.terrains ∧ s_sp.blockades = s_cs.blockades := by
  -- Generalize over intermediate state `s` (starting from `s_ex1`) tracking `fSpawnGrant`, `fLesserGrant`, `fFarGrant`!
  suffices hgen : ∀ {s s_end : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)},
      FullExec I s acts s_end →
      (∀ a ∈ acts, IsPCBSpawnAct a ∧ pcbSpawnSlotFresh s_cs.fAlive a) →
      WellFormedPos s →
      s_ex1.fAlive ⊆ s.fAlive →
      (∀ w ∈ s.fAlive, w ∈ s_ex1.fAlive ∨ (w ∉ s_cs.fAlive ∧ w ∈ s.fExhausted)) →
      (∀ w ∈ s_ex1.fAlive, s.fPos w = s_ex1.fPos w ∧ s.fType w = s_cs.fType w ∧
        s.fDur w = s_cs.fDur w ∧ (w ∈ s.fExhausted ↔ w ∈ s_cs.fExhausted)) →
      (∀ w ∈ s_ex1.fAlive, w ∈ s.fSpawnGrant → w ∈ s_cs.fSpawnGrant ∨ fIsMinion I s_cs w = true) →
      (∀ w, 0 < s.fLesserGrant w → w ∈ s_ex1.fAlive ∧ fIsMinion I s_cs w = true ∧ fBannerCount I s_cs w < 3) →
      (∀ w, 0 < s.fFarGrant w → w ∈ s_ex1.fAlive ∧ fBannerCount I s_cs w < 3) →
      s.fAttacked = s_cs.fAttacked →
      s.eFate = s_cs.eFate → s.ePos = s_cs.ePos →
      s.terrains = s_cs.terrains → s.blockades = s_cs.blockades →
      ∃ spawns : Finset (SpawnRecord S H T (FUnit U S)),
        WellFormedPos s_end ∧
        s_end.fAlive = s.fAlive ∪ spawns.image (fun r => Sum.inr r.slot) ∧
        (∀ r ∈ spawns, Sum.inr r.slot ∉ s.fAlive) ∧
        (∀ w ∈ s.fAlive, s_end.fPos w = s.fPos w ∧ s_end.fType w = s.fType w ∧ s_end.fDur w = s.fDur w) ∧
        (∀ r ∈ spawns, r.repoHex = none ∧
          s_end.fPos (Sum.inr r.slot) = r.spawnHex ∧
          s_end.fType (Sum.inr r.slot) = r.utype ∧
          s_end.fDur (Sum.inr r.slot) = FriendlyDurs.empty ∧
          Sum.inr r.slot ∉ s_cs.fAlive ∧
          r.anchor ∈ s_ex1.fAlive ∧ r.anchor ∉ s_cs.fExhausted ∧
          canEnterHex (I.typeStats r.utype) I.water s_cs.terrains s_cs.blockades r.spawnHex ∧
          (∀ e, s_cs.eFate e = .keep → r.spawnHex ≠ s_cs.ePos e) ∧
          (∀ w ∈ s.fAlive, r.spawnHex ≠ s.fPos w) ∧
          (match r.mode with
           | .native => (fStats I s_cs r.anchor).spawn = true ∧ I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
           | .spawnSpell => fIsMinion I s_cs r.anchor = true ∧ I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
           | .lesserSpawn => fIsMinion I s_cs r.anchor = true ∧ fBannerCount I s_cs r.anchor < 3 ∧
               I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
           | .farspawn => fBannerCount I s_cs r.anchor < 3 ∧
               (I.adj (s_ex1.fPos r.anchor) r.spawnHex = true ∨ I.dist2 (s_ex1.fPos r.anchor) r.spawnHex = true)
           | .raiseZombie => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
               I.adj (s_ex1.fPos r.anchor) r.spawnHex = true
           | .raiseZombieFar => fIsMinion I s_cs r.anchor = true ∧ r.utype = I.zombieType ∧
               fBannerCount I s_cs r.anchor < 3 ∧
               (I.adj (s_ex1.fPos r.anchor) r.spawnHex = true ∨ I.dist2 (s_ex1.fPos r.anchor) r.spawnHex = true))) ∧
        (∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.slot = r₂.slot → r₁ = r₂) ∧
        (∀ r₁ ∈ spawns, ∀ r₂ ∈ spawns, r₁.spawnHex = r₂.spawnHex → r₁ = r₂) ∧
        ((spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s.reinf ∧
        (∀ r ∈ spawns, r.mode = .spawnSpell → r.anchor ∈ s_end.fSpawnGrant \ s_cs.fSpawnGrant) ∧
        (s_end.fSpawnGrant \ s.fSpawnGrant).card ≤ pcbCountSpell .spawn acts ∧
        (∑ w ∈ s_ex1.fAlive, s_end.fLesserGrant w) + (spawns.filter (fun r => r.mode = .lesserSpawn)).card ≤
          (∑ w ∈ s_ex1.fAlive, s.fLesserGrant w) + pcbCountSpell .lesser_spawn acts ∧
        (∑ w ∈ s_ex1.fAlive, s_end.fFarGrant w) + (spawns.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar)).card ≤
          (∑ w ∈ s_ex1.fAlive, s.fFarGrant w) + pcbCountSpell .farspawn acts ∧
        (spawns.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar)).card ≤ pcbCountSpell .raise_zombie acts ∧
        s_end.fAttacked = s_cs.fAttacked ∧
        s_end.eFate = s_cs.eFate ∧ s_end.ePos = s_cs.ePos ∧
        s_end.terrains = s_cs.terrains ∧ s_end.blockades = s_cs.blockades by
    obtain ⟨spawns, hwfE, hAlE, _, hExK, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
      hgen hexec hspA hwf1 (Finset.Subset.refl _) (fun w hw => Or.inl hw)
        (fun w _ => ⟨rfl, by rw [hTy1], by rw [hDu1], by rw [hEx1]⟩)
        (fun w _ hw => Or.inl (hSG1 ▸ hw))
        (fun w hw => by rw [hLG1 w] at hw; omega)
        (fun w hw => by rw [hFG1 w] at hw; omega)
        hAtk1 hF1 hEP1 hT1 hB1
    refine ⟨spawns, hwfE, hAlE, fun w hw => by simpa [hTy1, hDu1] using hExK w hw, hSpInfo, hSlInj, hHxInj,
            hRe1 ▸ hReOk, ?_, ?_, ?_, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩
    · refine le_trans (Finset.card_le_card ?_) (hSG1 ▸ hSpGC)
      intro a ha
      rcases Finset.mem_image.mp ha with ⟨r, hr, rfl⟩
      exact hSpGSub r (Finset.mem_filter.mp hr).1 (Finset.mem_filter.mp hr).2
    · have h0 : ∑ w ∈ s_ex1.fAlive, s_ex1.fLesserGrant w = 0 := Finset.sum_eq_zero (fun w _ => hLG1 w)
      omega
    · have h0 : ∑ w ∈ s_ex1.fAlive, s_ex1.fFarGrant w = 0 := Finset.sum_eq_zero (fun w _ => hFG1 w)
      omega
  intro s s_end acts hex
  induction hex with
  | nil s =>
    intro _ hwfS _ _ _ _ _ _ hAtkS hFS hEPS hTS hBS
    exact ⟨∅, hwfS, by simp, by simp, fun _ _ => ⟨rfl, rfl, rfl⟩, by simp, by simp, by simp,
           by simp, by simp, by simp, by simp [pcbCountSpell], by simp [pcbCountSpell], by simp [pcbCountSpell],
           hAtkS, hFS, hEPS, hTS, hBS⟩
  | @cons s s_end a tl hen _ ih =>
    intro hspS hwfS hsubS hExOrNew hExKeep hSG_inv hLG_inv hFG_inv hAtkS hFS hEPS hTS hBS
    have ha := hspS a List.mem_cons_self
    have htl := fun x hx => hspS x (List.mem_cons_of_mem _ hx)
    cases a with
    | castSpawnGrant u =>
      obtain ⟨_, hmin, _⟩ := hen
      set s1 := apply I s (.castSpawnGrant u)
      obtain ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
        ih htl hwfS hsubS hExOrNew hExKeep
          (fun w hw1 hwSG => by
            simp only [s1, apply, chargeSpell, Finset.mem_insert] at hwSG
            rcases hwSG with rfl | hw'
            · right; simpa [fIsMinion, (hExKeep w hw1).2.1] using hmin
            · exact hSG_inv w hw1 hw')
          hLG_inv hFG_inv hAtkS hFS hEPS hTS hBS
      have hsdiff_card : (s_end.fSpawnGrant \ s.fSpawnGrant).card ≤ (s_end.fSpawnGrant \ s1.fSpawnGrant).card + 1 := by
        have hsub_sd : s_end.fSpawnGrant \ s.fSpawnGrant ⊆ insert u (s_end.fSpawnGrant \ s1.fSpawnGrant) := by
          intro x hx; simp only [s1, apply, chargeSpell, Finset.mem_sdiff, Finset.mem_insert] at hx ⊢
          by_cases hxu : x = u; exact Or.inl hxu; exact Or.inr ⟨hx.1, fun h => h.elim hxu hx.2⟩
        exact le_trans (Finset.card_le_card hsub_sd) (Finset.card_insert_le _ _)
      exact ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub,
             by simp only [pcbCountSpell, beq_self_eq_true, ↓reduceIte]; omega,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hLAcc,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hFAcc,
             by simpa [pcbCountSpell] using hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩
    | castLesserSpawn u =>
      obtain ⟨huA, hmin, huNex, hban, _⟩ := hen
      have hu_ex1 : u ∈ s_ex1.fAlive := (hExOrNew u huA).resolve_right (fun h => huNex h.2)
      have hban_cs : fBannerCount I s_cs u < 3 := by
        have h1 := (hExKeep u hu_ex1).2.2.1
        unfold fBannerCount at hban ⊢
        rw [h1] at hban; rw [hclean.2.2.2.1 u, hclean.2.2.2.2.1 u]; omega
      set s1 := apply I s (.castLesserSpawn u)
      have hsumL : ∑ w ∈ s_ex1.fAlive, s1.fLesserGrant w = (∑ w ∈ s_ex1.fAlive, s.fLesserGrant w) + 1 := by
        simp only [s1, apply, chargeSpell]
        rw [← Finset.add_sum_erase _ _ hu_ex1, ← Finset.add_sum_erase _ _ hu_ex1, Function.update_self]
        have hrest : ∑ x ∈ s_ex1.fAlive.erase u, Function.update s.fLesserGrant u (s.fLesserGrant u + 1) x =
            ∑ x ∈ s_ex1.fAlive.erase u, s.fLesserGrant x :=
          Finset.sum_congr rfl fun x hx => by simp [Function.update_of_ne (Finset.mem_erase.mp hx).1]
        rw [hrest]; omega
      obtain ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
        ih htl hwfS hsubS hExOrNew hExKeep hSG_inv
          (fun w hw => by
            simp only [s1, apply, chargeSpell] at hw
            by_cases hwu : w = u
            · subst hwu; exact ⟨hu_ex1, by simpa [fIsMinion, (hExKeep w hu_ex1).2.1] using hmin, hban_cs⟩
            · rw [Function.update_of_ne hwu] at hw; exact hLG_inv w hw)
          hFG_inv hAtkS hFS hEPS hTS hBS
      exact ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hSpGC,
             by rw [hsumL] at hLAcc; simp only [pcbCountSpell, beq_self_eq_true, ↓reduceIte]; omega,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hFAcc,
             by simpa [pcbCountSpell] using hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩
    | castFarspawn u =>
      obtain ⟨huA, huNex, hban, _⟩ := hen
      have hu_ex1 : u ∈ s_ex1.fAlive := (hExOrNew u huA).resolve_right (fun h => huNex h.2)
      have hban_cs : fBannerCount I s_cs u < 3 := by
        have h1 := (hExKeep u hu_ex1).2.2.1
        unfold fBannerCount at hban ⊢
        rw [h1] at hban; rw [hclean.2.2.2.1 u, hclean.2.2.2.2.1 u]; omega
      set s1 := apply I s (.castFarspawn u)
      have hsumF : ∑ w ∈ s_ex1.fAlive, s1.fFarGrant w = (∑ w ∈ s_ex1.fAlive, s.fFarGrant w) + 1 := by
        simp only [s1, apply, chargeSpell]
        rw [← Finset.add_sum_erase _ _ hu_ex1, ← Finset.add_sum_erase _ _ hu_ex1, Function.update_self]
        have hrest : ∑ x ∈ s_ex1.fAlive.erase u, Function.update s.fFarGrant u (s.fFarGrant u + 1) x =
            ∑ x ∈ s_ex1.fAlive.erase u, s.fFarGrant x :=
          Finset.sum_congr rfl fun x hx => by simp [Function.update_of_ne (Finset.mem_erase.mp hx).1]
        rw [hrest]; omega
      obtain ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
        ih htl hwfS hsubS hExOrNew hExKeep hSG_inv hLG_inv
          (fun w hw => by
            simp only [s1, apply, chargeSpell] at hw
            by_cases hwu : w = u
            · subst hwu; exact ⟨hu_ex1, hban_cs⟩
            · rw [Function.update_of_ne hwu] at hw; exact hFG_inv w hw)
          hAtkS hFS hEPS hTS hBS
      exact ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hSpGC,
             by simpa [pcbCountSpell, s1, apply, chargeSpell] using hLAcc,
             by rw [hsumF] at hFAcc; simp only [pcbCountSpell, beq_self_eq_true, ↓reduceIte]; omega,
             by simpa [pcbCountSpell] using hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩
    | spawnUnit slot t h anc =>
      obtain ⟨hslot_nm, ht_re, hunocc, hEnter, hancA, hancNex, hmode_en⟩ := hen
      have hslot_ncs : Sum.inr slot ∉ s_cs.fAlive := ha.2
      have hanc_ex1 : anc ∈ s_ex1.fAlive := (hExOrNew anc hancA).resolve_right (fun hx => hancNex hx.2)
      have hanc_info := hExKeep anc hanc_ex1
      have hanc_nex_cs : anc ∉ s_cs.fExhausted := fun hx => hancNex (hanc_info.2.2.2.mpr hx)
      set s1 := apply I s (.spawnUnit slot t h anc)
      have hna := noteAction_board_eq s anc
      have hna_r : (noteAction s anc).fDur = s.fDur ∧ (noteAction s anc).fSpawnGrant = s.fSpawnGrant ∧
          (noteAction s anc).fLesserGrant = s.fLesserGrant ∧ (noteAction s anc).fFarGrant = s.fFarGrant ∧
          (noteAction s anc).reinf = s.reinf := by
        unfold noteAction; cases s.lastMover <;> [simp; (dsimp only; split_ifs <;> simp)]
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, by simpa [s1, apply, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] using hwfS.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply, hna.1, Finset.mem_insert] at h1 h2 hEq
          rcases h1 with rfl | h1' <;> rcases h2 with rfl | h2'
          · rfl
          · have hne : w₂ ≠ Sum.inr slot := fun h => hslot_nm (h ▸ h2')
            simp only [Function.update_self, Function.update_of_ne hne, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₂, h2', hEq.symm⟩) hunocc
          · have hne : w₁ ≠ Sum.inr slot := fun h => hslot_nm (h ▸ h1')
            simp only [Function.update_self, Function.update_of_ne hne, hna.2.1] at hEq
            exact absurd (Or.inl ⟨w₁, h1', hEq⟩) hunocc
          · have hne1 : w₁ ≠ Sum.inr slot := fun h => hslot_nm (h ▸ h1')
            have hne2 : w₂ ≠ Sum.inr slot := fun h => hslot_nm (h ▸ h2')
            simp only [Function.update_of_ne hne1, Function.update_of_ne hne2, hna.2.1] at hEq
            exact hwfS.1 w₁ h1' w₂ h2' hEq
        · intro w hw e hke
          simp only [s1, apply, hna.1, Finset.mem_insert, hna.2.2.2.2.2.2.2.1, hna.2.2.2.2.2.2.2.2.1] at hw hke ⊢
          rcases hw with rfl | hw'
          · simp only [Function.update_self]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · have hne : w ≠ Sum.inr slot := fun h => hslot_nm (h ▸ hw')
            simp only [Function.update_of_ne hne, hna.2.1]; exact hwfS.2.2 w hw' e hke
      -- Determine exact `SpawnMode` matching `apply (.spawnUnit ...)`:
      let nativeOk : Bool := (fStats I (noteAction s anc) anc).spawn && I.adj ((noteAction s anc).fPos anc) h
      let useLesser : Bool := !nativeOk && decide (0 < (noteAction s anc).fLesserGrant anc) && I.adj ((noteAction s anc).fPos anc) h
      let useFar : Bool := !nativeOk && !useLesser
      let m : SpawnMode :=
        if nativeOk then
          if (fStats I s_cs anc).spawn then .native else .spawnSpell
        else if useLesser then .lesserSpawn else .farspawn
      let r0 : SpawnRecord S H T (FUnit U S) := ⟨slot, t, h, none, anc, m⟩
      have hLG1_inv : ∀ w, 0 < s1.fLesserGrant w → w ∈ s_ex1.fAlive ∧ fIsMinion I s_cs w = true ∧ fBannerCount I s_cs w < 3 := by
        intro w hw; apply hLG_inv w
        simp only [s1, apply, hna_r.2.2.1] at hw
        split_ifs at hw
        · by_cases hwa : w = anc
          · subst hwa; simp only [Function.update_self] at hw; omega
          · rw [Function.update_of_ne hwa] at hw; exact hw
        · exact hw
      have hFG1_inv : ∀ w, 0 < s1.fFarGrant w → w ∈ s_ex1.fAlive ∧ fBannerCount I s_cs w < 3 := by
        intro w hw; apply hFG_inv w
        simp only [s1, apply, hna_r.2.2.2.1] at hw
        split_ifs at hw
        · by_cases hwa : w = anc
          · subst hwa; simp only [Function.update_self] at hw; omega
          · rw [Function.update_of_ne hwa] at hw; exact hw
        · exact hw
      have hEx1_keep : ∀ w ∈ s_ex1.fAlive, s1.fPos w = s_ex1.fPos w ∧ s1.fType w = s_cs.fType w ∧
          s1.fDur w = s_cs.fDur w ∧ (w ∈ s1.fExhausted ↔ w ∈ s_cs.fExhausted) := by
        intro w hw
        have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hsubS hw)
        have hi := hExKeep w hw
        simp [s1, apply, hne, hi]
      obtain ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
        ih htl hwf1 (Finset.Subset.trans hsubS (by simp [s1, apply, Finset.subset_insert]))
          (fun w hw => by
            simp only [s1, apply, hna.1, Finset.mem_insert] at hw
            rcases hw with rfl | hw'
            · right; exact ⟨hslot_ncs, by simp [s1, apply]⟩
            · rcases hExOrNew w hw' with h1 | h2
              · exact Or.inl h1
              · right; exact ⟨h2.1, by simp [s1, apply, h2.2]⟩)
          hEx1_keep (by simpa [s1, apply, hna_r.2.1] using hSG_inv) hLG1_inv hFG1_inv
          (by simpa [s1, apply, hna.2.2.2.2.1] using hAtkS)
          (by simpa [s1, apply, hna.2.2.2.2.2.2.2.1] using hFS)
          (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.1] using hEPS)
          (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.2.1] using hTS)
          (by simpa [s1, apply, hna.2.2.2.2.2.2.2.2.2.2] using hBS)
      have hr0_nmem : r0 ∉ spawns := fun hr0 => hNmemE r0 hr0 (by simp [r0, s1, apply])
      have hs1_slot_al : Sum.inr slot ∈ s1.fAlive := by simp [s1, apply]
      have hr0_end := hExKE (Sum.inr slot) hs1_slot_al
      -- Verify `r0` mode invariants and grant decrements:
      have hmode_valid :
          match r0.mode with
          | .native => (fStats I s_cs anc).spawn = true ∧ I.adj (s_ex1.fPos anc) h = true
          | .spawnSpell => fIsMinion I s_cs anc = true ∧ I.adj (s_ex1.fPos anc) h = true
          | .lesserSpawn => fIsMinion I s_cs anc = true ∧ fBannerCount I s_cs anc < 3 ∧ I.adj (s_ex1.fPos anc) h = true
          | .farspawn => fBannerCount I s_cs anc < 3 ∧ (I.adj (s_ex1.fPos anc) h = true ∨ I.dist2 (s_ex1.fPos anc) h = true)
          | .raiseZombie => fIsMinion I s_cs anc = true ∧ t = I.zombieType ∧ I.adj (s_ex1.fPos anc) h = true
          | .raiseZombieFar => fIsMinion I s_cs anc = true ∧ t = I.zombieType ∧ fBannerCount I s_cs anc < 3 ∧ (I.adj (s_ex1.fPos anc) h = true ∨ I.dist2 (s_ex1.fPos anc) h = true) := by
        dsimp only [r0, m]
        by_cases hnat : nativeOk = true
        · simp only [hnat]
          have hnat' : (fStats I s anc).spawn = true ∧ I.adj (s_ex1.fPos anc) h = true := by
            simpa [nativeOk, fStats, hna.2.1, hna.2.2.1, hna_r.1, hna_r.2.1, hanc_info.1] using hnat
          by_cases hcs_sp : (fStats I s_cs anc).spawn = true
          · simp only [hcs_sp]; exact ⟨trivial, hnat'.2⟩
          · simp only [hcs_sp]
            have hanc_sg : anc ∈ s.fSpawnGrant := by
              have h1 := hnat'.1
              simp only [fStats, effectiveFriendlyStats, hanc_info.2.1, hanc_info.2.2.1, Bool.or_eq_true, decide_eq_true_eq] at h1
              have h2 : (I.typeStats (s_cs.fType anc)).spawn = false ∧ anc ∉ s_cs.fSpawnGrant := by
                simp only [fStats, effectiveFriendlyStats, Bool.or_eq_true, decide_eq_true_eq, not_or] at hcs_sp
                exact ⟨Bool.eq_false_iff.mpr hcs_sp.1, hcs_sp.2⟩
              exact h1.resolve_left (by simp [h2.1])
            have hanc_ncs : anc ∉ s_cs.fSpawnGrant := by
              simp only [fStats, effectiveFriendlyStats, Bool.or_eq_true, decide_eq_true_eq, not_or] at hcs_sp
              exact hcs_sp.2
            exact ⟨(hSG_inv anc hanc_ex1 hanc_sg).resolve_left hanc_ncs, hnat'.2⟩
        · simp only [hnat]
          by_cases hles : useLesser = true
          · simp only [hles]
            have hles' : 0 < s.fLesserGrant anc ∧ I.adj (s_ex1.fPos anc) h = true := by
              have h1 := hles
              simp only [useLesser, noteAction_fLesserGrant, noteAction_fPos, hanc_info.1, Bool.and_eq_true, decide_eq_true_eq] at h1
              exact ⟨h1.1.2, h1.2⟩
            have hli := hLG_inv anc hles'.1
            exact ⟨hli.2.1, hli.2.2, hles'.2⟩
          · simp only [hles]
            have hfar' : 0 < s.fFarGrant anc ∧ (I.adj (s_ex1.fPos anc) h = true ∨ I.dist2 (s_ex1.fPos anc) h = true) := by
              rcases hmode_en with h1 | h2 | h3
              · exfalso; apply hnat
                simp [nativeOk, h1.1, h1.2]
              · exfalso; apply hles
                have hnf : nativeOk = false := Bool.eq_false_iff.mpr hnat
                simp [useLesser, hnf, h2.1, h2.2]
              · simpa [hanc_info.1] using h3
            exact ⟨(hFG_inv anc hfar'.1).2, hfar'.2⟩
      have hspG_r0 : r0.mode = .spawnSpell → r0.anchor ∈ s_end.fSpawnGrant \ s_cs.fSpawnGrant := by
        intro hm
        have hnat : nativeOk = true ∧ (fStats I s_cs anc).spawn = false := by
          by_cases h1 : nativeOk = true
          · by_cases h2 : (fStats I s_cs anc).spawn = true
            · simp [r0, m, h1, h2] at hm
            · exact ⟨h1, Bool.eq_false_iff.mpr h2⟩
          · by_cases h3 : useLesser = true <;> simp [r0, m, h1, h3] at hm
        have hanc_sg : anc ∈ s.fSpawnGrant := by
          have h1 : (fStats I s anc).spawn = true := by
            have := (Bool.and_eq_true _ _).mp hnat.1
            simpa using this.1
          simp only [fStats, effectiveFriendlyStats, hanc_info.2.1, hanc_info.2.2.1, Bool.or_eq_true, decide_eq_true_eq] at h1
          have h2 : (I.typeStats (s_cs.fType anc)).spawn = false := by
            have := hnat.2; simp only [fStats, effectiveFriendlyStats, Bool.or_eq_false_iff] at this; exact this.1
          exact h1.resolve_left (by simp [h2])
        have hanc_ncs : anc ∉ s_cs.fSpawnGrant := by
          have := hnat.2; simp only [fStats, effectiveFriendlyStats, Bool.or_eq_false_iff, decide_eq_false_iff_not] at this; exact this.2
        have hsg_mono_gen : ∀ {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
            FullExec I sa ls sb → (∀ x ∈ ls, IsPCBSpawnAct x ∧ pcbSpawnSlotFresh s_cs.fAlive x) →
            sa.fSpawnGrant ⊆ sb.fSpawnGrant := by
          intro sa sb ls hls
          induction hls with
          | nil _ => intro _; exact Finset.Subset.refl _
          | @cons sa' _ act _ _ _ ihM =>
            intro hcl
            have hact := (hcl act List.mem_cons_self).1
            refine Finset.Subset.trans ?_ (ihM (fun x hx => hcl x (List.mem_cons_of_mem _ hx)))
            cases act with
            | castSpawnGrant u => simp [apply, chargeSpell, Finset.subset_insert]
            | castLesserSpawn _ | castFarspawn _ => simp [apply, chargeSpell]
            | spawnUnit _ _ _ _ => simp [apply]
            | castRaiseZombie _ _ _ => simp [apply, chargeSpell]
            | _ => simp [IsPCBSpawnAct] at hact
        rename_i htl_exec
        exact Finset.mem_sdiff.mpr ⟨hsg_mono_gen htl_exec htl (by simpa [s1, apply] using hanc_sg), hanc_ncs⟩
      have hr0_not_rz : r0.mode ≠ .raiseZombie ∧ r0.mode ≠ .raiseZombieFar := by
        dsimp only [r0, m]; split_ifs <;> decide
      have hRe_ins : (((insert r0 spawns).filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s.reinf := by
        have hfilt : (insert r0 spawns).filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) =
            insert r0 (spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)) := by
          rw [Finset.filter_insert]; simp [hr0_not_rz]
        have hr0_nf : r0 ∉ spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) :=
          fun h => hr0_nmem (Finset.mem_filter.mp h).1
        rw [hfilt, Finset.insert_val_of_notMem hr0_nf, Multiset.map_cons]
        have hReOk' : ((spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) ≤ s.reinf.erase t := by
          simpa [s1, apply, hna_r.2.2.2.2] using hReOk
        have hcons := Multiset.cons_le_cons t hReOk'
        rwa [Multiset.cons_erase ht_re] at hcons
      -- Accounting for `fLesserGrant` and `fFarGrant` sums across `s → s1`:
      have hL_step : (∑ w ∈ s_ex1.fAlive, s1.fLesserGrant w) + (if r0.mode = .lesserSpawn then 1 else 0) =
          ∑ w ∈ s_ex1.fAlive, s.fLesserGrant w := by
        by_cases hles : useLesser = true
        · have hrm : r0.mode = .lesserSpawn := by
            have hnf : nativeOk = false := by
              have h1 := ((Bool.and_eq_true _ _).mp ((Bool.and_eq_true _ _).mp hles).1).1
              simpa using h1
            simp [r0, m, hnf, hles]
          have hpos : 0 < s.fLesserGrant anc := by
            have h1 := ((Bool.and_eq_true _ _).mp ((Bool.and_eq_true _ _).mp hles).1).2
            simpa [noteAction_fLesserGrant] using h1
          have huseL_eq : (!((fStats I (noteAction s anc) anc).spawn && I.adj ((noteAction s anc).fPos anc) h) &&
              decide (0 < (noteAction s anc).fLesserGrant anc) && I.adj ((noteAction s anc).fPos anc) h) = true := hles
          have huseL_s : (!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
              decide (0 < s.fLesserGrant anc) && I.adj (s.fPos anc) h) = true := by
            simpa using huseL_eq
          simp only [hrm, ↓reduceIte, s1, apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant, huseL_s]
          rw [← Finset.add_sum_erase _ _ hanc_ex1, ← Finset.add_sum_erase _ _ hanc_ex1, Function.update_self]
          have hrest : ∑ x ∈ s_ex1.fAlive.erase anc, Function.update s.fLesserGrant anc (s.fLesserGrant anc - 1) x =
              ∑ x ∈ s_ex1.fAlive.erase anc, s.fLesserGrant x :=
            Finset.sum_congr rfl fun x hx => by simp [Function.update_of_ne (Finset.mem_erase.mp hx).1]
          rw [hrest]; omega
        · have hrm : r0.mode ≠ .lesserSpawn := by
            by_cases h1 : nativeOk = true
            · by_cases h2 : (fStats I s_cs anc).spawn = true <;> simp [r0, m, h1, h2]
            · simp [r0, m, h1, hles]
          have huseL_f : (!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
              decide (0 < s.fLesserGrant anc) && I.adj (s.fPos anc) h) = false := by
            have : useLesser = false := Bool.eq_false_iff.mpr hles
            simpa [useLesser, nativeOk] using this
          simp only [hrm, ↓reduceIte, s1, apply, noteAction_fStats, noteAction_fPos, noteAction_fLesserGrant,
            huseL_f, Bool.false_eq_true, Nat.add_zero]
      have hF_step : (∑ w ∈ s_ex1.fAlive, s1.fFarGrant w) + (if r0.mode = .farspawn ∨ r0.mode = .raiseZombieFar then 1 else 0) =
          ∑ w ∈ s_ex1.fAlive, s.fFarGrant w := by
        by_cases hfar : useFar = true
        · have hnf : nativeOk = false := by
            have h1 := (Bool.and_eq_true _ _).mp hfar; simpa using h1.1
          have hlf : useLesser = false := by
            have h1 := (Bool.and_eq_true _ _).mp hfar; simpa using h1.2
          have hrm : r0.mode = .farspawn := by simp [r0, m, hnf, hlf]
          have hpos : 0 < s.fFarGrant anc := by
            rcases hmode_en with h1 | h2 | h3
            · exfalso; exact Bool.false_ne_true (hnf.symm.trans (by simp [nativeOk, h1.1, h1.2]))
            · exfalso; exact Bool.false_ne_true (hlf.symm.trans (by simp [useLesser, hnf, h2.1, h2.2]))
            · exact h3.1
          have huf_s : (!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
              !(!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
                decide (0 < s.fLesserGrant anc) && I.adj (s.fPos anc) h)) = true := by
            simpa [useFar, useLesser, nativeOk] using hfar
          simp only [hrm, true_or, ↓reduceIte, s1, apply, noteAction_fStats, noteAction_fPos,
            noteAction_fLesserGrant, noteAction_fFarGrant, huf_s]
          rw [← Finset.add_sum_erase _ _ hanc_ex1, ← Finset.add_sum_erase _ _ hanc_ex1, Function.update_self]
          have hrest : ∑ x ∈ s_ex1.fAlive.erase anc, Function.update s.fFarGrant anc (s.fFarGrant anc - 1) x =
              ∑ x ∈ s_ex1.fAlive.erase anc, s.fFarGrant x :=
            Finset.sum_congr rfl fun x hx => by simp [Function.update_of_ne (Finset.mem_erase.mp hx).1]
          rw [hrest]; omega
        · have hrm : ¬ (r0.mode = .farspawn ∨ r0.mode = .raiseZombieFar) := by
            have h1 : nativeOk = true ∨ useLesser = true := by
              by_contra hno; push Not at hno
              exact hfar (by simp [useFar, Bool.eq_false_iff.mpr hno.1, Bool.eq_false_iff.mpr hno.2])
            rcases h1 with h1 | h1
            · by_cases h2 : (fStats I s_cs anc).spawn = true <;> simp [r0, m, h1, h2]
            · by_cases h2 : nativeOk = true
              · by_cases h3 : (fStats I s_cs anc).spawn = true <;> simp [r0, m, h2, h3]
              · simp [r0, m, h2, h1]
          have huf_s : (!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
              !(!((fStats I s anc).spawn && I.adj (s.fPos anc) h) &&
                decide (0 < s.fLesserGrant anc) && I.adj (s.fPos anc) h)) = false := by
            have : useFar = false := Bool.eq_false_iff.mpr hfar
            simpa [useFar, useLesser, nativeOk] using this
          simp only [hrm, ↓reduceIte, s1, apply, noteAction_fStats, noteAction_fPos,
            noteAction_fLesserGrant, noteAction_fFarGrant, huf_s, Bool.false_eq_true, Nat.add_zero]
      refine ⟨insert r0 spawns, hwfE, ?_, ?_, ?_, ?_, ?_, ?_, hRe_ins, ?_,
              by simpa [pcbCountSpell, s1, apply] using hSpGC, ?_, ?_, ?_,
              hAtkE, hFE, hEPE, hTE, hBE⟩
      · rw [hAlE]; simp only [s1, apply, noteAction_fAlive, Finset.image_insert]; ext x; simp [r0, Finset.mem_union, Finset.mem_insert, or_left_comm]
      · intro r hr; rcases Finset.mem_insert.mp hr with rfl | hr'
        · exact hslot_nm
        · exact fun h => hNmemE r hr' (by simp [s1, apply, h])
      · intro w hw
        have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hw)
        have h1 := hExKE w (by simp [s1, apply, hw])
        simpa [s1, apply, Function.update_of_ne hne] using h1
      · intro r hr; rcases Finset.mem_insert.mp hr with rfl | hr'
        · refine ⟨rfl, by simpa [s1, apply] using hr0_end.1, by simpa [s1, apply] using hr0_end.2.1,
                  by simpa [s1, apply] using hr0_end.2.2, hslot_ncs, hanc_ex1, hanc_nex_cs,
                  by simpa [hTS, hBS] using hEnter,
                  fun e hke => fun hEq => hunocc (Or.inr ⟨e, hFS.symm ▸ hke, (congrFun hEPS e).trans hEq.symm⟩),
                  fun w hw hEq => hunocc (Or.inl ⟨w, hw, hEq.symm⟩), hmode_valid⟩
        · have hi := hSpInfo r hr'
          refine ⟨hi.1, hi.2.1, hi.2.2.1, hi.2.2.2.1, hi.2.2.2.2.1, hi.2.2.2.2.2.1, hi.2.2.2.2.2.2.1,
                  hi.2.2.2.2.2.2.2.1, hi.2.2.2.2.2.2.2.2.1, ?_, hi.2.2.2.2.2.2.2.2.2.2⟩
          intro w hw
          have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hw)
          have h1 := hi.2.2.2.2.2.2.2.2.2.1 w (by simp [s1, apply, hw])
          simpa [s1, apply, Function.update_of_ne hne] using h1
      · intro r₁ h1 r₂ h2 hEq
        rcases Finset.mem_insert.mp h1 with rfl | h1' <;> rcases Finset.mem_insert.mp h2 with rfl | h2'
        · rfl
        · exfalso; exact hNmemE r₂ h2' (by rw [← hEq]; exact hs1_slot_al)
        · exfalso; exact hNmemE r₁ h1' (by rw [hEq]; exact hs1_slot_al)
        · exact hSlInj r₁ h1' r₂ h2' hEq
      · intro r₁ h1 r₂ h2 hEq
        rcases Finset.mem_insert.mp h1 with rfl | h1' <;> rcases Finset.mem_insert.mp h2 with rfl | h2'
        · rfl
        · exfalso; exact (hSpInfo r₂ h2').2.2.2.2.2.2.2.2.2.1 (Sum.inr slot) hs1_slot_al (by simpa [s1, apply] using hEq.symm)
        · exfalso; exact (hSpInfo r₁ h1').2.2.2.2.2.2.2.2.2.1 (Sum.inr slot) hs1_slot_al (by simpa [s1, apply] using hEq)
        · exact hHxInj r₁ h1' r₂ h2' hEq
      · intro r hr hm; rcases Finset.mem_insert.mp hr with rfl | hr'; exact hspG_r0 hm; exact hSpGSub r hr' hm
      · rw [Finset.filter_insert]; by_cases hm : r0.mode = .lesserSpawn
        · simp only [hm, ↓reduceIte] at hL_step ⊢
          rw [Finset.card_insert_of_notMem (fun hx => hr0_nmem (Finset.mem_filter.mp hx).1)]
          simp only [pcbCountSpell, Nat.zero_add]; omega
        · simp only [hm, ↓reduceIte] at hL_step ⊢; simp only [pcbCountSpell, Nat.zero_add]; omega
      · rw [Finset.filter_insert]; by_cases hm : r0.mode = .farspawn ∨ r0.mode = .raiseZombieFar
        · simp only [hm, ↓reduceIte] at hF_step ⊢
          rw [Finset.card_insert_of_notMem (fun hx => hr0_nmem (Finset.mem_filter.mp hx).1)]
          simp only [pcbCountSpell]; omega
        · simp only [hm, ↓reduceIte] at hF_step ⊢; simp only [pcbCountSpell]; omega
      · rw [Finset.filter_insert]; simp [hr0_not_rz, pcbCountSpell, hRAcc]
    | castRaiseZombie anc slot h =>
      obtain ⟨hslot_nm, hancA, hancMin, hancNex, hrng, hunocc, hEnterZ, _⟩ := hen
      have hslot_ncs : Sum.inr slot ∉ s_cs.fAlive := ha.2
      have hanc_ex1 : anc ∈ s_ex1.fAlive := (hExOrNew anc hancA).resolve_right (fun hx => hancNex hx.2)
      have hanc_info := hExKeep anc hanc_ex1
      have hanc_nex_cs : anc ∉ s_cs.fExhausted := fun hx => hancNex (hanc_info.2.2.2.mpr hx)
      have hanc_min_cs : fIsMinion I s_cs anc = true := by simpa [fIsMinion, hanc_info.2.1] using hancMin
      set s1 := apply I s (.castRaiseZombie anc slot h)
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, by simpa [s1, apply, chargeSpell] using hwfS.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply, noteAction_fAlive, chargeSpell, Finset.mem_insert] at h1 h2
          simp only [s1, apply, noteAction_fPos, chargeSpell] at hEq
          rcases h1 with rfl | h1' <;> rcases h2 with rfl | h2'
          · rfl
          · have hne : w₂ ≠ Sum.inr slot := fun hx => hslot_nm (hx ▸ h2')
            simp only [Function.update_self, Function.update_of_ne hne] at hEq
            exact absurd (Or.inl ⟨w₂, h2', hEq.symm⟩) hunocc
          · have hne : w₁ ≠ Sum.inr slot := fun hx => hslot_nm (hx ▸ h1')
            simp only [Function.update_self, Function.update_of_ne hne] at hEq
            exact absurd (Or.inl ⟨w₁, h1', hEq⟩) hunocc
          · have hne1 : w₁ ≠ Sum.inr slot := fun hx => hslot_nm (hx ▸ h1')
            have hne2 : w₂ ≠ Sum.inr slot := fun hx => hslot_nm (hx ▸ h2')
            simp only [Function.update_of_ne hne1, Function.update_of_ne hne2] at hEq
            exact hwfS.1 w₁ h1' w₂ h2' hEq
        · intro w hw e hke
          simp only [s1, apply, noteAction_fAlive, noteAction_fPos, noteAction_eFate, noteAction_ePos,
            chargeSpell, Finset.mem_insert] at hw hke ⊢
          rcases hw with rfl | hw'
          · simp only [Function.update_self]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · have hne : w ≠ Sum.inr slot := fun hx => hslot_nm (hx ▸ hw')
            simp only [Function.update_of_ne hne]; exact hwfS.2.2 w hw' e hke
      let useFar : Bool := !(I.adj (s.fPos anc) h)
      let m : SpawnMode := if useFar then .raiseZombieFar else .raiseZombie
      let r0 : SpawnRecord S H T (FUnit U S) := ⟨slot, I.zombieType, h, none, anc, m⟩
      have hFG1_inv : ∀ w, 0 < s1.fFarGrant w → w ∈ s_ex1.fAlive ∧ fBannerCount I s_cs w < 3 := by
        intro w hw; apply hFG_inv w
        simp only [s1, apply, noteAction_fPos, noteAction_fFarGrant, chargeSpell] at hw
        split_ifs at hw
        · by_cases hwa : w = anc
          · subst hwa; simp only [Function.update_self] at hw; omega
          · rw [Function.update_of_ne hwa] at hw; exact hw
        · exact hw
      have hEx1_keep : ∀ w ∈ s_ex1.fAlive, s1.fPos w = s_ex1.fPos w ∧ s1.fType w = s_cs.fType w ∧
          s1.fDur w = s_cs.fDur w ∧ (w ∈ s1.fExhausted ↔ w ∈ s_cs.fExhausted) := by
        intro w hw
        have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hsubS hw)
        have hi := hExKeep w hw
        simp [s1, apply, chargeSpell, hne, hi]
      obtain ⟨spawns, hwfE, hAlE, hNmemE, hExKE, hSpInfo, hSlInj, hHxInj, hReOk, hSpGSub, hSpGC, hLAcc, hFAcc, hRAcc, hAtkE, hFE, hEPE, hTE, hBE⟩ :=
        ih htl hwf1 (Finset.Subset.trans hsubS (by simp [s1, apply, chargeSpell, Finset.subset_insert]))
          (fun w hw => by
            simp only [s1, apply, noteAction_fAlive, chargeSpell, Finset.mem_insert] at hw
            rcases hw with rfl | hw'
            · right; exact ⟨hslot_ncs, by simp [s1, apply]⟩
            · rcases hExOrNew w hw' with h1 | h2
              · exact Or.inl h1
              · right; exact ⟨h2.1, by simp [s1, apply, chargeSpell, h2.2]⟩)
          hEx1_keep (by simpa [s1, apply, chargeSpell] using hSG_inv)
          (by simpa [s1, apply, chargeSpell] using hLG_inv) hFG1_inv
          (by simpa [s1, apply, chargeSpell] using hAtkS)
          (by simpa [s1, apply, chargeSpell] using hFS)
          (by simpa [s1, apply, chargeSpell] using hEPS)
          (by simpa [s1, apply, chargeSpell] using hTS)
          (by simpa [s1, apply, chargeSpell] using hBS)
      have hr0_nmem : r0 ∉ spawns := fun hr0 => hNmemE r0 hr0 (by simp [r0, s1, apply, chargeSpell])
      have hs1_slot_al : Sum.inr slot ∈ s1.fAlive := by simp [s1, apply, chargeSpell]
      have hr0_end := hExKE (Sum.inr slot) hs1_slot_al
      have hF_step : (∑ w ∈ s_ex1.fAlive, s1.fFarGrant w) + (if r0.mode = .farspawn ∨ r0.mode = .raiseZombieFar then 1 else 0) =
          ∑ w ∈ s_ex1.fAlive, s.fFarGrant w := by
        by_cases huf : useFar = true
        · have hadj_f : I.adj (s.fPos anc) h = false := by simpa [useFar] using huf
          have hpos : 0 < s.fFarGrant anc := (hrng.resolve_left (by simp [hadj_f])).1
          have hrm : r0.mode = .raiseZombieFar := by simp [r0, m, huf]
          simp only [hrm, or_true, ↓reduceIte, s1, apply, noteAction_fPos, noteAction_fFarGrant,
            chargeSpell, hadj_f, Bool.not_false]
          rw [← Finset.add_sum_erase _ _ hanc_ex1, ← Finset.add_sum_erase _ _ hanc_ex1, Function.update_self]
          have hrest : ∑ x ∈ s_ex1.fAlive.erase anc, Function.update s.fFarGrant anc (s.fFarGrant anc - 1) x =
              ∑ x ∈ s_ex1.fAlive.erase anc, s.fFarGrant x :=
            Finset.sum_congr rfl fun x hx => by simp [Function.update_of_ne (Finset.mem_erase.mp hx).1]
          rw [hrest]; omega
        · have hrm : r0.mode = .raiseZombie := by simp [r0, m, huf]
          have hadj_t : I.adj (s.fPos anc) h = true := by
            have : useFar = false := Bool.eq_false_iff.mpr huf
            simpa [useFar] using this
          simp only [hrm, reduceCtorEq, or_self, ↓reduceIte, s1, apply, noteAction_fPos, noteAction_fFarGrant,
            chargeSpell, hadj_t, Bool.not_true, Bool.false_eq_true, Nat.add_zero]
      have hr0_rz : r0.mode = .raiseZombie ∨ r0.mode = .raiseZombieFar := by
        dsimp only [r0, m]; split_ifs <;> simp
      refine ⟨insert r0 spawns, hwfE, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
              by simpa [pcbCountSpell, s1, apply, chargeSpell] using hSpGC,
              by rw [Finset.filter_insert]; have hnl : r0.mode ≠ .lesserSpawn := by dsimp [r0, m]; split_ifs <;> decide
                 simp only [hnl, ↓reduceIte, pcbCountSpell]; simpa [s1, apply, chargeSpell] using hLAcc,
              ?_, ?_, hAtkE, hFE, hEPE, hTE, hBE⟩
      · rw [hAlE]; simp only [s1, apply, noteAction_fAlive, chargeSpell, Finset.image_insert]; ext x; simp [r0, Finset.mem_union, Finset.mem_insert, or_left_comm]
      · intro r hr; rcases Finset.mem_insert.mp hr with rfl | hr'
        · exact hslot_nm
        · exact fun hx => hNmemE r hr' (by simp [s1, apply, chargeSpell, hx])
      · intro w hw
        have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hw)
        have h1 := hExKE w (by simp [s1, apply, chargeSpell, hw])
        simpa [s1, apply, chargeSpell, Function.update_of_ne hne] using h1
      · intro r hr; rcases Finset.mem_insert.mp hr with rfl | hr'
        · refine ⟨rfl, by simpa [s1, apply] using hr0_end.1, by simpa [s1, apply] using hr0_end.2.1,
                  by simpa [s1, apply] using hr0_end.2.2, hslot_ncs, hanc_ex1, hanc_nex_cs,
                  by simpa [hTS, hBS] using hEnterZ,
                  fun e hke => fun hEq => hunocc (Or.inr ⟨e, hFS.symm ▸ hke, (congrFun hEPS e).trans hEq.symm⟩),
                  fun w hw hEq => hunocc (Or.inl ⟨w, hw, hEq.symm⟩), ?_⟩
          dsimp only [r0, m]
          by_cases huf : useFar = true
          · simp only [huf]
            have hadj_f : I.adj (s.fPos anc) h = false := by simpa [useFar] using huf
            have hfar := hrng.resolve_left (by simp [hadj_f])
            exact ⟨hanc_min_cs, trivial, (hFG_inv anc hfar.1).2, Or.inr (by simpa [hanc_info.1] using hfar.2)⟩
          · simp only [huf]
            have hadj : I.adj (s_ex1.fPos anc) h = true := by
              have : I.adj (s.fPos anc) h = true := by
                have h1 : useFar = false := Bool.eq_false_iff.mpr huf
                simpa [useFar] using h1
              rwa [hanc_info.1] at this
            exact ⟨hanc_min_cs, trivial, hadj⟩
        · have hi := hSpInfo r hr'
          refine ⟨hi.1, hi.2.1, hi.2.2.1, hi.2.2.2.1, hi.2.2.2.2.1, hi.2.2.2.2.2.1, hi.2.2.2.2.2.2.1,
                  hi.2.2.2.2.2.2.2.1, hi.2.2.2.2.2.2.2.2.1, ?_, hi.2.2.2.2.2.2.2.2.2.2⟩
          intro w hw
          have hne : w ≠ Sum.inr slot := fun hEq => hslot_nm (hEq ▸ hw)
          have h1 := hi.2.2.2.2.2.2.2.2.2.1 w (by simp [s1, apply, chargeSpell, hw])
          simpa [s1, apply, chargeSpell, Function.update_of_ne hne] using h1
      · intro r₁ h1 r₂ h2 hEq
        rcases Finset.mem_insert.mp h1 with rfl | h1' <;> rcases Finset.mem_insert.mp h2 with rfl | h2'
        · rfl
        · exfalso; exact hNmemE r₂ h2' (by rw [← hEq]; exact hs1_slot_al)
        · exfalso; exact hNmemE r₁ h1' (by rw [hEq]; exact hs1_slot_al)
        · exact hSlInj r₁ h1' r₂ h2' hEq
      · intro r₁ h1 r₂ h2 hEq
        rcases Finset.mem_insert.mp h1 with rfl | h1' <;> rcases Finset.mem_insert.mp h2 with rfl | h2'
        · rfl
        · exfalso; exact (hSpInfo r₂ h2').2.2.2.2.2.2.2.2.2.1 (Sum.inr slot) hs1_slot_al (by simpa [s1, apply] using hEq.symm)
        · exfalso; exact (hSpInfo r₁ h1').2.2.2.2.2.2.2.2.2.1 (Sum.inr slot) hs1_slot_al (by simpa [s1, apply] using hEq)
        · exact hHxInj r₁ h1' r₂ h2' hEq
      · rw [Finset.filter_insert]; have hnr : ¬ (r0.mode ≠ .raiseZombie ∧ r0.mode ≠ .raiseZombieFar) := by
          rcases hr0_rz with h1 | h1 <;> simp [h1]
        simp only [hnr, ↓reduceIte]; simpa [s1, apply, chargeSpell] using hReOk
      · intro r hr hm; rcases Finset.mem_insert.mp hr with rfl | hr'
        · exfalso; rcases hr0_rz with h1 | h1 <;> rw [h1] at hm <;> cases hm
        · exact hSpGSub r hr' hm
      · rw [Finset.filter_insert]; by_cases hm : r0.mode = .farspawn ∨ r0.mode = .raiseZombieFar
        · simp only [hm, ↓reduceIte] at hF_step ⊢
          rw [Finset.card_insert_of_notMem (fun hx => hr0_nmem (Finset.mem_filter.mp hx).1)]
          simp only [pcbCountSpell]; omega
        · simp only [hm, ↓reduceIte] at hF_step ⊢; simp only [pcbCountSpell]; omega
      · rw [Finset.filter_insert]; simp only [hr0_rz, ↓reduceIte, pcbCountSpell, beq_self_eq_true]
        rw [Finset.card_insert_of_notMem (fun hx => hr0_nmem (Finset.mem_filter.mp hx).1)]; omega
    | _ => simp [IsPCBSpawnAct] at ha

/-- Extract shift map, topological rank `shRank`, acyclicity, and exact repo/retreat counts from
any `IsPCBShiftAct` `FullExec` with `Nodup` shift actors! -/
theorem extract_shift_summary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₀ s_sh : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hwf₀ : WellFormedPos s₀)
    (hshA : ∀ a ∈ acts, IsPCBShiftAct a)
    (hnd : (acts.filterMap pcbShiftActor).Nodup)
    (hexec : FullExec I s₀ acts s_sh) :
    ∃ (shMap : FUnit U S → Option (Bool × H)) (shRank : FUnit U S → ℕ),
      WellFormedPos s_sh ∧
      s_sh.fAlive = s₀.fAlive ∧ s_sh.fType = s₀.fType ∧ s_sh.fDur = s₀.fDur ∧
      s_sh.fSpawnGrant = s₀.fSpawnGrant ∧
      s_sh.eFate = s₀.eFate ∧ s_sh.ePos = s₀.ePos ∧
      s_sh.terrains = s₀.terrains ∧ s_sh.blockades = s₀.blockades ∧
      (∀ w, (shMap w).isSome = true ↔ w ∈ acts.filterMap pcbShiftActor) ∧
      (∀ w ∈ s₀.fAlive,
        match shMap w with
        | none => s_sh.fPos w = s₀.fPos w
        | some (isRet, h) =>
            s_sh.fPos w = h ∧ fIsMinion I s₀ w = true ∧ (isRet = true → w ∈ s₀.fAttacked) ∧
            I.adj (s₀.fPos w) h = true ∧
            canEnterHex (fStats I s₀ w) I.water s₀.terrains s₀.blockades h ∧
            ∀ e, s₀.eFate e = .keep → h ≠ s₀.ePos e) ∧
      (∀ w₁ ∈ s₀.fAlive, ∀ isRet h, shMap w₁ = some (isRet, h) →
        ∀ w₂ ∈ s₀.fAlive, w₁ ≠ w₂ → h = s₀.fPos w₂ →
          (shMap w₂).isSome = true ∧ shRank w₂ < shRank w₁) ∧
      (s₀.fAlive.filter (fun w => ∃ h, shMap w = some (false, h))).card = pcbCountSpell .reposition acts ∧
      (s₀.fAlive.filter (fun w => ∃ h, shMap w = some (true, h))).card = pcbCountSpell .retreat acts := by
  induction hexec with
  | nil s =>
    refine ⟨fun _ => none, fun _ => 0, hwf₀, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
            by simp, fun _ _ => rfl, by simp, by simp [pcbCountSpell], by simp [pcbCountSpell]⟩
  | @cons s s_end a tl hen _ ih =>
    have ha := hshA a List.mem_cons_self
    have htl := fun x hx => hshA x (List.mem_cons_of_mem _ hx)
    cases a with
    | castReposition u h =>
      obtain ⟨huA, hmin, hadj, hunocc, hce, _⟩ := hen
      simp only [List.filterMap_cons, pcbShiftActor, List.nodup_cons] at hnd
      set s1 := apply I s (.castReposition u h)
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, hwf₀.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply, chargeSpell] at h1 h2 hEq
          by_cases hw1 : w₁ = u <;> by_cases hw2 : w₂ = u
          · exact hw1.trans hw2.symm
          · subst hw1; simp only [Function.update_self, Function.update_of_ne hw2] at hEq
            exact absurd (Or.inl ⟨w₂, h2, hEq.symm⟩) hunocc
          · subst hw2; simp only [Function.update_self, Function.update_of_ne hw1] at hEq
            exact absurd (Or.inl ⟨w₁, h1, hEq⟩) hunocc
          · simp only [Function.update_of_ne hw1, Function.update_of_ne hw2] at hEq
            exact hwf₀.1 w₁ h1 w₂ h2 hEq
        · intro w hw e hke
          simp only [s1, apply, chargeSpell] at hw hke ⊢
          by_cases hwu : w = u
          · subst hwu; simp only [Function.update_self]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · simp only [Function.update_of_ne hwu]; exact hwf₀.2.2 w hw e hke
      obtain ⟨shM', shR', hwfE, hAE, hTyE, hDuE, hSGE, hFE, hEPE, hTE, hBE, hDom', hInfo', hAc', hCR', hCRt'⟩ :=
        ih hwf1 htl hnd.2
      let shM : FUnit U S → Option (Bool × H) := fun w => if w = u then some (false, h) else shM' w
      let shR : FUnit U S → ℕ := fun w => if w = u then 0 else shR' w + 1
      have hu_nmem' : shM' u = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
        hnd.1 ((hDom' u).mp (by simp [Option.mem_def.mp hx]))
      refine ⟨shM, shR, hwfE, hAE, hTyE, hDuE, hSGE, hFE, hEPE, hTE, hBE, ?_, ?_, ?_, ?_, ?_⟩
      · intro w; simp only [shM, List.filterMap_cons, pcbShiftActor, List.mem_cons]
        by_cases hwu : w = u
        · subst hwu; simp
        · simp [hwu, hDom' w]
      · intro w hw
        by_cases hwu : w = u
        · subst hwu
          have hposu : s_end.fPos w = h := by
            have hi := hInfo' w hw; rw [hu_nmem'] at hi; simpa [s1, apply, chargeSpell] using hi
          simp only [shM, ↓reduceIte]
          exact ⟨hposu, hmin, (fun hc => by cases hc), hadj, hce, fun e hke hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)⟩
        · simp only [shM, hwu, ↓reduceIte]
          have hi := hInfo' w hw
          cases hmw : shM' w with
          | none => rw [hmw] at hi; simpa [s1, apply, chargeSpell, Function.update_of_ne hwu] using hi
          | some p => rw [hmw] at hi; simpa [s1, apply, chargeSpell, Function.update_of_ne hwu, fIsMinion, fStats] using hi
      · intro w₁ hw1 isRet h1 hmw1 w₂ hw2 hne12 hpos2
        by_cases h1u : w₁ = u
        · subst h1u; simp only [shM, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hmw1
          exfalso; exact hunocc (Or.inl ⟨w₂, hw2, (hmw1.2.trans hpos2).symm⟩)
        · simp only [shM, h1u, ↓reduceIte] at hmw1
          by_cases h2u : w₂ = u
          · subst h2u; simp [shM, shR, h1u]
          · have h1 := hAc' w₁ hw1 isRet h1 hmw1 w₂ hw2 hne12 (by simpa [s1, apply, chargeSpell, Function.update_of_ne h2u] using hpos2)
            simp only [shM, shR, h1u, h2u, ↓reduceIte]
            exact ⟨h1.1, Nat.succ_lt_succ h1.2⟩
      · have hfilt : s.fAlive.filter (fun w => ∃ h', shM w = some (false, h')) =
            insert u (s1.fAlive.filter (fun w => ∃ h', shM' w = some (false, h'))) := by
          ext w; simp only [Finset.mem_filter, Finset.mem_insert, shM, s1, apply, chargeSpell]
          by_cases hwu : w = u
          · subst hwu; simp [huA]
          · simp [hwu]
        rw [hfilt, Finset.card_insert_of_notMem (by simp [hu_nmem']), hCR']
        simp [pcbCountSpell, Nat.add_comm]
      · have hfilt : s.fAlive.filter (fun w => ∃ h', shM w = some (true, h')) =
            s1.fAlive.filter (fun w => ∃ h', shM' w = some (true, h')) := by
          ext w; simp only [Finset.mem_filter, shM, s1, apply, chargeSpell]
          by_cases hwu : w = u
          · subst hwu; simp [hu_nmem']
          · simp [hwu]
        rw [hfilt, hCRt']; simp [pcbCountSpell]
    | castRetreat u h =>
      obtain ⟨huA, hmin, huAtk, hadj, hunocc, hce, _⟩ := hen
      simp only [List.filterMap_cons, pcbShiftActor, List.nodup_cons] at hnd
      set s1 := apply I s (.castRetreat u h)
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, hwf₀.2.1, ?_⟩
        · intro w₁ h1 w₂ h2 hEq
          simp only [s1, apply, chargeSpell] at h1 h2 hEq
          by_cases hw1 : w₁ = u <;> by_cases hw2 : w₂ = u
          · exact hw1.trans hw2.symm
          · subst hw1; simp only [Function.update_self, Function.update_of_ne hw2] at hEq
            exact absurd (Or.inl ⟨w₂, h2, hEq.symm⟩) hunocc
          · subst hw2; simp only [Function.update_self, Function.update_of_ne hw1] at hEq
            exact absurd (Or.inl ⟨w₁, h1, hEq⟩) hunocc
          · simp only [Function.update_of_ne hw1, Function.update_of_ne hw2] at hEq
            exact hwf₀.1 w₁ h1 w₂ h2 hEq
        · intro w hw e hke
          simp only [s1, apply, chargeSpell] at hw hke ⊢
          by_cases hwu : w = u
          · subst hwu; simp only [Function.update_self]; exact fun hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)
          · simp only [Function.update_of_ne hwu]; exact hwf₀.2.2 w hw e hke
      obtain ⟨shM', shR', hwfE, hAE, hTyE, hDuE, hSGE, hFE, hEPE, hTE, hBE, hDom', hInfo', hAc', hCR', hCRt'⟩ :=
        ih hwf1 htl hnd.2
      let shM : FUnit U S → Option (Bool × H) := fun w => if w = u then some (true, h) else shM' w
      let shR : FUnit U S → ℕ := fun w => if w = u then 0 else shR' w + 1
      have hu_nmem' : shM' u = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
        hnd.1 ((hDom' u).mp (by simp [Option.mem_def.mp hx]))
      refine ⟨shM, shR, hwfE, hAE, hTyE, hDuE, hSGE, hFE, hEPE, hTE, hBE, ?_, ?_, ?_, ?_, ?_⟩
      · intro w; simp only [shM, List.filterMap_cons, pcbShiftActor, List.mem_cons]
        by_cases hwu : w = u
        · subst hwu; simp
        · simp [hwu, hDom' w]
      · intro w hw
        by_cases hwu : w = u
        · subst hwu
          have hposu : s_end.fPos w = h := by
            have hi := hInfo' w hw; rw [hu_nmem'] at hi; simpa [s1, apply, chargeSpell] using hi
          simp only [shM, ↓reduceIte]
          exact ⟨hposu, hmin, fun _ => huAtk, hadj, hce, fun e hke hEq => hunocc (Or.inr ⟨e, hke, hEq.symm⟩)⟩
        · simp only [shM, hwu, ↓reduceIte]
          have hi := hInfo' w hw
          cases hmw : shM' w with
          | none => rw [hmw] at hi; simpa [s1, apply, chargeSpell, Function.update_of_ne hwu] using hi
          | some p => rw [hmw] at hi; simpa [s1, apply, chargeSpell, Function.update_of_ne hwu, fIsMinion, fStats] using hi
      · intro w₁ hw1 isRet h1 hmw1 w₂ hw2 hne12 hpos2
        by_cases h1u : w₁ = u
        · subst h1u; simp only [shM, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hmw1
          exfalso; exact hunocc (Or.inl ⟨w₂, hw2, (hmw1.2.trans hpos2).symm⟩)
        · simp only [shM, h1u, ↓reduceIte] at hmw1
          by_cases h2u : w₂ = u
          · subst h2u; simp [shM, shR, h1u]
          · have h1 := hAc' w₁ hw1 isRet h1 hmw1 w₂ hw2 hne12 (by simpa [s1, apply, chargeSpell, Function.update_of_ne h2u] using hpos2)
            simp only [shM, shR, h1u, h2u, ↓reduceIte]
            exact ⟨h1.1, Nat.succ_lt_succ h1.2⟩
      · have hfilt : s.fAlive.filter (fun w => ∃ h', shM w = some (false, h')) =
            s1.fAlive.filter (fun w => ∃ h', shM' w = some (false, h')) := by
          ext w; simp only [Finset.mem_filter, shM, s1, apply, chargeSpell]
          by_cases hwu : w = u
          · subst hwu; simp [hu_nmem']
          · simp [hwu]
        rw [hfilt, hCR']; simp [pcbCountSpell]
      · have hfilt : s.fAlive.filter (fun w => ∃ h', shM w = some (true, h')) =
            insert u (s1.fAlive.filter (fun w => ∃ h', shM' w = some (true, h'))) := by
          ext w; simp only [Finset.mem_filter, Finset.mem_insert, shM, s1, apply, chargeSpell]
          by_cases hwu : w = u
          · subst hwu; simp [huA]
          · simp [hwu]
        rw [hfilt, Finset.card_insert_of_notMem (by simp [hu_nmem']), hCRt']
        simp [pcbCountSpell, Nat.add_comm]
    | _ => simp [IsPCBShiftAct] at ha

/-- Extract symmetric portal partner map and exact `2 * acts_port.length` count from any
`IsPCBPortalAct` `FullExec` with `Nodup` portal actors! -/
theorem extract_portal_summary {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₀ s_fin : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hwf₀ : WellFormedPos s₀)
    (hpA : ∀ a ∈ acts, IsPCBPortalAct a)
    (hnd : (acts.flatMap pcbPortalActors).Nodup)
    (hexec : FullExec I s₀ acts s_fin) :
    ∃ portP : FUnit U S → Option (FUnit U S),
      WellFormedPos s_fin ∧
      s_fin.fAlive = s₀.fAlive ∧ s_fin.fType = s₀.fType ∧
      (∀ w, (portP w).isSome = true ↔ w ∈ acts.flatMap pcbPortalActors) ∧
      (∀ w v, portP w = some v →
        w ∈ s₀.fAlive ∧ v ∈ s₀.fAlive ∧ v ≠ w ∧ portP v = some w ∧
        fIsMinion I s₀ w = true ∧ fIsMinion I s₀ v = true ∧
        canEnterHex (fStats I s₀ w) I.water s₀.terrains s₀.blockades (s₀.fPos v) ∧
        canEnterHex (fStats I s₀ v) I.water s₀.terrains s₀.blockades (s₀.fPos w) ∧
        s_fin.fPos w = s₀.fPos v) ∧
      (∀ w, portP w = none → s_fin.fPos w = s₀.fPos w) ∧
      (s₀.fAlive.filter (fun w => (portP w).isSome = true)).card = 2 * acts.length := by
  induction hexec with
  | nil s =>
    exact ⟨fun _ => none, hwf₀, rfl, rfl, by simp, by simp, fun _ _ => rfl, by simp⟩
  | @cons s s_end a tl hen _ ih =>
    have ha := hpA a List.mem_cons_self
    have htl := fun x hx => hpA x (List.mem_cons_of_mem _ hx)
    cases a with
    | castPortal w₁ w₂ =>
      obtain ⟨hw1A, hw2A, hne12, hmin1, hmin2, hce1, hce2, _⟩ := hen
      simp only [List.flatMap_cons, pcbPortalActors, List.cons_append, List.nil_append,
        List.nodup_cons, List.mem_cons, not_or] at hnd
      obtain ⟨⟨_, hw1_nt⟩, hw2_nt, hnd_tl⟩ := hnd
      set s1 := apply I s (.castPortal w₁ w₂)
      have hwf1 : WellFormedPos s1 := by
        refine ⟨?_, hwf₀.2.1, ?_⟩
        · intro x hx y hy hEq
          simp only [s1, apply, chargeSpell] at hx hy hEq
          have heval : ∀ z, Function.update (Function.update s.fPos w₁ (s.fPos w₂)) w₂ (s.fPos w₁) z =
              if z = w₂ then s.fPos w₁ else if z = w₁ then s.fPos w₂ else s.fPos z := by
            intro z; by_cases h2 : z = w₂
            · subst h2; simp
            · rw [Function.update_of_ne h2]; simp only [h2, ↓reduceIte]; by_cases h1 : z = w₁
              · subst h1; simp
              · rw [Function.update_of_ne h1]; simp only [h1, ↓reduceIte]
          rw [heval x, heval y] at hEq
          by_cases hx2 : x = w₂
          · subst x; simp only [↓reduceIte] at hEq
            by_cases hy2 : y = w₂
            · exact hy2.symm
            · simp only [hy2, ↓reduceIte] at hEq
              by_cases hy1 : y = w₁
              · subst y; simp only [↓reduceIte] at hEq; exact absurd (hwf₀.1 w₁ hw1A w₂ hw2A hEq) hne12
              · simp only [hy1, ↓reduceIte] at hEq; exact absurd (hwf₀.1 w₁ hw1A y hy hEq) (Ne.symm hy1)
          · simp only [hx2, ↓reduceIte] at hEq
            by_cases hx1 : x = w₁
            · subst x; simp only [↓reduceIte] at hEq
              by_cases hy2 : y = w₂
              · subst y; simp only [↓reduceIte] at hEq; exact absurd (hwf₀.1 w₂ hw2A w₁ hw1A hEq) (Ne.symm hne12)
              · simp only [hy2, ↓reduceIte] at hEq
                by_cases hy1 : y = w₁
                · exact hy1.symm
                · simp only [hy1, ↓reduceIte] at hEq; exact absurd (hwf₀.1 w₂ hw2A y hy hEq) (Ne.symm hy2)
            · simp only [hx1, ↓reduceIte] at hEq
              by_cases hy2 : y = w₂
              · subst y; simp only [↓reduceIte] at hEq; exact absurd (hwf₀.1 x hx w₁ hw1A hEq) hx1
              · simp only [hy2, ↓reduceIte] at hEq
                by_cases hy1 : y = w₁
                · subst y; simp only [↓reduceIte] at hEq; exact absurd (hwf₀.1 x hx w₂ hw2A hEq) hx2
                · simp only [hy1, ↓reduceIte] at hEq; exact hwf₀.1 x hx y hy hEq
        · intro x hx e hke
          simp only [s1, apply, chargeSpell] at hx hke ⊢
          by_cases hx2 : x = w₂
          · subst hx2; simp only [Function.update_self]; exact hwf₀.2.2 w₁ hw1A e hke
          · simp only [Function.update_of_ne hx2]
            by_cases hx1 : x = w₁
            · subst hx1; simp only [Function.update_self]; exact hwf₀.2.2 w₂ hw2A e hke
            · simp only [Function.update_of_ne hx1]; exact hwf₀.2.2 x hx e hke
      obtain ⟨p', hwfE, hAE, hTyE, hDom', hInfo', hNone', hCard'⟩ := ih hwf1 htl hnd_tl
      have hw1_n : p' w₁ = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
        hw1_nt ((hDom' w₁).mp (by simp [Option.mem_def.mp hx]))
      have hw2_n : p' w₂ = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
        hw2_nt ((hDom' w₂).mp (by simp [Option.mem_def.mp hx]))
      let p : FUnit U S → Option (FUnit U S) := fun w =>
        if w = w₁ then some w₂ else if w = w₂ then some w₁ else p' w
      refine ⟨p, hwfE, hAE, hTyE, ?_, ?_, ?_, ?_⟩
      · intro w; simp only [p, List.flatMap_cons, pcbPortalActors, List.cons_append, List.nil_append, List.mem_cons]
        by_cases h1 : w = w₁
        · subst h1; simp
        · by_cases h2 : w = w₂
          · subst h2; simp [h1]
          · simp [h1, h2, hDom' w]
      · intro w v hpw
        by_cases h1 : w = w₁
        · subst h1; simp only [p, ↓reduceIte, Option.some.injEq] at hpw; subst hpw
          refine ⟨hw1A, hw2A, Ne.symm hne12, by simp [p, Ne.symm hne12], hmin1, hmin2, hce1, hce2, ?_⟩
          rw [hNone' w hw1_n]; simp [s1, apply, chargeSpell, Function.update_of_ne hne12]
        · by_cases h2 : w = w₂
          · subst h2; simp only [p, h1, ↓reduceIte, Option.some.injEq] at hpw; subst hpw
            refine ⟨hw2A, hw1A, hne12, by simp [p], hmin2, hmin1, hce2, hce1, ?_⟩
            rw [hNone' w hw2_n]; simp [s1, apply, chargeSpell]
          · simp only [p, h1, h2, ↓reduceIte] at hpw
            have hi := hInfo' w v hpw
            have hv1 : v ≠ w₁ := fun hEq => hw1_nt (hEq ▸ (hDom' v).mp (by simp [hi.2.2.2.1]))
            have hv2 : v ≠ w₂ := fun hEq => hw2_nt (hEq ▸ (hDom' v).mp (by simp [hi.2.2.2.1]))
            refine ⟨hi.1, hi.2.1, hi.2.2.1, by simp [p, hv1, hv2, hi.2.2.2.1],
                    hi.2.2.2.2.1, hi.2.2.2.2.2.1, ?_, ?_, ?_⟩
            · have hc := hi.2.2.2.2.2.2.1
              have hfs : fStats I s1 w = fStats I s w := rfl
              rw [hfs] at hc; simpa [s1, apply, chargeSpell, Function.update_of_ne hv2, Function.update_of_ne hv1] using hc
            · have hc := hi.2.2.2.2.2.2.2.1
              have hfs : fStats I s1 v = fStats I s v := rfl
              rw [hfs] at hc; simpa [s1, apply, chargeSpell, Function.update_of_ne h2, Function.update_of_ne h1] using hc
            · simpa [s1, apply, chargeSpell, Function.update_of_ne hv2, Function.update_of_ne hv1] using hi.2.2.2.2.2.2.2.2
      · intro w hpn
        have h1 : w ≠ w₁ := fun h => by subst h; simp [p] at hpn
        have h2 : w ≠ w₂ := fun h => by subst h; simp [p, h1] at hpn
        simp only [p, h1, h2, ↓reduceIte] at hpn
        rw [hNone' w hpn]; simp [s1, apply, chargeSpell, Function.update_of_ne h2, Function.update_of_ne h1]
      · have hfilt : s.fAlive.filter (fun w => (p w).isSome = true) =
            insert w₁ (insert w₂ (s1.fAlive.filter (fun w => (p' w).isSome = true))) := by
          ext w; simp only [Finset.mem_filter, Finset.mem_insert, p, s1, apply, chargeSpell]
          by_cases h1 : w = w₁
          · subst h1; simp [hw1A]
          · by_cases h2 : w = w₂
            · subst h2; simp [h1, hw2A]
            · simp [h1, h2]
        rw [hfilt, Finset.card_insert_of_notMem (by simp [hne12, hw1_n]),
            Finset.card_insert_of_notMem (by simp [hw2_n]), hCard']
        simp only [List.length_cons]; omega
    | _ => simp [IsPCBPortalAct] at ha

/-- **Theorem 3 (`post_combat_board_extendability_iff`)**:
From any clean post-`CombatSpells` state `s_cs` (`PCBCleanEntry I s_cs`, `PCBHandCovers s_cs b`),
a partial placement set `part : Finset (H × T)` is extendable to a **purely operationally realizable**
complete `PostCombatBoard` (`PCBRealizable I s_cs b final` executing ALL 6 subphases — walks/cycles,
early exiles, Cat 3b spawns incl. dist-2 `raise_zombie`, late exiles, `reposition`/`retreat` shifts
incl. newly spawned minions, and `≤ 2` `portal` swaps — in `FullExec`!) **if and only if** the
unified flow/matching + Spawn-Cover graph `G(part)` is feasible (`UnifiedGraphFeasible I s_cs b part`),
guaranteeing **zero unreachable dead ends**! -/
theorem post_combat_board_extendability_iff {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (hclean : PCBCleanEntry I s_cs) (b : Cat3Budget)
    (hcov : PCBHandCovers s_cs b) (part : Finset (H × T)) :
    (∃ final : H → Option T,
      (∀ p ∈ part, final p.1 = some p.2) ∧ PCBRealizable I s_cs b final) ↔
    UnifiedGraphFeasible I s_cs b part := by
  constructor
  · -- (→) GENUINE WITNESS EXTRACTION from the 6-subphase operational `FullExec` trace!
    rintro ⟨final, hpart, acts_walk, acts_ex1, acts_sp, acts_ex2, acts_shift, acts_port,
            s_w, s_ex1, s_sp, s_ex2, s_sh, s_fin,
            hex_w, hex_ex1, hex_sp, hex_ex2, hex_sh, hex_pt,
            his_w, his_ex1, his_sp, his_ex2, his_sh, his_pt,
            hnd_sh, hnd_pt, hdisj_sp, hpt_cs, hex2_cs,
            hb_rp, hb_rt, hb_pt, hb_sp, hb_ls, hb_fr, hb_rz, hfin_eq⟩
    obtain ⟨hwf_w, hA_w, hEx_w, hAtk_w, hSp_w, hTy_w, hDu_w, hSG_w, hLG_w, hFG_w, hF_w, hEP_w, hSt_w, hT_w, hB_w, hRe_w, hMv_w⟩ :=
      extract_walk_summary I hclean.2.1 his_w hex_w
    obtain ⟨hwf_ex1, hst_ex1, hsub_ex1, hex1_info, _⟩ :=
      extract_exile_summary I hwf_w his_ex1 hex_ex1
    have hPos_ex1 : ∀ w, s_ex1.fPos w = s_w.fPos w := fun w => by rw [hst_ex1]
    have hEx_ex1 : s_ex1.fExhausted = s_cs.fExhausted := by rw [hst_ex1]; exact hEx_w
    have hAtk_ex1 : s_ex1.fAttacked = s_cs.fAttacked := by rw [hst_ex1]; exact hAtk_w
    have hTy_ex1 : s_ex1.fType = s_cs.fType := by rw [hst_ex1]; exact hTy_w
    have hDu_ex1 : s_ex1.fDur = s_cs.fDur := by rw [hst_ex1]; exact hDu_w
    have hSG_ex1 : s_ex1.fSpawnGrant = s_cs.fSpawnGrant := by rw [hst_ex1]; exact hSG_w
    have hLG_ex1 : ∀ w, s_ex1.fLesserGrant w = 0 := fun w => by rw [hst_ex1, hLG_w]; exact hclean.2.2.2.1 w
    have hFG_ex1 : ∀ w, s_ex1.fFarGrant w = 0 := fun w => by rw [hst_ex1, hFG_w]; exact hclean.2.2.2.2.1 w
    have hF_ex1 : s_ex1.eFate = s_cs.eFate := by rw [hst_ex1]; exact hF_w
    have hEP_ex1 : s_ex1.ePos = s_cs.ePos := by rw [hst_ex1]; exact hEP_w
    have hT_ex1 : s_ex1.terrains = s_cs.terrains := by rw [hst_ex1]; exact hT_w
    have hB_ex1 : s_ex1.blockades = s_cs.blockades := by rw [hst_ex1]; exact hB_w
    have hRe_ex1 : s_ex1.reinf = s_cs.reinf := by rw [hst_ex1]; exact hRe_w
    obtain ⟨spawns0, hwf_sp, hA_sp, hExK_sp, hSpInfo0, hSlInj0, hHxInj0, hReOk0,
            hSpB0, hLsB0, hFrB0, hRzB0, hAtk_sp, hF_sp, hEP_sp, hT_sp, hB_sp⟩ :=
      extract_spawn_summary I s_cs s_ex1 s_sp acts_sp hclean hwf_ex1 (hA_w ▸ hsub_ex1) (fun _ _ => rfl)
        hEx_ex1 hAtk_ex1 hTy_ex1 hDu_ex1 hSG_ex1 hLG_ex1 hFG_ex1 hF_ex1 hEP_ex1 hT_ex1 hB_ex1 hRe_ex1
        his_sp hex_sp
    obtain ⟨hwf_ex2, hst_ex2, hsub_ex2, hex2_info, hex2_mem⟩ :=
      extract_exile_summary I hwf_sp his_ex2 hex_ex2
    obtain ⟨shMap, shRank, hwf_sh, hA_sh, hTy_sh, hDu_sh, hSG_sh, hF_sh, hEP_sh, hT_sh, hB_sh,
            hDom_sh, hInfo_sh, hAc_sh, hCR_sh, hCRt_sh⟩ :=
      extract_shift_summary I hwf_ex2 his_sh hnd_sh hex_sh
    obtain ⟨portP, hwf_fin, hA_fin, hTy_fin, hDom_pt, hInfo_pt, hNone_pt, hCard_pt⟩ :=
      extract_portal_summary I hwf_sh his_pt hnd_pt hex_pt
    -- Note: every spawned unit `Sum.inr r.slot` survives `acts_ex2` because `hex2_cs` forbids exiling non-`s_cs.fAlive` units!
    have hsp_surv : ∀ r ∈ spawns0, Sum.inr r.slot ∈ s_ex2.fAlive := by
      intro r hr
      by_contra hnm
      have hm_sp : Sum.inr r.slot ∈ s_sp.fAlive := hA_sp ▸ Finset.mem_union_right _ (Finset.mem_image_of_mem _ hr)
      have hact := hex2_mem (Sum.inr r.slot) hm_sp hnm
      exact (hSpInfo0 r hr).2.2.2.2.1 (hex2_cs _ hact _ rfl)
    -- Helper: lift a `SpawnRecord` in `spawns0` to attach its post-spawn `repoHex` from `shMap`!
    let liftSp : SpawnRecord S H T (FUnit U S) → SpawnRecord S H T (FUnit U S) := fun r =>
      { r with repoHex := match shMap (Sum.inr r.slot) with | some (_, h) => some h | none => none }
    have hlift_inj : ∀ r₁ ∈ spawns0, ∀ r₂ ∈ spawns0, liftSp r₁ = liftSp r₂ → r₁ = r₂ := by
      intro r₁ h1 r₂ h2 hEq
      have hsl : (liftSp r₁).slot = (liftSp r₂).slot := congrArg SpawnRecord.slot hEq
      exact hSlInj0 r₁ h1 r₂ h2 hsl
    let spawns : Finset (SpawnRecord S H T (FUnit U S)) := spawns0.image liftSp
    -- Build `op` on `s_cs.fAlive`:
    let op : FUnit U S → PostWalkOp H (FUnit U S) := fun w =>
      if w ∉ s_ex2.fAlive then .exile
      else match shMap w with
        | some (false, h) => .repo h
        | some (true, h) => .retreat h
        | none => match portP w with
          | some v => .portal v
          | none => .none
    let exEarly : FUnit U S → Bool := fun w => decide (w ∉ s_ex1.fAlive)
    -- Key fact: `s_ex2.fPos` agrees with `s_w.fPos` on surviving existing units and `r.spawnHex` on spawns!
    have hEx2_pos_ex : ∀ w ∈ s_cs.fAlive, w ∈ s_ex2.fAlive →
        s_ex2.fPos w = s_w.fPos w ∧ s_ex2.fType w = s_cs.fType w ∧ s_ex2.fDur w = s_cs.fDur w := by
      intro w hw hw2
      have hw_ex1 : w ∈ s_ex1.fAlive := by
        have h1 := hsub_ex2 hw2; rw [hA_sp, Finset.mem_union] at h1
        rcases h1 with h1 | h2
        · exact h1
        · rcases Finset.mem_image.mp h2 with ⟨r, hr, hEq⟩
          exact absurd (hEq ▸ hw) (hSpInfo0 r hr).2.2.2.2.1
      rw [hst_ex2]; simpa [hPos_ex1] using hExK_sp w hw_ex1
    have hEx2_pos_sp : ∀ r ∈ spawns0,
        s_ex2.fPos (Sum.inr r.slot) = r.spawnHex ∧ s_ex2.fType (Sum.inr r.slot) = r.utype ∧
        s_ex2.fDur (Sum.inr r.slot) = FriendlyDurs.empty := by
      intro r hr; rw [hst_ex2]
      have hi := hSpInfo0 r hr; exact ⟨hi.2.1, hi.2.2.1, hi.2.2.2.1⟩
    -- Notice newly spawned units NEVER retreat (since `Sum.inr r.slot ∉ s_cs.fAttacked` if we check:
    -- wait: could `s_cs.fAttacked` contain an unalive `Sum.inr r.slot`? Check! If a newly spawned unit
    -- somehow retreated, `acts_shift` would have `.castRetreat (Sum.inr r.slot) h` — wait: can a freshly
    -- spawned unit be in `s_cs.fAttacked`? Only if `s_cs` had garbage `fAttacked` outside `s_cs.fAlive`!
    -- Even better: if `s_cs` has `s_cs.fAttacked ⊆ s_cs.fAlive` — check `PCBCleanEntry`! Let's check!)
    -- WAIT: in `extract_shift_summary`, `hInfo_sh` gives `isRet = true → Sum.inr r.slot ∈ s_ex2.fAttacked = s_cs.fAttacked`!
    -- If we add `s_cs.fAttacked ⊆ s_cs.fAlive` to `PCBCleanEntry` (trivially true for every reachable state!),
    -- then `Sum.inr r.slot ∉ s_cs.fAlive` IMMEDIATELY proves `isRet = false` for EVERY spawned unit!!
    -- Let's check: does `PCBCleanEntry` have `s_cs.fAttacked ⊆ s_cs.fAlive`? Let's add it in the next edit!
    -- For now, let's check `s_fin.fPos` for every unit!
    have hfin_pos_ex : ∀ w ∈ s_cs.fAlive, ∀ h, existingFinalHex s_w.fPos op w = some h →
        w ∈ s_fin.fAlive ∧ s_fin.fPos w = h := by
      intro w hw h hfin
      by_cases hw2 : w ∈ s_ex2.fAlive
      · have hw_fin : w ∈ s_fin.fAlive := by rw [hA_fin, hA_sh]; exact hw2
        refine ⟨hw_fin, ?_⟩
        have hop_w : op w = match shMap w with
            | some (false, h') => .repo h'
            | some (true, h') => .retreat h'
            | none => match portP w with | some v => .portal v | none => .none := by
          simp [op, hw2]
        cases hsh : shMap w with
        | some p =>
          rcases p with ⟨isRet, h'⟩
          have hfin' : h' = h := by cases isRet <;> simpa [existingFinalHex, hop_w, hsh] using hfin
          subst hfin'
          have hnot_pt : portP w = none := Option.eq_none_iff_forall_not_mem.mpr fun v hv =>
            hdisj_sp w ((hDom_sh w).mp (by simp [hsh])) ((hDom_pt w).mp (by simp [Option.mem_def.mp hv]))
          rw [hNone_pt w hnot_pt]
          have hi := hInfo_sh w hw2; rw [hsh] at hi; exact hi.1
        | none =>
          cases hpt : portP w with
          | some v =>
            have hfin' : s_w.fPos v = h := by simpa [existingFinalHex, hop_w, hsh, hpt] using hfin
            have hi := hInfo_pt w v hpt
            have hv_cs : v ∈ s_cs.fAlive := hpt_cs v ((hDom_pt v).mp (by simp [hi.2.2.2.1]))
            have hv_ex2 : v ∈ s_ex2.fAlive := hA_sh ▸ hi.2.1
            have hv_nsh : shMap v = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
              hdisj_sp v ((hDom_sh v).mp (by simp [Option.mem_def.mp hx])) ((hDom_pt v).mp (by simp [hi.2.2.2.1]))
            have hv_shpos : s_sh.fPos v = s_ex2.fPos v := by
              have h1 := hInfo_sh v hv_ex2; rw [hv_nsh] at h1; exact h1
            rw [hi.2.2.2.2.2.2.2.2, hv_shpos, (hEx2_pos_ex v hv_cs hv_ex2).1, hfin']
          | none =>
            have hfin' : s_w.fPos w = h := by simpa [existingFinalHex, hop_w, hsh, hpt] using hfin
            rw [hNone_pt w hpt]
            have h1 := hInfo_sh w hw2; rw [hsh] at h1
            rw [h1, (hEx2_pos_ex w hw hw2).1, hfin']
      · simp [existingFinalHex, op, hw2] at hfin
    -- Newly spawned units NEVER retreat because `s_cs.fAttacked ⊆ s_cs.fAlive` (`hclean.2.2.2.2.2`)!
    have hAtk_ex2 : s_ex2.fAttacked = s_cs.fAttacked := by
      have h1 : s_ex2.fAttacked = s_sp.fAttacked := by rw [hst_ex2]
      exact h1.trans hAtk_sp
    have hF_ex2 : s_ex2.eFate = s_cs.eFate := by
      have h1 : s_ex2.eFate = s_sp.eFate := by rw [hst_ex2]
      exact h1.trans hF_sp
    have hEP_ex2 : s_ex2.ePos = s_cs.ePos := by
      have h1 : s_ex2.ePos = s_sp.ePos := by rw [hst_ex2]
      exact h1.trans hEP_sp
    have hT_ex2 : s_ex2.terrains = s_cs.terrains := by
      have h1 : s_ex2.terrains = s_sp.terrains := by rw [hst_ex2]
      exact h1.trans hT_sp
    have hB_ex2 : s_ex2.blockades = s_cs.blockades := by
      have h1 : s_ex2.blockades = s_sp.blockades := by rw [hst_ex2]
      exact h1.trans hB_sp
    have hsp_no_ret : ∀ r ∈ spawns0, ∀ h, shMap (Sum.inr r.slot) ≠ some (true, h) := by
      intro r hr h hEq
      have hi := hInfo_sh (Sum.inr r.slot) (hsp_surv r hr)
      rw [hEq] at hi
      have hatk : Sum.inr r.slot ∈ s_cs.fAttacked := by rw [← hAtk_ex2]; exact hi.2.2.1 rfl
      exact (hSpInfo0 r hr).2.2.2.2.1 (hclean.2.2.2.2.2 hatk)
    -- Final position of every spawned unit `r ∈ spawns0`:
    have hfin_pos_sp : ∀ r ∈ spawns0,
        Sum.inr r.slot ∈ s_fin.fAlive ∧ s_fin.fPos (Sum.inr r.slot) = (liftSp r).finalHex := by
      intro r hr
      have hr_fin : Sum.inr r.slot ∈ s_fin.fAlive := by rw [hA_fin, hA_sh]; exact hsp_surv r hr
      have hr_npt : portP (Sum.inr r.slot) = none := Option.eq_none_iff_forall_not_mem.mpr fun v hv =>
        (hSpInfo0 r hr).2.2.2.2.1 (hpt_cs _ ((hDom_pt _).mp (by simp [Option.mem_def.mp hv])))
      refine ⟨hr_fin, ?_⟩
      rw [hNone_pt _ hr_npt]
      have hi := hInfo_sh (Sum.inr r.slot) (hsp_surv r hr)
      cases hsh : shMap (Sum.inr r.slot) with
      | none =>
        rw [hsh] at hi
        simp only [liftSp, hsh, SpawnRecord.finalHex, Option.getD_none]
        exact hi.trans (hEx2_pos_sp r hr).1
      | some p =>
        rw [hsh] at hi
        simp only [liftSp, hsh, SpawnRecord.finalHex, Option.getD_some]
        exact hi.1
    -- Assemble the complete `UnifiedGraphWitness I s_cs b part`!
    refine ⟨{
      walkHex := s_w.fPos
      op := op
      exileEarly := exEarly
      spawns := spawns
      walk_valid := fun w hw => by
        rcases (hMv_w w hw).2 with heq | hv
        · exact Or.inl heq
        · exact Or.inr ⟨hv.1, hv.2.1, hv.2.2.1, hv.2.2.2.1,
                        walkPath_mono_steps (Nat.sub_le _ _) hv.2.2.2.2.1, hv.2.2.2.2.2⟩
      walk_inj := fun w₁ h1 w₂ h2 hEq => hwf_w.1 w₁ (hA_w.symm ▸ h1) w₂ (hA_w.symm ▸ h2) hEq
      op_valid := fun w hw => by
        by_cases hw2 : w ∈ s_ex2.fAlive
        · have hpos2 := hEx2_pos_ex w hw hw2
          have hop_w : op w = match shMap w with
              | some (false, h') => .repo h'
              | some (true, h') => .retreat h'
              | none => match portP w with | some v => .portal v | none => .none := by simp [op, hw2]
          rw [hop_w]
          cases hsh : shMap w with
          | some p =>
            rcases p with ⟨isRet, h'⟩
            have hi := hInfo_sh w hw2; rw [hsh] at hi
            have hst_w : fStats I s_cs w = { fStats I s_ex2 w with spawn := (fStats I s_cs w).spawn } := by
              simp [fStats, effectiveFriendlyStats, hpos2.2.1, hpos2.2.2]
            have hce_cs : canEnterHex (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades h' := by
              have hce2 : canEnterHex (fStats I s_ex2 w) I.water s_cs.terrains s_cs.blockades h' := by
                simpa [hT_ex2, hB_ex2] using hi.2.2.2.2.1
              refine ⟨hce2.1, fun hwat => by rw [hst_w]; exact hce2.2.1 hwat,
                      fun τ hτ => by rw [hst_w]; have h := hce2.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
            cases isRet with
            | false =>
              exact ⟨by simpa [fIsMinion, hpos2.2.1] using hi.2.1,
                     by simpa [hpos2.1] using hi.2.2.2.1, hce_cs,
                     fun e hke => by simpa [hEP_ex2] using hi.2.2.2.2.2 e (by rw [hF_ex2]; exact hke)⟩
            | true =>
              exact ⟨by simpa [fIsMinion, hpos2.2.1] using hi.2.1,
                     by rw [← hAtk_ex2]; exact hi.2.2.1 rfl,
                     by simpa [hpos2.1] using hi.2.2.2.1, hce_cs,
                     fun e hke => by simpa [hEP_ex2] using hi.2.2.2.2.2 e (by rw [hF_ex2]; exact hke)⟩
          | none =>
            cases hpt : portP w with
            | none => trivial
            | some v =>
              have hi := hInfo_pt w v hpt
              have hv_cs : v ∈ s_cs.fAlive := hpt_cs v ((hDom_pt v).mp (by simp [hi.2.2.2.1]))
              have hv_ex2 : v ∈ s_ex2.fAlive := hA_sh ▸ hi.2.1
              have hv_nsh : shMap v = none := Option.eq_none_iff_forall_not_mem.mpr fun x hx =>
                hdisj_sp v ((hDom_sh v).mp (by simp [Option.mem_def.mp hx])) ((hDom_pt v).mp (by simp [hi.2.2.2.1]))
              have hv_pos2 := hEx2_pos_ex v hv_cs hv_ex2
              have hv_shpos : s_sh.fPos v = s_w.fPos v := by
                have h1 := hInfo_sh v hv_ex2; rw [hv_nsh] at h1; exact h1.trans hv_pos2.1
              have hw_shpos : s_sh.fPos w = s_w.fPos w := by
                have h1 := hInfo_sh w hw2; rw [hsh] at h1; exact h1.trans hpos2.1
              have hst_w : fStats I s_cs w = { fStats I s_sh w with spawn := (fStats I s_cs w).spawn } := by
                simp [fStats, effectiveFriendlyStats, hTy_sh, hDu_sh, hpos2.2.1, hpos2.2.2]
              have hst_v : fStats I s_cs v = { fStats I s_sh v with spawn := (fStats I s_cs v).spawn } := by
                simp [fStats, effectiveFriendlyStats, hTy_sh, hDu_sh, hv_pos2.2.1, hv_pos2.2.2]
              have hce_w : canEnterHex (fStats I s_cs w) I.water s_cs.terrains s_cs.blockades (s_w.fPos v) := by
                have hc : canEnterHex (fStats I s_sh w) I.water s_cs.terrains s_cs.blockades (s_w.fPos v) := by
                  simpa [hT_sh, hB_sh, hT_ex2, hB_ex2, hv_shpos] using hi.2.2.2.2.2.2.1
                exact ⟨hc.1, fun hwat => by rw [hst_w]; exact hc.2.1 hwat,
                       fun τ hτ => by rw [hst_w]; have h := hc.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
              have hce_v : canEnterHex (fStats I s_cs v) I.water s_cs.terrains s_cs.blockades (s_w.fPos w) := by
                have hc : canEnterHex (fStats I s_sh v) I.water s_cs.terrains s_cs.blockades (s_w.fPos w) := by
                  simpa [hT_sh, hB_sh, hT_ex2, hB_ex2, hw_shpos] using hi.2.2.2.2.2.2.2.1
                exact ⟨hc.1, fun hwat => by rw [hst_v]; exact hc.2.1 hwat,
                       fun τ hτ => by rw [hst_v]; have h := hc.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
              exact ⟨hv_cs, hi.2.2.1, by simp [op, hv_ex2, hv_nsh, hi.2.2.2.1],
                     by simpa [fIsMinion, hTy_sh, hpos2.2.1] using hi.2.2.2.2.1,
                     by simpa [fIsMinion, hTy_sh, hv_pos2.2.1] using hi.2.2.2.2.2.1, hce_w, hce_v⟩
        · simp only [op, hw2]
          by_cases hw1 : w ∈ s_ex1.fAlive
          · have h2 := hex2_info w (hA_sp ▸ Finset.mem_union_left _ hw1) hw2
            exact ⟨h2.1, by simpa [fIsMinion, (hExK_sp w hw1).2.1] using h2.2⟩
          · have h1 := hex1_info w (hA_w.symm ▸ hw) hw1
            exact ⟨h1.1, by simpa [fIsMinion, hTy_w] using h1.2⟩
      spawns_valid := fun r hr => by
        rcases Finset.mem_image.mp hr with ⟨r0, hr0, rfl⟩
        have hi0 := hSpInfo0 r0 hr0
        have hanc_cs : r0.anchor ∈ s_cs.fAlive := hA_w ▸ hsub_ex1 hi0.2.2.2.2.2.1
        refine ⟨hi0.2.2.2.2.1, hanc_cs, hi0.2.2.2.2.2.2.1,
                by intro h; simp [liftSp, exEarly, hi0.2.2.2.2.2.1] at h,
                hi0.2.2.2.2.2.2.2.1, hi0.2.2.2.2.2.2.2.2.1, ?_, ?_, ?_⟩
        · intro w hw hEq
          have hnw1 : w ∉ s_ex1.fAlive := fun hw1 => hi0.2.2.2.2.2.2.2.2.2.1 w hw1 (hEq.trans (hPos_ex1 w).symm)
          have hnw2 : w ∉ s_ex2.fAlive := fun hw2 => by
            have h1 := hsub_ex2 hw2; rw [hA_sp, Finset.mem_union] at h1
            rcases h1 with h1 | h2
            · exact hnw1 h1
            · rcases Finset.mem_image.mp h2 with ⟨x, hx, hxEq⟩
              exact (hSpInfo0 x hx).2.2.2.2.1 (hxEq ▸ hw)
          exact ⟨by simp [op, hnw2], by simp [exEarly, hnw1]⟩
        · simpa [liftSp, hPos_ex1] using hi0.2.2.2.2.2.2.2.2.2.2
        · dsimp only [liftSp]
          cases hsh : shMap (Sum.inr r0.slot) with
          | none => trivial
          | some p =>
            rcases p with ⟨isRet, h'⟩
            have his := hInfo_sh (Sum.inr r0.slot) (hsp_surv r0 hr0); rw [hsh] at his
            have hpos_r := hEx2_pos_sp r0 hr0
            have hst_r : I.typeStats r0.utype = { fStats I s_ex2 (Sum.inr r0.slot) with spawn := (I.typeStats r0.utype).spawn } := by
              simp [fStats, effectiveFriendlyStats, hpos_r.2.1, hpos_r.2.2, FriendlyDurs.empty]
            have hce_r : canEnterHex (I.typeStats r0.utype) I.water s_cs.terrains s_cs.blockades h' := by
              have hc : canEnterHex (fStats I s_ex2 (Sum.inr r0.slot)) I.water s_cs.terrains s_cs.blockades h' := by
                simpa [hT_ex2, hB_ex2] using his.2.2.2.2.1
              exact ⟨hc.1, fun hwat => by rw [hst_r]; exact hc.2.1 hwat,
                     fun τ hτ => by rw [hst_r]; have h := hc.2.2 τ hτ; cases τ <;> simpa [terrainAllowsEntry] using h⟩
            exact ⟨by have hmin := his.2.1; simp [fIsMinion, hpos_r.2.1] at hmin; exact hmin,
                   by simpa [hpos_r.1] using his.2.2.2.1, hce_r,
                   fun e hke => by simpa [hEP_ex2] using his.2.2.2.2.2 e (by rw [hF_ex2]; exact hke)⟩
      spawns_slot_inj := fun r₁ h1 r₂ h2 hEq => by
        rcases Finset.mem_image.mp h1 with ⟨a₁, ha1, rfl⟩
        rcases Finset.mem_image.mp h2 with ⟨a₂, ha2, rfl⟩
        exact congrArg liftSp (hSlInj0 a₁ ha1 a₂ ha2 hEq)
      spawns_spawnHex_inj := fun r₁ h1 r₂ h2 hEq => by
        rcases Finset.mem_image.mp h1 with ⟨a₁, ha1, rfl⟩
        rcases Finset.mem_image.mp h2 with ⟨a₂, ha2, rfl⟩
        exact congrArg liftSp (hHxInj0 a₁ ha1 a₂ ha2 hEq)
      spawns_finalHex_inj := fun r₁ h1 r₂ h2 hEq => by
        rcases Finset.mem_image.mp h1 with ⟨a₁, ha1, rfl⟩
        rcases Finset.mem_image.mp h2 with ⟨a₂, ha2, rfl⟩
        have hf1 := hfin_pos_sp a₁ ha1; have hf2 := hfin_pos_sp a₂ ha2
        have huq : (Sum.inr a₁.slot : FUnit U S) = Sum.inr a₂.slot :=
          hwf_fin.1 _ hf1.1 _ hf2.1 (hf1.2.trans (hEq.trans hf2.2.symm))
        exact congrArg liftSp (hSlInj0 a₁ ha1 a₂ ha2 (Sum.inr.inj huq))
      shiftRank := shRank
      shift_acyclic_exist_exist := fun w₁ hw1 w₂ hw2 hne12 hm1 => by
        by_cases hw1_2 : w₁ ∈ s_ex2.fAlive
        · have hop1 : op w₁ = match shMap w₁ with
              | some (false, h') => .repo h' | some (true, h') => .retreat h'
              | none => match portP w₁ with | some v => .portal v | none => .none := by simp [op, hw1_2]
          by_cases hw2_2 : w₂ ∈ s_ex2.fAlive
          · have hop2 : op w₂ = match shMap w₂ with
                | some (false, h') => .repo h' | some (true, h') => .retreat h'
                | none => match portP w₂ with | some v => .portal v | none => .none := by simp [op, hw2_2]
            rw [hop1] at hm1; rw [hop2]
            cases hsh1 : shMap w₁ with
            | none => cases hpt1 : portP w₁ <;> simp [hsh1, hpt1] at hm1
            | some p1 =>
              rcases p1 with ⟨isRet1, h1⟩
              have h1eq : h1 = s_ex2.fPos w₂ := by
                have h := (hEx2_pos_ex w₂ hw2 hw2_2).1
                cases isRet1 <;> simp [hsh1] at hm1 <;> exact hm1.trans h.symm
              have hac := hAc_sh w₁ hw1_2 isRet1 h1 hsh1 w₂ hw2_2 hne12 h1eq
              cases hsh2 : shMap w₂ with
              | none => rw [hsh2] at hac; simp at hac
              | some p2 => rcases p2 with ⟨isRet2, h2⟩; cases isRet2 <;> exact hac.2
          · simp [op, hw2_2]
        · simp [op, hw1_2] at hm1
      shift_acyclic_exist_spawn := fun w₁ hw1 r₂ hr2 hm1 => by
        rcases Finset.mem_image.mp hr2 with ⟨a₂, ha2, rfl⟩
        by_cases hw1_2 : w₁ ∈ s_ex2.fAlive
        · have hop1 : op w₁ = match shMap w₁ with
              | some (false, h') => .repo h' | some (true, h') => .retreat h'
              | none => match portP w₁ with | some v => .portal v | none => .none := by simp [op, hw1_2]
          rw [hop1] at hm1
          have hne12 : w₁ ≠ Sum.inr a₂.slot := fun hEq => (hSpInfo0 a₂ ha2).2.2.2.2.1 (hEq ▸ hw1)
          cases hsh1 : shMap w₁ with
          | none => cases hpt1 : portP w₁ <;> simp [hsh1, hpt1] at hm1
          | some p1 =>
            rcases p1 with ⟨isRet1, h1⟩
            have h1eq : h1 = s_ex2.fPos (Sum.inr a₂.slot) := by
              have h := (hEx2_pos_sp a₂ ha2).1
              cases isRet1 <;> simp [hsh1] at hm1 <;> exact hm1.trans h.symm
            have hac := hAc_sh w₁ hw1_2 isRet1 h1 hsh1 (Sum.inr a₂.slot) (hsp_surv a₂ ha2) hne12 h1eq
            refine ⟨?_, hac.2⟩
            cases hsh2 : shMap (Sum.inr a₂.slot) with
            | none => rw [hsh2] at hac; simp at hac
            | some _ => simp [liftSp, hsh2]
        · simp [op, hw1_2] at hm1
      shift_acyclic_spawn_exist := fun r₁ hr1 h1 hrh w₂ hw2 heq => by
        rcases Finset.mem_image.mp hr1 with ⟨a₁, ha1, rfl⟩
        by_cases hw2_2 : w₂ ∈ s_ex2.fAlive
        · have hop2 : op w₂ = match shMap w₂ with
              | some (false, h') => .repo h' | some (true, h') => .retreat h'
              | none => match portP w₂ with | some v => .portal v | none => .none := by simp [op, hw2_2]
          rw [hop2]
          have hne12 : Sum.inr a₁.slot ≠ w₂ := fun hEq => (hSpInfo0 a₁ ha1).2.2.2.2.1 (hEq.symm ▸ hw2)
          cases hsh1 : shMap (Sum.inr a₁.slot) with
          | none => simp [liftSp, hsh1] at hrh
          | some p1 =>
            rcases p1 with ⟨isRet1, h'⟩
            simp only [liftSp, hsh1, Option.some.injEq] at hrh; subst hrh
            have hac := hAc_sh (Sum.inr a₁.slot) (hsp_surv a₁ ha1) isRet1 h' hsh1 w₂ hw2_2 hne12
              (heq.trans (hEx2_pos_ex w₂ hw2 hw2_2).1.symm)
            cases hsh2 : shMap w₂ with
            | none => rw [hsh2] at hac; simp at hac
            | some p2 => rcases p2 with ⟨isRet2, h2⟩; cases isRet2 <;> exact hac.2
        · simp [op, hw2_2]
      shift_acyclic_spawn_spawn := fun r₁ hr1 h1 hrh r₂ hr2 hne heq => by
        rcases Finset.mem_image.mp hr1 with ⟨a₁, ha1, rfl⟩
        rcases Finset.mem_image.mp hr2 with ⟨a₂, ha2, rfl⟩
        have hne12 : (Sum.inr a₁.slot : FUnit U S) ≠ Sum.inr a₂.slot := fun hEq =>
          hne (congrArg liftSp (hSlInj0 a₁ ha1 a₂ ha2 (Sum.inr.inj hEq)))
        cases hsh1 : shMap (Sum.inr a₁.slot) with
        | none => simp [liftSp, hsh1] at hrh
        | some p1 =>
          rcases p1 with ⟨isRet1, h'⟩
          simp only [liftSp, hsh1, Option.some.injEq] at hrh; subst hrh
          have hac := hAc_sh (Sum.inr a₁.slot) (hsp_surv a₁ ha1) isRet1 h' hsh1
            (Sum.inr a₂.slot) (hsp_surv a₂ ha2) hne12 (heq.trans (hEx2_pos_sp a₂ ha2).1.symm)
          refine ⟨?_, hac.2⟩
          cases hsh2 : shMap (Sum.inr a₂.slot) with
          | none => rw [hsh2] at hac; simp at hac
          | some _ => simp [liftSp, hsh2]
      final_disjoint := fun w₁ h1 w₂ h2 hx1 hx2 hf1 hf2 hEq => by
        have hp1 := hfin_pos_ex w₁ h1 hx1 hf1
        have hp2 := hfin_pos_ex w₂ h2 hx2 hf2
        exact hwf_fin.1 w₁ hp1.1 w₂ hp2.1 (hp1.2.trans (hEq.trans hp2.2.symm))
      spawn_disjoint_final := fun r hr w hw h hf hEq => by
        rcases Finset.mem_image.mp hr with ⟨a, ha, rfl⟩
        have hp1 := hfin_pos_sp a ha
        have hp2 := hfin_pos_ex w hw h hf
        have huq := hwf_fin.1 _ hp1.1 w hp2.1 (hp1.2.trans (hEq.trans hp2.2.symm))
        exact (hSpInfo0 a ha).2.2.2.2.1 (huq ▸ hw)
      reinf_ok := by
        have hfilt_im : spawns.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar) =
            (spawns0.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).image liftSp := by
          ext r; simp only [spawns, Finset.mem_filter, Finset.mem_image]
          constructor
          · rintro ⟨⟨a, ha, rfl⟩, hm⟩; exact ⟨a, ⟨ha, hm⟩, rfl⟩
          · rintro ⟨a, ⟨ha, hm⟩, rfl⟩; exact ⟨⟨a, ha, rfl⟩, hm⟩
        have hval : ((spawns0.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).image liftSp).val.map SpawnRecord.utype =
            ((spawns0.filter (fun r => r.mode ≠ .raiseZombie ∧ r.mode ≠ .raiseZombieFar)).val.map SpawnRecord.utype) := by
          rw [Finset.image_val_of_injOn (fun a ha b hb hEq => hlift_inj a (Finset.mem_filter.mp ha).1 b (Finset.mem_filter.mp hb).1 hEq)]
          rw [Multiset.map_map]; rfl
        rw [hfilt_im, hval]; exact hReOk0
      repo_budget := by
        -- Map existing repo units + spawned repo units injectively into `s_ex2.fAlive.filter (∃ h, shMap w = some (false, h))`!
        let S_ex := s_cs.fAlive.filter (fun w => (op w).isRepo = true)
        let S_sp := (spawns.filter (fun r => r.repoHex.isSome = true)).image (fun r => (Sum.inr r.slot : FUnit U S))
        have hcard_sp : (spawns.filter (fun r => r.repoHex.isSome = true)).card = S_sp.card :=
          (Finset.card_image_of_injOn fun r₁ h1 r₂ h2 hEq => by
            rcases Finset.mem_image.mp (Finset.mem_filter.mp h1).1 with ⟨a₁, ha1, rfl⟩
            rcases Finset.mem_image.mp (Finset.mem_filter.mp h2).1 with ⟨a₂, ha2, rfl⟩
            exact congrArg liftSp (hSlInj0 a₁ ha1 a₂ ha2 (Sum.inr.inj hEq))).symm
        have hdisj : Disjoint S_ex S_sp := by
          rw [Finset.disjoint_left]; intro w h1 h2
          rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
          rcases Finset.mem_image.mp (Finset.mem_filter.mp hr).1 with ⟨a, ha, rfl⟩
          exact (hSpInfo0 a ha).2.2.2.2.1 (Finset.mem_filter.mp h1).1
        have hsub : S_ex ∪ S_sp ⊆ s_ex2.fAlive.filter (fun w => ∃ h, shMap w = some (false, h)) := by
          intro w hw; rw [Finset.mem_filter]
          rcases Finset.mem_union.mp hw with h1 | h2
          · have h1' := Finset.mem_filter.mp h1
            by_cases hw2 : w ∈ s_ex2.fAlive
            · refine ⟨hw2, ?_⟩
              cases hsh : shMap w with
              | some p =>
                rcases p with ⟨isRet, h'⟩
                cases isRet with
                | false => exact ⟨h', rfl⟩
                | true => simp [op, hw2, hsh, PostWalkOp.isRepo] at h1'
              | none => cases hpt : portP w <;> simp [op, hw2, hsh, hpt, PostWalkOp.isRepo] at h1'
            · simp [op, hw2, PostWalkOp.isRepo] at h1'
          · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
            have hr' := Finset.mem_filter.mp hr
            rcases Finset.mem_image.mp hr'.1 with ⟨a, ha, rfl⟩
            refine ⟨hsp_surv a ha, ?_⟩
            cases hsh : shMap (Sum.inr a.slot) with
            | none => simp [liftSp, hsh] at hr'
            | some p =>
              rcases p with ⟨isRet, h'⟩
              cases isRet with
              | false => exact ⟨h', rfl⟩
              | true => exact absurd hsh (hsp_no_ret a ha h')
        rw [hcard_sp, ← Finset.card_union_of_disjoint hdisj]
        exact le_trans (Finset.card_le_card hsub) (hCR_sh ▸ hb_rp)
      retreat_budget := by
        have hsub : s_cs.fAlive.filter (fun w => (op w).isRetreat = true) ⊆
            s_ex2.fAlive.filter (fun w => ∃ h, shMap w = some (true, h)) := by
          intro w hw; have hw' := Finset.mem_filter.mp hw; rw [Finset.mem_filter]
          by_cases hw2 : w ∈ s_ex2.fAlive
          · refine ⟨hw2, ?_⟩
            cases hsh : shMap w with
            | some p =>
              rcases p with ⟨isRet, h'⟩
              cases isRet with
              | false => simp [op, hw2, hsh, PostWalkOp.isRetreat] at hw'
              | true => exact ⟨h', rfl⟩
            | none => cases hpt : portP w <;> simp [op, hw2, hsh, hpt, PostWalkOp.isRetreat] at hw'
          · simp [op, hw2, PostWalkOp.isRetreat] at hw'
        exact le_trans (Finset.card_le_card hsub) (hCRt_sh ▸ hb_rt)
      portal_budget := by
        have hsub : s_cs.fAlive.filter (fun w => (op w).isPortal = true) ⊆
            s_sh.fAlive.filter (fun w => (portP w).isSome = true) := by
          intro w hw; have hw' := Finset.mem_filter.mp hw; rw [Finset.mem_filter]
          by_cases hw2 : w ∈ s_ex2.fAlive
          · refine ⟨hA_sh ▸ hw2, ?_⟩
            cases hsh : shMap w with
            | some p => rcases p with ⟨isRet, h'⟩; cases isRet <;> simp [op, hw2, hsh, PostWalkOp.isPortal] at hw'
            | none => cases hpt : portP w with
              | none => simp [op, hw2, hsh, hpt, PostWalkOp.isPortal] at hw'
              | some _ => simp
          · simp [op, hw2, PostWalkOp.isPortal] at hw'
        have hle := Finset.card_le_card hsub
        rw [hCard_pt] at hle; omega
      spawnSpell_budget := by
        have hEq : (spawns.filter (fun r => r.mode = .spawnSpell)).image SpawnRecord.anchor =
            (spawns0.filter (fun r => r.mode = .spawnSpell)).image SpawnRecord.anchor := by
          ext a; simp only [spawns, Finset.mem_image, Finset.mem_filter]
          constructor
          · rintro ⟨_, ⟨⟨r0, hr0, rfl⟩, hm⟩, rfl⟩; exact ⟨r0, ⟨hr0, hm⟩, rfl⟩
          · rintro ⟨r0, ⟨hr0, hm⟩, rfl⟩; exact ⟨liftSp r0, ⟨⟨r0, hr0, rfl⟩, hm⟩, rfl⟩
        rw [hEq]; exact le_trans hSpB0 hb_sp
      lesser_budget := by
        have hEq : spawns.filter (fun r => r.mode = .lesserSpawn) =
            (spawns0.filter (fun r => r.mode = .lesserSpawn)).image liftSp := by
          ext r; simp only [spawns, Finset.mem_filter, Finset.mem_image]
          constructor
          · rintro ⟨⟨a, ha, rfl⟩, hm⟩; exact ⟨a, ⟨ha, hm⟩, rfl⟩
          · rintro ⟨a, ⟨ha, hm⟩, rfl⟩; exact ⟨⟨a, ha, rfl⟩, hm⟩
        rw [hEq]; exact le_trans Finset.card_image_le (le_trans hLsB0 hb_ls)
      far_budget := by
        have hEq : spawns.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar) =
            (spawns0.filter (fun r => r.mode = .farspawn ∨ r.mode = .raiseZombieFar)).image liftSp := by
          ext r; simp only [spawns, Finset.mem_filter, Finset.mem_image]
          constructor
          · rintro ⟨⟨a, ha, rfl⟩, hm⟩; exact ⟨a, ⟨ha, hm⟩, rfl⟩
          · rintro ⟨a, ⟨ha, hm⟩, rfl⟩; exact ⟨⟨a, ha, rfl⟩, hm⟩
        rw [hEq]; exact le_trans Finset.card_image_le (le_trans hFrB0 hb_fr)
      raise_budget := by
        have hEq : spawns.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar) =
            (spawns0.filter (fun r => r.mode = .raiseZombie ∨ r.mode = .raiseZombieFar)).image liftSp := by
          ext r; simp only [spawns, Finset.mem_filter, Finset.mem_image]
          constructor
          · rintro ⟨⟨a, ha, rfl⟩, hm⟩; exact ⟨a, ⟨ha, hm⟩, rfl⟩
          · rintro ⟨a, ⟨ha, hm⟩, rfl⟩; exact ⟨⟨a, ha, rfl⟩, hm⟩
        rw [hEq]; exact le_trans Finset.card_image_le (le_trans hRzB0 hb_rz)
      covers_part := fun p hp => by
        have hfp := hpart p hp
        rw [hfin_eq] at hfp
        unfold friendlyHexType at hfp
        by_cases hEx : ∃ w ∈ s_fin.fAlive, s_fin.fPos w = p.1
        · simp only [hEx, ↓reduceDIte, Option.some.injEq] at hfp
          set u := Classical.choose hEx
          have hu := Classical.choose_spec hEx
          have hu_sp : u ∈ s_sp.fAlive := hsub_ex2 (hA_sh ▸ hA_fin ▸ hu.1)
          rw [hA_sp, Finset.mem_union] at hu_sp
          rcases hu_sp with hu1 | hu2
          · left
            have hu_cs : u ∈ s_cs.fAlive := hA_w ▸ hsub_ex1 hu1
            have hu_ex2 : u ∈ s_ex2.fAlive := hA_sh ▸ hA_fin ▸ hu.1
            have hty_u : s_cs.fType u = p.2 := by
              rw [← hfp, hTy_fin, hTy_sh, (hEx2_pos_ex u hu_cs hu_ex2).2.1]
            have hsome : ∃ h', existingFinalHex s_w.fPos op u = some h' := by
              have hne_ex : op u ≠ .exile := by
                simp only [op, hu_ex2]
                cases shMap u with
                | some q => rcases q with ⟨isRet, h'⟩; cases isRet <;> simp
                | none => cases portP u <;> simp
              cases hop : op u with
              | none => exact ⟨s_w.fPos u, by simp [existingFinalHex, hop]⟩
              | repo h' => exact ⟨h', by simp [existingFinalHex, hop]⟩
              | retreat h' => exact ⟨h', by simp [existingFinalHex, hop]⟩
              | portal v => exact ⟨s_w.fPos v, by simp [existingFinalHex, hop]⟩
              | exile => exact absurd hop hne_ex
            obtain ⟨h', hh'⟩ := hsome
            have hp_eq : h' = p.1 := (hfin_pos_ex u hu_cs h' hh').2.symm.trans hu.2
            exact ⟨u, hu_cs, hty_u, hp_eq ▸ hh'⟩
          · right
            rcases Finset.mem_image.mp hu2 with ⟨a, ha, huEq⟩
            have hf := hfin_pos_sp a ha
            have hpos_eq : (liftSp a).finalHex = p.1 := hf.2.symm.trans (huEq ▸ hu.2)
            have hty_eq : (liftSp a).utype = p.2 := by
              have h1 := (hEx2_pos_sp a ha).2.1
              rw [← hfp, hTy_fin, hTy_sh, ← huEq]; exact h1.symm
            exact ⟨liftSp a, Finset.mem_image_of_mem _ ha, hpos_eq, hty_eq⟩
        · simp only [hEx, ↓reduceDIte] at hfp; cases hfp
    }⟩
  · -- (←) FULL 6-SUBPHASE OPERATIONAL REALIZATION IN `FullExec`!
    rintro ⟨W⟩
    -- 1. Subphase 4.1: Walks & Cycles (`realize_walks_and_cycles`)
    obtain ⟨acts_walk, s_w, hex_w, his_w, hwf_w, hA_w, hP_w, hEx_w, hAtk_w, hSp_w, hTy_w, hDu_w,
            hSG_w, hLG_w, hFG_w, hF_w, hEP_w, hSt_w, hT_w, hB_w, hHa_w, hMa_w, hRe_w, hIn_w, hRp_w⟩ :=
      realize_walks_and_cycles I s_cs hclean W.walkHex W.walk_valid W.walk_inj
    -- 2. Subphase 4.2: Early Exiles (`realize_exiles`)
    let E1 : Finset (FUnit U S) := s_cs.fAlive.filter (fun w => W.op w = .exile ∧ W.exileEarly w = true)
    have hE1_sub : E1 ⊆ s_w.fAlive := hA_w.symm ▸ Finset.filter_subset _ _
    have hE1_allow : E1.Nonempty → I.allowExile = true := by
      rintro ⟨w, hw⟩; have hw' := Finset.mem_filter.mp hw
      have hov := W.op_valid w hw'.1; rw [hw'.2.1] at hov; exact hov.1
    have hE1_min : ∀ w ∈ E1, fIsMinion I s_w w = true := by
      intro w hw; have hw' := Finset.mem_filter.mp hw
      have hov := W.op_valid w hw'.1; rw [hw'.2.1] at hov; simpa [fIsMinion, hTy_w] using hov.2
    obtain ⟨acts_ex1, hex_ex1, his_ex1, _⟩ := realize_exiles I E1 s_w hE1_sub hE1_allow hE1_min
    set s_ex1 : FullTurnSt U E S H T := { s_w with fAlive := s_w.fAlive \ E1 }
    have hwf_ex1 : WellFormedPos s_ex1 := wellFormedPos_sdiff_fAlive hwf_w E1
    have hcov_ex1 : PCBHandCovers s_ex1 b := by
      simpa [PCBHandCovers, s_ex1, hHa_w, hMa_w, hRp_w] using hcov
    -- 3. Subphase 4.3: Cat 3b Spawns (`realize_spawns`)
    obtain ⟨acts_sp, s_sp, b_sp, hex_sp, his_sp, hwf_sp, hbr_sp, hbrt_sp, hbp_sp, hcov_sp,
            hcS_sp, hcL_sp, hcF_sp, hcR_sp, hA_sp, hExK_sp, hSpK_sp, hAtk_sp, hSG_sp, hF_sp, hEP_sp, hT_sp, hB_sp⟩ :=
      realize_spawns I s_cs b part W s_ex1 hclean hcov_ex1 hwf_ex1
        (by simp [s_ex1, hA_w, E1])
        (fun w hw => hP_w w (hA_w ▸ (Finset.mem_sdiff.mp hw).1))
        hEx_w hAtk_w hTy_w hDu_w hSG_w hLG_w hFG_w hF_w hEP_w hT_w hB_w hRe_w
    -- Fresh-slot property for `acts_sp` (every spawned unit in `W.spawns` has `Sum.inr r.slot ∉ s_cs.fAlive`!):
    -- Note: `realize_spawns` only creates slots from `W.spawns`, so we'll export `pcbSpawnSlotFresh` from `realize_spawns`!
    -- 4. Subphase 4.4: Late Exiles (`realize_exiles`)
    let E2 : Finset (FUnit U S) := s_cs.fAlive.filter (fun w => W.op w = .exile ∧ W.exileEarly w = false)
    have hE2_sub_ex1 : E2 ⊆ s_ex1.fAlive := by
      intro w hw; have hw' := Finset.mem_filter.mp hw
      simp only [s_ex1, hA_w, Finset.mem_sdiff, E1, Finset.mem_filter]
      exact ⟨hw'.1, fun h => by rw [hw'.2.2] at h; cases h.2.2⟩
    have hE2_sub : E2 ⊆ s_sp.fAlive := Finset.Subset.trans hE2_sub_ex1 (hA_sp ▸ Finset.subset_union_left)
    have hE2_allow : E2.Nonempty → I.allowExile = true := by
      rintro ⟨w, hw⟩; have hw' := Finset.mem_filter.mp hw
      have hov := W.op_valid w hw'.1; rw [hw'.2.1] at hov; exact hov.1
    have hE2_min : ∀ w ∈ E2, fIsMinion I s_sp w = true := by
      intro w hw; have hw' := Finset.mem_filter.mp hw
      have hov := W.op_valid w hw'.1; rw [hw'.2.1] at hov
      simpa [fIsMinion, (hExK_sp w (hE2_sub_ex1 hw)).2.1] using hov.2
    obtain ⟨acts_ex2, hex_ex2, his_ex2, hmem_ex2⟩ := realize_exiles I E2 s_sp hE2_sub hE2_allow hE2_min
    set s_ex2 : FullTurnSt U E S H T := { s_sp with fAlive := s_sp.fAlive \ E2 }
    have hwf_ex2 : WellFormedPos s_ex2 := wellFormedPos_sdiff_fAlive hwf_sp E2
    have hA_ex2 : s_ex2.fAlive = (s_cs.fAlive.filter (fun w => W.op w ≠ .exile)) ∪
        W.spawns.image (fun r => Sum.inr r.slot) := by
      ext w
      simp only [s_ex2, hA_sp, s_ex1, hA_w, Finset.mem_sdiff, Finset.mem_union, Finset.mem_filter, E1, E2, Finset.mem_image]
      constructor
      · rintro ⟨⟨hw, hnot1⟩ | ⟨r, hr, rfl⟩, hnot2⟩
        · left; refine ⟨hw, fun heq => ?_⟩
          cases hbe : W.exileEarly w
          · exact hnot2 ⟨hw, heq, hbe⟩
          · exact hnot1 ⟨hw, heq, hbe⟩
        · right; exact ⟨r, hr, rfl⟩
      · rintro (⟨hw, hne⟩ | ⟨r, hr, rfl⟩)
        · exact ⟨Or.inl ⟨hw, fun h => hne h.2.1⟩, fun h => hne h.2.1⟩
        · exact ⟨Or.inr ⟨r, hr, rfl⟩, fun h => (W.spawns_valid r hr).1 h.1⟩
    -- 5. Subphase 4.5: Shifts (`realize_shifts`)
    obtain ⟨acts_sh, s_sh, b_sh, hex_sh, his_sh, hnd_sh, hmem_sh, hcR_sh, hcRt_sh, hbp_sh, hcov_sh,
            hwf_sh, hA_sh, hTy_sh, hDu_sh, hExP_sh, hSpP_sh, hF_sh, hEP_sh, hT_sh, hB_sh⟩ :=
      realize_shifts I s_cs b b_sp part W s_ex2 hbr_sp hbrt_sp hbp_sp
        (by simpa [PCBHandCovers, s_ex2] using hcov_sp) hwf_ex2 hA_ex2
        (fun w hw hne => by
          have hw1 : w ∈ s_ex1.fAlive := by simp [s_ex1, hA_w, E1, hw, hne]
          have hi := hExK_sp w hw1; exact ⟨hi.1, hi.2.1, hi.2.2.1⟩)
        (fun r hr => by have hi := hSpK_sp r hr; exact ⟨hi.1, hi.2.1, hi.2.2.1⟩)
        hAtk_sp hF_sp hEP_sp hT_sp hB_sp
    -- 6. Subphase 4.6: Portals (`realize_portals`)
    obtain ⟨acts_pt, s_fin, hex_pt, his_pt, hnd_pt, hmem_pt, hlen_pt, hwf_fin, hA_fin, hTy_fin, hExF_fin, hSpF_fin⟩ :=
      realize_portals I s_cs b b_sh part W s_sh hbp_sh hcov_sh hwf_sh (hA_sh ▸ hA_ex2)
        (fun w hw hne => by
          have hw1 : w ∈ s_ex1.fAlive := by simp [s_ex1, hA_w, E1, hw, hne]
          have hi := hExK_sp w hw1; rw [hTy_sh, hDu_sh]; exact ⟨hi.2.1, hi.2.2.1⟩)
        hExP_sh
        (fun r hr => ⟨hSpP_sh r hr, by rw [hTy_sh]; exact (hSpK_sp r hr).2.1⟩)
        hF_sh hEP_sh hT_sh hB_sh
    -- Show `friendlyHexType s_fin = W.finalMap` (which covers `part`)!
    have hfin_eq : friendlyHexType s_fin = W.finalMap := by
      funext h
      unfold friendlyHexType UnifiedGraphWitness.finalMap
      by_cases hE : ∃ w ∈ s_cs.fAlive, existingFinalHex W.walkHex W.op w = some h
      · obtain ⟨w, hw, hfh⟩ := hE
        have hne_ex : W.op w ≠ .exile := by intro he; simp [existingFinalHex, he] at hfh
        have hw_fin : w ∈ s_fin.fAlive := by
          rw [hA_fin, hA_sh, hA_ex2]; exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hw, hne_ex⟩)
        have hE_pf : ∃ w ∈ s_cs.fAlive, existingFinalHex W.walkHex W.op w = some h := ⟨w, hw, hfh⟩
        have hEx_fin : ∃ u ∈ s_fin.fAlive, s_fin.fPos u = h := ⟨w, hw_fin, hExF_fin w hw h hfh⟩
        simp only [hEx_fin, hE_pf, ↓reduceDIte, Option.some.injEq]
        have hsp1 := Classical.choose_spec hEx_fin
        have hsp2 := Classical.choose_spec hE_pf
        have huq1 : Classical.choose hEx_fin = w :=
          hwf_fin.1 _ hsp1.1 w hw_fin (hsp1.2.trans (hExF_fin w hw h hfh).symm)
        have huq2 : Classical.choose hE_pf = w :=
          W.final_disjoint _ hsp2.1 w hw h h hsp2.2 hfh rfl
        rw [huq1, huq2, hTy_fin, hTy_sh]
        exact (hExK_sp w (by simp [s_ex1, hA_w, E1, hw, hne_ex])).2.1
      · simp only [hE, ↓reduceDIte]
        by_cases hS : ∃ r ∈ W.spawns, r.finalHex = h
        · obtain ⟨r, hr, hfh⟩ := hS
          have hS_pf : ∃ r ∈ W.spawns, r.finalHex = h := ⟨r, hr, hfh⟩
          have hr_fin : Sum.inr r.slot ∈ s_fin.fAlive := by
            rw [hA_fin, hA_sh, hA_ex2]; exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ hr)
          have hEx_fin : ∃ u ∈ s_fin.fAlive, s_fin.fPos u = h := ⟨Sum.inr r.slot, hr_fin, (hSpF_fin r hr).trans hfh⟩
          simp only [hEx_fin, hS_pf, ↓reduceDIte, Option.some.injEq]
          have hsp1 := Classical.choose_spec hEx_fin
          have hsp2 := Classical.choose_spec hS_pf
          have huq1 : Classical.choose hEx_fin = Sum.inr r.slot :=
            hwf_fin.1 _ hsp1.1 (Sum.inr r.slot) hr_fin (hsp1.2.trans ((hSpF_fin r hr).trans hfh).symm)
          have huq2 : Classical.choose hS_pf = r :=
            W.spawns_finalHex_inj _ hsp2.1 r hr (hsp2.2.trans hfh.symm)
          rw [huq1, huq2, hTy_fin, hTy_sh]
          exact (hSpK_sp r hr).2.1
        · have hNo_fin : ¬ ∃ u ∈ s_fin.fAlive, s_fin.fPos u = h := by
            rintro ⟨u, huA, huP⟩
            rw [hA_fin, hA_sh, hA_ex2, Finset.mem_union] at huA
            rcases huA with h1 | h2
            · have h1' := Finset.mem_filter.mp h1
              have hsome : ∃ h', existingFinalHex W.walkHex W.op u = some h' := by
                cases hop : W.op u with
                | none => exact ⟨W.walkHex u, by simp [existingFinalHex, hop]⟩
                | repo h' => exact ⟨h', by simp [existingFinalHex, hop]⟩
                | retreat h' => exact ⟨h', by simp [existingFinalHex, hop]⟩
                | portal v => exact ⟨W.walkHex v, by simp [existingFinalHex, hop]⟩
                | exile => exact absurd hop h1'.2
              obtain ⟨h', hh'⟩ := hsome
              have hEq := (hExF_fin u h1'.1 h' hh').symm.trans huP
              exact hE ⟨u, h1'.1, hEq ▸ hh'⟩
            · rcases Finset.mem_image.mp h2 with ⟨r, hr, rfl⟩
              exact hS ⟨r, hr, (hSpF_fin r hr).symm.trans huP⟩
          simp only [hNo_fin, hS, ↓reduceDIte]
    refine ⟨friendlyHexType s_fin, ?_,
            acts_walk, acts_ex1, acts_sp, acts_ex2, acts_sh, acts_pt,
            s_w, s_ex1, s_sp, s_ex2, s_sh, s_fin,
            hex_w, hex_ex1, hex_sp, hex_ex2, hex_sh, hex_pt,
            his_w, his_ex1, his_sp, his_ex2, his_sh, his_pt,
            hnd_sh, hnd_pt, ?_, fun w hw => (hmem_pt w hw).1,
            fun a ha w hEq => (Finset.mem_filter.mp (hmem_ex2 a ha w hEq)).1,
            hcR_sh, hcRt_sh, hlen_pt, hcS_sp, hcL_sp, hcF_sp, hcR_sp, rfl⟩
    · intro p hp
      rw [hfin_eq]
      rcases W.covers_part p hp with ⟨w, hw, hty, hfin⟩ | ⟨r, hr, hhex, hty⟩
      · unfold UnifiedGraphWitness.finalMap
        have hE : ∃ w' ∈ s_cs.fAlive, existingFinalHex W.walkHex W.op w' = some p.1 := ⟨w, hw, hfin⟩
        simp only [hE, ↓reduceDIte, Option.some.injEq]
        have hspec := Classical.choose_spec hE
        have huniq : Classical.choose hE = w :=
          W.final_disjoint (Classical.choose hE) hspec.1 w hw p.1 p.1 hspec.2 hfin rfl
        rw [huniq, hty]
      · unfold UnifiedGraphWitness.finalMap
        have hnoE : ¬ ∃ w ∈ s_cs.fAlive, existingFinalHex W.walkHex W.op w = some p.1 := by
          rintro ⟨w, hw, hfin⟩
          exact W.spawn_disjoint_final r hr w hw p.1 hfin hhex
        have hS : ∃ r' ∈ W.spawns, r'.finalHex = p.1 := ⟨r, hr, hhex⟩
        simp only [hnoE, hS, ↓reduceDIte, Option.some.injEq]
        have hspec := Classical.choose_spec hS
        have huniq : Classical.choose hS = r :=
          W.spawns_finalHex_inj (Classical.choose hS) hspec.1 r hr (hspec.2.trans hhex.symm)
        rw [huniq, hty]
    · intro w hw_sh hw_pt
      have hpt := hmem_pt w hw_pt
      rcases hmem_sh w hw_sh with ⟨_, hsr⟩ | ⟨r, hr, rfl, _⟩
      · cases hop : W.op w with
        | portal _ => rw [hop] at hsr; simp [PostWalkOp.isRepo, PostWalkOp.isRetreat] at hsr
        | _ => rw [hop] at hpt; simp [PostWalkOp.isPortal] at hpt
      · exact (W.spawns_valid r hr).1 hpt.1

/-- Corollary (`post_combat_board_null_safe`): Under `CombatSplitInvariant`, the empty partial
placement `∅` is ALWAYS feasible and extendable to a complete `PostCombatBoard` via the null
completion (`walkHex = fPos`, `op = .none`, `spawns = ∅`). -/
theorem post_combat_board_null_safe {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s_cs : FullTurnSt U E S H T)
    (hwf : WellFormedPos s_cs) (b : Cat3Budget) :
    UnifiedGraphFeasible I s_cs b ∅ := by
  refine ⟨{
    walkHex := s_cs.fPos
    op := fun _ => .none
    exileEarly := fun _ => false
    spawns := ∅
    walk_valid := fun _ _ => Or.inl rfl
    walk_inj := hwf.1
    op_valid := fun _ _ => trivial
    spawns_valid := by simp
    spawns_slot_inj := by simp
    spawns_spawnHex_inj := by simp
    spawns_finalHex_inj := by simp
    shiftRank := fun _ => 0
    shift_acyclic_exist_exist := fun _ _ _ _ _ h => by simp at h
    shift_acyclic_exist_spawn := fun _ _ _ h => by simp at h
    shift_acyclic_spawn_exist := fun _ h => by simp at h
    shift_acyclic_spawn_spawn := fun _ h => by simp at h
    final_disjoint := fun w₁ hw₁ w₂ hw₂ h₁ h₂ h1 h2 hEq => by
      simp only [existingFinalHex, Option.some.injEq] at h1 h2
      exact hwf.1 w₁ hw₁ w₂ hw₂ (h1.trans (hEq.trans h2.symm))
    spawn_disjoint_final := by simp
    reinf_ok := by simp
    repo_budget := by simp [PostWalkOp.isRepo]
    retreat_budget := by simp [PostWalkOp.isRetreat]
    portal_budget := by simp [PostWalkOp.isPortal]
    spawnSpell_budget := by simp only [Finset.filter_empty, Finset.image_empty, Finset.card_empty, Nat.zero_le]
    lesser_budget := by simp only [Finset.filter_empty, Finset.card_empty, Nat.zero_le]
    far_budget := by simp only [Finset.filter_empty, Finset.card_empty, Nat.zero_le]
    raise_budget := by simp only [Finset.filter_empty, Finset.card_empty, Nat.zero_le]
    covers_part := by simp
  }⟩







end Minions.SpellPipelineComplete
