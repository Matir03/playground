import MinionsRealize.SpellPipelineCommuteExt

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

section Pass4Driver

attribute [local simp] noteAction_fLastTarget noteAction_fFlurryRem noteAction_fStarRem
  noteAction_eDmg noteAction_eCrit noteAction_eForceBack noteAction_eAbsorb noteAction_eUndying
  noteAction_eSoulCatcher noteAction_eTaunt noteAction_eDur noteAction_oppManaDrains
  noteAction_necroWin noteAction_souls

/-- **Causal Minimality of Stage 2 (`Stage2CausallyMinimal`)**:
Every non-Stage-2 action remaining in Stage 2 (`t_combat`) — across ALL 17 non-Stage-2 action
families (Clauses 1–10 and 12–18: spawn grants, exile, reposition/retreat, portal, spawnUnit,
raise_zombie, non-combat move, fresh OR relocated terrain/terraform, impending_doom, blockade,
shield/protection/persistent, non-combat moveCycle, non-lethal Cat 2a displacements, normalize,
wing_clip, and residual un-exiled soul_catcher) — MUST have an explicit operational causal blocker
(combat-relay exile/shift/portal Hook (a)/(a2), pre-exhaustion spawn Hook (c2), pre-move blockade
Hook (d), dynamic stumble promotion Hook (e), pre-move terrain/buff Hook (f)/(f2), repeat, or
split-movement continuation), AND trailing suffix maximality (Clause 11) forbids any
fate-preserving Stage 3/4/5 tail — mathematically forbidding degenerate Pass 4 collapse! -/
def Stage2CausallyMinimal {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    (s1 s2 s3 s4 : FullTurnSt U E S H T)
    (t_combat t_cspell t_pcb : List (FullAct U E S H T)) : Prop :=
  (∀ (pref suf : List (FullAct U E S H T)) (p : FullAct U E S H T) (s_p : FullTurnSt U E S H T),
    t_combat = pref ++ [p] ++ suf → FullExec I s1 pref s_p →
    let L4 := suf ++ t_cspell
    let L5 := L4 ++ t_pcb
    -- (1) Spawn grants cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w, (p = .castSpawnGrant w ∨ p = .castLesserSpawn w ∨ p = .castFarspawn w) →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ L4, a ≠ .castRepeat ∧ actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) ∧
         (p = .castSpawnGrant w → ∀ a ∈ L4, actAttacksW a w = false))) ∧
    -- (2) Exiles cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w, p = .exile w →
      ¬ (∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false)) ∧
    -- (3) Reposition / Retreat cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w h, (p = .castReposition w h ∨ p = .castRetreat w h) →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false)) ∧
    -- (4) Portal cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w₁ w₂, p = .castPortal w₁ w₂ →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w₁ = false ∧ actMentionsW a w₂ = false)) ∧
    -- (5) SpawnUnit cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ slot t h anc, p = .spawnUnit slot t h anc →
      ¬ ((∀ a ∈ L4, actMentionsW a (.inr slot) = false ∧
            actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
         (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false))) ∧
    -- (6) RaiseZombie cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ anc slot h, p = .castRaiseZombie anc slot h →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a (.inr slot) = false ∧
            actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
         (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false))) ∧
    -- (7) Non-combat Move cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w h steps, p = .move w h steps →
      ¬ (s_p.lastMover ≠ some w ∧
         (∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∧
         WalkPath I.adj (fStats I s_p w) I.water s3.terrains s3.blockades (enemyHexes s3) steps (s_p.fPos w) h ∧
         (∀ e, s3.eFate e = .keep → e ∈ s3.eSticky → I.adj (s_p.fPos w) (s3.ePos e) = false) ∧
         (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false))) ∧
    -- (8) Friendly-anchored Terrain / Terraform (fresh OR mid-game relocation) cannot sit in Stage 2 if deferrable to Stage 3
    (∀ τ anc h, (p = .castTerrain τ anc h ∨ p = .castTerraformFriendly τ anc h) →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ suf, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧ (∀ τ', actTouchesTerrain a τ' = false) ∧
            actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false) ∧
         (∀ h_τ, s_p.terrains τ = some h_τ →
           (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
           (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
             NormStepOk I τ h_τ s_a a)) ∧
         (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s2, actMovesW a u = false))) ∧
    -- (9) Enemy-anchored Terraform (fresh OR mid-game relocation) cannot sit in Stage 2 if deferrable to Stage 3
    (∀ τ e h, p = .castTerraformEnemy τ e h →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ suf, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧ (∀ τ', actTouchesTerrain a τ' = false) ∧
            actTouchesEnemy a e = false) ∧
         (∀ h_τ, s_p.terrains τ = some h_τ →
           (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
           (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
             NormStepOk I τ h_τ s_a a)))) ∧
    -- (10) Impending Doom cannot sit in Stage 2 if deferrable to Stage 3
    (∀ e, p = .castImpendingDoom e →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesEnemy a e = false)) ∧
    -- (12) Blockade cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ anc h, p = .castBlockade anc h →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ L4, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧
           actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false)) ∧
    -- (13) Shield / Protection / Persistent cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ w, (p = .castShield w ∨ p = .castProtection w ∨ p = .castPersistent w) →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w = false)) ∧
    -- (14) Non-combat MoveCycle cannot sit in Stage 2 if causally deferrable to Stage 4
    (∀ M dest, p = .moveCycle M dest →
      ¬ ((∀ w ∈ M, s_p.lastMover ≠ some w) ∧
         (∀ a ∈ L4, ∀ w ∈ M, actMentionsW a w = false) ∧
         (∀ w ∈ M, WalkPath I.adj (fStats I s_p w) I.water s3.terrains s3.blockades (enemyHexes s3) (s_p.fMoveRem w) (s_p.fPos w) (dest w)) ∧
         (∀ w ∈ M, ∀ e, s3.eFate e = .keep → e ∈ s3.eSticky → I.adj (s_p.fPos w) (s3.ePos e) = false) ∧
         (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false))) ∧
    -- (15) Non-lethal Cat 2a displacements cannot sit in Stage 2 if causally deferrable to Stage 3
    (∀ e h', (p = .castStumble e h' ∨ p = .castDoubleStumble e h' ∨ p = .castForceBack e h' ∨
              p = .castWildCardMove e h' ∨ (p = .castTrap e h' ∧ s_p.eDmg e + 1 < I.eHp e)) →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesEnemy a e = false ∧
            actTargetsHex a (s_p.ePos e) = false ∧ actTargetsHex a h' = false) ∧
         (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
            DispStepOk I (s_p.ePos e) (e ∈ s_p.eSticky) (e ∈ s_p.eTaunt) s_a a))) ∧
    -- (16) Normalize cannot sit in Stage 2 if causally deferrable to Stage 3
    (∀ τ, p = .castNormalize τ →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesTerrain a τ = false) ∧
         (∀ h_τ, s_p.terrains τ = some h_τ →
           (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
           (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
             NormStepOk I τ h_τ s_a a)))) ∧
    -- (17) WingClip cannot sit in Stage 2 if causally deferrable to Stage 5
    (∀ e, p = .castWingClip e →
      ¬ (s_p.repeatActive = false ∧
         (∀ a ∈ L5, a ≠ .castRepeat ∧ actTouchesEnemy a e = false) ∧
         ¬ hasTerrain s4.terrains (s4.ePos e))) ∧
    -- (18) Residual un-exiled SoulCatcher cannot sit in Stage 2 if causally deferrable to Stage 5
    (∀ w, p = .castSoulCatcher w →
      ¬ (s_p.repeatActive = false ∧
         ∀ a ∈ L5, a ≠ .castRepeat ∧ actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false))) ∧
  -- (11) Trailing suffix maximality: the last action of `t_combat` cannot be peeled to Stage 3, 4, or 5!
  (∀ (pref : List (FullAct U E S H T)) (p : FullAct U E S H T) (s_p : FullTurnSt U E S H T),
    t_combat = pref ++ [p] → FullExec I s1 pref s_p →
    ¬ (IsStage3CombatSpellAct p ∧ (apply I s_p p).eFate = s_p.eFate) ∧
    (t_cspell = [] → ¬ (IsStage4PCBAct p ∧ (apply I s_p p).eFate = s_p.eFate)) ∧
    (t_cspell = [] → t_pcb = [] → ¬ (IsStage5EndDurAct p ∧ (apply I s_p p).eFate = s_p.eFate ∧
      friendlyHexType (apply I s_p p) = friendlyHexType s_p)))

private theorem apply_no_terrain_preserves_terrains {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (a : FullAct U E S H T)
    (hnoT : ∀ τ', actTouchesTerrain a τ' = false) :
    (apply I s a).terrains = s.terrains := by
  have hkc : ∀ (y : FullTurnSt U E S H T) (e' : E), (applyKillCore I y e').terrains = y.terrains := by
    intro y e'; unfold applyKillCore; split_ifs <;> rfl
  have hke : ∀ (y : FullTurnSt U E S H T) (e' : E), (applyKillEnemy I y e').terrains = y.terrains := by
    intro y e'; unfold applyKillEnemy; split_ifs
    · rfl
    · dsimp only; split_ifs
      · exact hkc _ e'
      · rfl
    · exact hkc y e'
  have hdm : ∀ (y : FullTurnSt U E S H T) (e' : E) (d : ℕ), (applyDirectDmg I y e' d).terrains = y.terrains := by
    intro y e' d; unfold applyDirectDmg; dsimp only; split_ifs
    · exact hke _ e'
    · rfl
  have hun : ∀ (y : FullTurnSt U E S H T) (e' : E) (p' : ℕ), (applyUnsummonEnemy I y e' p').terrains = y.terrains := by
    intro y e' p'; unfold applyUnsummonEnemy; split_ifs
    · exact hdm y e' _
    · rfl
    · dsimp only; exact hke _ e'
    · rfl
  have hcs : ∀ (y : FullTurnSt U E S H T) (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool),
      (applyCombatStrike I y u e' d isSt).terrains = y.terrains := by
    intro y u e' d isSt; unfold applyCombatStrike; dsimp only
    by_cases hA : e' ∈ (noteAction y u).eAbsorb
    · simp only [hA, ↓reduceIte]; exact noteAction_terrains y u
    · simp only [hA, ↓reduceIte]; cases isSt
      · simp only [Bool.false_eq_true, ↓reduceIte]; rw [hdm]; exact noteAction_terrains y u
      · simp only [↓reduceIte]; rw [hun]; exact noteAction_terrains y u
  cases a with
  | move _ _ _ => simp only [apply, noteAction_terrains]
  | moveCycle _ _ | exile _ | discard _ => rfl
  | attack u e' _ => simp only [apply]; split_ifs <;> exact hcs _ u e' _ _
  | spawnUnit _ _ _ anc => simp only [apply, noteAction_terrains]
  | castFester e' | castDismember e' | castWildCardDmg e' =>
    simp only [apply]; rw [hdm, chargeSpell_eq_struct]
  | castUnsummon e' | castWildCardUnsummon e' =>
    simp only [apply]; rw [hun, chargeSpell_eq_struct]
  | castCleave u e' | castSunder u e' | castIntoTheVoid u e' | castUnholyMight u e' =>
    simp only [apply]; rw [hcs, chargeSpell_eq_struct]
  | castTrap e' _ =>
    simp only [apply]; split_ifs <;> (rw [hdm, chargeSpell_eq_struct])
  | castNormalize τ | castTerrain τ _ _ | castTerraformFriendly τ _ _ | castTerraformEnemy τ _ _ =>
    have := hnoT τ; simp [actTouchesTerrain] at this
  | castRaiseZombie anc _ _ =>
    simp only [apply, noteAction_terrains]; rw [chargeSpell_eq_struct]
  | _ => simp only [apply]; rw [chargeSpell_eq_struct]

private theorem fullExec_no_terrain_preserves_terrains {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s₁ s₂ : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hnoT : ∀ a ∈ L, ∀ τ', actTouchesTerrain a τ' = false)
    (hex : FullExec I s₁ L s₂) :
    s₂.terrains = s₁.terrains := by
  induction hex with
  | nil _ => rfl
  | @cons x _ a tl _ _ ih =>
    exact (ih (fun b hb => hnoT b (List.mem_cons_of_mem _ hb))).trans
      (apply_no_terrain_preserves_terrains I x a (hnoT a List.mem_cons_self))

private theorem fullExec_same_lastMover_fMoveRem_le {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {sd sa sd_end sa_end : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hal : sa.fAlive = sd.fAlive) (hlm : sa.lastMover = sd.lastMover)
    (hmr : ∀ u, sa.fMoveRem u ≤ sd.fMoveRem u)
    (hd : FullExec I sd L sd_end) (ha : FullExec I sa L sa_end) :
    sa_end.fAlive = sd_end.fAlive ∧ sa_end.lastMover = sd_end.lastMover ∧
    (∀ u, sa_end.fMoveRem u ≤ sd_end.fMoveRem u) := by
  have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T},
      ya.fAlive = yd.fAlive → ya.lastMover = yd.lastMover → (∀ v, ya.fMoveRem v ≤ yd.fMoveRem v) →
      (noteAction ya u).fAlive = (noteAction yd u).fAlive ∧
      (noteAction ya u).lastMover = (noteAction yd u).lastMover ∧
      (∀ v, (noteAction ya u).fMoveRem v ≤ (noteAction yd u).fMoveRem v) := by
    intro u yd ya hal0 hlm0 hmr0
    unfold noteAction; rw [hlm0, hal0]
    cases hlm_d : yd.lastMover with
    | none => exact ⟨hal0, hlm0, hmr0⟩
    | some prev =>
      dsimp only; split_ifs
      · refine ⟨rfl, rfl, fun v => ?_⟩
        by_cases hv : v = prev
        · subst hv; simp only [Function.update_self]; exact Nat.zero_le _
        · simp only [Function.update_of_ne hv]; exact hmr0 v
      · exact ⟨hal0, hlm0, hmr0⟩
  have hkc : ∀ (y : FullTurnSt U E S H T) (e' : E),
      (applyKillCore I y e').fAlive = y.fAlive ∧
      (applyKillCore I y e').lastMover = y.lastMover ∧
      (applyKillCore I y e').fMoveRem = y.fMoveRem := by
    intro y e'; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
  have hke : ∀ (y : FullTurnSt U E S H T) (e' : E),
      (applyKillEnemy I y e').fAlive = y.fAlive ∧
      (applyKillEnemy I y e').lastMover = y.lastMover ∧
      (applyKillEnemy I y e').fMoveRem = y.fMoveRem := by
    intro y e'; unfold applyKillEnemy; split_ifs
    · exact ⟨rfl, rfl, rfl⟩
    · dsimp only; split_ifs
      · exact hkc _ e'
      · exact ⟨rfl, rfl, rfl⟩
    · exact hkc y e'
  have hdm : ∀ (y : FullTurnSt U E S H T) (e' : E) (d : ℕ),
      (applyDirectDmg I y e' d).fAlive = y.fAlive ∧
      (applyDirectDmg I y e' d).lastMover = y.lastMover ∧
      (applyDirectDmg I y e' d).fMoveRem = y.fMoveRem := by
    intro y e' d; unfold applyDirectDmg; dsimp only; split_ifs
    · exact hke _ e'
    · exact ⟨rfl, rfl, rfl⟩
  have hun : ∀ (y : FullTurnSt U E S H T) (e' : E) (p' : ℕ),
      (applyUnsummonEnemy I y e' p').fAlive = y.fAlive ∧
      (applyUnsummonEnemy I y e' p').lastMover = y.lastMover ∧
      (applyUnsummonEnemy I y e' p').fMoveRem = y.fMoveRem := by
    intro y e' p'; unfold applyUnsummonEnemy; split_ifs
    · exact hdm y e' _
    · exact ⟨rfl, rfl, rfl⟩
    · dsimp only; exact hke _ e'
    · exact ⟨rfl, rfl, rfl⟩
  have hcs : ∀ (y : FullTurnSt U E S H T) (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool),
      (applyCombatStrike I y u e' d isSt).fAlive = (noteAction y u).fAlive ∧
      (applyCombatStrike I y u e' d isSt).lastMover = (noteAction y u).lastMover ∧
      (applyCombatStrike I y u e' d isSt).fMoveRem = (noteAction y u).fMoveRem := by
    intro y u e' d isSt; unfold applyCombatStrike; dsimp only
    by_cases hA : e' ∈ (noteAction y u).eAbsorb
    · simp only [hA, ↓reduceIte, and_self]
    · simp only [hA, ↓reduceIte]; cases isSt
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm _ e' _
      · simp only [↓reduceIte]; exact hun _ e' _
  have hstep : ∀ {yd ya : FullTurnSt U E S H T} (a : FullAct U E S H T),
      ya.fAlive = yd.fAlive → ya.lastMover = yd.lastMover → (∀ v, ya.fMoveRem v ≤ yd.fMoveRem v) →
      (apply I ya a).fAlive = (apply I yd a).fAlive ∧
      (apply I ya a).lastMover = (apply I yd a).lastMover ∧
      (∀ v, (apply I ya a).fMoveRem v ≤ (apply I yd a).fMoveRem v) := by
    intro yd ya a hal0 hlm0 hmr0
    cases a with
    | move u _ steps =>
      obtain ⟨h1, _, h3⟩ := hna u hal0 hlm0 hmr0
      refine ⟨h1, rfl, fun v => ?_⟩
      simp only [apply]
      by_cases hv : v = u
      · subst hv; simp only [Function.update_self]; exact Nat.sub_le_sub_right (h3 v) steps
      · simp only [Function.update_of_ne hv]; exact h3 v
    | moveCycle M _ =>
      refine ⟨hal0, rfl, fun v => ?_⟩
      simp only [apply, hlm0]; split_ifs <;> [exact le_refl _; exact le_refl _; exact hmr0 v]
    | exile u => exact ⟨by simp only [apply, hal0], hlm0, hmr0⟩
    | discard _ => exact ⟨hal0, hlm0, hmr0⟩
    | attack u e' fa =>
      have hatk : ∀ (y : FullTurnSt U E S H T),
          (apply I y (.attack u e' fa)).fAlive = (noteAction y u).fAlive ∧
          (apply I y (.attack u e' fa)).lastMover = (noteAction y u).lastMover ∧
          (apply I y (.attack u e' fa)).fMoveRem = (noteAction y u).fMoveRem := by
        intro y
        have h1 : ∀ f, (noteAction { y with fStarRem := f } u).fAlive = (noteAction y u).fAlive ∧
            (noteAction { y with fStarRem := f } u).lastMover = (noteAction y u).lastMover ∧
            (noteAction { y with fStarRem := f } u).fMoveRem = (noteAction y u).fMoveRem := by
          intro f; refine ⟨by simp [noteAction_fAlive], by simp [noteAction_lastMover_eq], ?_⟩
          unfold noteAction; dsimp only; cases y.lastMover with
          | none => rfl
          | some prev => dsimp only; split_ifs <;> rfl
        have h2 : ∀ f, (noteAction { y with fFlurryRem := f } u).fAlive = (noteAction y u).fAlive ∧
            (noteAction { y with fFlurryRem := f } u).lastMover = (noteAction y u).lastMover ∧
            (noteAction { y with fFlurryRem := f } u).fMoveRem = (noteAction y u).fMoveRem := by
          intro f; refine ⟨by simp [noteAction_fAlive], by simp [noteAction_lastMover_eq], ?_⟩
          unfold noteAction; dsimp only; cases y.lastMover with
          | none => rfl
          | some prev => dsimp only; split_ifs <;> rfl
        simp only [apply]; split_ifs
        · have r := hcs { y with fStarRem := Function.update y.fStarRem u (y.fStarRem u - 1) } u e' 1 true
          have k := h1 (Function.update y.fStarRem u (y.fStarRem u - 1))
          exact ⟨r.1.trans k.1, r.2.1.trans k.2.1, r.2.2.trans k.2.2⟩
        · have r := hcs { y with fFlurryRem := Function.update y.fFlurryRem u (y.fFlurryRem u - fa) } u e' fa false
          have k := h2 (Function.update y.fFlurryRem u (y.fFlurryRem u - fa))
          exact ⟨r.1.trans k.1, r.2.1.trans k.2.1, r.2.2.trans k.2.2⟩
        · exact hcs y u e' (fStats I y u).attack false
      have ha1 := hatk ya; have hd1 := hatk yd
      obtain ⟨h1, h2, h3⟩ := hna u hal0 hlm0 hmr0
      exact ⟨ha1.1.trans (h1.trans hd1.1.symm), ha1.2.1.trans (h2.trans hd1.2.1.symm),
             fun v => by rw [ha1.2.2, hd1.2.2]; exact h3 v⟩
    | spawnUnit slot _ _ anc =>
      obtain ⟨h1, h2, h3⟩ := hna anc hal0 hlm0 hmr0
      refine ⟨by simp only [apply, h1], h2, fun v => ?_⟩
      simp only [apply]; by_cases hv : v = .inr slot
      · subst hv; simp [Function.update_self]
      · simp [Function.update_of_ne hv, h3 v]
    | castRaiseZombie anc slot _ =>
      have h1_ch : (chargeSpell ya .raise_zombie 0).fAlive = (chargeSpell yd .raise_zombie 0).fAlive := by
        rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0
      have h2_ch : (chargeSpell ya .raise_zombie 0).lastMover = (chargeSpell yd .raise_zombie 0).lastMover := by
        rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0
      have h3_ch : ∀ v, (chargeSpell ya .raise_zombie 0).fMoveRem v ≤ (chargeSpell yd .raise_zombie 0).fMoveRem v := fun v => by
        rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v
      obtain ⟨h1, h2, h3⟩ := hna anc h1_ch h2_ch h3_ch
      refine ⟨by simp only [apply, h1], h2, fun v => ?_⟩
      simp only [apply]; by_cases hv : v = .inr slot
      · subst hv; simp [Function.update_self]
      · simp [Function.update_of_ne hv, h3 v]
    | castFester e' | castDismember e' | castWildCardDmg e' =>
      refine ⟨by simp only [apply, (hdm _ e' _).1]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0,
              by simp only [apply, (hdm _ e' _).2.1]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0,
              fun v => by simp only [apply, (hdm _ e' _).2.2]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v⟩
    | castUnsummon e' | castWildCardUnsummon e' =>
      refine ⟨by simp only [apply, (hun _ e' _).1]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0,
              by simp only [apply, (hun _ e' _).2.1]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0,
              fun v => by simp only [apply, (hun _ e' _).2.2]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v⟩
    | castCleave u e' | castSunder u e' | castIntoTheVoid u e' | castUnholyMight u e' =>
      have hna_ch : ∀ (sp : SpellId) (wc : ℕ),
          (noteAction (chargeSpell ya sp wc) u).fAlive = (noteAction (chargeSpell yd sp wc) u).fAlive ∧
          (noteAction (chargeSpell ya sp wc) u).lastMover = (noteAction (chargeSpell yd sp wc) u).lastMover ∧
          (∀ v, (noteAction (chargeSpell ya sp wc) u).fMoveRem v ≤ (noteAction (chargeSpell yd sp wc) u).fMoveRem v) := fun sp wc =>
        hna u (by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0)
              (by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0)
              (fun v => by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v)
      exact ⟨by simp only [apply, (hcs _ u e' _ _).1]; exact (hna_ch _ _).1,
             by simp only [apply, (hcs _ u e' _ _).2.1]; exact (hna_ch _ _).2.1,
             fun v => by simp only [apply, (hcs _ u e' _ _).2.2]; exact (hna_ch _ _).2.2 v⟩
    | castTrap e' h' =>
      have ha1 := hdm (chargeSpell ya .trap (I.typeStats (I.eType e')).ward) e' 1
      have hd1 := hdm (chargeSpell yd .trap (I.typeStats (I.eType e')).ward) e' 1
      have hfa : (apply I ya (.castTrap e' h')).fAlive = ya.fAlive ∧
          (apply I ya (.castTrap e' h')).lastMover = ya.lastMover ∧
          (apply I ya (.castTrap e' h')).fMoveRem = ya.fMoveRem := by
        simp only [apply]; split_ifs <;>
          exact ⟨by rw [ha1.1, chargeSpell_eq_struct],
                 by rw [ha1.2.1, chargeSpell_eq_struct],
                 by rw [ha1.2.2, chargeSpell_eq_struct]⟩
      have hfd : (apply I yd (.castTrap e' h')).fAlive = yd.fAlive ∧
          (apply I yd (.castTrap e' h')).lastMover = yd.lastMover ∧
          (apply I yd (.castTrap e' h')).fMoveRem = yd.fMoveRem := by
        simp only [apply]; split_ifs <;>
          exact ⟨by rw [hd1.1, chargeSpell_eq_struct],
                 by rw [hd1.2.1, chargeSpell_eq_struct],
                 by rw [hd1.2.2, chargeSpell_eq_struct]⟩
      exact ⟨by rw [hfa.1, hfd.1]; exact hal0, by rw [hfa.2.1, hfd.2.1]; exact hlm0,
             fun v => by rw [hfa.2.2, hfd.2.2]; exact hmr0 v⟩
    | castTerrain _ anc _ | castTerraformFriendly _ anc _ =>
      have hna_ch : ∀ (sp : SpellId) (wc : ℕ),
          (noteAction (chargeSpell ya sp wc) anc).fAlive = (noteAction (chargeSpell yd sp wc) anc).fAlive ∧
          (noteAction (chargeSpell ya sp wc) anc).lastMover = (noteAction (chargeSpell yd sp wc) anc).lastMover ∧
          (∀ v, (noteAction (chargeSpell ya sp wc) anc).fMoveRem v ≤ (noteAction (chargeSpell yd sp wc) anc).fMoveRem v) := fun sp wc =>
        hna anc (by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0)
                (by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0)
                (fun v => by rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v)
      exact ⟨by simp only [apply]; exact (hna_ch _ _).1,
             by simp only [apply]; exact (hna_ch _ _).2.1,
             fun v => by simp only [apply]; exact (hna_ch _ _).2.2 v⟩
    | _ =>
      exact ⟨by simp only [apply]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hal0,
             by simp only [apply]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hlm0,
             fun v => by simp only [apply]; rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hmr0 v⟩
  induction hd generalizing sa sa_end with
  | nil _ => cases ha; exact ⟨hal, hlm, hmr⟩
  | @cons _ _ a _ _ _ ih =>
    cases ha with
    | cons _ ha' =>
      obtain ⟨h1, h2, h3⟩ := hstep a hal hlm hmr
      exact ih h1 h2 h3 ha'

private def GhostNormRel {U E S H T : Type}
    (sd sa : FullTurnSt U E S H T) : Prop :=
  sd.repeatActive = false ∧
  sa = { sd with hand := .normalize ::ₘ sd.hand, mana := sd.mana - 1 }

private theorem strip_ghost_normalize {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {sd sa sa_end : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hGR : GhostNormRel sd sa)
    (hclean : CoreBlockClean L)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoT : ∀ a ∈ L, ∀ τ', actTouchesTerrain a τ' = false)
    (hex : FullExec I sa L sa_end) :
    ∃ sd_end, FullExec I sd L sd_end ∧ GhostNormRel sd_end sa_end := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      GhostNormRel xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      a ≠ .castRepeat → (∀ τ', actTouchesTerrain a τ' = false) → enabled I xa a →
      enabled I xd a ∧ GhostNormRel (apply I xd a) (apply I xa a) := by
    intro xd xa a ⟨hrd, hst⟩ hnd hnmw hnr hnt hen
    subst xa
    have hr0 : GhostNormRel xd { xd with hand := .normalize ::ₘ xd.hand, mana := xd.mana - 1 } := ⟨hrd, rfl⟩
    have hcan : ∀ sp' wc', sp' ≠ .normalize →
        canPaySpell { xd with hand := .normalize ::ₘ xd.hand, mana := xd.mana - 1 } sp' wc' →
        canPaySpell xd sp' wc' := by
      intro sp' wc' hne hcp
      unfold canPaySpell at hcp ⊢; dsimp only at hcp ⊢
      have hmem : sp' ∈ xd.hand := by
        rcases Multiset.mem_cons.mp hcp.1 with rfl | h2
        · exact absurd rfl hne
        · exact h2
      have hpos : 0 < xd.hand.card := Multiset.card_pos_iff_exists_mem.mpr ⟨sp', hmem⟩
      refine ⟨hmem, ?_⟩
      have h2 := hcp.2; rw [Multiset.card_cons] at h2; omega
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya → sp' ≠ .normalize →
        GhostNormRel (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hrd0, hst0⟩ hne
      subst ya
      have her : (.normalize ::ₘ yd.hand).erase sp' = .normalize ::ₘ (yd.hand.erase sp') :=
        Multiset.erase_cons_tail yd.hand hne.symm
      unfold chargeSpell; dsimp only
      simp only [hrd0, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      refine ⟨rfl, ?_⟩
      have hm : yd.mana - 1 + (if sp'.isCantrip = true then (1 : ℤ) else 0) -
          (if yd.infMana = true then 0 else ((sp'.manaCost + wc' : ℕ) : ℤ)) =
          yd.mana + (if sp'.isCantrip = true then (1 : ℤ) else 0) -
          (if yd.infMana = true then 0 else ((sp'.manaCost + wc' : ℕ) : ℤ)) - 1 := by omega
      rw [her, hm]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya →
        GhostNormRel (noteAction yd u) (noteAction ya u) := by
      intro u yd ya ⟨hrd0, hst0⟩; subst ya
      refine ⟨by rw [noteAction_repeatActive]; exact hrd0, ?_⟩
      unfold noteAction; dsimp only
      cases hlm : yd.lastMover with
      | none => simp only [hlm]
      | some prev => dsimp only; split_ifs <;> simp [hlm]
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya →
        GhostNormRel (applyKillCore I yd e') (applyKillCore I ya e') := by
      intro e' yd ya ⟨hrd0, hst0⟩; subst ya
      unfold applyKillCore; dsimp only; split_ifs <;> exact ⟨hrd0, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya →
        GhostNormRel (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
      intro e' yd ya ⟨hrd0, hst0⟩; subst ya
      unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨hrd0, rfl⟩
      · exact hkc e' ⟨hrd0, rfl⟩
      · exact ⟨hrd0, rfl⟩
      · exact hkc e' ⟨hrd0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya →
        GhostNormRel (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
      intro e' d yd ya ⟨hrd0, hst0⟩; subst ya
      unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' ⟨hrd0, rfl⟩
      · exact ⟨hrd0, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, GhostNormRel yd ya →
        GhostNormRel (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
      intro e' p' yd ya ⟨hrd0, hst0⟩; subst ya
      unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm e' _ ⟨hrd0, rfl⟩
      · exact ⟨hrd0, rfl⟩
      · exact hke e' ⟨hrd0, rfl⟩
      · exact ⟨hrd0, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        GhostNormRel yd ya →
        GhostNormRel (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
      intro u e' d isSt yd ya hr
      have hn := hna u hr
      obtain ⟨hn1, hn2⟩ := hn
      unfold applyCombatStrike; dsimp only
      rw [hn2]; dsimp only
      by_cases hA : e' ∈ (noteAction yd u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨hn1, rfl⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ ⟨hn1, rfl⟩
        · simp only [↓reduceIte]; exact hun e' _ ⟨hn1, rfl⟩
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castRepeat => exact False.elim (hnr rfl)
    | castNormalize τ | castTerrain τ _ _ | castTerraformFriendly τ _ _ | castTerraformEnemy τ _ _ =>
      have := hnt τ; simp [actTouchesTerrain] at this
    | move u _ _ =>
      have hn := hna u hr0
      exact ⟨hen, ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | moveCycle _ _ => exact ⟨hen, ⟨hrd, rfl⟩⟩
    | exile _ => exact ⟨hen, ⟨hrd, rfl⟩⟩
    | attack u e' _ =>
      refine ⟨hen, ?_⟩
      have hfs : fStats I { xd with hand := .normalize ::ₘ xd.hand, mana := xd.mana - 1 } u = fStats I xd u := rfl
      simp only [apply, hfs]; split_ifs
      · exact hcs u e' 1 true ⟨hrd, rfl⟩
      · exact hcs u e' _ false ⟨hrd, rfl⟩
      · exact hcs u e' (fStats I xd u).attack false hr0
    | spawnUnit _ _ _ anc =>
      have hn := hna anc hr0
      refine ⟨hen, ⟨hn.1, ?_⟩⟩
      simp only [apply]; rw [hn.2]; rfl
    | castRaiseZombie anc _ _ =>
      have hn := hna anc (hch .raise_zombie 0 hr0 (by decide))
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, hcan .raise_zombie 0 (by decide) hen.2.2.2.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castFester e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .fester _ (by decide) hen.2.2.2⟩,
             hdm e' 1 (hch .fester _ hr0 (by decide))⟩
    | castDismember e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .dismember _ (by decide) hen.2.2.2⟩,
             hdm e' 3 (hch .dismember _ hr0 (by decide))⟩
    | castUnsummon e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .unsummon _ (by decide) hen.2.2.2⟩,
             hun e' 1 (hch .unsummon _ hr0 (by decide))⟩
    | castWildCardDmg e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .wild_card _ (by decide) hen.2.2.2⟩,
             hdm e' 1 (hch .wild_card _ hr0 (by decide))⟩
    | castWildCardUnsummon e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .wild_card _ (by decide) hen.2.2.2⟩,
             hun e' 1 (hch .wild_card _ hr0 (by decide))⟩
    | castCleave u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, hcan .cleave _ (by decide) hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 false (hch .cleave _ hr0 (by decide))⟩
    | castSunder u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, hcan .sunder _ (by decide) hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 2 false (hch .sunder _ hr0 (by decide))⟩
    | castIntoTheVoid u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, hcan .into_the_void _ (by decide) hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .into_the_void _ hr0 (by decide))⟩
    | castUnholyMight u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, hcan .unholy_might _ (by decide) hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .unholy_might _ hr0 (by decide))⟩
    | castTrap e' _ =>
      have hc := hch .trap (I.typeStats (I.eType e')).ward hr0 (by decide)
      have hdmg : (chargeSpell { xd with hand := .normalize ::ₘ xd.hand, mana := xd.mana - 1 } .trap (I.typeStats (I.eType e')).ward).eDmg =
                  (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2]
      have r := hdm e' 1 hc
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hcan .trap _ (by decide) hen.2.2.2.2⟩, ?_⟩
      simp only [apply, hdmg]; split_ifs
      · exact ⟨r.1, by rw [r.2]⟩
      · exact r
    | castStumble e' _ =>
      have hc := hch .stumble (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hcan .stumble _ (by decide) hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castDoubleStumble e' _ =>
      have hc := hch .double_stumble (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hcan .double_stumble _ (by decide) hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castForceBack e' _ =>
      have hc := hch .force_back (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hcan .force_back _ (by decide) hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWildCardMove e' _ =>
      have hc := hch .wild_card (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hcan .wild_card _ (by decide) hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castImpendingDoom e' =>
      have hc := hch .impending_doom (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hcan .impending_doom _ (by decide) hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .critical_hit _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castReposition _ _ =>
      have hc := hch .reposition 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hcan .reposition 0 (by decide) hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castRetreat _ _ =>
      have hc := hch .retreat 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hcan .retreat 0 (by decide) hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPortal _ _ =>
      have hc := hch .portal 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hcan .portal 0 (by decide) hen.2.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSpawnGrant _ =>
      have hc := hch .spawn 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .spawn 0 (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castLesserSpawn _ =>
      have hc := hch .lesser_spawn 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hcan .lesser_spawn 0 (by decide) hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castFarspawn _ =>
      have hc := hch .farspawn 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .farspawn 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castShield _ =>
      have hc := hch .shield 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .shield 0 (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castProtection _ =>
      have hc := hch .protection 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .protection 0 (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPersistent _ =>
      have hc := hch .persistent 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .persistent 0 (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWeaken e' =>
      have hc := hch .weaken (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .weaken _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castNerf e' =>
      have hc := hch .nerf (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .nerf _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castRayOfEnfeeblement e' =>
      have hc := hch .ray_of_enfeeblement (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .ray_of_enfeeblement _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castFreezeRay e' =>
      have hc := hch .freeze_ray (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .freeze_ray _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castLumbering e' =>
      have hc := hch .lumbering (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .lumbering _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castShackle e' =>
      have hc := hch .shackle (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hcan .shackle _ (by decide) hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWingClip e' =>
      have hc := hch .wing_clip (I.typeStats (I.eType e')).ward hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hcan .wing_clip _ (by decide) hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castDrain =>
      have hc := hch .drain 0 hr0 (by decide)
      exact ⟨hcan .drain 0 (by decide) hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castTaunt _ =>
      have hc := hch .taunt 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .taunt 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSticky _ =>
      have hc := hch .sticky 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .sticky 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castAbsorb _ =>
      have hc := hch .absorb 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .absorb 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castUndying _ =>
      have hc := hch .undying 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .undying 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSoulCatcher _ =>
      have hc := hch .soul_catcher 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hcan .soul_catcher 0 (by decide) hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castBlockade _ _ =>
      have hc := hch .blockade 0 hr0 (by decide)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hcan .blockade 0 (by decide) hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
  induction hex generalizing sd with
  | nil _ => exact ⟨sd, FullExec.nil sd, hGR⟩
  | @cons _ _ a tl hen _ ih =>
    have hcl := hclean a List.mem_cons_self
    obtain ⟨hen_d, hGR'⟩ := hstep hGR hcl.1 hcl.2.1 (hnoRep a List.mem_cons_self) (hnoT a List.mem_cons_self) hen
    obtain ⟨sd_end, htl, hGR_end⟩ := ih hGR'
      (fun b hb => hclean b (List.mem_cons_of_mem _ hb))
      (fun b hb => hnoRep b (List.mem_cons_of_mem _ hb))
      (fun b hb => hnoT b (List.mem_cons_of_mem _ hb))
    exact ⟨sd_end, FullExec.cons hen_d htl, hGR_end⟩

/-- **Unified Terrain/Terraform Commutation (`commute_terrain_reloc_past_block`)**:
Handles BOTH fresh terrain placement (`s.terrains τ = none`, delegating directly to
`commute_terrain_past_block`) AND mid-game singleton terrain relocation (`s.terrains τ = some h_τ`,
composing `commute_terrain_past_block` + `commute_normalize_past_block` via a ghost `.normalize`
step and stripping it cleanly along `L`)! -/
theorem commute_terrain_reloc_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (τ : Terrain4) (h : H)
    {s s_mid : FullTurnSt U E S H T} {p : FullAct U E S H T} {L : List (FullAct U E S H T)}
    (hp : (∃ anc, (p = .castTerrain τ anc h ∨ p = .castTerraformFriendly τ anc h) ∧
            ∀ a ∈ L, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false) ∨
          (∃ e, p = .castTerraformEnemy τ e h ∧ ∀ a ∈ L, actTouchesEnemy a e = false))
    (hen_p : enabled I s p)
    (hex_L : FullExec I (apply I s p) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoH : ∀ a ∈ L, actTargetsHex a h = false)
    (hnoT : ∀ a ∈ L, ∀ τ', actTouchesTerrain a τ' = false)
    (hopt : ∀ h_τ, s.terrains τ = some h_τ →
      (∀ a ∈ L, actTargetsHex a h_τ = false) ∧
      (∀ (l₁ l₂ : List (FullAct U E S H T)) (a : FullAct U E S H T) (s_a : FullTurnSt U E S H T),
        L = l₁ ++ [a] ++ l₂ → FullExec I (apply I s p) l₁ s_a →
        NormStepOk I τ h_τ s_a a)) :
    ∃ s_mid', FullExec I s (L ++ [p]) s_mid' ∧
      SameExceptMoveRem (match p with | .castTerraformEnemy _ _ _ => ∅ | _ => activeLastMoverFinset s_mid) s_mid s_mid' := by
  cases hτ : s.terrains τ with
  | none =>
    exact commute_terrain_past_block I τ h hp hen_p hex_L hclean hrep0 hnoRep hτ hnoH hnoT
  | some h_τ =>
    have hch_terr : ∀ (x : FullTurnSt U E S H T) (f : Terrain4 → Option H) (sp : SpellId) (wc : ℕ),
        chargeSpell { x with terrains := f } sp wc = { chargeSpell x sp wc with terrains := f } := by
      intro x f sp wc; unfold chargeSpell; split_ifs <;> rfl
    have hna_terr : ∀ (x : FullTurnSt U E S H T) (f : Terrain4 → Option H) (u : FUnit U S),
        noteAction { x with terrains := f } u = { noteAction x u with terrains := f } := by
      intro x f u; unfold noteAction; dsimp only
      cases hlm : x.lastMover with
      | none => simp only [hlm]
      | some prev => dsimp only; split_ifs <;> simp [hlm]
    have happ_terr_none : ∀ (x : FullTurnSt U E S H T),
        apply I { x with terrains := Function.update x.terrains τ none } p = apply I x p := by
      intro x
      rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
      · simp only [apply]; rw [hch_terr, hna_terr]; dsimp only
        rw [Function.update_idem, noteAction_terrains, chargeSpell_eq_struct]
      · simp only [apply]; rw [hch_terr, hna_terr]; dsimp only
        rw [Function.update_idem, noteAction_terrains, chargeSpell_eq_struct]
      · simp only [apply]; rw [hch_terr]; dsimp only
        rw [Function.update_idem, chargeSpell_eq_struct]
    let s_ghost : FullTurnSt U E S H T := { s with hand := .normalize ::ₘ s.hand, mana := s.mana - 1 }
    let s_norm : FullTurnSt U E S H T := apply I s_ghost (.castNormalize τ)
    have hs_norm_eq : s_norm = { s with terrains := Function.update s.terrains τ none } := by
      simp only [s_norm, apply, chargeSpell, s_ghost, hrep0, SpellId.isCantrip, SpellId.manaCost,
        Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.cast_zero, ite_self,
        sub_zero, sub_add_cancel, Multiset.erase_cons_head]
    have hnoT_h0 : ¬ hasTerrain s.terrains h := by
      rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
      · exact hen_p.2.2.2.1.2.2.2
      · exact hen_p.2.2.2.1.2.2.2
      · exact hen_p.2.2.1.2.2.2
    have hen_ghost : enabled I s_ghost (.castNormalize τ) := by
      have hcp_p : ∃ sp wc, sp.isCantrip = false ∧ canPaySpell s sp wc := by
        rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
        · exact ⟨τ.spellId, 0, by cases τ <;> rfl, hen_p.2.2.2.2⟩
        · exact ⟨.terraform, 0, rfl, hen_p.2.2.2.2⟩
        · exact ⟨.terraform, (I.typeStats (I.eType e)).ward, rfl, hen_p.2.2.2⟩
      obtain ⟨sp, wc, hnc, hmem, hge⟩ := hcp_p
      have hpos : 0 < s.hand.card := Multiset.card_pos_iff_exists_mem.mpr ⟨sp, hmem⟩
      simp only [enabled, canPaySpell, s_ghost, SpellId.isCantrip, SpellId.manaCost, ↓reduceIte,
        Nat.add_zero, Nat.cast_zero, ite_self, sub_zero, sub_add_cancel]
      refine ⟨Multiset.mem_cons_self _ _, ?_⟩
      rw [Multiset.card_cons]
      simp only [hnc, Bool.false_eq_true, ↓reduceIte, add_zero] at hge
      split_ifs at hge <;> omega
    have hen_norm_p : enabled I s_norm p := by
      have hnoT_norm : ¬ hasTerrain s_norm.terrains h := by
        rintro ⟨τ', hτ'⟩; rw [hs_norm_eq] at hτ'; dsimp only at hτ'
        by_cases hEq : τ' = τ
        · subst hEq; simp [Function.update_self] at hτ'
        · rw [Function.update_of_ne hEq] at hτ'; exact hnoT_h0 ⟨τ', hτ'⟩
      rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
      · exact ⟨by rw [hs_norm_eq]; exact hen_p.1, by rw [hs_norm_eq]; exact hen_p.2.1,
               by rw [hs_norm_eq]; exact hen_p.2.2.1,
               ⟨by simp only [isOccupied]; rw [hs_norm_eq]; exact hen_p.2.2.2.1.1, hen_p.2.2.2.1.2.1,
                hen_p.2.2.2.1.2.2.1, hnoT_norm⟩,
               by simp only [canPaySpell]; rw [hs_norm_eq]; exact hen_p.2.2.2.2⟩
      · exact ⟨by rw [hs_norm_eq]; exact hen_p.1, by rw [hs_norm_eq]; exact hen_p.2.1,
               by rw [hs_norm_eq]; exact hen_p.2.2.1,
               ⟨by simp only [isOccupied]; rw [hs_norm_eq]; exact hen_p.2.2.2.1.1, hen_p.2.2.2.1.2.1,
                hen_p.2.2.2.1.2.2.1, hnoT_norm⟩,
               by simp only [canPaySpell]; rw [hs_norm_eq]; exact hen_p.2.2.2.2⟩
      · exact ⟨by rw [hs_norm_eq]; exact hen_p.1, by rw [hs_norm_eq]; exact hen_p.2.1,
               ⟨by simp only [isOccupied]; rw [hs_norm_eq]; exact hen_p.2.2.1.1, hen_p.2.2.1.2.1,
                hen_p.2.2.1.2.2.1, hnoT_norm⟩,
               by simp only [canPaySpell]; rw [hs_norm_eq]; exact hen_p.2.2.2⟩
    have happ_eq : apply I s_norm p = apply I s p := by rw [hs_norm_eq]; exact happ_terr_none s
    have hrep0_norm : s_norm.repeatActive = false := by rw [hs_norm_eq]; exact hrep0
    have hnone_norm : s_norm.terrains τ = none := by rw [hs_norm_eq]; simp [Function.update_self]
    obtain ⟨s_mid', hex_norm_app, hR_mid⟩ := commute_terrain_past_block I τ h hp hen_norm_p
      (happ_eq.symm ▸ hex_L) hclean hrep0_norm hnoRep hnone_norm hnoH hnoT
    obtain ⟨s_mid_norm, hex_norm_L, hex_mid_p⟩ := fullExec_split_append hex_norm_app
    cases hex_mid_p with
    | cons hen_mid_p hex_nil =>
      cases hex_nil
      have hopt_ghost : ∀ h_τ', s_ghost.terrains τ = some h_τ' →
          (∀ a ∈ L, actTargetsHex a h_τ' = false) ∧
          (∀ (l₁ l₂ : List (FullAct U E S H T)) (a : FullAct U E S H T) (s_a_norm : FullTurnSt U E S H T),
            L = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_ghost (.castNormalize τ)) l₁ s_a_norm →
            NormStepOk I τ h_τ' s_a_norm a) := by
        intro h_τ' hτ'
        have hEq_h : h_τ' = h_τ := Option.some.inj (hτ'.symm.trans hτ)
        subst h_τ'
        refine ⟨(hopt h_τ hτ).1, ?_⟩
        intro l₁ l₂ a s_a_norm hL_eq hl1_norm
        have hL_assoc : L = l₁ ++ ([a] ++ l₂) := by simpa [List.append_assoc] using hL_eq
        obtain ⟨s_a, hl1_a, _⟩ := fullExec_split_append (hL_assoc ▸ hex_L)
        have hok_a : NormStepOk I τ h_τ s_a a := (hopt h_τ hτ).2 l₁ l₂ a s_a hL_eq hl1_a
        have hmem_l1 : ∀ b ∈ l₁, b ∈ L := fun b hb => by rw [hL_assoc]; exact List.mem_append_left _ hb
        have hp_l1 : (∃ anc, (p = .castTerrain τ anc h ∨ p = .castTerraformFriendly τ anc h) ∧
              ∀ b ∈ l₁, actMovesW b anc = false ∧ actExhaustsOrExiles b anc = false) ∨
            (∃ e, p = .castTerraformEnemy τ e h ∧ ∀ b ∈ l₁, actTouchesEnemy b e = false) := by
          rcases hp with ⟨anc, h1, h2⟩ | ⟨e, h1, h2⟩
          · exact Or.inl ⟨anc, h1, fun b hb => h2 b (hmem_l1 b hb)⟩
          · exact Or.inr ⟨e, h1, fun b hb => h2 b (hmem_l1 b hb)⟩
        obtain ⟨s_a', hl1_app, hRa⟩ := commute_terrain_past_block I τ h hp_l1 hen_norm_p
          (happ_eq.symm ▸ hl1_a) (fun b hb => hclean b (hmem_l1 b hb)) hrep0_norm
          (fun b hb => hnoRep b (hmem_l1 b hb)) hnone_norm
          (fun b hb => hnoH b (hmem_l1 b hb)) (fun b hb => hnoT b (hmem_l1 b hb))
        obtain ⟨s_a_mid, hl1_mid, hstep_a_p⟩ := fullExec_split_append hl1_app
        have hmid_eq : s_a_mid = s_a_norm := fullExec_det hl1_mid hl1_norm
        subst hmid_eq
        cases hstep_a_p with
        | cons _ hnil_a =>
          cases hnil_a
          have hap_fields : (apply I s_a_mid p).fPos = s_a_mid.fPos ∧
              (apply I s_a_mid p).ePos = s_a_mid.ePos ∧
              (apply I s_a_mid p).fDur = s_a_mid.fDur ∧
              (apply I s_a_mid p).fType = s_a_mid.fType ∧
              (apply I s_a_mid p).fSpawnGrant = s_a_mid.fSpawnGrant ∧
              (apply I s_a_mid p).blockades = s_a_mid.blockades ∧
              (apply I s_a_mid p).eFate = s_a_mid.eFate ∧
              (apply I s_a_mid p).terrains = Function.update s_a_mid.terrains τ (some h) := by
            rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
            · exact ⟨by simp only [apply, noteAction_fPos]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_ePos]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fDur]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fType]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fSpawnGrant]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_blockades]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_eFate]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_terrains]; rw [chargeSpell_eq_struct]⟩
            · exact ⟨by simp only [apply, noteAction_fPos]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_ePos]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fDur]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fType]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_fSpawnGrant]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_blockades]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_eFate]; rw [chargeSpell_eq_struct],
                     by simp only [apply, noteAction_terrains]; rw [chargeSpell_eq_struct]⟩
            · exact ⟨by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct]⟩
          have hfPos : s_a_mid.fPos = s_a.fPos := hap_fields.1.symm.trans (by rw [hRa.1])
          have hePos : s_a_mid.ePos = s_a.ePos := hap_fields.2.1.symm.trans (by rw [hRa.1])
          have hfDur : s_a_mid.fDur = s_a.fDur := hap_fields.2.2.1.symm.trans (by rw [hRa.1])
          have hfType : s_a_mid.fType = s_a.fType := hap_fields.2.2.2.1.symm.trans (by rw [hRa.1])
          have hfSpGr : s_a_mid.fSpawnGrant = s_a.fSpawnGrant := hap_fields.2.2.2.2.1.symm.trans (by rw [hRa.1])
          have hblk : s_a_mid.blockades = s_a.blockades := hap_fields.2.2.2.2.2.1.symm.trans (by rw [hRa.1])
          have heFate : s_a_mid.eFate = s_a.eFate := hap_fields.2.2.2.2.2.2.1.symm.trans (by rw [hRa.1])
          have hterr_a : s_a.terrains = Function.update s_a_mid.terrains τ (some h) :=
            (by rw [hRa.1] : (apply I s_a_mid p).terrains = s_a.terrains).symm.trans hap_fields.2.2.2.2.2.2.2
          have hterr_upd : Function.update s_a.terrains τ (some h_τ) = Function.update s_a_mid.terrains τ (some h_τ) := by
            rw [hterr_a, Function.update_idem]
          have hfs_eq : ∀ u, fStats I s_a_mid u = fStats I s_a u := fun u => by
            unfold fStats; rw [hfType, hfDur, hfSpGr]
          have heh_eq : enemyHexes s_a_mid = enemyHexes s_a := by
            unfold enemyHexes livingEnemies; rw [heFate, hePos]
          have hinit_le : (apply I s_norm p).fAlive = s_norm.fAlive ∧
              (apply I s_norm p).lastMover = s_norm.lastMover ∧
              ∀ u, (apply I s_norm p).fMoveRem u ≤ s_norm.fMoveRem u := by
            rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
            · refine ⟨by simp only [apply, noteAction_fAlive]; rw [chargeSpell_eq_struct],
                      by simp only [apply, noteAction_lastMover_eq]; rw [chargeSpell_eq_struct], fun u => ?_⟩
              simp only [apply]; unfold noteAction; rw [chargeSpell_eq_struct]
              cases s_norm.lastMover with
              | none => exact le_refl _
              | some prev =>
                dsimp only; split_ifs
                · by_cases hu : u = prev
                  · subst hu; simp [Function.update_self]
                  · simp [Function.update_of_ne hu]
                · exact le_refl _
            · refine ⟨by simp only [apply, noteAction_fAlive]; rw [chargeSpell_eq_struct],
                      by simp only [apply, noteAction_lastMover_eq]; rw [chargeSpell_eq_struct], fun u => ?_⟩
              simp only [apply]; unfold noteAction; rw [chargeSpell_eq_struct]
              cases s_norm.lastMover with
              | none => exact le_refl _
              | some prev =>
                dsimp only; split_ifs
                · by_cases hu : u = prev
                  · subst hu; simp [Function.update_self]
                  · simp [Function.update_of_ne hu]
                · exact le_refl _
            · exact ⟨by simp only [apply]; rw [chargeSpell_eq_struct],
                     by simp only [apply]; rw [chargeSpell_eq_struct],
                     fun u => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
          have hfmr_le : ∀ u, s_a.fMoveRem u ≤ s_a_mid.fMoveRem u :=
            (fullExec_same_lastMover_fMoveRem_le I hinit_le.1 hinit_le.2.1 hinit_le.2.2
              hl1_mid (happ_eq.symm ▸ hl1_a)).2.2
          cases a with
          | move w dst steps =>
            simp only [NormStepOk] at hok_a ⊢
            rw [hfs_eq w, ← hterr_upd, hblk, heh_eq, hfPos]; exact hok_a
          | moveCycle M dest =>
            intro w hw; simp only [NormStepOk] at hok_a
            rw [hfs_eq w, ← hterr_upd, hblk, heh_eq, hfPos]
            exact walkPath_mono_steps (hfmr_le w) (hok_a w hw)
          | castPortal w₁ w₂ =>
            simp only [NormStepOk] at hok_a ⊢; rw [hfPos]; exact hok_a
          | castWingClip e' =>
            simp only [NormStepOk] at hok_a ⊢; rw [hePos]; exact hok_a
          | _ => trivial
      have hex_ghost_app : FullExec I s_ghost (L ++ [.castNormalize τ]) s_mid_norm :=
        commute_normalize_past_block I τ hen_ghost hex_norm_L hclean hrep0 hnoRep
          (fun a ha => hnoT a ha τ) hopt_ghost
      obtain ⟨s_mid_ghost, hex_ghost_L, hex_mid_norm⟩ := fullExec_split_append hex_ghost_app
      cases hex_mid_norm with
      | cons _ hex_nil_n =>
        cases hex_nil_n
        obtain ⟨s_mid_real, hex_real_L, hGR_mid⟩ :=
          strip_ghost_normalize I ⟨hrep0, rfl⟩ hclean hnoRep hnoT hex_ghost_L
        have hs_mid_norm_eq : apply I s_mid_ghost (.castNormalize τ) =
            { s_mid_real with terrains := Function.update s_mid_real.terrains τ none } := by
          rw [hGR_mid.2]
          simp only [apply, chargeSpell, hGR_mid.1, SpellId.isCantrip, SpellId.manaCost,
            Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.cast_zero, ite_self,
            sub_zero, sub_add_cancel, Multiset.erase_cons_head]
        have hterr_mid_real : s_mid_real.terrains = s.terrains :=
          fullExec_no_terrain_preserves_terrains I hnoT hex_real_L
        have hnoT_mid_real : ¬ hasTerrain s_mid_real.terrains h := by rw [hterr_mid_real]; exact hnoT_h0
        have hen_mid_real_p : enabled I s_mid_real p := by
          rw [hs_mid_norm_eq] at hen_mid_p
          rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩
          · exact ⟨hen_mid_p.1, hen_mid_p.2.1, hen_mid_p.2.2.1,
                   ⟨hen_mid_p.2.2.2.1.1, hen_mid_p.2.2.2.1.2.1, hen_mid_p.2.2.2.1.2.2.1, hnoT_mid_real⟩,
                   hen_mid_p.2.2.2.2⟩
          · exact ⟨hen_mid_p.1, hen_mid_p.2.1, hen_mid_p.2.2.1,
                   ⟨hen_mid_p.2.2.2.1.1, hen_mid_p.2.2.2.1.2.1, hen_mid_p.2.2.2.1.2.2.1, hnoT_mid_real⟩,
                   hen_mid_p.2.2.2.2⟩
          · exact ⟨hen_mid_p.1, hen_mid_p.2.1,
                   ⟨hen_mid_p.2.2.1.1, hen_mid_p.2.2.1.2.1, hen_mid_p.2.2.1.2.2.1, hnoT_mid_real⟩,
                   hen_mid_p.2.2.2⟩
        have happ_mid_eq : apply I s_mid_real p = apply I (apply I s_mid_ghost (.castNormalize τ)) p := by
          rw [hs_mid_norm_eq, happ_terr_none]
        exact ⟨apply I (apply I s_mid_ghost (.castNormalize τ)) p,
               fullExec_append hex_real_L (happ_mid_eq ▸ FullExec.cons hen_mid_real_p (FullExec.nil _)),
               hR_mid⟩

/-- **Pass 4 Operational Commutation Engine (`commute_core_to_stages234`)**:
By strong induction on `t_combat.length`, iteratively commutes EVERY causally-deferrable Stage-4
action (`castSpawnGrant`/`castLesserSpawn`/`castFarspawn`/`exile`/`castReposition`/`castRetreat`/
`castPortal`/`spawnUnit`/`castRaiseZombie`/non-combat `move`/`moveCycle`/`castBlockade`/`castShield`/
`castProtection`/`castPersistent`) out of Stage 2 into Stage 4 (`t_pcb`), EVERY causally-deferrable
Stage-3 `CombatSpell` (`castTerrain`/`castTerraform*`/`castImpendingDoom`/non-lethal Cat 2a
displacements/`castNormalize`) out of Stage 2 into Stage 3 (`t_cspell`), and EVERY causally-deferrable
Stage-5 action (`castWingClip`/residual `castSoulCatcher`) out of Stage 2 into Stage 5 (`t_end_b`),
plus maximal trailing peeling — terminating in a genuine 4-segment execution
`s1 --[t_combat]--> s2 --[t_cspell]--> s3 --[t_pcb]--> s4 --[t_end_b]--> s_core'`
satisfying **`Stage2CausallyMinimal`** (all Clauses 1–18!) and `SameExceptMoveRem Finset.univ s_core s_core'`! -/
theorem commute_core_to_stages234 {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s1 s_core : FullTurnSt U E S H T} {core : List (FullAct U E S H T)}
    (hclean : CoreBlockClean core)
    (hnost1 : ∀ u, (s1.fDur u).sticky = false)
    (hex_core : FullExec I s1 core s_core) :
    ∃ (t_combat t_cspell t_pcb t_end_b : List (FullAct U E S H T))
      (s2 s3 s4 s_core' : FullTurnSt U E S H T),
      FullExec I s1 t_combat s2 ∧
      FullExec I s2 t_cspell s3 ∧
      FullExec I s3 t_pcb s4 ∧
      FullExec I s4 t_end_b s_core' ∧
      (∀ a ∈ t_combat, a ∈ core) ∧
      (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) ∧
      (∀ a ∈ t_pcb, IsStage4PCBAct a) ∧
      (∀ a ∈ t_end_b, IsStage5EndDurAct a) ∧
      s2.eFate = s3.eFate ∧ s3.eFate = s4.eFate ∧ s4.eFate = s_core'.eFate ∧
      friendlyHexType s4 = friendlyHexType s_core' ∧
      SameExceptMoveRem Finset.univ s_core s_core' ∧
      Stage2CausallyMinimal I s1 s2 s3 s4 t_combat t_cspell t_pcb := by
  classical
  have hcspell_clean : ∀ {a : FullAct U E S H T}, IsStage3CombatSpellAct a →
      (∀ sp', a ≠ .discard sp') ∧ a ≠ .castManaWell ∧ (∀ w, a ≠ .castSticky w) := by
    intro a ha; cases a <;> simp [IsStage3CombatSpellAct, IsCombatSpellAct] at ha ⊢
  have hpcb_clean : ∀ {a : FullAct U E S H T}, IsStage4PCBAct a →
      (∀ sp', a ≠ .discard sp') ∧ a ≠ .castManaWell ∧ (∀ w, a ≠ .castSticky w) := by
    intro a ha; cases a <;> simp [IsStage4PCBAct] at ha ⊢
  have hcspell_noM : ∀ {a : FullAct U E S H T}, IsStage3CombatSpellAct a →
      ∀ u, actMovesW a u = false := by
    intro a ha u; cases a <;> simp [IsStage3CombatSpellAct, IsCombatSpellAct, actMovesW] at ha ⊢
  have hend_noM : ∀ {a : FullAct U E S H T}, IsStage5EndDurAct a →
      ∀ u, actMovesW a u = false := by
    intro a ha u; cases a <;> simp [IsStage5EndDurAct, actMovesW] at ha ⊢
  suffices hmain : ∀ (n : ℕ) (t_combat t_cspell t_pcb t_end_b : List (FullAct U E S H T))
      (s2 s3 s4 s_core' : FullTurnSt U E S H T),
      t_combat.length = n →
      FullExec I s1 t_combat s2 →
      FullExec I s2 t_cspell s3 →
      FullExec I s3 t_pcb s4 →
      FullExec I s4 t_end_b s_core' →
      (∀ a ∈ t_combat, a ∈ core) →
      (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) →
      (∀ a ∈ t_pcb, IsStage4PCBAct a) →
      (∀ a ∈ t_end_b, IsStage5EndDurAct a) →
      s2.eFate = s3.eFate → s3.eFate = s4.eFate → s4.eFate = s_core'.eFate →
      friendlyHexType s4 = friendlyHexType s_core' →
      SameExceptMoveRem Finset.univ s_core s_core' →
      ∃ (t_combat' t_cspell' t_pcb' t_end_b' : List (FullAct U E S H T))
        (s2' s3' s4' s_core'' : FullTurnSt U E S H T),
        FullExec I s1 t_combat' s2' ∧
        FullExec I s2' t_cspell' s3' ∧
        FullExec I s3' t_pcb' s4' ∧
        FullExec I s4' t_end_b' s_core'' ∧
        (∀ a ∈ t_combat', a ∈ core) ∧
        (∀ a ∈ t_cspell', IsStage3CombatSpellAct a) ∧
        (∀ a ∈ t_pcb', IsStage4PCBAct a) ∧
        (∀ a ∈ t_end_b', IsStage5EndDurAct a) ∧
        s2'.eFate = s3'.eFate ∧ s3'.eFate = s4'.eFate ∧ s4'.eFate = s_core''.eFate ∧
        friendlyHexType s4' = friendlyHexType s_core'' ∧
        SameExceptMoveRem Finset.univ s_core s_core'' ∧
        Stage2CausallyMinimal I s1 s2' s3' s4' t_combat' t_cspell' t_pcb' by
    exact hmain core.length core [] [] [] s_core s_core s_core s_core rfl hex_core (.nil _) (.nil _) (.nil _)
      (fun _ h => h) (by simp) (by simp) (by simp) rfl rfl rfl rfl (sameExceptMoveRem_refl Finset.univ s_core)
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro t_combat t_cspell t_pcb t_end_b s2 s3 s4 s_core' hlen
      h_c h_cs h_p h_e hsub hcs_act hp_act he_act hef23 hef34 hef4e hft4e hrem
    by_cases hmin : Stage2CausallyMinimal I s1 s2 s3 s4 t_combat t_cspell t_pcb
    · exact ⟨t_combat, t_cspell, t_pcb, t_end_b, s2, s3, s4, s_core',
             h_c, h_cs, h_p, h_e, hsub, hcs_act, hp_act, he_act, hef23, hef34, hef4e, hft4e, hrem, hmin⟩
    · unfold Stage2CausallyMinimal at hmin
      have hStage4_step : ∀ (pref suf : List (FullAct U E S H T)) (p : FullAct U E S H T)
          (s_p : FullTurnSt U E S H T) (B : Finset (FUnit U S)) (s3' : FullTurnSt U E S H T),
          t_combat = pref ++ [p] ++ suf →
          FullExec I s1 pref s_p →
          IsStage4PCBAct p →
          FullExec I s_p ((suf ++ t_cspell) ++ [p]) s3' →
          SameExceptMoveRem B s3 s3' →
          (∀ a ∈ t_pcb, ∀ u ∈ B, actMovesW a u = false) →
          (∀ s2_new, FullExec I s_p suf s2_new → s2_new.eFate = s2.eFate) →
          (∀ sd_end, FullExec I s_p (suf ++ t_cspell) sd_end → sd_end.eFate = s3.eFate) →
          ∃ (t_combat' t_cspell' t_pcb' t_end_b' : List (FullAct U E S H T))
            (s2' s3'' s4' s_core'' : FullTurnSt U E S H T),
            FullExec I s1 t_combat' s2' ∧ FullExec I s2' t_cspell' s3'' ∧
            FullExec I s3'' t_pcb' s4' ∧ FullExec I s4' t_end_b' s_core'' ∧
            (∀ a ∈ t_combat', a ∈ core) ∧ (∀ a ∈ t_cspell', IsStage3CombatSpellAct a) ∧
            (∀ a ∈ t_pcb', IsStage4PCBAct a) ∧ (∀ a ∈ t_end_b', IsStage5EndDurAct a) ∧
            s2'.eFate = s3''.eFate ∧ s3''.eFate = s4'.eFate ∧ s4'.eFate = s_core''.eFate ∧
            friendlyHexType s4' = friendlyHexType s_core'' ∧
            SameExceptMoveRem Finset.univ s_core s_core'' ∧
            Stage2CausallyMinimal I s1 s2' s3'' s4' t_combat' t_cspell' t_pcb' := by
        intro pref suf p s_p B s3' hEq hpref hp4 hex_comm hR3 hnoM_pcb hef_s2 hef_sd
        obtain ⟨sd_end, hex_L4, hex_p1⟩ := fullExec_split_append hex_comm
        obtain ⟨s2_new, hex_suf_new, hex_cs_new⟩ := fullExec_split_append hex_L4
        obtain ⟨s4', hex_pcb', hR4⟩ := fullExec_lift_sameExceptMoveRem I B hR3 hnoM_pcb h_p
        obtain ⟨s_core'', hex_end', hRe⟩ :=
          fullExec_lift_sameExceptMoveRem I B hR4 (fun a ha u _ => hend_noM (he_act a ha) u) h_e
        have hlen' : (pref ++ suf).length < n := by rw [← hlen, hEq]; simp
        have hsub' : ∀ a ∈ pref ++ suf, a ∈ core := by
          intro a ha; apply hsub; rw [hEq]
          rcases List.mem_append.mp ha with h1 | h2
          · exact List.mem_append_left _ (List.mem_append_left _ h1)
          · exact List.mem_append_right _ h2
        have hpcb_act' : ∀ a ∈ p :: t_pcb, IsStage4PCBAct a := by
          intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; exact hp4; exact hp_act a ha'
        have hex_p_pcb : FullExec I sd_end (p :: t_pcb) s4' := by
          cases hex_p1 with | cons hen_p1 hnil => cases hnil; exact .cons hen_p1 hex_pcb'
        have hef_new23 : s2_new.eFate = sd_end.eFate :=
          (hef_s2 s2_new hex_suf_new).trans (hef23.trans (hef_sd sd_end hex_L4).symm)
        have hef_new34 : sd_end.eFate = s4'.eFate :=
          (hef_sd sd_end hex_L4).trans (hef34.trans (sameExceptMoveRem_eFate_fht hR4).1.symm)
        have hef_new4e : s4'.eFate = s_core''.eFate :=
          (sameExceptMoveRem_eFate_fht hR4).1.trans (hef4e.trans (sameExceptMoveRem_eFate_fht hRe).1.symm)
        have hft_new4e : friendlyHexType s4' = friendlyHexType s_core'' :=
          (sameExceptMoveRem_eFate_fht hR4).2.trans (hft4e.trans (sameExceptMoveRem_eFate_fht hRe).2.symm)
        exact ih (pref ++ suf).length hlen' (pref ++ suf) t_cspell (p :: t_pcb) t_end_b
          s2_new sd_end s4' s_core'' rfl (fullExec_append hpref hex_suf_new) hex_cs_new hex_p_pcb hex_end'
          hsub' hcs_act hpcb_act' he_act hef_new23 hef_new34 hef_new4e hft_new4e
          (sameExceptMoveRem_univ_trans hrem (sameExceptMoveRem_to_univ hRe))
      have hStage3_step : ∀ (pref suf : List (FullAct U E S H T)) (p : FullAct U E S H T)
          (s_p : FullTurnSt U E S H T) (B : Finset (FUnit U S)) (s2' : FullTurnSt U E S H T),
          t_combat = pref ++ [p] ++ suf →
          FullExec I s1 pref s_p →
          IsStage3CombatSpellAct p →
          FullExec I s_p (suf ++ [p]) s2' →
          SameExceptMoveRem B s2 s2' →
          (∀ a ∈ t_pcb, ∀ u ∈ B, actMovesW a u = false) →
          (∀ s2_new, FullExec I s_p suf s2_new → s2_new.eFate = (apply I s2_new p).eFate) →
          ∃ (t_combat' t_cspell' t_pcb' t_end_b' : List (FullAct U E S H T))
            (s2_n s3' s4' s_core'' : FullTurnSt U E S H T),
            FullExec I s1 t_combat' s2_n ∧ FullExec I s2_n t_cspell' s3' ∧
            FullExec I s3' t_pcb' s4' ∧ FullExec I s4' t_end_b' s_core'' ∧
            (∀ a ∈ t_combat', a ∈ core) ∧ (∀ a ∈ t_cspell', IsStage3CombatSpellAct a) ∧
            (∀ a ∈ t_pcb', IsStage4PCBAct a) ∧ (∀ a ∈ t_end_b', IsStage5EndDurAct a) ∧
            s2_n.eFate = s3'.eFate ∧ s3'.eFate = s4'.eFate ∧ s4'.eFate = s_core''.eFate ∧
            friendlyHexType s4' = friendlyHexType s_core'' ∧
            SameExceptMoveRem Finset.univ s_core s_core'' ∧
            Stage2CausallyMinimal I s1 s2_n s3' s4' t_combat' t_cspell' t_pcb' := by
        intro pref suf p s_p B s2' hEq hpref hp3 hex_comm hR2 hnoM_pcb hef_p
        obtain ⟨s2_new, hex_suf_new, hex_p1⟩ := fullExec_split_append hex_comm
        obtain ⟨s3', hex_cs', hR3⟩ :=
          fullExec_lift_sameExceptMoveRem I B hR2 (fun a ha u _ => hcspell_noM (hcs_act a ha) u) h_cs
        obtain ⟨s4', hex_pcb', hR4⟩ := fullExec_lift_sameExceptMoveRem I B hR3 hnoM_pcb h_p
        obtain ⟨s_core'', hex_end', hRe⟩ :=
          fullExec_lift_sameExceptMoveRem I B hR4 (fun a ha u _ => hend_noM (he_act a ha) u) h_e
        have hlen' : (pref ++ suf).length < n := by rw [← hlen, hEq]; simp
        have hsub' : ∀ a ∈ pref ++ suf, a ∈ core := by
          intro a ha; apply hsub; rw [hEq]
          rcases List.mem_append.mp ha with h1 | h2
          · exact List.mem_append_left _ (List.mem_append_left _ h1)
          · exact List.mem_append_right _ h2
        have hcs_act' : ∀ a ∈ p :: t_cspell, IsStage3CombatSpellAct a := by
          intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; exact hp3; exact hcs_act a ha'
        have hex_p_cs : FullExec I s2_new (p :: t_cspell) s3' := by
          cases hex_p1 with | cons hen_p1 hnil => cases hnil; exact .cons hen_p1 hex_cs'
        have hs2'_eq : apply I s2_new p = s2' := by cases hex_p1 with | cons _ hnil => cases hnil; rfl
        have hef_new23 : s2_new.eFate = s3'.eFate :=
          (hef_p s2_new hex_suf_new).trans (hs2'_eq ▸ (sameExceptMoveRem_eFate_fht hR2).1.trans (hef23.trans (sameExceptMoveRem_eFate_fht hR3).1.symm))
        have hef_new34 : s3'.eFate = s4'.eFate :=
          (sameExceptMoveRem_eFate_fht hR3).1.trans (hef34.trans (sameExceptMoveRem_eFate_fht hR4).1.symm)
        have hef_new4e : s4'.eFate = s_core''.eFate :=
          (sameExceptMoveRem_eFate_fht hR4).1.trans (hef4e.trans (sameExceptMoveRem_eFate_fht hRe).1.symm)
        have hft_new4e : friendlyHexType s4' = friendlyHexType s_core'' :=
          (sameExceptMoveRem_eFate_fht hR4).2.trans (hft4e.trans (sameExceptMoveRem_eFate_fht hRe).2.symm)
        exact ih (pref ++ suf).length hlen' (pref ++ suf) (p :: t_cspell) t_pcb t_end_b
          s2_new s3' s4' s_core'' rfl (fullExec_append hpref hex_suf_new) hex_p_cs hex_pcb' hex_end'
          hsub' hcs_act' hp_act he_act hef_new23 hef_new34 hef_new4e hft_new4e
          (sameExceptMoveRem_univ_trans hrem (sameExceptMoveRem_to_univ hRe))
      have hStage5_step : ∀ (pref suf : List (FullAct U E S H T)) (p : FullAct U E S H T)
          (s_p : FullTurnSt U E S H T),
          t_combat = pref ++ [p] ++ suf →
          FullExec I s1 pref s_p →
          IsStage5EndDurAct p →
          FullExec I s_p (((suf ++ t_cspell) ++ t_pcb) ++ [p]) s4 →
          (∀ s2_new, FullExec I s_p suf s2_new → s2_new.eFate = s2.eFate) →
          (∀ s3_new, FullExec I s_p (suf ++ t_cspell) s3_new → s3_new.eFate = s3.eFate) →
          (∀ s4_new, FullExec I s_p ((suf ++ t_cspell) ++ t_pcb) s4_new →
            s4_new.eFate = s4.eFate ∧ friendlyHexType s4_new = friendlyHexType s4) →
          ∃ (t_combat' t_cspell' t_pcb' t_end_b' : List (FullAct U E S H T))
            (s2' s3' s4' s_core'' : FullTurnSt U E S H T),
            FullExec I s1 t_combat' s2' ∧ FullExec I s2' t_cspell' s3' ∧
            FullExec I s3' t_pcb' s4' ∧ FullExec I s4' t_end_b' s_core'' ∧
            (∀ a ∈ t_combat', a ∈ core) ∧ (∀ a ∈ t_cspell', IsStage3CombatSpellAct a) ∧
            (∀ a ∈ t_pcb', IsStage4PCBAct a) ∧ (∀ a ∈ t_end_b', IsStage5EndDurAct a) ∧
            s2'.eFate = s3'.eFate ∧ s3'.eFate = s4'.eFate ∧ s4'.eFate = s_core''.eFate ∧
            friendlyHexType s4' = friendlyHexType s_core'' ∧
            SameExceptMoveRem Finset.univ s_core s_core'' ∧
            Stage2CausallyMinimal I s1 s2' s3' s4' t_combat' t_cspell' t_pcb' := by
        intro pref suf p s_p hEq hpref hp5 hex_comm hef_s2 hef_s3 hobs_s4
        obtain ⟨s4_new, hex_L5, hex_p1⟩ := fullExec_split_append hex_comm
        obtain ⟨s3_new, hex_L4, hex_pcb_new⟩ := fullExec_split_append hex_L5
        obtain ⟨s2_new, hex_suf_new, hex_cs_new⟩ := fullExec_split_append hex_L4
        have hlen' : (pref ++ suf).length < n := by rw [← hlen, hEq]; simp
        have hsub' : ∀ a ∈ pref ++ suf, a ∈ core := by
          intro a ha; apply hsub; rw [hEq]
          rcases List.mem_append.mp ha with h1 | h2
          · exact List.mem_append_left _ (List.mem_append_left _ h1)
          · exact List.mem_append_right _ h2
        have hend_act' : ∀ a ∈ p :: t_end_b, IsStage5EndDurAct a := by
          intro a ha; rcases List.mem_cons.mp ha with rfl | ha'; exact hp5; exact he_act a ha'
        have hex_p_end : FullExec I s4_new (p :: t_end_b) s_core' := by
          cases hex_p1 with | cons hen_p1 hnil => cases hnil; exact .cons hen_p1 h_e
        have h4o := hobs_s4 s4_new hex_L5
        exact ih (pref ++ suf).length hlen' (pref ++ suf) t_cspell t_pcb (p :: t_end_b)
          s2_new s3_new s4_new s_core' rfl (fullExec_append hpref hex_suf_new) hex_cs_new hex_pcb_new hex_p_end
          hsub' hcs_act hp_act hend_act'
          ((hef_s2 s2_new hex_suf_new).trans (hef23.trans (hef_s3 s3_new hex_L4).symm))
          ((hef_s3 s3_new hex_L4).trans (hef34.trans h4o.1.symm))
          (h4o.1.trans hef4e)
          (h4o.2.trans hft4e) hrem
      rcases not_and_or.mp hmin with hpart1 | hpart2
      · have ⟨pref, suf, p, s_p, hEq, hpref, hfail⟩ :
            ∃ pref suf p s_p, t_combat = pref ++ [p] ++ suf ∧ FullExec I s1 pref s_p ∧
              let L4 := suf ++ t_cspell
              let L5 := L4 ++ t_pcb
              ((∃ w, (p = .castSpawnGrant w ∨ p = .castLesserSpawn w ∨ p = .castFarspawn w) ∧
                  s_p.repeatActive = false ∧
                  (∀ a ∈ L4, a ≠ .castRepeat ∧ actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) ∧
                  (p = .castSpawnGrant w → ∀ a ∈ L4, actAttacksW a w = false)) ∨
               (∃ w, p = .exile w ∧ ∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∨
               (∃ w h, (p = .castReposition w h ∨ p = .castRetreat w h) ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∨
               (∃ w₁ w₂, p = .castPortal w₁ w₂ ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w₁ = false ∧ actMentionsW a w₂ = false) ∨
               (∃ slot t h anc, p = .spawnUnit slot t h anc ∧
                  (∀ a ∈ L4, actMentionsW a (.inr slot) = false ∧
                    actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
                  (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false)) ∨
               (∃ anc slot h, p = .castRaiseZombie anc slot h ∧ s_p.repeatActive = false ∧
                  (∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a (.inr slot) = false ∧
                    actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
                  (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false)) ∨
               (∃ w h steps, p = .move w h steps ∧ s_p.lastMover ≠ some w ∧
                  (∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∧
                  WalkPath I.adj (fStats I s_p w) I.water s3.terrains s3.blockades (enemyHexes s3) steps (s_p.fPos w) h ∧
                  (∀ e, s3.eFate e = .keep → e ∈ s3.eSticky → I.adj (s_p.fPos w) (s3.ePos e) = false) ∧
                  (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false)) ∨
               (∃ τ anc h, (p = .castTerrain τ anc h ∨ p = .castTerraformFriendly τ anc h) ∧
                  s_p.repeatActive = false ∧
                  (∀ a ∈ suf, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧ (∀ τ', actTouchesTerrain a τ' = false) ∧
                    actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false) ∧
                  (∀ h_τ, s_p.terrains τ = some h_τ →
                    (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
                    (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
                      NormStepOk I τ h_τ s_a a)) ∧
                  (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s2, actMovesW a u = false)) ∨
               (∃ τ e h, p = .castTerraformEnemy τ e h ∧ s_p.repeatActive = false ∧
                  (∀ a ∈ suf, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧ (∀ τ', actTouchesTerrain a τ' = false) ∧
                    actTouchesEnemy a e = false) ∧
                  (∀ h_τ, s_p.terrains τ = some h_τ →
                    (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
                    (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
                      NormStepOk I τ h_τ s_a a))) ∨
               (∃ e, p = .castImpendingDoom e ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesEnemy a e = false) ∨
               (∃ anc h, p = .castBlockade anc h ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ L4, a ≠ .castRepeat ∧ actTargetsHex a h = false ∧
                    actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false) ∨
               (∃ w, (p = .castShield w ∨ p = .castProtection w ∨ p = .castPersistent w) ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ L4, a ≠ .castRepeat ∧ actMentionsW a w = false) ∨
               (∃ M dest, p = .moveCycle M dest ∧
                  (∀ w ∈ M, s_p.lastMover ≠ some w) ∧
                  (∀ a ∈ L4, ∀ w ∈ M, actMentionsW a w = false) ∧
                  (∀ w ∈ M, WalkPath I.adj (fStats I s_p w) I.water s3.terrains s3.blockades (enemyHexes s3) (s_p.fMoveRem w) (s_p.fPos w) (dest w)) ∧
                  (∀ w ∈ M, ∀ e, s3.eFate e = .keep → e ∈ s3.eSticky → I.adj (s_p.fPos w) (s3.ePos e) = false) ∧
                  (∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false)) ∨
               (∃ e h', (p = .castStumble e h' ∨ p = .castDoubleStumble e h' ∨ p = .castForceBack e h' ∨
                         p = .castWildCardMove e h' ∨ (p = .castTrap e h' ∧ s_p.eDmg e + 1 < I.eHp e)) ∧
                  s_p.repeatActive = false ∧
                  (∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesEnemy a e = false ∧
                     actTargetsHex a (s_p.ePos e) = false ∧ actTargetsHex a h' = false) ∧
                  (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
                     DispStepOk I (s_p.ePos e) (e ∈ s_p.eSticky) (e ∈ s_p.eTaunt) s_a a)) ∨
               (∃ τ, p = .castNormalize τ ∧ s_p.repeatActive = false ∧
                  (∀ a ∈ suf, a ≠ .castRepeat ∧ actTouchesTerrain a τ = false) ∧
                  (∀ h_τ, s_p.terrains τ = some h_τ →
                    (∀ a ∈ suf, actTargetsHex a h_τ = false) ∧
                    (∀ l₁ l₂ a s_a, suf = l₁ ++ [a] ++ l₂ → FullExec I (apply I s_p p) l₁ s_a →
                      NormStepOk I τ h_τ s_a a))) ∨
               (∃ e, p = .castWingClip e ∧ s_p.repeatActive = false ∧
                  (∀ a ∈ L5, a ≠ .castRepeat ∧ actTouchesEnemy a e = false) ∧
                  ¬ hasTerrain s4.terrains (s4.ePos e)) ∨
               (∃ w, p = .castSoulCatcher w ∧ s_p.repeatActive = false ∧
                  ∀ a ∈ L5, a ≠ .castRepeat ∧ actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false)) := by
          by_contra hno; apply hpart1; intro pref suf p s_p hEq hpref
          exact ⟨fun w hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inl ⟨w, hp, h⟩⟩,
                 fun w hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inl ⟨w, hp, h⟩)⟩,
                 fun w h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inl ⟨w, h', hp, h⟩))⟩,
                 fun w₁ w₂ hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inl ⟨w₁, w₂, hp, h⟩)))⟩,
                 fun sl t h' anc hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨sl, t, h', anc, hp, h⟩))))⟩,
                 fun anc sl h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨anc, sl, h', hp, h⟩)))))⟩,
                 fun w h' st hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨w, h', st, hp, h⟩))))))⟩,
                 fun τ anc h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨τ, anc, h', hp, h⟩)))))))⟩,
                 fun τ e h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨τ, e, h', hp, h⟩))))))))⟩,
                 fun e hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨e, hp, h⟩)))))))))⟩,
                 fun anc h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨anc, h', hp, h⟩))))))))))⟩,
                 fun w hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨w, hp, h⟩)))))))))))⟩,
                 fun M dest hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨M, dest, hp, h⟩))))))))))))⟩,
                 fun e h' hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨e, h', hp, h⟩)))))))))))))⟩,
                 fun τ hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨τ, hp, h⟩))))))))))))))⟩,
                 fun e hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨e, hp, h⟩)))))))))))))))⟩,
                 fun w hp h => hno ⟨pref, suf, p, s_p, hEq, hpref, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨w, hp, h⟩)))))))))))))))⟩⟩
        have h_c' : FullExec I s1 (pref ++ ([p] ++ suf)) s2 := by simpa [hEq, List.append_assoc] using h_c
        obtain ⟨s_p', hpref', hp_suf⟩ := fullExec_split_append h_c'
        have hsp_eq : s_p' = s_p := fullExec_det hpref' hpref
        subst s_p'
        cases hp_suf with
        | cons hen_p hex_suf =>
          have hL4_exec : FullExec I (apply I s_p p) (suf ++ t_cspell) s3 := fullExec_append hex_suf h_cs
          have hL5_exec : FullExec I (apply I s_p p) ((suf ++ t_cspell) ++ t_pcb) s4 := fullExec_append hL4_exec h_p
          have hclean_pref : CoreBlockClean pref := fun a ha =>
            hclean a (hsub a (by rw [hEq]; exact List.mem_append_left _ (List.mem_append_left _ ha)))
          have hclean_suf : CoreBlockClean suf := fun a ha =>
            hclean a (hsub a (by rw [hEq]; exact List.mem_append_right _ ha))
          have hclean_L4 : CoreBlockClean (suf ++ t_cspell) := fun a ha => by
            rcases List.mem_append.mp ha with h1 | h2
            · exact hclean_suf a h1
            · exact hcspell_clean (hcs_act a h2)
          have hclean_L5 : CoreBlockClean ((suf ++ t_cspell) ++ t_pcb) := fun a ha => by
            rcases List.mem_append.mp ha with h1 | h2
            · exact hclean_L4 a h1
            · exact hpcb_clean (hp_act a h2)
          have hnost_p : ∀ u, (s_p.fDur u).sticky = false :=
            fullExec_preserves_no_sticky I hnost1 (fun a ha => (hclean_pref a ha).2.2) hpref
          rcases hfail with ⟨w, hp_gr, hrep0, hL4_cond, hsp_atk⟩ |
                            ⟨w, rfl, hL4_cond⟩ |
                            ⟨w, h, hp_sh, hrep0, hL4_cond⟩ |
                            ⟨w₁, w₂, rfl, hrep0, hL4_cond⟩ |
                            ⟨slot, t, h, anc, rfl, hL4_cond, hpcb_lm⟩ |
                            ⟨anc, slot, h, rfl, hrep0, hL4_cond, hpcb_lm⟩ |
                            ⟨w, h, steps, rfl, hlm0, hL4_cond, hwp3, hns3, hpcb_lm⟩ |
                            ⟨τ, anc, h, hp_tf, hrep0, hsuf_cond, hopt_cond, hpcb_lm⟩ |
                            ⟨τ, e, h, rfl, hrep0, hsuf_cond, hopt_cond⟩ |
                            ⟨e, rfl, hrep0, hsuf_cond⟩ |
                            ⟨anc, h, rfl, hrep0, hL4_cond⟩ |
                            ⟨w, hp_fd, hrep0, hL4_cond⟩ |
                            ⟨M, dest, rfl, hlm0, hL4_cond, hwp3, hns3, hpcb_lm⟩ |
                            ⟨e, h', hp_disp, hrep0, hsuf_cond, hstep_ok⟩ |
                            ⟨τ, rfl, hrep0, hsuf_cond, hopt_cond⟩ |
                            ⟨e, rfl, hrep0, hL5_cond, hnoT4⟩ |
                            ⟨w, rfl, hrep0, hL5_cond⟩
          · -- Clause (1): Spawn grants
            have hrep_a : (apply I s_p p).repeatActive = false := by
              rcases hp_gr with rfl | rfl | rfl <;>
                · simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
            have hrep3 : s3.repeatActive = false :=
              fullExec_no_repeat_preserves_repeatActive_false I hrep_a (fun a ha => (hL4_cond a ha).1) hL4_exec
            have hcomm := commute_grant_past_block I w hp_gr hen_p hL4_exec hclean_L4 hrep0 hrep3
              (fun a ha => (hL4_cond a ha).2.1) (fun a ha => (hL4_cond a ha).2.2) hsp_atk
            have hp4 : IsStage4PCBAct p := by rcases hp_gr with rfl | rfl | rfl <;> trivial
            exact hStage4_step pref suf p s_p ∅ s3 hEq hpref hp4 hcomm.1 (sameExceptMoveRem_refl ∅ s3)
              (fun _ _ _ h => nomatch h)
              (fun s2_n hs2_n => hcomm.2 suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hcomm.2 (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (2): Exile
            obtain ⟨s3', hcomm, hR3, hef_pre⟩ := commute_exile_past_block I w hen_p hL4_exec hclean_L4 hnost_p
              (fun a ha => (hL4_cond a ha).1) (fun a ha => (hL4_cond a ha).2)
            exact hStage4_step pref suf (.exile w) s_p ∅ s3' hEq hpref trivial hcomm hR3
              (fun _ _ _ h => nomatch h)
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (3): Reposition / Retreat
            have hrep_a : (apply I s_p p).repeatActive = false := by
              rcases hp_sh with rfl | rfl <;>
                · simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
            have hrep3 : s3.repeatActive = false :=
              fullExec_no_repeat_preserves_repeatActive_false I hrep_a (fun a ha => (hL4_cond a ha).1) hL4_exec
            obtain ⟨s3', hcomm, hw_exh, hR3, hef_pre⟩ := commute_shift_past_block I w h hp_sh hen_p hL4_exec
              hclean_L4 hnost_p hrep0 hrep3 (fun a ha => (hL4_cond a ha).2.1) (fun a ha => (hL4_cond a ha).2.2)
            have hp4 : IsStage4PCBAct p := by rcases hp_sh with rfl | rfl <;> trivial
            exact hStage4_step pref suf p s_p {w} s3' hEq hpref hp4 hcomm hR3
              (fun a ha u hu => by
                have hEq_u : u = w := by simpa using hu
                subst u; exact (fullExec_exhausted_never_moves I w hw_exh h_p).2 a ha)
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (4): Portal
            have hrep_a : (apply I s_p (.castPortal w₁ w₂)).repeatActive = false := by
              simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
            have hrep3 : s3.repeatActive = false :=
              fullExec_no_repeat_preserves_repeatActive_false I hrep_a (fun a ha => (hL4_cond a ha).1) hL4_exec
            obtain ⟨s3', hcomm, hw1_exh, hw2_exh, hR3, hef_pre⟩ := commute_portal_past_block I w₁ w₂ hen_p hL4_exec
              hclean_L4 hnost_p hrep0 hrep3 (fun a ha => (hL4_cond a ha).2.1) (fun a ha => (hL4_cond a ha).2.2)
            exact hStage4_step pref suf (.castPortal w₁ w₂) s_p {w₁, w₂} s3' hEq hpref trivial hcomm hR3
              (fun a ha u hu => by
                rcases (by simpa using hu : u = w₁ ∨ u = w₂) with h1 | h2
                · subst u; exact (fullExec_exhausted_never_moves I w₁ hw1_exh h_p).2 a ha
                · subst u; exact (fullExec_exhausted_never_moves I w₂ hw2_exh h_p).2 a ha)
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (5): SpawnUnit
            obtain ⟨s3', hcomm, hR3, hef_pre⟩ := commute_spawn_past_block I slot t h anc hen_p hL4_exec
              hclean_L4 hnost_p (fun a ha => (hL4_cond a ha).1) (fun a ha => (hL4_cond a ha).2)
            exact hStage4_step pref suf (.spawnUnit slot t h anc) s_p (activeLastMoverFinset s3) s3' hEq hpref trivial
              hcomm hR3 hpcb_lm
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (6): RaiseZombie
            have hrep_a : (apply I s_p (.castRaiseZombie anc slot h)).repeatActive = false := by
              simp only [apply, noteAction_repeatActive]; unfold chargeSpell; split_ifs <;> simp [hrep0]
            have hrep3 : s3.repeatActive = false :=
              fullExec_no_repeat_preserves_repeatActive_false I hrep_a (fun a ha => (hL4_cond a ha).1) hL4_exec
            obtain ⟨s3', hcomm, hR3, hef_pre⟩ := commute_raiseZombie_past_block I anc slot h hen_p hL4_exec
              hclean_L4 hnost_p hrep0 hrep3 (fun a ha => (hL4_cond a ha).2.1) (fun a ha => (hL4_cond a ha).2.2)
            exact hStage4_step pref suf (.castRaiseZombie anc slot h) s_p (activeLastMoverFinset s3) s3' hEq hpref trivial
              hcomm hR3 hpcb_lm
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (7): Non-combat Move
            obtain ⟨s3', hcomm, hR3, hef_pre⟩ := commute_move_past_block I w h steps hen_p hL4_exec
              hclean_L4 hnost_p hlm0 (fun a ha => (hL4_cond a ha).1) (fun a ha => (hL4_cond a ha).2) hwp3 hns3
            exact hStage4_step pref suf (.move w h steps) s_p (activeLastMoverFinset s3) s3' hEq hpref trivial
              hcomm hR3 hpcb_lm
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (8): Friendly-anchored Terrain / Terraform (fresh OR relocation)
            obtain ⟨s2', hcomm, hR2⟩ := commute_terrain_reloc_past_block I τ h
              (Or.inl ⟨anc, hp_tf, fun a ha => (hsuf_cond a ha).2.2.2⟩) hen_p hex_suf hclean_suf
              hrep0 (fun a ha => (hsuf_cond a ha).1)
              (fun a ha => (hsuf_cond a ha).2.1) (fun a ha => (hsuf_cond a ha).2.2.1) hopt_cond
            have hef_p : ∀ s2_n, FullExec I s_p suf s2_n → s2_n.eFate = (apply I s2_n p).eFate := fun s2_n _ => by
              rcases hp_tf with rfl | rfl <;> (simp only [apply, noteAction_eFate]; unfold chargeSpell; split_ifs <;> rfl)
            rcases hp_tf with rfl | rfl
            · exact hStage3_step pref suf (.castTerrain τ anc h) s_p (activeLastMoverFinset s2) s2' hEq hpref trivial hcomm hR2 hpcb_lm hef_p
            · exact hStage3_step pref suf (.castTerraformFriendly τ anc h) s_p (activeLastMoverFinset s2) s2' hEq hpref trivial hcomm hR2 hpcb_lm hef_p
          · -- Clause (9): Enemy-anchored Terraform (fresh OR relocation)
            obtain ⟨s2', hcomm, hR2⟩ := commute_terrain_reloc_past_block I τ h
              (Or.inr ⟨e, rfl, fun a ha => (hsuf_cond a ha).2.2.2⟩) hen_p hex_suf hclean_suf
              hrep0 (fun a ha => (hsuf_cond a ha).1)
              (fun a ha => (hsuf_cond a ha).2.1) (fun a ha => (hsuf_cond a ha).2.2.1) hopt_cond
            have hef_p : ∀ s2_n, FullExec I s_p suf s2_n → s2_n.eFate = (apply I s2_n (.castTerraformEnemy τ e h)).eFate :=
              fun _ _ => by simp only [apply]; unfold chargeSpell; split_ifs <;> rfl
            exact hStage3_step pref suf (.castTerraformEnemy τ e h) s_p ∅ s2' hEq hpref trivial hcomm
              hR2 (fun _ _ _ h => nomatch h) hef_p
          · -- Clause (10): Impending Doom
            have hcomm := commute_doom_past_block I e hen_p hex_suf hclean_suf hrep0
              (fun a ha => (hsuf_cond a ha).1) (fun a ha => (hsuf_cond a ha).2)
            have hef_p : ∀ s2_n, FullExec I s_p suf s2_n → s2_n.eFate = (apply I s2_n (.castImpendingDoom e)).eFate :=
              fun _ _ => by simp only [apply]; unfold chargeSpell; split_ifs <;> rfl
            exact hStage3_step pref suf (.castImpendingDoom e) s_p ∅ s2 hEq hpref trivial hcomm
              (sameExceptMoveRem_refl ∅ s2) (fun _ _ _ h => nomatch h) hef_p
          · -- Clause (12): Blockade
            have hcomm := commute_blockade_past_block I anc h hen_p hL4_exec hclean_L4 hrep0
              (fun a ha => (hL4_cond a ha).1) (fun a ha => (hL4_cond a ha).2.1) (fun a ha => (hL4_cond a ha).2.2)
            exact hStage4_step pref suf (.castBlockade anc h) s_p ∅ s3 hEq hpref trivial hcomm.1
              (sameExceptMoveRem_refl ∅ s3) (fun _ _ _ h => nomatch h)
              (fun s2_n hs2_n => hcomm.2 suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hcomm.2 (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (13): Shield / Protection / Persistent
            have hcomm := commute_fDurBuff_past_block I w hp_fd hen_p hL4_exec hclean_L4 hrep0
              (fun a ha => (hL4_cond a ha).1) (fun a ha => (hL4_cond a ha).2)
            have hp4 : IsStage4PCBAct p := by rcases hp_fd with rfl | rfl | rfl <;> trivial
            exact hStage4_step pref suf p s_p ∅ s3 hEq hpref hp4 hcomm.1
              (sameExceptMoveRem_refl ∅ s3) (fun _ _ _ h => nomatch h)
              (fun s2_n hs2_n => hcomm.2 suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hcomm.2 (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (14): Non-combat MoveCycle
            obtain ⟨s3', hcomm, hR3, hef_pre⟩ := commute_moveCycle_past_block I M dest hen_p hL4_exec
              hclean_L4 hnost_p hlm0 hL4_cond hwp3 hns3
            exact hStage4_step pref suf (.moveCycle M dest) s_p (activeLastMoverFinset s3) s3' hEq hpref trivial
              hcomm hR3 hpcb_lm
              (fun s2_n hs2_n => hef_pre suf t_cspell s2 s2_n rfl hex_suf hs2_n)
              (fun sd_e hsd_e => hef_pre (suf ++ t_cspell) [] s3 sd_e (List.append_nil _).symm hL4_exec hsd_e)
          · -- Clause (15): Non-lethal Cat 2a displacements
            have hcomm := commute_disp_past_block I e h' hp_disp hen_p hex_suf hclean_suf hnost_p hrep0
              (fun a ha => (hsuf_cond a ha).1) (fun a ha => (hsuf_cond a ha).2.1)
              (fun a ha => (hsuf_cond a ha).2.2.1) (fun a ha => (hsuf_cond a ha).2.2.2) hstep_ok
            have hp3 : IsStage3CombatSpellAct p := by
              rcases hp_disp with rfl | rfl | rfl | rfl | ⟨rfl, _⟩ <;> trivial
            have hef_p : ∀ s2_n, FullExec I s_p suf s2_n → s2_n.eFate = (apply I s2_n p).eFate := by
              intro s2_n hs2_n
              rcases hp_disp with rfl | rfl | rfl | rfl | ⟨rfl, hlt⟩
              · simp only [apply]; rw [chargeSpell_eq_struct]
              · simp only [apply]; rw [chargeSpell_eq_struct]
              · simp only [apply]; rw [chargeSpell_eq_struct]
              · simp only [apply]; rw [chargeSpell_eq_struct]
              · have he_eq := fullExec_unmentioned_enemy_eq I e (fun a ha => (hsuf_cond a ha).2.1) hs2_n
                have hd_ch : (chargeSpell s2_n .trap (I.typeStats (I.eType e)).ward).eDmg e = s2_n.eDmg e := by rw [chargeSpell_eq_struct]
                have hlt' : (chargeSpell s2_n .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := by rw [hd_ch, he_eq.2.2.1]; exact hlt
                have hnot_ge : ¬ (I.eHp e ≤ (chargeSpell s2_n .trap (I.typeStats (I.eType e)).ward).eDmg e + 1) := by omega
                simp only [apply, hlt', ↓reduceIte, applyDirectDmg, hnot_ge]; rw [chargeSpell_eq_struct]
            exact hStage3_step pref suf p s_p ∅ s2 hEq hpref hp3 hcomm
              (sameExceptMoveRem_refl ∅ s2) (fun _ _ _ h => nomatch h) hef_p
          · -- Clause (16): Normalize
            have hcomm := commute_normalize_past_block I τ hen_p hex_suf hclean_suf hrep0
              (fun a ha => (hsuf_cond a ha).1) (fun a ha => (hsuf_cond a ha).2) hopt_cond
            have hef_p : ∀ s2_n, FullExec I s_p suf s2_n → s2_n.eFate = (apply I s2_n (.castNormalize τ)).eFate :=
              fun _ _ => by simp only [apply]; rw [chargeSpell_eq_struct]
            exact hStage3_step pref suf (.castNormalize τ) s_p ∅ s2 hEq hpref trivial hcomm
              (sameExceptMoveRem_refl ∅ s2) (fun _ _ _ h => nomatch h) hef_p
          · -- Clause (17): WingClip
            have hcomm := commute_wingClip_past_block I e hen_p hL5_exec hclean_L5 hrep0
              (fun a ha => (hL5_cond a ha).1) (fun a ha => (hL5_cond a ha).2) hnoT4
            exact hStage5_step pref suf (.castWingClip e) s_p hEq hpref trivial hcomm.1
              (fun s2_n hs2_n => (hcomm.2 suf (t_cspell ++ t_pcb) s2 s2_n (by simp [List.append_assoc]) hex_suf hs2_n).1)
              (fun s3_n hs3_n => (hcomm.2 (suf ++ t_cspell) t_pcb s3 s3_n rfl hL4_exec hs3_n).1)
              (fun s4_n hs4_n => hcomm.2 ((suf ++ t_cspell) ++ t_pcb) [] s4 s4_n (List.append_nil _).symm hL5_exec hs4_n)
          · -- Clause (18): Residual un-exiled SoulCatcher
            have hcomm := commute_soulCatcher_past_block I w hen_p hL5_exec hclean_L5 hrep0
              (fun a ha => (hL5_cond a ha).1) (fun a ha => (hL5_cond a ha).2)
            exact hStage5_step pref suf (.castSoulCatcher w) s_p hEq hpref trivial hcomm.1
              (fun s2_n hs2_n => (hcomm.2 suf (t_cspell ++ t_pcb) s2 s2_n (by simp [List.append_assoc]) hex_suf hs2_n).1)
              (fun s3_n hs3_n => (hcomm.2 (suf ++ t_cspell) t_pcb s3 s3_n rfl hL4_exec hs3_n).1)
              (fun s4_n hs4_n => hcomm.2 ((suf ++ t_cspell) ++ t_pcb) [] s4 s4_n (List.append_nil _).symm hL5_exec hs4_n)
      · -- Clause (11): Trailing suffix peeling (`t_combat = pref ++ [p]`)
        have ⟨pref, p, s_p, hEq, hpref, htrail⟩ : ∃ pref p s_p, t_combat = pref ++ [p] ∧ FullExec I s1 pref s_p ∧
            ((IsStage3CombatSpellAct p ∧ (apply I s_p p).eFate = s_p.eFate) ∨
             (t_cspell = [] ∧ IsStage4PCBAct p ∧ (apply I s_p p).eFate = s_p.eFate) ∨
             (t_cspell = [] ∧ t_pcb = [] ∧ IsStage5EndDurAct p ∧ (apply I s_p p).eFate = s_p.eFate ∧
              friendlyHexType (apply I s_p p) = friendlyHexType s_p)) := by
          by_contra hno; apply hpart2; intro pref p s_p hEq hpref
          exact ⟨fun h => hno ⟨pref, p, s_p, hEq, hpref, Or.inl h⟩,
                 fun hcs h => hno ⟨pref, p, s_p, hEq, hpref, Or.inr (Or.inl ⟨hcs, h⟩)⟩,
                 fun hcs hpc h => hno ⟨pref, p, s_p, hEq, hpref, Or.inr (Or.inr ⟨hcs, hpc, h⟩)⟩⟩
        have h_c' : FullExec I s1 (pref ++ [p]) s2 := by simpa [hEq] using h_c
        obtain ⟨s_p', hpref', hp1⟩ := fullExec_split_append h_c'
        have hsp_eq : s_p' = s_p := fullExec_det hpref' hpref
        subst s_p'
        cases hp1 with
        | cons hen_p hnil =>
          cases hnil
          have hlen' : pref.length < n := by rw [← hlen, hEq]; simp
          have hsub' : ∀ a ∈ pref, a ∈ core := fun a ha => hsub a (by rw [hEq]; exact List.mem_append_left _ ha)
          rcases htrail with ⟨hp3, hef_p⟩ | ⟨hcs_nil, hp4, hef_p⟩ | ⟨hcs_nil, hpc_nil, hp5, hef_p, hft_p⟩
          · have hcs_act' : ∀ a ∈ p :: t_cspell, IsStage3CombatSpellAct a := fun a ha => by
              rcases List.mem_cons.mp ha with rfl | ha'; exact hp3; exact hcs_act a ha'
            exact ih pref.length hlen' pref (p :: t_cspell) t_pcb t_end_b s_p s3 s4 s_core' rfl
              hpref (.cons hen_p h_cs) h_p h_e hsub' hcs_act' hp_act he_act
              (hef_p.symm.trans hef23) hef34 hef4e hft4e hrem
          · subst hcs_nil; cases h_cs
            have hp_act' : ∀ a ∈ p :: t_pcb, IsStage4PCBAct a := fun a ha => by
              rcases List.mem_cons.mp ha with rfl | ha'; exact hp4; exact hp_act a ha'
            exact ih pref.length hlen' pref [] (p :: t_pcb) t_end_b s_p s_p s4 s_core' rfl
              hpref (.nil _) (.cons hen_p h_p) h_e hsub' (by simp) hp_act' he_act
              rfl (hef_p.symm.trans hef34) hef4e hft4e hrem
          · subst hcs_nil; subst hpc_nil; cases h_cs; cases h_p
            have he_act' : ∀ a ∈ p :: t_end_b, IsStage5EndDurAct a := fun a ha => by
              rcases List.mem_cons.mp ha with rfl | ha'; exact hp5; exact he_act a ha'
            exact ih pref.length hlen' pref [] [] (p :: t_end_b) s_p s_p s_p s_core' rfl
              hpref (.nil _) (.nil _) (.cons hen_p h_e) hsub' (by simp) (by simp) he_act'
              rfl rfl (hef_p.symm.trans hef4e) (hft_p.symm.trans hft4e) hrem

end Pass4Driver

/-- Canonical **6-stage sequential operational realization**
`Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6`:
- 6 sequential genuine `FullExec` segments `initSt I --[t_pre]--> s1 --[t_combat]--> s2 --[t_cspell]--> s3 --[t_pcb]--> s4 --[t_end]--> s5 --[t_settle]--> s6`;
- Strict per-stage action-class predicates on EVERY segment (`IsStage2CombatAct`, `IsStage3CombatSpellAct`, `IsStage4PCBAct`, `IsStage5EndDurAct`, genuine non-cantrip `.discard` ONLY in Stage 6);
- Every field of `D : Pipeline6Decl` actively constrains its corresponding stage (`stage1_fates` locked at `s2..s6`, `stage2_combatSet` enforcing `CombatSplitInvariant` at `s2` and propagated to `s3` via Theorem 2 `stage3_preserves_combat_split`, `stage3_combatSpells_terrains` at `s3`, `stage4_postCombatBoard` locked at `s4..s6`, all 6 fields of `stage5_endDurations` at `s5`, and `stage6_settlement` constraining `t_pre`, `usedRepeat`, and minimal non-cantrip `t_settle` at `s5 → s6`);
- `LegalEndTurn s6` (`0 ≤ s6.mana`)! -/
def Pipeline6Realizes {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    (D : Pipeline6Decl U E H T)
    (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
    (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T) : Prop :=
  -- 6 sequential `FullExec` segments
  FullExec I (initSt I) t_pre s1 ∧
  FullExec I s1 t_combat s2 ∧
  FullExec I s2 t_cspell s3 ∧
  FullExec I s3 t_pcb s4 ∧
  FullExec I s4 t_end s5 ∧
  FullExec I s5 t_settle s6 ∧
  -- Stage 0 (`mana_well` hoist) constrained by `D.stage6_settlement.usedManaWell`
  (D.stage6_settlement.usedManaWell = false → t_pre = []) ∧
  (D.stage6_settlement.usedManaWell = true → t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]) ∧
  -- Strict per-stage action-class predicates
  (∀ a ∈ t_combat, IsStage2CombatAct D.stage1_fates D.stage2_combatSet a) ∧
  (∀ a ∈ t_cspell, IsStage3CombatSpellAct a) ∧
  (∀ a ∈ t_pcb, IsStage4PCBAct a) ∧
  (∀ a ∈ t_end, IsStage5EndDurAct a) ∧
  -- Genuine operational causal minimality of Stage 2 (forbids degenerate Pass 4 collapse!)
  Stage2CausallyMinimal I s1 s2 s3 s4 t_combat t_cspell t_pcb ∧
  -- Stage 6 minimal non-cantrip debt settlement & `usedRepeat`
  t_settle = D.stage6_settlement.discards.map FullAct.discard ∧
  (∀ sp ∈ D.stage6_settlement.discards, sp.isCantrip = false) ∧
  D.stage6_settlement.discards.length = Int.toNat (-s5.mana) ∧
  D.stage6_settlement.usedRepeat =
    (t_pre ++ t_combat ++ t_cspell ++ t_pcb ++ t_end).any (fun a => match a with | .castRepeat => true | _ => false) ∧
  LegalEndTurn s6 ∧
  -- Stage 1 (`Fates`): locked from Stage 2 onward (`s2 = s3 = s4 = s5 = s6`)
  s2.eFate = D.stage1_fates ∧ s3.eFate = D.stage1_fates ∧ s4.eFate = D.stage1_fates ∧
  s5.eFate = D.stage1_fates ∧ s6.eFate = D.stage1_fates ∧
  -- Stage 2 & Stage 3 (`CombatSplitInvariant` via Theorem 2 `stage3_preserves_combat_split` + `stage3` terrains)
  CombatSplitInvariant I D.stage2_combatSet s2 ∧
  CombatSplitInvariant I D.stage2_combatSet s3 ∧
  s3.terrains = D.stage3_combatSpells_terrains ∧
  -- Stage 4 (`PostCombatBoard`): locked from Stage 4 onward (`s4 = s5 = s6`)
  (∀ h, friendlyHexType s4 h = D.stage4_postCombatBoard h) ∧
  (∀ h, friendlyHexType s5 h = D.stage4_postCombatBoard h) ∧
  (∀ h, friendlyHexType s6 h = D.stage4_postCombatBoard h) ∧
  -- Stage 5 (`EndDurations`): exact agreement on all 6 fields
  s5.terrains = D.stage5_endDurations.terrainsFinal ∧
  s5.blockades = D.stage5_endDurations.blockades ∧
  s5.oppManaDrains = D.stage5_endDurations.oppManaDrains ∧
  s5.eDur = D.stage5_endDurations.eDur ∧
  (∀ e, s5.eFate e = .keep → s5.ePos e = D.stage5_endDurations.ePosFinal e) ∧
  (∀ h, (eotSummary I s6).friendlyAt h =
    match D.stage4_postCombatBoard h, D.stage5_endDurations.fDurAt h with
    | some t, some d => some (t, d)
    | _, _ => none)

/-- Helper: split a `FullExec I s_a acts s_b` into `pref ++ suff` where EVERY step `(sa, a)` in `suff`
satisfies BOTH `ActPred a` AND preserves a state observable `obs (apply I sa a) = obs sa`! -/
theorem fullExec_split_obs_suffix {U E S H T α : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    (ActPred : FullAct U E S H T → Prop)
    (obs : FullTurnSt U E S H T → α)
    {s_a s_b : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hex : FullExec I s_a acts s_b) :
    ∃ (pref suff : List (FullAct U E S H T)) (s_m : FullTurnSt U E S H T),
      acts = pref ++ suff ∧
      FullExec I s_a pref s_m ∧
      FullExec I s_m suff s_b ∧
      (∀ a ∈ suff, ActPred a) ∧
      obs s_m = obs s_b := by
  classical
  induction hex with
  | nil s => exact ⟨[], [], s, rfl, .nil s, .nil s, by simp, rfl⟩
  | @cons s _ a tl hen _ ih =>
    obtain ⟨pref, suff, s_m, hEq, hpref, hsuff, hA, hO⟩ := ih
    cases pref with
    | nil =>
      have hsm : s_m = apply I s a := by cases hpref; rfl
      subst hsm
      by_cases hok : ActPred a ∧ obs s = obs (apply I s a)
      · exact ⟨[], a :: suff, s, by simpa using hEq, .nil s, .cons hen hsuff,
               by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact hok.1; exact hA x hx',
               hok.2.trans hO⟩
      · exact ⟨[a], suff, apply I s a, by simpa using hEq, .cons hen (.nil _), hsuff, hA, hO⟩
    | cons b pb =>
      exact ⟨a :: b :: pb, suff, s_m, by simpa using hEq, .cons hen hpref, hsuff, hA, hO⟩

/-- **MAIN THEOREM (`pipeline_6stage_dominance_complete`)**:
For **EVERY** board instance `I` and **EVERY** legal complete operational turn `T` in the faithful
46-spell operational model (`FullExec I (initSt I) T s_end` with `LegalEndTurn s_end`), there
exists a 6-stage T2 pipeline declaration `D : Pipeline6Decl U E H T` and a genuine **6-stage
sequential legal operational realization**
`initSt I --[t_pre]--> s1 --[t_combat]--> s2 --[t_cspell]--> s3 --[t_pcb]--> s4 --[t_end]--> s5 --[t_settle]--> s6`
satisfying `Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6`
whose end-of-turn observable summary **dominates** `T`:
`Dominates (eotSummary I s6) (eotSummary I s_end)`! -/
theorem pipeline_6stage_dominance_complete {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {T_acts : List (FullAct U E S H T)} {s_end : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s_end)
    (hlegal : LegalEndTurn s_end) :
    ∃ (D : Pipeline6Decl U E H T)
      (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
      (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
      Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 ∧
      Dominates (eotSummary I s6) (eotSummary I s_end) := by
  -- Pass 1: Defer ALL non-cantrip discards to Stage 6 and strip excess voluntary discards.
  obtain ⟨nonDisc, ds1, s_mid1, s_end1, hnd1, hds1_nc, _, hex_nd1, hex_ds1, hleg1, hdom1⟩ :=
    defer_discards_and_settle_dominates I hexec hlegal
  -- Pass 2: Hoist `mana_well` (paired with `repeat` if repeated) to Stage 0 (`t_pre`) & strip all later `mana_well`s.
  obtain ⟨usedMW, t_pre, body, ds2, s1, s_mid2, s_end2, hpreF, hpreT, hbody_cl,
          hex_pre, hex_body, hds2_nc, _, hex_ds2, hleg2, hdom2⟩ :=
    hoist_mana_well_dominates I (by rfl) hnd1 hex_nd1 hds1_nc hex_ds1 hleg1
  -- Verify `s1` inherits clean initial durations (`fDur`, `eDur`) and `CombatSplitInvariant` from `initSt I`!
  have hs1_clean : (∀ w, s1.fDur w = FriendlyDurs.empty) ∧ (∀ e, s1.eDur e = EnemyDurs.empty) ∧
      ∀ C : Finset U, CombatSplitInvariant I C s1 := by
    have hinit_cs : ∀ C : Finset U, CombatSplitInvariant I C (initSt I) := initSt_combat_split I
    cases hMW : usedMW with
    | false =>
      have ht0 := hpreF hMW; rw [ht0] at hex_pre; cases hex_pre
      exact ⟨fun _ => rfl, fun _ => rfl, hinit_cs⟩
    | true =>
      rcases hpreT hMW with ht1 | ht2
      · rw [ht1] at hex_pre; cases hex_pre with
        | cons _ hrest => cases hrest; exact ⟨fun _ => rfl, fun _ => rfl, hinit_cs⟩
      · rw [ht2] at hex_pre; cases hex_pre with
        | cons _ h1 => cases h1 with
          | cons _ h2 => cases h2; exact ⟨fun _ => rfl, fun _ => rfl, hinit_cs⟩
  -- Pass 3: Defer ALL pure Stage 5 EOT durations to `t_end_def` & drop dominated non-cantrip duration waste!
  obtain ⟨core, t_end_def, ds, s_core, s5, s6, hcore_cl, hdef_pure,
          hex_core, hex_def, hef_core, hft_core, hds_nc, hds_len, hex_settle, hleg6, hdom3⟩ :=
    defer_stage5_durations_dominates I hs1_clean.1 hs1_clean.2.1 hbody_cl hex_body hds2_nc hex_ds2 hleg2
  -- Pass 4: Genuine operational commutation of `core` into `t_combat ++ t_cspell ++ t_pcb ++ t_end_b`
  -- enforcing `Stage2CausallyMinimal`!
  -- 4a. Peel trailing Stage 5 suffix `t_end_b1` preserving `(eFate, friendlyHexType)`.
  obtain ⟨p3, t_end_b1, s4_0, hEq4, hex_p3, hex_end_b1, hend_b1_act, hobs4⟩ :=
    fullExec_split_obs_suffix I IsStage5EndDurAct (fun st => (st.eFate, friendlyHexType st)) hex_core
  have hp3_clean : CoreBlockClean p3 := fun a ha => by
    have hcl := hcore_cl a (hEq4 ▸ List.mem_append_left _ ha)
    exact ⟨fun sp' h => hcl.1 (by rw [h]; trivial), hcl.2.1, fun w h => hcl.2.2 (by rw [h]; trivial)⟩
  have hnost1 : ∀ u, (s1.fDur u).sticky = false := fun u => by rw [hs1_clean.1 u]; rfl
  -- 4b. Run the strong-induction operational commutation engine on `p3`!
  obtain ⟨t_combat, t_cspell, t_pcb, t_end_b2, s2, s3, s4, s4_0',
          hex_combat, hex_cspell, hex_pcb, hex_end_b2, hcombat_p3, hcspell_act, hpcb_act, hend_b2_act,
          hef2, hef3, hef4_0, hft4_0, hR_s4, hmin2⟩ :=
    commute_core_to_stages234 I hp3_clean hnost1 hex_p3
  -- 4c. Lift `t_end_b1`, `t_end_def`, and `t_settle` across `SameExceptMoveRem Finset.univ s4_0 s4_0'`!
  have hend_b1_noM : ∀ a ∈ t_end_b1, ∀ w ∈ (Finset.univ : Finset (FUnit U S)), actMovesW a w = false := by
    intro a ha w _; have h5 := hend_b1_act a ha; cases a <;> simp [IsStage5EndDurAct, actMovesW] at h5 ⊢
  have hdef_noM : ∀ a ∈ t_end_def, ∀ w ∈ (Finset.univ : Finset (FUnit U S)), actMovesW a w = false := by
    intro a ha w _; have h5 := hdef_pure a ha; cases a <;> simp [IsStage5PureDurAct, actMovesW] at h5 ⊢
  have hset_noM : ∀ a ∈ ds.map (FullAct.discard : SpellId → FullAct U E S H T), ∀ w ∈ (Finset.univ : Finset (FUnit U S)), actMovesW a w = false := by
    intro a ha w _; rcases List.mem_map.mp ha with ⟨sp, _, rfl⟩; rfl
  obtain ⟨s_core', hex_end_b1', hR_core⟩ := fullExec_lift_sameExceptMoveRem I Finset.univ hR_s4 hend_b1_noM hex_end_b1
  obtain ⟨s5', hex_def', hR_s5⟩ := fullExec_lift_sameExceptMoveRem I Finset.univ hR_core hdef_noM hex_def
  obtain ⟨s6', hex_settle', hR_s6⟩ := fullExec_lift_sameExceptMoveRem I Finset.univ hR_s5 hset_noM hex_settle
  -- Combine `t_end := (t_end_b2 ++ t_end_b1) ++ t_end_def`!
  let t_end : List (FullAct U E S H T) := (t_end_b2 ++ t_end_b1) ++ t_end_def
  let t_settle : List (FullAct U E S H T) := ds.map FullAct.discard
  let C : Finset U := extractCombatSet t_combat
  -- Verify `eFate` locked from `s2` through `s6'` and `friendlyHexType` locked from `s4` through `s6'`!
  have hef_s4_core : s4_0.eFate = s_core.eFate := congrArg Prod.fst hobs4
  have hft_s4_core : friendlyHexType s4_0 = friendlyHexType s_core := congrArg Prod.snd hobs4
  have hef_s5_s6 : s5'.eFate = s6'.eFate ∧ friendlyHexType s5' = friendlyHexType s6' := by
    have hdisc_pres : ∀ (l : List SpellId) (sa sb : FullTurnSt U E S H T),
        FullExec I sa (l.map FullAct.discard) sb → sa.eFate = sb.eFate ∧ friendlyHexType sa = friendlyHexType sb := by
      intro l; induction l with
      | nil => intro sa sb h; cases h; exact ⟨rfl, rfl⟩
      | cons sp tl ih =>
        intro sa sb h; cases h with
        | cons _ htl => exact ih (apply I sa (.discard sp)) sb htl
    exact hdisc_pres ds s5' s6' hex_settle'
  have hef4' : s4.eFate = s5'.eFate :=
    hef4_0.trans ((sameExceptMoveRem_eFate_fht hR_s4).1.trans (hef_s4_core.trans (hef_core.trans (sameExceptMoveRem_eFate_fht hR_s5).1.symm)))
  have hef3' : s3.eFate = s5'.eFate := hef3.trans hef4'
  have hef2' : s2.eFate = s5'.eFate := hef2.trans hef3'
  have hft4' : friendlyHexType s4 = friendlyHexType s5' :=
    hft4_0.trans ((sameExceptMoveRem_eFate_fht hR_s4).2.trans (hft_s4_core.trans (hft_core.trans (sameExceptMoveRem_eFate_fht hR_s5).2.symm)))
  have hmana6 : s6'.mana = s6.mana := by
    have h := congrArg FullTurnSt.mana hR_s6.1
    dsimp only at h
    exact h
  have hmana5 : s5'.mana = s5.mana := by
    have h := congrArg FullTurnSt.mana hR_s5.1
    dsimp only at h
    exact h
  have hleg6' : LegalEndTurn s6' := by unfold LegalEndTurn at hleg6 ⊢; rw [hmana6]; exact hleg6
  have hds_len' : ds.length = Int.toNat (-s5'.mana) := by rw [hmana5]; exact hds_len
  have heot_eq : eotSummary I s6' = eotSummary I s6 := sameExceptMoveRem_eot I hR_s6
  -- Verify `IsStage2CombatAct s5'.eFate C` for every `a ∈ t_combat`!
  have hcombat_sub : ∀ a ∈ t_combat, a ∈ core := fun a ha =>
    hEq4 ▸ List.mem_append_left _ (hcombat_p3 a ha)
  have hcombat_act : ∀ a ∈ t_combat, IsStage2CombatAct s5'.eFate C a := by
    intro a ha
    have hcl := hcore_cl a (hcombat_sub a ha)
    have hef_s5_eq : s5'.eFate = s5.eFate := (sameExceptMoveRem_eFate_fht hR_s5).1
    refine ⟨hcl.1, hcl.2.1, by rw [hef_s5_eq]; exact hcl.2.2, fun v hv => ?_⟩
    by_contra hne
    have hT : actTouchesU a v = true := Bool.eq_true_of_not_eq_false hne
    apply hv
    simp only [C, extractCombatSet, Finset.mem_filter, Finset.mem_univ, true_and, List.any_eq_true]
    exact ⟨a, ha, hT⟩
  -- Verify `CombatSplitInvariant I C s2` AND propagate to `s3` via Theorem 2 `stage3_preserves_combat_split`!
  have hcs2 : CombatSplitInvariant I C s2 :=
    fullExec_preserves_combat_split I C (hs1_clean.2.2 C) (fun a ha => (hcombat_act a ha).2.2.2) hex_combat
  have hcs3 : CombatSplitInvariant I C s3 :=
    stage3_preserves_combat_split I C hcs2 hcspell_act hex_cspell
  -- Verify `IsStage5EndDurAct` on `t_end = (t_end_b2 ++ t_end_b1) ++ t_end_def`!
  have hend_act : ∀ a ∈ t_end, IsStage5EndDurAct a := by
    intro a ha
    rcases List.mem_append.mp ha with h12 | h3
    · rcases List.mem_append.mp h12 with h2 | h1
      · exact hend_b2_act a h2
      · exact hend_b1_act a h1
    · have hp := hdef_pure a h3
      cases a <;> simp [IsStage5PureDurAct, IsStage5EndDurAct] at hp ⊢
  -- Verify `s6'` agrees with `s5'` on all non-hand/mana fields!
  have hsettle_board : ∀ (l : List SpellId) (sa sb : FullTurnSt U E S H T),
      FullExec I sa (l.map FullAct.discard) sb →
      sb = { sa with hand := sb.hand, mana := sb.mana } := by
    intro l; induction l with
    | nil => intro sa sb h; cases h; rfl
    | cons sp tl ih =>
      intro sa sb h; cases h with
      | cons _ htl => have h1 := ih _ sb htl; rw [h1]; rfl
  have hs6_eq : s6' = { s5' with hand := s6'.hand, mana := s6'.mana } := hsettle_board ds s5' s6' hex_settle'
  -- Assemble the complete 6-stage T2 pipeline declaration `D`!
  let D : Pipeline6Decl U E H T := {
    stage1_fates := s5'.eFate
    stage2_combatSet := C
    stage3_combatSpells_terrains := s3.terrains
    stage4_postCombatBoard := friendlyHexType s4
    stage5_endDurations := {
      fDurAt := fun h =>
        if hEx : ∃ w ∈ s5'.fAlive, s5'.fPos w = h then
          some (s5'.fDur (Classical.choose hEx))
        else none
      eDur := s5'.eDur
      blockades := s5'.blockades
      oppManaDrains := s5'.oppManaDrains
      terrainsFinal := s5'.terrains
      ePosFinal := s5'.ePos
    }
    stage6_settlement := {
      discards := ds
      usedManaWell := usedMW
      usedRepeat := (t_pre ++ t_combat ++ t_cspell ++ t_pcb ++ t_end).any
        (fun a => match a with | .castRepeat => true | _ => false)
    }
  }
  refine ⟨D, t_pre, t_combat, t_cspell, t_pcb, t_end, t_settle, s1, s2, s3, s4, s5', s6', ?_,
          by rw [heot_eq]; exact hdom3.trans (hdom2.trans hdom1)⟩
  refine ⟨hex_pre, hex_combat, hex_cspell, hex_pcb,
          fullExec_append (fullExec_append hex_end_b2 hex_end_b1') hex_def', hex_settle',
          hpreF, hpreT, hcombat_act, hcspell_act, hpcb_act, hend_act, hmin2,
          rfl, hds_nc, hds_len', rfl, hleg6',
          hef2', hef3', hef4', rfl, hef_s5_s6.1.symm,
          hcs2, hcs3, rfl,
          fun _ => rfl, fun h => congrFun hft4'.symm h, fun h => congrFun (hft4'.trans hef_s5_s6.2).symm h,
          rfl, rfl, rfl, rfl, fun _ _ => rfl, ?_⟩
  intro h
  have hfEq : s6'.fAlive = s5'.fAlive ∧ s6'.fPos = s5'.fPos ∧ s6'.fType = s5'.fType ∧ s6'.fDur = s5'.fDur := by
    rw [hs6_eq]; exact ⟨rfl, rfl, rfl, rfl⟩
  dsimp only [D, eotSummary, endTurn]
  rw [hft4']
  simp only [friendlyHexType, hfEq.1, hfEq.2.1, hfEq.2.2.1, hfEq.2.2.2]
  by_cases hEx : ∃ w ∈ s5'.fAlive, s5'.fPos w = h
  · simp only [hEx, ↓reduceDIte]
  · simp only [hEx, ↓reduceDIte]

/-- **Clean-Combat Corollary (`pipeline_6stage_clean_combat_no_spawns_or_portals`)**:
Whenever a 6-stage pipeline realization satisfying `Pipeline6Realizes` (which enforces
`Stage2CausallyMinimal`) has no `repeat` in Stages 2–3, no split-movement continuation across
`s3 → t_pcb`, and no causal combat-relay/anchor/slot dependency in `suf ++ t_cspell`, Stage 2
(`t_combat`) contains **ZERO** `spawnUnit`, `castRaiseZombie`, `castPortal`, `castReposition`,
`castRetreat`, `exile`, `castSpawnGrant`, `castLesserSpawn`, or `castFarspawn`! -/
theorem pipeline_6stage_clean_combat_no_spawns_or_portals {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {D : Pipeline6Decl U E H T}
    {t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T)}
    {s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T}
    (hreal : Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6)
    (hrep1 : s1.repeatActive = false)
    (hnoRep : ∀ a ∈ t_combat ++ t_cspell, a ≠ .castRepeat)
    (hnoSplit : ∀ a ∈ t_pcb, ∀ u ∈ activeLastMoverFinset s3, actMovesW a u = false)
    (hnoRelay : ∀ (pref suf : List (FullAct U E S H T)) (p : FullAct U E S H T) (s_p : FullTurnSt U E S H T),
      t_combat = pref ++ [p] ++ suf → FullExec I s1 pref s_p →
      let L4 := suf ++ t_cspell
      (∀ w, (p = .castSpawnGrant w ∨ p = .castLesserSpawn w ∨ p = .castFarspawn w) →
        (∀ a ∈ L4, actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) ∧
        (p = .castSpawnGrant w → ∀ a ∈ L4, actAttacksW a w = false)) ∧
      (∀ w, p = .exile w → ∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∧
      (∀ w h, (p = .castReposition w h ∨ p = .castRetreat w h) →
        ∀ a ∈ L4, actMentionsW a w = false ∧ actTargetsHex a (s_p.fPos w) = false) ∧
      (∀ w₁ w₂, p = .castPortal w₁ w₂ →
        ∀ a ∈ L4, actMentionsW a w₁ = false ∧ actMentionsW a w₂ = false) ∧
      (∀ slot t h anc, p = .spawnUnit slot t h anc →
        ∀ a ∈ L4, actMentionsW a (.inr slot) = false ∧
          actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
      (∀ anc slot h, p = .castRaiseZombie anc slot h →
        ∀ a ∈ L4, actMentionsW a (.inr slot) = false ∧
          actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false)) :
    ∀ a ∈ t_combat,
      match a with
      | .spawnUnit _ _ _ _ | .castRaiseZombie _ _ _ | .castPortal _ _
      | .castReposition _ _ | .castRetreat _ _ | .exile _
      | .castSpawnGrant _ | .castLesserSpawn _ | .castFarspawn _ => False
      | _ => True := by
  intro a ha
  obtain ⟨pref, suf, hEq⟩ := List.append_of_mem ha
  have hEq' : t_combat = pref ++ [a] ++ suf := by simpa [List.append_assoc] using hEq
  have h_c : FullExec I s1 (pref ++ ([a] ++ suf)) s2 := by simpa [hEq', List.append_assoc] using hreal.2.1
  obtain ⟨s_p, hpref, _⟩ := fullExec_split_append h_c
  have hnoRep_pref : ∀ b ∈ pref, b ≠ .castRepeat := fun b hb =>
    hnoRep b (List.mem_append_left _ (by rw [hEq']; exact List.mem_append_left _ (List.mem_append_left _ hb)))
  have hnoRep_L4 : ∀ b ∈ suf ++ t_cspell, b ≠ .castRepeat := fun b hb => by
    rcases List.mem_append.mp hb with h1 | h2
    · exact hnoRep b (List.mem_append_left _ (by rw [hEq']; exact List.mem_append_right _ h1))
    · exact hnoRep b (List.mem_append_right _ h2)
  have hrep_p : s_p.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep1 hnoRep_pref hpref
  have hmin := hreal.2.2.2.2.2.2.2.2.2.2.2.2.1.1 pref suf a s_p hEq' hpref
  have hrel := hnoRelay pref suf a s_p hEq' hpref
  cases a with
  | castSpawnGrant w =>
    exact hmin.1 w (Or.inl rfl) ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, (hrel.1 w (Or.inl rfl)).1 b hb⟩, (hrel.1 w (Or.inl rfl)).2⟩
  | castLesserSpawn w =>
    exact hmin.1 w (Or.inr (Or.inl rfl)) ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, (hrel.1 w (Or.inr (Or.inl rfl))).1 b hb⟩, (hrel.1 w (Or.inr (Or.inl rfl))).2⟩
  | castFarspawn w =>
    exact hmin.1 w (Or.inr (Or.inr rfl)) ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, (hrel.1 w (Or.inr (Or.inr rfl))).1 b hb⟩, (hrel.1 w (Or.inr (Or.inr rfl))).2⟩
  | exile w =>
    exact hmin.2.1 w rfl (hrel.2.1 w rfl)
  | castReposition w h =>
    exact hmin.2.2.1 w h (Or.inl rfl) ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, hrel.2.2.1 w h (Or.inl rfl) b hb⟩⟩
  | castRetreat w h =>
    exact hmin.2.2.1 w h (Or.inr rfl) ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, hrel.2.2.1 w h (Or.inr rfl) b hb⟩⟩
  | castPortal w₁ w₂ =>
    exact hmin.2.2.2.1 w₁ w₂ rfl ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, hrel.2.2.2.1 w₁ w₂ rfl b hb⟩⟩
  | spawnUnit slot t h anc =>
    exact hmin.2.2.2.2.1 slot t h anc rfl ⟨hrel.2.2.2.2.1 slot t h anc rfl, hnoSplit⟩
  | castRaiseZombie anc slot h =>
    exact hmin.2.2.2.2.2.1 anc slot h rfl ⟨hrep_p, fun b hb => ⟨hnoRep_L4 b hb, hrel.2.2.2.2.2 anc slot h rfl b hb⟩, hnoSplit⟩
  | _ => trivial

/-- **Pareto-Minimal 6-Stage Completeness Corollary (`pipeline_6stage_pareto_dominance_complete`)**:
Combines Theorem 5 (`pipeline_6stage_dominance_complete`) with Theorem 4b
(`card_settlement_fullExec_dominance_complete`): for ANY finite nonempty set `S_cand` of
legal 6-stage pipeline realizations achieving the same board state as an operational turn `T`
(containing the canonical 6-stage realization of `T`), there exists a **Pareto-minimal**
settlement `(h*, m*) ∈ ParetoMin S_cand` whose legal 6-stage execution **dominates** `T`! -/
theorem pipeline_6stage_pareto_dominance_complete {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {T_acts : List (FullAct U E S H T)} {s_end : FullTurnSt U E S H T}
    (_hexec : FullExec I (initSt I) T_acts s_end)
    (_hlegal : LegalEndTurn s_end)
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
      r0 ∈ C_econ ∧ s6.hand = I.initHand - r0.spent ∧ s6.mana = I.initMana + r0.manaDelta) :
    ∃ r ∈ ParetoMin C_econ,
      ∃ (D : Pipeline6Decl U E H T)
        (t_pre t_combat t_cspell t_pcb t_end t_settle : List (FullAct U E S H T))
        (s1 s2 s3 s4 s5 s6 : FullTurnSt U E S H T),
        Pipeline6Realizes I D t_pre t_combat t_cspell t_pcb t_end t_settle s1 s2 s3 s4 s5 s6 ∧
        s6.hand = I.initHand - r.spent ∧ s6.mana = I.initMana + r.manaDelta ∧
        Dominates (eotSummary I s6) (eotSummary I s_end) := by
  obtain ⟨r0, D0, tp0, tc0, tcs0, tpcb0, te0, ts0, s10, s20, s30, s40, s50, s60, hR0, hdom0, hmem0, hh0, _⟩ := hMem
  obtain ⟨r, hrP, hrD⟩ := pareto_min_dominates C_econ r0 hmem0
  obtain ⟨D, tp, tc, tcs, tpcb, te, ts, s1, s2, s3, s4, s5, s6, hR, hbeq, hh, hm⟩ :=
    hReal r (Finset.mem_filter.mp hrP).1
  refine ⟨r, hrP, D, tp, tc, tcs, tpcb, te, ts, s1, s2, s3, s4, s5, s6, hR, hh, hm, ?_⟩
  obtain ⟨hfAt, hef, hep, hed, hter, hblk, hdr, hnw, hre, hso⟩ := hbeq
  have hhand_le : (eotSummary I s60).hand ≤ (eotSummary I s6).hand := by
    have hle_raw : s60.hand ≤ s6.hand := by
      rw [Multiset.le_iff_count]; intro sp
      rw [hh, hh0, Multiset.count_sub, Multiset.count_sub]
      have hle := Multiset.le_iff_count.mp hrD.1 sp; omega
    simpa [eotSummary, endTurn] using hle_raw
  exact ⟨hfAt, hef, hep, hed, hter, hblk, hdr, hnw,
         le_trans hdom0.2.2.2.2.2.2.2.2.1 hhand_le,
         le_of_eq hre.symm, le_of_eq hso.symm⟩

/-! ## Section 8: Global Machine-Checked Necessity Witnesses for Edge-Case Hooks (a)–(f2)

Each theorem below constructs a concrete finite board instance `I_h` under **strict `game.py` rules**
(`allowCycles := false`, `initMana := 0`), exhibits a legal operational turn
`FullExec I_h (initSt I_h) T s_end` with `LegalEndTurn s_end`, AND proves a **global trace-level
impossibility theorem**: for **EVERY** legal operational trace `T'` obeying the hook-omitted
restriction (`FullExec I_h (initSt I_h) T' s'` with `LegalEndTurn s'`),
`¬ Dominates (eotSummary I_h s') (eotSummary I_h s_end)`! -/

-- Fast reusable lemma: `.attack` preserves `hand`, `fAlive`, `fPos`, `fType`, `ePos`, `terrains`,
-- `blockades`, `wingClip`, and zero `fMoveRem`!
private theorem attack_preserves_fields {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (w : FUnit U S) (e : E) (fa : ℕ) :
    (apply I s (.attack w e fa)).hand = s.hand ∧
    (apply I s (.attack w e fa)).fAlive = s.fAlive ∧
    (apply I s (.attack w e fa)).fPos = s.fPos ∧
    (apply I s (.attack w e fa)).fType = s.fType ∧
    (apply I s (.attack w e fa)).ePos = s.ePos ∧
    (apply I s (.attack w e fa)).terrains = s.terrains ∧
    (apply I s (.attack w e fa)).blockades = s.blockades ∧
    (∀ e', ((apply I s (.attack w e fa)).eDur e').wingClip = (s.eDur e').wingClip) ∧
    (∀ u, s.fMoveRem u = 0 → (apply I s (.attack w e fa)).fMoveRem u = 0) := by
  have hna : ∀ (sb : FullTurnSt U E S H T) (u : FUnit U S),
      (noteAction sb u).hand = sb.hand ∧ (noteAction sb u).fAlive = sb.fAlive ∧
      (noteAction sb u).fPos = sb.fPos ∧ (noteAction sb u).fType = sb.fType ∧
      (noteAction sb u).ePos = sb.ePos ∧ (noteAction sb u).terrains = sb.terrains ∧
      (noteAction sb u).blockades = sb.blockades ∧
      (∀ e', ((noteAction sb u).eDur e').wingClip = (sb.eDur e').wingClip) ∧
      (∀ v, sb.fMoveRem v = 0 → (noteAction sb u).fMoveRem v = 0) := by
    intro sb u; unfold noteAction
    cases sb.lastMover with
    | none => exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ h => h⟩
    | some prev =>
      dsimp only; split_ifs
      · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun v hv => ?_⟩
        by_cases hvp : v = prev
        · subst hvp; simp
        · simp [Function.update_of_ne hvp, hv]
      · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ h => h⟩
  have hkc : ∀ (sb : FullTurnSt U E S H T) (e' : E),
      (applyKillCore I sb e').hand = sb.hand ∧ (applyKillCore I sb e').fAlive = sb.fAlive ∧
      (applyKillCore I sb e').fPos = sb.fPos ∧ (applyKillCore I sb e').fType = sb.fType ∧
      (applyKillCore I sb e').ePos = sb.ePos ∧ (applyKillCore I sb e').terrains = sb.terrains ∧
      (applyKillCore I sb e').blockades = sb.blockades ∧
      (∀ e'', ((applyKillCore I sb e').eDur e'').wingClip = (sb.eDur e'').wingClip) ∧
      (applyKillCore I sb e').fMoveRem = sb.fMoveRem := by
    intro sb e'; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
  have hke : ∀ (sb : FullTurnSt U E S H T) (e' : E),
      (applyKillEnemy I sb e').hand = sb.hand ∧ (applyKillEnemy I sb e').fAlive = sb.fAlive ∧
      (applyKillEnemy I sb e').fPos = sb.fPos ∧ (applyKillEnemy I sb e').fType = sb.fType ∧
      (applyKillEnemy I sb e').ePos = sb.ePos ∧ (applyKillEnemy I sb e').terrains = sb.terrains ∧
      (applyKillEnemy I sb e').blockades = sb.blockades ∧
      (∀ e'', ((applyKillEnemy I sb e').eDur e'').wingClip = (sb.eDur e'').wingClip) ∧
      (applyKillEnemy I sb e').fMoveRem = sb.fMoveRem := by
    intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
    · have h := hkc { sb with eSoulCatcher := sb.eSoulCatcher.erase e',
                              eDur := Function.update sb.eDur e' { sb.eDur e' with impendingDoom := false } } e'
      refine ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, fun e'' => ?_, h.2.2.2.2.2.2.2.2⟩
      rw [h.2.2.2.2.2.2.2.1 e'']
      by_cases hEq : e'' = e'
      · subst hEq; simp
      · simp [Function.update_of_ne hEq]
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
    · exact hkc _ e'
  have hdm : ∀ (sb : FullTurnSt U E S H T) (e' : E) (d : ℕ),
      (applyDirectDmg I sb e' d).hand = sb.hand ∧ (applyDirectDmg I sb e' d).fAlive = sb.fAlive ∧
      (applyDirectDmg I sb e' d).fPos = sb.fPos ∧ (applyDirectDmg I sb e' d).fType = sb.fType ∧
      (applyDirectDmg I sb e' d).ePos = sb.ePos ∧ (applyDirectDmg I sb e' d).terrains = sb.terrains ∧
      (applyDirectDmg I sb e' d).blockades = sb.blockades ∧
      (∀ e'', ((applyDirectDmg I sb e' d).eDur e'').wingClip = (sb.eDur e'').wingClip) ∧
      (applyDirectDmg I sb e' d).fMoveRem = sb.fMoveRem := by
    intro sb e' d; unfold applyDirectDmg; dsimp only; split_ifs
    · exact hke _ e'
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
  have hun : ∀ (sb : FullTurnSt U E S H T) (e' : E) (p : ℕ),
      (applyUnsummonEnemy I sb e' p).hand = sb.hand ∧ (applyUnsummonEnemy I sb e' p).fAlive = sb.fAlive ∧
      (applyUnsummonEnemy I sb e' p).fPos = sb.fPos ∧ (applyUnsummonEnemy I sb e' p).fType = sb.fType ∧
      (applyUnsummonEnemy I sb e' p).ePos = sb.ePos ∧ (applyUnsummonEnemy I sb e' p).terrains = sb.terrains ∧
      (applyUnsummonEnemy I sb e' p).blockades = sb.blockades ∧
      (∀ e'', ((applyUnsummonEnemy I sb e' p).eDur e'').wingClip = (sb.eDur e'').wingClip) ∧
      (applyUnsummonEnemy I sb e' p).fMoveRem = sb.fMoveRem := by
    intro sb e' p; unfold applyUnsummonEnemy; dsimp only; split_ifs
    · exact hdm _ e' _
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
    · have h := hke { sb with eDur := Function.update sb.eDur e' { sb.eDur e' with impendingDoom := false } } e'
      refine ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, fun e'' => ?_, h.2.2.2.2.2.2.2.2⟩
      rw [h.2.2.2.2.2.2.2.1 e'']
      by_cases hEq : e'' = e'
      · subst hEq; simp
      · simp [Function.update_of_ne hEq]
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ => rfl, rfl⟩
  have hcs : ∀ (sb : FullTurnSt U E S H T) (w' : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool),
      (applyCombatStrike I sb w' e' d isSt).hand = sb.hand ∧ (applyCombatStrike I sb w' e' d isSt).fAlive = sb.fAlive ∧
      (applyCombatStrike I sb w' e' d isSt).fPos = sb.fPos ∧ (applyCombatStrike I sb w' e' d isSt).fType = sb.fType ∧
      (applyCombatStrike I sb w' e' d isSt).ePos = sb.ePos ∧ (applyCombatStrike I sb w' e' d isSt).terrains = sb.terrains ∧
      (applyCombatStrike I sb w' e' d isSt).blockades = sb.blockades ∧
      (∀ e'', ((applyCombatStrike I sb w' e' d isSt).eDur e'').wingClip = (sb.eDur e'').wingClip) ∧
      (∀ v, sb.fMoveRem v = 0 → (applyCombatStrike I sb w' e' d isSt).fMoveRem v = 0) := by
    intro sb w' e' d isSt; unfold applyCombatStrike; dsimp only
    let sN := noteAction sb w'
    let hasCrit : Bool := decide (0 < sN.eCrit e')
    let s0 : FullTurnSt U E S H T := { sN with
      fAttacked := insert w' sN.fAttacked
      fLastTarget := Function.update sN.fLastTarget w' (some e')
      eCrit := if hasCrit then Function.update sN.eCrit e' (sN.eCrit e' - 1) else sN.eCrit }
    have h0 := hna sb w'
    by_cases hA : e' ∈ (noteAction sb w').eAbsorb
    · simp only [hA, ↓reduceIte]; exact h0
    · simp only [hA, ↓reduceIte]
      cases isSt
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have h1 := hdm s0 e' (if hasCrit then 2 * d else d)
        exact ⟨h1.1.trans h0.1, h1.2.1.trans h0.2.1, h1.2.2.1.trans h0.2.2.1, h1.2.2.2.1.trans h0.2.2.2.1,
               h1.2.2.2.2.1.trans h0.2.2.2.2.1, h1.2.2.2.2.2.1.trans h0.2.2.2.2.2.1,
               h1.2.2.2.2.2.2.1.trans h0.2.2.2.2.2.2.1, fun e'' => (h1.2.2.2.2.2.2.2.1 e'').trans (h0.2.2.2.2.2.2.2.1 e''),
               fun v hv => (congrFun h1.2.2.2.2.2.2.2.2 v).trans (h0.2.2.2.2.2.2.2.2 v hv)⟩
      · simp only [↓reduceIte]
        have h1 := hun s0 e' (if hasCrit then 2 else 1)
        exact ⟨h1.1.trans h0.1, h1.2.1.trans h0.2.1, h1.2.2.1.trans h0.2.2.1, h1.2.2.2.1.trans h0.2.2.2.1,
               h1.2.2.2.2.1.trans h0.2.2.2.2.1, h1.2.2.2.2.2.1.trans h0.2.2.2.2.2.1,
               h1.2.2.2.2.2.2.1.trans h0.2.2.2.2.2.2.1, fun e'' => (h1.2.2.2.2.2.2.2.1 e'').trans (h0.2.2.2.2.2.2.2.1 e''),
               fun v hv => (congrFun h1.2.2.2.2.2.2.2.2 v).trans (h0.2.2.2.2.2.2.2.2 v hv)⟩
  simp only [apply]; split_ifs
  · exact hcs _ w e 1 true
  · exact hcs _ w e fa false
  · exact hcs _ w e _ false

private def actSpellId {U E S H T : Type} : FullAct U E S H T → Option SpellId
  | .move _ _ _ | .moveCycle _ _ | .attack _ _ _ | .exile _ | .spawnUnit _ _ _ _ | .discard _ => none
  | .castFester _ => some .fester
  | .castDismember _ => some .dismember
  | .castUnsummon _ => some .unsummon
  | .castCriticalHit _ => some .critical_hit
  | .castCleave _ _ => some .cleave
  | .castSunder _ _ => some .sunder
  | .castIntoTheVoid _ _ => some .into_the_void
  | .castUnholyMight _ _ => some .unholy_might
  | .castStumble _ _ => some .stumble
  | .castDoubleStumble _ _ => some .double_stumble
  | .castForceBack _ _ => some .force_back
  | .castWildCardDmg _ | .castWildCardUnsummon _ | .castWildCardMove _ _ => some .wild_card
  | .castTrap _ _ => some .trap
  | .castImpendingDoom _ => some .impending_doom
  | .castNormalize _ => some .normalize
  | .castTerrain τ _ _ => some τ.spellId
  | .castTerraformFriendly _ _ _ | .castTerraformEnemy _ _ _ => some .terraform
  | .castReposition _ _ => some .reposition
  | .castPortal _ _ => some .portal
  | .castRetreat _ _ => some .retreat
  | .castSpawnGrant _ => some .spawn
  | .castLesserSpawn _ => some .lesser_spawn
  | .castFarspawn _ => some .farspawn
  | .castRaiseZombie _ _ _ => some .raise_zombie
  | .castShield _ => some .shield
  | .castProtection _ => some .protection
  | .castPersistent _ => some .persistent
  | .castWeaken _ => some .weaken
  | .castNerf _ => some .nerf
  | .castRayOfEnfeeblement _ => some .ray_of_enfeeblement
  | .castFreezeRay _ => some .freeze_ray
  | .castLumbering _ => some .lumbering
  | .castShackle _ => some .shackle
  | .castWingClip _ => some .wing_clip
  | .castDrain => some .drain
  | .castTaunt _ => some .taunt
  | .castSticky _ => some .sticky
  | .castAbsorb _ => some .absorb
  | .castUndying _ => some .undying
  | .castSoulCatcher _ => some .soul_catcher
  | .castBlockade _ _ => some .blockade
  | .castManaWell => some .mana_well
  | .castRepeat => some .repeat

private theorem enabled_spell_mem_hand {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (a : FullAct U E S H T)
    (sp : SpellId) (hen : enabled I s a) (hsp : actSpellId a = some sp) :
    sp ∈ s.hand := by
  cases a with
  | move _ _ _ | moveCycle _ _ | attack _ _ _ | exile _ | spawnUnit _ _ _ _ | discard _ => cases hsp
  | castFester _ | castDismember _ | castUnsummon _ | castWildCardDmg _ | castWildCardUnsummon _ =>
    cases hsp; exact hen.2.2.2.1
  | castCriticalHit _ | castWeaken _ | castNerf _ | castRayOfEnfeeblement _ | castFreezeRay _
  | castLumbering _ | castShackle _ | castSpawnGrant _ | castShield _ | castProtection _ | castPersistent _ =>
    cases hsp; exact hen.2.2.1
  | castCleave _ _ | castSunder _ _ | castIntoTheVoid _ _ | castUnholyMight _ _ =>
    cases hsp; exact hen.2.2.2.2.2.2.2.2.2.2.2.1
  | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _ | castRetreat _ _ =>
    cases hsp; exact hen.2.2.2.2.2.2.1
  | castTerraformEnemy _ _ _ | castFarspawn _
  | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ | castSoulCatcher _ =>
    cases hsp; exact hen.2.2.2.1
  | castTrap _ _ | castImpendingDoom _ | castWingClip _ | castTerrain _ _ _ | castTerraformFriendly _ _ _ | castLesserSpawn _ =>
    cases hsp; exact hen.2.2.2.2.1
  | castNormalize _ | castDrain | castManaWell | castRepeat =>
    cases hsp; exact hen.1
  | castReposition _ _ | castBlockade _ _ =>
    cases hsp; exact hen.2.2.2.2.2.1
  | castPortal _ _ | castRaiseZombie _ _ _ =>
    cases hsp; exact hen.2.2.2.2.2.2.2.1

/-- Helper basic minion stats constructor for finite necessity witnesses. -/
def wMinion (def_ spd atk : ℕ) : UnitStats :=
  { defense := def_, speed := spd, attack := atk, range := 1 }

/-! ### Hook (a): Combat-relay survival via `reposition` / `retreat` -/

/-- Y-shaped 4-hex graph: center `1` adjacent to leaves `0`, `2`, `3`; leaves mutually non-adjacent. -/
def adjY4 (h₁ h₂ : Fin 4) : Bool :=
  (h₁ == 1 && h₂ != 1) || (h₂ == 1 && h₁ != 1)

def hookAInst : FullTurnInst (Fin 2) Unit Empty (Fin 4) (Fin 2) where
  defaultHex := 0
  adj := adjY4
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := {1}
  incomePerGraveyard := 1
  typeStats := fun t => if t == 0 then wMinion 2 1 1 else wMinion 2 1 0
  zombieType := 1
  inRange := fun _ h₁ h₂ => adjY4 h₁ h₂
  orig := fun u => if u == 0 then 0 else 3
  orig_inj := by decide
  uType := fun u => u
  eh := fun _ => 2
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => 1
  eHp := fun _ => 1
  eHp_pos := by decide
  initHand := {.retreat}
  initReinf := 0
  initMana := 0
  allowCycles := false

set_option maxHeartbeats 400000 in
/-- **Global Necessity Witness (a) (`hook_a_necessary_combat_relay_survival`)**:
Friendly attacker `u = 0` walks `0 → 1`, kills enemy `e` at `2`, `retreat`s `1 → 0` (surviving!),
and non-attacker `v = 1` walks `3 → 1` (occupying graveyard `1`).
**Global impossibility**: NO legal operational trace `T'` without `.castRetreat`/`.castReposition`
can dominate `eotSummary hookAInst s_end`! -/
theorem hook_a_necessary_combat_relay_survival :
    ∃ (T : List (FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2)))
      (s_end : FullTurnSt (Fin 2) Unit Empty (Fin 4) (Fin 2)),
      FullExec hookAInst (initSt hookAInst) T s_end ∧
      LegalEndTurn s_end ∧
      ∀ (T' : List (FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2)))
        (s' : FullTurnSt (Fin 2) Unit Empty (Fin 4) (Fin 2)),
        FullExec hookAInst (initSt hookAInst) T' s' →
        LegalEndTurn s' →
        (∀ a ∈ T', match a with | .castRetreat _ _ | .castReposition _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookAInst s') (eotSummary hookAInst s_end) := by
  let a1 : FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2) := .move (.inl 0) 1 1
  let a2 : FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2) := .attack (.inl 0) () 1
  let a3 : FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2) := .castRetreat (.inl 0) 0
  let a4 : FullAct (Fin 2) Unit Empty (Fin 4) (Fin 2) := .move (.inl 1) 1 1
  let s0 := initSt hookAInst
  let s1 := apply hookAInst s0 a1
  let s2 := apply hookAInst s1 a2
  let s3 := apply hookAInst s2 a3
  let s4 := apply hookAInst s3 a4
  have hen1 : enabled hookAInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt],
            by rintro ⟨_, e, _, hst, _⟩; simp [s0, initSt, hookAInst] at hst,
            by simp [s0, initSt, hookAInst, wMinion], ?_, ?_⟩
    · exact .step (by decide) ⟨by simp [s0, initSt, hookAInst], by simp [hookAInst], by simp [s0, initSt, hookAInst]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s0, initSt, hookAInst] at hm)
        (.refl 0 1)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · simp [s0, initSt] at hw
        rcases hw with rfl | rfl <;> simp [s0, initSt, hookAInst] at hpos
      · simp [s0, initSt, hookAInst] at hpos
  have hen2 : enabled hookAInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookAInst, wMinion],
            by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookAInst, wMinion] at h,
            by simp [s1, s0, a1, apply, noteAction, initSt, hookAInst, adjY4],
            by rintro _ ⟨e', _, ht, _⟩; simp [s1, s0, a1, apply, noteAction, initSt, hookAInst] at ht⟩
  have hen3 : enabled hookAInst s2 a3 := by
    refine ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [fIsMinion, s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion, adjY4],
            ?_,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
             by simp [hookAInst],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]⟩,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, hke, _⟩)
    · simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hw hpos
      rcases hw with rfl | rfl <;> simp at hpos
    · simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hke
  have hen4 : enabled hookAInst s3 a4 := by
    refine ⟨by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            by rintro ⟨_, e, _, hst, _⟩; simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hst,
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
            ?_, ?_⟩
    · have hp : s3.fPos (.inl 1) = 3 := by
        simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]
      rw [hp]
      exact .step (by decide)
        ⟨by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion],
         by simp [hookAInst],
         by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hm)
        (.refl 0 1)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, hke, _⟩)
      · simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hw hpos
        rcases hw with rfl | rfl <;> simp at hpos
      · simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion] at hke
  have hexec : FullExec hookAInst s0 [a1, a2, a3, a4] s4 :=
    .cons hen1 (.cons hen2 (.cons hen3 (.cons hen4 (.nil s4))))
  have hleg : LegalEndTurn s4 := by
    unfold LegalEndTurn
    simp [s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]
  have hs4_pos0 : Sum.inl (0 : Fin 2) ∈ s4.fAlive ∧ s4.fPos (.inl 0) = 0 ∧ s4.fType (.inl 0) = 0 := by
    simp [s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]
  have hs4_pos1 : Sum.inl (1 : Fin 2) ∈ s4.fAlive ∧ s4.fPos (.inl 1) = 1 ∧ s4.fType (.inl 1) = 1 := by
    simp [s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]
  have hs4_fate : (eotSummary hookAInst s4).enemyFate () = .kill := by
    simp [eotSummary, endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, initSt, hookAInst, fStats, effectiveFriendlyStats, wMinion]
  have hs4_fAt0 : ∃ d, (eotSummary hookAInst s4).friendlyAt 0 = some (0, d) := by
    have hEx : ∃ w ∈ (endTurn hookAInst s4).fAlive, (endTurn hookAInst s4).fPos w = 0 :=
      ⟨.inl 0, hs4_pos0.1, hs4_pos0.2.1⟩
    refine ⟨(endTurn hookAInst s4).fDur (Classical.choose hEx), ?_⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq, and_true]
    have hspec := Classical.choose_spec hEx
    rcases hch : Classical.choose hEx with u | e
    · rw [hch] at hspec; fin_cases u
      · exact hs4_pos0.2.2
      · exfalso; have := hspec.2; simp [endTurn, hs4_pos1.2.1] at this
    · exact Empty.elim e
  have hs4_fAt1 : ∃ d, (eotSummary hookAInst s4).friendlyAt 1 = some (1, d) := by
    have hEx : ∃ w ∈ (endTurn hookAInst s4).fAlive, (endTurn hookAInst s4).fPos w = 1 :=
      ⟨.inl 1, hs4_pos1.1, hs4_pos1.2.1⟩
    refine ⟨(endTurn hookAInst s4).fDur (Classical.choose hEx), ?_⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq, and_true]
    have hspec := Classical.choose_spec hEx
    rcases hch : Classical.choose hEx with u | e
    · rw [hch] at hspec; fin_cases u
      · exfalso; have := hspec.2; simp [endTurn, hs4_pos0.2.1] at this
      · exact hs4_pos1.2.2
    · exact Empty.elim e
  refine ⟨[a1, a2, a3, a4], s4, hexec, hleg, ?_⟩
  intro T' s' hex' _ hnoA hdom
  -- Global trace invariant on ANY `NoHookA` execution from `initSt hookAInst`:
  have hinv : ∀ {sa sb : FullTurnSt (Fin 2) Unit Empty (Fin 4) (Fin 2)} {ls : List _},
      FullExec hookAInst sa ls sb →
      (∀ a ∈ ls, match a with | .castRetreat _ _ | .castReposition _ _ => False | _ => True) →
      (sa.hand ≤ {.retreat} ∧ sa.ePos () = 2 ∧
       (∀ u : Fin 2, sa.fType (.inl u) = u) ∧
       (∀ w₁ ∈ sa.fAlive, ∀ w₂ ∈ sa.fAlive, sa.fPos w₁ = sa.fPos w₂ → w₁ = w₂) ∧
       ((sa.fPos (.inl 0) = 0 ∧ sa.fMoveRem (.inl 0) ≤ 1 ∧ sa.eFate () = .keep) ∨
        (sa.fPos (.inl 0) = 1 ∧ sa.fMoveRem (.inl 0) = 0) ∨
        Sum.inl (0 : Fin 2) ∉ sa.fAlive)) →
      (sb.hand ≤ {.retreat} ∧ sb.ePos () = 2 ∧
       (∀ u : Fin 2, sb.fType (.inl u) = u) ∧
       (∀ w₁ ∈ sb.fAlive, ∀ w₂ ∈ sb.fAlive, sb.fPos w₁ = sb.fPos w₂ → w₁ = w₂) ∧
       ((sb.fPos (.inl 0) = 0 ∧ sb.fMoveRem (.inl 0) ≤ 1 ∧ sb.eFate () = .keep) ∨
        (sb.fPos (.inl 0) = 1 ∧ sb.fMoveRem (.inl 0) = 0) ∨
        Sum.inl (0 : Fin 2) ∉ sb.fAlive)) := by
    intro sa sb ls hls
    induction hls with
    | nil _ => intro _ h; exact h
    | @cons s _ a tl hen _ ih =>
      intro hcl ⟨hh, hep, hty, hwf, hdisj⟩
      apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
      have ha_noA := hcl a List.mem_cons_self
      have hnoSpell : ∀ sp, sp ≠ .retreat → sp ∉ s.hand := by
        intro sp hne hm; have h1 := Multiset.subset_of_le hh hm; simp [hne] at h1
      cases a with
      | move w h steps =>
        obtain ⟨hwA, _, _, _, _, hstLe, hwp, hunocc⟩ := hen
        have hwf' : ∀ w₁ ∈ (apply hookAInst s (.move w h steps)).fAlive,
            ∀ w₂ ∈ (apply hookAInst s (.move w h steps)).fAlive,
            (apply hookAInst s (.move w h steps)).fPos w₁ = (apply hookAInst s (.move w h steps)).fPos w₂ → w₁ = w₂ := by
          intro w₁ hw₁ w₂ hw₂ hp
          have hna := noteAction_board_eq s w
          simp only [apply, hna.1, hna.2.1] at hw₁ hw₂ hp
          by_cases h1 : w₁ = w <;> by_cases h2 : w₂ = w
          · exact h1.trans h2.symm
          · subst h1; simp only [Function.update_self, Function.update_of_ne h2] at hp
            exact absurd (Or.inl ⟨w₂, hw₂, hp.symm⟩) hunocc
          · subst h2; simp only [Function.update_self, Function.update_of_ne h1] at hp
            exact absurd (Or.inl ⟨w₁, hw₁, hp⟩) hunocc
          · simp only [Function.update_of_ne h1, Function.update_of_ne h2] at hp
            exact hwf w₁ hw₁ w₂ hw₂ hp
        have hna := noteAction_board_eq s w
        refine ⟨by simp only [apply, noteAction_hand]; exact hh,
                by simpa [apply, hna.2.2.2.2.2.2.2.2.1] using hep,
                fun u => by simpa [apply, hna.2.2.1] using hty u, hwf', ?_⟩
        rcases w with u | e
        · fin_cases u
          · change Sum.inl (0 : Fin 2) ∈ s.fAlive at hwA
            change steps ≤ s.fMoveRem (.inl 0) at hstLe
            change WalkPath hookAInst.adj (fStats hookAInst s (.inl 0)) hookAInst.water s.terrains s.blockades (enemyHexes s) steps (s.fPos (.inl 0)) h at hwp
            rcases hdisj with ⟨hp0, hm0, hf0⟩ | ⟨hp1, hm1⟩ | hdead
            · rw [hp0] at hwp
              cases steps with
              | zero =>
                have heq := walkPath_zero_eq hwp; subst heq
                exact absurd (Or.inl ⟨.inl 0, hwA, hp0⟩) hunocc
              | succ k =>
                have hk0 : k = 0 := by omega
                subst hk0
                cases hwp with
                | refl _ _ => exact absurd (Or.inl ⟨.inl 0, hwA, hp0⟩) hunocc
                | @step _ _ h2 _ hadj _ _ hrest =>
                  have heq := walkPath_zero_eq hrest; subst heq
                  have h2_eq : h2 = 1 := by (fin_cases h2 <;> simp [hookAInst, adjY4] at hadj); rfl
                  subst h2_eq
                  right; left
                  have hmr_le : (noteAction s (.inl 0)).fMoveRem (.inl 0) ≤ 1 := by
                    unfold noteAction
                    cases s.lastMover with
                    | none => exact hm0
                    | some prev =>
                      dsimp only; split_ifs
                      · by_cases hEq : Sum.inl (0 : Fin 2) = prev
                        · subst hEq; simp
                        · simp [Function.update_of_ne hEq, hm0]
                      · exact hm0
                  exact ⟨by simp [apply], by simp [apply]; omega⟩
            · have hst0 : steps = 0 := by omega
              subst hst0; have heq := walkPath_zero_eq hwp; subst heq
              exact absurd (Or.inl ⟨.inl 0, hwA, rfl⟩) hunocc
            · exact absurd hwA hdead
          · dsimp only at hwA hstLe hwp ⊢
            rcases hdisj with ⟨hp0, hm0, hf0⟩ | ⟨hp1, hm1⟩ | hdead
            · left
              have hmr : (noteAction s (.inl 1)).fMoveRem (.inl 0) ≤ 1 := by
                unfold noteAction
                cases s.lastMover with
                | none => exact hm0
                | some prev =>
                  dsimp only; split_ifs
                  · by_cases hEq : Sum.inl (0 : Fin 2) = prev
                    · subst hEq; simp
                    · simp [Function.update_of_ne hEq, hm0]
                  · exact hm0
              exact ⟨by simp [apply, hp0], by simp [apply]; exact hmr, by simp [apply, hf0]⟩
            · right; left
              have hmr : (noteAction s (.inl 1)).fMoveRem (.inl 0) = 0 := by
                unfold noteAction
                cases s.lastMover with
                | none => exact hm1
                | some prev =>
                  dsimp only; split_ifs
                  · by_cases hEq : Sum.inl (0 : Fin 2) = prev
                    · subst hEq; simp
                    · simp [Function.update_of_ne hEq, hm1]
                  · exact hm1
              exact ⟨by simp [apply, hp1], by simp [apply]; exact hmr⟩
            · right; right; simpa [apply, hna.1] using hdead
        · exact Empty.elim e
      | moveCycle _ _ => exact absurd hen.1 (by decide)
      | attack w e fa =>
        cases e
        rcases w with u | e'
        · fin_cases u
          · rcases hdisj with ⟨hp0, _, _⟩ | ⟨hp1, hm1⟩ | hdead
            · exfalso; have hr := hen.2.2.2.2.2.2.1
              change hookAInst.inRange (fStats hookAInst s (.inl 0)) (s.fPos (.inl 0)) (s.ePos ()) = true at hr
              rw [hp0, hep] at hr; simp [hookAInst, adjY4] at hr
            · have hat := attack_preserves_fields hookAInst s (.inl 0) () fa
              exact ⟨hat.1.symm ▸ hh, hat.2.2.2.2.1.symm ▸ hep, fun u' => (congrFun hat.2.2.2.1 (.inl u')).trans (hty u'),
                     fun w₁ hw₁ w₂ hw₂ hp => hwf w₁ (hat.2.1 ▸ hw₁) w₂ (hat.2.1 ▸ hw₂) (by rw [← hat.2.2.1]; exact hp),
                     Or.inr (Or.inl ⟨(congrFun hat.2.2.1 (.inl 0)).trans hp1, hat.2.2.2.2.2.2.2.2 (.inl 0) hm1⟩)⟩
            · exact absurd hen.1 hdead
          · exfalso; have hst := hen.2.2.1
            simp [fStats, effectiveFriendlyStats, hty 1, hookAInst, wMinion] at hst
        · exact Empty.elim e'
      | exile w =>
        refine ⟨hh, hep, hty, fun w₁ hw₁ w₂ hw₂ hp => hwf w₁ (Finset.mem_of_mem_erase hw₁) w₂ (Finset.mem_of_mem_erase hw₂) hp, ?_⟩
        by_cases h0 : w = .inl 0
        · subst h0; exact Or.inr (Or.inr (by simp [apply]))
        · rcases hdisj with h | h | h
          · exact Or.inl h
          · exact Or.inr (Or.inl h)
          · exact Or.inr (Or.inr (fun hm => h (Finset.mem_of_mem_erase hm)))
      | spawnUnit slot _ _ _ => exact Empty.elim slot
      | castRaiseZombie _ slot _ => exact Empty.elim slot
      | discard sp =>
        have hnc := hen.2; have h1 := Multiset.subset_of_le hh hen.1
        simp only [Multiset.mem_singleton] at h1; subst h1; simp [SpellId.isCantrip] at hnc
      | castRetreat _ _ | castReposition _ _ => exact absurd ha_noA id
      | castTerrain τ _ _ =>
        exact absurd (enabled_spell_mem_hand hookAInst s _ τ.spellId hen rfl) (hnoSpell τ.spellId (by cases τ <;> decide))
      | _ => exact absurd (enabled_spell_mem_hand hookAInst s _ _ hen rfl) (hnoSpell _ (by decide))
  obtain ⟨_, _, hty', hwf', hdisj'⟩ := hinv hex' hnoA
    ⟨le_rfl, rfl, fun _ => rfl,
     fun w₁ hw₁ w₂ hw₂ hp => by
       rcases w₁ with u₁ | e₁; rcases w₂ with u₂ | e₂
       · fin_cases u₁ <;> fin_cases u₂ <;> simp [initSt, hookAInst] at hp ⊢
       · exact Empty.elim e₂
       · exact Empty.elim e₁,
     Or.inl ⟨rfl, le_rfl, rfl⟩⟩
  have hAt := hdom.1
  have hFateEq := congrFun hdom.2.1 ()
  rw [hs4_fate] at hFateEq
  rcases hdisj' with ⟨_, _, hkeep⟩ | ⟨h0At1, _⟩ | h0Dead
  · simp [eotSummary, endTurn, hkeep] at hFateEq
  · by_cases h0Alive : Sum.inl (0 : Fin 2) ∈ s'.fAlive
    · obtain ⟨d1, hd1⟩ := hs4_fAt1
      have hEq1 := congrFun hAt 1; rw [hd1] at hEq1
      have hEx' : ∃ w ∈ (endTurn hookAInst s').fAlive, (endTurn hookAInst s').fPos w = 1 :=
        ⟨.inl 0, h0Alive, h0At1⟩
      simp only [eotSummary, hEx', ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at hEq1
      have huniq : Classical.choose hEx' = .inl 0 :=
        hwf' _ (Classical.choose_spec hEx').1 (.inl 0) h0Alive ((Classical.choose_spec hEx').2.trans h0At1.symm)
      have hty0 : s'.fType (Classical.choose hEx') = 0 := by rw [huniq]; exact hty' 0
      have : (0 : Fin 2) = 1 := hty0.symm.trans hEq1.1
      omega
    · obtain ⟨d0, hd0⟩ := hs4_fAt0
      obtain ⟨d1, hd1⟩ := hs4_fAt1
      have hEq0 := congrFun hAt 0; rw [hd0] at hEq0
      have hEq1 := congrFun hAt 1; rw [hd1] at hEq1
      have hEx0 : ∃ w ∈ s'.fAlive, s'.fPos w = 0 := by by_contra hno; simp [eotSummary, endTurn, hno] at hEq0
      have hEx1 : ∃ w ∈ s'.fAlive, s'.fPos w = 1 := by by_contra hno; simp [eotSummary, endTurn, hno] at hEq1
      obtain ⟨w0, hw0A, hw0P⟩ := hEx0; obtain ⟨w1, hw1A, hw1P⟩ := hEx1
      have hw0_eq : w0 = .inl 1 := by
        rcases w0 with u | e
        · fin_cases u
          · change Sum.inl (0 : Fin 2) ∈ s'.fAlive at hw0A; exact absurd hw0A h0Alive
          · rfl
        · exact Empty.elim e
      have hw1_eq : w1 = .inl 1 := by
        rcases w1 with u | e
        · fin_cases u
          · change Sum.inl (0 : Fin 2) ∈ s'.fAlive at hw1A; exact absurd hw1A h0Alive
          · rfl
        · exact Empty.elim e
      subst hw0_eq; subst hw1_eq; have : (0 : Fin 4) = 1 := hw0P.symm.trans hw1P; omega
  · obtain ⟨d0, hd0⟩ := hs4_fAt0
    obtain ⟨d1, hd1⟩ := hs4_fAt1
    have hEq0 := congrFun hAt 0; rw [hd0] at hEq0
    have hEq1 := congrFun hAt 1; rw [hd1] at hEq1
    have hEx0 : ∃ w ∈ s'.fAlive, s'.fPos w = 0 := by by_contra hno; simp [eotSummary, endTurn, hno] at hEq0
    have hEx1 : ∃ w ∈ s'.fAlive, s'.fPos w = 1 := by by_contra hno; simp [eotSummary, endTurn, hno] at hEq1
    obtain ⟨w0, hw0A, hw0P⟩ := hEx0; obtain ⟨w1, hw1A, hw1P⟩ := hEx1
    have hw0_eq : w0 = .inl 1 := by
      rcases w0 with u | e
      · fin_cases u
        · change Sum.inl (0 : Fin 2) ∈ s'.fAlive at hw0A; exact absurd hw0A h0Dead
        · rfl
      · exact Empty.elim e
    have hw1_eq : w1 = .inl 1 := by
      rcases w1 with u | e
      · fin_cases u
        · change Sum.inl (0 : Fin 2) ∈ s'.fAlive at hw1A; exact absurd hw1A h0Dead
        · rfl
      · exact Empty.elim e
    subst hw0_eq; subst hw1_eq; have : (0 : Fin 4) = 1 := hw0P.symm.trans hw1P; omega

/-! ### Hook (b): Post-board `Keep → Chip` `impending_doom` / terrain anchored by `PostCombatBoard` mover -/

def adjLine3 (h₁ h₂ : Fin 3) : Bool :=
  (h₁.val + 1 == h₂.val) || (h₂.val + 1 == h₁.val)

def hookBInst : FullTurnInst Unit Unit Empty (Fin 3) Unit where
  defaultHex := 0
  adj := adjLine3
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun _ => wMinion 2 1 1
  zombieType := ()
  inRange := fun _ h₁ h₂ => adjLine3 h₁ h₂
  orig := fun _ => 0
  orig_inj := by decide
  uType := fun _ => ()
  eh := fun _ => 2
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => ()
  eHp := fun _ => 2
  eHp_pos := by decide
  initHand := {.impending_doom, .fester}
  initReinf := 0
  initMana := 0
  allowCycles := false

/-- **Global Necessity Witness (b) (`hook_b_necessary_post_board_terrain_and_chip`)**:
Under strict `game.py` starting mana (`initMana = 0`, `initHand = {.impending_doom, .fester}`),
enemy `e` has fate `Keep` (`hp = 2`), so static kill-based `C₀ = ∅`. Friendly unit `v` starts at `0`,
walks `0 → 1`, chips `e` (`1 < 2`), casts `impending_doom` on `e`, and discards `.fester` to settle debt.
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (b) (where
`pre` runs before `v ∉ C₀` moves and `post` forbids `.castImpendingDoom`) can dominate `s_end`! -/
theorem hook_b_necessary_post_board_terrain_and_chip :
    ∃ (T : List (FullAct Unit Unit Empty (Fin 3) Unit))
      (s_end : FullTurnSt Unit Unit Empty (Fin 3) Unit),
      FullExec hookBInst (initSt hookBInst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookBInst s_end).enemyDur () = { impendingDoom := true } ∧
      ∀ (pre post : List (FullAct Unit Unit Empty (Fin 3) Unit))
        (s' : FullTurnSt Unit Unit Empty (Fin 3) Unit),
        FullExec hookBInst (initSt hookBInst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .move _ _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .castImpendingDoom _ => False | _ => True) →
        ¬ Dominates (eotSummary hookBInst s') (eotSummary hookBInst s_end) := by
  let a1 : FullAct Unit Unit Empty (Fin 3) Unit := .move (.inl ()) 1 1
  let a2 : FullAct Unit Unit Empty (Fin 3) Unit := .attack (.inl ()) () 1
  let a3 : FullAct Unit Unit Empty (Fin 3) Unit := .castImpendingDoom ()
  let a4 : FullAct Unit Unit Empty (Fin 3) Unit := .discard .fester
  let s0 := initSt hookBInst
  let s1 := apply hookBInst s0 a1
  let s2 := apply hookBInst s1 a2
  let s3 := apply hookBInst s2 a3
  let s4 := apply hookBInst s3 a4
  have hen1 : enabled hookBInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt],
            by rintro ⟨_, e, _, hst, _⟩; simp [s0, initSt, hookBInst] at hst,
            by simp [s0, initSt, hookBInst, wMinion], ?_, ?_⟩
    · exact .step (by decide) ⟨by simp [s0, initSt, hookBInst], by simp [hookBInst], by simp [s0, initSt, hookBInst]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s0, initSt, hookBInst] at hm)
        (.refl 0 1)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · simp [s0, initSt] at hw; rcases hw with ⟨u, rfl⟩; simp [s0, initSt, hookBInst] at hpos
      · simp [s0, initSt, hookBInst] at hpos
  have hen2 : enabled hookBInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookBInst, wMinion],
            by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookBInst, wMinion] at h,
            by simp [s1, s0, a1, apply, noteAction, initSt, hookBInst, adjLine3],
            by rintro _ ⟨e', _, ht, _⟩; simp [s1, s0, a1, apply, noteAction, initSt, hookBInst] at ht⟩
  have hen3 : enabled hookBInst s2 a3 := by
    refine ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [hookBInst],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [eBannerCount, EnemyDurs.bannerCount, EnemyDurs.empty, s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion],
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]⟩⟩
  have hen4 : enabled hookBInst s3 a4 := by
    refine ⟨?_, rfl⟩
    simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isDuration]
  have hs4_dur : (eotSummary hookBInst s4).enemyDur () = { impendingDoom := true } := by
    simp [eotSummary, endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion, EnemyDurs.empty]
  refine ⟨[a1, a2, a3, a4], s4, .cons hen1 (.cons hen2 (.cons hen3 (.cons hen4 (.nil s4)))), ?_, hs4_dur, ?_⟩
  · unfold LegalEndTurn
    simp [s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookBInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    -- In `pre` (no `.move`), `u` stays at `0`, `e` stays at `2`, `eDmg = 0`, `impendingDoom = false`!
    have hpre_inv : ∀ {sa sb : FullTurnSt Unit Unit Empty (Fin 3) Unit} {ls : List _},
        FullExec hookBInst sa ls sb →
        (∀ a ∈ ls, match a with | .move _ _ _ => False | _ => True) →
        (sa.hand ≤ {.impending_doom, .fester} ∧ sa.fPos (.inl ()) = 0 ∧ sa.ePos () = 2 ∧
         sa.eDmg () = 0 ∧ (sa.eDur ()).impendingDoom = false) →
        (sb.hand ≤ {.impending_doom, .fester} ∧ sb.fPos (.inl ()) = 0 ∧ sb.ePos () = 2 ∧
         sb.eDmg () = 0 ∧ (sb.eDur ()).impendingDoom = false) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfp, hep, hdmg, hdoom⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoM := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .impending_doom → sp ≠ .fester → sp ∉ s.hand := by
          intro sp h1 h2 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
        cases a with
        | move _ _ _ => exact absurd hnoM id
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack w _ _ =>
          rcases w with u | e'
          · exfalso; have hr := hen.2.2.2.2.2.2.1; rw [hfp, hep] at hr; simp [hookBInst, adjLine3] at hr
          · exact Empty.elim e'
        | exile _ => exact ⟨hh, hfp, hep, hdmg, hdoom⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard sp => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfp, hep, hdmg, hdoom⟩
        | castFester e => cases e; exfalso; have h0 : s.eDmg () > 0 := hen.2.2.1; omega
        | castImpendingDoom e => cases e; exfalso; have h0 : s.eDmg () > 0 := hen.2.2.1; omega
        | castTerrain τ _ _ => exact absurd hen.2.2.2.2.1 (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
        | _ =>
          first
          | exact absurd hen.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.2.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.1 (hnoSp _ (by decide) (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.2.2.2.2.1 (hnoSp _ (by decide) (by decide))
    have hsm_doom : (sm.eDur ()).impendingDoom = false :=
      (hpre_inv hex1 hpre ⟨le_rfl, rfl, rfl, rfl, rfl⟩).2.2.2.2
    -- In `post` (no `.castImpendingDoom`), `impendingDoom` STAYS `false`!
    have hpost_inv : ∀ {sa sb : FullTurnSt Unit Unit Empty (Fin 3) Unit} {ls : List _},
        FullExec hookBInst sa ls sb →
        (∀ a ∈ ls, match a with | .castImpendingDoom _ => False | _ => True) →
        (sa.eDur ()).impendingDoom = false → (sb.eDur ()).impendingDoom = false := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ _ _ ih =>
        intro hcl h0
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoI := hcl a List.mem_cons_self
        have hna_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) u, ((noteAction sb' u).eDur ()).impendingDoom = (sb'.eDur ()).impendingDoom := by
          intro sb' u; unfold noteAction; cases sb'.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
        have hkc_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) e', ((applyKillCore hookBInst sb' e').eDur ()).impendingDoom = (sb'.eDur ()).impendingDoom := by
          intro sb' e'; unfold applyKillCore; split_ifs <;> rfl
        have hke_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) e', (sb'.eDur ()).impendingDoom = false → ((applyKillEnemy hookBInst sb' e').eDur ()).impendingDoom = false := by
          intro sb' e' h; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_e, h]
        have hdm_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) e' d', (sb'.eDur ()).impendingDoom = false → ((applyDirectDmg hookBInst sb' e' d').eDur ()).impendingDoom = false := by
          intro sb' e' d' h; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_e, h]
        have hun_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) e' p', (sb'.eDur ()).impendingDoom = false → ((applyUnsummonEnemy hookBInst sb' e' p').eDur ()).impendingDoom = false := by
          intro sb' e' p' h; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_e, hke_e, h]
        have hcs_e : ∀ (sb' : FullTurnSt Unit Unit Empty (Fin 3) Unit) w e' d isSt, (sb'.eDur ()).impendingDoom = false → ((applyCombatStrike hookBInst sb' w e' d isSt).eDur ()).impendingDoom = false := by
          intro sb' w e' d isSt h; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hna_e, hun_e, hdm_e, h]
        cases a with
        | castImpendingDoom _ => exact absurd hnoI id
        | attack _ _ _ => simp only [apply]; split_ifs <;> exact hcs_e _ _ _ _ _ h0
        | castTrap _ _ => simp only [apply]; split_ifs <;> exact hdm_e _ _ _ h0
        | _ => simp [apply, chargeSpell, hna_e, hdm_e, hun_e, hcs_e, h0]
    have hs'_doom : (s'.eDur ()).impendingDoom = false := hpost_inv hex2 hpost hsm_doom
    have hEq := congrFun hdom.2.2.2.1 ()
    rw [hs4_dur] at hEq
    simp only [eotSummary, endTurn] at hEq
    by_cases hf : s'.eFate () = .keep
    · simp only [hf, ↓reduceIte] at hEq
      have := congrArg EnemyDurs.impendingDoom hEq; rw [hs'_doom] at this; cases this
    · simp only [hf, ↓reduceIte] at hEq
      have := congrArg EnemyDurs.impendingDoom hEq; simp [EnemyDurs.empty] at this

/-! ### Hooks (c) & (d): Pre-exhaustion (`reposition`) & Pre-move (`orig u`) `blockade` anchors -/

def adjStar3 (h₁ h₂ : Fin 3) : Bool :=
  (h₁ == 0 && h₂ != 0) || (h₂ == 0 && h₁ != 0)

def hookCInst : FullTurnInst Unit Empty Empty (Fin 3) Unit where
  defaultHex := 0
  adj := adjStar3
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun _ => wMinion 2 0 0 -- speed 0: can ONLY move via `reposition`!
  zombieType := ()
  inRange := fun _ h₁ h₂ => adjStar3 h₁ h₂
  orig := fun _ => 0
  orig_inj := by decide
  uType := fun _ => ()
  eh := Empty.elim
  eh_inj := fun e => Empty.elim e
  orig_ne_eh := fun _ e => Empty.elim e
  eType := Empty.elim
  eHp := Empty.elim
  eHp_pos := fun e => Empty.elim e
  initHand := {.blockade, .reposition}
  initReinf := 0
  initMana := 0
  allowCycles := false

/-- **Global Necessity Witness (c) (`hook_c_necessary_pre_exhaustion_anchor`)**:
Speed-0 friendly unit `u` starts ready at `0`, places `blockade` on adjacent hex `1`, then
`reposition`s `0 → 2` (becoming exhausted!).
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (c) (where
`pre` forbids `.castBlockade` and `post` forbids `.castReposition`) can dominate `s_end`! -/
theorem hook_c_necessary_pre_exhaustion_anchor :
    ∃ (T : List (FullAct Unit Empty Empty (Fin 3) Unit))
      (s_end : FullTurnSt Unit Empty Empty (Fin 3) Unit),
      FullExec hookCInst (initSt hookCInst) T s_end ∧
      LegalEndTurn s_end ∧
      (1 : Fin 3) ∈ (eotSummary hookCInst s_end).blockades ∧
      (eotSummary hookCInst s_end).friendlyAt 2 = some ((), FriendlyDurs.empty) ∧
      ∀ (pre post : List (FullAct Unit Empty Empty (Fin 3) Unit))
        (s' : FullTurnSt Unit Empty Empty (Fin 3) Unit),
        FullExec hookCInst (initSt hookCInst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .castBlockade _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .castReposition _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookCInst s') (eotSummary hookCInst s_end) := by
  let a1 : FullAct Unit Empty Empty (Fin 3) Unit := .castBlockade (.inl ()) 1
  let a2 : FullAct Unit Empty Empty (Fin 3) Unit := .castReposition (.inl ()) 2
  let s0 := initSt hookCInst
  let s1 := apply hookCInst s0 a1
  let s2 := apply hookCInst s1 a2
  have hen1 : enabled hookCInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt, hookCInst, adjStar3],
            ⟨?_, by simp [hookCInst], by simp [hookCInst], by simp [hasTerrain, s0, initSt, hookCInst]⟩,
            by simp [s0, initSt, hookCInst],
            ⟨by simp [s0, initSt, hookCInst], by simp [s0, initSt, hookCInst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, _⟩)
    · simp [s0, initSt] at hw; rcases hw with ⟨u, rfl⟩; simp [s0, initSt, hookCInst] at hpos
    · exact Empty.elim e
  have hen2 : enabled hookCInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [fIsMinion, s1, s0, a1, apply, chargeSpell, initSt, hookCInst, wMinion],
            by simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst, adjStar3],
            ?_,
            ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst],
             by simp [hookCInst],
             by simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst]⟩,
            ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst, SpellId.isDuration],
             by simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst, SpellId.isDuration, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, _⟩)
    · simp [s1, s0, a1, apply, chargeSpell, initSt] at hw; rcases hw with ⟨u, rfl⟩
      simp [s1, s0, a1, apply, chargeSpell, initSt, hookCInst] at hpos
    · exact Empty.elim e
  have hs2_blk : (1 : Fin 3) ∈ (eotSummary hookCInst s2).blockades := by
    simp [eotSummary, endTurn, s2, s1, s0, a2, a1, apply, chargeSpell, initSt, hookCInst]
  have hs2_fAt : (eotSummary hookCInst s2).friendlyAt 2 = some ((), FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookCInst s2).fAlive, (endTurn hookCInst s2).fPos w = 2 :=
      ⟨.inl (), by simp [endTurn, s2, s1, s0, a2, a1, apply, chargeSpell, initSt],
       by simp [endTurn, s2, s1, s0, a2, a1, apply, chargeSpell, initSt]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    rcases Classical.choose hEx with u | e
    · simp [endTurn, s2, s1, s0, a2, a1, apply, chargeSpell, initSt]
    · exact Empty.elim e
  refine ⟨[a1, a2], s2, .cons hen1 (.cons hen2 (.nil s2)), ?_, hs2_blk, hs2_fAt, ?_⟩
  · unfold LegalEndTurn
    simp [s2, s1, s0, a2, a1, apply, chargeSpell, initSt, hookCInst, SpellId.isCantrip, SpellId.manaCost, SpellId.isDuration]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    -- Along `pre` (no `.castBlockade`): `1 ∉ blockades`, `fMoveRem = 0`, and if `fPos ≠ 0` then `fExhausted` contains `.inl ()`!
    have hpre_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 3) Unit} {ls : List _},
        FullExec hookCInst sa ls sb →
        (∀ a ∈ ls, match a with | .castBlockade _ _ => False | _ => True) →
        (sa.hand ≤ {.blockade, .reposition} ∧ (1 : Fin 3) ∉ sa.blockades ∧ sa.fMoveRem (.inl ()) = 0 ∧
         (sa.fPos (.inl ()) = 0 ∨ Sum.inl () ∈ sa.fExhausted)) →
        (sb.hand ≤ {.blockade, .reposition} ∧ (1 : Fin 3) ∉ sb.blockades ∧ sb.fMoveRem (.inl ()) = 0 ∧
         (sb.fPos (.inl ()) = 0 ∨ Sum.inl () ∈ sb.fExhausted)) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hnb, hmr, hdisj⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoB := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .blockade → sp ≠ .reposition → sp ∉ s.hand := by
          intro sp h1 h2 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
        cases a with
        | move w _ steps =>
          rcases w with u | e
          · exfalso; have h0 : steps = 0 := by have := hen.2.2.2.2.2.1; have hmr' : s.fMoveRem (.inl u) = 0 := hmr; omega
            subst h0; have heq := walkPath_zero_eq hen.2.2.2.2.2.2.1; subst heq
            exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl (), hen.1, rfl⟩)
          · exact Empty.elim e
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hnb, hmr, hdisj⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hnb, hmr, hdisj⟩
        | castBlockade _ _ => exact absurd hnoB id
        | castReposition w _ =>
          rcases w with u | e
          · exact ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh,
                   hnb, hmr, Or.inr (by simp [apply, chargeSpell])⟩
          · exact Empty.elim e
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookCInst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookCInst s _ _ hen rfl) (hnoSp _ (by decide) (by decide))
    obtain ⟨hh_m, hnb_m, hmr_m, hdisj_m⟩ := hpre_inv hex1 hpre ⟨le_rfl, by simp [initSt, hookCInst], rfl, Or.inl rfl⟩
    -- Along `post` (no `.castReposition`), `fPos` NEVER changes (speed 0, no portal/retreat), AND if exhausted then `1 ∉ blockades` stays!
    have hpost_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 3) Unit} {ls : List _},
        FullExec hookCInst sa ls sb →
        (∀ a ∈ ls, match a with | .castReposition _ _ => False | _ => True) →
        (sa.hand ≤ {.blockade, .reposition} ∧ sa.fMoveRem (.inl ()) = 0 ∧
         ((sa.fPos (.inl ()) = 0) ∨ (Sum.inl () ∈ sa.fExhausted ∧ (1 : Fin 3) ∉ sa.blockades))) →
        (sb.hand ≤ {.blockade, .reposition} ∧ sb.fMoveRem (.inl ()) = 0 ∧
         ((sb.fPos (.inl ()) = 0) ∨ (Sum.inl () ∈ sb.fExhausted ∧ (1 : Fin 3) ∉ sb.blockades))) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hmr, hdisj⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoR := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .blockade → sp ≠ .reposition → sp ∉ s.hand := by
          intro sp h1 h2 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
        cases a with
        | move w _ steps =>
          rcases w with u | e
          · exfalso; have h0 : steps = 0 := by have := hen.2.2.2.2.2.1; have hmr' : s.fMoveRem (.inl u) = 0 := hmr; omega
            subst h0; have heq := walkPath_zero_eq hen.2.2.2.2.2.2.1; subst heq
            exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl (), hen.1, rfl⟩)
          · exact Empty.elim e
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hmr, hdisj⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hmr, hdisj⟩
        | castReposition _ _ => exact absurd hnoR id
        | castBlockade anc _ =>
          rcases anc with u | e
          · refine ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh, hmr, ?_⟩
            rcases hdisj with hp0 | ⟨hexh, _⟩
            · exact Or.inl hp0
            · exact absurd hexh hen.2.1
          · exact Empty.elim e
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookCInst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookCInst s _ _ hen rfl) (hnoSp _ (by decide) (by decide))
    obtain ⟨_, _, hdisj'⟩ := hpost_inv hex2 hpost ⟨hh_m, hmr_m, hdisj_m.imp id (fun h => ⟨h, hnb_m⟩)⟩
    rcases hdisj' with hp0 | ⟨_, hnb'⟩
    · have hAt := congrFun hdom.1 2; rw [hs2_fAt] at hAt
      have hEx : ∃ w ∈ s'.fAlive, s'.fPos w = 2 := by by_contra hno; simp [eotSummary, endTurn, hno] at hAt
      obtain ⟨w, _, hwP⟩ := hEx
      rcases w with u | e
      · rw [hp0] at hwP; cases hwP
      · exact Empty.elim e
    · have hB := hdom.2.2.2.2.2.1
      have h1 : (1 : Fin 3) ∈ (eotSummary hookCInst s').blockades := hB.symm ▸ hs2_blk
      exact hnb' h1

def hookDInst : FullTurnInst Unit Empty Empty (Fin 3) Unit :=
  { hookCInst with
    typeStats := fun _ => wMinion 2 1 0 -- speed 1 normal walk (zero `reposition` needed!)
    initHand := {.blockade} }

/-- **Global Necessity Witness (d) (`hook_d_necessary_pre_move_blockade_anchor`)**:
Speed-1 friendly unit `u` starts at `0`, places pre-move `blockade` on adjacent hex `1`, then
walks `0 → 2`.
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (d) (where
`pre` forbids `.castBlockade` and `post` forbids `.move`) can dominate `s_end`! -/
theorem hook_d_necessary_pre_move_blockade_anchor :
    ∃ (T : List (FullAct Unit Empty Empty (Fin 3) Unit))
      (s_end : FullTurnSt Unit Empty Empty (Fin 3) Unit),
      FullExec hookDInst (initSt hookDInst) T s_end ∧
      LegalEndTurn s_end ∧
      (1 : Fin 3) ∈ (eotSummary hookDInst s_end).blockades ∧
      (eotSummary hookDInst s_end).friendlyAt 2 = some ((), FriendlyDurs.empty) ∧
      ∀ (pre post : List (FullAct Unit Empty Empty (Fin 3) Unit))
        (s' : FullTurnSt Unit Empty Empty (Fin 3) Unit),
        FullExec hookDInst (initSt hookDInst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .castBlockade _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .move _ _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookDInst s') (eotSummary hookDInst s_end) := by
  let a1 : FullAct Unit Empty Empty (Fin 3) Unit := .castBlockade (.inl ()) 1
  let a2 : FullAct Unit Empty Empty (Fin 3) Unit := .move (.inl ()) 2 1
  let s0 := initSt hookDInst
  let s1 := apply hookDInst s0 a1
  let s2 := apply hookDInst s1 a2
  have hen1 : enabled hookDInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt, hookDInst, hookCInst, adjStar3],
            ⟨?_, by simp [hookDInst, hookCInst], by simp [hookDInst, hookCInst], by simp [hasTerrain, s0, initSt, hookDInst, hookCInst]⟩,
            by simp [s0, initSt, hookDInst, hookCInst],
            ⟨by simp [s0, initSt, hookDInst], by simp [s0, initSt, hookDInst, hookCInst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, _⟩)
    · simp [s0, initSt] at hw; rcases hw with ⟨u, rfl⟩; simp [s0, initSt, hookDInst, hookCInst] at hpos
    · exact Empty.elim e
  have hen2 : enabled hookDInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by rintro ⟨_, e, _, _⟩; exact Empty.elim e,
            by simp [s1, s0, a1, apply, chargeSpell, initSt, hookDInst, wMinion], ?_, ?_⟩
    · have hp : s1.fPos (.inl ()) = 0 := by simp [s1, s0, a1, apply, chargeSpell, initSt, hookDInst, hookCInst]
      rw [hp]
      exact .step (by decide)
        ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt, hookDInst, hookCInst],
         by simp [hookDInst, hookCInst],
         by simp [s1, s0, a1, apply, chargeSpell, initSt, hookDInst, hookCInst]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies] at hm)
        (.refl 0 2)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, _⟩)
      · simp [s1, s0, a1, apply, chargeSpell, initSt] at hw; rcases hw with ⟨u, rfl⟩
        simp [s1, s0, a1, apply, chargeSpell, initSt, hookDInst, hookCInst] at hpos
      · exact Empty.elim e
  have hs2_blk : (1 : Fin 3) ∈ (eotSummary hookDInst s2).blockades := by
    simp [eotSummary, endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt, hookDInst, hookCInst]
  have hs2_fAt : (eotSummary hookDInst s2).friendlyAt 2 = some ((), FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookDInst s2).fAlive, (endTurn hookDInst s2).fPos w = 2 :=
      ⟨.inl (), by simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt],
       by simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    rcases Classical.choose hEx with u | e
    · simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt]
    · exact Empty.elim e
  refine ⟨[a1, a2], s2, .cons hen1 (.cons hen2 (.nil s2)), ?_, hs2_blk, hs2_fAt, ?_⟩
  · unfold LegalEndTurn
    simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt, hookDInst, hookCInst, SpellId.isCantrip, SpellId.manaCost]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    have hpre_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 3) Unit} {ls : List _},
        FullExec hookDInst sa ls sb →
        (∀ a ∈ ls, match a with | .castBlockade _ _ => False | _ => True) →
        (sa.hand ≤ {.blockade} ∧ (1 : Fin 3) ∉ sa.blockades) →
        (sb.hand ≤ {.blockade} ∧ (1 : Fin 3) ∉ sb.blockades) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hnb⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoB := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .blockade → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move w _ _ =>
          refine ⟨by simp only [apply, noteAction_hand]; exact hh,
                  by simpa [apply, (noteAction_board_eq s w).2.2.2.2.2.2.2.2.2.2] using hnb⟩
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hnb⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hnb⟩
        | castBlockade _ _ => exact absurd hnoB id
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd hen.2.2.2.2.1 (hnoSp τ.spellId (by cases τ <;> decide))
        | _ =>
          first
          | exact absurd hen.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.1 (hnoSp _ (by decide))
    obtain ⟨hh_m, hnb_m⟩ := hpre_inv hex1 hpre ⟨le_rfl, by simp [initSt, hookDInst, hookCInst]⟩
    -- Along `post` (no `.move`), `fPos` NEVER changes; and if `fPos = 2`, `castBlockade _ 1` is disabled!
    have hpost_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 3) Unit} {ls : List _},
        FullExec hookDInst sa ls sb →
        (∀ a ∈ ls, match a with | .move _ _ _ => False | _ => True) →
        (sa.hand ≤ {.blockade} ∧ sa.fPos (.inl ()) = sm.fPos (.inl ()) ∧
         (sm.fPos (.inl ()) = 2 → (1 : Fin 3) ∉ sa.blockades)) →
        (sb.hand ≤ {.blockade} ∧ sb.fPos (.inl ()) = sm.fPos (.inl ()) ∧
         (sm.fPos (.inl ()) = 2 → (1 : Fin 3) ∉ sb.blockades)) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfp, hnb⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoM := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .blockade → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move _ _ _ => exact absurd hnoM id
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hfp, hnb⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfp, hnb⟩
        | castBlockade anc h =>
          refine ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh, hfp, fun hm2 => ?_⟩
          rcases anc with u | e
          · have hadj := hen.2.2.1; rw [hfp, hm2] at hadj
            have hne1 : h ≠ 1 := by intro hEq; subst hEq; simp [hookDInst, hookCInst, adjStar3] at hadj
            simp [apply, chargeSpell, Finset.mem_insert, Ne.symm hne1, hnb hm2]
          · exact Empty.elim e
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd hen.2.2.2.2.1 (hnoSp τ.spellId (by cases τ <;> decide))
        | _ =>
          first
          | exact absurd hen.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.1 (hnoSp _ (by decide))
    obtain ⟨_, hfp', hnb'⟩ := hpost_inv hex2 hpost ⟨hh_m, rfl, fun _ => hnb_m⟩
    have hAt := congrFun hdom.1 2; rw [hs2_fAt] at hAt
    have hEx : ∃ w ∈ s'.fAlive, s'.fPos w = 2 := by by_contra hno; simp [eotSummary, endTurn, hno] at hAt
    obtain ⟨w, _, hwP⟩ := hEx
    rcases w with u | e
    · have hm2 : sm.fPos (.inl ()) = 2 := hfp'.symm.trans hwP
      have hB := hdom.2.2.2.2.2.1
      have h1 : (1 : Fin 3) ∈ (eotSummary hookDInst s').blockades := hB.symm ▸ hs2_blk
      exact hnb' hm2 h1
    · exact Empty.elim e

/-! ### Hook (e): Dynamic promotion of non-kill `stumble`-chipper into `CombatMoves` -/

/-- 5-hex graph `0—1—2—3` with branch `2—4` (`0` NOT adjacent to `2`). -/
def adjE5 (h₁ h₂ : Fin 5) : Bool :=
  (h₁ == 0 && h₂ == 1) || (h₁ == 1 && h₂ == 0) ||
  (h₁ == 1 && h₂ == 2) || (h₁ == 2 && h₂ == 1) ||
  (h₁ == 2 && h₂ == 3) || (h₁ == 3 && h₂ == 2) ||
  (h₁ == 2 && h₂ == 4) || (h₁ == 4 && h₂ == 2)

def hookEInst : FullTurnInst (Fin 2) Unit Empty (Fin 5) (Fin 2) where
  defaultHex := 0
  adj := adjE5
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := {2}
  typeStats := fun t => if t == 0 then wMinion 2 1 1 else wMinion 2 1 0
  zombieType := 1
  inRange := fun _ h₁ h₂ => adjE5 h₁ h₂
  orig := fun u => if u == 0 then 0 else 3
  orig_inj := by decide
  uType := fun u => u
  eh := fun _ => 2
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => 1
  eHp := fun _ => 2
  eHp_pos := by decide
  initHand := {.stumble}
  initReinf := 0
  initMana := 0
  allowCycles := false

set_option maxHeartbeats 400000 in
/-- **Global Necessity Witness (e) (`hook_e_necessary_dynamic_stumble_promotion`)**:
`Keep` enemy `e` sits on graveyard `2` (`hp = 2`, so static kill-based `C₀ = ∅`). Friendly unit
`v = 0` walks `0 → 1`, chips `e` (`1 < 2`), casts `stumble` displacing `e` from `2` to `4`, and
friendly unit `w = 1` walks `3 → 2` onto `e`'s vacated hex `h_old = 2`.
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (e) (where
`pre` forbids `.move (.inl 0)` and `post` forbids `.castStumble`) can dominate `s_end`! -/
theorem hook_e_necessary_dynamic_stumble_promotion :
    ∃ (T : List (FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2)))
      (s_end : FullTurnSt (Fin 2) Unit Empty (Fin 5) (Fin 2)),
      FullExec hookEInst (initSt hookEInst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookEInst s_end).enemyPos () = 4 ∧
      (eotSummary hookEInst s_end).friendlyAt 2 = some (1, FriendlyDurs.empty) ∧
      ∀ (pre post : List (FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2)))
        (s' : FullTurnSt (Fin 2) Unit Empty (Fin 5) (Fin 2)),
        FullExec hookEInst (initSt hookEInst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .move (.inl 0) _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .castStumble _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookEInst s') (eotSummary hookEInst s_end) := by
  let a1 : FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2) := .move (.inl 0) 1 1
  let a2 : FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2) := .attack (.inl 0) () 1
  let a3 : FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2) := .castStumble () 4
  let a4 : FullAct (Fin 2) Unit Empty (Fin 5) (Fin 2) := .move (.inl 1) 2 1
  let s0 := initSt hookEInst
  let s1 := apply hookEInst s0 a1
  let s2 := apply hookEInst s1 a2
  let s3 := apply hookEInst s2 a3
  let s4 := apply hookEInst s3 a4
  have hen1 : enabled hookEInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt],
            by rintro ⟨_, e, _, hst, _⟩; simp [s0, initSt, hookEInst] at hst,
            by simp [s0, initSt, hookEInst, wMinion], ?_, ?_⟩
    · exact .step (by decide) ⟨by simp [s0, initSt, hookEInst], by simp [hookEInst], by simp [s0, initSt, hookEInst]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s0, initSt, hookEInst] at hm)
        (.refl 0 1)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · simp [s0, initSt] at hw; rcases hw with rfl | rfl <;> simp [s0, initSt, hookEInst] at hpos
      · simp [s0, initSt, hookEInst] at hpos
  have hen2 : enabled hookEInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookEInst, wMinion],
            by simp [s1, s0, a1, apply, noteAction, initSt], by simp [s1, s0, a1, apply, noteAction, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, noteAction, initSt, hookEInst, wMinion] at h,
            by simp [s1, s0, a1, apply, noteAction, initSt, hookEInst, adjE5],
            by rintro _ ⟨e', _, ht, _⟩; simp [s1, s0, a1, apply, noteAction, initSt, hookEInst] at ht⟩
  have hen3 : enabled hookEInst s2 a3 := by
    refine ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [hookEInst],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion, adjE5],
            ?_,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
             by simp [hookEInst],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]⟩,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
    · simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hw hpos
      rcases hw with rfl | rfl <;> simp at hpos
    · simp [s2, s1, s0, a2, a1, apply, noteAction, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hpos
  have hen4 : enabled hookEInst s3 a4 := by
    refine ⟨by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            by rintro ⟨_, e, _, hst, _⟩; simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hst,
            by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
            ?_, ?_⟩
    · have hp : s3.fPos (.inl 1) = 3 := by
        simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]
      rw [hp]
      exact .step (by decide)
        ⟨by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
         by simp [hookEInst],
         by simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hm)
        (.refl 0 2)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hw hpos
        rcases hw with rfl | rfl <;> simp at hpos
      · simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at hpos
  have hs4_epos : (eotSummary hookEInst s4).enemyPos () = 4 := by
    simp [eotSummary, endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]
  have hs4_fAt : (eotSummary hookEInst s4).friendlyAt 2 = some (1, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookEInst s4).fAlive, (endTurn hookEInst s4).fPos w = 2 :=
      ⟨.inl 1,
       by simp [endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion],
       by simp [endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hspec := Classical.choose_spec hEx
    rcases hch : Classical.choose hEx with u | e
    · rw [hch] at hspec; fin_cases u
      · exfalso; have := hspec.2
        simp [endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion] at this
      · simp [endTurn, s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion]
    · exact Empty.elim e
  refine ⟨[a1, a2, a3, a4], s4, .cons hen1 (.cons hen2 (.cons hen3 (.cons hen4 (.nil s4)))), ?_, hs4_epos, hs4_fAt, ?_⟩
  · unfold LegalEndTurn
    simp [s4, s3, s2, s1, s0, a4, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookEInst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    -- Along `pre` (no `.move (.inl 0)`): `fPos (.inl 0) = 0`, `eDmg = 0`, `ePos = 2`!
    have hpre_inv : ∀ {sa sb : FullTurnSt (Fin 2) Unit Empty (Fin 5) (Fin 2)} {ls : List _},
        FullExec hookEInst sa ls sb →
        (∀ a ∈ ls, match a with | .move (.inl 0) _ _ => False | _ => True) →
        (sa.hand ≤ {.stumble} ∧ (∀ u : Fin 2, sa.fType (.inl u) = u) ∧
         sa.fPos (.inl 0) = 0 ∧ sa.ePos () = 2 ∧ sa.eDmg () = 0) →
        (sb.hand ≤ {.stumble} ∧ (∀ u : Fin 2, sb.fType (.inl u) = u) ∧
         sb.fPos (.inl 0) = 0 ∧ sb.ePos () = 2 ∧ sb.eDmg () = 0) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hty, hp0, hep, hdmg⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoM0 := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .stumble → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move w _ _ =>
          rcases w with u | e
          · fin_cases u
            · exact absurd hnoM0 id
            · have hna := noteAction_board_eq s (.inl 1)
              refine ⟨by simp only [apply, noteAction_hand]; exact hh,
                      fun u' => by simpa [apply, hna.2.2.1] using hty u',
                      by simp [apply, hp0],
                      by simpa [apply, hna.2.2.2.2.2.2.2.2.1] using hep,
                      by simp only [apply]; unfold noteAction; cases s.lastMover with | none => exact hdmg | some _ => dsimp only; split_ifs <;> exact hdmg⟩
          · exact Empty.elim e
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack w e _ =>
          cases e
          rcases w with u | e'
          · fin_cases u
            · exfalso; have hr := hen.2.2.2.2.2.2.1
              change hookEInst.inRange (fStats hookEInst s (.inl 0)) (s.fPos (.inl 0)) (s.ePos ()) = true at hr
              rw [hp0, hep] at hr; simp [hookEInst, adjE5] at hr
            · exfalso; have hst := hen.2.2.1; simp [fStats, effectiveFriendlyStats, hty 1, hookEInst, wMinion] at hst
          · exact Empty.elim e'
        | exile _ => exact ⟨hh, hty, hp0, hep, hdmg⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hty, hp0, hep, hdmg⟩
        | castStumble e _ => cases e; exfalso; have h0 : s.eDmg () > 0 := hen.2.2.1; omega
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookEInst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookEInst s _ _ hen rfl) (hnoSp _ (by decide))
    obtain ⟨hh_m, _, _, hep_m, _⟩ := hpre_inv hex1 hpre ⟨le_rfl, fun _ => rfl, rfl, rfl, rfl⟩
    -- Along `post` (no `.castStumble`): `ePos ()` STAYS `2`!
    have hpost_inv : ∀ {sa sb : FullTurnSt (Fin 2) Unit Empty (Fin 5) (Fin 2)} {ls : List _},
        FullExec hookEInst sa ls sb →
        (∀ a ∈ ls, match a with | .castStumble _ _ => False | _ => True) →
        (sa.hand ≤ {.stumble} ∧ sa.ePos () = 2) → (sb.hand ≤ {.stumble} ∧ sb.ePos () = 2) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hep⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoS := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .stumble → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move w _ _ =>
          exact ⟨by simp only [apply, noteAction_hand]; exact hh,
                 by simpa [apply, (noteAction_board_eq s w).2.2.2.2.2.2.2.2.1] using hep⟩
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack w e fa =>
          have hat := attack_preserves_fields hookEInst s w e fa
          exact ⟨hat.1.symm ▸ hh, (congrFun hat.2.2.2.2.1 ()).trans hep⟩
        | exile _ => exact ⟨hh, hep⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hep⟩
        | castStumble _ _ => exact absurd hnoS id
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookEInst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookEInst s _ _ hen rfl) (hnoSp _ (by decide))
    have hep' : s'.ePos () = 2 := (hpost_inv hex2 hpost ⟨hh_m, hep_m⟩).2
    have hEq := congrFun hdom.2.2.1 ()
    rw [hs4_epos] at hEq
    simp only [eotSummary, endTurn, hep', hookEInst] at hEq
    split_ifs at hEq <;> cases hEq

/-! ### Hook (f): Pre-move terrain-entry buff (`shield` unlocking `firestorm`) -/

def adjLine2 (h₁ h₂ : Fin 2) : Bool := h₁ != h₂

def hookFInst : FullTurnInst Unit Empty Empty (Fin 2) Unit where
  defaultHex := 0
  adj := adjLine2
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun _ => wMinion 2 1 0 -- defense 2 < 4: CANNOT enter `firestorm` without `shield`!
  zombieType := ()
  inRange := fun _ h₁ h₂ => adjLine2 h₁ h₂
  orig := fun _ => 0
  orig_inj := by decide
  uType := fun _ => ()
  eh := Empty.elim
  eh_inj := fun e => Empty.elim e
  orig_ne_eh := fun _ e => Empty.elim e
  eType := Empty.elim
  eHp := Empty.elim
  eHp_pos := fun e => Empty.elim e
  initTerrains := fun τ => match τ with | .firestorm => some 1 | _ => none
  initHand := {.shield}
  initReinf := 0
  initMana := 0
  allowCycles := false

/-- **Global Necessity Witness (f) (`hook_f_necessary_pre_move_terrain_buff`)**:
Friendly minion `u` (`defense = 2, speed = 1`) starts at `0` adjacent to `firestorm` on `1`
(which requires `defense ≥ 4` to enter per `maps.py:252`). Casting `shield` BEFORE moving raises
effective defense from `2` to `4` (`units.py:1370-1372`), allowing `u` to walk onto `1`.
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (f) (where
`pre` forbids `.castShield` and `post` forbids `.move`) can dominate `s_end`! -/
theorem hook_f_necessary_pre_move_terrain_buff :
    ∃ (T : List (FullAct Unit Empty Empty (Fin 2) Unit))
      (s_end : FullTurnSt Unit Empty Empty (Fin 2) Unit),
      FullExec hookFInst (initSt hookFInst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookFInst s_end).friendlyAt 1 = some ((), { defMult := 2, defAdd := 0, wardBonus := 1 }) ∧
      ∀ (pre post : List (FullAct Unit Empty Empty (Fin 2) Unit))
        (s' : FullTurnSt Unit Empty Empty (Fin 2) Unit),
        FullExec hookFInst (initSt hookFInst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .castShield _ => False | _ => True) →
        (∀ a ∈ post, match a with | .move _ _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookFInst s') (eotSummary hookFInst s_end) := by
  let a1 : FullAct Unit Empty Empty (Fin 2) Unit := .castShield (.inl ())
  let a2 : FullAct Unit Empty Empty (Fin 2) Unit := .move (.inl ()) 1 1
  let s0 := initSt hookFInst
  let s1 := apply hookFInst s0 a1
  let s2 := apply hookFInst s1 a2
  have hen1 : enabled hookFInst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [fIsMinion, s0, initSt, hookFInst, wMinion],
            ⟨by simp [s0, initSt, hookFInst], by simp [s0, initSt, hookFInst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
  have hen2 : enabled hookFInst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by rintro ⟨_, e, _, _⟩; exact Empty.elim e,
            by simp [s1, s0, a1, apply, chargeSpell, initSt, hookFInst, wMinion], ?_, ?_⟩
    · have hp : s1.fPos (.inl ()) = 0 := by simp [s1, s0, a1, apply, chargeSpell, initSt, hookFInst]
      rw [hp]
      refine .step (by decide) ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt, hookFInst],
                                by simp [hookFInst], ?_⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies] at hm)
        (.refl 0 1)
      intro τ hτ
      cases τ <;> simp [s1, s0, a1, apply, chargeSpell, initSt, hookFInst] at hτ
      simp [terrainAllowsEntry, fStats, effectiveFriendlyStats, s1, s0, a1, apply, chargeSpell, initSt, hookFInst, wMinion, FriendlyDurs.empty]
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, _⟩)
      · simp [s1, s0, a1, apply, chargeSpell, initSt] at hw; rcases hw with ⟨u, rfl⟩
        simp [s1, s0, a1, apply, chargeSpell, initSt, hookFInst] at hpos
      · exact Empty.elim e
  have hs2_fAt : (eotSummary hookFInst s2).friendlyAt 1 = some ((), { defMult := 2, defAdd := 0, wardBonus := 1 }) := by
    have hEx : ∃ w ∈ (endTurn hookFInst s2).fAlive, (endTurn hookFInst s2).fPos w = 1 :=
      ⟨.inl (), by simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt],
       by simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    rcases Classical.choose hEx with u | e
    · simp [endTurn, s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt, FriendlyDurs.empty]
    · exact Empty.elim e
  refine ⟨[a1, a2], s2, .cons hen1 (.cons hen2 (.nil s2)), ?_, hs2_fAt, ?_⟩
  · unfold LegalEndTurn
    simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, initSt, hookFInst, SpellId.isCantrip, SpellId.manaCost]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    -- Along `pre` (no `.castShield`): `defMult = 1, defAdd = 0`, `firestorm = some 1`, so `u` stays at `0`!
    have hpre_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 2) Unit} {ls : List _},
        FullExec hookFInst sa ls sb →
        (∀ a ∈ ls, match a with | .castShield _ => False | _ => True) →
        (sa.hand ≤ {.shield} ∧ sa.terrains .firestorm = some 1 ∧
         (sa.fDur (.inl ())).defMult = 1 ∧ (sa.fDur (.inl ())).defAdd = 0 ∧ sa.fPos (.inl ()) = 0) →
        (sb.hand ≤ {.shield} ∧ sb.terrains .firestorm = some 1 ∧
         (sb.fDur (.inl ())).defMult = 1 ∧ (sb.fDur (.inl ())).defAdd = 0 ∧ sb.fPos (.inl ()) = 0) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfire, hdm, hda, hfp⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoSh := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .shield → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move w h steps =>
          rcases w with u | e
          · exfalso
            have hwp := hen.2.2.2.2.2.2.1; rw [hfp] at hwp
            cases hwp with
            | refl => exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl (), hen.1, hfp⟩)
            | @step _ _ h2 _ hadj hent _ _ =>
              have h2_eq : h2 = 1 := by fin_cases h2; simp [hookFInst, adjLine2] at hadj; rfl
              subst h2_eq
              have hf1 := hent.2.2 .firestorm hfire
              simp [terrainAllowsEntry, fStats, effectiveFriendlyStats, hdm, hda, hookFInst, wMinion] at hf1
          · exact Empty.elim e
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hfire, hdm, hda, hfp⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfire, hdm, hda, hfp⟩
        | castShield _ => exact absurd hnoSh id
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd hen.2.2.2.2.1 (hnoSp τ.spellId (by cases τ <;> decide))
        | _ =>
          first
          | exact absurd hen.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.1 (hnoSp _ (by decide))
    obtain ⟨hh_m, _, _, _, hfp_m⟩ := hpre_inv hex1 hpre ⟨le_rfl, rfl, rfl, rfl, rfl⟩
    -- Along `post` (no `.move`), `fPos (.inl ())` STAYS `0`!
    have hpost_inv : ∀ {sa sb : FullTurnSt Unit Empty Empty (Fin 2) Unit} {ls : List _},
        FullExec hookFInst sa ls sb →
        (∀ a ∈ ls, match a with | .move _ _ _ => False | _ => True) →
        (sa.hand ≤ {.shield} ∧ sa.fPos (.inl ()) = 0) → (sb.hand ≤ {.shield} ∧ sb.fPos (.inl ()) = 0) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfp⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoM := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .shield → sp ∉ s.hand := by
          intro sp h1 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
        cases a with
        | move _ _ _ => exact absurd hnoM id
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack _ e _ => exact Empty.elim e
        | exile _ => exact ⟨hh, hfp⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfp⟩
        | castShield _ =>
          exact ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh, hfp⟩
        | castFester e | castDismember e | castUnsummon e | castCriticalHit e
        | castCleave _ e | castSunder _ e | castIntoTheVoid _ e | castUnholyMight _ e
        | castStumble e _ | castDoubleStumble e _ | castForceBack e _
        | castWildCardDmg e | castWildCardUnsummon e | castWildCardMove e _
        | castTrap e _ | castImpendingDoom e | castTerraformEnemy _ e _
        | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e
        | castLumbering e | castShackle e | castWingClip e => exact Empty.elim e
        | castTerrain τ _ _ => exact absurd hen.2.2.2.2.1 (hnoSp τ.spellId (by cases τ <;> decide))
        | _ =>
          first
          | exact absurd hen.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.1 (hnoSp _ (by decide))
          | exact absurd hen.2.2.2.2.2.2.2.1 (hnoSp _ (by decide))
    have hfp' : s'.fPos (.inl ()) = 0 := (hpost_inv hex2 hpost ⟨hh_m, hfp_m⟩).2
    have hAt := congrFun hdom.1 1; rw [hs2_fAt] at hAt
    have hEx : ∃ w ∈ s'.fAlive, s'.fPos w = 1 := by by_contra hno; simp [eotSummary, endTurn, hno] at hAt
    obtain ⟨w, _, hwP⟩ := hEx
    rcases w with u | e
    · rw [hfp'] at hwP; cases hwP
    · exact Empty.elim e

def hookF2Inst : FullTurnInst Unit Unit Empty (Fin 3) (Fin 2) where
  defaultHex := 0
  adj := adjStar3 -- `0—1` and `0—2`
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun t => if t == 0 then wMinion 2 1 1 else { wMinion 4 1 0 with flying := true }
  zombieType := 0
  inRange := fun _ h₁ h₂ => adjStar3 h₁ h₂
  orig := fun _ => 1
  orig_inj := by decide
  uType := fun _ => 0
  eh := fun _ => 0
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => 1
  eHp := fun _ => 2
  eHp_pos := by decide
  initTerrains := fun τ => match τ with | .firestorm => some 2 | _ => none
  initHand := {.wing_clip, .stumble}
  initReinf := 0
  initMana := 0
  allowCycles := false

set_option maxHeartbeats 400000 in
/-- **Global Necessity Witness (f2) (`hook_f2_necessary_pre_displacement_wing_clip`)**:
Flying enemy `e` (`defense = 4, hp = 2`) starts on plain hex `0`; `firestorm` sits on `2`;
friendly `u` sits on `1`. Casting `wing_clip` FIRST (while `e` is on plain hex `0`), then chipping
`e` (`1 < 2`) and `stumble`-ing `e` onto `firestorm` at `2` is legal in `game.py:8598`.
**Global impossibility**: NO legal operational trace `T' = pre ++ post` omitting Hook (f2) (where
`pre` forbids `.castWingClip` and `post` forbids `.castStumble`) can dominate `s_end`! -/
theorem hook_f2_necessary_pre_displacement_wing_clip :
    ∃ (T : List (FullAct Unit Unit Empty (Fin 3) (Fin 2)))
      (s_end : FullTurnSt Unit Unit Empty (Fin 3) (Fin 2)),
      FullExec hookF2Inst (initSt hookF2Inst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookF2Inst s_end).enemyPos () = 2 ∧
      (eotSummary hookF2Inst s_end).enemyDur () = { wingClip := true } ∧
      ∀ (pre post : List (FullAct Unit Unit Empty (Fin 3) (Fin 2)))
        (s' : FullTurnSt Unit Unit Empty (Fin 3) (Fin 2)),
        FullExec hookF2Inst (initSt hookF2Inst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .castWingClip _ => False | _ => True) →
        (∀ a ∈ post, match a with | .castStumble _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookF2Inst s') (eotSummary hookF2Inst s_end) := by
  let a1 : FullAct Unit Unit Empty (Fin 3) (Fin 2) := .castWingClip ()
  let a2 : FullAct Unit Unit Empty (Fin 3) (Fin 2) := .attack (.inl ()) () 1
  let a3 : FullAct Unit Unit Empty (Fin 3) (Fin 2) := .castStumble () 2
  let s0 := initSt hookF2Inst
  let s1 := apply hookF2Inst s0 a1
  let s2 := apply hookF2Inst s1 a2
  let s3 := apply hookF2Inst s2 a3
  have hen1 : enabled hookF2Inst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [hookF2Inst], by simp [s0, initSt, hookF2Inst],
            by rintro ⟨τ, hτ⟩; cases τ <;> simp [s0, initSt, hookF2Inst] at hτ,
            ⟨by simp [s0, initSt, hookF2Inst], by simp [s0, initSt, hookF2Inst, wMinion, SpellId.isCantrip, SpellId.manaCost]⟩⟩
  have hen2 : enabled hookF2Inst s1 a2 := by
    refine ⟨by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, chargeSpell, initSt, hookF2Inst, wMinion],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by simp [s1, s0, a1, apply, chargeSpell, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s1, s0, a1, apply, chargeSpell, initSt, hookF2Inst, wMinion] at h,
            by simp [s1, s0, a1, apply, chargeSpell, initSt, hookF2Inst, adjStar3],
            by rintro _ ⟨e', _, ht, _⟩; simp [s1, s0, a1, apply, chargeSpell, initSt, hookF2Inst] at ht⟩
  have hen3 : enabled hookF2Inst s2 a3 := by
    refine ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion],
            by simp [hookF2Inst],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion],
            by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion, adjStar3],
            ?_,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion],
             by simp [hookF2Inst],
             by intro τ hτ; cases τ <;> simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion] at hτ
                simp [terrainAllowsEntry, eStats, effectiveEnemyStats, hookF2Inst, wMinion]⟩,
            ⟨by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion, SpellId.isDuration],
             by simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion, SpellId.isDuration, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
    · simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion] at hw hpos
      subst hw; simp at hpos
    · simp [s2, s1, s0, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion] at hpos
  have hs3_epos : (eotSummary hookF2Inst s3).enemyPos () = 2 := by
    simp [eotSummary, endTurn, s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion]
  have hs3_edur : (eotSummary hookF2Inst s3).enemyDur () = { wingClip := true } := by
    simp [eotSummary, endTurn, s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion, EnemyDurs.empty]
  refine ⟨[a1, a2, a3], s3, .cons hen1 (.cons hen2 (.cons hen3 (.nil s3))), ?_, hs3_epos, hs3_edur, ?_⟩
  · unfold LegalEndTurn
    simp [s3, s2, s1, s0, a3, a2, a1, apply, noteAction, chargeSpell, applyCombatStrike, applyDirectDmg, initSt, hookF2Inst, fStats, effectiveFriendlyStats, wMinion, SpellId.isCantrip, SpellId.manaCost, SpellId.isDuration]
  · intro pre post s' hex' _ hpre hpost hdom
    obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
    -- Along `pre` (no `.castWingClip`): `wingClip = false`, `firestorm = some 2`!
    have hpre_inv : ∀ {sa sb : FullTurnSt Unit Unit Empty (Fin 3) (Fin 2)} {ls : List _},
        FullExec hookF2Inst sa ls sb →
        (∀ a ∈ ls, match a with | .castWingClip _ => False | _ => True) →
        (sa.hand ≤ {.wing_clip, .stumble} ∧ sa.terrains .firestorm = some 2 ∧ (sa.eDur ()).wingClip = false) →
        (sb.hand ≤ {.wing_clip, .stumble} ∧ sb.terrains .firestorm = some 2 ∧ (sb.eDur ()).wingClip = false) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfire, hwc⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoW := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .wing_clip → sp ≠ .stumble → sp ∉ s.hand := by
          intro sp h1 h2 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
        cases a with
        | move w _ _ =>
          exact ⟨by simp only [apply, noteAction_hand]; exact hh,
                 by simpa [apply, (noteAction_board_eq s w).2.2.2.2.2.2.2.2.2.1] using hfire,
                 by simp only [apply]; unfold noteAction; cases s.lastMover with | none => exact hwc | some _ => dsimp only; split_ifs <;> exact hwc⟩
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack w e fa =>
          have hat := attack_preserves_fields hookF2Inst s w e fa
          exact ⟨hat.1.symm ▸ hh, (congrFun hat.2.2.2.2.2.1 .firestorm).trans hfire,
                 (hat.2.2.2.2.2.2.2.1 ()).trans hwc⟩
        | exile _ => exact ⟨hh, hfire, hwc⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfire, hwc⟩
        | castWingClip _ => exact absurd hnoW id
        | castStumble _ _ =>
          exact ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh, hfire, hwc⟩
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookF2Inst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookF2Inst s _ _ hen rfl) (hnoSp _ (by decide) (by decide))
    obtain ⟨hh_m, hfire_m, hwc_m⟩ := hpre_inv hex1 hpre ⟨le_rfl, rfl, rfl⟩
    -- Along `post` (no `.castStumble`): `ePos () = sm.ePos ()`, `firestorm = some 2`, and if `sm.ePos () = 2` then `wingClip = false`!
    have hpost_inv : ∀ {sa sb : FullTurnSt Unit Unit Empty (Fin 3) (Fin 2)} {ls : List _},
        FullExec hookF2Inst sa ls sb →
        (∀ a ∈ ls, match a with | .castStumble _ _ => False | _ => True) →
        (sa.hand ≤ {.wing_clip, .stumble} ∧ sa.terrains .firestorm = some 2 ∧
         sa.ePos () = sm.ePos () ∧ (sm.ePos () = 2 → (sa.eDur ()).wingClip = false)) →
        (sb.hand ≤ {.wing_clip, .stumble} ∧ sb.terrains .firestorm = some 2 ∧
         sb.ePos () = sm.ePos () ∧ (sm.ePos () = 2 → (sb.eDur ()).wingClip = false)) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hfire, hep, hwc⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoS := hcl a List.mem_cons_self
        have hnoSp : ∀ sp, sp ≠ .wing_clip → sp ≠ .stumble → sp ∉ s.hand := by
          intro sp h1 h2 hm; have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
        cases a with
        | move w _ _ =>
          exact ⟨by simp only [apply, noteAction_hand]; exact hh,
                 by simpa [apply, (noteAction_board_eq s w).2.2.2.2.2.2.2.2.2.1] using hfire,
                 by simpa [apply, (noteAction_board_eq s w).2.2.2.2.2.2.2.2.1] using hep,
                 fun h2 => by simp only [apply]; unfold noteAction; cases s.lastMover with | none => exact hwc h2 | some _ => dsimp only; split_ifs <;> exact hwc h2⟩
        | moveCycle _ _ => exact absurd hen.1 (by decide)
        | attack w e fa =>
          have hat := attack_preserves_fields hookF2Inst s w e fa
          exact ⟨hat.1.symm ▸ hh, (congrFun hat.2.2.2.2.2.1 .firestorm).trans hfire,
                 (congrFun hat.2.2.2.2.1 ()).trans hep, fun h2 => (hat.2.2.2.2.2.2.2.1 ()).trans (hwc h2)⟩
        | exile _ => exact ⟨hh, hfire, hep, hwc⟩
        | spawnUnit slot _ _ _ => exact Empty.elim slot
        | castRaiseZombie _ slot _ => exact Empty.elim slot
        | discard _ => exact ⟨le_trans (Multiset.erase_le _ _) hh, hfire, hep, hwc⟩
        | castStumble _ _ => exact absurd hnoS id
        | castWingClip _ =>
          refine ⟨le_trans (by simp [apply, chargeSpell]; split_ifs; exact le_rfl; exact Multiset.erase_le _ _) hh,
                  hfire, hep, fun h2 => ?_⟩
          exfalso; exact hen.2.2.2.1 ⟨.firestorm, by rw [hep, h2]; exact hfire⟩
        | castTerrain τ _ _ => exact absurd (enabled_spell_mem_hand hookF2Inst s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
        | _ => exact absurd (enabled_spell_mem_hand hookF2Inst s _ _ hen rfl) (hnoSp _ (by decide) (by decide))
    obtain ⟨_, _, hep', hwc'⟩ := hpost_inv hex2 hpost ⟨hh_m, hfire_m, rfl, fun _ => hwc_m⟩
    by_cases h2 : sm.ePos () = 2
    · have hEq := congrFun hdom.2.2.2.1 (); rw [hs3_edur] at hEq
      simp only [eotSummary, endTurn] at hEq
      by_cases hf : s'.eFate () = .keep
      · simp only [hf, ↓reduceIte] at hEq
        have := congrArg EnemyDurs.wingClip hEq; rw [hwc' h2] at this; cases this
      · simp only [hf, ↓reduceIte] at hEq
        have := congrArg EnemyDurs.wingClip hEq; simp [EnemyDurs.empty] at this
    · have hEq := congrFun hdom.2.2.1 (); rw [hs3_epos] at hEq
      simp only [eotSummary, endTurn, hep', hookF2Inst] at hEq
      by_cases hf : s'.eFate () = .keep
      · simp only [hf, ↓reduceIte] at hEq; exact h2 hEq
      · simp only [hf, ↓reduceIte] at hEq; cases hEq


section HooksC2A2

attribute [local simp] noteAction_eDmg noteAction_eCrit noteAction_eAbsorb noteAction_eUndying noteAction_eDur noteAction_eTaunt

@[local simp] private theorem chargeSpell_fAlive_hk {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (sp : SpellId) (wc : ℕ) : (chargeSpell s sp wc).fAlive = s.fAlive := rfl

private theorem fullExec_fAlive_subset_empty_slot {U E H T : Type}
    [Fintype U] [Fintype E] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E Empty H T)
    {sa sb : FullTurnSt U E Empty H T} {ls : List (FullAct U E Empty H T)}
    (hls : FullExec I sa ls sb) : sb.fAlive ⊆ sa.fAlive := by
  have hkc : ∀ (y : FullTurnSt U E Empty H T) e, (applyKillCore I y e).fAlive = y.fAlive := by
    intro y e; unfold applyKillCore; split_ifs <;> rfl
  have hke : ∀ (y : FullTurnSt U E Empty H T) e, (applyKillEnemy I y e).fAlive = y.fAlive := by
    intro y e; unfold applyKillEnemy; dsimp only; split_ifs <;> first | rfl | exact hkc _ e
  have hdm : ∀ (y : FullTurnSt U E Empty H T) e d, (applyDirectDmg I y e d).fAlive = y.fAlive := by
    intro y e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | rfl | exact hke _ e
  have hun : ∀ (y : FullTurnSt U E Empty H T) e p, (applyUnsummonEnemy I y e p).fAlive = y.fAlive := by
    intro y e p; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | rfl | exact hdm _ e _ | exact hke _ e
  have hcs : ∀ (y : FullTurnSt U E Empty H T) w e d isSt, (applyCombatStrike I y w e d isSt).fAlive = y.fAlive := by
    intro y w e d isSt; unfold applyCombatStrike; dsimp only
    by_cases hA : e ∈ (noteAction y w).eAbsorb
    · simp only [hA, ↓reduceIte, noteAction_fAlive]
    · simp only [hA, ↓reduceIte]; cases isSt
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact (hdm _ e _).trans (noteAction_fAlive _ _)
      · simp only [↓reduceIte]; exact (hun _ e _).trans (noteAction_fAlive _ _)
  induction hls with
  | nil _ => exact Finset.Subset.rfl
  | @cons s _ a _ _ _ ih =>
    refine Finset.Subset.trans ih ?_
    cases a with
    | spawnUnit slot _ _ _ => exact Empty.elim slot
    | castRaiseZombie _ slot _ => exact Empty.elim slot
    | exile w => exact Finset.erase_subset w s.fAlive
    | move _ _ _ => simp only [apply, noteAction_fAlive]; exact Finset.Subset.rfl
    | moveCycle _ _ | discard _ => exact Finset.Subset.rfl
    | attack w e fa => simp only [apply]; split_ifs <;> rw [hcs]
    | castCleave w e | castSunder w e | castIntoTheVoid w e | castUnholyMight w e =>
      simp only [apply, hcs, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl
    | castFester e | castDismember e | castWildCardDmg e =>
      simp only [apply, hdm, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl
    | castUnsummon e | castWildCardUnsummon e =>
      simp only [apply, hun, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl
    | castTrap e _ =>
      simp only [apply]; split_ifs <;> (simp only [hdm, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl)
    | castTerrain _ _ _ | castTerraformFriendly _ _ _ =>
      simp only [apply, noteAction_fAlive, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl
    | _ => simp only [apply, chargeSpell_fAlive_hk]; exact Finset.Subset.rfl

private theorem act_cases_retreat {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (a : FullAct U E S H T)
    (hh : s.hand ≤ {.retreat}) (hen : enabled I s a) :
    (∃ w h st, a = .move w h st) ∨ (∃ M d, a = .moveCycle M d) ∨
    (∃ w e fa, a = .attack w e fa) ∨ (∃ w, a = .exile w) ∨
    (∃ sl t h anc, a = .spawnUnit sl t h anc) ∨ (∃ sp, a = .discard sp) ∨
    (∃ w h, a = .castRetreat w h) := by
  have hnoSp : ∀ sp, sp ≠ .retreat → sp ∉ s.hand := fun sp h1 hm => by
    have h3 := Multiset.subset_of_le hh hm; simp [h1] at h3
  cases a with
  | move w h st => exact Or.inl ⟨w, h, st, rfl⟩
  | moveCycle M d => exact Or.inr (Or.inl ⟨M, d, rfl⟩)
  | attack w e fa => exact Or.inr (Or.inr (Or.inl ⟨w, e, fa, rfl⟩))
  | exile w => exact Or.inr (Or.inr (Or.inr (Or.inl ⟨w, rfl⟩)))
  | spawnUnit sl t h anc => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨sl, t, h, anc, rfl⟩))))
  | discard sp => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨sp, rfl⟩)))))
  | castRetreat w h => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨w, h, rfl⟩)))))
  | castTerrain τ _ _ =>
    exact absurd (enabled_spell_mem_hand I s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide))
  | _ => exact absurd (enabled_spell_mem_hand I s _ _ hen rfl) (hnoSp _ (by decide))

private theorem act_cases_portal_reposition {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s : FullTurnSt U E S H T) (a : FullAct U E S H T)
    (hh : s.hand ≤ {.portal, .reposition}) (hen : enabled I s a) :
    (∃ w h st, a = .move w h st) ∨ (∃ M d, a = .moveCycle M d) ∨
    (∃ w e fa, a = .attack w e fa) ∨ (∃ w, a = .exile w) ∨
    (∃ sl t h anc, a = .spawnUnit sl t h anc) ∨ (∃ sp, a = .discard sp) ∨
    (∃ w₁ w₂, a = .castPortal w₁ w₂) ∨ (∃ w h, a = .castReposition w h) := by
  have hnoSp : ∀ sp, sp ≠ .portal → sp ≠ .reposition → sp ∉ s.hand := fun sp h1 h2 hm => by
    have h3 := Multiset.subset_of_le hh hm; simp [h1, h2] at h3
  cases a with
  | move w h st => exact Or.inl ⟨w, h, st, rfl⟩
  | moveCycle M d => exact Or.inr (Or.inl ⟨M, d, rfl⟩)
  | attack w e fa => exact Or.inr (Or.inr (Or.inl ⟨w, e, fa, rfl⟩))
  | exile w => exact Or.inr (Or.inr (Or.inr (Or.inl ⟨w, rfl⟩)))
  | spawnUnit sl t h anc => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨sl, t, h, anc, rfl⟩))))
  | discard sp => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨sp, rfl⟩)))))
  | castPortal w₁ w₂ => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨w₁, w₂, rfl⟩))))))
  | castReposition w h => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨w, h, rfl⟩))))))
  | castTerrain τ _ _ =>
    exact absurd (enabled_spell_mem_hand I s _ τ.spellId hen rfl) (hnoSp τ.spellId (by cases τ <;> decide) (by cases τ <;> decide))
  | _ => exact absurd (enabled_spell_mem_hand I s _ _ hen rfl) (hnoSp _ (by decide) (by decide))

/-! ### Hook (c2): Pre-exhaustion spawn anchor before combat-relay `retreat` -/

def adjStar5 (h₁ h₂ : Fin 5) : Bool :=
  (h₁ == 0 && h₂ != 0) || (h₂ == 0 && h₁ != 0)

def hookC2Inst : FullTurnInst (Fin 2) Unit Unit (Fin 5) (Fin 2) where
  defaultHex := 0
  adj := adjStar5
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun t => if t == 0 then { wMinion 1 0 1 with spawn := true } else wMinion 1 1 1
  zombieType := 1
  inRange := fun _ h₁ h₂ => adjStar5 h₁ h₂
  orig := fun u => if u == 0 then 0 else 2
  orig_inj := by decide
  uType := fun u => u
  eh := fun _ => 3
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => 1
  eHp := fun _ => 2
  eHp_pos := by decide
  initTerrains := fun _ => none
  initHand := {.retreat}
  initReinf := {1}
  initMana := 0
  allowCycles := false

theorem hook_c2_necessary_pre_exhaustion_spawn :
    ∃ (T : List (FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2)))
      (s_end : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)),
      FullExec hookC2Inst (initSt hookC2Inst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookC2Inst s_end).enemyFate () = .kill ∧
      (eotSummary hookC2Inst s_end).friendlyAt 0 = some (1, FriendlyDurs.empty) ∧
      (eotSummary hookC2Inst s_end).friendlyAt 1 = some (1, FriendlyDurs.empty) ∧
      (eotSummary hookC2Inst s_end).friendlyAt 4 = some (0, FriendlyDurs.empty) ∧
      ∀ (pre post : List (FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2)))
        (s' : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)),
        FullExec hookC2Inst (initSt hookC2Inst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .spawnUnit _ _ _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .attack _ _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookC2Inst s') (eotSummary hookC2Inst s_end) := by
  let a1 : FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2) := .spawnUnit () 1 1 (.inl 0)
  let a2 : FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2) := .attack (.inl 0) () 1
  let a3 : FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2) := .castRetreat (.inl 0) 4
  let a4 : FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2) := .move (.inl 1) 0 1
  let a5 : FullAct (Fin 2) Unit Unit (Fin 5) (Fin 2) := .attack (.inl 1) () 1
  let s0 := initSt hookC2Inst
  let s1 := apply hookC2Inst s0 a1
  let s2 := apply hookC2Inst s1 a2
  let s3 := apply hookC2Inst s2 a3
  let s4 := apply hookC2Inst s3 a4
  let s5 := apply hookC2Inst s4 a5
  have h1_eq : s1 = { s0 with
      fAlive := insert (.inr ()) s0.fAlive,
      fPos := Function.update s0.fPos (.inr ()) 1,
      fType := Function.update s0.fType (.inr ()) 1,
      fExhausted := insert (.inr ()) s0.fExhausted,
      fSpawned := insert (.inl 0) s0.fSpawned,
      fDur := Function.update s0.fDur (.inr ()) FriendlyDurs.empty,
      fMoveRem := Function.update s0.fMoveRem (.inr ()) 0,
      fFlurryRem := Function.update s0.fFlurryRem (.inr ()) 0,
      fStarRem := Function.update s0.fStarRem (.inr ()) 0,
      reinf := 0 } := by
    simp [s1, a1, apply, noteAction, s0, initSt, hookC2Inst, fStats, effectiveFriendlyStats, wMinion, adjStar5]
  have h2_eq : s2 = { s1 with
      fAttacked := insert (.inl 0) s1.fAttacked,
      fLastTarget := Function.update s1.fLastTarget (.inl 0) (some ()),
      eDmg := Function.update s1.eDmg () 1 } := by
    simp [s2, a2, apply, applyCombatStrike, applyDirectDmg, noteAction, h1_eq, s0, initSt, hookC2Inst, fStats, effectiveFriendlyStats, wMinion]
  have h3_eq : s3 = { s2 with
      fPos := Function.update s2.fPos (.inl 0) 4,
      fExhausted := insert (.inl 0) s2.fExhausted,
      hand := 0,
      mana := 1 } := by
    simp [s3, a3, apply, chargeSpell, h2_eq, h1_eq, s0, initSt, hookC2Inst, SpellId.isCantrip, SpellId.manaCost]
  have h4_eq : s4 = { s3 with
      fPos := Function.update s3.fPos (.inl 1) 0,
      fMoved := insert (.inl 1) s3.fMoved,
      fMoveRem := Function.update s3.fMoveRem (.inl 1) 0,
      lastMover := some (.inl 1) } := by
    simp [s4, a4, apply, noteAction, h3_eq, h2_eq, h1_eq, s0, initSt, hookC2Inst, wMinion]
  have h5_eq : s5 = { s4 with
      fAttacked := insert (.inl 1) s4.fAttacked,
      fLastTarget := Function.update s4.fLastTarget (.inl 1) (some ()),
      eFate := Function.update s4.eFate () .kill,
      eDmg := Function.update s4.eDmg () 2 } := by
    simp [s5, a5, apply, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, noteAction, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookC2Inst, fStats, effectiveFriendlyStats, wMinion]
  have hen1 : enabled hookC2Inst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt, hookC2Inst], ?_,
            ⟨by simp [s0, initSt, hookC2Inst], by simp [hookC2Inst], fun τ hτ => by simp [s0, initSt, hookC2Inst] at hτ⟩,
            by simp [s0, initSt], by simp [s0, initSt],
            Or.inl ⟨by simp [fStats, effectiveFriendlyStats, s0, initSt, hookC2Inst, wMinion],
                    by simp [s0, initSt, hookC2Inst, adjStar5]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
    · rcases w with u | sl
      · fin_cases u <;> simp [s0, initSt, hookC2Inst] at hpos
      · simp [s0, initSt] at hw
    · simp [s0, initSt, hookC2Inst] at hpos
  have hen2 : enabled hookC2Inst s1 a2 := by
    rw [h1_eq]
    refine ⟨by simp [s0, initSt], by simp [s0, initSt],
            by simp [fStats, effectiveFriendlyStats, s0, initSt, hookC2Inst, wMinion],
            by simp [s0, initSt], by simp [s0, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s0, initSt, hookC2Inst, wMinion] at h,
            by simp [s0, initSt, hookC2Inst, adjStar5],
            by rintro _ ⟨e', _, ht, _⟩; simp [s0, initSt, hookC2Inst] at ht⟩
  have hen3 : enabled hookC2Inst s2 a3 := by
    rw [h2_eq, h1_eq]
    refine ⟨by simp [s0, initSt], by simp [fIsMinion, s0, initSt, hookC2Inst, wMinion],
            by simp [s0, initSt], by simp [s0, initSt, hookC2Inst, adjStar5], ?_,
            ⟨by simp [s0, initSt, hookC2Inst], by simp [hookC2Inst], fun τ hτ => by simp [s0, initSt, hookC2Inst] at hτ⟩,
            ⟨by simp [s0, initSt, hookC2Inst], by simp [s0, initSt, hookC2Inst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
    · rcases w with u | sl
      · fin_cases u <;> simp [s0, initSt, hookC2Inst] at hpos
      · simp at hpos
    · simp [s0, initSt, hookC2Inst] at hpos
  have hen4 : enabled hookC2Inst s3 a4 := by
    rw [h3_eq, h2_eq, h1_eq]
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt],
            by rintro ⟨_, e, _, hst, _⟩; simp [s0, initSt, hookC2Inst] at hst,
            by simp [s0, initSt, hookC2Inst, wMinion], ?_, ?_⟩
    · have hp : Function.update (Function.update s0.fPos (.inr ()) 1) (.inl 0) 4 (.inl 1) = 2 := by simp [s0, initSt, hookC2Inst]
      simpa [hp] using WalkPath.step (by decide)
        ⟨by simp [s0, initSt, hookC2Inst], by simp [hookC2Inst], fun τ hτ => by simp [s0, initSt, hookC2Inst] at hτ⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s0, initSt, hookC2Inst] at hm) (WalkPath.refl 0 0)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · rcases w with u | sl
        · fin_cases u <;> simp [s0, initSt, hookC2Inst] at hpos
        · simp at hpos
      · simp [s0, initSt, hookC2Inst] at hpos
  have hen5 : enabled hookC2Inst s4 a5 := by
    rw [h4_eq, h3_eq, h2_eq, h1_eq]
    refine ⟨by simp [s0, initSt], by simp [s0, initSt],
            by simp [fStats, effectiveFriendlyStats, s0, initSt, hookC2Inst, wMinion],
            by simp [s0, initSt], by simp [s0, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s0, initSt, hookC2Inst, wMinion] at h,
            by simp [s0, initSt, hookC2Inst, adjStar5],
            by rintro _ ⟨e', _, ht, _⟩; simp [s0, initSt, hookC2Inst] at ht⟩
  have hs5_ef : (eotSummary hookC2Inst s5).enemyFate () = .kill := by
    simp [eotSummary, endTurn, h5_eq]
  have hs5_at0 : (eotSummary hookC2Inst s5).friendlyAt 0 = some (1, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookC2Inst s5).fAlive, (endTurn hookC2Inst s5).fPos w = 0 :=
      ⟨.inl 1, by simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt],
       by simp [endTurn, h5_eq, h4_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | slot
    · rw [hW] at hch; fin_cases u
      · simp [endTurn, h5_eq, h4_eq, h3_eq] at hch
      · simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookC2Inst]
    · rw [hW] at hch; simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq] at hch
  have hs5_at1 : (eotSummary hookC2Inst s5).friendlyAt 1 = some (1, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookC2Inst s5).fAlive, (endTurn hookC2Inst s5).fPos w = 1 :=
      ⟨.inr (), by simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq],
       by simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | slot
    · rw [hW] at hch; fin_cases u <;> simp [endTurn, h5_eq, h4_eq, h3_eq] at hch
    · simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq]
  have hs5_at4 : (eotSummary hookC2Inst s5).friendlyAt 4 = some (0, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookC2Inst s5).fAlive, (endTurn hookC2Inst s5).fPos w = 4 :=
      ⟨.inl 0, by simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt],
       by simp [endTurn, h5_eq, h4_eq, h3_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | slot
    · rw [hW] at hch; fin_cases u
      · simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookC2Inst]
      · simp [endTurn, h5_eq, h4_eq] at hch
    · rw [hW] at hch; simp [endTurn, h5_eq, h4_eq, h3_eq, h2_eq, h1_eq] at hch
  refine ⟨[a1, a2, a3, a4, a5], s5, .cons hen1 (.cons hen2 (.cons hen3 (.cons hen4 (.cons hen5 (.nil s5))))),
          by unfold LegalEndTurn; simp [h5_eq, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookC2Inst],
          hs5_ef, hs5_at0, hs5_at1, hs5_at4, ?_⟩
  clear h1_eq h2_eq h3_eq h4_eq h5_eq hen1 hen2 hen3 hen4 hen5
  intro pre post s' hex' _ hpre hpost hdom
  obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
  have hpre_inv : ∀ {sa sb : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)} {ls : List _},
      FullExec hookC2Inst sa ls sb →
      (∀ a ∈ ls, match a with | .spawnUnit _ _ _ _ => False | _ => True) →
      (sa.hand ≤ {.retreat} ∧ Sum.inr () ∉ sa.fAlive ∧
       sa.fType (.inl 0) = 0 ∧ sa.fType (.inl 1) = 1 ∧
       sa.fSpawnGrant = ∅ ∧ (∀ w, sa.fLesserGrant w = 0) ∧ (∀ w, sa.fFarGrant w = 0) ∧
       sa.ePos () = 3 ∧ sa.eCrit () = 0 ∧ sa.eAbsorb = ∅ ∧ sa.eUndying = ∅ ∧
       (∀ w, sa.fDur w = FriendlyDurs.empty) ∧
       sa.fMoveRem (.inl 0) = 0 ∧ sa.fMoveRem (.inl 1) ≤ 1 ∧
       (Sum.inl 0 ∈ sa.fAlive ∧ Sum.inl 0 ∉ sa.fExhausted →
         sa.fPos (.inl 0) = 0 ∧ sa.fPos (.inl 1) = 2 ∧ sa.eFate () = .keep ∧
         (sa.eDmg () = 0 ∨ (sa.eDmg () = 1 ∧ Sum.inl 0 ∈ sa.fAttacked)))) →
      (sb.hand ≤ {.retreat} ∧ Sum.inr () ∉ sb.fAlive ∧
       sb.fType (.inl 0) = 0 ∧ sb.fType (.inl 1) = 1 ∧
       sb.fSpawnGrant = ∅ ∧ (∀ w, sb.fLesserGrant w = 0) ∧ (∀ w, sb.fFarGrant w = 0) ∧
       sb.ePos () = 3 ∧ sb.eCrit () = 0 ∧ sb.eAbsorb = ∅ ∧ sb.eUndying = ∅ ∧
       (∀ w, sb.fDur w = FriendlyDurs.empty) ∧
       sb.fMoveRem (.inl 0) = 0 ∧ sb.fMoveRem (.inl 1) ≤ 1 ∧
       (Sum.inl 0 ∈ sb.fAlive ∧ Sum.inl 0 ∉ sb.fExhausted →
         sb.fPos (.inl 0) = 0 ∧ sb.fPos (.inl 1) = 2 ∧ sb.eFate () = .keep ∧
         (sb.eDmg () = 0 ∨ (sb.eDmg () = 1 ∧ Sum.inl 0 ∈ sb.fAttacked)))) := by
    intro sa sb ls hls
    induction hls with
    | nil _ => intro _ h; exact h
    | @cons s _ a _ hen _ ih =>
      intro hcl ⟨hh, hns, ht0, ht1, hsg, hlg, hfg, hep, hcr, hab, hun, hfd, hmr0, hmr1, hkey⟩
      apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
      have hnoSp_a := hcl a List.mem_cons_self
      have hna_le : ∀ w u, (noteAction s w).fMoveRem u ≤ s.fMoveRem u := by
        intro w u; unfold noteAction; cases s.lastMover with
        | none => exact le_rfl
        | some prev =>
          dsimp only; split_ifs
          · by_cases hEq : u = prev; subst hEq; simp; simp [Function.update_of_ne hEq]
          · exact le_rfl
      rcases act_cases_retreat hookC2Inst s a hh hen with
        ⟨w, h, steps, rfl⟩ | ⟨M, d, rfl⟩ | ⟨w, e, fa, rfl⟩ | ⟨w, rfl⟩ | ⟨sl, t, h, anc, rfl⟩ | ⟨sp, rfl⟩ | ⟨w, h, rfl⟩
      · -- move
        have hna0 : (noteAction s w).fMoveRem (.inl 0) = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hna_le w (.inl 0))
        have hna1 : (noteAction s w).fMoveRem (.inl 1) ≤ 1 := le_trans (hna_le w (.inl 1)) hmr1
        refine ⟨by simp [apply, hh], by simp [apply, hns], by simp [apply, ht0], by simp [apply, ht1],
                by simp [apply, hsg], fun x => by simp [apply, hlg x], fun x => by simp [apply, hfg x],
                by simp [apply, hep], by simp [apply, hcr], by simp [apply, hab], by simp [apply, hun],
                fun x => by simp [apply, hfd x],
                by simp only [apply]; by_cases hEq : Sum.inl 0 = w
                   · subst hEq; simp [hna0]
                   · simp [Function.update_of_ne hEq, hna0],
                by simp only [apply]; by_cases hEq : Sum.inl 1 = w
                   · subst hEq; simp; omega
                   · simp [Function.update_of_ne hEq, hna1], ?_⟩
        intro ⟨ha0, hne0⟩
        simp only [apply, noteAction_fAlive, noteAction_fExhausted] at ha0 hne0
        obtain ⟨hp0, hp1, hef, hdmg⟩ := hkey ⟨ha0, hne0⟩
        exfalso
        rcases w with u | slot
        · match u with
          | 0 =>
            have hst0 : steps = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hen.2.2.2.2.2.1)
            subst hst0; cases hen.2.2.2.2.2.2.1
            exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 0, ha0, rfl⟩)
          | 1 =>
            have hle1 : steps ≤ 1 := le_trans hen.2.2.2.2.2.1 hmr1
            have hwp := hen.2.2.2.2.2.2.1; rw [hp1] at hwp
            cases hwp with
            | refl => exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 1, hen.1, hp1⟩)
            | @step _ _ h2 _ hadj _ _ hrest =>
              have hh2 : h2 = 0 := by fin_cases h2 <;> simp [hookC2Inst, adjStar5] at hadj; rfl
              subst hh2
              cases hrest with
              | refl => exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 0, ha0, hp0⟩)
              | step _ _ _ _ => omega
        · exact hns hen.1
      · exact absurd hen.1 (by decide)
      · -- attack
        have hna0 : (noteAction s w).fMoveRem (.inl 0) = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hna_le w (.inl 0))
        have hna1 : (noteAction s w).fMoveRem (.inl 1) ≤ 1 := le_trans (hna_le w (.inl 1)) hmr1
        have hst_w : (fStats hookC2Inst s w).flurry = false ∧ (fStats hookC2Inst s w).starCount = 0 ∧ (fStats hookC2Inst s w).attack = 1 := by
          rcases w with u | slot
          · match u with
            | 0 => simp [fStats, effectiveFriendlyStats, ht0, hfd, hookC2Inst, wMinion]
            | 1 => simp [fStats, effectiveFriendlyStats, ht1, hfd, hookC2Inst, wMinion]
          · exact absurd hen.1 hns
        have hcs_eq : apply hookC2Inst s (.attack w e fa) = applyCombatStrike hookC2Inst s w e 1 false := by
          simp only [apply, hst_w.1, hst_w.2.1, hst_w.2.2, Bool.false_eq_true, ↓reduceIte, Nat.lt_irrefl]
        have hcs_step : ∀ (x : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)), x.eAbsorb = ∅ → x.eUndying = ∅ →
            (applyDirectDmg hookC2Inst x () 1).hand = x.hand ∧
            (applyDirectDmg hookC2Inst x () 1).fAlive = x.fAlive ∧
            (applyDirectDmg hookC2Inst x () 1).fType = x.fType ∧
            (applyDirectDmg hookC2Inst x () 1).fSpawnGrant = x.fSpawnGrant ∧
            (applyDirectDmg hookC2Inst x () 1).fLesserGrant = x.fLesserGrant ∧
            (applyDirectDmg hookC2Inst x () 1).fFarGrant = x.fFarGrant ∧
            (applyDirectDmg hookC2Inst x () 1).ePos = x.ePos ∧
            (applyDirectDmg hookC2Inst x () 1).eCrit = x.eCrit ∧
            (applyDirectDmg hookC2Inst x () 1).eAbsorb = ∅ ∧
            (applyDirectDmg hookC2Inst x () 1).eUndying = ∅ ∧
            (applyDirectDmg hookC2Inst x () 1).fDur = x.fDur ∧
            (applyDirectDmg hookC2Inst x () 1).fExhausted = x.fExhausted ∧
            (applyDirectDmg hookC2Inst x () 1).fPos = x.fPos ∧
            (applyDirectDmg hookC2Inst x () 1).fMoveRem = x.fMoveRem := by
          intro x hxa hxu; unfold applyDirectDmg applyKillEnemy applyKillCore; dsimp only; split_ifs <;>
            exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by simp [hxa], by simp [hxu], rfl, rfl, rfl, rfl⟩
        have hcs_rw : applyCombatStrike hookC2Inst s w () 1 false =
            applyDirectDmg hookC2Inst { noteAction s w with
              fAttacked := insert w (noteAction s w).fAttacked,
              fLastTarget := Function.update (noteAction s w).fLastTarget w (some ()),
              eCrit := (noteAction s w).eCrit } () 1 := by
          unfold applyCombatStrike; dsimp only
          simp [hab, hcr]
        rw [hcs_eq, hcs_rw]
        have hp_all := hcs_step { noteAction s w with
              fAttacked := insert w (noteAction s w).fAttacked,
              fLastTarget := Function.update (noteAction s w).fLastTarget w (some ()),
              eCrit := (noteAction s w).eCrit } (by simp [hab]) (by simp [hun])
        refine ⟨by rw [hp_all.1]; simp [hh], by rw [hp_all.2.1]; simp [hns],
                by rw [hp_all.2.2.1]; simp [ht0], by rw [hp_all.2.2.1]; simp [ht1],
                by rw [hp_all.2.2.2.1]; simp [hsg], fun x => by rw [hp_all.2.2.2.2.1]; simp [hlg x],
                fun x => by rw [hp_all.2.2.2.2.2.1]; simp [hfg x],
                by rw [hp_all.2.2.2.2.2.2.1]; simp [hep], by rw [hp_all.2.2.2.2.2.2.2.1]; simp [hcr],
                hp_all.2.2.2.2.2.2.2.2.1, hp_all.2.2.2.2.2.2.2.2.2.1,
                fun x => by rw [hp_all.2.2.2.2.2.2.2.2.2.2.1]; simp [hfd x],
                by rw [hp_all.2.2.2.2.2.2.2.2.2.2.2.2.2]; exact hna0,
                by rw [hp_all.2.2.2.2.2.2.2.2.2.2.2.2.2]; exact hna1, ?_⟩
        intro ⟨ha0, hne0⟩
        rw [hp_all.2.1, noteAction_fAlive] at ha0
        rw [hp_all.2.2.2.2.2.2.2.2.2.2.2.1, noteAction_fExhausted] at hne0
        obtain ⟨hp0, hp1, hef, hdmg⟩ := hkey ⟨ha0, hne0⟩
        have hw0 : w = .inl 0 := by
          rcases w with u | slot
          · match u with
            | 0 => rfl
            | 1 => exfalso; have hrg := hen.2.2.2.2.2.2.1; rw [hp1, hep] at hrg; simp [hookC2Inst, adjStar5] at hrg
          · exact absurd hen.1 hns
        subst hw0
        rcases hdmg with hd0 | ⟨_, hatk⟩
        · refine ⟨by rw [hp_all.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [hp0],
                  by rw [hp_all.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [hp1], ?_, Or.inr ⟨?_, ?_⟩⟩
          · unfold applyDirectDmg; simp [hd0, hookC2Inst, hef]
          · unfold applyDirectDmg; simp [hd0, hookC2Inst]
          · unfold applyDirectDmg; simp [hd0, hookC2Inst]
        · have hna_atk : Sum.inl 0 ∉ s.fAttacked := by
            have h := hen.2.2.1; simp [hst_w.1, hst_w.2.1] at h; exact h.1
          exact absurd hatk hna_atk
      · -- exile
        refine ⟨hh, fun h => hns (Finset.mem_of_mem_erase h), ht0, ht1, hsg, hlg, hfg, hep, hcr, hab, hun, hfd, hmr0, hmr1, ?_⟩
        intro ⟨ha0, hne0⟩; exact hkey ⟨Finset.mem_of_mem_erase ha0, hne0⟩
      · exact absurd hnoSp_a id
      · exact ⟨le_trans (Multiset.erase_le _ _) hh, hns, ht0, ht1, hsg, hlg, hfg, hep, hcr, hab, hun, hfd, hmr0, hmr1, hkey⟩
      · -- castRetreat
        have hch : (chargeSpell s .retreat 0).hand ≤ {.retreat} ∧ (chargeSpell s .retreat 0).fAlive = s.fAlive ∧
            (chargeSpell s .retreat 0).fType = s.fType ∧ (chargeSpell s .retreat 0).fSpawnGrant = s.fSpawnGrant ∧
            (chargeSpell s .retreat 0).fLesserGrant = s.fLesserGrant ∧ (chargeSpell s .retreat 0).fFarGrant = s.fFarGrant ∧
            (chargeSpell s .retreat 0).ePos = s.ePos ∧ (chargeSpell s .retreat 0).eCrit = s.eCrit ∧
            (chargeSpell s .retreat 0).eAbsorb = s.eAbsorb ∧ (chargeSpell s .retreat 0).eUndying = s.eUndying ∧
            (chargeSpell s .retreat 0).fDur = s.fDur ∧ (chargeSpell s .retreat 0).fMoveRem = s.fMoveRem ∧
            (chargeSpell s .retreat 0).fExhausted = s.fExhausted ∧ (chargeSpell s .retreat 0).fPos = s.fPos ∧
            (chargeSpell s .retreat 0).eFate = s.eFate ∧ (chargeSpell s .retreat 0).eDmg = s.eDmg ∧
            (chargeSpell s .retreat 0).fAttacked = s.fAttacked := by
          unfold chargeSpell; dsimp only; split_ifs <;>
            first
            | exact ⟨hh, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
            | exact ⟨le_trans (Multiset.erase_le _ _) hh, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
        refine ⟨hch.1, hch.2.1.symm ▸ hns, hch.2.2.1.symm ▸ ht0, hch.2.2.1.symm ▸ ht1,
                hch.2.2.2.1.trans hsg, fun x => (congrFun hch.2.2.2.2.1 x).trans (hlg x),
                fun x => (congrFun hch.2.2.2.2.2.1 x).trans (hfg x),
                (congrFun hch.2.2.2.2.2.2.1 ()).trans hep, (congrFun hch.2.2.2.2.2.2.2.1 ()).trans hcr,
                hch.2.2.2.2.2.2.2.2.1.trans hab, hch.2.2.2.2.2.2.2.2.2.1.trans hun,
                fun x => (congrFun hch.2.2.2.2.2.2.2.2.2.2.1 x).trans (hfd x),
                (congrFun hch.2.2.2.2.2.2.2.2.2.2.2.1 (.inl 0)).trans hmr0,
                (congrFun hch.2.2.2.2.2.2.2.2.2.2.2.1 (.inl 1)).symm ▸ hmr1, ?_⟩
        intro ⟨ha0, hne0⟩
        simp only [apply, hch.2.1, hch.2.2.2.2.2.2.2.2.2.2.2.2.1, Finset.mem_insert, not_or] at ha0 hne0
        obtain ⟨hp0, hp1, hef, hdmg⟩ := hkey ⟨ha0, hne0.2⟩
        rcases w with u | slot
        · match u with
          | 0 => exact absurd rfl hne0.1
          | 1 =>
            exfalso; have hadj := hen.2.2.2.1; rw [hp1] at hadj
            have hh0 : h = 0 := by fin_cases h <;> simp [hookC2Inst, adjStar5] at hadj; rfl
            subst hh0; exact hen.2.2.2.2.1 (Or.inl ⟨.inl 0, ha0, hp0⟩)
        · exact absurd hen.1 hns
  obtain ⟨hh_m, hns_m, ht0_m, ht1_m, hsg_m, hlg_m, hfg_m, _, _, _, _, _, _, _, hkey_m⟩ :=
    hpre_inv hex1 hpre ⟨le_rfl, by simp [initSt], rfl, rfl, rfl, fun _ => rfl, fun _ => rfl, rfl, rfl, rfl, rfl, fun _ => rfl,
                        by simp [initSt, hookC2Inst, wMinion],
                        by simp [initSt, hookC2Inst, wMinion],
                        fun _ => ⟨rfl, rfl, rfl, Or.inl rfl⟩⟩
  by_cases h0_ok : Sum.inl 0 ∈ sm.fAlive ∧ Sum.inl 0 ∉ sm.fExhausted
  · have hef_m : sm.eFate () = .keep := (hkey_m h0_ok).2.2.1
    have hpost_ef : ∀ {sa sb : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)} {ls : List _},
        FullExec hookC2Inst sa ls sb →
        (∀ a ∈ ls, match a with | .attack _ _ _ => False | _ => True) →
        (sa.hand ≤ {.retreat} ∧ sa.eFate () = .keep) → (sb.hand ≤ {.retreat} ∧ sb.eFate () = .keep) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hef⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoA := hcl a List.mem_cons_self
        rcases act_cases_retreat hookC2Inst s a hh hen with
          ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩
        · exact ⟨by simp [apply, hh], by simp [apply, hef]⟩
        · exact absurd hen.1 (by decide)
        · exact absurd hnoA id
        · exact ⟨hh, hef⟩
        · exact ⟨by simp [apply, hh], by simp [apply, hef]⟩
        · exact ⟨le_trans (Multiset.erase_le _ _) hh, hef⟩
        · exact ⟨le_trans (by unfold apply chargeSpell; dsimp only; split_ifs <;> first | exact le_rfl | exact Multiset.erase_le _ _) hh,
                 by unfold apply chargeSpell; dsimp only; exact hef⟩
    have hef' : s'.eFate () = .keep := (hpost_ef hex2 hpost ⟨hh_m, hef_m⟩).2
    have hEq := congrFun hdom.2.1 (); rw [hs5_ef] at hEq
    simp [eotSummary, endTurn, hef'] at hEq
  · have hpost_ns : ∀ {sa sb : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)} {ls : List _},
        FullExec hookC2Inst sa ls sb →
        (sa.hand ≤ {.retreat} ∧ Sum.inr () ∉ sa.fAlive ∧
         (Sum.inl 0 ∉ sa.fAlive ∨ Sum.inl 0 ∈ sa.fExhausted) ∧
         sa.fType (.inl 1) = 1 ∧ sa.fSpawnGrant = ∅ ∧ (∀ w, sa.fLesserGrant w = 0) ∧ (∀ w, sa.fFarGrant w = 0)) →
        (sb.hand ≤ {.retreat} ∧ Sum.inr () ∉ sb.fAlive ∧
         (Sum.inl 0 ∉ sb.fAlive ∨ Sum.inl 0 ∈ sb.fExhausted) ∧
         sb.fType (.inl 1) = 1 ∧ sb.fSpawnGrant = ∅ ∧ (∀ w, sb.fLesserGrant w = 0) ∧ (∀ w, sb.fFarGrant w = 0)) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro h; exact h
      | @cons s _ a _ hen _ ih =>
        intro ⟨hh, hns, h0dead, ht1, hsg, hlg, hfg⟩
        apply ih
        rcases act_cases_retreat hookC2Inst s a hh hen with
          ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨w, e, fa, rfl⟩ | ⟨w, rfl⟩ | ⟨slot, t, h, anc, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩
        · exact ⟨by simp [apply, hh], by simp [apply, hns], by simpa [apply] using h0dead, by simp [apply, ht1], by simp [apply, hsg], fun x => by simp [apply, hlg x], fun x => by simp [apply, hfg x]⟩
        · exact absurd hen.1 (by decide)
        · have hcs_p : ∀ (x : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)) d isSt,
              (applyCombatStrike hookC2Inst x w e d isSt).hand = x.hand ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fAlive = x.fAlive ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fExhausted = x.fExhausted ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fType = x.fType ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fSpawnGrant = x.fSpawnGrant ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fLesserGrant = x.fLesserGrant ∧
              (applyCombatStrike hookC2Inst x w e d isSt).fFarGrant = x.fFarGrant := by
            intro x d isSt
            have hkc : ∀ y : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2),
                (applyKillCore hookC2Inst y e).hand = y.hand ∧ (applyKillCore hookC2Inst y e).fAlive = y.fAlive ∧
                (applyKillCore hookC2Inst y e).fExhausted = y.fExhausted ∧ (applyKillCore hookC2Inst y e).fType = y.fType ∧
                (applyKillCore hookC2Inst y e).fSpawnGrant = y.fSpawnGrant ∧ (applyKillCore hookC2Inst y e).fLesserGrant = y.fLesserGrant ∧
                (applyKillCore hookC2Inst y e).fFarGrant = y.fFarGrant := by
              intro y; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
            have hke : ∀ y : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2),
                (applyKillEnemy hookC2Inst y e).hand = y.hand ∧ (applyKillEnemy hookC2Inst y e).fAlive = y.fAlive ∧
                (applyKillEnemy hookC2Inst y e).fExhausted = y.fExhausted ∧ (applyKillEnemy hookC2Inst y e).fType = y.fType ∧
                (applyKillEnemy hookC2Inst y e).fSpawnGrant = y.fSpawnGrant ∧ (applyKillEnemy hookC2Inst y e).fLesserGrant = y.fLesserGrant ∧
                (applyKillEnemy hookC2Inst y e).fFarGrant = y.fFarGrant := by
              intro y; unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hkc _
            have hdm : ∀ (y : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)) d',
                (applyDirectDmg hookC2Inst y e d').hand = y.hand ∧ (applyDirectDmg hookC2Inst y e d').fAlive = y.fAlive ∧
                (applyDirectDmg hookC2Inst y e d').fExhausted = y.fExhausted ∧ (applyDirectDmg hookC2Inst y e d').fType = y.fType ∧
                (applyDirectDmg hookC2Inst y e d').fSpawnGrant = y.fSpawnGrant ∧ (applyDirectDmg hookC2Inst y e d').fLesserGrant = y.fLesserGrant ∧
                (applyDirectDmg hookC2Inst y e d').fFarGrant = y.fFarGrant := by
              intro y d'; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hke _
            have hun : ∀ (y : FullTurnSt (Fin 2) Unit Unit (Fin 5) (Fin 2)) p',
                (applyUnsummonEnemy hookC2Inst y e p').hand = y.hand ∧ (applyUnsummonEnemy hookC2Inst y e p').fAlive = y.fAlive ∧
                (applyUnsummonEnemy hookC2Inst y e p').fExhausted = y.fExhausted ∧ (applyUnsummonEnemy hookC2Inst y e p').fType = y.fType ∧
                (applyUnsummonEnemy hookC2Inst y e p').fSpawnGrant = y.fSpawnGrant ∧ (applyUnsummonEnemy hookC2Inst y e p').fLesserGrant = y.fLesserGrant ∧
                (applyUnsummonEnemy hookC2Inst y e p').fFarGrant = y.fFarGrant := by
              intro y p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hdm _ _ | exact hke _
            unfold applyCombatStrike; dsimp only
            by_cases hA : e ∈ (noteAction x w).eAbsorb
            · simp only [hA, ↓reduceIte]; simp
            · simp only [hA, ↓reduceIte]; cases isSt
              · simp only [Bool.false_eq_true, ↓reduceIte]; simpa using hdm _ _
              · simp only [↓reduceIte]; simpa using hun _ _
          simp only [apply]; split_ifs
          · have hp := hcs_p { s with fStarRem := Function.update s.fStarRem w (s.fStarRem w - 1) } 1 true
            exact ⟨hp.1.symm ▸ hh, hp.2.1.symm ▸ hns, by rw [hp.2.1, hp.2.2.1]; exact h0dead,
                   by rw [hp.2.2.2.1]; exact ht1, by rw [hp.2.2.2.2.1]; exact hsg,
                   fun x => by rw [hp.2.2.2.2.2.1]; exact hlg x, fun x => by rw [hp.2.2.2.2.2.2]; exact hfg x⟩
          · have hp := hcs_p { s with fFlurryRem := Function.update s.fFlurryRem w (s.fFlurryRem w - fa) } fa false
            exact ⟨hp.1.symm ▸ hh, hp.2.1.symm ▸ hns, by rw [hp.2.1, hp.2.2.1]; exact h0dead,
                   by rw [hp.2.2.2.1]; exact ht1, by rw [hp.2.2.2.2.1]; exact hsg,
                   fun x => by rw [hp.2.2.2.2.2.1]; exact hlg x, fun x => by rw [hp.2.2.2.2.2.2]; exact hfg x⟩
          · have hp := hcs_p s (fStats hookC2Inst s w).attack false
            exact ⟨hp.1.symm ▸ hh, hp.2.1.symm ▸ hns, by rw [hp.2.1, hp.2.2.1]; exact h0dead,
                   by rw [hp.2.2.2.1]; exact ht1, by rw [hp.2.2.2.2.1]; exact hsg,
                   fun x => by rw [hp.2.2.2.2.2.1]; exact hlg x, fun x => by rw [hp.2.2.2.2.2.2]; exact hfg x⟩
        · exact ⟨hh, fun h => hns (Finset.mem_of_mem_erase h),
                 h0dead.imp (fun h h1 => h (Finset.mem_of_mem_erase h1)) id, ht1, hsg, hlg, hfg⟩
        · exfalso
          rcases anc with u | sl
          · match u with
            | 0 =>
              rcases h0dead with hdead | hexh
              · exact hdead hen.2.2.2.2.1
              · exact hen.2.2.2.2.2.1 hexh
            | 1 =>
              rcases hen.2.2.2.2.2.2 with ⟨hsp, _⟩ | ⟨hsp, _⟩ | ⟨hsp, _⟩
              · simp [fStats, effectiveFriendlyStats, ht1, hsg, hookC2Inst, wMinion] at hsp
              · have := hlg (.inl 1); omega
              · have := hfg (.inl 1); omega
          · exact hns hen.2.2.2.2.1
        · exact ⟨le_trans (Multiset.erase_le _ _) hh, hns, h0dead, ht1, hsg, hlg, hfg⟩
        · have hch : (chargeSpell s .retreat 0).hand ≤ {.retreat} ∧ (chargeSpell s .retreat 0).fAlive = s.fAlive ∧
              (chargeSpell s .retreat 0).fExhausted = s.fExhausted ∧ (chargeSpell s .retreat 0).fType = s.fType ∧
              (chargeSpell s .retreat 0).fSpawnGrant = s.fSpawnGrant ∧ (chargeSpell s .retreat 0).fLesserGrant = s.fLesserGrant ∧
              (chargeSpell s .retreat 0).fFarGrant = s.fFarGrant := by
            unfold chargeSpell; dsimp only; split_ifs <;>
              first | exact ⟨hh, rfl, rfl, rfl, rfl, rfl, rfl⟩
                    | exact ⟨le_trans (Multiset.erase_le _ _) hh, rfl, rfl, rfl, rfl, rfl, rfl⟩
          exact ⟨hch.1, hch.2.1.symm ▸ hns,
                 h0dead.imp (fun h => hch.2.1.symm ▸ h) (fun h => by simp only [apply, hch.2.2.1]; exact Finset.mem_insert_of_mem h),
                 hch.2.2.2.1.symm ▸ ht1, hch.2.2.2.2.1.trans hsg,
                 fun x => (congrFun hch.2.2.2.2.2.1 x).trans (hlg x),
                 fun x => (congrFun hch.2.2.2.2.2.2 x).trans (hfg x)⟩
    have h0dead_m : Sum.inl 0 ∉ sm.fAlive ∨ Sum.inl 0 ∈ sm.fExhausted := by
      rcases not_and_or.mp h0_ok with h | h
      · exact Or.inl h
      · exact Or.inr (Classical.not_not.mp h)
    have hns' : Sum.inr () ∉ s'.fAlive := (hpost_ns hex2 ⟨hh_m, hns_m, h0dead_m, ht1_m, hsg_m, hlg_m, hfg_m⟩).2.1
    have getU : ∀ h : Fin 5, (eotSummary hookC2Inst s').friendlyAt h ≠ none →
        ∃ u : Fin 2, s'.fPos (.inl u) = h := by
      intro h hne
      have hEx : ∃ w ∈ (endTurn hookC2Inst s').fAlive, (endTurn hookC2Inst s').fPos w = h := by
        by_contra hno; exact hne (by simp only [eotSummary, hno, ↓reduceDIte])
      obtain ⟨w, hw, hp⟩ := hEx
      rcases w with u | slot
      · exact ⟨u, hp⟩
      · exact absurd hw hns'
    obtain ⟨u0, hp0⟩ := getU 0 (by rw [congrFun hdom.1 0, hs5_at0]; simp)
    obtain ⟨u1, hp1⟩ := getU 1 (by rw [congrFun hdom.1 1, hs5_at1]; simp)
    obtain ⟨u4, hp4⟩ := getU 4 (by rw [congrFun hdom.1 4, hs5_at4]; simp)
    have h01 : u0 ≠ u1 := fun hEq => by subst hEq; rw [hp0] at hp1; cases hp1
    have h04 : u0 ≠ u4 := fun hEq => by subst hEq; rw [hp0] at hp4; cases hp4
    have h14 : u1 ≠ u4 := fun hEq => by subst hEq; rw [hp1] at hp4; cases hp4
    fin_cases u0 <;> fin_cases u1 <;> fin_cases u4 <;> simp at h01 h04 h14

/-! ### Hook (a2): Combat-relay `portal` enabling follow-up `reposition` onto `firestorm` -/

def adjA2 (h₁ h₂ : Fin 5) : Bool :=
  (h₁ == 0 && (h₂ == 1 || h₂ == 2 || h₂ == 3)) ||
  (h₂ == 0 && (h₁ == 1 || h₁ == 2 || h₁ == 3))

def hookA2Inst : FullTurnInst (Fin 3) Unit Empty (Fin 5) (Fin 3) where
  defaultHex := 0
  adj := adjA2
  adj_symm := by decide
  adj_irrefl := by decide
  dist2 := fun h₁ h₂ => h₁ != h₂
  water := ∅
  graveyards := ∅
  typeStats := fun t =>
    if t == 0 then wMinion 1 0 0
    else if t == 1 then wMinion 4 0 0
    else wMinion 1 1 1
  zombieType := 0
  inRange := fun _ h₁ h₂ => adjA2 h₁ h₂
  orig := fun u => if u == 0 then 0 else if u == 1 then 4 else 2
  orig_inj := by decide
  uType := fun u => u
  eh := fun _ => 3
  eh_inj := by decide
  orig_ne_eh := by decide
  eType := fun _ => 0
  eHp := fun _ => 1
  eHp_pos := by decide
  initTerrains := fun τ => match τ with | .firestorm => some 1 | _ => none
  initHand := {.portal, .reposition}
  initReinf := 0
  initMana := 0
  allowCycles := false

theorem hook_a2_necessary_combat_relay_portal :
    ∃ (T : List (FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3)))
      (s_end : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)),
      FullExec hookA2Inst (initSt hookA2Inst) T s_end ∧
      LegalEndTurn s_end ∧
      (eotSummary hookA2Inst s_end).enemyFate () = .kill ∧
      (eotSummary hookA2Inst s_end).friendlyAt 0 = some (2, FriendlyDurs.empty) ∧
      (eotSummary hookA2Inst s_end).friendlyAt 1 = some (1, FriendlyDurs.empty) ∧
      (eotSummary hookA2Inst s_end).friendlyAt 4 = some (0, FriendlyDurs.empty) ∧
      ∀ (pre post : List (FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3)))
        (s' : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)),
        FullExec hookA2Inst (initSt hookA2Inst) (pre ++ post) s' →
        LegalEndTurn s' →
        (∀ a ∈ pre, match a with | .castPortal _ _ => False | _ => True) →
        (∀ a ∈ post, match a with | .attack _ _ _ => False | _ => True) →
        ¬ Dominates (eotSummary hookA2Inst s') (eotSummary hookA2Inst s_end) := by
  let a1 : FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3) := .castPortal (.inl 0) (.inl 1)
  let a2 : FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3) := .castReposition (.inl 1) 1
  let a3 : FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3) := .move (.inl 2) 0 1
  let a4 : FullAct (Fin 3) Unit Empty (Fin 5) (Fin 3) := .attack (.inl 2) () 1
  let s0 := initSt hookA2Inst
  let s1 := apply hookA2Inst s0 a1
  let s2 := apply hookA2Inst s1 a2
  let s3 := apply hookA2Inst s2 a3
  let s4 := apply hookA2Inst s3 a4
  have h1_eq : s1 = { s0 with
      fPos := Function.update (Function.update s0.fPos (.inl 0) 4) (.inl 1) 0,
      fExhausted := insert (.inl 0) (insert (.inl 1) s0.fExhausted),
      hand := {.reposition} } := by
    simp [s1, a1, apply, chargeSpell, s0, initSt, hookA2Inst, SpellId.isCantrip, SpellId.manaCost]
  have h2_eq : s2 = { s1 with
      fPos := Function.update s1.fPos (.inl 1) 1,
      fExhausted := insert (.inl 1) s1.fExhausted,
      hand := 0 } := by
    simp [s2, a2, apply, chargeSpell, h1_eq, s0, initSt, hookA2Inst, SpellId.isCantrip, SpellId.manaCost]
  have h3_eq : s3 = { s2 with
      fPos := Function.update s2.fPos (.inl 2) 0,
      fMoved := insert (.inl 2) s2.fMoved,
      fMoveRem := Function.update s2.fMoveRem (.inl 2) 0,
      lastMover := some (.inl 2) } := by
    simp [s3, a3, apply, noteAction, h2_eq, h1_eq, s0, initSt, hookA2Inst, wMinion]
  have h4_eq : s4 = { s3 with
      fAttacked := insert (.inl 2) s3.fAttacked,
      fLastTarget := Function.update s3.fLastTarget (.inl 2) (some ()),
      eFate := Function.update s3.eFate () .kill,
      eDmg := Function.update s3.eDmg () 1 } := by
    simp [s4, a4, apply, applyCombatStrike, applyDirectDmg, applyKillEnemy, applyKillCore, noteAction, h3_eq, h2_eq, h1_eq, s0, initSt, hookA2Inst, fStats, effectiveFriendlyStats, wMinion]
  have hen1 : enabled hookA2Inst s0 a1 := by
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by decide,
            by simp [fIsMinion, s0, initSt, hookA2Inst, wMinion],
            by simp [fIsMinion, s0, initSt, hookA2Inst, wMinion],
            ⟨by simp [s0, initSt, hookA2Inst], by simp [hookA2Inst],
             fun τ hτ => by cases τ <;> simp [s0, initSt, hookA2Inst] at hτ⟩,
            ⟨by simp [s0, initSt, hookA2Inst], by simp [hookA2Inst],
             fun τ hτ => by cases τ <;> simp [s0, initSt, hookA2Inst] at hτ⟩,
            ⟨by simp [s0, initSt, hookA2Inst],
             by simp [s0, initSt, hookA2Inst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
  have hen2 : enabled hookA2Inst s1 a2 := by
    rw [h1_eq]
    refine ⟨by simp [s0, initSt], by simp [fIsMinion, s0, initSt, hookA2Inst, wMinion],
            by simp [s0, initSt, hookA2Inst, adjA2], ?_,
            ⟨by simp [s0, initSt, hookA2Inst], by simp [hookA2Inst],
             fun τ hτ => by cases τ <;> simp [s0, initSt, hookA2Inst] at hτ
                            simp [terrainAllowsEntry, fStats, effectiveFriendlyStats, s0, initSt, hookA2Inst, wMinion, FriendlyDurs.empty]⟩,
            ⟨by simp, by simp [s0, initSt, hookA2Inst, SpellId.isCantrip, SpellId.manaCost]⟩⟩
    rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
    · rcases w with u | e
      · fin_cases u <;> simp [s0, initSt, hookA2Inst] at hpos
      · exact Empty.elim e
    · simp [s0, initSt, hookA2Inst] at hpos
  have hen3 : enabled hookA2Inst s2 a3 := by
    rw [h2_eq, h1_eq]
    refine ⟨by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt], by simp [s0, initSt],
            by rintro ⟨_, e, _, hst, _⟩; simp [s0, initSt, hookA2Inst] at hst,
            by simp [s0, initSt, hookA2Inst, wMinion], ?_, ?_⟩
    · have hp : Function.update (Function.update (Function.update s0.fPos (.inl 0) 4) (.inl 1) 0) (.inl 1) 1 (.inl 2) = 2 := by
        simp [s0, initSt, hookA2Inst]
      simpa [hp] using WalkPath.step (by decide)
        ⟨by simp [s0, initSt, hookA2Inst], by simp [hookA2Inst],
         fun τ hτ => by cases τ <;> simp [s0, initSt, hookA2Inst] at hτ⟩
        (by intro _ hm; simp [enemyHexes, livingEnemies, s0, initSt, hookA2Inst] at hm) (WalkPath.refl 0 0)
    · rintro (⟨w, hw, hpos⟩ | ⟨e, _, hpos⟩)
      · rcases w with u | e
        · fin_cases u <;> simp [s0, initSt, hookA2Inst] at hpos
        · exact Empty.elim e
      · simp [s0, initSt, hookA2Inst] at hpos
  have hen4 : enabled hookA2Inst s3 a4 := by
    rw [h3_eq, h2_eq, h1_eq]
    refine ⟨by simp [s0, initSt], by simp [s0, initSt],
            by simp [fStats, effectiveFriendlyStats, s0, initSt, hookA2Inst, wMinion],
            by simp [s0, initSt], by simp [s0, initSt],
            by intro h; simp [fStats, effectiveFriendlyStats, s0, initSt, hookA2Inst, wMinion] at h,
            by simp [s0, initSt, hookA2Inst, adjA2],
            by rintro _ ⟨e', _, ht, _⟩; simp [s0, initSt, hookA2Inst] at ht⟩
  have hs4_ef : (eotSummary hookA2Inst s4).enemyFate () = .kill := by
    simp [eotSummary, endTurn, h4_eq]
  have hs4_at0 : (eotSummary hookA2Inst s4).friendlyAt 0 = some (2, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookA2Inst s4).fAlive, (endTurn hookA2Inst s4).fPos w = 0 :=
      ⟨.inl 2, by simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt], by simp [endTurn, h4_eq, h3_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | e
    · rw [hW] at hch; fin_cases u
      · simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq] at hch
      · simp [endTurn, h4_eq, h3_eq, h2_eq] at hch
      · simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookA2Inst]
    · exact Empty.elim e
  have hs4_at1 : (eotSummary hookA2Inst s4).friendlyAt 1 = some (1, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookA2Inst s4).fAlive, (endTurn hookA2Inst s4).fPos w = 1 :=
      ⟨.inl 1, by simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt], by simp [endTurn, h4_eq, h3_eq, h2_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | e
    · rw [hW] at hch; fin_cases u
      · simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq] at hch
      · simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookA2Inst]
      · simp [endTurn, h4_eq, h3_eq] at hch
    · exact Empty.elim e
  have hs4_at4 : (eotSummary hookA2Inst s4).friendlyAt 4 = some (0, FriendlyDurs.empty) := by
    have hEx : ∃ w ∈ (endTurn hookA2Inst s4).fAlive, (endTurn hookA2Inst s4).fPos w = 4 :=
      ⟨.inl 0, by simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt], by simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq]⟩
    simp only [eotSummary, hEx, ↓reduceDIte, Option.some.injEq]
    have hch := Classical.choose_spec hEx
    rcases hW : Classical.choose hEx with u | e
    · rw [hW] at hch; fin_cases u
      · simp [endTurn, h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookA2Inst]
      · simp [endTurn, h4_eq, h3_eq, h2_eq] at hch
      · simp [endTurn, h4_eq, h3_eq] at hch
    · exact Empty.elim e
  refine ⟨[a1, a2, a3, a4], s4, .cons hen1 (.cons hen2 (.cons hen3 (.cons hen4 (.nil s4)))),
          by unfold LegalEndTurn; simp [h4_eq, h3_eq, h2_eq, h1_eq, s0, initSt, hookA2Inst],
          hs4_ef, hs4_at0, hs4_at1, hs4_at4, ?_⟩
  clear h1_eq h2_eq h3_eq h4_eq hen1 hen2 hen3 hen4
  intro pre post s' hex' _ hpre hpost hdom
  obtain ⟨sm, hex1, hex2⟩ := fullExec_split_append hex'
  have hpre_inv : ∀ {sa sb : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)} {ls : List _},
      FullExec hookA2Inst sa ls sb →
      (∀ a ∈ ls, match a with | .castPortal _ _ => False | _ => True) →
      (sa.hand ≤ {.portal, .reposition} ∧ sa.terrains .firestorm = some 1 ∧
       (∀ u : Fin 3, sa.fType (.inl u) = u) ∧ (∀ w, sa.fDur w = FriendlyDurs.empty) ∧
       sa.ePos () = 3 ∧
       sa.fMoveRem (.inl 0) = 0 ∧ sa.fMoveRem (.inl 1) = 0 ∧ sa.fMoveRem (.inl 2) ≤ 1 ∧
       (Sum.inl 0 ∈ sa.fAlive ∧ Sum.inl 2 ∈ sa.fAlive →
         sa.fPos (.inl 0) = 0 ∧ sa.fPos (.inl 1) = 4 ∧ sa.fPos (.inl 2) = 2 ∧ sa.eFate () = .keep)) →
      (sb.hand ≤ {.portal, .reposition} ∧ sb.terrains .firestorm = some 1 ∧
       (∀ u : Fin 3, sb.fType (.inl u) = u) ∧ (∀ w, sb.fDur w = FriendlyDurs.empty) ∧
       sb.ePos () = 3 ∧
       sb.fMoveRem (.inl 0) = 0 ∧ sb.fMoveRem (.inl 1) = 0 ∧ sb.fMoveRem (.inl 2) ≤ 1 ∧
       (Sum.inl 0 ∈ sb.fAlive ∧ Sum.inl 2 ∈ sb.fAlive →
         sb.fPos (.inl 0) = 0 ∧ sb.fPos (.inl 1) = 4 ∧ sb.fPos (.inl 2) = 2 ∧ sb.eFate () = .keep)) := by
    intro sa sb ls hls
    induction hls with
    | nil _ => intro _ h; exact h
    | @cons s _ a _ hen _ ih =>
      intro hcl ⟨hh, hfire, hty, hfd, hep, hmr0, hmr1, hmr2, hkey⟩
      apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
      have hnoP := hcl a List.mem_cons_self
      have hna_le : ∀ w u, (noteAction s w).fMoveRem u ≤ s.fMoveRem u := by
        intro w u; unfold noteAction; cases s.lastMover with
        | none => exact le_rfl
        | some prev =>
          dsimp only; split_ifs
          · by_cases hEq : u = prev; subst hEq; simp; simp [Function.update_of_ne hEq]
          · exact le_rfl
      rcases act_cases_portal_reposition hookA2Inst s a hh hen with
        ⟨w, h, steps, rfl⟩ | ⟨_, _, rfl⟩ | ⟨w, e, fa, rfl⟩ | ⟨w, rfl⟩ | ⟨sl, _, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨w, h, rfl⟩
      · -- move
        have hna0 : (noteAction s w).fMoveRem (.inl 0) = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hna_le w (.inl 0))
        have hna1 : (noteAction s w).fMoveRem (.inl 1) = 0 := Nat.eq_zero_of_le_zero (hmr1 ▸ hna_le w (.inl 1))
        have hna2 : (noteAction s w).fMoveRem (.inl 2) ≤ 1 := le_trans (hna_le w (.inl 2)) hmr2
        refine ⟨by simp only [apply, noteAction_hand]; exact hh, by simp [apply, hfire], fun u => by simp [apply, hty u],
                fun x => by simp [apply, hfd x], by simp [apply, hep],
                by simp only [apply]; by_cases hEq : Sum.inl 0 = w
                   · subst hEq; simp [hna0]
                   · simp [Function.update_of_ne hEq, hna0],
                by simp only [apply]; by_cases hEq : Sum.inl 1 = w
                   · subst hEq; simp [hna1]
                   · simp [Function.update_of_ne hEq, hna1],
                by simp only [apply]; by_cases hEq : Sum.inl 2 = w
                   · subst hEq; simp; omega
                   · simp [Function.update_of_ne hEq, hna2], ?_⟩
        intro ⟨ha0, ha2⟩
        simp only [apply, noteAction_fAlive] at ha0 ha2
        obtain ⟨hp0, hp1, hp2, hef⟩ := hkey ⟨ha0, ha2⟩
        exfalso
        rcases w with u | e
        · match u with
          | 0 =>
            have hst0 : steps = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hen.2.2.2.2.2.1)
            subst hst0; cases hen.2.2.2.2.2.2.1; exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 0, ha0, rfl⟩)
          | 1 =>
            have hst0 : steps = 0 := Nat.eq_zero_of_le_zero (hmr1 ▸ hen.2.2.2.2.2.1)
            subst hst0; cases hen.2.2.2.2.2.2.1; exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 1, hen.1, rfl⟩)
          | 2 =>
            have hle1 : steps ≤ 1 := le_trans hen.2.2.2.2.2.1 hmr2
            have hwp := hen.2.2.2.2.2.2.1; rw [hp2] at hwp
            cases hwp with
            | refl => exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 2, ha2, hp2⟩)
            | @step _ _ h2 _ hadj _ _ hrest =>
              have hh2 : h2 = 0 := by fin_cases h2 <;> simp [hookA2Inst, adjA2] at hadj; rfl
              subst hh2
              cases hrest with
              | refl => exact hen.2.2.2.2.2.2.2 (Or.inl ⟨.inl 0, ha0, hp0⟩)
              | step _ _ _ _ => omega
        · exact Empty.elim e
      · exact absurd hen.1 (by decide)
      · -- attack
        have hna0 : (noteAction s w).fMoveRem (.inl 0) = 0 := Nat.eq_zero_of_le_zero (hmr0 ▸ hna_le w (.inl 0))
        have hna1 : (noteAction s w).fMoveRem (.inl 1) = 0 := Nat.eq_zero_of_le_zero (hmr1 ▸ hna_le w (.inl 1))
        have hna2 : (noteAction s w).fMoveRem (.inl 2) ≤ 1 := le_trans (hna_le w (.inl 2)) hmr2
        have hcs_p : ∀ (x : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)) d isSt,
            (applyCombatStrike hookA2Inst x w e d isSt).hand = x.hand ∧
            (applyCombatStrike hookA2Inst x w e d isSt).terrains = x.terrains ∧
            (applyCombatStrike hookA2Inst x w e d isSt).fType = x.fType ∧
            (applyCombatStrike hookA2Inst x w e d isSt).fDur = x.fDur ∧
            (applyCombatStrike hookA2Inst x w e d isSt).ePos = x.ePos ∧
            (applyCombatStrike hookA2Inst x w e d isSt).fAlive = x.fAlive ∧
            (applyCombatStrike hookA2Inst x w e d isSt).fMoveRem = (noteAction x w).fMoveRem := by
          intro x d isSt
          have hkc : ∀ y : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3),
              (applyKillCore hookA2Inst y e).hand = y.hand ∧ (applyKillCore hookA2Inst y e).terrains = y.terrains ∧
              (applyKillCore hookA2Inst y e).fType = y.fType ∧ (applyKillCore hookA2Inst y e).fDur = y.fDur ∧
              (applyKillCore hookA2Inst y e).ePos = y.ePos ∧ (applyKillCore hookA2Inst y e).fAlive = y.fAlive ∧
              (applyKillCore hookA2Inst y e).fMoveRem = y.fMoveRem := by
            intro y; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
          have hke : ∀ y : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3),
              (applyKillEnemy hookA2Inst y e).hand = y.hand ∧ (applyKillEnemy hookA2Inst y e).terrains = y.terrains ∧
              (applyKillEnemy hookA2Inst y e).fType = y.fType ∧ (applyKillEnemy hookA2Inst y e).fDur = y.fDur ∧
              (applyKillEnemy hookA2Inst y e).ePos = y.ePos ∧ (applyKillEnemy hookA2Inst y e).fAlive = y.fAlive ∧
              (applyKillEnemy hookA2Inst y e).fMoveRem = y.fMoveRem := by
            intro y; unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hkc _
          have hdm : ∀ (y : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)) d',
              (applyDirectDmg hookA2Inst y e d').hand = y.hand ∧ (applyDirectDmg hookA2Inst y e d').terrains = y.terrains ∧
              (applyDirectDmg hookA2Inst y e d').fType = y.fType ∧ (applyDirectDmg hookA2Inst y e d').fDur = y.fDur ∧
              (applyDirectDmg hookA2Inst y e d').ePos = y.ePos ∧ (applyDirectDmg hookA2Inst y e d').fAlive = y.fAlive ∧
              (applyDirectDmg hookA2Inst y e d').fMoveRem = y.fMoveRem := by
            intro y d'; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hke _
          have hun : ∀ (y : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)) p',
              (applyUnsummonEnemy hookA2Inst y e p').hand = y.hand ∧ (applyUnsummonEnemy hookA2Inst y e p').terrains = y.terrains ∧
              (applyUnsummonEnemy hookA2Inst y e p').fType = y.fType ∧ (applyUnsummonEnemy hookA2Inst y e p').fDur = y.fDur ∧
              (applyUnsummonEnemy hookA2Inst y e p').ePos = y.ePos ∧ (applyUnsummonEnemy hookA2Inst y e p').fAlive = y.fAlive ∧
              (applyUnsummonEnemy hookA2Inst y e p').fMoveRem = y.fMoveRem := by
            intro y p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hdm _ _ | exact hke _
          unfold applyCombatStrike; dsimp only
          by_cases hA : e ∈ (noteAction x w).eAbsorb
          · simp only [hA, ↓reduceIte]; simp
          · simp only [hA, ↓reduceIte]; cases isSt
            · simp only [Bool.false_eq_true, ↓reduceIte]; simpa using hdm _ _
            · simp only [↓reduceIte]; simpa using hun _ _
        have hnot_both : ¬ (Sum.inl 0 ∈ s.fAlive ∧ Sum.inl 2 ∈ s.fAlive) := by
          rintro ⟨ha0, ha2⟩
          obtain ⟨_, _, hp2, _⟩ := hkey ⟨ha0, ha2⟩
          rcases w with u | e'
          · match u with
            | 0 => have := hen.2.2.1; simp [fStats, effectiveFriendlyStats, hty 0, hfd, hookA2Inst, wMinion] at this
            | 1 => have := hen.2.2.1; simp [fStats, effectiveFriendlyStats, hty 1, hfd, hookA2Inst, wMinion] at this
            | 2 => have hrg := hen.2.2.2.2.2.2.1; rw [hp2, hep] at hrg; simp [hookA2Inst, adjA2] at hrg
          · exact Empty.elim e'
        have hna_eq : ∀ {x : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)},
            x.lastMover = s.lastMover → x.fAlive = s.fAlive → x.fMoveRem = s.fMoveRem →
            (noteAction x w).fMoveRem = (noteAction s w).fMoveRem := by
          intro x h1 h2 h3; unfold noteAction; rw [h1, h2, h3]
          cases s.lastMover with
          | none => exact h3
          | some prev => dsimp only; split_ifs <;> first | rfl | exact h3
        simp only [apply]; split_ifs
        · let sx := { s with fStarRem := Function.update s.fStarRem w (s.fStarRem w - 1) }
          have hp := hcs_p sx 1 true
          have hnx : (noteAction sx w).fMoveRem = (noteAction s w).fMoveRem := hna_eq (x := sx) rfl rfl rfl
          exact ⟨hp.1.symm ▸ hh, (congrFun hp.2.1 .firestorm).trans hfire, fun u => by rw [hp.2.2.1]; exact hty u,
                 fun x => by rw [hp.2.2.2.1]; exact hfd x, by rw [hp.2.2.2.2.1]; exact hep,
                 by rw [hp.2.2.2.2.2.2, hnx]; exact hna0, by rw [hp.2.2.2.2.2.2, hnx]; exact hna1,
                 by rw [hp.2.2.2.2.2.2, hnx]; exact hna2,
                 fun h => False.elim (hnot_both (by rw [hp.2.2.2.2.2.1] at h; exact h))⟩
        · let sx := { s with fFlurryRem := Function.update s.fFlurryRem w (s.fFlurryRem w - fa) }
          have hp := hcs_p sx fa false
          have hnx : (noteAction sx w).fMoveRem = (noteAction s w).fMoveRem := hna_eq (x := sx) rfl rfl rfl
          exact ⟨hp.1.symm ▸ hh, (congrFun hp.2.1 .firestorm).trans hfire, fun u => by rw [hp.2.2.1]; exact hty u,
                 fun x => by rw [hp.2.2.2.1]; exact hfd x, by rw [hp.2.2.2.2.1]; exact hep,
                 by rw [hp.2.2.2.2.2.2, hnx]; exact hna0, by rw [hp.2.2.2.2.2.2, hnx]; exact hna1,
                 by rw [hp.2.2.2.2.2.2, hnx]; exact hna2,
                 fun h => False.elim (hnot_both (by rw [hp.2.2.2.2.2.1] at h; exact h))⟩
        · have hp := hcs_p s (fStats hookA2Inst s w).attack false
          exact ⟨hp.1.symm ▸ hh, (congrFun hp.2.1 .firestorm).trans hfire, fun u => by rw [hp.2.2.1]; exact hty u,
                 fun x => by rw [hp.2.2.2.1]; exact hfd x, by rw [hp.2.2.2.2.1]; exact hep,
                 by rw [hp.2.2.2.2.2.2]; exact hna0, by rw [hp.2.2.2.2.2.2]; exact hna1,
                 by rw [hp.2.2.2.2.2.2]; exact hna2,
                 fun h => False.elim (hnot_both (by rw [hp.2.2.2.2.2.1] at h; exact h))⟩
      · exact ⟨hh, hfire, hty, hfd, hep, hmr0, hmr1, hmr2,
               fun ⟨h0, h2⟩ => hkey ⟨Finset.mem_of_mem_erase h0, Finset.mem_of_mem_erase h2⟩⟩
      · exact Empty.elim sl
      · exact ⟨le_trans (Multiset.erase_le _ _) hh, hfire, hty, hfd, hep, hmr0, hmr1, hmr2, hkey⟩
      · exact absurd hnoP id
      · -- castReposition
        have hch : (chargeSpell s .reposition 0).hand ≤ {.portal, .reposition} ∧
            (chargeSpell s .reposition 0).terrains = s.terrains ∧ (chargeSpell s .reposition 0).fType = s.fType ∧
            (chargeSpell s .reposition 0).fDur = s.fDur ∧ (chargeSpell s .reposition 0).ePos = s.ePos ∧
            (chargeSpell s .reposition 0).fMoveRem = s.fMoveRem ∧ (chargeSpell s .reposition 0).fAlive = s.fAlive := by
          unfold chargeSpell; dsimp only; split_ifs <;>
            first | exact ⟨hh, rfl, rfl, rfl, rfl, rfl, rfl⟩
                  | exact ⟨le_trans (Multiset.erase_le _ _) hh, rfl, rfl, rfl, rfl, rfl, rfl⟩
        refine ⟨hch.1, (congrFun hch.2.1 .firestorm).trans hfire, fun u => (congrFun hch.2.2.1 (.inl u)).trans (hty u),
                fun x => (congrFun hch.2.2.2.1 x).trans (hfd x), (congrFun hch.2.2.2.2.1 ()).trans hep,
                (congrFun hch.2.2.2.2.2.1 (.inl 0)).trans hmr0, (congrFun hch.2.2.2.2.2.1 (.inl 1)).trans hmr1,
                (congrFun hch.2.2.2.2.2.1 (.inl 2)).symm ▸ hmr2, ?_⟩
        intro ⟨ha0, ha2⟩
        simp only [apply, hch.2.2.2.2.2.2] at ha0 ha2
        obtain ⟨hp0, hp1, hp2, hef⟩ := hkey ⟨ha0, ha2⟩
        exfalso
        rcases w with u | e
        · match u with
          | 0 =>
            have hadj := hen.2.2.1; rw [hp0] at hadj
            fin_cases h
            · simp [hookA2Inst, adjA2] at hadj
            · have hf1 := hen.2.2.2.2.1.2.2 .firestorm hfire
              simp [terrainAllowsEntry, fStats, effectiveFriendlyStats, hty 0, hfd, hookA2Inst, wMinion, FriendlyDurs.empty] at hf1
            · exact hen.2.2.2.1 (Or.inl ⟨.inl 2, ha2, hp2⟩)
            · exact hen.2.2.2.1 (Or.inr ⟨(), hef, hep⟩)
            · simp [hookA2Inst, adjA2] at hadj
          | 1 =>
            have hadj := hen.2.2.1; rw [hp1] at hadj
            fin_cases h <;> simp [hookA2Inst, adjA2] at hadj
          | 2 =>
            have hadj := hen.2.2.1; rw [hp2] at hadj
            have hh0 : h = 0 := by fin_cases h <;> simp [hookA2Inst, adjA2] at hadj; rfl
            subst hh0; exact hen.2.2.2.1 (Or.inl ⟨.inl 0, ha0, hp0⟩)
        · exact Empty.elim e
  obtain ⟨hh_m, _, _, _, _, _, _, _, hkey_m⟩ :=
    hpre_inv hex1 hpre ⟨le_rfl, rfl, fun _ => rfl, fun _ => rfl, rfl,
                        by simp [initSt, hookA2Inst, wMinion],
                        by simp [initSt, hookA2Inst, wMinion],
                        by simp [initSt, hookA2Inst, wMinion],
                        fun _ => ⟨rfl, rfl, rfl, rfl⟩⟩
  by_cases h02 : Sum.inl 0 ∈ sm.fAlive ∧ Sum.inl 2 ∈ sm.fAlive
  · have hef_m : sm.eFate () = .keep := (hkey_m h02).2.2.2
    have hpost_ef : ∀ {sa sb : FullTurnSt (Fin 3) Unit Empty (Fin 5) (Fin 3)} {ls : List _},
        FullExec hookA2Inst sa ls sb →
        (∀ a ∈ ls, match a with | .attack _ _ _ => False | _ => True) →
        (sa.hand ≤ {.portal, .reposition} ∧ sa.eFate () = .keep) →
        (sb.hand ≤ {.portal, .reposition} ∧ sb.eFate () = .keep) := by
      intro sa sb ls hls
      induction hls with
      | nil _ => intro _ h; exact h
      | @cons s _ a _ hen _ ih =>
        intro hcl ⟨hh, hef⟩
        apply ih (fun x hx => hcl x (List.mem_cons_of_mem _ hx))
        have hnoA := hcl a List.mem_cons_self
        rcases act_cases_portal_reposition hookA2Inst s a hh hen with
          ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨sl, _, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
        · exact ⟨by simp only [apply, noteAction_hand]; exact hh, by simp [apply, hef]⟩
        · exact absurd hen.1 (by decide)
        · exact absurd hnoA id
        · exact ⟨hh, hef⟩
        · exact Empty.elim sl
        · exact ⟨le_trans (Multiset.erase_le _ _) hh, hef⟩
        · exact ⟨le_trans (by unfold apply chargeSpell; dsimp only; split_ifs <;> first | exact le_rfl | exact Multiset.erase_le _ _) hh,
                 by unfold apply chargeSpell; dsimp only; exact hef⟩
        · exact ⟨le_trans (by unfold apply chargeSpell; dsimp only; split_ifs <;> first | exact le_rfl | exact Multiset.erase_le _ _) hh,
                 by unfold apply chargeSpell; dsimp only; exact hef⟩
    have hef' : s'.eFate () = .keep := (hpost_ef hex2 hpost ⟨hh_m, hef_m⟩).2
    have hEq := congrFun hdom.2.1 (); rw [hs4_ef] at hEq
    simp [eotSummary, endTurn, hef'] at hEq
  · have hsub := fullExec_fAlive_subset_empty_slot hookA2Inst hex2
    have h02' : ¬ (Sum.inl 0 ∈ s'.fAlive ∧ Sum.inl 2 ∈ s'.fAlive) :=
      fun ⟨h0, h2⟩ => h02 ⟨hsub h0, hsub h2⟩
    have getU : ∀ h : Fin 5, (eotSummary hookA2Inst s').friendlyAt h ≠ none →
        ∃ u : Fin 3, Sum.inl u ∈ s'.fAlive ∧ s'.fPos (.inl u) = h := by
      intro h hne
      have hEx : ∃ w ∈ (endTurn hookA2Inst s').fAlive, (endTurn hookA2Inst s').fPos w = h := by
        by_contra hno; exact hne (by simp only [eotSummary, hno, ↓reduceDIte])
      obtain ⟨w, hw, hp⟩ := hEx
      rcases w with u | e
      · exact ⟨u, hw, hp⟩
      · exact Empty.elim e
    obtain ⟨u0, ha0, hp0⟩ := getU 0 (by rw [congrFun hdom.1 0, hs4_at0]; simp)
    obtain ⟨u1, ha1, hp1⟩ := getU 1 (by rw [congrFun hdom.1 1, hs4_at1]; simp)
    obtain ⟨u4, ha4, hp4⟩ := getU 4 (by rw [congrFun hdom.1 4, hs4_at4]; simp)
    have h01 : u0 ≠ u1 := fun hEq => by subst hEq; rw [hp0] at hp1; cases hp1
    have h04 : u0 ≠ u4 := fun hEq => by subst hEq; rw [hp0] at hp4; cases hp4
    have h14 : u1 ≠ u4 := fun hEq => by subst hEq; rw [hp1] at hp4; cases hp4
    fin_cases u0 <;> fin_cases u1 <;> fin_cases u4 <;> simp at h01 h04 h14 <;>
      first | exact h02' ⟨ha0, ha1⟩ | exact h02' ⟨ha1, ha0⟩
            | exact h02' ⟨ha0, ha4⟩ | exact h02' ⟨ha4, ha0⟩
            | exact h02' ⟨ha1, ha4⟩ | exact h02' ⟨ha4, ha1⟩


end HooksC2A2

end Minions.SpellPipelineComplete
