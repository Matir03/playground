import MinionsRealize.SpellPipelineBase

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

section Pass4Commutation

/-! ### 1. `SameExceptMoveRem` + Lifting Across Non-Moving-`B` Executions -/

def SameExceptMoveRem {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (B : Finset (FUnit U S)) (s₁ s₂ : FullTurnSt U E S H T) : Prop :=
  s₂ = { s₁ with fMoveRem := s₂.fMoveRem, lastMover := s₂.lastMover } ∧
  (∀ w, w ∉ B → w ∈ s₁.fAlive → s₁.fMoveRem w ≤ s₂.fMoveRem w) ∧
  (∀ w, w ∉ B → w ∈ s₁.fAlive → s₂.lastMover = some w → s₁.lastMover = some w ∨ s₁.fMoveRem w = 0)

def actMovesW {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (w : FUnit U S) : Bool :=
  match a with
  | .move w' _ _ => decide (w' = w)
  | .moveCycle M _ => decide (w ∈ M)
  | _ => false

def lastMoverFinset {U E S H T : Type} (s : FullTurnSt U E S H T) : Finset (FUnit U S) :=
  match s.lastMover with
  | none => ∅
  | some w => {w}

theorem sameExceptMoveRem_refl {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (B : Finset (FUnit U S)) (s : FullTurnSt U E S H T) :
    SameExceptMoveRem B s s :=
  ⟨rfl, fun _ _ _ => le_rfl, fun _ _ _ h => Or.inl h⟩

theorem sameExceptMoveRem_mono {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    {B₁ B₂ : Finset (FUnit U S)} {s₁ s₂ : FullTurnSt U E S H T}
    (hsub : B₁ ⊆ B₂) (h : SameExceptMoveRem B₁ s₁ s₂) :
    SameExceptMoveRem B₂ s₁ s₂ :=
  ⟨h.1, fun w hw ha => h.2.1 w (fun hm => hw (hsub hm)) ha,
   fun w hw ha hlm => h.2.2 w (fun hm => hw (hsub hm)) ha hlm⟩

theorem sameExceptMoveRem_eot {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {B : Finset (FUnit U S)} {s₁ s₂ : FullTurnSt U E S H T}
    (h : SameExceptMoveRem B s₁ s₂) :
    eotSummary I s₂ = eotSummary I s₁ := by
  have h1 := h.1
  generalize s₂.fMoveRem = mr, s₂.lastMover = lm at h1
  subst h1; rfl

theorem noteAction_fMoveRem_le {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u w : FUnit U S) :
    (noteAction s u).fMoveRem w ≤ s.fMoveRem w := by
  unfold noteAction; cases s.lastMover with
  | none => exact le_rfl
  | some prev =>
    dsimp only; split_ifs
    · by_cases hEq : w = prev
      · subst hEq; simp
      · simp [Function.update_of_ne hEq]
    · exact le_rfl

theorem noteAction_lastMover_eq {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) :
    (noteAction s u).lastMover = s.lastMover := by
  unfold noteAction
  cases hlm : s.lastMover with
  | none => simp [hlm]
  | some prev => dsimp only; split_ifs <;> simp [hlm]

theorem noteAction_eq_struct {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) :
    noteAction s u = { s with fMoveRem := (noteAction s u).fMoveRem, lastMover := (noteAction s u).lastMover } := by
  unfold noteAction
  cases s with
  | mk fA fP fT fM fAt fEx fSp fLT fD fSG fLG fFG fMR fFR fSR lm eF eP eDm eCr eFB eAb eUn eSC eTa eSt eD ter blk omd nw hnd rnf mn im ra so =>
    cases lm with
    | none => rfl
    | some prev => dsimp only; split_ifs <;> rfl

@[local simp] theorem noteAction_fLastTarget {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).fLastTarget = s.fLastTarget := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_fFlurryRem {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).fFlurryRem = s.fFlurryRem := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_fStarRem {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).fStarRem = s.fStarRem := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eDmg {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eDmg = s.eDmg := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eCrit {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eCrit = s.eCrit := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eForceBack {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eForceBack = s.eForceBack := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eAbsorb {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eAbsorb = s.eAbsorb := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eUndying {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eUndying = s.eUndying := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eSoulCatcher {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eSoulCatcher = s.eSoulCatcher := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eTaunt {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eTaunt = s.eTaunt := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_eDur {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).eDur = s.eDur := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_oppManaDrains {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).oppManaDrains = s.oppManaDrains := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_necroWin {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).necroWin = s.necroWin := by
  rw [noteAction_eq_struct]
@[local simp] theorem noteAction_souls {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (s : FullTurnSt U E S H T) (u : FUnit U S) : (noteAction s u).souls = s.souls := by
  rw [noteAction_eq_struct]

theorem sameExceptMoveRem_noteAction {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    {B : Finset (FUnit U S)} {s₁ s₂ : FullTurnSt U E S H T}
    (h : SameExceptMoveRem B s₁ s₂) (u : FUnit U S) :
    SameExceptMoveRem B (noteAction s₁ u) (noteAction s₂ u) := by
  obtain ⟨hst, hmr, hlm⟩ := h
  have hfa : s₂.fAlive = s₁.fAlive := by rw [hst]
  have hst' : noteAction s₂ u = { noteAction s₁ u with
      fMoveRem := (noteAction s₂ u).fMoveRem, lastMover := (noteAction s₂ u).lastMover } := by
    have hna1 := noteAction_eq_struct s₁ u
    have hna2 := noteAction_eq_struct s₂ u
    generalize (noteAction s₁ u).fMoveRem = mr1, (noteAction s₁ u).lastMover = lm1 at hna1
    generalize (noteAction s₂ u).fMoveRem = mr2, (noteAction s₂ u).lastMover = lm2 at hna2
    rw [hna2, hst, hna1]
  refine ⟨hst', fun w hw hwa => ?_, fun w hw hwa h2 => ?_⟩
  · have hwa1 : w ∈ s₁.fAlive := by simpa [noteAction_fAlive] using hwa
    unfold noteAction
    cases hl2 : s₂.lastMover with
    | none => exact le_trans (noteAction_fMoveRem_le s₁ u w) (hmr w hw hwa1)
    | some p2 =>
      dsimp only; split_ifs with hc2
      · by_cases hEq2 : w = p2
        · subst hEq2; simp only [Function.update_self]
          rcases hlm w hw hwa1 hl2 with hl1 | hz1
          · rw [hl1]; dsimp only; rw [hfa] at hc2; simp [hc2]
          · have hle := noteAction_fMoveRem_le s₁ u w; rw [hz1] at hle
            have : (noteAction s₁ u).fMoveRem w = 0 := Nat.eq_zero_of_le_zero hle
            unfold noteAction at this; rw [this]
        · simp only [Function.update_of_ne hEq2]
          exact le_trans (noteAction_fMoveRem_le s₁ u w) (hmr w hw hwa1)
      · exact le_trans (noteAction_fMoveRem_le s₁ u w) (hmr w hw hwa1)
  · rw [noteAction_lastMover_eq] at h2 ⊢
    have hwa1 : w ∈ s₁.fAlive := by simpa [noteAction_fAlive] using hwa
    rcases hlm w hw hwa1 h2 with hl1 | hz1
    · exact Or.inl hl1
    · exact Or.inr (Nat.eq_zero_of_le_zero (hz1 ▸ noteAction_fMoveRem_le s₁ u w))

theorem fullExec_lift_sameExceptMoveRem {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (B : Finset (FUnit U S))
    {s₁ s₁' s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hrel : SameExceptMoveRem B s₁ s₂)
    (hnoB : ∀ a ∈ acts, ∀ w ∈ B, actMovesW a w = false)
    (hex : FullExec I s₁ acts s₁') :
    ∃ s₂', FullExec I s₂ acts s₂' ∧ SameExceptMoveRem B s₁' s₂' := by
  have hstep : ∀ {sa sb : FullTurnSt U E S H T} {a : FullAct U E S H T},
      SameExceptMoveRem B sa sb → (∀ w ∈ B, actMovesW a w = false) → enabled I sa a →
      enabled I sb a ∧ SameExceptMoveRem B (apply I sa a) (apply I sb a) := by
    intro sa sb a hR hnb hen
    have hke : ∀ (e : E) {x y : FullTurnSt U E S H T}, SameExceptMoveRem B x y →
        SameExceptMoveRem B (applyKillEnemy I x e) (applyKillEnemy I y e) := by
      intro e x y hxy
      have hkc : ∀ {x' y' : FullTurnSt U E S H T}, SameExceptMoveRem B x' y' →
          SameExceptMoveRem B (applyKillCore I x' e) (applyKillCore I y' e) := by
        intro x' y' h0; have h1 := h0.1; generalize y'.fMoveRem = mr, y'.lastMover = lm at h1 h0
        subst h1; unfold applyKillCore; split_ifs <;> exact ⟨rfl, h0.2.1, h0.2.2⟩
      have h1 := hxy.1; generalize y.fMoveRem = mr, y.lastMover = lm at h1 hxy
      subst h1; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact hkc ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact hkc hxy
    have hdm : ∀ (e : E) (d : ℕ) {x y : FullTurnSt U E S H T}, SameExceptMoveRem B x y →
        SameExceptMoveRem B (applyDirectDmg I x e d) (applyDirectDmg I y e d) := by
      intro e d x y hxy; have h1 := hxy.1; generalize y.fMoveRem = mr, y.lastMover = lm at h1 hxy
      subst h1; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact ⟨rfl, hxy.2.1, hxy.2.2⟩
    have hun : ∀ (e : E) (p : ℕ) {x y : FullTurnSt U E S H T}, SameExceptMoveRem B x y →
        SameExceptMoveRem B (applyUnsummonEnemy I x e p) (applyUnsummonEnemy I y e p) := by
      intro e p x y hxy; have h1 := hxy.1; generalize y.fMoveRem = mr, y.lastMover = lm at h1 hxy
      subst h1; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm e _ hxy
      · exact ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact hke e ⟨rfl, hxy.2.1, hxy.2.2⟩
      · exact ⟨rfl, hxy.2.1, hxy.2.2⟩
    have hcs : ∀ (w : FUnit U S) (e : E) (d : ℕ) (isSt : Bool) {x y : FullTurnSt U E S H T},
        SameExceptMoveRem B x y → SameExceptMoveRem B (applyCombatStrike I x w e d isSt) (applyCombatStrike I y w e d isSt) := by
      intro w e d isSt x y hxy
      have hna := sameExceptMoveRem_noteAction hxy w
      have hna1 := hna.1
      have hna2 := hna.2.1
      have hna3 := hna.2.2
      rw [hna1] at hna2 hna3
      unfold applyCombatStrike; dsimp only
      rw [hna1]
      by_cases hA : e ∈ (noteAction x w).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨rfl, hna2, hna3⟩
      · simp only [hA, ↓reduceIte]
        cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdm e _ ⟨rfl, hna2, hna3⟩
        · simp only [↓reduceIte]
          exact hun e _ ⟨rfl, hna2, hna3⟩
    have hch : ∀ sp wc {x y : FullTurnSt U E S H T}, SameExceptMoveRem B x y →
        SameExceptMoveRem B (chargeSpell x sp wc) (chargeSpell y sp wc) := by
      intro sp wc x y hxy; have h1 := hxy.1; generalize y.fMoveRem = mr, y.lastMover = lm at h1 hxy
      subst h1; unfold chargeSpell; split_ifs <;> exact ⟨rfl, hxy.2.1, hxy.2.2⟩
    have hst := hR.1
    generalize sb.fMoveRem = mr, sb.lastMover = lm at hst hR
    subst hst
    have hmr := hR.2.1
    have hlm := hR.2.2
    cases a with
    | move w h steps =>
      have hwNB : w ∉ B := fun hm => by have := hnb w hm; simp [actMovesW] at this
      have hen' : enabled I { sa with fMoveRem := mr, lastMover := lm } (.move w h steps) := by
        obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := hen
        exact ⟨h1, h2, h3, h4, h5, le_trans h6 (hmr w hwNB h1), h7, h8⟩
      refine ⟨hen', ?_⟩
      have hna := sameExceptMoveRem_noteAction hR w
      refine ⟨by simp only [apply]; rw [hna.1], fun u hu hua => ?_, fun u hu _ h2 => ?_⟩
      · simp only [apply]
        by_cases hEq : u = w
        · subst hEq; simp only [Function.update_self]; exact Nat.sub_le_sub_right (hna.2.1 u hu hua) steps
        · simp only [Function.update_of_ne hEq]; exact hna.2.1 u hu hua
      · simp only [apply] at h2 ⊢; exact Or.inl h2
    | moveCycle M dest =>
      have hMNB : ∀ w ∈ M, w ∉ B := fun w hw hm => by have := hnb w hm; simp [actMovesW, hw] at this
      have hen' : enabled I { sa with fMoveRem := mr, lastMover := lm } (.moveCycle M dest) := by
        obtain ⟨h1, h2, h3, h4, h5⟩ := hen
        refine ⟨h1, h2, fun w hw => ?_, h4, h5⟩
        obtain ⟨a1, a2, a3, a4, a5, a6⟩ := h3 w hw
        exact ⟨a1, a2, a3, a4, a5, walkPath_mono_steps (hmr w (hMNB w hw) a1) a6⟩
      refine ⟨hen', rfl, fun u hu hua => ?_, fun _ _ _ h2 => by simp [apply] at h2⟩
      simp only [apply]
      by_cases huM : u ∈ M
      · simp only [huM, ↓reduceIte, le_rfl]
      · simp only [huM, ↓reduceIte]
        by_cases hl2 : lm = some u
        · simp only [hl2, ↓reduceIte]
          rcases hlm u hu hua hl2 with hl1 | hz1
          · simp [hl1]
          · split_ifs <;> simp [hz1]
        · simp only [hl2, ↓reduceIte]; split_ifs <;> simp [hmr u hu hua]
    | attack w e fa =>
      refine ⟨hen, ?_⟩
      have hfs : fStats I { sa with fMoveRem := mr, lastMover := lm } w = fStats I sa w := rfl
      simp only [apply, hfs]; split_ifs
      · exact hcs w e 1 true ⟨rfl, hmr, hlm⟩
      · exact hcs w e fa false ⟨rfl, hmr, hlm⟩
      · exact hcs w e _ false hR
    | exile w =>
      refine ⟨hen, rfl, fun u hu hua => hmr u hu (Finset.mem_of_mem_erase hua),
              fun u hu hua => hlm u hu (Finset.mem_of_mem_erase hua)⟩
    | spawnUnit slot t h anc =>
      refine ⟨hen, ?_⟩
      have hna := sameExceptMoveRem_noteAction hR anc
      have hna1 := hna.1
      have hfs_na : fStats I (noteAction { sa with fMoveRem := mr, lastMover := lm } anc) anc = fStats I (noteAction sa anc) anc := by
        unfold fStats; rw [hna1]
      have hpos_na : (noteAction { sa with fMoveRem := mr, lastMover := lm } anc).fPos anc = (noteAction sa anc).fPos anc := by rw [hna1]
      have hlg_na : (noteAction { sa with fMoveRem := mr, lastMover := lm } anc).fLesserGrant anc = (noteAction sa anc).fLesserGrant anc := by rw [hna1]
      refine ⟨by simp only [apply, hfs_na, hpos_na, hlg_na]; rw [hna1], fun u hu hua => ?_, fun u hu hua h2 => ?_⟩
      · simp only [apply]
        by_cases hEq : u = Sum.inr slot
        · subst hEq; simp
        · simp only [Function.update_of_ne hEq]; exact hna.2.1 u hu ((Finset.mem_insert.mp hua).resolve_left hEq)
      · simp only [apply] at h2 ⊢
        by_cases hEq : u = Sum.inr slot
        · subst hEq; right; simp
        · have hua' : u ∈ (noteAction sa anc).fAlive := (Finset.mem_insert.mp hua).resolve_left hEq
          rcases hna.2.2 u hu hua' h2 with hl1 | hz1
          · exact Or.inl hl1
          · exact Or.inr (by simp [Function.update_of_ne hEq, hz1])
    | castRaiseZombie anc slot h =>
      refine ⟨hen, ?_⟩
      have hna := sameExceptMoveRem_noteAction (hch .raise_zombie 0 hR) anc
      have hna1 := hna.1
      have hpos_na : (noteAction (chargeSpell { sa with fMoveRem := mr, lastMover := lm } .raise_zombie 0) anc).fPos anc =
          (noteAction (chargeSpell sa .raise_zombie 0) anc).fPos anc := by rw [hna1]
      refine ⟨by simp only [apply, hpos_na]; rw [hna1], fun u hu hua => ?_, fun u hu hua h2 => ?_⟩
      · simp only [apply]
        by_cases hEq : u = Sum.inr slot
        · subst hEq; simp
        · simp only [Function.update_of_ne hEq]; exact hna.2.1 u hu ((Finset.mem_insert.mp hua).resolve_left hEq)
      · simp only [apply] at h2 ⊢
        by_cases hEq : u = Sum.inr slot
        · subst hEq; right; simp
        · have hua' : u ∈ (noteAction (chargeSpell sa .raise_zombie 0) anc).fAlive := (Finset.mem_insert.mp hua).resolve_left hEq
          rcases hna.2.2 u hu hua' h2 with hl1 | hz1
          · exact Or.inl hl1
          · exact Or.inr (by simp [Function.update_of_ne hEq, hz1])
    | castTerrain τ anc h =>
      have hna := sameExceptMoveRem_noteAction (hch τ.spellId 0 hR) anc
      exact ⟨hen, by simp only [apply]; rw [hna.1], hna.2.1, hna.2.2⟩
    | castTerraformFriendly τ anc h =>
      have hna := sameExceptMoveRem_noteAction (hch .terraform 0 hR) anc
      exact ⟨hen, by simp only [apply]; rw [hna.1], hna.2.1, hna.2.2⟩
    | castCleave w e => exact ⟨hen, hcs w e 1 false (hch .cleave _ hR)⟩
    | castSunder w e => exact ⟨hen, hcs w e 2 false (hch .sunder _ hR)⟩
    | castIntoTheVoid w e => exact ⟨hen, hcs w e 1 true (hch .into_the_void _ hR)⟩
    | castUnholyMight w e => exact ⟨hen, hcs w e 1 true (hch .unholy_might _ hR)⟩
    | castFester e => exact ⟨hen, hdm e 1 (hch .fester _ hR)⟩
    | castDismember e => exact ⟨hen, hdm e 3 (hch .dismember _ hR)⟩
    | castUnsummon e => exact ⟨hen, hun e 1 (hch .unsummon _ hR)⟩
    | castWildCardDmg e => exact ⟨hen, hdm e 1 (hch .wild_card _ hR)⟩
    | castWildCardUnsummon e => exact ⟨hen, hun e 1 (hch .wild_card _ hR)⟩
    | castTrap e h =>
      refine ⟨hen, ?_⟩
      have hc := hch .trap (I.typeStats (I.eType e)).ward hR
      have hd := hdm e 1 hc
      have hlt_eq : (chargeSpell { sa with fMoveRem := mr, lastMover := lm } .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e ↔
                    (chargeSpell sa .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := by rw [hc.1]
      simp only [apply, hlt_eq]; split_ifs
      · exact ⟨by rw [hd.1], hd.2.1, hd.2.2⟩
      · exact hd
    | _ =>
      refine ⟨hen, ?_⟩
      simp only [apply, chargeSpell]
      exact ⟨rfl, hmr, hlm⟩
  induction hex generalizing s₂ with
  | nil _ => exact ⟨s₂, .nil s₂, hrel⟩
  | @cons s _ a tl hen _ ih =>
    obtain ⟨hen2, hrel2⟩ := hstep hrel (hnoB a List.mem_cons_self) hen
    obtain ⟨s₂', hex2, hrel'⟩ := ih hrel2 (fun x hx => hnoB x (List.mem_cons_of_mem _ hx))
    exact ⟨s₂', .cons hen2 hex2, hrel'⟩

/-! ### 2. Unified `SkipSpellPay` Helper -/

def spellNetManaDelta (infMana : Bool) (sp : SpellId) (wc : ℕ) : ℤ :=
  (if infMana then 0 else ((sp.manaCost + wc : ℕ) : ℤ)) - (if sp.isCantrip then 1 else 0)

def SkipSpellPay {U E S H T : Type}
    (sp : SpellId) (wc : ℕ) (sd sa : FullTurnSt U E S H T) : Prop :=
  sd.infMana = sa.infMana ∧
  sd.repeatActive = sa.repeatActive ∧
  sd.hand = sa.hand + {sp} ∧
  sd.mana = sa.mana + spellNetManaDelta sd.infMana sp wc

theorem skipSpellPay_init {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wc : ℕ)
    (hrep : s.repeatActive = false) (hmem : sp ∈ s.hand) :
    SkipSpellPay sp wc s (chargeSpell s sp wc) := by
  refine ⟨rfl, ?_, ?_, ?_⟩
  · simp [chargeSpell, hrep]
  · simp only [chargeSpell, hrep, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [add_comm, Multiset.singleton_add, Multiset.cons_erase hmem]
  · simp only [chargeSpell, hrep, Bool.false_and, Bool.false_eq_true, ↓reduceIte, spellNetManaDelta]
    split_ifs <;> omega

theorem skipSpellPay_canPay {U E S H T : Type}
    {sp sp' : SpellId} {wc wc' : ℕ} {sd sa : FullTurnSt U E S H T}
    (h : SkipSpellPay sp wc sd sa) (hpay : canPaySpell sa sp' wc') :
    canPaySpell sd sp' wc' := by
  obtain ⟨hi, hr, hh, hm⟩ := h
  obtain ⟨hmem, hle⟩ := hpay
  refine ⟨by rw [hh]; exact Multiset.mem_add.mpr (Or.inl hmem), ?_⟩
  have hcard : sd.hand.card = sa.hand.card + 1 := by rw [hh, Multiset.card_add, Multiset.card_singleton]
  have hpos : 1 ≤ sa.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
  dsimp only at hle ⊢
  rw [hi, hm, hcard]; unfold spellNetManaDelta
  split_ifs at hle ⊢ <;> omega

theorem skipSpellPay_chargeSpell {U E S H T : Type}
    {sp sp' : SpellId} {wc wc' : ℕ} {sd sa : FullTurnSt U E S H T}
    (h : SkipSpellPay sp wc sd sa) (hmem : sp' ∈ sa.hand) :
    SkipSpellPay sp wc (chargeSpell sd sp' wc') (chargeSpell sa sp' wc') := by
  obtain ⟨hi, hr, hh, hm⟩ := h
  refine ⟨hi, by simp [chargeSpell, hr], ?_, ?_⟩
  · simp only [chargeSpell, hr, hh]; split_ifs
    · rfl
    · rw [Multiset.erase_add_left_pos _ hmem]
  · simp only [chargeSpell, hi, hr, hm]; split_ifs <;> omega

theorem skipSpellPay_replay {U E S H T : Type}
    {sp : SpellId} {wc : ℕ} {sd sa : FullTurnSt U E S H T}
    (h : SkipSpellPay sp wc sd sa) (hrep : sa.repeatActive = false)
    (hphi : 0 ≤ sa.mana + (sa.hand.card : ℤ)) :
    canPaySpell sd sp wc ∧
    (chargeSpell sd sp wc).hand = sa.hand ∧
    (chargeSpell sd sp wc).mana = sa.mana ∧
    (chargeSpell sd sp wc).repeatActive = false := by
  obtain ⟨hi, hr, hh, hm⟩ := h
  have hmem : sp ∈ sd.hand := by rw [hh]; exact Multiset.mem_add.mpr (Or.inr (Multiset.mem_singleton_self sp))
  have hcard : sd.hand.card = sa.hand.card + 1 := by rw [hh, Multiset.card_add, Multiset.card_singleton]
  have hr_d : sd.repeatActive = false := hr.trans hrep
  refine ⟨⟨hmem, ?_⟩, ?_, ?_, ?_⟩
  · dsimp only; rw [hm, hcard]; unfold spellNetManaDelta; split_ifs <;> omega
  · simp only [chargeSpell, hr_d, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hh]
    rw [add_comm, Multiset.singleton_add, Multiset.erase_cons_head]
  · simp only [chargeSpell, hr_d, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hm, spellNetManaDelta]
    split_ifs <;> omega
  · simp [chargeSpell, hr_d]

/-! ### 3. Causal Predicates & Shared Unit-Preservation Lemma -/

def actMentionsW {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (w : FUnit U S) : Bool :=
  match a with
  | .move w' _ _ | .attack w' _ _ | .exile w' => decide (w' = w)
  | .moveCycle M _ => decide (w ∈ M)
  | .spawnUnit slot _ _ anc | .castRaiseZombie anc slot _ => decide (anc = w ∨ Sum.inr slot = w)
  | .castCleave w' _ | .castSunder w' _ | .castIntoTheVoid w' _ | .castUnholyMight w' _ => decide (w' = w)
  | .castTerrain _ anc _ | .castTerraformFriendly _ anc _ | .castBlockade anc _ => decide (anc = w)
  | .castReposition w' _ | .castRetreat w' _ => decide (w' = w)
  | .castPortal w₁ w₂ => decide (w₁ = w ∨ w₂ = w)
  | .castSpawnGrant w' | .castLesserSpawn w' | .castFarspawn w' => decide (w' = w)
  | .castShield w' | .castProtection w' | .castPersistent w' => decide (w' = w)
  | .castTaunt w' | .castSticky w' | .castAbsorb w' | .castUndying w' | .castSoulCatcher w' => decide (w' = w)
  | _ => false

def actTargetsHex {U E S H T : Type} [DecidableEq H]
    (a : FullAct U E S H T) (h : H) : Bool :=
  match a with
  | .move _ h' _ | .spawnUnit _ _ h' _ | .castRaiseZombie _ _ h'
  | .castStumble _ h' | .castDoubleStumble _ h' | .castForceBack _ h'
  | .castWildCardMove _ h' | .castTrap _ h'
  | .castTerrain _ _ h' | .castTerraformFriendly _ _ h' | .castTerraformEnemy _ _ h'
  | .castReposition _ h' | .castRetreat _ h' | .castBlockade _ h' => decide (h' = h)
  | .moveCycle M dest => decide (∃ w ∈ M, dest w = h)
  | _ => false

def actExhaustsOrExiles {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (w : FUnit U S) : Bool :=
  match a with
  | .exile w' | .castReposition w' _ | .castRetreat w' _ => decide (w' = w)
  | .castPortal w₁ w₂ => decide (w₁ = w ∨ w₂ = w)
  | _ => false

def actUsesGrantOrBanner {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (w : FUnit U S) : Bool :=
  match a with
  | .spawnUnit _ _ _ anc | .castRaiseZombie anc _ _ => decide (anc = w)
  | .castSpawnGrant w' | .castLesserSpawn w' | .castFarspawn w'
  | .castTaunt w' | .castSticky w' | .castAbsorb w' | .castUndying w' | .castSoulCatcher w' => decide (w' = w)
  | _ => false

def actTouchesTerrain {U E S H T : Type}
    (a : FullAct U E S H T) (τ : Terrain4) : Bool :=
  match a with
  | .castNormalize τ' | .castTerrain τ' _ _ | .castTerraformFriendly τ' _ _ | .castTerraformEnemy τ' _ _ =>
    decide (τ' = τ)
  | _ => false

def CoreBlockClean {U E S H T : Type} (L : List (FullAct U E S H T)) : Prop :=
  ∀ a ∈ L, (∀ sp, a ≠ .discard sp) ∧ a ≠ .castManaWell ∧ (∀ w, a ≠ .castSticky w)

/-- General preservation along any `FullExec`:
- if no action in `ls` exhausts/exiles `w`, then `w` stays alive with identical `fType` and unexhausted;
- if no action in `ls` uses grants/banners of `w`, then `fBannerCount w` does not increase;
- if no action in `ls` mentions `w`, then `fPos w`, `fDur w`, `fSpawnGrant w`, `fLesserGrant w`,
  `fFarGrant w`, `fMoved w`, `fAttacked w`, `fSpawned w` are ALL preserved, and if `lastMover ≠ some w`
  then `fMoveRem w` and `lastMover ≠ some w` are preserved! -/
theorem fullExec_preserves_unit {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hex : FullExec I sa ls sb) :
    (w ∈ sa.fAlive → (∀ a ∈ ls, actExhaustsOrExiles a w = false) →
      w ∈ sb.fAlive ∧ sb.fType w = sa.fType w ∧ (w ∉ sa.fExhausted → w ∉ sb.fExhausted)) ∧
    (w ∈ sa.fAlive → (∀ a ∈ ls, actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) →
      fBannerCount I sb w = fBannerCount I sa w) ∧
    (w ∈ sa.fAlive → (∀ a ∈ ls, actMentionsW a w = false) →
      sb.fPos w = sa.fPos w ∧ sb.fDur w = sa.fDur w ∧
      (w ∈ sb.fSpawnGrant ↔ w ∈ sa.fSpawnGrant) ∧
      sb.fLesserGrant w = sa.fLesserGrant w ∧ sb.fFarGrant w = sa.fFarGrant w ∧
      (w ∈ sb.fMoved ↔ w ∈ sa.fMoved) ∧ (w ∈ sb.fAttacked ↔ w ∈ sa.fAttacked) ∧
      (w ∈ sb.fSpawned ↔ w ∈ sa.fSpawned) ∧
      (sa.lastMover ≠ some w → sb.fMoveRem w = sa.fMoveRem w ∧ sb.lastMover ≠ some w)) := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T}, enabled I x a → w ∈ x.fAlive →
      (actExhaustsOrExiles a w = false →
        w ∈ (apply I x a).fAlive ∧ (apply I x a).fType w = x.fType w ∧ (w ∉ x.fExhausted → w ∉ (apply I x a).fExhausted)) ∧
      (actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false →
        fBannerCount I (apply I x a) w = fBannerCount I x w) ∧
      (actMentionsW a w = false →
        (apply I x a).fPos w = x.fPos w ∧ (apply I x a).fDur w = x.fDur w ∧
        (w ∈ (apply I x a).fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
        (apply I x a).fLesserGrant w = x.fLesserGrant w ∧ (apply I x a).fFarGrant w = x.fFarGrant w ∧
        (w ∈ (apply I x a).fMoved ↔ w ∈ x.fMoved) ∧ (w ∈ (apply I x a).fAttacked ↔ w ∈ x.fAttacked) ∧
        (w ∈ (apply I x a).fSpawned ↔ w ∈ x.fSpawned) ∧
        (x.lastMover ≠ some w → (apply I x a).fMoveRem w = x.fMoveRem w ∧ (apply I x a).lastMover ≠ some w)) := by
    intro x a hen hwa
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillCore I s0 e).fAlive = s0.fAlive ∧ (applyKillCore I s0 e).fPos = s0.fPos ∧
        (applyKillCore I s0 e).fType = s0.fType ∧ (applyKillCore I s0 e).fMoved = s0.fMoved ∧
        (applyKillCore I s0 e).fAttacked = s0.fAttacked ∧ (applyKillCore I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillCore I s0 e).fSpawned = s0.fSpawned ∧ (applyKillCore I s0 e).fDur = s0.fDur ∧
        (applyKillCore I s0 e).fSpawnGrant = s0.fSpawnGrant ∧ (applyKillCore I s0 e).fLesserGrant = s0.fLesserGrant ∧
        (applyKillCore I s0 e).fFarGrant = s0.fFarGrant ∧ (applyKillCore I s0 e).fMoveRem = s0.fMoveRem ∧
        (applyKillCore I s0 e).lastMover = s0.lastMover := by
      intro s0 e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillEnemy I s0 e).fAlive = s0.fAlive ∧ (applyKillEnemy I s0 e).fPos = s0.fPos ∧
        (applyKillEnemy I s0 e).fType = s0.fType ∧ (applyKillEnemy I s0 e).fMoved = s0.fMoved ∧
        (applyKillEnemy I s0 e).fAttacked = s0.fAttacked ∧ (applyKillEnemy I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillEnemy I s0 e).fSpawned = s0.fSpawned ∧ (applyKillEnemy I s0 e).fDur = s0.fDur ∧
        (applyKillEnemy I s0 e).fSpawnGrant = s0.fSpawnGrant ∧ (applyKillEnemy I s0 e).fLesserGrant = s0.fLesserGrant ∧
        (applyKillEnemy I s0 e).fFarGrant = s0.fFarGrant ∧ (applyKillEnemy I s0 e).fMoveRem = s0.fMoveRem ∧
        (applyKillEnemy I s0 e).lastMover = s0.lastMover := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d,
        (applyDirectDmg I s0 e d).fAlive = s0.fAlive ∧ (applyDirectDmg I s0 e d).fPos = s0.fPos ∧
        (applyDirectDmg I s0 e d).fType = s0.fType ∧ (applyDirectDmg I s0 e d).fMoved = s0.fMoved ∧
        (applyDirectDmg I s0 e d).fAttacked = s0.fAttacked ∧ (applyDirectDmg I s0 e d).fExhausted = s0.fExhausted ∧
        (applyDirectDmg I s0 e d).fSpawned = s0.fSpawned ∧ (applyDirectDmg I s0 e d).fDur = s0.fDur ∧
        (applyDirectDmg I s0 e d).fSpawnGrant = s0.fSpawnGrant ∧ (applyDirectDmg I s0 e d).fLesserGrant = s0.fLesserGrant ∧
        (applyDirectDmg I s0 e d).fFarGrant = s0.fFarGrant ∧ (applyDirectDmg I s0 e d).fMoveRem = s0.fMoveRem ∧
        (applyDirectDmg I s0 e d).lastMover = s0.lastMover := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p',
        (applyUnsummonEnemy I s0 e p').fAlive = s0.fAlive ∧ (applyUnsummonEnemy I s0 e p').fPos = s0.fPos ∧
        (applyUnsummonEnemy I s0 e p').fType = s0.fType ∧ (applyUnsummonEnemy I s0 e p').fMoved = s0.fMoved ∧
        (applyUnsummonEnemy I s0 e p').fAttacked = s0.fAttacked ∧ (applyUnsummonEnemy I s0 e p').fExhausted = s0.fExhausted ∧
        (applyUnsummonEnemy I s0 e p').fSpawned = s0.fSpawned ∧ (applyUnsummonEnemy I s0 e p').fDur = s0.fDur ∧
        (applyUnsummonEnemy I s0 e p').fSpawnGrant = s0.fSpawnGrant ∧ (applyUnsummonEnemy I s0 e p').fLesserGrant = s0.fLesserGrant ∧
        (applyUnsummonEnemy I s0 e p').fFarGrant = s0.fFarGrant ∧ (applyUnsummonEnemy I s0 e p').fMoveRem = s0.fMoveRem ∧
        (applyUnsummonEnemy I s0 e p').lastMover = s0.lastMover := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact hdm _ e _ | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt,
        (applyCombatStrike I s0 u e d isSt).fAlive = s0.fAlive ∧ (applyCombatStrike I s0 u e d isSt).fPos = s0.fPos ∧
        (applyCombatStrike I s0 u e d isSt).fType = s0.fType ∧ (applyCombatStrike I s0 u e d isSt).fMoved = s0.fMoved ∧
        (applyCombatStrike I s0 u e d isSt).fAttacked = insert u s0.fAttacked ∧ (applyCombatStrike I s0 u e d isSt).fExhausted = s0.fExhausted ∧
        (applyCombatStrike I s0 u e d isSt).fSpawned = s0.fSpawned ∧ (applyCombatStrike I s0 u e d isSt).fDur = s0.fDur ∧
        (applyCombatStrike I s0 u e d isSt).fSpawnGrant = s0.fSpawnGrant ∧ (applyCombatStrike I s0 u e d isSt).fLesserGrant = s0.fLesserGrant ∧
        (applyCombatStrike I s0 u e d isSt).fFarGrant = s0.fFarGrant ∧
        (s0.lastMover ≠ some w → (applyCombatStrike I s0 u e d isSt).fMoveRem w = s0.fMoveRem w ∧ (applyCombatStrike I s0 u e d isSt).lastMover ≠ some w) := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      have hmr := fun hne => noteAction_preserves_moveRem_lastMover s0 u w hne
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨noteAction_fAlive _ _, noteAction_fPos _ _, noteAction_fType _ _, noteAction_fMoved _ _,
          by simp [noteAction_fAttacked], noteAction_fExhausted _ _, noteAction_fSpawned _ _, noteAction_fDur _ _,
          noteAction_fSpawnGrant _ _, noteAction_fLesserGrant _ _, noteAction_fFarGrant _ _, fun hne => ⟨(hmr hne).1, (hmr hne).2.symm ▸ hne⟩⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hdm s0' e (if decide (0 < sN.eCrit e) then 2 * d else d)
          exact ⟨h1.1.trans (noteAction_fAlive _ _), h1.2.1.trans (noteAction_fPos _ _), h1.2.2.1.trans (noteAction_fType _ _),
                 h1.2.2.2.1.trans (noteAction_fMoved _ _), by rw [h1.2.2.2.2.1]; simp [s0', sN, noteAction_fAttacked],
                 h1.2.2.2.2.2.1.trans (noteAction_fExhausted _ _), h1.2.2.2.2.2.2.1.trans (noteAction_fSpawned _ _),
                 h1.2.2.2.2.2.2.2.1.trans (noteAction_fDur _ _), h1.2.2.2.2.2.2.2.2.1.trans (noteAction_fSpawnGrant _ _),
                 h1.2.2.2.2.2.2.2.2.2.1.trans (noteAction_fLesserGrant _ _), h1.2.2.2.2.2.2.2.2.2.2.1.trans (noteAction_fFarGrant _ _),
                 fun hne => ⟨(congrFun h1.2.2.2.2.2.2.2.2.2.2.2.1 w).trans (hmr hne).1, h1.2.2.2.2.2.2.2.2.2.2.2.2.trans ((hmr hne).2) ▸ hne⟩⟩
        · simp only [↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hun s0' e (if decide (0 < sN.eCrit e) then 2 else 1)
          exact ⟨h1.1.trans (noteAction_fAlive _ _), h1.2.1.trans (noteAction_fPos _ _), h1.2.2.1.trans (noteAction_fType _ _),
                 h1.2.2.2.1.trans (noteAction_fMoved _ _), by rw [h1.2.2.2.2.1]; simp [s0', sN, noteAction_fAttacked],
                 h1.2.2.2.2.2.1.trans (noteAction_fExhausted _ _), h1.2.2.2.2.2.2.1.trans (noteAction_fSpawned _ _),
                 h1.2.2.2.2.2.2.2.1.trans (noteAction_fDur _ _), h1.2.2.2.2.2.2.2.2.1.trans (noteAction_fSpawnGrant _ _),
                 h1.2.2.2.2.2.2.2.2.2.1.trans (noteAction_fLesserGrant _ _), h1.2.2.2.2.2.2.2.2.2.2.1.trans (noteAction_fFarGrant _ _),
                 fun hne => ⟨(congrFun h1.2.2.2.2.2.2.2.2.2.2.2.1 w).trans (hmr hne).1, h1.2.2.2.2.2.2.2.2.2.2.2.2.trans ((hmr hne).2) ▸ hne⟩⟩
    have hch_all : ∀ sp wc,
        (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fPos = x.fPos ∧
        (chargeSpell x sp wc).fType = x.fType ∧ (chargeSpell x sp wc).fMoved = x.fMoved ∧
        (chargeSpell x sp wc).fAttacked = x.fAttacked ∧ (chargeSpell x sp wc).fExhausted = x.fExhausted ∧
        (chargeSpell x sp wc).fSpawned = x.fSpawned ∧ (chargeSpell x sp wc).fDur = x.fDur ∧
        (chargeSpell x sp wc).fSpawnGrant = x.fSpawnGrant ∧ (chargeSpell x sp wc).fLesserGrant = x.fLesserGrant ∧
        (chargeSpell x sp wc).fFarGrant = x.fFarGrant ∧ (chargeSpell x sp wc).fMoveRem = x.fMoveRem ∧
        (chargeSpell x sp wc).lastMover = x.lastMover := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hcs_sp : ∀ sp wc u e d isSt,
        let s' := applyCombatStrike I (chargeSpell x sp wc) u e d isSt
        (w ∈ s'.fAlive ∧ s'.fType w = x.fType w ∧ (w ∉ x.fExhausted → w ∉ s'.fExhausted)) ∧
        fBannerCount I s' w = fBannerCount I x w ∧
        (u ≠ w →
          s'.fPos w = x.fPos w ∧ s'.fDur w = x.fDur w ∧ (w ∈ s'.fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
          s'.fLesserGrant w = x.fLesserGrant w ∧ s'.fFarGrant w = x.fFarGrant w ∧
          (w ∈ s'.fMoved ↔ w ∈ x.fMoved) ∧ (w ∈ s'.fAttacked ↔ w ∈ x.fAttacked) ∧
          (w ∈ s'.fSpawned ↔ w ∈ x.fSpawned) ∧
          (x.lastMover ≠ some w → s'.fMoveRem w = x.fMoveRem w ∧ s'.lastMover ≠ some w)) := by
      intro sp wc u e d isSt
      have h0 := hcs (chargeSpell x sp wc) u e d isSt
      have hc := hch_all sp wc
      refine ⟨⟨(h0.1.trans hc.1).symm ▸ hwa, (congrFun h0.2.2.1 w).trans (congrFun hc.2.2.1 w), fun hn => (h0.2.2.2.2.2.1.trans hc.2.2.2.2.2.1).symm ▸ hn⟩,
              by unfold fBannerCount; rw [h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.2.1],
              fun hne => ⟨(congrFun h0.2.1 w).trans (congrFun hc.2.1 w), (congrFun h0.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.1 w),
                by rw [h0.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.1],
                (congrFun h0.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.1 w),
                (congrFun h0.2.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.1 w),
                by rw [h0.2.2.2.1, hc.2.2.2.1], by rw [h0.2.2.2.2.1, hc.2.2.2.2.1]; simp [Ne.symm hne],
                by rw [h0.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.1],
                fun hlm => let r := h0.2.2.2.2.2.2.2.2.2.2.2 (hc.2.2.2.2.2.2.2.2.2.2.2.2.symm ▸ hlm); ⟨r.1.trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.2.1 w), r.2⟩⟩⟩
    have hdm_sp : ∀ sp wc e d,
        let s' := applyDirectDmg I (chargeSpell x sp wc) e d
        (w ∈ s'.fAlive ∧ s'.fType w = x.fType w ∧ (w ∉ x.fExhausted → w ∉ s'.fExhausted)) ∧
        fBannerCount I s' w = fBannerCount I x w ∧
        (s'.fPos w = x.fPos w ∧ s'.fDur w = x.fDur w ∧ (w ∈ s'.fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
         s'.fLesserGrant w = x.fLesserGrant w ∧ s'.fFarGrant w = x.fFarGrant w ∧
         (w ∈ s'.fMoved ↔ w ∈ x.fMoved) ∧ (w ∈ s'.fAttacked ↔ w ∈ x.fAttacked) ∧
         (w ∈ s'.fSpawned ↔ w ∈ x.fSpawned) ∧
         (x.lastMover ≠ some w → s'.fMoveRem w = x.fMoveRem w ∧ s'.lastMover ≠ some w)) := by
      intro sp wc e d
      have h0 := hdm (chargeSpell x sp wc) e d
      have hc := hch_all sp wc
      exact ⟨⟨(h0.1.trans hc.1).symm ▸ hwa, (congrFun h0.2.2.1 w).trans (congrFun hc.2.2.1 w), fun hn => (h0.2.2.2.2.2.1.trans hc.2.2.2.2.2.1).symm ▸ hn⟩,
             by unfold fBannerCount; rw [h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.2.1],
             ⟨(congrFun h0.2.1 w).trans (congrFun hc.2.1 w), (congrFun h0.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.1 w),
              by rw [h0.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.1],
              (congrFun h0.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.1 w),
              (congrFun h0.2.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.1 w),
              by rw [h0.2.2.2.1, hc.2.2.2.1], by rw [h0.2.2.2.2.1, hc.2.2.2.2.1],
              by rw [h0.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.1],
              fun hlm => ⟨(congrFun h0.2.2.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.2.1 w),
                          (h0.2.2.2.2.2.2.2.2.2.2.2.2.trans hc.2.2.2.2.2.2.2.2.2.2.2.2).symm ▸ hlm⟩⟩⟩
    have hun_sp : ∀ sp wc e p',
        let s' := applyUnsummonEnemy I (chargeSpell x sp wc) e p'
        (w ∈ s'.fAlive ∧ s'.fType w = x.fType w ∧ (w ∉ x.fExhausted → w ∉ s'.fExhausted)) ∧
        fBannerCount I s' w = fBannerCount I x w ∧
        (s'.fPos w = x.fPos w ∧ s'.fDur w = x.fDur w ∧ (w ∈ s'.fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
         s'.fLesserGrant w = x.fLesserGrant w ∧ s'.fFarGrant w = x.fFarGrant w ∧
         (w ∈ s'.fMoved ↔ w ∈ x.fMoved) ∧ (w ∈ s'.fAttacked ↔ w ∈ x.fAttacked) ∧
         (w ∈ s'.fSpawned ↔ w ∈ x.fSpawned) ∧
         (x.lastMover ≠ some w → s'.fMoveRem w = x.fMoveRem w ∧ s'.lastMover ≠ some w)) := by
      intro sp wc e p'
      have h0 := hun (chargeSpell x sp wc) e p'
      have hc := hch_all sp wc
      exact ⟨⟨(h0.1.trans hc.1).symm ▸ hwa, (congrFun h0.2.2.1 w).trans (congrFun hc.2.2.1 w), fun hn => (h0.2.2.2.2.2.1.trans hc.2.2.2.2.2.1).symm ▸ hn⟩,
             by unfold fBannerCount; rw [h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.2.1],
             ⟨(congrFun h0.2.1 w).trans (congrFun hc.2.1 w), (congrFun h0.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.1 w),
              by rw [h0.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.1],
              (congrFun h0.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.1 w),
              (congrFun h0.2.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.1 w),
              by rw [h0.2.2.2.1, hc.2.2.2.1], by rw [h0.2.2.2.2.1, hc.2.2.2.2.1],
              by rw [h0.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.1],
              fun hlm => ⟨(congrFun h0.2.2.2.2.2.2.2.2.2.2.2.1 w).trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.2.1 w),
                          (h0.2.2.2.2.2.2.2.2.2.2.2.2.trans hc.2.2.2.2.2.2.2.2.2.2.2.2).symm ▸ hlm⟩⟩⟩
    cases a with
    | move u h _ =>
      refine ⟨fun _ => ⟨by simp [apply, hwa], by simp [apply], by simp [apply]⟩,
              fun _ => by unfold fBannerCount; simp [apply], fun hm => ?_⟩
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
      exact ⟨by simp [apply, Function.update_of_ne (Ne.symm hne)], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply, Ne.symm hne], by simp [apply], by simp [apply],
             fun hlm => ⟨by simp only [apply, Function.update_of_ne (Ne.symm hne)]; exact (noteAction_preserves_moveRem_lastMover x u w hlm).1,
                         by simp [apply, hne]⟩⟩
    | moveCycle M _ =>
      refine ⟨fun _ => ⟨hwa, rfl, id⟩, fun _ => rfl, fun hm => ?_⟩
      have hnm : w ∉ M := fun hIn => by simp [actMentionsW, hIn] at hm
      exact ⟨by simp [apply, hnm], rfl, Iff.rfl, rfl, rfl, by simp [apply, hnm], Iff.rfl, Iff.rfl,
             fun hlm => ⟨by simp [apply, hnm, hlm], by simp [apply]⟩⟩
    | attack u e fa =>
      have h1 := hcs x u e
      refine ⟨fun _ => ?_, fun _ => ?_, fun hm => ?_⟩
      · simp only [apply]; split_ifs
        · have h := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true
          exact ⟨h.1.symm ▸ hwa, congrFun h.2.2.1 w, fun hn => h.2.2.2.2.2.1.symm ▸ hn⟩
        · have h := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false
          exact ⟨h.1.symm ▸ hwa, congrFun h.2.2.1 w, fun hn => h.2.2.2.2.2.1.symm ▸ hn⟩
        · have h := hcs x u e (fStats I x u).attack false
          exact ⟨h.1.symm ▸ hwa, congrFun h.2.2.1 w, fun hn => h.2.2.2.2.2.1.symm ▸ hn⟩
      · unfold fBannerCount; simp only [apply]; split_ifs
        · have h := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true
          rw [h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1]
        · have h := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false
          rw [h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1]
        · have h := hcs x u e (fStats I x u).attack false
          rw [h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1]
      · have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        simp only [apply]; split_ifs
        · have h := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true
          exact ⟨congrFun h.2.1 w, congrFun h.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.2.2.2.2.2.1],
                 congrFun h.2.2.2.2.2.2.2.2.2.1 w, congrFun h.2.2.2.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.1],
                 by rw [h.2.2.2.2.1]; simp [Ne.symm hne], by rw [h.2.2.2.2.2.2.1], h.2.2.2.2.2.2.2.2.2.2.2⟩
        · have h := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false
          exact ⟨congrFun h.2.1 w, congrFun h.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.2.2.2.2.2.1],
                 congrFun h.2.2.2.2.2.2.2.2.2.1 w, congrFun h.2.2.2.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.1],
                 by rw [h.2.2.2.2.1]; simp [Ne.symm hne], by rw [h.2.2.2.2.2.2.1], h.2.2.2.2.2.2.2.2.2.2.2⟩
        · have h := hcs x u e (fStats I x u).attack false
          exact ⟨congrFun h.2.1 w, congrFun h.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.2.2.2.2.2.1],
                 congrFun h.2.2.2.2.2.2.2.2.2.1 w, congrFun h.2.2.2.2.2.2.2.2.2.2.1 w, by rw [h.2.2.2.1],
                 by rw [h.2.2.2.2.1]; simp [Ne.symm hne], by rw [h.2.2.2.2.2.2.1], h.2.2.2.2.2.2.2.2.2.2.2⟩
    | exile u =>
      refine ⟨fun he => ?_, fun _ => rfl, fun hm => ⟨rfl, rfl, Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at he
      exact ⟨Finset.mem_erase.mpr ⟨Ne.symm hne, hwa⟩, rfl, id⟩
    | spawnUnit slot _ _ anc =>
      have hns : w ≠ Sum.inr slot := fun hEq => hen.1 (hEq ▸ hwa)
      refine ⟨fun _ => ⟨by simp [apply, hwa], by simp [apply, Function.update_of_ne hns], by simp [apply, hns]⟩,
              fun ⟨_, hg⟩ => ?_, fun hm => ?_⟩
      · have hne : anc ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hg
        unfold fBannerCount; simp only [apply, Function.update_of_ne hns, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
        split_ifs <;> simp [Function.update_of_ne (Ne.symm hne)]
      · have hne : anc ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        refine ⟨by simp [apply, Function.update_of_ne hns], by simp [apply, Function.update_of_ne hns], by simp [apply],
                ?_, ?_, by simp [apply], by simp [apply], by simp [apply, Ne.symm hne], fun hlm => ?_⟩
        · simp only [apply, noteAction_fLesserGrant]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne)]
        · simp only [apply, noteAction_fFarGrant]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne)]
        · have hmr := noteAction_preserves_moveRem_lastMover x anc w hlm
          exact ⟨by simp only [apply, Function.update_of_ne hns]; exact hmr.1, by simp only [apply]; rw [hmr.2]; exact hlm⟩
    | castRaiseZombie anc slot _ =>
      have hns : w ≠ Sum.inr slot := fun hEq => hen.1 (hEq ▸ hwa)
      refine ⟨fun _ => ⟨by simp [apply, chargeSpell, hwa], by simp [apply, chargeSpell, Function.update_of_ne hns], by simp [apply, chargeSpell, hns]⟩,
              fun ⟨_, hg⟩ => ?_, fun hm => ?_⟩
      · have hne : anc ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hg
        unfold fBannerCount; simp only [apply, chargeSpell, Function.update_of_ne hns, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
        split_ifs <;> simp [Function.update_of_ne (Ne.symm hne)]
      · have hne : anc ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        refine ⟨by simp [apply, chargeSpell, Function.update_of_ne hns], by simp [apply, chargeSpell, Function.update_of_ne hns],
                by simp [apply, chargeSpell], by simp [apply, chargeSpell], ?_, by simp [apply, chargeSpell],
                by simp [apply, chargeSpell], by simp [apply, chargeSpell, Ne.symm hne], fun hlm => ?_⟩
        · simp only [apply, chargeSpell, noteAction_fFarGrant]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne)]
        · have hmr := noteAction_preserves_moveRem_lastMover (chargeSpell x .raise_zombie 0) anc w hlm
          exact ⟨by simp only [apply, Function.update_of_ne hns]; exact hmr.1, by simp only [apply]; rw [hmr.2]; exact hlm⟩
    | castCleave u e =>
      have r := hcs_sp .cleave (I.typeStats (I.eType e)).ward u e 1 false
      exact ⟨fun _ => r.1, fun _ => r.2.1, fun hm => r.2.2 (fun hEq => by subst hEq; simp [actMentionsW] at hm)⟩
    | castSunder u e =>
      have r := hcs_sp .sunder (I.typeStats (I.eType e)).ward u e 2 false
      exact ⟨fun _ => r.1, fun _ => r.2.1, fun hm => r.2.2 (fun hEq => by subst hEq; simp [actMentionsW] at hm)⟩
    | castIntoTheVoid u e =>
      have r := hcs_sp .into_the_void (I.typeStats (I.eType e)).ward u e 1 true
      exact ⟨fun _ => r.1, fun _ => r.2.1, fun hm => r.2.2 (fun hEq => by subst hEq; simp [actMentionsW] at hm)⟩
    | castUnholyMight u e =>
      have r := hcs_sp .unholy_might (I.typeStats (I.eType e)).ward u e 1 true
      exact ⟨fun _ => r.1, fun _ => r.2.1, fun hm => r.2.2 (fun hEq => by subst hEq; simp [actMentionsW] at hm)⟩
    | castFester e => have r := hdm_sp .fester (I.typeStats (I.eType e)).ward e 1; exact ⟨fun _ => r.1, fun _ => r.2.1, fun _ => r.2.2⟩
    | castDismember e => have r := hdm_sp .dismember (I.typeStats (I.eType e)).ward e 3; exact ⟨fun _ => r.1, fun _ => r.2.1, fun _ => r.2.2⟩
    | castWildCardDmg e => have r := hdm_sp .wild_card (I.typeStats (I.eType e)).ward e 1; exact ⟨fun _ => r.1, fun _ => r.2.1, fun _ => r.2.2⟩
    | castUnsummon e => have r := hun_sp .unsummon (I.typeStats (I.eType e)).ward e 1; exact ⟨fun _ => r.1, fun _ => r.2.1, fun _ => r.2.2⟩
    | castWildCardUnsummon e => have r := hun_sp .wild_card (I.typeStats (I.eType e)).ward e 1; exact ⟨fun _ => r.1, fun _ => r.2.1, fun _ => r.2.2⟩
    | castTrap e _ =>
      have r := hdm_sp .trap (I.typeStats (I.eType e)).ward e 1
      refine ⟨fun _ => by simp only [apply]; split_ifs <;> exact r.1,
              fun _ => by simp only [apply]; split_ifs <;> exact r.2.1,
              fun _ => by simp only [apply]; split_ifs <;> exact r.2.2⟩
    | castTerrain τ anc _ =>
      have hc := hch_all τ.spellId 0
      exact ⟨fun _ => ⟨by simp [apply, hc.1, hwa], by simp [apply, hc.2.2.1], by simp [apply, hc.2.2.2.2.2.1]⟩,
             fun _ => by unfold fBannerCount; simp [apply, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.2.1],
             fun _ => ⟨by simp [apply, hc.2.1], by simp [apply, hc.2.2.2.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.2.2.1],
               by simp [apply, hc.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.2.2.2.2.1],
               by simp [apply, hc.2.2.2.1], by simp [apply, hc.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.1], fun hlm => by
                 have hlm' : (chargeSpell x τ.spellId 0).lastMover ≠ some w := by rw [hc.2.2.2.2.2.2.2.2.2.2.2.2]; exact hlm
                 have hmr := noteAction_preserves_moveRem_lastMover (chargeSpell x τ.spellId 0) anc w hlm'
                 exact ⟨by simp only [apply]; exact hmr.1.trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.2.1 w), by simp only [apply]; rw [hmr.2]; exact hlm'⟩⟩⟩
    | castTerraformFriendly _ anc _ =>
      have hc := hch_all .terraform 0
      exact ⟨fun _ => ⟨by simp [apply, hc.1, hwa], by simp [apply, hc.2.2.1], by simp [apply, hc.2.2.2.2.2.1]⟩,
             fun _ => by unfold fBannerCount; simp [apply, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2.2.2.1],
             fun _ => ⟨by simp [apply, hc.2.1], by simp [apply, hc.2.2.2.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.2.2.1],
               by simp [apply, hc.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.2.2.2.2.1],
               by simp [apply, hc.2.2.2.1], by simp [apply, hc.2.2.2.2.1], by simp [apply, hc.2.2.2.2.2.2.1], fun hlm => by
                 have hlm' : (chargeSpell x .terraform 0).lastMover ≠ some w := by rw [hc.2.2.2.2.2.2.2.2.2.2.2.2]; exact hlm
                 have hmr := noteAction_preserves_moveRem_lastMover (chargeSpell x .terraform 0) anc w hlm'
                 exact ⟨by simp only [apply]; exact hmr.1.trans (congrFun hc.2.2.2.2.2.2.2.2.2.2.2.1 w), by simp only [apply]; rw [hmr.2]; exact hlm'⟩⟩⟩
    | castReposition u _ | castRetreat u _ =>
      refine ⟨fun he => ?_, fun _ => rfl, fun hm => ?_⟩
      · have hne : u ≠ w := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at he
        exact ⟨hwa, rfl, fun hn => by simp [apply, chargeSpell, Ne.symm hne, hn]⟩
      · have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        exact ⟨by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)], rfl, Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩
    | castPortal u₁ u₂ =>
      refine ⟨fun he => ?_, fun _ => rfl, fun hm => ?_⟩
      · have hne1 : u₁ ≠ w := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at he
        have hne2 : u₂ ≠ w := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at he
        exact ⟨hwa, rfl, fun hn => by simp [apply, chargeSpell, Ne.symm hne1, Ne.symm hne2, hn]⟩
      · have hne1 : u₁ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        have hne2 : u₂ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        exact ⟨by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne1), Function.update_of_ne (Ne.symm hne2)],
               rfl, Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩
    | castSpawnGrant u =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩, fun _ => rfl, fun hm => by
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
        exact ⟨rfl, rfl, by simp [apply, chargeSpell, Ne.symm hne], rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
    | castLesserSpawn u =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩,
             fun ⟨_, hg⟩ => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hg
                               unfold fBannerCount; simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)],
             fun hm => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
                          exact ⟨rfl, rfl, Iff.rfl, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)], rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
    | castFarspawn u =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩,
             fun ⟨_, hg⟩ => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hg
                               unfold fBannerCount; simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)],
             fun hm => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
                          exact ⟨rfl, rfl, Iff.rfl, rfl, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)], Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
    | castShield u | castProtection u | castPersistent u =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩,
             fun _ => by unfold fBannerCount FriendlyDurs.bannerCount; by_cases hEq : w = u <;> simp [apply, chargeSpell, hEq],
             fun hm => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
                          exact ⟨rfl, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)], Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
    | castTaunt u | castSticky u | castAbsorb u | castUndying u | castSoulCatcher u =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩,
             fun ⟨_, hg⟩ => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hg
                               unfold fBannerCount; simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)],
             fun hm => by have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hm
                          exact ⟨rfl, by simp [apply, chargeSpell, Function.update_of_ne (Ne.symm hne)], Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
    | _ =>
      exact ⟨fun _ => ⟨hwa, rfl, id⟩, fun _ => rfl, fun _ => ⟨rfl, rfl, Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
  induction hex with
  | nil _ => exact ⟨fun h _ => ⟨h, rfl, id⟩, fun _ _ => rfl, fun _ _ => ⟨rfl, rfl, Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, fun hlm => ⟨rfl, hlm⟩⟩⟩
  | @cons x _ a _ hen _ ih =>
    refine ⟨fun hwa hL => ?_, fun hwa hL => ?_, fun hwa hL => ?_⟩
    · have hs := (hstep hen hwa).1 (hL a List.mem_cons_self)
      have hr := ih.1 hs.1 (fun z hz => hL z (List.mem_cons_of_mem _ hz))
      exact ⟨hr.1, hr.2.1.trans hs.2.1, fun hn => hr.2.2 (hs.2.2 hn)⟩
    · have hs1 := (hstep hen hwa).1 (hL a List.mem_cons_self).1
      have hs2 := (hstep hen hwa).2.1 (hL a List.mem_cons_self)
      exact (ih.2.1 hs1.1 (fun z hz => hL z (List.mem_cons_of_mem _ hz))).trans hs2
    · have hne_ex : actExhaustsOrExiles a w = false := by
        have hm := hL a List.mem_cons_self; cases a <;> simp [actMentionsW, actExhaustsOrExiles] at hm ⊢ <;> exact hm
      have hs1 := (hstep hen hwa).1 hne_ex
      have hs3 := (hstep hen hwa).2.2 (hL a List.mem_cons_self)
      have hr := ih.2.2 hs1.1 (fun z hz => hL z (List.mem_cons_of_mem _ hz))
      exact ⟨hr.1.trans hs3.1, hr.2.1.trans hs3.2.1, hr.2.2.1.trans hs3.2.2.1,
             hr.2.2.2.1.trans hs3.2.2.2.1, hr.2.2.2.2.1.trans hs3.2.2.2.2.1,
             hr.2.2.2.2.2.1.trans hs3.2.2.2.2.2.1, hr.2.2.2.2.2.2.1.trans hs3.2.2.2.2.2.2.1,
             hr.2.2.2.2.2.2.2.1.trans hs3.2.2.2.2.2.2.2.1,
             fun hlm => let h0 := hs3.2.2.2.2.2.2.2.2 hlm; let h1 := hr.2.2.2.2.2.2.2.2 h0.2; ⟨h1.1.trans h0.1, h1.2⟩⟩

/-! ### 4. Shared Helpers for Lemmas A–D -/

def activeLastMoverFinset {U E S H T : Type} (s : FullTurnSt U E S H T) : Finset (FUnit U S) :=
  match s.lastMover with
  | none => ∅
  | some w => if 0 < s.fMoveRem w then {w} else ∅

theorem sameExceptMoveRem_univ_trans {U E S H T : Type} [Fintype U] [Fintype S]
    [DecidableEq U] [DecidableEq S]
    {s₁ s₂ s₃ : FullTurnSt U E S H T}
    (h12 : SameExceptMoveRem Finset.univ s₁ s₂)
    (h23 : SameExceptMoveRem Finset.univ s₂ s₃) :
    SameExceptMoveRem Finset.univ s₁ s₃ := by
  refine ⟨?_, fun _ hw => False.elim (hw (Finset.mem_univ _)), fun _ hw => False.elim (hw (Finset.mem_univ _))⟩
  have h1 := h12.1; have h2 := h23.1
  generalize s₂.fMoveRem = mr2, s₂.lastMover = lm2 at h1 h2
  generalize s₃.fMoveRem = mr3, s₃.lastMover = lm3 at h2
  subst h2; subst h1; rfl

theorem canPaySpell_chargeSpell_phi_nonneg {U E S H T : Type}
    {s : FullTurnSt U E S H T} {sp : SpellId} {wc : ℕ}
    (hpay : canPaySpell s sp wc) :
    0 ≤ (chargeSpell s sp wc).mana + ((chargeSpell s sp wc).hand.card : ℤ) := by
  obtain ⟨hmem, hle⟩ := hpay
  have hpos : 1 ≤ s.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
  have hcard : (s.hand.erase sp).card = s.hand.card - 1 := Multiset.card_erase_of_mem hmem
  unfold chargeSpell; dsimp only at hle ⊢
  split_ifs at hle ⊢ <;> (try rw [hcard]) <;> omega

theorem fullExec_preserves_phi_nonneg {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (h0 : 0 ≤ sa.mana + (sa.hand.card : ℤ)) (hex : FullExec I sa ls sb) :
    0 ≤ sb.mana + (sb.hand.card : ℤ) := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      0 ≤ x.mana + (x.hand.card : ℤ) → enabled I x a →
      0 ≤ (apply I x a).mana + ((apply I x a).hand.card : ℤ) := by
    intro x a hx hen
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).mana = s0.mana ∧ (applyKillCore I s0 e).hand = s0.hand := by
      intro s0 e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).mana = s0.mana ∧ (applyKillEnemy I s0 e).hand = s0.hand := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).mana = s0.mana ∧ (applyDirectDmg I s0 e d).hand = s0.hand := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | exact ⟨rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').mana = s0.mana ∧ (applyUnsummonEnemy I s0 e p').hand = s0.hand := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact hdm _ e _ | exact hke _ e | exact ⟨rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt,
        (applyCombatStrike I s0 u e d isSt).mana = s0.mana ∧ (applyCombatStrike I s0 u e d isSt).hand = s0.hand := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨noteAction_mana _ _, noteAction_hand _ _⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hdm s0' e (if decide (0 < sN.eCrit e) then 2 * d else d)
          exact ⟨h1.1.trans (noteAction_mana _ _), h1.2.trans (noteAction_hand _ _)⟩
        · simp only [↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hun s0' e (if decide (0 < sN.eCrit e) then 2 else 1)
          exact ⟨h1.1.trans (noteAction_mana _ _), h1.2.trans (noteAction_hand _ _)⟩
    cases a with
    | move _ _ _ => simp only [apply, noteAction_mana, noteAction_hand]; exact hx
    | moveCycle _ _ | exile _ => exact hx
    | spawnUnit _ _ _ _ => simp only [apply, noteAction_mana, noteAction_hand]; exact hx
    | attack u e fa =>
      simp only [apply]; split_ifs
      · have h := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true; rw [h.1, h.2]; exact hx
      · have h := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false; rw [h.1, h.2]; exact hx
      · have h := hcs x u e (fStats I x u).attack false; rw [h.1, h.2]; exact hx
    | discard sp =>
      have hpos : 1 ≤ x.hand.card := Multiset.card_pos.mpr (fun h0 => by have hm := hen.1; rw [h0] at hm; simp at hm)
      have hc : (x.hand.erase sp).card = x.hand.card - 1 := Multiset.card_erase_of_mem hen.1
      simp only [apply, hc]; omega
    | castFester e => have h := hdm (chargeSpell x .fester (I.typeStats (I.eType e)).ward) e 1; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castDismember e => have h := hdm (chargeSpell x .dismember (I.typeStats (I.eType e)).ward) e 3; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castUnsummon e => have h := hun (chargeSpell x .unsummon (I.typeStats (I.eType e)).ward) e 1; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castWildCardDmg e => have h := hdm (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castWildCardUnsummon e => have h := hun (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castCleave u e => have h := hcs (chargeSpell x .cleave (I.typeStats (I.eType e)).ward) u e 1 false; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2.2.2.2.2
    | castSunder u e => have h := hcs (chargeSpell x .sunder (I.typeStats (I.eType e)).ward) u e 2 false; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2.2.2.2.2
    | castIntoTheVoid u e => have h := hcs (chargeSpell x .into_the_void (I.typeStats (I.eType e)).ward) u e 1 true; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2.2.2.2.2
    | castUnholyMight u e => have h := hcs (chargeSpell x .unholy_might (I.typeStats (I.eType e)).ward) u e 1 true; simp only [apply]; rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2.2.2.2.2
    | castTrap e _ =>
      have h := hdm (chargeSpell x .trap (I.typeStats (I.eType e)).ward) e 1
      simp only [apply]; split_ifs <;> (rw [h.1, h.2]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2)
    | castTerrain τ anc _ =>
      simp only [apply, noteAction_mana, noteAction_hand]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2
    | castTerraformFriendly _ anc _ =>
      simp only [apply, noteAction_mana, noteAction_hand]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2
    | castRaiseZombie anc _ _ =>
      simp only [apply, noteAction_mana, noteAction_hand]; exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2
    | castCriticalHit _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2
    | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2
    | castImpendingDoom _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2
    | castNormalize _ => exact canPaySpell_chargeSpell_phi_nonneg hen
    | castTerraformEnemy _ _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castReposition _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2
    | castPortal _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2.2
    | castRetreat _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2.2
    | castSpawnGrant _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2
    | castLesserSpawn _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2
    | castFarspawn _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castShield _ | castProtection _ | castPersistent _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2
    | castWeaken _ | castNerf _ | castRayOfEnfeeblement _ | castFreezeRay _ | castLumbering _ | castShackle _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2
    | castWingClip _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2
    | castDrain => exact canPaySpell_chargeSpell_phi_nonneg hen
    | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ | castSoulCatcher _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2
    | castBlockade _ _ => exact canPaySpell_chargeSpell_phi_nonneg hen.2.2.2.2.2
    | castManaWell | castRepeat => exact canPaySpell_chargeSpell_phi_nonneg hen
  induction hex with
  | nil _ => exact h0
  | cons hen _ ih => exact ih (hstep h0 hen)

theorem fullExec_preserves_no_sticky {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (h0 : ∀ u, (sa.fDur u).sticky = false)
    (hns : ∀ a ∈ ls, ∀ u, a ≠ .castSticky u)
    (hex : FullExec I sa ls sb) :
    ∀ u, (sb.fDur u).sticky = false := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      (∀ u, (x.fDur u).sticky = false) → (∀ u, a ≠ .castSticky u) →
      ∀ u, ((apply I x a).fDur u).sticky = false := by
    intro x a hx hna u
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).fDur = s0.fDur := by
      intro s0 e; unfold applyKillCore; split_ifs <;> rfl
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).fDur = s0.fDur := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;> first | rfl | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).fDur = s0.fDur := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | rfl
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').fDur = s0.fDur := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact hdm _ e _ | exact hke _ e | rfl
    have hcs : ∀ (s0 : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I s0 w e d isSt).fDur = s0.fDur := by
      intro s0 w e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 w).eAbsorb
      · simp only [hA, ↓reduceIte]; exact noteAction_fDur _ _
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact (hdm _ e _).trans (noteAction_fDur _ _)
        · simp only [↓reduceIte]; exact (hun _ e _).trans (noteAction_fDur _ _)
    have hch : ∀ (s0 : FullTurnSt U E S H T) sp wc, (chargeSpell s0 sp wc).fDur = s0.fDur := by
      intro s0 sp wc; unfold chargeSpell; split_ifs <;> rfl
    cases a with
    | castSticky w => exact False.elim (hna w rfl)
    | move _ _ _ => simp only [apply, noteAction_fDur]; exact hx u
    | spawnUnit slot _ _ _ =>
      by_cases hEq : u = Sum.inr slot
      · subst hEq; simp [apply, FriendlyDurs.empty]
      · simp only [apply, Function.update_of_ne hEq, noteAction_fDur]; exact hx u
    | castRaiseZombie _ slot _ =>
      by_cases hEq : u = Sum.inr slot
      · subst hEq; simp [apply, FriendlyDurs.empty]
      · simp only [apply, Function.update_of_ne hEq, noteAction_fDur, hch]; exact hx u
    | attack w e fa =>
      simp only [apply]; split_ifs
      · rw [hcs _ w e 1 true]; exact hx u
      · rw [hcs _ w e fa false]; exact hx u
      · rw [hcs x w e _ false]; exact hx u
    | castCleave w e | castSunder w e | castIntoTheVoid w e | castUnholyMight w e =>
      simp only [apply]; rw [hcs _ w e _ _, hch]; exact hx u
    | castFester e | castDismember e | castWildCardDmg e =>
      simp only [apply]; rw [hdm _ e _, hch]; exact hx u
    | castUnsummon e | castWildCardUnsummon e =>
      simp only [apply]; rw [hun _ e _, hch]; exact hx u
    | castTrap e _ =>
      simp only [apply]; split_ifs <;> (rw [hdm _ e _, hch]; exact hx u)
    | castTerrain _ _ _ | castTerraformFriendly _ _ _ =>
      simp only [apply, noteAction_fDur, hch]; exact hx u
    | castShield w | castProtection w | castPersistent w | castTaunt w | castAbsorb w | castUndying w | castSoulCatcher w =>
      by_cases hEq : u = w
      · subst hEq; simp only [apply, Function.update_self, hch]; exact hx u
      · simp only [apply, Function.update_of_ne hEq, hch]; exact hx u
    | _ =>
      simp only [apply, hch]; exact hx u
  induction hex with
  | nil _ => exact h0
  | cons _ _ ih => exact ih (hstep h0 (hns _ List.mem_cons_self)) (fun x hx => hns x (List.mem_cons_of_mem _ hx))

theorem enemyStickyAdj_false_of_no_sticky {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s : FullTurnSt U E S H T}
    (h0 : ∀ u, (s.fDur u).sticky = false) (e : E) :
    enemyStickyAdj I s e = false := by
  unfold enemyStickyAdj; simp [h0]

theorem canEnterHex_of_terrains_sub {H : Type} [DecidableEq H]
    {st : UnitStats} {water block1 block2 : Finset H} {t1 t2 : Terrain4 → Option H} {h : H}
    (hb : h ∉ block1 → h ∉ block2)
    (ht : ∀ τ, t2 τ = some h → t1 τ = some h)
    (hc : canEnterHex st water t1 block1 h) :
    canEnterHex st water t2 block2 h :=
  ⟨hb hc.1, hc.2.1, fun τ hτ => hc.2.2 τ (ht τ hτ)⟩

theorem walkPath_of_terrains_sub {H : Type} [DecidableEq H]
    {adj : H → H → Bool} {st : UnitStats} {water block : Finset H}
    {t1 t2 : Terrain4 → Option H} {eo : Finset H} {k : ℕ} {h1 h2 : H}
    (ht : ∀ x τ, t2 τ = some x → t1 τ = some x)
    (hw : WalkPath adj st water t1 block eo k h1 h2) :
    WalkPath adj st water t2 block eo k h1 h2 := by
  induction hw with
  | refl k h => exact .refl k h
  | step hadj hcan hne _ ih =>
    exact .step hadj (canEnterHex_of_terrains_sub id (ht _) hcan) hne ih

/-- If `w ∈ sa.fAlive` stays at `h` throughout `FullExec I sa ls sb` (no other unit at `h`),
then throughout `ls`, no other friendly or enemy unit enters `h`, no blockade is placed on `h`,
and no new terrain is placed on `h`! -/
theorem fullExec_occupied_hex_protected {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S) (h : H)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hwa : w ∈ sa.fAlive) (hpos : sa.fPos w = h)
    (huniqF : ∀ u ∈ sa.fAlive, u ≠ w → sa.fPos u ≠ h)
    (huniqE : ∀ e, sa.eFate e = .keep → sa.ePos e ≠ h)
    (hnoM : ∀ a ∈ ls, actMentionsW a w = false)
    (hex : FullExec I sa ls sb) :
    (∀ u ∈ sb.fAlive, u ≠ w → sb.fPos u ≠ h) ∧
    (∀ e, sb.eFate e = .keep → sb.ePos e ≠ h) ∧
    (h ∉ sa.blockades → h ∉ sb.blockades) ∧
    (∀ τ, sb.terrains τ = some h → sa.terrains τ = some h) := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      w ∈ x.fAlive → x.fPos w = h →
      (∀ u ∈ x.fAlive, u ≠ w → x.fPos u ≠ h) →
      (∀ e, x.eFate e = .keep → x.ePos e ≠ h) →
      actMentionsW a w = false → enabled I x a →
      w ∈ (apply I x a).fAlive ∧ (apply I x a).fPos w = h ∧
      (∀ u ∈ (apply I x a).fAlive, u ≠ w → (apply I x a).fPos u ≠ h) ∧
      (∀ e, (apply I x a).eFate e = .keep → (apply I x a).ePos e ≠ h) ∧
      (h ∉ x.blockades → h ∉ (apply I x a).blockades) ∧
      (∀ τ, (apply I x a).terrains τ = some h → x.terrains τ = some h) := by
    intro x a hwx hpx huF huE hnm hen
    have hocc : isOccupied x h := Or.inl ⟨w, hwx, hpx⟩
    have hne_occ : ∀ {h' : H}, ¬ isOccupied x h' → h' ≠ h := fun hno hEq => hno (hEq ▸ hocc)
    have hch : ∀ sp wc, (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fPos = x.fPos ∧
        (chargeSpell x sp wc).eFate = x.eFate ∧ (chargeSpell x sp wc).ePos = x.ePos ∧
        (chargeSpell x sp wc).blockades = x.blockades ∧ (chargeSpell x sp wc).terrains = x.terrains := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillCore I s0 e).fAlive = s0.fAlive ∧ (applyKillCore I s0 e).fPos = s0.fPos ∧
        (∀ e', (applyKillCore I s0 e).eFate e' = .keep → s0.eFate e' = .keep) ∧
        (applyKillCore I s0 e).ePos = s0.ePos ∧ (applyKillCore I s0 e).blockades = s0.blockades ∧
        (applyKillCore I s0 e).terrains = s0.terrains := by
      intro s0 e; unfold applyKillCore; split_ifs
      · exact ⟨rfl, rfl, fun _ hk => hk, rfl, rfl, rfl⟩
      · refine ⟨rfl, rfl, fun e' hk => ?_, rfl, rfl, rfl⟩
        by_cases hEq : e' = e; subst hEq; simp at hk; simpa [Function.update_of_ne hEq] using hk
    have hke : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillEnemy I s0 e).fAlive = s0.fAlive ∧ (applyKillEnemy I s0 e).fPos = s0.fPos ∧
        (∀ e', (applyKillEnemy I s0 e).eFate e' = .keep → s0.eFate e' = .keep) ∧
        (applyKillEnemy I s0 e).ePos = s0.ePos ∧ (applyKillEnemy I s0 e).blockades = s0.blockades ∧
        (applyKillEnemy I s0 e).terrains = s0.terrains := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨rfl, rfl, fun e' hk => by by_cases hEq : e' = e; subst hEq; simp at hk; simpa [Function.update_of_ne hEq] using hk, rfl, rfl, rfl⟩
      · exact hkc _ e
      · exact ⟨rfl, rfl, fun e' hk => by by_cases hEq : e' = e; subst hEq; simp at hk; simpa [Function.update_of_ne hEq] using hk, rfl, rfl, rfl⟩
      · exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d,
        (applyDirectDmg I s0 e d).fAlive = s0.fAlive ∧ (applyDirectDmg I s0 e d).fPos = s0.fPos ∧
        (∀ e', (applyDirectDmg I s0 e d).eFate e' = .keep → s0.eFate e' = .keep) ∧
        (applyDirectDmg I s0 e d).ePos = s0.ePos ∧ (applyDirectDmg I s0 e d).blockades = s0.blockades ∧
        (applyDirectDmg I s0 e d).terrains = s0.terrains := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | exact ⟨rfl, rfl, fun _ hk => hk, rfl, rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p',
        (applyUnsummonEnemy I s0 e p').fAlive = s0.fAlive ∧ (applyUnsummonEnemy I s0 e p').fPos = s0.fPos ∧
        (∀ e', (applyUnsummonEnemy I s0 e p').eFate e' = .keep → s0.eFate e' = .keep) ∧
        (applyUnsummonEnemy I s0 e p').ePos = s0.ePos ∧ (applyUnsummonEnemy I s0 e p').blockades = s0.blockades ∧
        (applyUnsummonEnemy I s0 e p').terrains = s0.terrains := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm _ e _
      · exact ⟨rfl, rfl, fun _ hk => hk, rfl, rfl, rfl⟩
      · exact hke _ e
      · exact ⟨rfl, rfl, fun e' hk => by by_cases hEq : e' = e; subst hEq; simp at hk; simpa [Function.update_of_ne hEq] using hk, rfl, rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt,
        (applyCombatStrike I s0 u e d isSt).fAlive = s0.fAlive ∧ (applyCombatStrike I s0 u e d isSt).fPos = s0.fPos ∧
        (∀ e', (applyCombatStrike I s0 u e d isSt).eFate e' = .keep → s0.eFate e' = .keep) ∧
        (applyCombatStrike I s0 u e d isSt).ePos = s0.ePos ∧ (applyCombatStrike I s0 u e d isSt).blockades = s0.blockades ∧
        (applyCombatStrike I s0 u e d isSt).terrains = s0.terrains := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨noteAction_fAlive _ _, noteAction_fPos _ _, fun e' hk => (congrFun (noteAction_eFate s0 u) e').symm.trans hk, noteAction_ePos _ _, noteAction_blockades _ _, noteAction_terrains _ _⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hdm s0' e (if decide (0 < sN.eCrit e) then 2 * d else d)
          exact ⟨h1.1.trans (noteAction_fAlive _ _), h1.2.1.trans (noteAction_fPos _ _), fun e' hk => (congrFun (noteAction_eFate s0 u) e').symm.trans (h1.2.2.1 e' hk), h1.2.2.2.1.trans (noteAction_ePos _ _), h1.2.2.2.2.1.trans (noteAction_blockades _ _), h1.2.2.2.2.2.trans (noteAction_terrains _ _)⟩
        · simp only [↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hun s0' e (if decide (0 < sN.eCrit e) then 2 else 1)
          exact ⟨h1.1.trans (noteAction_fAlive _ _), h1.2.1.trans (noteAction_fPos _ _), fun e' hk => (congrFun (noteAction_eFate s0 u) e').symm.trans (h1.2.2.1 e' hk), h1.2.2.2.1.trans (noteAction_ePos _ _), h1.2.2.2.2.1.trans (noteAction_blockades _ _), h1.2.2.2.2.2.trans (noteAction_terrains _ _)⟩
    cases a with
    | move u h' _ =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      refine ⟨by simp [apply, hwx], by simp [apply, Function.update_of_ne (Ne.symm hne), hpx],
              fun v hv hvw => ?_, fun e hk => by simp only [apply, noteAction_ePos]; exact huE e (by simpa [apply] using hk),
              fun hb => by simpa [apply] using hb, fun τ hτ => by simpa [apply] using hτ⟩
      by_cases hvu : v = u
      · subst hvu; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.2.2.2
      · simp only [apply, Function.update_of_ne hvu, noteAction_fPos]; exact huF v (by simpa [apply] using hv) hvw
    | moveCycle M dest =>
      have hnwM : w ∉ M := fun hIn => by simp [actMentionsW, hIn] at hnm
      refine ⟨hwx, by simp [apply, hnwM, hpx], fun v hv hvw => ?_, huE, id, fun _ hτ => hτ⟩
      simp only [apply]; split_ifs with hvM
      · obtain ⟨u, huM, hd⟩ := hen.2.2.2.1 v hvM; rw [hd]; exact huF u (hen.2.2.1 u huM).1 (fun hEq => hnwM (hEq ▸ huM))
      · exact huF v hv hvw
    | attack u e fa =>
      simp only [apply]; split_ifs
      · have h1 := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true; exact ⟨h1.1.symm ▸ hwx, (congrFun h1.2.1 w).trans hpx, fun v hv hvw => (congrFun h1.2.1 v).symm ▸ huF v (h1.1 ▸ hv) hvw, fun e' hk => (congrFun h1.2.2.2.1 e').symm ▸ huE e' (h1.2.2.1 e' hk), fun hb => h1.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun h1.2.2.2.2.2 τ).symm ▸ hτ⟩
      · have h1 := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false; exact ⟨h1.1.symm ▸ hwx, (congrFun h1.2.1 w).trans hpx, fun v hv hvw => (congrFun h1.2.1 v).symm ▸ huF v (h1.1 ▸ hv) hvw, fun e' hk => (congrFun h1.2.2.2.1 e').symm ▸ huE e' (h1.2.2.1 e' hk), fun hb => h1.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun h1.2.2.2.2.2 τ).symm ▸ hτ⟩
      · have h1 := hcs x u e (fStats I x u).attack false; exact ⟨h1.1.symm ▸ hwx, (congrFun h1.2.1 w).trans hpx, fun v hv hvw => (congrFun h1.2.1 v).symm ▸ huF v (h1.1 ▸ hv) hvw, fun e' hk => (congrFun h1.2.2.2.1 e').symm ▸ huE e' (h1.2.2.1 e' hk), fun hb => h1.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun h1.2.2.2.2.2 τ).symm ▸ hτ⟩
    | exile u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      exact ⟨Finset.mem_erase.mpr ⟨Ne.symm hne, hwx⟩, hpx, fun v hv hvw => huF v (Finset.mem_of_mem_erase hv) hvw, huE, id, fun _ hτ => hτ⟩
    | spawnUnit slot _ h' _ =>
      have hns : w ≠ Sum.inr slot := fun hEq => hen.1 (hEq ▸ hwx)
      refine ⟨by simp [apply, hwx], by simp [apply, Function.update_of_ne hns, hpx], fun v hv hvw => ?_,
              fun e hk => by simp only [apply, noteAction_ePos]; exact huE e (by simpa [apply] using hk), fun hb => by simpa [apply] using hb, fun τ hτ => by simpa [apply] using hτ⟩
      by_cases hvs : v = Sum.inr slot
      · subst hvs; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.1
      · simp only [apply, Function.update_of_ne hvs, noteAction_fPos]
        exact huF v ((Finset.mem_insert.mp (by simpa [apply] using hv)).resolve_left hvs) hvw
    | castRaiseZombie _ slot h' =>
      have hns : w ≠ Sum.inr slot := fun hEq => hen.1 (hEq ▸ hwx)
      have hc := hch .raise_zombie 0
      refine ⟨by simp [apply, hc.1, hwx], by simp [apply, Function.update_of_ne hns, hc.2.1, hpx], fun v hv hvw => ?_,
              fun e hk => by simp only [apply, noteAction_ePos, hc.2.2.2.1]; exact huE e (by simpa [apply, hc.2.2.1] using hk),
              fun hb => by simpa [apply, hc.2.2.2.2.1] using hb, fun τ hτ => by simpa [apply, hc.2.2.2.2.2] using hτ⟩
      by_cases hvs : v = Sum.inr slot
      · subst hvs; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.2.1
      · simp only [apply, Function.update_of_ne hvs, noteAction_fPos, hc.2.1]
        exact huF v ((Finset.mem_insert.mp (by simpa [apply, hc.1] using hv)).resolve_left hvs) hvw
    | castCleave u e =>
      have hc := hch .cleave (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .cleave (I.typeStats (I.eType e)).ward) u e 1 false
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castSunder u e =>
      have hc := hch .sunder (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .sunder (I.typeStats (I.eType e)).ward) u e 2 false
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castIntoTheVoid u e =>
      have hc := hch .into_the_void (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .into_the_void (I.typeStats (I.eType e)).ward) u e 1 true
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castUnholyMight u e =>
      have hc := hch .unholy_might (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .unholy_might (I.typeStats (I.eType e)).ward) u e 1 true
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castFester e =>
      have hc := hch .fester (I.typeStats (I.eType e)).ward
      have h1 := hdm (chargeSpell x .fester (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castDismember e =>
      have hc := hch .dismember (I.typeStats (I.eType e)).ward
      have h1 := hdm (chargeSpell x .dismember (I.typeStats (I.eType e)).ward) e 3
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castWildCardDmg e =>
      have hc := hch .wild_card (I.typeStats (I.eType e)).ward
      have h1 := hdm (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castUnsummon e =>
      have hc := hch .unsummon (I.typeStats (I.eType e)).ward
      have h1 := hun (chargeSpell x .unsummon (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castWildCardUnsummon e =>
      have hc := hch .wild_card (I.typeStats (I.eType e)).ward
      have h1 := hun (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
             fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
             fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
             fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castStumble e h' =>
      have hc := hch .stumble (I.typeStats (I.eType e)).ward
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e' hk => ?_, fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases he : e' = e
      · subst he; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.1
      · simp only [apply, Function.update_of_ne he, hc.2.2.2.1]; exact huE e' (by simpa [apply, hc.2.2.1] using hk)
    | castDoubleStumble e h' =>
      have hc := hch .double_stumble (I.typeStats (I.eType e)).ward
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e' hk => ?_, fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases he : e' = e
      · subst he; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.1
      · simp only [apply, Function.update_of_ne he, hc.2.2.2.1]; exact huE e' (by simpa [apply, hc.2.2.1] using hk)
    | castForceBack e h' =>
      have hc := hch .force_back (I.typeStats (I.eType e)).ward
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e' hk => ?_, fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases he : e' = e
      · subst he; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.1
      · simp only [apply, Function.update_of_ne he, hc.2.2.2.1]; exact huE e' (by simpa [apply, hc.2.2.1] using hk)
    | castWildCardMove e h' =>
      have hc := hch .wild_card (I.typeStats (I.eType e)).ward
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e' hk => ?_, fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases he : e' = e
      · subst he; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.1
      · simp only [apply, Function.update_of_ne he, hc.2.2.2.1]; exact huE e' (by simpa [apply, hc.2.2.1] using hk)
    | castTrap e h' =>
      have hc := hch .trap (I.typeStats (I.eType e)).ward
      have h1 := hdm (chargeSpell x .trap (I.typeStats (I.eType e)).ward) e 1
      simp only [apply]; split_ifs with hlt
      · have hlt' : x.eDmg e + 1 < I.eHp e := by
          have hd : (chargeSpell x .trap (I.typeStats (I.eType e)).ward).eDmg = x.eDmg := by unfold chargeSpell; split_ifs <;> rfl
          simpa [hd] using hlt
        refine ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
                fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
                fun e' hk => ?_, fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb,
                fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
        by_cases he : e' = e
        · subst he; simp only [Function.update_self]; exact hne_occ (hen.2.2.2.1 hlt').2.1
        · simp only [Function.update_of_ne he]; exact ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk)
      · exact ⟨(h1.1.trans hc.1).symm ▸ hwx, ((congrFun h1.2.1 w).trans (congrFun hc.2.1 w)).trans hpx,
               fun v hv hvw => ((congrFun h1.2.1 v).trans (congrFun hc.2.1 v)).symm ▸ huF v ((h1.1.trans hc.1) ▸ hv) hvw,
               fun e' hk => ((congrFun h1.2.2.2.1 e').trans (congrFun hc.2.2.2.1 e')).symm ▸ huE e' (hc.2.2.1 ▸ h1.2.2.1 e' hk),
               fun hb => (h1.2.2.2.2.1.trans hc.2.2.2.2.1).symm ▸ hb, fun τ hτ => ((congrFun h1.2.2.2.2.2 τ).trans (congrFun hc.2.2.2.2.2 τ)).symm ▸ hτ⟩
    | castNormalize τ0 =>
      have hc := hch .normalize 0
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e hk => (congrFun hc.2.2.2.1 e).symm ▸ huE e (hc.2.2.1 ▸ hk), fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => ?_⟩
      by_cases hEq : τ = τ0
      · subst hEq; simp [apply] at hτ
      · simp only [apply, Function.update_of_ne hEq, hc.2.2.2.2.2] at hτ; exact hτ
    | castTerrain τ0 _ h' =>
      have hc := hch τ0.spellId 0
      refine ⟨by simp [apply, hc.1, hwx], by simp [apply, hc.2.1, hpx],
              fun v hv hvw => by simp only [apply, noteAction_fPos, hc.2.1]; exact huF v (by simpa [apply, hc.1] using hv) hvw,
              fun e hk => by simp only [apply, noteAction_ePos, hc.2.2.2.1]; exact huE e (by simpa [apply, hc.2.2.1] using hk),
              fun hb => by simpa [apply, hc.2.2.2.2.1] using hb, fun τ hτ => ?_⟩
      by_cases hEq : τ = τ0
      · subst hEq; simp only [apply, Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_occ hen.2.2.2.1.1 hτ)
      · simp only [apply, Function.update_of_ne hEq, noteAction_terrains, hc.2.2.2.2.2] at hτ; exact hτ
    | castTerraformFriendly τ0 _ h' =>
      have hc := hch .terraform 0
      refine ⟨by simp [apply, hc.1, hwx], by simp [apply, hc.2.1, hpx],
              fun v hv hvw => by simp only [apply, noteAction_fPos, hc.2.1]; exact huF v (by simpa [apply, hc.1] using hv) hvw,
              fun e hk => by simp only [apply, noteAction_ePos, hc.2.2.2.1]; exact huE e (by simpa [apply, hc.2.2.1] using hk),
              fun hb => by simpa [apply, hc.2.2.2.2.1] using hb, fun τ hτ => ?_⟩
      by_cases hEq : τ = τ0
      · subst hEq; simp only [apply, Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_occ hen.2.2.2.1.1 hτ)
      · simp only [apply, Function.update_of_ne hEq, noteAction_terrains, hc.2.2.2.2.2] at hτ; exact hτ
    | castTerraformEnemy τ0 e h' =>
      have hc := hch .terraform (I.typeStats (I.eType e)).ward
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e' hk => (congrFun hc.2.2.2.1 e').symm ▸ huE e' (hc.2.2.1 ▸ hk), fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => ?_⟩
      by_cases hEq : τ = τ0
      · subst hEq; simp only [apply, Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_occ hen.2.2.1.1 hτ)
      · simp only [apply, Function.update_of_ne hEq, hc.2.2.2.2.2] at hτ; exact hτ
    | castReposition u h' =>
      have hc := hch .reposition 0
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      refine ⟨hc.1.symm ▸ hwx, by simp [apply, Function.update_of_ne (Ne.symm hne), hc.2.1, hpx], fun v hv hvw => ?_,
              fun e hk => (congrFun hc.2.2.2.1 e).symm ▸ huE e (hc.2.2.1 ▸ hk), fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases hvu : v = u
      · subst hvu; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.1
      · simp only [apply, Function.update_of_ne hvu, hc.2.1]; exact huF v (hc.1 ▸ hv) hvw
    | castRetreat u h' =>
      have hc := hch .retreat 0
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      refine ⟨hc.1.symm ▸ hwx, by simp [apply, Function.update_of_ne (Ne.symm hne), hc.2.1, hpx], fun v hv hvw => ?_,
              fun e hk => (congrFun hc.2.2.2.1 e).symm ▸ huE e (hc.2.2.1 ▸ hk), fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases hvu : v = u
      · subst hvu; simp only [apply, Function.update_self]; exact hne_occ hen.2.2.2.2.1
      · simp only [apply, Function.update_of_ne hvu, hc.2.1]; exact huF v (hc.1 ▸ hv) hvw
    | castPortal u₁ u₂ =>
      have hc := hch .portal 0
      have hne1 : u₁ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have hne2 : u₂ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      refine ⟨hc.1.symm ▸ hwx, by simp [apply, Function.update_of_ne (Ne.symm hne1), Function.update_of_ne (Ne.symm hne2), hc.2.1, hpx],
              fun v hv hvw => ?_, fun e hk => (congrFun hc.2.2.2.1 e).symm ▸ huE e (hc.2.2.1 ▸ hk),
              fun hb => hc.2.2.2.2.1.symm ▸ hb, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      by_cases hv2 : v = u₂
      · subst hv2; simp only [apply, Function.update_self, hc.2.1]; exact huF u₁ hen.1 hne1
      · by_cases hv1 : v = u₁
        · subst hv1; simp only [apply, Function.update_of_ne hv2, Function.update_self, hc.2.1]; exact huF u₂ hen.2.1 hne2
        · simp only [apply, Function.update_of_ne hv2, Function.update_of_ne hv1, hc.2.1]; exact huF v (hc.1 ▸ hv) hvw
    | castBlockade _ h' =>
      have hc := hch .blockade 0
      refine ⟨hc.1.symm ▸ hwx, (congrFun hc.2.1 w).trans hpx, fun v hv hvw => (congrFun hc.2.1 v).symm ▸ huF v (hc.1 ▸ hv) hvw,
              fun e hk => (congrFun hc.2.2.2.1 e).symm ▸ huE e (hc.2.2.1 ▸ hk), fun hb => ?_, fun τ hτ => (congrFun hc.2.2.2.2.2 τ).symm ▸ hτ⟩
      simp only [apply, Finset.mem_insert, hc.2.2.2.2.1, not_or]; exact ⟨Ne.symm (hne_occ hen.2.2.2.1.1), hb⟩
    | discard _ | castCriticalHit _ | castImpendingDoom _ | castSpawnGrant _ | castLesserSpawn _ | castFarspawn _
    | castShield _ | castProtection _ | castPersistent _ | castWeaken _ | castNerf _ | castRayOfEnfeeblement _
    | castFreezeRay _ | castLumbering _ | castShackle _ | castWingClip _ | castDrain
    | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ | castSoulCatcher _
    | castManaWell | castRepeat =>
      exact ⟨by simp [apply, chargeSpell, hwx], by simp [apply, chargeSpell, hpx],
             fun v hv hvw => by simp only [apply, chargeSpell] at hv ⊢; exact huF v hv hvw,
             fun e hk => by simp only [apply, chargeSpell] at hk ⊢; exact huE e hk,
             fun hb => by simpa [apply, chargeSpell] using hb, fun τ hτ => by simpa [apply, chargeSpell] using hτ⟩
  induction hex with
  | nil _ => exact ⟨huniqF, huniqE, id, fun _ hτ => hτ⟩
  | cons hen _ ih =>
    have hs := hstep hwa hpos huniqF huniqE (hnoM _ List.mem_cons_self) hen
    have hr := ih hs.1 hs.2.1 hs.2.2.1 hs.2.2.2.1 (fun z hz => hnoM z (List.mem_cons_of_mem _ hz))
    exact ⟨hr.1, hr.2.1, fun hb => hr.2.2.1 (hs.2.2.2.2.1 hb), fun τ hτ => hs.2.2.2.2.2 τ (hr.2.2.2 τ hτ)⟩

/-! ### 5. Lemma A: Commuting Spawn Grants (`castSpawnGrant`, `castLesserSpawn`, `castFarspawn`) -/

def GrantRel {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (w : FUnit U S) (sp : SpellId) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay sp 0 sd sa ∧
  sa = { sd with
    hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
    fSpawnGrant := if sp = .spawn then insert w sd.fSpawnGrant else sd.fSpawnGrant,
    fLesserGrant := if sp = .lesser_spawn then Function.update sd.fLesserGrant w (sd.fLesserGrant w + 1) else sd.fLesserGrant,
    fFarGrant := if sp = .farspawn then Function.update sd.fFarGrant w (sd.fFarGrant w + 1) else sd.fFarGrant }

theorem fStats_nonSpawn_eq_of_grantRel {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {w u : FUnit U S} {sp : SpellId} {sd sa : FullTurnSt U E S H T}
    (hR : GrantRel w sp sd sa) :
    (fStats I sa u).attack = (fStats I sd u).attack ∧
    (fStats I sa u).defense = (fStats I sd u).defense ∧
    (fStats I sa u).speed = (fStats I sd u).speed ∧
    (fStats I sa u).flying = (fStats I sd u).flying ∧
    (fStats I sa u).lumbering = (fStats I sd u).lumbering ∧
    (fStats I sa u).flurry = (fStats I sd u).flurry ∧
    (fStats I sa u).starCount = (fStats I sd u).starCount ∧
    (fStats I sa u).persistent = (fStats I sd u).persistent ∧
    (fStats I sa u).range = (fStats I sd u).range ∧
    (fStats I sa u).isNecro = (fStats I sd u).isNecro ∧
    (fStats I sa u).ward = (fStats I sd u).ward ∧
    (u ≠ w → fStats I sa u = fStats I sd u) := by
  have hst := hR.2
  generalize sa.hand = ha, sa.mana = ma, sa.repeatActive = ra at hst
  subst hst
  unfold fStats effectiveFriendlyStats
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun hne => ?_⟩
  split_ifs with hs <;> simp [Finset.mem_insert, hne]

theorem canEnterHex_of_stats_eq {H : Type} [DecidableEq H]
    {s1 s2 : UnitStats} {water block : Finset H} {terr : Terrain4 → Option H} {h : H}
    (hd : s1.defense = s2.defense) (hs : s1.speed = s2.speed) (hf : s1.flying = s2.flying) (hp : s1.persistent = s2.persistent) :
    canEnterHex s1 water terr block h ↔ canEnterHex s2 water terr block h := by
  unfold canEnterHex terrainAllowsEntry
  constructor <;> intro ⟨h1, h2, h3⟩ <;> refine ⟨h1, by simpa [hf] using h2, fun τ hτ => ?_⟩
  · have := h3 τ hτ; cases τ <;> simp_all
  · have := h3 τ hτ; cases τ <;> simp_all

theorem walkPath_of_stats_eq {H : Type} [DecidableEq H]
    {adj : H → H → Bool} {s1 s2 : UnitStats} {water block eo : Finset H}
    {terr : Terrain4 → Option H} {k : ℕ} {h1 h2 : H}
    (hd : s1.defense = s2.defense) (hs : s1.speed = s2.speed) (hf : s1.flying = s2.flying) (hp : s1.persistent = s2.persistent)
    (hw : WalkPath adj s1 water terr block eo k h1 h2) :
    WalkPath adj s2 water terr block eo k h1 h2 := by
  induction hw with
  | refl k h => exact .refl k h
  | step hadj hcan hne _ ih =>
    exact .step hadj ((canEnterHex_of_stats_eq hd hs hf hp).mp hcan) (by simpa [hf] using hne) ih

def actAttacksW {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (a : FullAct U E S H T) (w : FUnit U S) : Bool :=
  match a with
  | .attack w' _ _ | .castCleave w' _ | .castSunder w' _ | .castIntoTheVoid w' _ | .castUnholyMight w' _ =>
    decide (w' = w)
  | _ => false

theorem fullExec_det {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    {I : FullTurnInst U E S H T} {s s₁ s₂ : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (h1 : FullExec I s ls s₁) (h2 : FullExec I s ls s₂) : s₁ = s₂ := by
  induction h1 with
  | nil _ => cases h2; rfl
  | cons _ _ ih => cases h2 with | cons _ h2' => exact ih h2'

theorem commute_grant_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {s s_mid : FullTurnSt U E S H T} {p : FullAct U E S H T} {L : List (FullAct U E S H T)}
    (hp : p = .castSpawnGrant w ∨ p = .castLesserSpawn w ∨ p = .castFarspawn w)
    (hen_p : enabled I s p) (hex_L : FullExec I (apply I s p) L s_mid)
    (hclean : CoreBlockClean L) (hrep0 : s.repeatActive = false) (hrep_mid : s_mid.repeatActive = false)
    (hno_ex : ∀ a ∈ L, actExhaustsOrExiles a w = false)
    (hno_gr : ∀ a ∈ L, actUsesGrantOrBanner a w = false)
    (hno_atk : p = .castSpawnGrant w → ∀ a ∈ L, actAttacksW a w = false) :
    FullExec I s (L ++ [p]) s_mid ∧
    (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s p) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  let sp : SpellId := match p with | .castSpawnGrant _ => .spawn | .castLesserSpawn _ => .lesser_spawn | _ => .farspawn
  have hsp_atk : sp = .spawn → ∀ a ∈ L, actAttacksW a w = false := by
    rcases hp with rfl | rfl | rfl
    · exact fun _ => hno_atk rfl
    · intro h; simp [sp] at h
    · intro h; simp [sp] at h
  have hstep : ∀ {sd sa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      w ∈ sd.fAlive → GrantRel w sp sd sa →
      (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      actUsesGrantOrBanner a w = false → (sp = .spawn → actAttacksW a w = false) → enabled I sa a →
      enabled I sd a ∧ GrantRel w sp (apply I sd a) (apply I sa a) := by
    intro sd sa a hwa hR hnd hnmw hng hna_atk hen
    have hch : ∀ sp' wc' {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa → sp' ∈ xa.hand →
        GrantRel w sp (chargeSpell xd sp' wc') (chargeSpell xa sp' wc') := by
      intro sp' wc' xd xa hr hm
      have hsp := skipSpellPay_chargeSpell (wc' := wc') hr.1 hm
      refine ⟨hsp, ?_⟩
      have hst := hr.2; have hreq : xa.repeatActive = xd.repeatActive := hr.1.2.1.symm
      rw [hreq] at hst
      generalize xa.hand = ha, xa.mana = ma at hst
      subst hst
      unfold chargeSpell; rfl
    have hna : ∀ (u : FUnit U S) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (noteAction xd u) (noteAction xa u) := by
      intro u xd xa hr
      have hst := hr.2; generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hst hr
      subst hst
      refine ⟨by simpa [SkipSpellPay] using hr.1, ?_⟩
      unfold noteAction; dsimp only
      cases hlm : xd.lastMover with
      | none => simp [hlm]
      | some prev =>
        dsimp only
        by_cases hc : prev ≠ u ∧ prev ∈ xd.fAlive
        · simp only [eq_true hc, ↓reduceIte]
        · simp only [eq_false hc, ↓reduceIte, hlm]
    have hkc : ∀ (e : E) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (applyKillCore I xd e) (applyKillCore I xa e) := by
      intro e xd xa hr; have hst := hr.2; generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hst hr
      subst hst; unfold applyKillCore
      by_cases hu : e ∈ xd.eUndying <;> simp only [hu, ↓reduceIte] <;> exact ⟨hr.1, rfl⟩
    have hke : ∀ (e : E) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (applyKillEnemy I xd e) (applyKillEnemy I xa e) := by
      intro e xd xa hr; have hst := hr.2; generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hst hr
      subst hst; unfold applyKillEnemy; dsimp only
      by_cases hn : I.eNecro e = true
      · simp only [hn, ↓reduceIte]; exact ⟨hr.1, rfl⟩
      · simp only [hn, Bool.false_eq_true, ↓reduceIte]
        by_cases hsc : e ∈ xd.eSoulCatcher
        · simp only [hsc, ↓reduceIte]
          by_cases hd : (xd.eDur e).impendingDoom = true
          · simp only [hd, ↓reduceIte]; exact hkc e ⟨hr.1, rfl⟩
          · simp only [hd, Bool.false_eq_true, ↓reduceIte]; exact ⟨hr.1, rfl⟩
        · simp only [hsc, ↓reduceIte]; exact hkc e ⟨hr.1, rfl⟩
    have hdm : ∀ (e : E) (d : ℕ) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (applyDirectDmg I xd e d) (applyDirectDmg I xa e d) := by
      intro e d xd xa hr; have hst := hr.2; generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hst hr
      subst hst; unfold applyDirectDmg; dsimp only
      by_cases hl : I.eHp e ≤ xd.eDmg e + d
      · simp only [hl, ↓reduceIte]; exact hke e ⟨hr.1, rfl⟩
      · simp only [hl, ↓reduceIte]; exact ⟨hr.1, rfl⟩
    have hun : ∀ (e : E) (p' : ℕ) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (applyUnsummonEnemy I xd e p') (applyUnsummonEnemy I xa e p') := by
      intro e p' xd xa hr; have hst := hr.2; generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hst hr
      subst hst; unfold applyUnsummonEnemy; dsimp only
      by_cases hp0 : (I.typeStats (I.eType e)).persistent = true
      · simp only [hp0, ↓reduceIte]; exact hdm e _ ⟨hr.1, rfl⟩
      · simp only [hp0, Bool.false_eq_true, ↓reduceIte]
        by_cases hn : I.eNecro e = true
        · simp only [hn, ↓reduceIte]; exact ⟨hr.1, rfl⟩
        · simp only [hn, Bool.false_eq_true, ↓reduceIte]
          by_cases hd : (xd.eDur e).impendingDoom = true
          · simp only [hd, ↓reduceIte]; exact hke e ⟨hr.1, rfl⟩
          · simp only [hd, Bool.false_eq_true, ↓reduceIte]; exact ⟨hr.1, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e : E) (d : ℕ) (isSt : Bool) {xd xa : FullTurnSt U E S H T}, GrantRel w sp xd xa →
        GrantRel w sp (applyCombatStrike I xd u e d isSt) (applyCombatStrike I xa u e d isSt) := by
      intro u e d isSt xd xa hr
      have hn := hna u hr
      have hst := hn.2
      have hsp_eq : SkipSpellPay sp 0 (noteAction xd u) (noteAction xa u) := hn.1
      unfold SkipSpellPay at hsp_eq
      unfold applyCombatStrike; dsimp only
      have hst0 := hst
      generalize (noteAction xa u).hand = ha, (noteAction xa u).mana = ma, (noteAction xa u).repeatActive = ra at hst0 hsp_eq
      rw [hst0]
      by_cases hA : e ∈ (noteAction xd u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨⟨rfl, hsp_eq.2.1, hsp_eq.2.2.1, hsp_eq.2.2.2⟩, rfl⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e _ ⟨⟨rfl, hsp_eq.2.1, hsp_eq.2.2.1, hsp_eq.2.2.2⟩, rfl⟩
        · simp only [↓reduceIte]; exact hun e _ ⟨⟨rfl, hsp_eq.2.1, hsp_eq.2.2.1, hsp_eq.2.2.2⟩, rfl⟩
    have hfs := fun u => fStats_nonSpawn_eq_of_grantRel I (u := u) hR
    have hfs_full : ∀ u, (sp = .spawn → u ≠ w) → fStats I sa u = fStats I sd u := by
      intro u hne
      by_cases hsp0 : sp = .spawn
      · exact (hfs u).2.2.2.2.2.2.2.2.2.2.2 (hne hsp0)
      · have hst := hR.2; generalize sa.hand = ha, sa.mana = ma, sa.repeatActive = ra at hst
        subst hst; unfold fStats; simp [hsp0]
    have hst := hR.2; generalize sa.hand = ha, sa.mana = ma, sa.repeatActive = ra at hst hR
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | move u h steps =>
      subst hst
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
               walkPath_of_stats_eq (hfs u).2.1 (hfs u).2.2.1 (hfs u).2.2.2.1 (hfs u).2.2.2.2.2.2.2.1 hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩, ?_⟩
      have hn := hna u hR; have hst' := hn.2
      generalize (noteAction _ u).hand = h1, (noteAction _ u).mana = m1, (noteAction _ u).repeatActive = r1 at hst' hn
      exact ⟨hn.1, by simp only [apply]; rw [hst']⟩
    | moveCycle M dest =>
      subst hst
      refine ⟨⟨hen.1, hen.2.1, fun u hu => ?_, hen.2.2.2.1, hen.2.2.2.2⟩, ⟨hR.1, rfl⟩⟩
      have h0 := hen.2.2.1 u hu
      exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, walkPath_of_stats_eq (hfs u).2.1 (hfs u).2.2.1 (hfs u).2.2.2.1 (hfs u).2.2.2.2.2.2.2.1 h0.2.2.2.2.2⟩
    | attack u e fa =>
      have hfs_u : fStats I sa u = fStats I sd u := hfs_full u (fun hsp0 hEq => by subst hEq; have := hna_atk hsp0; simp [actAttacksW] at this)
      have hen' : enabled I sd (.attack u e fa) := by
        dsimp only [enabled] at hen ⊢; rw [hfs_u] at hen; subst hst; exact hen
      refine ⟨hen', ?_⟩
      simp only [apply, hfs_u]
      split_ifs
      · subst hst; exact hcs u e 1 true ⟨hR.1, rfl⟩
      · subst hst; exact hcs u e fa false ⟨hR.1, rfl⟩
      · subst hst; exact hcs u e _ false hR
    | exile u => subst hst; exact ⟨hen, ⟨hR.1, rfl⟩⟩
    | spawnUnit slot t h anc =>
      have hne : anc ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hns : Sum.inr slot ≠ w := fun hEq => hen.1 (by subst hst; exact hEq ▸ hwa)
      have hfs_a := (hfs anc).2.2.2.2.2.2.2.2.2.2.2 hne
      have hlg : sa.fLesserGrant anc = sd.fLesserGrant anc := by rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hfg : sa.fFarGrant anc = sd.fFarGrant anc := by rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hen' : enabled I sd (.spawnUnit slot t h anc) := by
        dsimp only [enabled] at hen ⊢
        rw [hfs_a, hlg, hfg] at hen
        subst hst; exact hen
      refine ⟨hen', ?_⟩
      have hn := hna anc hR
      have hfs_na := (fStats_nonSpawn_eq_of_grantRel I (u := anc) hn).2.2.2.2.2.2.2.2.2.2.2 hne
      have hst' := hn.2
      have hpos_eq : (noteAction sa anc).fPos = (noteAction sd anc).fPos := by rw [hst']
      have hlg_eq : (noteAction sa anc).fLesserGrant anc = (noteAction sd anc).fLesserGrant anc := by
        rw [hst']; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      refine ⟨hn.1, ?_⟩
      simp only [apply, hfs_na, hpos_eq, hlg_eq]
      generalize (noteAction sa anc).hand = h1, (noteAction sa anc).mana = m1, (noteAction sa anc).repeatActive = r1 at hst'
      rw [hst']
      congr 1
      · by_cases hsp0 : sp = .lesser_spawn
        · simp only [hsp0, ↓reduceIte]
          generalize (!((fStats I (noteAction sd anc) anc).spawn && I.adj ((noteAction sd anc).fPos anc) h) && decide (0 < (noteAction sd anc).fLesserGrant anc) && I.adj ((noteAction sd anc).fPos anc) h) = b
          cases b
          · ext x; by_cases hx : x = w
            · subst hx; simp
            · simp [Function.update_of_ne hx]
          · ext x; by_cases hx : x = w
            · subst hx; simp [Function.update_of_ne (Ne.symm hne)]
            · by_cases hxa : x = anc
              · subst hxa; simp [Function.update_of_ne hx]
              · simp [Function.update_of_ne hx, Function.update_of_ne hxa]
        · simp only [hsp0, ↓reduceIte]
      · by_cases hsp0 : sp = .farspawn
        · simp only [hsp0, ↓reduceIte]
          generalize (!((fStats I (noteAction sd anc) anc).spawn && I.adj ((noteAction sd anc).fPos anc) h) && !(!((fStats I (noteAction sd anc) anc).spawn && I.adj ((noteAction sd anc).fPos anc) h) && decide (0 < (noteAction sd anc).fLesserGrant anc) && I.adj ((noteAction sd anc).fPos anc) h)) = b
          cases b
          · ext x; by_cases hx : x = w
            · subst hx; simp
            · simp [Function.update_of_ne hx]
          · ext x; by_cases hx : x = w
            · subst hx; simp [Function.update_of_ne (Ne.symm hne)]
            · by_cases hxa : x = anc
              · subst hxa; simp [Function.update_of_ne hx]
              · simp [Function.update_of_ne hx, Function.update_of_ne hxa]
        · simp only [hsp0, ↓reduceIte]
    | castRaiseZombie anc slot h =>
      have hne : anc ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hns : Sum.inr slot ≠ w := fun hEq => hen.1 (by subst hst; exact hEq ▸ hwa)
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2
      have hfg : sa.fFarGrant anc = sd.fFarGrant anc := by rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hen' : enabled I sd (.castRaiseZombie anc slot h) := by
        dsimp only [enabled] at hen ⊢
        rw [hfg] at hen
        subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, hpay⟩
      refine ⟨hen', ?_⟩
      have hn := hna anc (hch .raise_zombie 0 hR hen.2.2.2.2.2.2.2.1)
      have hst' := hn.2
      have hpos_eq : (noteAction (chargeSpell sa .raise_zombie 0) anc).fPos = (noteAction (chargeSpell sd .raise_zombie 0) anc).fPos := by rw [hst']
      refine ⟨hn.1, ?_⟩
      simp only [apply, hpos_eq]
      generalize (noteAction (chargeSpell sa .raise_zombie 0) anc).hand = h1,
                 (noteAction (chargeSpell sa .raise_zombie 0) anc).mana = m1,
                 (noteAction (chargeSpell sa .raise_zombie 0) anc).repeatActive = r1 at hst'
      rw [hst']
      congr 1
      by_cases hsp0 : sp = .farspawn
      · simp only [hsp0, ↓reduceIte]
        generalize (!(I.adj ((noteAction (chargeSpell sd .raise_zombie 0) anc).fPos anc) h)) = b
        cases b
        · ext x; by_cases hx : x = w
          · subst hx; simp
          · simp [Function.update_of_ne hx]
        · ext x; by_cases hx : x = w
          · subst hx; simp [Function.update_of_ne (Ne.symm hne)]
          · by_cases hxa : x = anc
            · subst hxa; simp [Function.update_of_ne hx]
            · simp [Function.update_of_ne hx, Function.update_of_ne hxa]
      · simp only [hsp0, ↓reduceIte]
    | castCleave u e =>
      have hfs_u : fStats I sa u = fStats I sd u := hfs_full u (fun hsp0 hEq => by subst hEq; have := hna_atk hsp0; simp [actAttacksW] at this)
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2.2.2.2.2
      refine ⟨by dsimp only [enabled] at hen ⊢; rw [hfs_u] at hen; subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
              hcs u e 1 false (hch .cleave _ hR hen.2.2.2.2.2.2.2.2.2.2.2.1)⟩
    | castSunder u e =>
      have hfs_u : fStats I sa u = fStats I sd u := hfs_full u (fun hsp0 hEq => by subst hEq; have := hna_atk hsp0; simp [actAttacksW] at this)
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2.2.2.2.2
      refine ⟨by dsimp only [enabled] at hen ⊢; rw [hfs_u] at hen; subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
              hcs u e 2 false (hch .sunder _ hR hen.2.2.2.2.2.2.2.2.2.2.2.1)⟩
    | castIntoTheVoid u e =>
      have hfs_u : fStats I sa u = fStats I sd u := hfs_full u (fun hsp0 hEq => by subst hEq; have := hna_atk hsp0; simp [actAttacksW] at this)
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2.2.2.2.2
      refine ⟨by dsimp only [enabled] at hen ⊢; rw [hfs_u] at hen; subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
              hcs u e 1 true (hch .into_the_void _ hR hen.2.2.2.2.2.2.2.2.2.2.2.1)⟩
    | castUnholyMight u e =>
      have hfs_u : fStats I sa u = fStats I sd u := hfs_full u (fun hsp0 hEq => by subst hEq; have := hna_atk hsp0; simp [actAttacksW] at this)
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2.2.2.2.2
      refine ⟨by dsimp only [enabled] at hen ⊢; rw [hfs_u] at hen; subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
              hcs u e 1 true (hch .unholy_might _ hR hen.2.2.2.2.2.2.2.2.2.2.2.1)⟩
    | castFester e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, hdm e 1 (hch .fester _ hR hen.2.2.2.1)⟩
    | castDismember e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, hdm e 3 (hch .dismember _ hR hen.2.2.2.1)⟩
    | castUnsummon e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, hun e 1 (hch .unsummon _ hR hen.2.2.2.1)⟩
    | castWildCardDmg e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, hdm e 1 (hch .wild_card _ hR hen.2.2.2.1)⟩
    | castWildCardUnsummon e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, hun e 1 (hch .wild_card _ hR hen.2.2.2.1)⟩
    | castTrap e h =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hc := hch .trap (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.1
      have hd := hdm e 1 hc
      refine ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hpay⟩, ?_⟩
      have hlt_eq : (chargeSpell sa .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e ↔
                    (chargeSpell sd .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := by rw [hc.2]
      simp only [apply, hlt_eq]; split_ifs
      · refine ⟨hd.1, ?_⟩
        have hst' := hd.2
        generalize (applyDirectDmg I (chargeSpell sa .trap (I.typeStats (I.eType e)).ward) e 1).hand = h1,
                   (applyDirectDmg I (chargeSpell sa .trap (I.typeStats (I.eType e)).ward) e 1).mana = m1,
                   (applyDirectDmg I (chargeSpell sa .trap (I.typeStats (I.eType e)).ward) e 1).repeatActive = r1 at hst'
        rw [hst']
      · exact hd
    | castTerrain τ anc h =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hn := hna anc (hch τ.spellId 0 hR hen.2.2.2.2.1)
      have hst' := hn.2; generalize (noteAction (chargeSpell sa τ.spellId 0) anc).hand = h1, (noteAction (chargeSpell sa τ.spellId 0) anc).mana = m1, (noteAction (chargeSpell sa τ.spellId 0) anc).repeatActive = r1 at hst' hn
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hpay⟩, ⟨hn.1, by simp only [apply]; rw [hst']⟩⟩
    | castTerraformFriendly τ anc h =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hn := hna anc (hch .terraform 0 hR hen.2.2.2.2.1)
      have hst' := hn.2; generalize (noteAction (chargeSpell sa .terraform 0) anc).hand = h1, (noteAction (chargeSpell sa .terraform 0) anc).mana = m1, (noteAction (chargeSpell sa .terraform 0) anc).repeatActive = r1 at hst' hn
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hpay⟩, ⟨hn.1, by simp only [apply]; rw [hst']⟩⟩
    | castReposition u h =>
      have hfs_u := hfs u
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2
      have hc := hch .reposition 0 hR hen.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .reposition 0).hand = h1, (chargeSpell sa .reposition 0).mana = m1, (chargeSpell sa .reposition 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, (canEnterHex_of_stats_eq hfs_u.2.1 hfs_u.2.2.1 hfs_u.2.2.2.1 hfs_u.2.2.2.2.2.2.2.1).mp hen.2.2.2.2.1, hpay⟩,
             ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castRetreat u h =>
      have hfs_u := hfs u
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2
      have hc := hch .retreat 0 hR hen.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .retreat 0).hand = h1, (chargeSpell sa .retreat 0).mana = m1, (chargeSpell sa .retreat 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, (canEnterHex_of_stats_eq hfs_u.2.1 hfs_u.2.2.1 hfs_u.2.2.2.1 hfs_u.2.2.2.2.2.2.2.1).mp hen.2.2.2.2.2.1, hpay⟩,
             ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castPortal u₁ u₂ =>
      have hfs1 := hfs u₁; have hfs2 := hfs u₂
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2.2
      have hc := hch .portal 0 hR hen.2.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .portal 0).hand = h1, (chargeSpell sa .portal 0).mana = m1, (chargeSpell sa .portal 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1,
                 (canEnterHex_of_stats_eq hfs1.2.1 hfs1.2.2.1 hfs1.2.2.2.1 hfs1.2.2.2.2.2.2.2.1).mp hen.2.2.2.2.2.1,
                 (canEnterHex_of_stats_eq hfs2.2.1 hfs2.2.2.1 hfs2.2.2.2.1 hfs2.2.2.2.2.2.2.2.1).mp hen.2.2.2.2.2.2.1, hpay⟩,
             ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castSpawnGrant u =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .spawn 0 hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .spawn 0).hand = h1, (chargeSpell sa .spawn 0).mana = m1, (chargeSpell sa .spawn 0).repeatActive = r1 at hst' hc
      refine ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, ?_⟩⟩
      simp only [apply]; rw [hst']; congr 1; split_ifs <;> simp [Finset.insert_comm]
    | castLesserSpawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hbc : fBannerCount I sa u = fBannerCount I sd u := by
        unfold fBannerCount; rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hc := hch .lesser_spawn 0 hR hen.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .lesser_spawn 0).hand = h1, (chargeSpell sa .lesser_spawn 0).mana = m1, (chargeSpell sa .lesser_spawn 0).repeatActive = r1 at hst' hc
      refine ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, by simpa [hbc] using hen.2.2.2.1, hpay⟩, ⟨hc.1, ?_⟩⟩
      simp only [apply]; rw [hst']; congr 1
      by_cases hsp0 : sp = .lesser_spawn
      · simp only [hsp0, ↓reduceIte]; ext x; by_cases hxu : x = u <;> by_cases hxw : x = w <;> simp [hxu, hxw, hne, Ne.symm hne, Function.update_of_ne]
      · simp only [hsp0, ↓reduceIte]
    | castFarspawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      have hbc : fBannerCount I sa u = fBannerCount I sd u := by
        unfold fBannerCount; rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hc := hch .farspawn 0 hR hen.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .farspawn 0).hand = h1, (chargeSpell sa .farspawn 0).mana = m1, (chargeSpell sa .farspawn 0).repeatActive = r1 at hst' hc
      refine ⟨by subst hst; exact ⟨hen.1, hen.2.1, by simpa [hbc] using hen.2.2.1, hpay⟩, ⟨hc.1, ?_⟩⟩
      simp only [apply]; rw [hst']; congr 1
      by_cases hsp0 : sp = .farspawn
      · simp only [hsp0, ↓reduceIte]; ext x; by_cases hxu : x = u <;> by_cases hxw : x = w <;> simp [hxu, hxw, hne, Ne.symm hne, Function.update_of_ne]
      · simp only [hsp0, ↓reduceIte]
    | castTaunt u | castSticky u | castAbsorb u | castUndying u | castSoulCatcher u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      have hbc : fBannerCount I sa u = fBannerCount I sd u := by
        unfold fBannerCount; rw [hst]; dsimp only; split_ifs <;> simp [Function.update_of_ne hne]
      have hc := hch _ 0 hR hen.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa _ 0).hand = h1, (chargeSpell sa _ 0).mana = m1, (chargeSpell sa _ 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, by simpa [hbc] using hen.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castRepeat =>
      have hpay := skipSpellPay_canPay hR.1 hen
      have hc := hch .repeat 0 hR hen.1
      have hst' := hc.2; generalize (chargeSpell sa .repeat 0).hand = h1, (chargeSpell sa .repeat 0).mana = m1, (chargeSpell sa .repeat 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact hpay, ⟨⟨hc.1.1, rfl, hc.1.2.2.1, hc.1.2.2.2⟩, by simp only [apply]; rw [hst']⟩⟩
    | castCriticalHit e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .critical_hit (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .critical_hit (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .critical_hit (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .critical_hit (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castShield _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .shield 0 hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .shield 0).hand = h1, (chargeSpell sa .shield 0).mana = m1, (chargeSpell sa .shield 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castProtection _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .protection 0 hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .protection 0).hand = h1, (chargeSpell sa .protection 0).mana = m1, (chargeSpell sa .protection 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castPersistent _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .persistent 0 hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .persistent 0).hand = h1, (chargeSpell sa .persistent 0).mana = m1, (chargeSpell sa .persistent 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castWeaken e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .weaken (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .weaken (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .weaken (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .weaken (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castNerf e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .nerf (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .nerf (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .nerf (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .nerf (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castRayOfEnfeeblement e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .ray_of_enfeeblement (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .ray_of_enfeeblement (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .ray_of_enfeeblement (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .ray_of_enfeeblement (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castFreezeRay e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .freeze_ray (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .freeze_ray (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .freeze_ray (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .freeze_ray (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castLumbering e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .lumbering (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .lumbering (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .lumbering (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .lumbering (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castShackle e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2
      have hc := hch .shackle (I.typeStats (I.eType e)).ward hR hen.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .shackle (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .shackle (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .shackle (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castStumble e _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2
      have hc := hch .stumble (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .stumble (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .stumble (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .stumble (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castDoubleStumble e _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2
      have hc := hch .double_stumble (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .double_stumble (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .double_stumble (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .double_stumble (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castForceBack e _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2
      have hc := hch .force_back (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .force_back (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .force_back (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .force_back (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castWildCardMove e _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2.2
      have hc := hch .wild_card (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .wild_card (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .wild_card (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .wild_card (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castImpendingDoom e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hc := hch .impending_doom (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .impending_doom (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .impending_doom (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .impending_doom (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castWingClip e =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2
      have hc := hch .wing_clip (I.typeStats (I.eType e)).ward hR hen.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .wing_clip (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .wing_clip (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .wing_clip (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castNormalize _ =>
      have hpay := skipSpellPay_canPay hR.1 hen
      have hc := hch .normalize 0 hR hen.1
      have hst' := hc.2; generalize (chargeSpell sa .normalize 0).hand = h1, (chargeSpell sa .normalize 0).mana = m1, (chargeSpell sa .normalize 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact hpay, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castDrain =>
      have hpay := skipSpellPay_canPay hR.1 hen
      have hc := hch .drain 0 hR hen.1
      have hst' := hc.2; generalize (chargeSpell sa .drain 0).hand = h1, (chargeSpell sa .drain 0).mana = m1, (chargeSpell sa .drain 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact hpay, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castTerraformEnemy _ e _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2
      have hc := hch .terraform (I.typeStats (I.eType e)).ward hR hen.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .terraform (I.typeStats (I.eType e)).ward).hand = h1, (chargeSpell sa .terraform (I.typeStats (I.eType e)).ward).mana = m1, (chargeSpell sa .terraform (I.typeStats (I.eType e)).ward).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
    | castBlockade _ _ =>
      have hpay := skipSpellPay_canPay hR.1 hen.2.2.2.2.2
      have hc := hch .blockade 0 hR hen.2.2.2.2.2.1
      have hst' := hc.2; generalize (chargeSpell sa .blockade 0).hand = h1, (chargeSpell sa .blockade 0).mana = m1, (chargeSpell sa .blockade 0).repeatActive = r1 at hst' hc
      exact ⟨by subst hst; exact ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hpay⟩, ⟨hc.1, by simp only [apply]; rw [hst']⟩⟩
  -- Lift `L` from `apply I s p` to `s`
  have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      w ∈ sd.fAlive → GrantRel w sp sd sa → CoreBlockClean ls →
      (∀ a ∈ ls, actExhaustsOrExiles a w = false) → (∀ a ∈ ls, actUsesGrantOrBanner a w = false) →
      (sp = .spawn → ∀ a ∈ ls, actAttacksW a w = false) →
      FullExec I sa ls sm → ∃ sd_end, FullExec I sd ls sd_end ∧ GrantRel w sp sd_end sm := by
    intro sd sa sm ls hwa hR hcl hne hng hna_ls hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hwa hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hng a List.mem_cons_self) (fun hs => hna_ls hs a List.mem_cons_self) hen
      have hwa' : w ∈ (apply I sd a).fAlive :=
        ((fullExec_preserves_unit I w (.cons hen_d (.nil _))).1 hwa (fun z hz => by simp at hz; subst hz; exact hne z List.mem_cons_self)).1
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hwa' hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hne z (List.mem_cons_of_mem _ hz)) (fun z hz => hng z (List.mem_cons_of_mem _ hz))
        (fun hs z hz => hna_ls hs z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  -- Initialize `GrantRel`, run `hrun`, then replay `p` at `sd_end`!
  rcases hp with rfl | rfl | rfl
  · have hsp_eq : sp = .spawn := rfl
    have hinit : GrantRel w sp s (apply I s (.castSpawnGrant w)) := by
      have hc : (chargeSpell s .spawn 0) = { s with hand := (chargeSpell s .spawn 0).hand, mana := (chargeSpell s .spawn 0).mana, repeatActive := (chargeSpell s .spawn 0).repeatActive } := by
        unfold chargeSpell; split_ifs <;> rfl
      refine ⟨skipSpellPay_init s .spawn 0 hrep0 hen_p.2.2.1, ?_⟩
      simp only [apply, hsp_eq, ↓reduceIte]; rw [hc]; rfl
    have hphi0 : 0 ≤ (apply I s (.castSpawnGrant w)).mana + ((apply I s (.castSpawnGrant w)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hen_p.1 hinit hclean hno_ex hno_gr hsp_atk hex_L
    have hpr := (fullExec_preserves_unit I w hex_d).1 hen_p.1 hno_ex
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay (hsp_eq ▸ hR_end.1) hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castSpawnGrant w) := ⟨hpr.1, by unfold fIsMinion at *; rw [hpr.2.1]; exact hen_p.2.1, hpay⟩
    have heq_end : apply I sd_end (.castSpawnGrant w) = s_mid := by
      have hst := hR_end.2; simp only [hsp_eq, ↓reduceIte] at hst
      have hc : (chargeSpell sd_end .spawn 0) = { sd_end with hand := s_mid.hand, mana := s_mid.mana, repeatActive := s_mid.repeatActive } := by
        rw [← hh, ← hm, ← hr.trans hrep_mid.symm]; unfold chargeSpell; split_ifs <;> rfl
      simp only [apply]; rw [hc]; exact hst.symm
    refine ⟨fullExec_append hex_d (heq_end ▸ .cons hen_end (.nil _)), fun L1 L2 sm1 sd1 hEq h1 h2 => ?_⟩
    obtain ⟨sd1', hex1, hR1⟩ := hrun hen_p.1 hinit (fun a ha => hclean a (hEq ▸ List.mem_append_left _ ha))
      (fun a ha => hno_ex a (hEq ▸ List.mem_append_left _ ha)) (fun a ha => hno_gr a (hEq ▸ List.mem_append_left _ ha))
      (fun hs a ha => hsp_atk hs a (hEq ▸ List.mem_append_left _ ha)) h1
    rw [fullExec_det h2 hex1, hR1.2]
  · have hsp_eq : sp = .lesser_spawn := rfl
    have hinit : GrantRel w sp s (apply I s (.castLesserSpawn w)) := by
      have hc : (chargeSpell s .lesser_spawn 0) = { s with hand := (chargeSpell s .lesser_spawn 0).hand, mana := (chargeSpell s .lesser_spawn 0).mana, repeatActive := (chargeSpell s .lesser_spawn 0).repeatActive } := by
        unfold chargeSpell; split_ifs <;> rfl
      refine ⟨skipSpellPay_init s .lesser_spawn 0 hrep0 hen_p.2.2.2.2.1, ?_⟩
      simp only [apply, hsp_eq, ↓reduceIte]; rw [hc]; rfl
    have hphi0 : 0 ≤ (apply I s (.castLesserSpawn w)).mana + ((apply I s (.castLesserSpawn w)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hen_p.1 hinit hclean hno_ex hno_gr hsp_atk hex_L
    have hpr := fullExec_preserves_unit I w hex_d
    have hpr1 := hpr.1 hen_p.1 hno_ex
    have hpr2 := hpr.2.1 hen_p.1 (fun a ha => ⟨hno_ex a ha, hno_gr a ha⟩)
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay (hsp_eq ▸ hR_end.1) hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castLesserSpawn w) :=
      ⟨hpr1.1, by unfold fIsMinion at *; rw [hpr1.2.1]; exact hen_p.2.1, hpr1.2.2 hen_p.2.2.1, hpr2.symm ▸ hen_p.2.2.2.1, hpay⟩
    have heq_end : apply I sd_end (.castLesserSpawn w) = s_mid := by
      have hst := hR_end.2; simp only [hsp_eq, ↓reduceIte] at hst
      have hc : (chargeSpell sd_end .lesser_spawn 0) = { sd_end with hand := s_mid.hand, mana := s_mid.mana, repeatActive := s_mid.repeatActive } := by
        rw [← hh, ← hm, ← hr.trans hrep_mid.symm]; unfold chargeSpell; split_ifs <;> rfl
      simp only [apply]; rw [hc]; exact hst.symm
    refine ⟨fullExec_append hex_d (heq_end ▸ .cons hen_end (.nil _)), fun L1 L2 sm1 sd1 hEq h1 h2 => ?_⟩
    obtain ⟨sd1', hex1, hR1⟩ := hrun hen_p.1 hinit (fun a ha => hclean a (hEq ▸ List.mem_append_left _ ha))
      (fun a ha => hno_ex a (hEq ▸ List.mem_append_left _ ha)) (fun a ha => hno_gr a (hEq ▸ List.mem_append_left _ ha))
      (fun hs a ha => hsp_atk hs a (hEq ▸ List.mem_append_left _ ha)) h1
    rw [fullExec_det h2 hex1, hR1.2]
  · have hsp_eq : sp = .farspawn := rfl
    have hinit : GrantRel w sp s (apply I s (.castFarspawn w)) := by
      have hc : (chargeSpell s .farspawn 0) = { s with hand := (chargeSpell s .farspawn 0).hand, mana := (chargeSpell s .farspawn 0).mana, repeatActive := (chargeSpell s .farspawn 0).repeatActive } := by
        unfold chargeSpell; split_ifs <;> rfl
      refine ⟨skipSpellPay_init s .farspawn 0 hrep0 hen_p.2.2.2.1, ?_⟩
      simp only [apply, hsp_eq, ↓reduceIte]; rw [hc]; rfl
    have hphi0 : 0 ≤ (apply I s (.castFarspawn w)).mana + ((apply I s (.castFarspawn w)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hen_p.1 hinit hclean hno_ex hno_gr hsp_atk hex_L
    have hpr := fullExec_preserves_unit I w hex_d
    have hpr1 := hpr.1 hen_p.1 hno_ex
    have hpr2 := hpr.2.1 hen_p.1 (fun a ha => ⟨hno_ex a ha, hno_gr a ha⟩)
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay (hsp_eq ▸ hR_end.1) hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castFarspawn w) :=
      ⟨hpr1.1, hpr1.2.2 hen_p.2.1, hpr2.symm ▸ hen_p.2.2.1, hpay⟩
    have heq_end : apply I sd_end (.castFarspawn w) = s_mid := by
      have hst := hR_end.2; simp only [hsp_eq, ↓reduceIte] at hst
      have hc : (chargeSpell sd_end .farspawn 0) = { sd_end with hand := s_mid.hand, mana := s_mid.mana, repeatActive := s_mid.repeatActive } := by
        rw [← hh, ← hm, ← hr.trans hrep_mid.symm]; unfold chargeSpell; split_ifs <;> rfl
      simp only [apply]; rw [hc]; exact hst.symm
    refine ⟨fullExec_append hex_d (heq_end ▸ .cons hen_end (.nil _)), fun L1 L2 sm1 sd1 hEq h1 h2 => ?_⟩
    obtain ⟨sd1', hex1, hR1⟩ := hrun hen_p.1 hinit (fun a ha => hclean a (hEq ▸ List.mem_append_left _ ha))
      (fun a ha => hno_ex a (hEq ▸ List.mem_append_left _ ha)) (fun a ha => hno_gr a (hEq ▸ List.mem_append_left _ ha))
      (fun hs a ha => hsp_atk hs a (hEq ▸ List.mem_append_left _ ha)) h1
    rw [fullExec_det h2 hex1, hR1.2]

/-! ### 6. Unified `SpatialSkipRel` for Lemmas B & C (All 7 Stage-4 Spatial Actions) -/

structure SpatialSkipSpec (U S H T : Type) where
  optSp : Option SpellId
  optReinf : Option T
  T_hide : Finset (FUnit U S)
  optAnc : Option (FUnit U S)
  optVac : Option H
  optMovedW : Option (FUnit U S × ℕ)

def SpatialActClean {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    (spec : SpatialSkipSpec U S H T) (a : FullAct U E S H T) : Prop :=
  (∀ sp', a ≠ .discard sp') ∧ a ≠ .castManaWell ∧ (∀ u, a ≠ .castSticky u) ∧
  (∀ u ∈ spec.T_hide, actMentionsW a u = false) ∧
  (∀ anc, spec.optAnc = some anc →
    actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) ∧
  (∀ h_vac, spec.optVac = some h_vac → actTargetsHex a h_vac = false)

def SpatialSkipRel {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    (spec : SpatialSkipSpec U S H T) (sd sa : FullTurnSt U E S H T) : Prop :=
  -- 1. Spell / hand / mana / repeat
  (match spec.optSp with
   | none => sd.infMana = sa.infMana ∧ sd.repeatActive = sa.repeatActive ∧ sd.hand = sa.hand ∧ sd.mana = sa.mana
   | some sp => SkipSpellPay sp 0 sd sa) ∧
  -- 2. Reinf
  (match spec.optReinf with
   | none => sd.reinf = sa.reinf
   | some t => sd.reinf = sa.reinf + {t}) ∧
  -- 3. All enemy & global fields equal
  (sa.eFate = sd.eFate ∧ sa.ePos = sd.ePos ∧ sa.eDmg = sd.eDmg ∧ sa.eCrit = sd.eCrit ∧
   sa.eForceBack = sd.eForceBack ∧ sa.eAbsorb = sd.eAbsorb ∧ sa.eUndying = sd.eUndying ∧
   sa.eSoulCatcher = sd.eSoulCatcher ∧ sa.eTaunt = sd.eTaunt ∧ sa.eSticky = sd.eSticky ∧
   sa.eDur = sd.eDur ∧ sa.terrains = sd.terrains ∧ sa.blockades = sd.blockades ∧
   sa.oppManaDrains = sd.oppManaDrains ∧ sa.necroWin = sd.necroWin ∧ sa.souls = sd.souls) ∧
  -- 4. Non-hidden unit fields equal (except fSpawned/fLesserGrant/fFarGrant at optAnc)
  (∀ u, u ∉ spec.T_hide →
    (u ∈ sa.fAlive ↔ u ∈ sd.fAlive) ∧ sa.fPos u = sd.fPos u ∧ sa.fType u = sd.fType u ∧
    (u ∈ sa.fMoved ↔ u ∈ sd.fMoved) ∧ (u ∈ sa.fAttacked ↔ u ∈ sd.fAttacked) ∧
    (u ∈ sa.fExhausted ↔ u ∈ sd.fExhausted) ∧ sa.fLastTarget u = sd.fLastTarget u ∧
    sa.fDur u = sd.fDur u ∧ (u ∈ sa.fSpawnGrant ↔ u ∈ sd.fSpawnGrant) ∧
    sa.fFlurryRem u = sd.fFlurryRem u ∧ sa.fStarRem u = sd.fStarRem u) ∧
  (∀ u, u ∉ spec.T_hide → spec.optAnc ≠ some u →
    (u ∈ sa.fSpawned ↔ u ∈ sd.fSpawned) ∧ sa.fLesserGrant u = sd.fLesserGrant u ∧ sa.fFarGrant u = sd.fFarGrant u) ∧
  -- 5. Hidden occupancy covered by sa or optVac
  (∀ u ∈ spec.T_hide, u ∈ sd.fAlive →
    (∃ v ∈ spec.T_hide, v ∈ sa.fAlive ∧ sa.fPos v = sd.fPos u) ∨ spec.optVac = some (sd.fPos u)) ∧
  -- 6. Sticky-free
  ((∀ u, (sd.fDur u).sticky = false) ∧ (∀ u, (sa.fDur u).sticky = false)) ∧
  -- 7. Anchor alive & not in T_hide
  (∀ anc, spec.optAnc = some anc → anc ∉ spec.T_hide ∧ anc ∈ sd.fAlive) ∧
  -- 8. fMoveRem / lastMover invariant
  (match spec.optMovedW with
   | none =>
     (∀ u, u ∉ spec.T_hide → u ∈ sa.fAlive → sa.fMoveRem u ≤ sd.fMoveRem u) ∧
     sa.lastMover = sd.lastMover
   | some (w, remAfter) =>
     w ∈ spec.T_hide ∧ w ∈ sa.fAlive ∧ sd.lastMover ≠ some w ∧
     (∀ u, u ∉ spec.T_hide → u ∈ sa.fAlive → sa.fMoveRem u ≤ sd.fMoveRem u) ∧
     (∀ u, u ∉ spec.T_hide → u ∈ sa.fAlive → sd.lastMover = some u → sa.lastMover = some u ∨ sa.fMoveRem u = 0) ∧
     (sa.lastMover = some w → sa.fMoveRem w ≤ remAfter) ∧
     (sa.lastMover ≠ some w → sa.fMoveRem w = 0 ∧ sa.lastMover = sd.lastMover))

theorem spatialSkipRel_canPay {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T} {sp' : SpellId} {wc' : ℕ}
    (hR : SpatialSkipRel spec sd sa) (hp : canPaySpell sa sp' wc') :
    canPaySpell sd sp' wc' := by
  have h1 := hR.1
  cases hsp : spec.optSp with
  | none =>
    simp only [hsp] at h1
    unfold canPaySpell at hp ⊢
    rw [h1.1, h1.2.2.1, h1.2.2.2]; exact hp
  | some sp =>
    simp only [hsp] at h1
    exact skipSpellPay_canPay h1 hp

theorem spatialSkipRel_not_occ {U E S H T : Type} [Fintype E] [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H]
    {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T} {h' : H}
    (hR : SpatialSkipRel spec sd sa) (hvac : spec.optVac ≠ some h')
    (hno : ¬ isOccupied sa h') : ¬ isOccupied sd h' := by
  rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
  · by_cases huT : u ∈ spec.T_hide
    · rcases hR.2.2.2.2.2.1 u huT hua with ⟨v, _, hva, hvp⟩ | hEq
      · exact hno (Or.inl ⟨v, hva, hvp.trans hup⟩)
      · exact hvac (hEq.trans (congrArg some hup))
    · have hu := hR.2.2.2.1 u huT
      exact hno (Or.inl ⟨u, hu.1.mpr hua, hu.2.1.trans hup⟩)
  · exact hno (Or.inr ⟨e, hR.2.2.1.1.symm ▸ hef, hR.2.2.1.2.1.symm ▸ hep⟩)

theorem spatialSkipRel_fStats {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) {u : FUnit U S} (hu : u ∉ spec.T_hide) :
    fStats I sa u = fStats I sd u := by
  have h0 := hR.2.2.2.1 u hu
  unfold fStats; rw [h0.2.2.1, h0.2.2.2.2.2.2.2.1]; simp [h0.2.2.2.2.2.2.2.2.1]

theorem spatialSkipRel_eStats {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (e : E) :
    eStats I sa e = eStats I sd e := by
  unfold eStats
  rw [hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      enemyStickyAdj_false_of_no_sticky I hR.2.2.2.2.2.2.1.2,
      enemyStickyAdj_false_of_no_sticky I hR.2.2.2.2.2.2.1.1]

theorem spatialSkipRel_chargeSpell {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T} (sp' : SpellId) (wc' : ℕ)
    (hR : SpatialSkipRel spec sd sa) (hm : sp' ∈ sa.hand) :
    SpatialSkipRel spec (chargeSpell sd sp' wc') (chargeSpell sa sp' wc') := by
  have hce : ∀ (x : FullTurnSt U E S H T),
      (chargeSpell x sp' wc').infMana = x.infMana ∧ (chargeSpell x sp' wc').reinf = x.reinf ∧
      (chargeSpell x sp' wc').eFate = x.eFate ∧ (chargeSpell x sp' wc').ePos = x.ePos ∧
      (chargeSpell x sp' wc').eDmg = x.eDmg ∧ (chargeSpell x sp' wc').eCrit = x.eCrit ∧
      (chargeSpell x sp' wc').eForceBack = x.eForceBack ∧ (chargeSpell x sp' wc').eAbsorb = x.eAbsorb ∧
      (chargeSpell x sp' wc').eUndying = x.eUndying ∧ (chargeSpell x sp' wc').eSoulCatcher = x.eSoulCatcher ∧
      (chargeSpell x sp' wc').eTaunt = x.eTaunt ∧ (chargeSpell x sp' wc').eSticky = x.eSticky ∧
      (chargeSpell x sp' wc').eDur = x.eDur ∧ (chargeSpell x sp' wc').terrains = x.terrains ∧
      (chargeSpell x sp' wc').blockades = x.blockades ∧ (chargeSpell x sp' wc').oppManaDrains = x.oppManaDrains ∧
      (chargeSpell x sp' wc').necroWin = x.necroWin ∧ (chargeSpell x sp' wc').souls = x.souls ∧
      (chargeSpell x sp' wc').fAlive = x.fAlive ∧ (chargeSpell x sp' wc').fPos = x.fPos ∧
      (chargeSpell x sp' wc').fType = x.fType ∧ (chargeSpell x sp' wc').fMoved = x.fMoved ∧
      (chargeSpell x sp' wc').fAttacked = x.fAttacked ∧ (chargeSpell x sp' wc').fExhausted = x.fExhausted ∧
      (chargeSpell x sp' wc').fSpawned = x.fSpawned ∧ (chargeSpell x sp' wc').fLastTarget = x.fLastTarget ∧
      (chargeSpell x sp' wc').fDur = x.fDur ∧ (chargeSpell x sp' wc').fSpawnGrant = x.fSpawnGrant ∧
      (chargeSpell x sp' wc').fLesserGrant = x.fLesserGrant ∧ (chargeSpell x sp' wc').fFarGrant = x.fFarGrant ∧
      (chargeSpell x sp' wc').fMoveRem = x.fMoveRem ∧ (chargeSpell x sp' wc').fFlurryRem = x.fFlurryRem ∧
      (chargeSpell x sp' wc').fStarRem = x.fStarRem ∧ (chargeSpell x sp' wc').lastMover = x.lastMover := by
    intro x; unfold chargeSpell; split_ifs <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have h1 := hR.1
  have h1' : match spec.optSp with
      | none => (chargeSpell sd sp' wc').infMana = (chargeSpell sa sp' wc').infMana ∧
          (chargeSpell sd sp' wc').repeatActive = (chargeSpell sa sp' wc').repeatActive ∧
          (chargeSpell sd sp' wc').hand = (chargeSpell sa sp' wc').hand ∧
          (chargeSpell sd sp' wc').mana = (chargeSpell sa sp' wc').mana
      | some sp => SkipSpellPay sp 0 (chargeSpell sd sp' wc') (chargeSpell sa sp' wc') := by
    cases hsp : spec.optSp with
    | none =>
      simp only [hsp] at h1 ⊢
      obtain ⟨hi, hr, hh, hmn⟩ := h1
      unfold chargeSpell; rw [hi, hr, hh, hmn]; exact ⟨rfl, rfl, rfl, rfl⟩
    | some sp =>
      simp only [hsp] at h1 ⊢
      exact skipSpellPay_chargeSpell (wc' := wc') h1 hm
  have hd := hce sd; have ha := hce sa
  refine ⟨h1', by rw [hd.2.1, ha.2.1]; exact hR.2.1,
    ⟨by rw [ha.2.2.1, hd.2.2.1]; exact hR.2.2.1.1,
     by rw [ha.2.2.2.1, hd.2.2.2.1]; exact hR.2.2.1.2.1,
     by rw [ha.2.2.2.2.1, hd.2.2.2.2.1]; exact hR.2.2.1.2.2.1,
     by rw [ha.2.2.2.2.2.1, hd.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
     by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
    fun u hu => by
      rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      exact hR.2.2.2.1 u hu,
    fun u hu hna => by
      rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      exact hR.2.2.2.2.1 u hu hna,
    by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
           ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
       exact hR.2.2.2.2.2.1,
    by rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
       exact hR.2.2.2.2.2.2.1,
    by rw [hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR.2.2.2.2.2.2.2.1,
    ?_⟩
  have h8 := hR.2.2.2.2.2.2.2.2
  cases hm' : spec.optMovedW with
  | none =>
    simp only [hm'] at h8 ⊢
    rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    exact h8
  | some p =>
    simp only [hm'] at h8 ⊢
    rw [ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        ha.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hd.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    exact h8

theorem spatialSkipRel_noteAction {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (v : FUnit U S) :
    SpatialSkipRel spec (noteAction sd v) (noteAction sa v) := by
  have hna_d := noteAction_eq_struct sd v
  have hna_a := noteAction_eq_struct sa v
  have h1 := hR.1
  have h1' : match spec.optSp with
      | none => (noteAction sd v).infMana = (noteAction sa v).infMana ∧
          (noteAction sd v).repeatActive = (noteAction sa v).repeatActive ∧
          (noteAction sd v).hand = (noteAction sa v).hand ∧
          (noteAction sd v).mana = (noteAction sa v).mana
      | some sp => SkipSpellPay sp 0 (noteAction sd v) (noteAction sa v) := by
    cases hsp : spec.optSp with
    | none => simp only [hsp] at h1 ⊢; rw [hna_d, hna_a]; exact h1
    | some sp => simp only [hsp] at h1 ⊢; unfold SkipSpellPay at h1 ⊢; rw [hna_d, hna_a]; exact h1
  refine ⟨h1', by rw [hna_d, hna_a]; exact hR.2.1,
    by rw [hna_d, hna_a]; exact hR.2.2.1,
    fun u hu => by rw [hna_d, hna_a]; exact hR.2.2.2.1 u hu,
    fun u hu hna => by rw [hna_d, hna_a]; exact hR.2.2.2.2.1 u hu hna,
    by rw [hna_d, hna_a]; exact hR.2.2.2.2.2.1,
    by rw [hna_d, hna_a]; exact hR.2.2.2.2.2.2.1,
    by rw [hna_d]; exact hR.2.2.2.2.2.2.2.1, ?_⟩
  have h8 := hR.2.2.2.2.2.2.2.2
  cases hm' : spec.optMovedW with
  | none =>
    simp only [hm'] at h8 ⊢
    refine ⟨fun u hu hua => ?_, by rw [noteAction_lastMover_eq, noteAction_lastMover_eq, h8.2]⟩
    have hua' : u ∈ sa.fAlive := by simpa using hua
    unfold noteAction
    cases hlm : sd.lastMover with
    | none => rw [h8.2, hlm]; exact h8.1 u hu hua'
    | some prev =>
      rw [h8.2, hlm]; dsimp only
      by_cases hpT : prev ∈ spec.T_hide
      · have hne : u ≠ prev := fun hEq => hu (hEq ▸ hpT)
        split_ifs <;> simp [Function.update_of_ne hne, h8.1 u hu hua']
      · have hal : prev ∈ sa.fAlive ↔ prev ∈ sd.fAlive := (hR.2.2.2.1 prev hpT).1
        split_ifs with hc1 hc2 hc2
        · by_cases hEq : u = prev
          · subst hEq; simp
          · simp [Function.update_of_ne hEq, h8.1 u hu hua']
        · exact False.elim (hc2 ⟨hc1.1, hal.mp hc1.2⟩)
        · exact False.elim (hc1 ⟨hc2.1, hal.mpr hc2.2⟩)
        · exact h8.1 u hu hua'
  | some p =>
    rcases p with ⟨w, rem⟩
    simp only [hm'] at h8 ⊢
    obtain ⟨hwT, hwa, hlm_d, hle, hlm_u, hrem, hneq⟩ := h8
    refine ⟨hwT, by simpa using hwa, by rw [noteAction_lastMover_eq]; exact hlm_d, fun u hu hua => ?_, fun u hu hua hdlm => ?_, fun halm => ?_, fun hnalm => ?_⟩
    · have hua' : u ∈ sa.fAlive := by simpa using hua
      unfold noteAction
      cases hdl : sd.lastMover with
      | none => exact le_trans (noteAction_fMoveRem_le sa v u) (hle u hu hua')
      | some prev =>
        dsimp only; split_ifs with hc
        · by_cases hEq : u = prev
          · subst hEq; simp only [Function.update_self]
            rcases hlm_u u hu hua' hdl with hal | hz
            · have hal' : u ≠ v ∧ u ∈ sa.fAlive := ⟨hc.1, hua'⟩
              rw [hal]; dsimp only; simp [hal']
            · have h0 := noteAction_fMoveRem_le sa v u; rw [hz] at h0
              exact Nat.le_zero.mpr (Nat.eq_zero_of_le_zero h0)
          · simp only [Function.update_of_ne hEq]; exact le_trans (noteAction_fMoveRem_le sa v u) (hle u hu hua')
        · exact le_trans (noteAction_fMoveRem_le sa v u) (hle u hu hua')
    · rw [noteAction_lastMover_eq] at hdlm ⊢
      have hua' : u ∈ sa.fAlive := by simpa using hua
      rcases hlm_u u hu hua' hdlm with hal | hz
      · exact Or.inl hal
      · exact Or.inr (Nat.eq_zero_of_le_zero (hz ▸ noteAction_fMoveRem_le sa v u))
    · rw [noteAction_lastMover_eq] at halm
      exact le_trans (noteAction_fMoveRem_le sa v w) (hrem halm)
    · rw [noteAction_lastMover_eq] at hnalm ⊢
      rw [noteAction_lastMover_eq]
      exact ⟨Nat.eq_zero_of_le_zero ((hneq hnalm).1 ▸ noteAction_fMoveRem_le sa v w), (hneq hnalm).2⟩

theorem spatialSkipRel_killCore {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (e : E) :
    SpatialSkipRel spec (applyKillCore I sd e) (applyKillCore I sa e) := by
  unfold applyKillCore
  rw [hR.2.2.1.2.2.2.2.2.2.1]
  by_cases hu : e ∈ sd.eUndying
  · simp only [hu, ↓reduceIte]
    refine ⟨hR.1, hR.2.1, ⟨hR.2.2.1.1, hR.2.2.1.2.1, by rw [hR.2.2.1.2.2.1], hR.2.2.1.2.2.2.1,
      hR.2.2.1.2.2.2.2.1, by rw [hR.2.2.1.2.2.2.2.2.1], rfl,
      by rw [hR.2.2.1.2.2.2.2.2.2.2.1], by rw [hR.2.2.1.2.2.2.2.2.2.2.2.1],
      by rw [hR.2.2.1.2.2.2.2.2.2.2.2.2.1], hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
  · simp only [hu, ↓reduceIte]
    refine ⟨hR.1, hR.2.1, ⟨by rw [hR.2.2.1.1], hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
      hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, rfl, hR.2.2.1.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩

theorem spatialSkipRel_killEnemy {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (e : E) :
    SpatialSkipRel spec (applyKillEnemy I sd e) (applyKillEnemy I sa e) := by
  unfold applyKillEnemy; dsimp only
  rw [hR.2.2.1.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1]
  by_cases hn : I.eNecro e = true
  · simp only [hn, ↓reduceIte]
    exact ⟨hR.1, hR.2.1, ⟨by rw [hR.2.2.1.1], hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
      hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, rfl,
      hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, rfl,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, rfl, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
  · simp only [hn, Bool.false_eq_true, ↓reduceIte]
    by_cases hsc : e ∈ sd.eSoulCatcher
    · simp only [hsc, ↓reduceIte]
      by_cases hd : (sd.eDur e).impendingDoom = true
      · simp only [hd, ↓reduceIte]
        apply spatialSkipRel_killCore I
        exact ⟨hR.1, hR.2.1, ⟨hR.2.2.1.1, hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
          hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
          hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
      · simp only [hd, Bool.false_eq_true, ↓reduceIte]
        exact ⟨hR.1, hR.2.1, ⟨by rw [hR.2.2.1.1], hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
          hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
          hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
    · simp only [hsc, ↓reduceIte]; exact spatialSkipRel_killCore I hR e

theorem spatialSkipRel_directDmg {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (e : E) (d : ℕ) :
    SpatialSkipRel spec (applyDirectDmg I sd e d) (applyDirectDmg I sa e d) := by
  unfold applyDirectDmg; dsimp only
  rw [hR.2.2.1.2.2.1]
  have h1 : SpatialSkipRel spec
      { sd with eDmg := Function.update sd.eDmg e (sd.eDmg e + d) }
      { sa with eDmg := Function.update sd.eDmg e (sd.eDmg e + d) } :=
    ⟨hR.1, hR.2.1, ⟨hR.2.2.1.1, hR.2.2.1.2.1, rfl, hR.2.2.1.2.2.2.1, hR.2.2.1.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
  by_cases hl : I.eHp e ≤ sd.eDmg e + d
  · simp only [hl, ↓reduceIte]; exact spatialSkipRel_killEnemy I h1 e
  · simp only [hl, ↓reduceIte]; exact h1

theorem spatialSkipRel_unsummon {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (e : E) (p' : ℕ) :
    SpatialSkipRel spec (applyUnsummonEnemy I sd e p') (applyUnsummonEnemy I sa e p') := by
  unfold applyUnsummonEnemy; dsimp only
  by_cases hp0 : (I.typeStats (I.eType e)).persistent = true
  · simp only [hp0, ↓reduceIte]; exact spatialSkipRel_directDmg I hR e _
  · simp only [hp0, Bool.false_eq_true, ↓reduceIte]
    by_cases hn : I.eNecro e = true
    · simp only [hn, ↓reduceIte]
      exact ⟨hR.1, hR.2.1, ⟨hR.2.2.1.1, hR.2.2.1.2.1, by rw [hR.2.2.1.2.2.1], hR.2.2.1.2.2.2.1,
        hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.1,
        hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
        hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
        hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
    · simp only [hn, Bool.false_eq_true, ↓reduceIte]
      rw [hR.2.2.1.2.2.2.2.2.2.2.2.2.2.1]
      by_cases hd : (sd.eDur e).impendingDoom = true
      · simp only [hd, ↓reduceIte]
        apply spatialSkipRel_killEnemy I
        exact ⟨hR.1, hR.2.1, ⟨hR.2.2.1.1, hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
          hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
          hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩
      · simp only [hd, Bool.false_eq_true, ↓reduceIte]
        exact ⟨hR.1, hR.2.1, ⟨by rw [hR.2.2.1.1], hR.2.2.1.2.1, hR.2.2.1.2.2.1, hR.2.2.1.2.2.2.1,
          hR.2.2.1.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.1, rfl,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hR.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
          hR.2.2.2.1, hR.2.2.2.2.1, hR.2.2.2.2.2.1, hR.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.1, hR.2.2.2.2.2.2.2.2⟩

theorem spatialSkipRel_combatStrike {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {spec : SpatialSkipSpec U S H T} {sd sa : FullTurnSt U E S H T}
    (hR : SpatialSkipRel spec sd sa) (u : FUnit U S) (e : E) (d : ℕ) (isSt : Bool) :
    SpatialSkipRel spec (applyCombatStrike I sd u e d isSt) (applyCombatStrike I sa u e d isSt) := by
  have hn := spatialSkipRel_noteAction hR u
  have hcrit : (noteAction sa u).eCrit = (noteAction sd u).eCrit := hn.2.2.1.2.2.2.1
  have habs : (noteAction sa u).eAbsorb = (noteAction sd u).eAbsorb := hn.2.2.1.2.2.2.2.2.1
  have hbase : SpatialSkipRel spec
      { noteAction sd u with
        fAttacked := insert u (noteAction sd u).fAttacked
        fLastTarget := Function.update (noteAction sd u).fLastTarget u (some e)
        eCrit := if decide (0 < (noteAction sd u).eCrit e) then Function.update (noteAction sd u).eCrit e ((noteAction sd u).eCrit e - 1) else (noteAction sd u).eCrit }
      { noteAction sa u with
        fAttacked := insert u (noteAction sa u).fAttacked
        fLastTarget := Function.update (noteAction sa u).fLastTarget u (some e)
        eCrit := if decide (0 < (noteAction sa u).eCrit e) then Function.update (noteAction sa u).eCrit e ((noteAction sa u).eCrit e - 1) else (noteAction sa u).eCrit } := by
    refine ⟨hn.1, hn.2.1, ⟨hn.2.2.1.1, hn.2.2.1.2.1, hn.2.2.1.2.2.1, by rw [hcrit], hn.2.2.1.2.2.2.2.1,
      hn.2.2.1.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.1,
      hn.2.2.1.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      fun v hv => ?_, hn.2.2.2.2.1, hn.2.2.2.2.2.1, hn.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.2⟩
    have hv0 := hn.2.2.2.1 v hv
    refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, by simp only [Finset.mem_insert, hv0.2.2.2.2.1],
      hv0.2.2.2.2.2.1, ?_, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
    by_cases hEq : v = u
    · subst hEq; simp
    · simp only [Function.update_of_ne hEq, hv0.2.2.2.2.2.2.1]
  unfold applyCombatStrike; dsimp only
  have hAa : e ∈ (noteAction sa u).eAbsorb ↔ e ∈ (noteAction sd u).eAbsorb := by rw [habs]
  by_cases hA : e ∈ (noteAction sd u).eAbsorb
  · have hA' : e ∈ (noteAction sa u).eAbsorb := hAa.mpr hA
    simp only [hA, hA', ↓reduceIte]
    exact ⟨hbase.1, hbase.2.1, ⟨hbase.2.2.1.1, hbase.2.2.1.2.1, hbase.2.2.1.2.2.1, hbase.2.2.1.2.2.2.1,
      hbase.2.2.1.2.2.2.2.1, by simp only [habs], hbase.2.2.1.2.2.2.2.2.2.1, hbase.2.2.1.2.2.2.2.2.2.2.1,
      hbase.2.2.1.2.2.2.2.2.2.2.2.1, hbase.2.2.1.2.2.2.2.2.2.2.2.2.1, hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
      hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hbase.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
      hbase.2.2.2.1, hbase.2.2.2.2.1, hbase.2.2.2.2.2.1, hbase.2.2.2.2.2.2.1, hbase.2.2.2.2.2.2.2.1, hbase.2.2.2.2.2.2.2.2⟩
  · have hA' : e ∉ (noteAction sa u).eAbsorb := fun h => hA (hAa.mp h)
    simp only [hA, hA', ↓reduceIte]; cases isSt
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hdm_arg : (if decide (0 < (noteAction sa u).eCrit e) = true then 2 * d else d) =
                     (if decide (0 < (noteAction sd u).eCrit e) = true then 2 * d else d) := by rw [hcrit]
      rw [hdm_arg]
      exact spatialSkipRel_directDmg I hbase e (if decide (0 < (noteAction sd u).eCrit e) then 2 * d else d)
    · simp only [↓reduceIte]
      have hun_arg : (if decide (0 < (noteAction sa u).eCrit e) = true then 2 else 1) =
                     (if decide (0 < (noteAction sd u).eCrit e) = true then 2 else 1) := by rw [hcrit]
      rw [hun_arg]
      exact spatialSkipRel_unsummon I hbase e (if decide (0 < (noteAction sd u).eCrit e) then 2 else 1)

theorem fullExec_lift_spatialSkipRel {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (spec : SpatialSkipSpec U S H T)
    {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hR : SpatialSkipRel spec sd sa)
    (hcl : ∀ a ∈ ls, SpatialActClean spec a)
    (hex : FullExec I sa ls sm) :
    ∃ sd_end, FullExec I sd ls sd_end ∧ SpatialSkipRel spec sd_end sm := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      SpatialSkipRel spec xd xa → SpatialActClean spec a → enabled I xa a →
      enabled I xd a ∧ SpatialSkipRel spec (apply I xd a) (apply I xa a) := by
    intro xd xa a hr ⟨hnd, hnmw, hns, hnoT, hnoAnc, hnoVac⟩ hen
    have hnotT : ∀ u, u ∈ spec.T_hide → actMentionsW a u = false := hnoT
    have hvac_ne : ∀ h', actTargetsHex a h' = true → spec.optVac ≠ some h' := fun h' ht hEq => by
      have := hnoVac h' hEq; rw [ht] at this; cases this
    have hfIM : ∀ u, u ∉ spec.T_hide → fIsMinion I xa u = fIsMinion I xd u := fun u hu => by
      unfold fIsMinion; rw [(hr.2.2.2.1 u hu).2.2.1]
    have hstickyL : ∀ u, u ∉ spec.T_hide → (friendlyStickyLocked I xa u ↔ friendlyStickyLocked I xd u) := fun u hu => by
      unfold friendlyStickyLocked
      rw [hfIM u hu, hr.2.2.1.1, hr.2.2.1.2.1, hr.2.2.1.2.2.2.2.2.2.2.2.2.1, (hr.2.2.2.1 u hu).2.1]
    have htaunt : ∀ u e, u ∉ spec.T_hide → (tauntAllows I xa u e ↔ tauntAllows I xd u e) := fun u e hu => by
      unfold tauntAllows
      rw [hfIM u hu, hr.2.2.1.1, hr.2.2.1.2.1, hr.2.2.1.2.2.2.2.2.2.2.2.1, (hr.2.2.2.1 u hu).2.1]
    have hEh : enemyHexes xa = enemyHexes xd := by
      unfold enemyHexes livingEnemies; rw [hr.2.2.1.1, hr.2.2.1.2.1]
    have hEP : ∀ h', spec.optVac ≠ some h' → isEmptyPlain I xa h' → isEmptyPlain I xd h' := fun h' hv ⟨ho, hw, hg, ht⟩ =>
      ⟨spatialSkipRel_not_occ hr hv ho, hw, hg, hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ ht⟩
    have hBC : ∀ u, u ∉ spec.T_hide → spec.optAnc ≠ some u → fBannerCount I xa u = fBannerCount I xd u := fun u hu hna => by
      unfold fBannerCount
      rw [(hr.2.2.2.1 u hu).2.2.2.2.2.2.2.1, (hr.2.2.2.2.1 u hu hna).2.1, (hr.2.2.2.2.1 u hu hna).2.2]
    have hMR_le : ∀ u, u ∉ spec.T_hide → u ∈ xa.fAlive → xa.fMoveRem u ≤ xd.fMoveRem u := by
      intro u hu hua; have h8 := hr.2.2.2.2.2.2.2.2
      cases hm' : spec.optMovedW with
      | none => simp only [hm'] at h8; exact h8.1 u hu hua
      | some p => simp only [hm'] at h8; exact h8.2.2.2.1 u hu hua
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castSticky u => exact False.elim (hns u rfl)
    | move u h steps =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hna_u : spec.optAnc ≠ some u := fun hEq => by have := (hnoAnc u hEq).1; simp [actMovesW] at this
      have hu0 := hr.2.2.2.1 u huT
      have hu1 := hr.2.2.2.2.1 u huT hna_u
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hen' : enabled I xd (.move u h steps) :=
        ⟨hu0.1.mp hen.1, fun h1 => hen.2.1 (hu0.2.2.2.2.2.1.mpr h1), fun h1 => hen.2.2.1 (hu0.2.2.2.2.1.mpr h1),
         fun h1 => hen.2.2.2.1 (hu1.1.mpr h1), fun h1 => hen.2.2.2.2.1 ((hstickyL u huT).mpr h1),
         le_trans hen.2.2.2.2.2.1 (hMR_le u huT hen.1),
         by rw [← spatialSkipRel_fStats I hr huT, ← hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, ← hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1, ← hEh, ← hu0.2.1]; exact hen.2.2.2.2.2.2.1,
         spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.2.2.2⟩
      refine ⟨hen', ?_⟩
      have hn := spatialSkipRel_noteAction hr u
      refine ⟨hn.1, hn.2.1, hn.2.2.1, fun v hv => ?_, hn.2.2.2.2.1, ?_, hn.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.1, ?_⟩
      · have hv0 := hn.2.2.2.1 v hv
        refine ⟨hv0.1, ?_, hv0.2.2.1, by simp only [apply, Finset.mem_insert, hv0.2.2.2.1], hv0.2.2.2.2.1,
          hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.1]
      · intro v hvT hva
        have hne : v ≠ u := fun hEq => huT (hEq ▸ hvT)
        simp only [apply, Function.update_of_ne hne]
        rcases hn.2.2.2.2.2.1 v hvT hva with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne' : v' ≠ u := fun h => huT (h ▸ hv'T)
          left; exact ⟨v', hv'T, hv'a, by simp only [Function.update_of_ne hne', hv'p]⟩
        · right; exact hEq
      · have h8 := hn.2.2.2.2.2.2.2.2
        cases hm' : spec.optMovedW with
        | none =>
          simp only [hm'] at h8 ⊢
          refine ⟨fun v hv hva => ?_, rfl⟩
          simp only [apply]
          by_cases hEq : v = u
          · subst hEq; simp only [Function.update_self]; exact Nat.sub_le_sub_right (h8.1 v hv hva) steps
          · simp only [Function.update_of_ne hEq]; exact h8.1 v hv hva
        | some p =>
          rcases p with ⟨w, rem⟩
          simp only [hm'] at h8 ⊢
          obtain ⟨hwT, hwa, _, hle, _, _, hneq⟩ := h8
          have hwu : w ≠ u := fun hEq => huT (hEq ▸ hwT)
          have hwa' : w ∈ xa.fAlive := by simpa using hwa
          have hzr : (noteAction xa u).fMoveRem w = 0 := by
            by_cases hlm_a : xa.lastMover = some w
            · unfold noteAction; rw [hlm_a]; dsimp only
              have hc : w ≠ u ∧ w ∈ xa.fAlive := ⟨hwu, hwa'⟩
              simp [hc]
            · have h8orig := hr.2.2.2.2.2.2.2.2; simp only [hm'] at h8orig
              exact Nat.eq_zero_of_le_zero ((h8orig.2.2.2.2.2.2 hlm_a).1 ▸ noteAction_fMoveRem_le xa u w)
          refine ⟨hwT, hwa, by simp [apply, Ne.symm hwu], fun v hv hva => ?_, fun v _ _ hdlm => Or.inl hdlm,
                  fun halm => False.elim (hwu (Option.some.inj halm).symm),
                  fun _ => ⟨by simp [apply, Function.update_of_ne hwu, hzr], rfl⟩⟩
          simp only [apply]
          by_cases hEq : v = u
          · subst hEq; simp only [Function.update_self]; exact Nat.sub_le_sub_right (hle v hv hva) steps
          · simp only [Function.update_of_ne hEq]; exact hle v hv hva
    | moveCycle M dest =>
      have hMT : ∀ u ∈ M, u ∉ spec.T_hide := fun u huM hIn => by have := hnotT u hIn; simp [actMentionsW, huM] at this
      have hMAnc : ∀ u ∈ M, spec.optAnc ≠ some u := fun u huM hEq => by have := (hnoAnc u hEq).1; simp [actMovesW, huM] at this
      have hen' : enabled I xd (.moveCycle M dest) := by
        refine ⟨hen.1, hen.2.1, fun u huM => ?_, fun u huM => ?_, hen.2.2.2.2⟩
        · have huT := hMT u huM; have hu0 := hr.2.2.2.1 u huT; have hu1 := hr.2.2.2.2.1 u huT (hMAnc u huM)
          have h0 := hen.2.2.1 u huM
          refine ⟨hu0.1.mp h0.1, fun h1 => h0.2.1 (hu0.2.2.2.2.2.1.mpr h1), fun h1 => h0.2.2.1 (hu0.2.2.2.2.1.mpr h1),
                  fun h1 => h0.2.2.2.1 (hu1.1.mpr h1), fun h1 => h0.2.2.2.2.1 ((hstickyL u huT).mpr h1), ?_⟩
          rw [← spatialSkipRel_fStats I hr huT, ← hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, ← hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1, ← hEh, ← hu0.2.1]
          exact walkPath_mono_steps (hMR_le u huT h0.1) h0.2.2.2.2.2
        · obtain ⟨v, hvM, hd⟩ := hen.2.2.2.1 u huM
          exact ⟨v, hvM, hd.trans (hr.2.2.2.1 v (hMT v hvM)).2.1⟩
      refine ⟨hen', hr.1, hr.2.1, hr.2.2.1, fun v hv => ?_, hr.2.2.2.2.1, ?_, hr.2.2.2.2.2.2.1, hr.2.2.2.2.2.2.2.1, ?_⟩
      · have hv0 := hr.2.2.2.1 v hv
        refine ⟨hv0.1, by simp only [apply]; split_ifs <;> simp [hv0.2.1], hv0.2.2.1,
                by simp [apply, Finset.mem_union, hv0.2.2.2.1], hv0.2.2.2.2.1, hv0.2.2.2.2.2.1,
                hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
      · intro v hvT hva
        have hnvM : v ∉ M := fun hIn => hMT v hIn hvT
        simp only [apply, hnvM, ↓reduceIte]
        rcases hr.2.2.2.2.2.1 v hvT hva with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · left; exact ⟨v', hv'T, hv'a, by simp [show v' ∉ M from fun hIn => hMT v' hIn hv'T, hv'p]⟩
        · right; exact hEq
      · have h8 := hr.2.2.2.2.2.2.2.2
        cases hm' : spec.optMovedW with
        | none =>
          simp only [hm'] at h8 ⊢
          refine ⟨fun v hv hva => ?_, rfl⟩
          simp only [apply, h8.2]; split_ifs <;> simp [h8.1 v hv hva]
        | some p =>
          rcases p with ⟨w, rem⟩
          simp only [hm'] at h8 ⊢
          obtain ⟨hwT, hwa, _, hle, hlm_u, _, hneq⟩ := h8
          have hnwM : w ∉ M := fun hIn => hMT w hIn hwT
          refine ⟨hwT, hwa, by simp [apply], fun v hv hva => ?_, fun _ _ _ hdlm => by simp [apply] at hdlm,
                  fun halm => by simp [apply] at halm, fun _ => ⟨?_, rfl⟩⟩
          · simp only [apply]
            by_cases hvM : v ∈ M
            · simp [hvM]
            · simp only [hvM, ↓reduceIte]
              by_cases hdl : xd.lastMover = some v
              · simp only [hdl, ↓reduceIte]
                rcases hlm_u v hv hva hdl with hal | hz
                · simp [hal]
                · split_ifs <;> simp [hz]
              · simp only [hdl, ↓reduceIte]; split_ifs <;> simp [hle v hv hva]
          · simp only [apply, hnwM, ↓reduceIte]
            by_cases hal : xa.lastMover = some w
            · simp [hal]
            · simp [hal, (hneq hal).1]
    | attack u e fa =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT
      have hfs := spatialSkipRel_fStats I hr huT
      have hen' : enabled I xd (.attack u e fa) := by
        unfold enabled at hen ⊢; dsimp only at hen ⊢
        rw [hfs, hu0.1, hu0.2.2.2.2.2.1, hu0.2.2.2.2.2.2.2.2.2.2, hu0.2.2.2.2.2.2.2.2.2.1, hu0.2.2.2.2.1,
            hr.2.2.1.1, hr.2.2.1.2.2.2.2.1, hu0.2.2.2.1, hu0.2.1, hr.2.2.1.2.1, htaunt u e huT] at hen
        exact hen
      refine ⟨hen', ?_⟩
      simp only [apply, hfs]; split_ifs
      · apply spatialSkipRel_combatStrike I _ u e 1 true
        refine ⟨hr.1, hr.2.1, hr.2.2.1, fun v hv => ?_, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1, hr.2.2.2.2.2.2.2.1, hr.2.2.2.2.2.2.2.2⟩
        have hv0 := hr.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1,
                hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, ?_⟩
        by_cases hEq : v = u
        · subst hEq; simp only [Function.update_self, hv0.2.2.2.2.2.2.2.2.2.2]
        · simp only [Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.2.2.2]
      · apply spatialSkipRel_combatStrike I _ u e fa false
        refine ⟨hr.1, hr.2.1, hr.2.2.1, fun v hv => ?_, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1, hr.2.2.2.2.2.2.2.1, hr.2.2.2.2.2.2.2.2⟩
        have hv0 := hr.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1,
                hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, ?_, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [Function.update_self, hv0.2.2.2.2.2.2.2.2.2.1]
        · simp only [Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.2.2.1]
      · exact spatialSkipRel_combatStrike I hr u e _ false
    | exile u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hna_u : spec.optAnc ≠ some u := fun hEq => by have := (hnoAnc u hEq).2.1; simp [actExhaustsOrExiles] at this
      have hu0 := hr.2.2.2.1 u huT
      refine ⟨⟨hen.1, hu0.1.mp hen.2.1, hfIM u huT ▸ hen.2.2⟩, hr.1, hr.2.1, hr.2.2.1, fun v hv => ?_, hr.2.2.2.2.1, ?_, hr.2.2.2.2.2.2.1, ?_, ?_⟩
      · have hv0 := hr.2.2.2.1 v hv
        exact ⟨by simp [apply, Finset.mem_erase, hv0.1], hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1,
               hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
      · intro v hvT hva
        rcases hr.2.2.2.2.2.1 v hvT (Finset.mem_of_mem_erase hva) with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · left; exact ⟨v', hv'T, Finset.mem_erase.mpr ⟨fun h => huT (h ▸ hv'T), hv'a⟩, hv'p⟩
        · right; exact hEq
      · intro anc hEq; have ha0 := hr.2.2.2.2.2.2.2.1 anc hEq
        exact ⟨ha0.1, Finset.mem_erase.mpr ⟨fun h => hna_u (h ▸ hEq), ha0.2⟩⟩
      · have h8 := hr.2.2.2.2.2.2.2.2
        cases hm' : spec.optMovedW with
        | none => simp only [hm'] at h8 ⊢; exact ⟨fun v hv hva => h8.1 v hv (Finset.mem_of_mem_erase hva), h8.2⟩
        | some p =>
          rcases p with ⟨w, rem⟩; simp only [hm'] at h8 ⊢
          exact ⟨h8.1, Finset.mem_erase.mpr ⟨fun h => huT (h ▸ h8.1), h8.2.1⟩, h8.2.2.1,
                 fun v hv hva => h8.2.2.2.1 v hv (Finset.mem_of_mem_erase hva),
                 fun v hv hva => h8.2.2.2.2.1 v hv (Finset.mem_of_mem_erase hva), h8.2.2.2.2.2.1, h8.2.2.2.2.2.2⟩
    | spawnUnit slot t h anc =>
      have hsT : Sum.inr slot ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have haT : anc ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hna_anc : spec.optAnc ≠ some anc := fun hEq => by have := (hnoAnc anc hEq).2.2; simp [actUsesGrantOrBanner] at this
      have hna_slot : spec.optAnc ≠ some (Sum.inr slot) := fun hEq =>
        hen.1 ((hr.2.2.2.1 _ hsT).1.mpr (hr.2.2.2.2.2.2.2.1 _ hEq).2)
      have ha0 := hr.2.2.2.1 anc haT; have ha1 := hr.2.2.2.2.1 anc haT hna_anc
      have hfs_a := spatialSkipRel_fStats I hr haT
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have ht_mem : t ∈ xd.reinf := by
        have h2 := hr.2.1; cases hr' : spec.optReinf with
        | none => simp only [hr'] at h2; rw [h2]; exact hen.2.1
        | some t0 => simp only [hr'] at h2; rw [h2]; exact Multiset.mem_add.mpr (Or.inl hen.2.1)
      have hen' : enabled I xd (.spawnUnit slot t h anc) :=
        ⟨fun h1 => hen.1 ((hr.2.2.2.1 _ hsT).1.mpr h1), ht_mem, spatialSkipRel_not_occ hr hv_h hen.2.2.1,
         hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.1,
         ha0.1.mp hen.2.2.2.2.1, fun h1 => hen.2.2.2.2.2.1 (ha0.2.2.2.2.2.1.mpr h1),
         by rw [← hfs_a, ← ha0.2.1, ← ha1.2.1, ← ha1.2.2]; exact hen.2.2.2.2.2.2⟩
      refine ⟨hen', ?_⟩
      have hn := spatialSkipRel_noteAction hr anc
      have hfs_na := spatialSkipRel_fStats I hn haT
      have hna0 := hn.2.2.2.1 anc haT; have hna1 := hn.2.2.2.2.1 anc haT hna_anc
      have hreinf' : match spec.optReinf with
          | none => (apply I xd (.spawnUnit slot t h anc)).reinf = (apply I xa (.spawnUnit slot t h anc)).reinf
          | some t0 => (apply I xd (.spawnUnit slot t h anc)).reinf = (apply I xa (.spawnUnit slot t h anc)).reinf + {t0} := by
        have h2 := hn.2.1; cases hr' : spec.optReinf with
        | none => simp only [hr'] at h2 ⊢; simp only [apply, h2]
        | some t0 =>
          simp only [hr'] at h2 ⊢; simp only [apply, h2]
          have hmt : t ∈ (noteAction xa anc).reinf := by simpa using hen.2.1
          exact Multiset.erase_add_left_pos _ hmt
      refine ⟨hn.1, hreinf', hn.2.2.1, fun v hv => ?_, fun v hv hna_v => ?_, ?_, ?_, ?_, ?_⟩
      · have hv0 := hn.2.2.2.1 v hv
        by_cases hvs : v = Sum.inr slot
        · subst hvs; simp only [apply, Finset.mem_insert_self, Function.update_self, and_self, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1]
        · exact ⟨by simp only [apply, Finset.mem_insert, hv0.1], by simp only [apply, Function.update_of_ne hvs, hv0.2.1],
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.1], hv0.2.2.2.1, hv0.2.2.2.2.1,
                 by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.1], hv0.2.2.2.2.2.2.1,
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.1], hv0.2.2.2.2.2.2.2.2.1,
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.2.2.1], by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.2.2.2]⟩
      · have hv1 := hn.2.2.2.2.1 v hv hna_v
        simp only [apply, hfs_na, hna0.2.1, hna1.2.1]
        refine ⟨by simp only [Finset.mem_insert, hv1.1], ?_, ?_⟩
        · split_ifs
          · by_cases hva : v = anc
            · subst hva; simp only [Function.update_self]
            · simp only [Function.update_of_ne hva, hv1.2.1]
          · exact hv1.2.1
        · split_ifs
          · by_cases hva : v = anc
            · subst hva; simp only [Function.update_self, hna1.2.2]
            · simp only [Function.update_of_ne hva, hv1.2.2]
          · exact hv1.2.2
      · intro v hvT hva
        have hvs : v ≠ Sum.inr slot := fun hEq => hsT (hEq ▸ hvT)
        have hva' : v ∈ (noteAction xd anc).fAlive := (Finset.mem_insert.mp hva).resolve_left hvs
        simp only [apply, Function.update_of_ne hvs]
        rcases hn.2.2.2.2.2.1 v hvT hva' with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne' : v' ≠ Sum.inr slot := fun h => hsT (h ▸ hv'T)
          left; exact ⟨v', hv'T, Finset.mem_insert_of_mem hv'a, by simp only [Function.update_of_ne hne', hv'p]⟩
        · right; exact hEq
      · constructor <;> intro v
        · by_cases hvs : v = Sum.inr slot
          · subst hvs; simp [apply, FriendlyDurs.empty]
          · simp only [apply, Function.update_of_ne hvs]; exact hn.2.2.2.2.2.2.1.1 v
        · by_cases hvs : v = Sum.inr slot
          · subst hvs; simp [apply, FriendlyDurs.empty]
          · simp only [apply, Function.update_of_ne hvs]; exact hn.2.2.2.2.2.2.1.2 v
      · intro a0 hEq; have ha0' := hn.2.2.2.2.2.2.2.1 a0 hEq; exact ⟨ha0'.1, Finset.mem_insert_of_mem ha0'.2⟩
      · have h8 := hn.2.2.2.2.2.2.2.2
        cases hm' : spec.optMovedW with
        | none =>
          simp only [hm'] at h8 ⊢
          refine ⟨fun v hv hva => ?_, h8.2⟩
          simp only [apply]; by_cases hvs : v = Sum.inr slot
          · subst hvs; simp
          · simp only [Function.update_of_ne hvs]; exact h8.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs)
        | some p =>
          rcases p with ⟨w, rem⟩; simp only [hm'] at h8 ⊢
          have hws : w ≠ Sum.inr slot := fun hEq => hsT (hEq ▸ h8.1)
          refine ⟨h8.1, Finset.mem_insert_of_mem h8.2.1, h8.2.2.1, fun v hv hva => ?_, fun v hv hva hdlm => ?_,
                  fun halm => by simp only [apply, Function.update_of_ne hws]; exact h8.2.2.2.2.2.1 halm,
                  fun hnalm => by simp only [apply, Function.update_of_ne hws]; exact h8.2.2.2.2.2.2 hnalm⟩
          · simp only [apply]; by_cases hvs : v = Sum.inr slot
            · subst hvs; simp
            · simp only [Function.update_of_ne hvs]; exact h8.2.2.2.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs)
          · by_cases hvs : v = Sum.inr slot
            · subst hvs; right; simp [apply]
            · rcases h8.2.2.2.2.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs) hdlm with hal | hz
              · exact Or.inl hal
              · exact Or.inr (by simp [apply, Function.update_of_ne hvs, hz])
    | castRaiseZombie anc slot h =>
      have hsT : Sum.inr slot ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have haT : anc ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hna_anc : spec.optAnc ≠ some anc := fun hEq => by have := (hnoAnc anc hEq).2.2; simp [actUsesGrantOrBanner] at this
      have ha0 := hr.2.2.2.1 anc haT; have ha1 := hr.2.2.2.2.1 anc haT hna_anc
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hpay := spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2
      have hen' : enabled I xd (.castRaiseZombie anc slot h) :=
        ⟨fun h1 => hen.1 ((hr.2.2.2.1 _ hsT).1.mpr h1), ha0.1.mp hen.2.1, hfIM anc haT ▸ hen.2.2.1,
         fun h1 => hen.2.2.2.1 (ha0.2.2.2.2.2.1.mpr h1), by rw [← ha0.2.1, ← ha1.2.2]; exact hen.2.2.2.2.1,
         spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.2.1,
         hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.2.1, hpay⟩
      refine ⟨hen', ?_⟩
      have hn := spatialSkipRel_noteAction (spatialSkipRel_chargeSpell .raise_zombie 0 hr hen.2.2.2.2.2.2.2.1) anc
      have hna0 := hn.2.2.2.1 anc haT; have hna1 := hn.2.2.2.2.1 anc haT hna_anc
      refine ⟨hn.1, hn.2.1, hn.2.2.1, fun v hv => ?_, fun v hv hna_v => ?_, ?_, ?_, ?_, ?_⟩
      · have hv0 := hn.2.2.2.1 v hv
        by_cases hvs : v = Sum.inr slot
        · subst hvs; simp only [apply, Finset.mem_insert_self, Function.update_self, and_self, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1]
        · exact ⟨by simp only [apply, Finset.mem_insert, hv0.1], by simp only [apply, Function.update_of_ne hvs, hv0.2.1],
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.1], hv0.2.2.2.1, hv0.2.2.2.2.1,
                 by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.1], hv0.2.2.2.2.2.2.1,
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.1], hv0.2.2.2.2.2.2.2.2.1,
                 by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.2.2.1], by simp only [apply, Function.update_of_ne hvs, hv0.2.2.2.2.2.2.2.2.2.2]⟩
      · have hv1 := hn.2.2.2.2.1 v hv hna_v
        simp only [apply, hna0.2.1]
        refine ⟨by simp only [Finset.mem_insert, hv1.1], hv1.2.1, ?_⟩
        split_ifs
        · by_cases hva : v = anc
          · subst hva; simp only [Function.update_self, hna1.2.2]
          · simp only [Function.update_of_ne hva, hv1.2.2]
        · exact hv1.2.2
      · intro v hvT hva
        have hvs : v ≠ Sum.inr slot := fun hEq => hsT (hEq ▸ hvT)
        have hva' : v ∈ (noteAction (chargeSpell xd .raise_zombie 0) anc).fAlive := (Finset.mem_insert.mp hva).resolve_left hvs
        simp only [apply, Function.update_of_ne hvs]
        rcases hn.2.2.2.2.2.1 v hvT hva' with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne' : v' ≠ Sum.inr slot := fun h => hsT (h ▸ hv'T)
          left; exact ⟨v', hv'T, Finset.mem_insert_of_mem hv'a, by simp only [Function.update_of_ne hne', hv'p]⟩
        · right; exact hEq
      · constructor <;> intro v
        · by_cases hvs : v = Sum.inr slot
          · subst hvs; simp [apply, FriendlyDurs.empty]
          · simp only [apply, Function.update_of_ne hvs]; exact hn.2.2.2.2.2.2.1.1 v
        · by_cases hvs : v = Sum.inr slot
          · subst hvs; simp [apply, FriendlyDurs.empty]
          · simp only [apply, Function.update_of_ne hvs]; exact hn.2.2.2.2.2.2.1.2 v
      · intro a0 hEq; have ha0' := hn.2.2.2.2.2.2.2.1 a0 hEq; exact ⟨ha0'.1, Finset.mem_insert_of_mem ha0'.2⟩
      · have h8 := hn.2.2.2.2.2.2.2.2
        cases hm' : spec.optMovedW with
        | none =>
          simp only [hm'] at h8 ⊢
          refine ⟨fun v hv hva => ?_, h8.2⟩
          simp only [apply]; by_cases hvs : v = Sum.inr slot
          · subst hvs; simp
          · simp only [Function.update_of_ne hvs]; exact h8.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs)
        | some p =>
          rcases p with ⟨w, rem⟩; simp only [hm'] at h8 ⊢
          have hws : w ≠ Sum.inr slot := fun hEq => hsT (hEq ▸ h8.1)
          refine ⟨h8.1, Finset.mem_insert_of_mem h8.2.1, h8.2.2.1, fun v hv hva => ?_, fun v hv hva hdlm => ?_,
                  fun halm => by simp only [apply, Function.update_of_ne hws]; exact h8.2.2.2.2.2.1 halm,
                  fun hnalm => by simp only [apply, Function.update_of_ne hws]; exact h8.2.2.2.2.2.2 hnalm⟩
          · simp only [apply]; by_cases hvs : v = Sum.inr slot
            · subst hvs; simp
            · simp only [Function.update_of_ne hvs]; exact h8.2.2.2.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs)
          · by_cases hvs : v = Sum.inr slot
            · subst hvs; right; simp [apply]
            · rcases h8.2.2.2.2.1 v hv ((Finset.mem_insert.mp hva).resolve_left hvs) hdlm with hal | hz
              · exact Or.inl hal
              · exact Or.inr (by simp [apply, Function.update_of_ne hvs, hz])
    | castCleave u e =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hfs := spatialSkipRel_fStats I hr huT
      have hpay := spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2.2.2.2.2
      exact ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.2.2.2.1.mp hen.2.2.1, fun h1 => hen.2.2.2.1 (hu0.2.2.2.2.2.1.mpr h1),
              hu0.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1, hr.2.2.1.1 ▸ hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hr.2.2.1.2.2.2.2.1 ▸ hen.2.2.2.2.2.2.2.1, hfs ▸ hen.2.2.2.2.2.2.2.2.1,
              hfs ▸ hu0.2.1 ▸ hr.2.2.1.2.1 ▸ hen.2.2.2.2.2.2.2.2.2.1, (htaunt u e huT).mp hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
             spatialSkipRel_combatStrike I (spatialSkipRel_chargeSpell .cleave _ hr hen.2.2.2.2.2.2.2.2.2.2.2.1) u e 1 false⟩
    | castSunder u e =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hfs := spatialSkipRel_fStats I hr huT
      have hpay := spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2.2.2.2.2
      exact ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.2.2.2.1.mp hen.2.2.1, fun h1 => hen.2.2.2.1 (hu0.2.2.2.2.2.1.mpr h1),
              hu0.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1, hr.2.2.1.1 ▸ hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hr.2.2.1.2.2.2.2.1 ▸ hen.2.2.2.2.2.2.2.1, hfs ▸ hen.2.2.2.2.2.2.2.2.1,
              hfs ▸ hu0.2.1 ▸ hr.2.2.1.2.1 ▸ hen.2.2.2.2.2.2.2.2.2.1, (htaunt u e huT).mp hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
             spatialSkipRel_combatStrike I (spatialSkipRel_chargeSpell .sunder _ hr hen.2.2.2.2.2.2.2.2.2.2.2.1) u e 2 false⟩
    | castIntoTheVoid u e =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hfs := spatialSkipRel_fStats I hr huT
      have hpay := spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2.2.2.2.2
      exact ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.2.2.2.1.mp hen.2.2.1, fun h1 => hen.2.2.2.1 (hu0.2.2.2.2.2.1.mpr h1),
              hu0.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1, hr.2.2.1.1 ▸ hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hr.2.2.1.2.2.2.2.1 ▸ hen.2.2.2.2.2.2.2.1, hfs ▸ hen.2.2.2.2.2.2.2.2.1,
              hfs ▸ hu0.2.1 ▸ hr.2.2.1.2.1 ▸ hen.2.2.2.2.2.2.2.2.2.1, (htaunt u e huT).mp hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
             spatialSkipRel_combatStrike I (spatialSkipRel_chargeSpell .into_the_void _ hr hen.2.2.2.2.2.2.2.2.2.2.2.1) u e 1 true⟩
    | castUnholyMight u e =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT u hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hfs := spatialSkipRel_fStats I hr huT
      have hpay := spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2.2.2.2.2
      exact ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.2.2.2.1.mp hen.2.2.1, fun h1 => hen.2.2.2.1 (hu0.2.2.2.2.2.1.mpr h1),
              hu0.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1, hr.2.2.1.1 ▸ hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hr.2.2.1.2.2.2.2.1 ▸ hen.2.2.2.2.2.2.2.1, hfs ▸ hen.2.2.2.2.2.2.2.2.1,
              hu0.2.1 ▸ hr.2.2.1.2.1 ▸ hen.2.2.2.2.2.2.2.2.2.1, hfs ▸ hu0.2.1 ▸ hr.2.2.1.2.1 ▸ hen.2.2.2.2.2.2.2.2.2.2.1, hpay⟩,
             spatialSkipRel_combatStrike I (spatialSkipRel_chargeSpell .unholy_might _ hr hen.2.2.2.2.2.2.2.2.2.2.2.1) u e 1 true⟩
    | castFester e =>
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             spatialSkipRel_directDmg I (spatialSkipRel_chargeSpell .fester _ hr hen.2.2.2.1) e 1⟩
    | castDismember e =>
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             spatialSkipRel_directDmg I (spatialSkipRel_chargeSpell .dismember _ hr hen.2.2.2.1) e 3⟩
    | castUnsummon e =>
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             spatialSkipRel_unsummon I (spatialSkipRel_chargeSpell .unsummon _ hr hen.2.2.2.1) e 1⟩
    | castWildCardDmg e =>
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             spatialSkipRel_directDmg I (spatialSkipRel_chargeSpell .wild_card _ hr hen.2.2.2.1) e 1⟩
    | castWildCardUnsummon e =>
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             spatialSkipRel_unsummon I (spatialSkipRel_chargeSpell .wild_card _ hr hen.2.2.2.1) e 1⟩
    | castCriticalHit e =>
      have hc := spatialSkipRel_chargeSpell .critical_hit (I.typeStats (I.eType e)).ward hr hen.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, by simp [apply, hc.2.2.1.2.2.2.1],
               hc.2.2.1.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castStumble e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .stumble (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, hr.2.2.1.2.1 ▸ hen.2.2.2.1,
              spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.1,
              spatialSkipRel_eStats I hr e ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.1,
              spatialSkipRel_canPay hr hen.2.2.2.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, by simp [apply, hc.2.2.1.2.1], hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1,
               hc.2.2.1.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castDoubleStumble e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .double_stumble (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, hr.2.2.1.2.1 ▸ hen.2.2.2.1,
              spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.1,
              spatialSkipRel_eStats I hr e ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.1,
              spatialSkipRel_canPay hr hen.2.2.2.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, by simp [apply, hc.2.2.1.2.1], hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1,
               hc.2.2.1.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castForceBack e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .force_back (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, hr.2.2.1.2.1 ▸ hen.2.2.2.1,
              spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.1,
              spatialSkipRel_eStats I hr e ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.1,
              spatialSkipRel_canPay hr hen.2.2.2.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, by simp [apply, hc.2.2.1.2.1], hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1,
               by simp [apply, hc.2.2.1.2.2.2.2.1], hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castWildCardMove e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .wild_card (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, hr.2.2.1.2.1 ▸ hen.2.2.2.1,
              spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.1,
              spatialSkipRel_eStats I hr e ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.1,
              spatialSkipRel_canPay hr hen.2.2.2.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, by simp [apply, hc.2.2.1.2.1], hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1,
               hc.2.2.1.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castTrap e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .trap (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.1
      have hd := spatialSkipRel_directDmg I hc e 1
      refine ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1, fun hlt => ?_, spatialSkipRel_canPay hr hen.2.2.2.2⟩, ?_⟩
      · have h0 := hen.2.2.2.1 (hr.2.2.1.2.2.1.symm ▸ hlt)
        exact ⟨hr.2.2.1.2.1 ▸ h0.1, spatialSkipRel_not_occ hr hv_h h0.2.1,
               spatialSkipRel_eStats I hr e ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ h0.2.2⟩
      · simp only [apply, hc.2.2.1.2.2.1]; split_ifs
        · exact ⟨hd.1, hd.2.1, ⟨hd.2.2.1.1, by rw [hd.2.2.1.2.1], hd.2.2.1.2.2.1, hd.2.2.1.2.2.2.1,
            hd.2.2.1.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.2.1,
            hd.2.2.1.2.2.2.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
            hd.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
            hd.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hd.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
            hd.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
            hd.2.2.2.1, hd.2.2.2.2.1, hd.2.2.2.2.2.1, hd.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.2⟩
        · exact hd
    | castImpendingDoom e =>
      have hc := spatialSkipRel_chargeSpell .impending_doom (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.2.1 ▸ hen.2.2.1,
              by unfold eBannerCount at *; rw [← hr.2.2.1.2.2.2.2.2.2.2.2.2.2.1]; exact hen.2.2.2.1,
              spatialSkipRel_canPay hr hen.2.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1],
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castNormalize τ =>
      have hc := spatialSkipRel_chargeSpell .normalize 0 hr hen.1
      exact ⟨spatialSkipRel_canPay hr hen,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1], hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castTerrain τ anc h =>
      have haT : anc ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have ha0 := hr.2.2.2.1 anc haT; have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hn := spatialSkipRel_noteAction (spatialSkipRel_chargeSpell τ.spellId 0 hr hen.2.2.2.2.1) anc
      exact ⟨⟨ha0.1.mp hen.1, fun h1 => hen.2.1 (ha0.2.2.2.2.2.1.mpr h1), ha0.2.1 ▸ hen.2.2.1,
              hEP h hv_h hen.2.2.2.1, spatialSkipRel_canPay hr hen.2.2.2.2⟩,
             ⟨hn.1, hn.2.1, ⟨hn.2.2.1.1, hn.2.2.1.2.1, hn.2.2.1.2.2.1, hn.2.2.1.2.2.2.1, hn.2.2.1.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               by simp only [apply, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1], hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hn.2.2.2.1, hn.2.2.2.2.1, hn.2.2.2.2.2.1, hn.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.2⟩⟩
    | castTerraformFriendly τ anc h =>
      have haT : anc ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have ha0 := hr.2.2.2.1 anc haT; have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hn := spatialSkipRel_noteAction (spatialSkipRel_chargeSpell .terraform 0 hr hen.2.2.2.2.1) anc
      exact ⟨⟨ha0.1.mp hen.1, fun h1 => hen.2.1 (ha0.2.2.2.2.2.1.mpr h1), ha0.2.1 ▸ hen.2.2.1,
              hEP h hv_h hen.2.2.2.1, spatialSkipRel_canPay hr hen.2.2.2.2⟩,
             ⟨hn.1, hn.2.1, ⟨hn.2.2.1.1, hn.2.2.1.2.1, hn.2.2.1.2.2.1, hn.2.2.1.2.2.2.1, hn.2.2.1.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               by simp only [apply, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1], hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hn.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hn.2.2.2.1, hn.2.2.2.2.1, hn.2.2.2.2.2.1, hn.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.1, hn.2.2.2.2.2.2.2.2⟩⟩
    | castTerraformEnemy τ e h =>
      have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .terraform (I.typeStats (I.eType e)).ward hr hen.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hr.2.2.1.2.1 ▸ hen.2.1, hEP h hv_h hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
             ⟨hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1,
               by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1], hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
              hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩⟩
    | castReposition u h =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .reposition 0 hr hen.2.2.2.2.2.1
      refine ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.1 ▸ hen.2.2.1, spatialSkipRel_not_occ hr hv_h hen.2.2.2.1,
               spatialSkipRel_fStats I hr huT ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1,
               spatialSkipRel_canPay hr hen.2.2.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, ?_, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.1],
                hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.1]
      · intro v hvT hva
        have hne : v ≠ u := fun hEq => huT (hEq ▸ hvT)
        simp only [apply, Function.update_of_ne hne]
        rcases hc.2.2.2.2.2.1 v hvT hva with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne' : v' ≠ u := fun h => huT (h ▸ hv'T)
          left; exact ⟨v', hv'T, hv'a, by simp only [Function.update_of_ne hne', hv'p]⟩
        · right; exact hEq
    | castRetreat u h =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hu0 := hr.2.2.2.1 u huT; have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .retreat 0 hr hen.2.2.2.2.2.2.1
      refine ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, hu0.2.2.2.2.1.mp hen.2.2.1, hu0.2.1 ▸ hen.2.2.2.1,
               spatialSkipRel_not_occ hr hv_h hen.2.2.2.2.1,
               spatialSkipRel_fStats I hr huT ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.2.1,
               spatialSkipRel_canPay hr hen.2.2.2.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, ?_, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.1],
                hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.1]
      · intro v hvT hva
        have hne : v ≠ u := fun hEq => huT (hEq ▸ hvT)
        simp only [apply, Function.update_of_ne hne]
        rcases hc.2.2.2.2.2.1 v hvT hva with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne' : v' ≠ u := fun h => huT (h ▸ hv'T)
          left; exact ⟨v', hv'T, hv'a, by simp only [Function.update_of_ne hne', hv'p]⟩
        · right; exact hEq
    | castPortal u₁ u₂ =>
      have hu1T : u₁ ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hu2T : u₂ ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have h10 := hr.2.2.2.1 u₁ hu1T; have h20 := hr.2.2.2.1 u₂ hu2T
      have hc := spatialSkipRel_chargeSpell .portal 0 hr hen.2.2.2.2.2.2.2.1
      have h1c := hc.2.2.2.1 u₁ hu1T; have h2c := hc.2.2.2.1 u₂ hu2T
      refine ⟨⟨h10.1.mp hen.1, h20.1.mp hen.2.1, hen.2.2.1, hfIM u₁ hu1T ▸ hen.2.2.2.1, hfIM u₂ hu2T ▸ hen.2.2.2.2.1,
               spatialSkipRel_fStats I hr hu1T ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ h20.2.1 ▸ hen.2.2.2.2.2.1,
               spatialSkipRel_fStats I hr hu2T ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ h10.2.1 ▸ hen.2.2.2.2.2.2.1,
               spatialSkipRel_canPay hr hen.2.2.2.2.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, ?_, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.1],
                hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases h2 : v = u₂
        · subst h2; simp only [apply, Function.update_self, h1c.2.1]
        · by_cases h1 : v = u₁
          · subst h1; simp only [apply, Function.update_of_ne h2, Function.update_self, h2c.2.1]
          · simp only [apply, Function.update_of_ne h2, Function.update_of_ne h1, hv0.2.1]
      · intro v hvT hva
        have hne1 : v ≠ u₁ := fun hEq => hu1T (hEq ▸ hvT)
        have hne2 : v ≠ u₂ := fun hEq => hu2T (hEq ▸ hvT)
        simp only [apply, Function.update_of_ne hne2, Function.update_of_ne hne1]
        rcases hc.2.2.2.2.2.1 v hvT hva with ⟨v', hv'T, hv'a, hv'p⟩ | hEq
        · have hne1' : v' ≠ u₁ := fun h => hu1T (h ▸ hv'T)
          have hne2' : v' ≠ u₂ := fun h => hu2T (h ▸ hv'T)
          left; exact ⟨v', hv'T, hv'a, by simp only [Function.update_of_ne hne2', Function.update_of_ne hne1', hv'p]⟩
        · right; exact hEq
    | castSpawnGrant u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hc := spatialSkipRel_chargeSpell .spawn 0 hr hen.2.2.1
      exact ⟨⟨(hr.2.2.2.1 u huT).1.mp hen.1, hfIM u huT ▸ hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
             hc.1, hc.2.1, hc.2.2.1, fun v hv => by have hv0 := hc.2.2.2.1 v hv; exact ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.1, by simp only [apply, Finset.mem_insert, hv0.2.2.2.2.2.2.2.2.1], hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩,
             hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
    | castLesserSpawn u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hna_u : spec.optAnc ≠ some u := fun hEq => by have := (hnoAnc u hEq).2.2; simp [actUsesGrantOrBanner] at this
      have hu0 := hr.2.2.2.1 u huT; have hc := spatialSkipRel_chargeSpell .lesser_spawn 0 hr hen.2.2.2.2.1
      refine ⟨⟨hu0.1.mp hen.1, hfIM u huT ▸ hen.2.1, fun h1 => hen.2.2.1 (hu0.2.2.2.2.2.1.mpr h1),
               hBC u huT hna_u ▸ hen.2.2.2.1, spatialSkipRel_canPay hr hen.2.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, hc.2.2.2.1, fun v hv hna_v => ?_, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      have hv1 := hc.2.2.2.2.1 v hv hna_v
      refine ⟨hv1.1, ?_, hv1.2.2⟩
      by_cases hEq : v = u
      · subst hEq; simp only [apply, Function.update_self, hv1.2.1]
      · simp only [apply, Function.update_of_ne hEq, hv1.2.1]
    | castFarspawn u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hna_u : spec.optAnc ≠ some u := fun hEq => by have := (hnoAnc u hEq).2.2; simp [actUsesGrantOrBanner] at this
      have hu0 := hr.2.2.2.1 u huT; have hc := spatialSkipRel_chargeSpell .farspawn 0 hr hen.2.2.2.1
      refine ⟨⟨hu0.1.mp hen.1, fun h1 => hen.2.1 (hu0.2.2.2.2.2.1.mpr h1),
               hBC u huT hna_u ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, hc.2.2.2.1, fun v hv hna_v => ?_, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      have hv1 := hc.2.2.2.2.1 v hv hna_v
      refine ⟨hv1.1, hv1.2.1, ?_⟩
      by_cases hEq : v = u
      · subst hEq; simp only [apply, Function.update_self, hv1.2.2]
      · simp only [apply, Function.update_of_ne hEq, hv1.2.2]
    | castShield u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hc := spatialSkipRel_chargeSpell .shield 0 hr hen.2.2.1
      refine ⟨⟨(hr.2.2.2.1 u huT).1.mp hen.1, hfIM u huT ▸ hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, hc.2.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, ?_,
                hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self, hv0.2.2.2.2.2.2.2.1]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.1]
      · constructor <;> intro v <;> by_cases hEq : v = u
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.1 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.1 v]
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.2 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.2 v]
    | castProtection u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hc := spatialSkipRel_chargeSpell .protection 0 hr hen.2.2.1
      refine ⟨⟨(hr.2.2.2.1 u huT).1.mp hen.1, hfIM u huT ▸ hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, hc.2.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, ?_,
                hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self, hv0.2.2.2.2.2.2.2.1]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.1]
      · constructor <;> intro v <;> by_cases hEq : v = u
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.1 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.1 v]
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.2 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.2 v]
    | castPersistent u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hc := spatialSkipRel_chargeSpell .persistent 0 hr hen.2.2.1
      refine ⟨⟨(hr.2.2.2.1 u huT).1.mp hen.1, hfIM u huT ▸ hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, hc.2.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, ?_,
                hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self, hv0.2.2.2.2.2.2.2.1]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.1]
      · constructor <;> intro v <;> by_cases hEq : v = u
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.1 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.1 v]
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.2 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.2 v]
    | castTaunt u | castAbsorb u | castUndying u | castSoulCatcher u =>
      have huT : u ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have hna_u : spec.optAnc ≠ some u := fun hEq => by have := (hnoAnc u hEq).2.2; simp [actUsesGrantOrBanner] at this
      have hc := spatialSkipRel_chargeSpell _ 0 hr hen.2.2.2.1
      refine ⟨⟨(hr.2.2.2.1 u huT).1.mp hen.1, hfIM u huT ▸ hen.2.1, hBC u huT hna_u ▸ hen.2.2.1, spatialSkipRel_canPay hr hen.2.2.2⟩,
              hc.1, hc.2.1, hc.2.2.1, fun v hv => ?_, hc.2.2.2.2.1, hc.2.2.2.2.2.1, ?_, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
      · have hv0 := hc.2.2.2.1 v hv
        refine ⟨hv0.1, hv0.2.1, hv0.2.2.1, hv0.2.2.2.1, hv0.2.2.2.2.1, hv0.2.2.2.2.2.1, hv0.2.2.2.2.2.2.1, ?_,
                hv0.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.1, hv0.2.2.2.2.2.2.2.2.2.2⟩
        by_cases hEq : v = u
        · subst hEq; simp only [apply, Function.update_self, hv0.2.2.2.2.2.2.2.1]
        · simp only [apply, Function.update_of_ne hEq, hv0.2.2.2.2.2.2.2.1]
      · constructor <;> intro v <;> by_cases hEq : v = u
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.1 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.1 v]
        · subst hEq; simp [apply, hc.2.2.2.2.2.2.1.2 v]
        · simp [apply, Function.update_of_ne hEq, hc.2.2.2.2.2.2.1.2 v]
    | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e | castLumbering e | castShackle e =>
      have hc := spatialSkipRel_chargeSpell _ (I.typeStats (I.eType e)).ward hr hen.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, spatialSkipRel_canPay hr hen.2.2⟩,
             hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1],
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
             hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
    | castWingClip e =>
      have hc := spatialSkipRel_chargeSpell .wing_clip (I.typeStats (I.eType e)).ward hr hen.2.2.2.2.1
      exact ⟨⟨hr.2.2.1.1 ▸ hen.1, hen.2.1, hr.2.2.1.2.1 ▸ hen.2.2.1,
              hr.2.2.1.2.1 ▸ hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.1, spatialSkipRel_canPay hr hen.2.2.2.2⟩,
             hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1],
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
             hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
    | castDrain =>
      have hc := spatialSkipRel_chargeSpell .drain 0 hr hen.1
      exact ⟨spatialSkipRel_canPay hr hen,
             hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1, by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
             hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
    | castBlockade anc h =>
      have haT : anc ∉ spec.T_hide := fun hIn => by have := hnotT _ hIn; simp [actMentionsW] at this
      have ha0 := hr.2.2.2.1 anc haT; have hv_h : spec.optVac ≠ some h := hvac_ne h (by simp [actTargetsHex])
      have hc := spatialSkipRel_chargeSpell .blockade 0 hr hen.2.2.2.2.2.1
      exact ⟨⟨ha0.1.mp hen.1, fun h1 => hen.2.1 (ha0.2.2.2.2.2.1.mpr h1), ha0.2.1 ▸ hen.2.2.1,
              hEP h hv_h hen.2.2.2.1, hr.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hen.2.2.2.2.1, spatialSkipRel_canPay hr hen.2.2.2.2.2⟩,
             hc.1, hc.2.1, ⟨hc.2.2.1.1, hc.2.2.1.2.1, hc.2.2.1.2.2.1, hc.2.2.1.2.2.2.1, hc.2.2.1.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1,
               by simp [apply, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1], hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩,
             hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
    | castRepeat =>
      have hc := spatialSkipRel_chargeSpell .repeat 0 hr hen.1
      have h1' : match spec.optSp with
          | none => (apply I xd .castRepeat).infMana = (apply I xa .castRepeat).infMana ∧
              (apply I xd .castRepeat).repeatActive = (apply I xa .castRepeat).repeatActive ∧
              (apply I xd .castRepeat).hand = (apply I xa .castRepeat).hand ∧
              (apply I xd .castRepeat).mana = (apply I xa .castRepeat).mana
          | some sp => SkipSpellPay sp 0 (apply I xd .castRepeat) (apply I xa .castRepeat) := by
        have h1 := hc.1; cases hsp : spec.optSp with
        | none => simp only [hsp] at h1 ⊢; exact ⟨h1.1, rfl, h1.2.2.1, h1.2.2.2⟩
        | some sp => simp only [hsp] at h1 ⊢; exact ⟨h1.1, rfl, h1.2.2.1, h1.2.2.2⟩
      exact ⟨spatialSkipRel_canPay hr hen,
             h1', hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1, hc.2.2.2.2.2.1, hc.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.2⟩
  induction hex generalizing sd with
  | nil _ => exact ⟨sd, .nil sd, hR⟩
  | @cons xa _ a tl hen _ ih =>
    obtain ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self) hen
    obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
    exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩

/-! ### 7. Shared Helpers + All 6 Stage-4 Spatial Commutation Corollaries (Lemmas B & C) -/

theorem fullTurnSt_eq_except_moveRem {U E S H T : Type} {s₁ s₂ : FullTurnSt U E S H T}
    (hfA : s₂.fAlive = s₁.fAlive) (hfP : s₂.fPos = s₁.fPos) (hfT : s₂.fType = s₁.fType)
    (hfM : s₂.fMoved = s₁.fMoved) (hfAt : s₂.fAttacked = s₁.fAttacked) (hfEx : s₂.fExhausted = s₁.fExhausted)
    (hfSp : s₂.fSpawned = s₁.fSpawned) (hfLT : s₂.fLastTarget = s₁.fLastTarget) (hfD : s₂.fDur = s₁.fDur)
    (hfSG : s₂.fSpawnGrant = s₁.fSpawnGrant) (hfLG : s₂.fLesserGrant = s₁.fLesserGrant)
    (hfFG : s₂.fFarGrant = s₁.fFarGrant) (hfFR : s₂.fFlurryRem = s₁.fFlurryRem) (hfSR : s₂.fStarRem = s₁.fStarRem)
    (heF : s₂.eFate = s₁.eFate) (heP : s₂.ePos = s₁.ePos) (heDm : s₂.eDmg = s₁.eDmg) (heCr : s₂.eCrit = s₁.eCrit)
    (heFB : s₂.eForceBack = s₁.eForceBack) (heAb : s₂.eAbsorb = s₁.eAbsorb) (heUn : s₂.eUndying = s₁.eUndying)
    (heSC : s₂.eSoulCatcher = s₁.eSoulCatcher) (heTa : s₂.eTaunt = s₁.eTaunt) (heSt : s₂.eSticky = s₁.eSticky)
    (heD : s₂.eDur = s₁.eDur) (hTer : s₂.terrains = s₁.terrains) (hBlk : s₂.blockades = s₁.blockades)
    (hOMD : s₂.oppManaDrains = s₁.oppManaDrains) (hNW : s₂.necroWin = s₁.necroWin)
    (hHnd : s₂.hand = s₁.hand) (hRnf : s₂.reinf = s₁.reinf) (hMn : s₂.mana = s₁.mana)
    (hIM : s₂.infMana = s₁.infMana) (hRA : s₂.repeatActive = s₁.repeatActive) (hSo : s₂.souls = s₁.souls) :
    s₂ = { s₁ with fMoveRem := s₂.fMoveRem, lastMover := s₂.lastMover } := by
  cases s₁; cases s₂
  simp only at *
  subst hfA hfP hfT hfM hfAt hfEx hfSp hfLT hfD hfSG hfLG hfFG hfFR hfSR
        heF heP heDm heCr heFB heAb heUn heSC heTa heSt heD hTer hBlk hOMD hNW hHnd hRnf hMn hIM hRA hSo
  rfl

/-- Along any `FullExec` whose actions never mention `w`, ALL 14 non-`fMoveRem`/`lastMover` unit
fields of `w` are strictly invariant (whether or not `w ∈ sa.fAlive`), and `fMoveRem w = 0` stays `0`! -/
theorem fullExec_unmentioned_unit_eq {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hnoM : ∀ a ∈ ls, actMentionsW a w = false)
    (hex : FullExec I sa ls sb) :
    (w ∈ sb.fAlive ↔ w ∈ sa.fAlive) ∧ sb.fPos w = sa.fPos w ∧ sb.fType w = sa.fType w ∧
    (w ∈ sb.fMoved ↔ w ∈ sa.fMoved) ∧ (w ∈ sb.fAttacked ↔ w ∈ sa.fAttacked) ∧
    (w ∈ sb.fExhausted ↔ w ∈ sa.fExhausted) ∧ (w ∈ sb.fSpawned ↔ w ∈ sa.fSpawned) ∧
    sb.fLastTarget w = sa.fLastTarget w ∧ sb.fDur w = sa.fDur w ∧
    (w ∈ sb.fSpawnGrant ↔ w ∈ sa.fSpawnGrant) ∧ sb.fLesserGrant w = sa.fLesserGrant w ∧
    sb.fFarGrant w = sa.fFarGrant w ∧ sb.fFlurryRem w = sa.fFlurryRem w ∧
    sb.fStarRem w = sa.fStarRem w ∧ (sa.fMoveRem w = 0 → sb.fMoveRem w = 0) := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T}, actMentionsW a w = false →
      (w ∈ (apply I x a).fAlive ↔ w ∈ x.fAlive) ∧ (apply I x a).fPos w = x.fPos w ∧
      (apply I x a).fType w = x.fType w ∧ (w ∈ (apply I x a).fMoved ↔ w ∈ x.fMoved) ∧
      (w ∈ (apply I x a).fAttacked ↔ w ∈ x.fAttacked) ∧ (w ∈ (apply I x a).fExhausted ↔ w ∈ x.fExhausted) ∧
      (w ∈ (apply I x a).fSpawned ↔ w ∈ x.fSpawned) ∧ (apply I x a).fLastTarget w = x.fLastTarget w ∧
      (apply I x a).fDur w = x.fDur w ∧ (w ∈ (apply I x a).fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
      (apply I x a).fLesserGrant w = x.fLesserGrant w ∧ (apply I x a).fFarGrant w = x.fFarGrant w ∧
      (apply I x a).fFlurryRem w = x.fFlurryRem w ∧ (apply I x a).fStarRem w = x.fStarRem w ∧
      (x.fMoveRem w = 0 → (apply I x a).fMoveRem w = 0) := by
    intro x a hnm
    have hch : ∀ sp wc,
        (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fPos = x.fPos ∧
        (chargeSpell x sp wc).fType = x.fType ∧ (chargeSpell x sp wc).fMoved = x.fMoved ∧
        (chargeSpell x sp wc).fAttacked = x.fAttacked ∧ (chargeSpell x sp wc).fExhausted = x.fExhausted ∧
        (chargeSpell x sp wc).fSpawned = x.fSpawned ∧ (chargeSpell x sp wc).fLastTarget = x.fLastTarget ∧
        (chargeSpell x sp wc).fDur = x.fDur ∧ (chargeSpell x sp wc).fSpawnGrant = x.fSpawnGrant ∧
        (chargeSpell x sp wc).fLesserGrant = x.fLesserGrant ∧ (chargeSpell x sp wc).fFarGrant = x.fFarGrant ∧
        (chargeSpell x sp wc).fFlurryRem = x.fFlurryRem ∧ (chargeSpell x sp wc).fStarRem = x.fStarRem ∧
        (chargeSpell x sp wc).fMoveRem = x.fMoveRem := by
      intro sp wc; unfold chargeSpell; split_ifs <;>
        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillCore I s0 e).fAlive = s0.fAlive ∧ (applyKillCore I s0 e).fPos = s0.fPos ∧
        (applyKillCore I s0 e).fType = s0.fType ∧ (applyKillCore I s0 e).fMoved = s0.fMoved ∧
        (applyKillCore I s0 e).fAttacked = s0.fAttacked ∧ (applyKillCore I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillCore I s0 e).fSpawned = s0.fSpawned ∧ (applyKillCore I s0 e).fLastTarget = s0.fLastTarget ∧
        (applyKillCore I s0 e).fDur = s0.fDur ∧ (applyKillCore I s0 e).fSpawnGrant = s0.fSpawnGrant ∧
        (applyKillCore I s0 e).fLesserGrant = s0.fLesserGrant ∧ (applyKillCore I s0 e).fFarGrant = s0.fFarGrant ∧
        (applyKillCore I s0 e).fFlurryRem = s0.fFlurryRem ∧ (applyKillCore I s0 e).fStarRem = s0.fStarRem ∧
        (applyKillCore I s0 e).fMoveRem = s0.fMoveRem := by
      intro s0 e; unfold applyKillCore; split_ifs <;>
        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillEnemy I s0 e).fAlive = s0.fAlive ∧ (applyKillEnemy I s0 e).fPos = s0.fPos ∧
        (applyKillEnemy I s0 e).fType = s0.fType ∧ (applyKillEnemy I s0 e).fMoved = s0.fMoved ∧
        (applyKillEnemy I s0 e).fAttacked = s0.fAttacked ∧ (applyKillEnemy I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillEnemy I s0 e).fSpawned = s0.fSpawned ∧ (applyKillEnemy I s0 e).fLastTarget = s0.fLastTarget ∧
        (applyKillEnemy I s0 e).fDur = s0.fDur ∧ (applyKillEnemy I s0 e).fSpawnGrant = s0.fSpawnGrant ∧
        (applyKillEnemy I s0 e).fLesserGrant = s0.fLesserGrant ∧ (applyKillEnemy I s0 e).fFarGrant = s0.fFarGrant ∧
        (applyKillEnemy I s0 e).fFlurryRem = s0.fFlurryRem ∧ (applyKillEnemy I s0 e).fStarRem = s0.fStarRem ∧
        (applyKillEnemy I s0 e).fMoveRem = s0.fMoveRem := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;>
        first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d,
        (applyDirectDmg I s0 e d).fAlive = s0.fAlive ∧ (applyDirectDmg I s0 e d).fPos = s0.fPos ∧
        (applyDirectDmg I s0 e d).fType = s0.fType ∧ (applyDirectDmg I s0 e d).fMoved = s0.fMoved ∧
        (applyDirectDmg I s0 e d).fAttacked = s0.fAttacked ∧ (applyDirectDmg I s0 e d).fExhausted = s0.fExhausted ∧
        (applyDirectDmg I s0 e d).fSpawned = s0.fSpawned ∧ (applyDirectDmg I s0 e d).fLastTarget = s0.fLastTarget ∧
        (applyDirectDmg I s0 e d).fDur = s0.fDur ∧ (applyDirectDmg I s0 e d).fSpawnGrant = s0.fSpawnGrant ∧
        (applyDirectDmg I s0 e d).fLesserGrant = s0.fLesserGrant ∧ (applyDirectDmg I s0 e d).fFarGrant = s0.fFarGrant ∧
        (applyDirectDmg I s0 e d).fFlurryRem = s0.fFlurryRem ∧ (applyDirectDmg I s0 e d).fStarRem = s0.fStarRem ∧
        (applyDirectDmg I s0 e d).fMoveRem = s0.fMoveRem := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;>
        first | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p',
        (applyUnsummonEnemy I s0 e p').fAlive = s0.fAlive ∧ (applyUnsummonEnemy I s0 e p').fPos = s0.fPos ∧
        (applyUnsummonEnemy I s0 e p').fType = s0.fType ∧ (applyUnsummonEnemy I s0 e p').fMoved = s0.fMoved ∧
        (applyUnsummonEnemy I s0 e p').fAttacked = s0.fAttacked ∧ (applyUnsummonEnemy I s0 e p').fExhausted = s0.fExhausted ∧
        (applyUnsummonEnemy I s0 e p').fSpawned = s0.fSpawned ∧ (applyUnsummonEnemy I s0 e p').fLastTarget = s0.fLastTarget ∧
        (applyUnsummonEnemy I s0 e p').fDur = s0.fDur ∧ (applyUnsummonEnemy I s0 e p').fSpawnGrant = s0.fSpawnGrant ∧
        (applyUnsummonEnemy I s0 e p').fLesserGrant = s0.fLesserGrant ∧ (applyUnsummonEnemy I s0 e p').fFarGrant = s0.fFarGrant ∧
        (applyUnsummonEnemy I s0 e p').fFlurryRem = s0.fFlurryRem ∧ (applyUnsummonEnemy I s0 e p').fStarRem = s0.fStarRem ∧
        (applyUnsummonEnemy I s0 e p').fMoveRem = s0.fMoveRem := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;>
        first | exact hdm _ e _ | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, u ≠ w →
        let s' := applyCombatStrike I s0 u e d isSt
        (w ∈ s'.fAlive ↔ w ∈ s0.fAlive) ∧ s'.fPos w = s0.fPos w ∧ s'.fType w = s0.fType w ∧
        (w ∈ s'.fMoved ↔ w ∈ s0.fMoved) ∧ (w ∈ s'.fAttacked ↔ w ∈ s0.fAttacked) ∧
        (w ∈ s'.fExhausted ↔ w ∈ s0.fExhausted) ∧ (w ∈ s'.fSpawned ↔ w ∈ s0.fSpawned) ∧
        s'.fLastTarget w = s0.fLastTarget w ∧ s'.fDur w = s0.fDur w ∧
        (w ∈ s'.fSpawnGrant ↔ w ∈ s0.fSpawnGrant) ∧ s'.fLesserGrant w = s0.fLesserGrant w ∧
        s'.fFarGrant w = s0.fFarGrant w ∧ s'.fFlurryRem w = s0.fFlurryRem w ∧
        s'.fStarRem w = s0.fStarRem w ∧ (s0.fMoveRem w = 0 → s'.fMoveRem w = 0) := by
      intro s0 u e d isSt hne
      have hna := noteAction_eq_struct s0 u
      have hna0 : s0.fMoveRem w = 0 → (noteAction s0 u).fMoveRem w = 0 := fun hz =>
        Nat.eq_zero_of_le_zero (hz ▸ noteAction_fMoveRem_le s0 u w)
      unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; rw [hna]
        exact ⟨Iff.rfl, rfl, rfl, Iff.rfl, by simp [Ne.symm hne], Iff.rfl, Iff.rfl,
               by simp [Function.update_of_ne (Ne.symm hne)], rfl, Iff.rfl, rfl, rfl, rfl, rfl, hna0⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hdm s0' e (if decide (0 < sN.eCrit e) then 2 * d else d)
          refine ⟨by rw [h1.1]; simp [s0', sN], by rw [h1.2.1]; simp [s0', sN],
                  by rw [h1.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.1]; simp [s0', sN, Ne.symm hne], by rw [h1.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.1]; simp [s0', sN, Function.update_of_ne (Ne.symm hne)],
                  by rw [h1.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  fun hz => by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2]; exact hna0 hz⟩
        · simp only [↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T :=
            { sN with
              fAttacked := insert u sN.fAttacked
              fLastTarget := Function.update sN.fLastTarget u (some e)
              eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hun s0' e (if decide (0 < sN.eCrit e) then 2 else 1)
          refine ⟨by rw [h1.1]; simp [s0', sN], by rw [h1.2.1]; simp [s0', sN],
                  by rw [h1.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.1]; simp [s0', sN, Ne.symm hne], by rw [h1.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.1]; simp [s0', sN, Function.update_of_ne (Ne.symm hne)],
                  by rw [h1.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s0', sN],
                  fun hz => by rw [h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2]; exact hna0 hz⟩
    have hch_lift : ∀ sp wc,
        (w ∈ (chargeSpell x sp wc).fAlive ↔ w ∈ x.fAlive) ∧ (chargeSpell x sp wc).fPos w = x.fPos w ∧
        (chargeSpell x sp wc).fType w = x.fType w ∧ (w ∈ (chargeSpell x sp wc).fMoved ↔ w ∈ x.fMoved) ∧
        (w ∈ (chargeSpell x sp wc).fAttacked ↔ w ∈ x.fAttacked) ∧ (w ∈ (chargeSpell x sp wc).fExhausted ↔ w ∈ x.fExhausted) ∧
        (w ∈ (chargeSpell x sp wc).fSpawned ↔ w ∈ x.fSpawned) ∧ (chargeSpell x sp wc).fLastTarget w = x.fLastTarget w ∧
        (chargeSpell x sp wc).fDur w = x.fDur w ∧ (w ∈ (chargeSpell x sp wc).fSpawnGrant ↔ w ∈ x.fSpawnGrant) ∧
        (chargeSpell x sp wc).fLesserGrant w = x.fLesserGrant w ∧ (chargeSpell x sp wc).fFarGrant w = x.fFarGrant w ∧
        (chargeSpell x sp wc).fFlurryRem w = x.fFlurryRem w ∧ (chargeSpell x sp wc).fStarRem w = x.fStarRem w ∧
        (x.fMoveRem w = 0 → (chargeSpell x sp wc).fMoveRem w = 0) := fun sp wc => by
      have c := hch sp wc
      exact ⟨by rw [c.1], by rw [c.2.1], by rw [c.2.2.1], by rw [c.2.2.2.1], by rw [c.2.2.2.2.1],
             by rw [c.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.2.2.1],
             by rw [c.2.2.2.2.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.2.2.2.2.2.1],
             by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.1], by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.2.1], fun hz => by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hz]⟩
    cases a with
    | move u _ _ =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have hna := noteAction_eq_struct x u
      simp only [apply]; rw [hna]
      exact ⟨Iff.rfl, by simp [Function.update_of_ne (Ne.symm hne)], rfl, by simp [Ne.symm hne],
             Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl, rfl, rfl, rfl, rfl,
             fun hz => by simp [Function.update_of_ne (Ne.symm hne), Nat.eq_zero_of_le_zero (hz ▸ noteAction_fMoveRem_le x u w)]⟩
    | moveCycle M _ =>
      have hnw : w ∉ M := fun hIn => by simp [actMentionsW, hIn] at hnm
      exact ⟨Iff.rfl, by simp [apply, hnw], rfl, by simp [apply, hnw], Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl,
             rfl, rfl, rfl, rfl, fun hz => by simp [apply, hnw, hz]⟩
    | attack u e fa =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      simp only [apply]; split_ifs
      · have h1 := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true hne
        simpa [Function.update_of_ne (Ne.symm hne)] using h1
      · have h1 := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false hne
        simpa [Function.update_of_ne (Ne.symm hne)] using h1
      · exact hcs x u e _ false hne
    | exile u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      exact ⟨by simp [apply, Ne.symm hne], rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl, rfl, rfl, rfl, rfl, id⟩
    | spawnUnit slot _ _ anc =>
      have hne : anc ≠ w ∧ Sum.inr slot ≠ w := by simp [actMentionsW] at hnm; exact hnm
      have hna := noteAction_eq_struct x anc
      simp only [apply]; rw [hna]
      exact ⟨by simp [Ne.symm hne.2], by simp [Function.update_of_ne (Ne.symm hne.2)],
             by simp [Function.update_of_ne (Ne.symm hne.2)], Iff.rfl, Iff.rfl, by simp [Ne.symm hne.2],
             by simp [Ne.symm hne.1], rfl, by simp [Function.update_of_ne (Ne.symm hne.2)], Iff.rfl,
             by split_ifs <;> simp [Function.update_of_ne (Ne.symm hne.1)],
             by split_ifs <;> simp [Function.update_of_ne (Ne.symm hne.1)],
             by simp [Function.update_of_ne (Ne.symm hne.2)], by simp [Function.update_of_ne (Ne.symm hne.2)],
             fun hz => by simp [Function.update_of_ne (Ne.symm hne.2), Nat.eq_zero_of_le_zero (hz ▸ noteAction_fMoveRem_le x anc w)]⟩
    | castRaiseZombie anc slot _ =>
      have hne : anc ≠ w ∧ Sum.inr slot ≠ w := by simp [actMentionsW] at hnm; exact hnm
      have c := hch .raise_zombie 0
      have hna := noteAction_eq_struct (chargeSpell x .raise_zombie 0) anc
      simp only [apply]; rw [hna]
      exact ⟨by simp [c.1, Ne.symm hne.2], by simp [c.2.1, Function.update_of_ne (Ne.symm hne.2)],
             by simp [c.2.2.1, Function.update_of_ne (Ne.symm hne.2)], by simp [c.2.2.2.1], by simp [c.2.2.2.2.1],
             by simp [c.2.2.2.2.2.1, Ne.symm hne.2], by simp [c.2.2.2.2.2.2.1, Ne.symm hne.1],
             by simp [c.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.1, Function.update_of_ne (Ne.symm hne.2)],
             by simp [c.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.1],
             by split_ifs <;> simp [c.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne (Ne.symm hne.1)],
             by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne (Ne.symm hne.2)],
             by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne (Ne.symm hne.2)],
             fun hz => by simp [Function.update_of_ne (Ne.symm hne.2), Nat.eq_zero_of_le_zero ((by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hz] : (chargeSpell x .raise_zombie 0).fMoveRem w = 0) ▸ noteAction_fMoveRem_le (chargeSpell x .raise_zombie 0) anc w)]⟩
    | castCleave u e =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch .cleave (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .cleave (I.typeStats (I.eType e)).ward) u e 1 false hne
      simpa [apply, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2] using h1
    | castSunder u e =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch .sunder (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .sunder (I.typeStats (I.eType e)).ward) u e 2 false hne
      simpa [apply, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2] using h1
    | castIntoTheVoid u e =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch .into_the_void (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .into_the_void (I.typeStats (I.eType e)).ward) u e 1 true hne
      simpa [apply, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2] using h1
    | castUnholyMight u e =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch .unholy_might (I.typeStats (I.eType e)).ward
      have h1 := hcs (chargeSpell x .unholy_might (I.typeStats (I.eType e)).ward) u e 1 true hne
      simpa [apply, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2] using h1
    | castFester e =>
      have c := hch .fester (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .fester (I.typeStats (I.eType e)).ward) e 1
      simp [apply, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    | castDismember e =>
      have c := hch .dismember (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .dismember (I.typeStats (I.eType e)).ward) e 3
      simp [apply, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    | castWildCardDmg e =>
      have c := hch .wild_card (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      simp [apply, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    | castUnsummon e =>
      have c := hch .unsummon (I.typeStats (I.eType e)).ward; have h1 := hun (chargeSpell x .unsummon (I.typeStats (I.eType e)).ward) e 1
      simp [apply, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    | castWildCardUnsummon e =>
      have c := hch .wild_card (I.typeStats (I.eType e)).ward; have h1 := hun (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      simp [apply, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    | castTrap e _ =>
      have c := hch .trap (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .trap (I.typeStats (I.eType e)).ward) e 1
      simp only [apply]; split_ifs <;> (
        simp [h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2])
    | castTerrain τ anc _ =>
      have c := hch τ.spellId 0; have hna := noteAction_eq_struct (chargeSpell x τ.spellId 0) anc
      simp only [apply]; rw [hna]
      exact ⟨by simp [c.1], by simp [c.2.1], by simp [c.2.2.1], by simp [c.2.2.2.1], by simp [c.2.2.2.2.1],
             by simp [c.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.1],
             by simp [c.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             fun hz => Nat.eq_zero_of_le_zero ((by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hz] : (chargeSpell x τ.spellId 0).fMoveRem w = 0) ▸ noteAction_fMoveRem_le (chargeSpell x τ.spellId 0) anc w)⟩
    | castTerraformFriendly _ anc _ =>
      have c := hch .terraform 0; have hna := noteAction_eq_struct (chargeSpell x .terraform 0) anc
      simp only [apply]; rw [hna]
      exact ⟨by simp [c.1], by simp [c.2.1], by simp [c.2.2.1], by simp [c.2.2.2.1], by simp [c.2.2.2.2.1],
             by simp [c.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.1],
             by simp [c.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             fun hz => Nat.eq_zero_of_le_zero ((by rw [c.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hz] : (chargeSpell x .terraform 0).fMoveRem w = 0) ▸ noteAction_fMoveRem_le (chargeSpell x .terraform 0) anc w)⟩
    | castReposition u _ =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .reposition 0
      exact ⟨c.1, by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.1], c.2.2.1, c.2.2.2.1, c.2.2.2.2.1,
             by simp [apply, Ne.symm hne, c.2.2.2.2.2.1], c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castRetreat u _ =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .retreat 0
      exact ⟨c.1, by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.1], c.2.2.1, c.2.2.2.1, c.2.2.2.2.1,
             by simp [apply, Ne.symm hne, c.2.2.2.2.2.1], c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castPortal u₁ u₂ =>
      have hne : u₁ ≠ w ∧ u₂ ≠ w := by simp [actMentionsW] at hnm; exact hnm
      have c := hch_lift .portal 0
      exact ⟨c.1, by simp [apply, Function.update_of_ne (Ne.symm hne.2), Function.update_of_ne (Ne.symm hne.1), c.2.1],
             c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, by simp [apply, Ne.symm hne.1, Ne.symm hne.2, c.2.2.2.2.2.1],
             c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castSpawnGrant u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .spawn 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, by simp [apply, Ne.symm hne, c.2.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castLesserSpawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .lesser_spawn 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.2.2.1],
             c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castFarspawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .farspawn 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.2.2.2.1],
             c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castShield u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .shield 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castProtection u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .protection 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castPersistent u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .persistent 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castTaunt u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .taunt 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castSticky u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .sticky 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castAbsorb u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .absorb 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castUndying u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .undying 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | castSoulCatcher u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnm
      have c := hch_lift .soul_catcher 0
      exact ⟨c.1, c.2.1, c.2.2.1, c.2.2.2.1, c.2.2.2.2.1, c.2.2.2.2.2.1, c.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.1,
             by simp [apply, Function.update_of_ne (Ne.symm hne), c.2.2.2.2.2.2.2.2.1], c.2.2.2.2.2.2.2.2.2.1,
             c.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.1, c.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
    | discard _ => exact ⟨Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl, rfl, rfl, rfl, rfl, id⟩
    | castCriticalHit _ | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _
    | castImpendingDoom _ | castNormalize _ | castTerraformEnemy _ _ _ | castWeaken _ | castNerf _
    | castRayOfEnfeeblement _ | castFreezeRay _ | castLumbering _ | castShackle _ | castWingClip _
    | castDrain | castBlockade _ _ | castManaWell | castRepeat =>
      simp only [apply]; exact hch_lift _ _
  induction hex with
  | nil _ => exact ⟨Iff.rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl, rfl, rfl, rfl, rfl, id⟩
  | @cons x _ a tl _ _ ih =>
    have h1 := hstep (x := x) (hnoM a List.mem_cons_self)
    have h2 := ih (fun z hz => hnoM z (List.mem_cons_of_mem _ hz))
    exact ⟨h2.1.trans h1.1, h2.2.1.trans h1.2.1, h2.2.2.1.trans h1.2.2.1, h2.2.2.2.1.trans h1.2.2.2.1,
           h2.2.2.2.2.1.trans h1.2.2.2.2.1, h2.2.2.2.2.2.1.trans h1.2.2.2.2.2.1, h2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.1,
           h2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.1, h2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.1,
           h2.2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.2.1, h2.2.2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.2.2.1,
           h2.2.2.2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.2.2.2.1, h2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.2.2.2.2.1,
           h2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.2.2.2.2.2.2.2.1, fun hz => h2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (h1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 hz)⟩

/-- Along any `FullExec` where anchor `anc` is alive and never moved, exhausted/exiled, or used for
spawns/grants/banners, `anc` keeps its exact alive/unexhausted/position/type/spawn-grant state! -/
theorem fullExec_preserves_anchor {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (anc : FUnit U S)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hwa : anc ∈ sa.fAlive)
    (hclean : ∀ a ∈ ls, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false)
    (hex : FullExec I sa ls sb) :
    anc ∈ sb.fAlive ∧ (anc ∉ sa.fExhausted → anc ∉ sb.fExhausted) ∧
    sb.fPos anc = sa.fPos anc ∧ sb.fType anc = sa.fType anc ∧
    (anc ∈ sb.fSpawned ↔ anc ∈ sa.fSpawned) ∧ (anc ∈ sb.fSpawnGrant ↔ anc ∈ sa.fSpawnGrant) ∧
    sb.fLesserGrant anc = sa.fLesserGrant anc ∧ sb.fFarGrant anc = sa.fFarGrant anc := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T}, enabled I x a → anc ∈ x.fAlive →
      actMovesW a anc = false → actExhaustsOrExiles a anc = false → actUsesGrantOrBanner a anc = false →
      anc ∈ (apply I x a).fAlive ∧ (anc ∉ x.fExhausted → anc ∉ (apply I x a).fExhausted) ∧
      (apply I x a).fPos anc = x.fPos anc ∧ (apply I x a).fType anc = x.fType anc ∧
      (anc ∈ (apply I x a).fSpawned ↔ anc ∈ x.fSpawned) ∧ (anc ∈ (apply I x a).fSpawnGrant ↔ anc ∈ x.fSpawnGrant) ∧
      (apply I x a).fLesserGrant anc = x.fLesserGrant anc ∧ (apply I x a).fFarGrant anc = x.fFarGrant anc := by
    intro x a hen hxa hnm hne hng
    have hch : ∀ sp wc,
        (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fExhausted = x.fExhausted ∧
        (chargeSpell x sp wc).fPos = x.fPos ∧ (chargeSpell x sp wc).fType = x.fType ∧
        (chargeSpell x sp wc).fSpawned = x.fSpawned ∧ (chargeSpell x sp wc).fSpawnGrant = x.fSpawnGrant ∧
        (chargeSpell x sp wc).fLesserGrant = x.fLesserGrant ∧ (chargeSpell x sp wc).fFarGrant = x.fFarGrant := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillCore I s0 e).fAlive = s0.fAlive ∧ (applyKillCore I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillCore I s0 e).fPos = s0.fPos ∧ (applyKillCore I s0 e).fType = s0.fType ∧
        (applyKillCore I s0 e).fSpawned = s0.fSpawned ∧ (applyKillCore I s0 e).fSpawnGrant = s0.fSpawnGrant ∧
        (applyKillCore I s0 e).fLesserGrant = s0.fLesserGrant ∧ (applyKillCore I s0 e).fFarGrant = s0.fFarGrant := by
      intro s0 e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e,
        (applyKillEnemy I s0 e).fAlive = s0.fAlive ∧ (applyKillEnemy I s0 e).fExhausted = s0.fExhausted ∧
        (applyKillEnemy I s0 e).fPos = s0.fPos ∧ (applyKillEnemy I s0 e).fType = s0.fType ∧
        (applyKillEnemy I s0 e).fSpawned = s0.fSpawned ∧ (applyKillEnemy I s0 e).fSpawnGrant = s0.fSpawnGrant ∧
        (applyKillEnemy I s0 e).fLesserGrant = s0.fLesserGrant ∧ (applyKillEnemy I s0 e).fFarGrant = s0.fFarGrant := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;>
        first | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d,
        (applyDirectDmg I s0 e d).fAlive = s0.fAlive ∧ (applyDirectDmg I s0 e d).fExhausted = s0.fExhausted ∧
        (applyDirectDmg I s0 e d).fPos = s0.fPos ∧ (applyDirectDmg I s0 e d).fType = s0.fType ∧
        (applyDirectDmg I s0 e d).fSpawned = s0.fSpawned ∧ (applyDirectDmg I s0 e d).fSpawnGrant = s0.fSpawnGrant ∧
        (applyDirectDmg I s0 e d).fLesserGrant = s0.fLesserGrant ∧ (applyDirectDmg I s0 e d).fFarGrant = s0.fFarGrant := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;>
        first | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p',
        (applyUnsummonEnemy I s0 e p').fAlive = s0.fAlive ∧ (applyUnsummonEnemy I s0 e p').fExhausted = s0.fExhausted ∧
        (applyUnsummonEnemy I s0 e p').fPos = s0.fPos ∧ (applyUnsummonEnemy I s0 e p').fType = s0.fType ∧
        (applyUnsummonEnemy I s0 e p').fSpawned = s0.fSpawned ∧ (applyUnsummonEnemy I s0 e p').fSpawnGrant = s0.fSpawnGrant ∧
        (applyUnsummonEnemy I s0 e p').fLesserGrant = s0.fLesserGrant ∧ (applyUnsummonEnemy I s0 e p').fFarGrant = s0.fFarGrant := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;>
        first | exact hdm _ e _ | exact hke _ e | exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt,
        (applyCombatStrike I s0 u e d isSt).fAlive = s0.fAlive ∧ (applyCombatStrike I s0 u e d isSt).fExhausted = s0.fExhausted ∧
        (applyCombatStrike I s0 u e d isSt).fPos = s0.fPos ∧ (applyCombatStrike I s0 u e d isSt).fType = s0.fType ∧
        (applyCombatStrike I s0 u e d isSt).fSpawned = s0.fSpawned ∧ (applyCombatStrike I s0 u e d isSt).fSpawnGrant = s0.fSpawnGrant ∧
        (applyCombatStrike I s0 u e d isSt).fLesserGrant = s0.fLesserGrant ∧ (applyCombatStrike I s0 u e d isSt).fFarGrant = s0.fFarGrant := by
      intro s0 u e d isSt; have hna := noteAction_eq_struct s0 u
      unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; rw [hna]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T := { sN with fAttacked := insert u sN.fAttacked, fLastTarget := Function.update sN.fLastTarget u (some e), eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hdm s0' e (if decide (0 < sN.eCrit e) then 2 * d else d)
          exact ⟨by rw [h1.1]; simp [s0', sN], by rw [h1.2.1]; simp [s0', sN], by rw [h1.2.2.1]; simp [s0', sN],
                 by rw [h1.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.1]; simp [s0', sN],
                 by rw [h1.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2]; simp [s0', sN]⟩
        · simp only [↓reduceIte]
          let sN := noteAction s0 u
          let s0' : FullTurnSt U E S H T := { sN with fAttacked := insert u sN.fAttacked, fLastTarget := Function.update sN.fLastTarget u (some e), eCrit := if decide (0 < sN.eCrit e) then Function.update sN.eCrit e (sN.eCrit e - 1) else sN.eCrit }
          have h1 := hun s0' e (if decide (0 < sN.eCrit e) then 2 else 1)
          exact ⟨by rw [h1.1]; simp [s0', sN], by rw [h1.2.1]; simp [s0', sN], by rw [h1.2.2.1]; simp [s0', sN],
                 by rw [h1.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.1]; simp [s0', sN],
                 by rw [h1.2.2.2.2.2.2.1]; simp [s0', sN], by rw [h1.2.2.2.2.2.2.2]; simp [s0', sN]⟩
    cases a with
    | move u _ _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actMovesW] at hnm
      have hna := noteAction_eq_struct x u; simp only [apply]; rw [hna]
      exact ⟨hxa, id, by simp [Function.update_of_ne (Ne.symm hne')], rfl, Iff.rfl, Iff.rfl, rfl, rfl⟩
    | moveCycle M _ =>
      have hnw : anc ∉ M := fun hIn => by simp [actMovesW, hIn] at hnm
      exact ⟨hxa, id, by simp [apply, hnw], rfl, Iff.rfl, Iff.rfl, rfl, rfl⟩
    | attack u e fa =>
      simp only [apply]; split_ifs
      · have h1 := hcs { x with fStarRem := Function.update x.fStarRem u (x.fStarRem u - 1) } u e 1 true
        exact ⟨h1.1.symm ▸ hxa, fun h => h1.2.1.symm ▸ h, congrFun h1.2.2.1 anc, congrFun h1.2.2.2.1 anc, by rw [h1.2.2.2.2.1], by rw [h1.2.2.2.2.2.1], congrFun h1.2.2.2.2.2.2.1 anc, congrFun h1.2.2.2.2.2.2.2 anc⟩
      · have h1 := hcs { x with fFlurryRem := Function.update x.fFlurryRem u (x.fFlurryRem u - fa) } u e fa false
        exact ⟨h1.1.symm ▸ hxa, fun h => h1.2.1.symm ▸ h, congrFun h1.2.2.1 anc, congrFun h1.2.2.2.1 anc, by rw [h1.2.2.2.2.1], by rw [h1.2.2.2.2.2.1], congrFun h1.2.2.2.2.2.2.1 anc, congrFun h1.2.2.2.2.2.2.2 anc⟩
      · have h1 := hcs x u e (fStats I x u).attack false
        exact ⟨h1.1.symm ▸ hxa, fun h => h1.2.1.symm ▸ h, congrFun h1.2.2.1 anc, congrFun h1.2.2.2.1 anc, by rw [h1.2.2.2.2.1], by rw [h1.2.2.2.2.2.1], congrFun h1.2.2.2.2.2.2.1 anc, congrFun h1.2.2.2.2.2.2.2 anc⟩
    | exile u =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      exact ⟨Finset.mem_erase.mpr ⟨Ne.symm hne', hxa⟩, id, rfl, rfl, Iff.rfl, Iff.rfl, rfl, rfl⟩
    | spawnUnit slot _ _ anc' =>
      have hna_ne : anc' ≠ anc := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hns : Sum.inr slot ≠ anc := fun hEq => hen.1 (hEq ▸ hxa)
      have hna := noteAction_eq_struct x anc'; simp only [apply]; rw [hna]
      exact ⟨Finset.mem_insert_of_mem hxa, fun h => by simp [Ne.symm hns, h],
             by simp [Function.update_of_ne (Ne.symm hns)], by simp [Function.update_of_ne (Ne.symm hns)],
             by simp [Ne.symm hna_ne], Iff.rfl, by split_ifs <;> simp [Function.update_of_ne (Ne.symm hna_ne)],
             by split_ifs <;> simp [Function.update_of_ne (Ne.symm hna_ne)]⟩
    | castRaiseZombie anc' slot _ =>
      have hna_ne : anc' ≠ anc := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have hns : Sum.inr slot ≠ anc := fun hEq => hen.1 (hEq ▸ hxa)
      have c := hch .raise_zombie 0; have hna := noteAction_eq_struct (chargeSpell x .raise_zombie 0) anc'
      simp only [apply]; rw [hna]
      exact ⟨Finset.mem_insert_of_mem (c.1.symm ▸ hxa), fun h => by simp [c.2.1, Ne.symm hns, h],
             by simp [c.2.2.1, Function.update_of_ne (Ne.symm hns)], by simp [c.2.2.2.1, Function.update_of_ne (Ne.symm hns)],
             by simp [c.2.2.2.2.1, Ne.symm hna_ne], by simp [c.2.2.2.2.2.1], by simp [c.2.2.2.2.2.2.1],
             by split_ifs <;> simp [c.2.2.2.2.2.2.2, Function.update_of_ne (Ne.symm hna_ne)]⟩
    | castCleave u e =>
      have c := hch .cleave (I.typeStats (I.eType e)).ward; have h1 := hcs (chargeSpell x .cleave (I.typeStats (I.eType e)).ward) u e 1 false
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castSunder u e =>
      have c := hch .sunder (I.typeStats (I.eType e)).ward; have h1 := hcs (chargeSpell x .sunder (I.typeStats (I.eType e)).ward) u e 2 false
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castIntoTheVoid u e =>
      have c := hch .into_the_void (I.typeStats (I.eType e)).ward; have h1 := hcs (chargeSpell x .into_the_void (I.typeStats (I.eType e)).ward) u e 1 true
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castUnholyMight u e =>
      have c := hch .unholy_might (I.typeStats (I.eType e)).ward; have h1 := hcs (chargeSpell x .unholy_might (I.typeStats (I.eType e)).ward) u e 1 true
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castFester e =>
      have c := hch .fester (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .fester (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castDismember e =>
      have c := hch .dismember (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .dismember (I.typeStats (I.eType e)).ward) e 3
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castWildCardDmg e =>
      have c := hch .wild_card (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castUnsummon e =>
      have c := hch .unsummon (I.typeStats (I.eType e)).ward; have h1 := hun (chargeSpell x .unsummon (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castWildCardUnsummon e =>
      have c := hch .wild_card (I.typeStats (I.eType e)).ward; have h1 := hun (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1
      exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by simp only [apply, h1.2.2.2.2.1, c.2.2.2.2.1], by simp only [apply, h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castTrap e _ =>
      have c := hch .trap (I.typeStats (I.eType e)).ward; have h1 := hdm (chargeSpell x .trap (I.typeStats (I.eType e)).ward) e 1
      simp only [apply]; split_ifs <;>
        exact ⟨(h1.1.trans c.1).symm ▸ hxa, fun h => (h1.2.1.trans c.2.1).symm ▸ h, (congrFun h1.2.2.1 anc).trans (congrFun c.2.2.1 anc), (congrFun h1.2.2.2.1 anc).trans (congrFun c.2.2.2.1 anc), by rw [h1.2.2.2.2.1, c.2.2.2.2.1], by rw [h1.2.2.2.2.2.1, c.2.2.2.2.2.1], (congrFun h1.2.2.2.2.2.2.1 anc).trans (congrFun c.2.2.2.2.2.2.1 anc), (congrFun h1.2.2.2.2.2.2.2 anc).trans (congrFun c.2.2.2.2.2.2.2 anc)⟩
    | castReposition u _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      have c := hch .reposition 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne', h],
             by simp [apply, c.2.2.1, Function.update_of_ne (Ne.symm hne')], congrFun c.2.2.2.1 anc,
             by simp only [apply, c.2.2.2.2.1], by simp only [apply, c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | castRetreat u _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      have c := hch .retreat 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne', h],
             by simp [apply, c.2.2.1, Function.update_of_ne (Ne.symm hne')], congrFun c.2.2.2.1 anc,
             by simp only [apply, c.2.2.2.2.1], by simp only [apply, c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | castPortal u₁ u₂ =>
      have hne' : u₁ ≠ anc ∧ u₂ ≠ anc := by simp [actExhaustsOrExiles] at hne; exact hne
      have c := hch .portal 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne'.1, Ne.symm hne'.2, h],
             by simp [apply, c.2.2.1, Function.update_of_ne (Ne.symm hne'.2), Function.update_of_ne (Ne.symm hne'.1)],
             congrFun c.2.2.2.1 anc, by simp only [apply, c.2.2.2.2.1], by simp only [apply, c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | castSpawnGrant u =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have c := hch .spawn 0
      exact ⟨c.1.symm ▸ hxa, fun h => c.2.1.symm ▸ h, congrFun c.2.2.1 anc, congrFun c.2.2.2.1 anc,
             by simp only [apply, c.2.2.2.2.1], by simp [apply, c.2.2.2.2.2.1, Ne.symm hne'], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | castLesserSpawn u =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have c := hch .lesser_spawn 0
      exact ⟨c.1.symm ▸ hxa, fun h => c.2.1.symm ▸ h, congrFun c.2.2.1 anc, congrFun c.2.2.2.1 anc,
             by simp only [apply, c.2.2.2.2.1], by simp only [apply, c.2.2.2.2.2.1], by simp [apply, c.2.2.2.2.2.2.1, Function.update_of_ne (Ne.symm hne')], congrFun c.2.2.2.2.2.2.2 anc⟩
    | castFarspawn u =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hng
      have c := hch .farspawn 0
      exact ⟨c.1.symm ▸ hxa, fun h => c.2.1.symm ▸ h, congrFun c.2.2.1 anc, congrFun c.2.2.2.1 anc,
             by simp only [apply, c.2.2.2.2.1], by simp only [apply, c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, by simp [apply, c.2.2.2.2.2.2.2, Function.update_of_ne (Ne.symm hne')]⟩
    | castTerrain τ u _ =>
      have c := hch τ.spellId 0; have hna := noteAction_eq_struct (chargeSpell x τ.spellId 0) u
      simp only [apply]; rw [hna]
      exact ⟨c.1.symm ▸ hxa, fun h => c.2.1.symm ▸ h, congrFun c.2.2.1 anc, congrFun c.2.2.2.1 anc,
             by rw [c.2.2.2.2.1], by rw [c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | castTerraformFriendly _ u _ =>
      have c := hch .terraform 0; have hna := noteAction_eq_struct (chargeSpell x .terraform 0) u
      simp only [apply]; rw [hna]
      exact ⟨c.1.symm ▸ hxa, fun h => c.2.1.symm ▸ h, congrFun c.2.2.1 anc, congrFun c.2.2.2.1 anc,
             by rw [c.2.2.2.2.1], by rw [c.2.2.2.2.2.1], congrFun c.2.2.2.2.2.2.1 anc, congrFun c.2.2.2.2.2.2.2 anc⟩
    | discard _ => exact ⟨hxa, id, rfl, rfl, Iff.rfl, Iff.rfl, rfl, rfl⟩
    | castCriticalHit _ | castStumble _ _ | castDoubleStumble _ _ | castForceBack _ _ | castWildCardMove _ _
    | castImpendingDoom _ | castNormalize _ | castTerraformEnemy _ _ _ | castShield _ | castProtection _
    | castPersistent _ | castWeaken _ | castNerf _ | castRayOfEnfeeblement _ | castFreezeRay _
    | castLumbering _ | castShackle _ | castWingClip _ | castDrain | castTaunt _ | castSticky _
    | castAbsorb _ | castUndying _ | castSoulCatcher _ | castBlockade _ _ | castManaWell | castRepeat =>
      simp only [apply]
      exact ⟨(hch _ _).1.symm ▸ hxa, fun h => (hch _ _).2.1.symm ▸ h, congrFun (hch _ _).2.2.1 anc, congrFun (hch _ _).2.2.2.1 anc,
             by rw [(hch _ _).2.2.2.2.1], by rw [(hch _ _).2.2.2.2.2.1], congrFun (hch _ _).2.2.2.2.2.2.1 anc, congrFun (hch _ _).2.2.2.2.2.2.2 anc⟩
  induction hex with
  | nil _ => exact ⟨hwa, id, rfl, rfl, Iff.rfl, Iff.rfl, rfl, rfl⟩
  | @cons x _ a tl hen _ ih =>
    have hc := hclean a List.mem_cons_self
    have h1 := hstep hen hwa hc.1 hc.2.1 hc.2.2
    have h2 := ih h1.1 (fun z hz => hclean z (List.mem_cons_of_mem _ hz))
    exact ⟨h2.1, fun h => h2.2.1 (h1.2.1 h), h2.2.2.1.trans h1.2.2.1, h2.2.2.2.1.trans h1.2.2.2.1,
           h2.2.2.2.2.1.trans h1.2.2.2.2.1, h2.2.2.2.2.2.1.trans h1.2.2.2.2.2.1,
           h2.2.2.2.2.2.2.1.trans h1.2.2.2.2.2.2.1, h2.2.2.2.2.2.2.2.trans h1.2.2.2.2.2.2.2⟩

/-- An exhausted unit stays exhausted along every `FullExec` and can NEVER `.move` or `.moveCycle`! -/
theorem fullExec_exhausted_never_moves {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hexh : w ∈ sa.fExhausted) (hex : FullExec I sa ls sb) :
    w ∈ sb.fExhausted ∧ ∀ a ∈ ls, actMovesW a w = false := by
  have hmono : ∀ (x : FullTurnSt U E S H T) (a : FullAct U E S H T), w ∈ x.fExhausted → w ∈ (apply I x a).fExhausted := by
    intro x a hw
    have hch : ∀ sp wc, (chargeSpell x sp wc).fExhausted = x.fExhausted := fun sp wc => by unfold chargeSpell; split_ifs <;> rfl
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).fExhausted = s0.fExhausted := fun s0 e => by unfold applyKillCore; split_ifs <;> rfl
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).fExhausted = s0.fExhausted := fun s0 e => by unfold applyKillEnemy; dsimp only; split_ifs <;> first | rfl | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).fExhausted = s0.fExhausted := fun s0 e d => by unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | rfl
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').fExhausted = s0.fExhausted := fun s0 e p' => by unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact hdm _ e _ | exact hke _ e | rfl
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, (applyCombatStrike I s0 u e d isSt).fExhausted = s0.fExhausted := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte, noteAction_fExhausted]
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact (hdm _ e _).trans (noteAction_fExhausted s0 u)
        · simp only [↓reduceIte]; exact (hun _ e _).trans (noteAction_fExhausted s0 u)
    cases a with
    | move u _ _ => simp only [apply, noteAction_fExhausted]; exact hw
    | moveCycle _ _ | exile _ | discard _ => exact hw
    | attack u e fa => simp only [apply]; split_ifs <;> (rw [hcs]; exact hw)
    | spawnUnit _ _ _ _ => simp only [apply, noteAction_fExhausted]; exact Finset.mem_insert_of_mem hw
    | castRaiseZombie _ _ _ => simp only [apply, noteAction_fExhausted, hch]; exact Finset.mem_insert_of_mem hw
    | castCleave u e => rw [apply, hcs, hch]; exact hw
    | castSunder u e => rw [apply, hcs, hch]; exact hw
    | castIntoTheVoid u e => rw [apply, hcs, hch]; exact hw
    | castUnholyMight u e => rw [apply, hcs, hch]; exact hw
    | castFester e => rw [apply, hdm, hch]; exact hw
    | castDismember e => rw [apply, hdm, hch]; exact hw
    | castWildCardDmg e => rw [apply, hdm, hch]; exact hw
    | castUnsummon e => rw [apply, hun, hch]; exact hw
    | castWildCardUnsummon e => rw [apply, hun, hch]; exact hw
    | castTrap e _ => simp only [apply]; split_ifs <;> (rw [hdm, hch]; exact hw)
    | castReposition _ _ | castRetreat _ _ => simp only [apply, hch]; exact Finset.mem_insert_of_mem hw
    | castPortal _ _ => simp only [apply, hch]; exact Finset.mem_insert_of_mem (Finset.mem_insert_of_mem hw)
    | castTerrain _ _ _ | castTerraformFriendly _ _ _ => simp only [apply, noteAction_fExhausted, hch]; exact hw
    | _ => simp only [apply, hch]; exact hw
  induction hex with
  | nil _ => exact ⟨hexh, by simp⟩
  | @cons x _ a tl hen _ ih =>
    have hna : actMovesW a w = false := by
      cases a with
      | move u _ _ => simp only [actMovesW, decide_eq_false_iff_not]; intro hEq; subst hEq; exact hen.2.1 hexh
      | moveCycle M _ => simp only [actMovesW, decide_eq_false_iff_not]; intro hIn; exact (hen.2.2.1 w hIn).2.1 hexh
      | _ => rfl
    have h2 := ih (hmono x a hexh)
    exact ⟨h2.1, fun z hz => by rcases List.mem_cons.mp hz with rfl | hz'; exact hna; exact h2.2 z hz'⟩

/-- If an unmentioned living unit `w` occupies hex `h` throughout `FullExec I sa ls sb`, then
`h` can never gain a blockade or a new terrain along `ls` (so `canEnterHex` at `h` is preserved)! -/
theorem fullExec_occupied_hex_canEnter {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S) (h : H)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hwa : w ∈ sa.fAlive) (hpos : sa.fPos w = h)
    (hnoM : ∀ a ∈ ls, actMentionsW a w = false)
    (hex : FullExec I sa ls sb) :
    (h ∉ sa.blockades → h ∉ sb.blockades) ∧
    (∀ τ, sb.terrains τ = some h → sa.terrains τ = some h) := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      w ∈ x.fAlive → x.fPos w = h → actMentionsW a w = false → enabled I x a →
      w ∈ (apply I x a).fAlive ∧ (apply I x a).fPos w = h ∧
      (h ∉ x.blockades → h ∉ (apply I x a).blockades) ∧
      (∀ τ, (apply I x a).terrains τ = some h → x.terrains τ = some h) := by
    intro x a hwx hpx hnm hen
    have hu := (fullExec_unmentioned_unit_eq I w (ls := [a]) (by simp [hnm]) (.cons hen (.nil _)))
    have hne_ep : ∀ {h' : H}, isEmptyPlain I x h' → h' ≠ h := fun ⟨hno, _, _, _⟩ hEq =>
      hno (hEq ▸ Or.inl ⟨w, hwx, hpx⟩)
    have hch : ∀ sp wc, (chargeSpell x sp wc).blockades = x.blockades ∧ (chargeSpell x sp wc).terrains = x.terrains :=
      fun sp wc => by unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).blockades = s0.blockades ∧ (applyKillCore I s0 e).terrains = s0.terrains :=
      fun s0 e => by unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).blockades = s0.blockades ∧ (applyKillEnemy I s0 e).terrains = s0.terrains :=
      fun s0 e => by unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).blockades = s0.blockades ∧ (applyDirectDmg I s0 e d).terrains = s0.terrains :=
      fun s0 e d => by unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact hke _ e | exact ⟨rfl, rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').blockades = s0.blockades ∧ (applyUnsummonEnemy I s0 e p').terrains = s0.terrains :=
      fun s0 e p' => by unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact hdm _ e _ | exact hke _ e | exact ⟨rfl, rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, (applyCombatStrike I s0 u e d isSt).blockades = s0.blockades ∧ (applyCombatStrike I s0 u e d isSt).terrains = s0.terrains := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; simp
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨(hdm _ e _).1.trans (noteAction_blockades _ _), (hdm _ e _).2.trans (noteAction_terrains _ _)⟩
        · simp only [↓reduceIte]; exact ⟨(hun _ e _).1.trans (noteAction_blockades _ _), (hun _ e _).2.trans (noteAction_terrains _ _)⟩
    refine ⟨hu.1.mpr hwx, hu.2.1.trans hpx, ?_, ?_⟩
    · cases a with
      | castBlockade _ h' =>
        intro hb; simp only [apply, (hch .blockade 0).1, Finset.mem_insert, not_or]
        exact ⟨(hne_ep hen.2.2.2.1).symm, hb⟩
      | move _ _ _ | spawnUnit _ _ _ _ => simp only [apply, noteAction_blockades]; exact id
      | castRaiseZombie _ _ _ | castTerrain _ _ _ | castTerraformFriendly _ _ _ => simp only [apply, noteAction_blockades, (hch _ _).1]; exact id
      | attack _ _ _ => simp only [apply]; split_ifs <;> (rw [(hcs _ _ _ _ _).1]; exact id)
      | castCleave _ _ | castSunder _ _ | castIntoTheVoid _ _ | castUnholyMight _ _ => simp only [apply, (hcs _ _ _ _ _).1, (hch _ _).1]; exact id
      | castFester _ | castDismember _ | castWildCardDmg _ => simp only [apply, (hdm _ _ _).1, (hch _ _).1]; exact id
      | castUnsummon _ | castWildCardUnsummon _ => simp only [apply, (hun _ _ _).1, (hch _ _).1]; exact id
      | castTrap _ _ => simp only [apply]; split_ifs <;> (rw [(hdm _ _ _).1, (hch _ _).1]; exact id)
      | moveCycle _ _ | exile _ | discard _ => exact id
      | _ => simp only [apply, (hch _ _).1]; exact id
    · cases a with
      | castNormalize τ0 =>
        intro τ hτ; simp only [apply, (hch .normalize 0).2] at hτ
        by_cases hEq : τ = τ0
        · subst hEq; simp at hτ
        · simpa [Function.update_of_ne hEq] using hτ
      | castTerrain τ0 _ h' =>
        intro τ hτ; simp only [apply, noteAction_terrains, (hch τ0.spellId 0).2] at hτ
        by_cases hEq : τ = τ0
        · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_ep hen.2.2.2.1 hτ)
        · simpa [Function.update_of_ne hEq] using hτ
      | castTerraformFriendly τ0 _ h' =>
        intro τ hτ; simp only [apply, noteAction_terrains, (hch .terraform 0).2] at hτ
        by_cases hEq : τ = τ0
        · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_ep hen.2.2.2.1 hτ)
        · simpa [Function.update_of_ne hEq] using hτ
      | castTerraformEnemy τ0 _ h' =>
        intro τ hτ; simp only [apply, (hch .terraform _).2] at hτ
        by_cases hEq : τ = τ0
        · subst hEq; simp only [Function.update_self, Option.some.injEq] at hτ; exact False.elim (hne_ep hen.2.2.1 hτ)
        · simpa [Function.update_of_ne hEq] using hτ
      | move _ _ _ | spawnUnit _ _ _ _ => intro τ hτ; simpa [apply, noteAction_terrains] using hτ
      | castRaiseZombie _ _ _ => intro τ hτ; simpa [apply, noteAction_terrains, (hch .raise_zombie 0).2] using hτ
      | attack _ _ _ => intro τ hτ; simp only [apply] at hτ; split_ifs at hτ <;> (rw [(hcs _ _ _ _ _).2] at hτ; exact hτ)
      | castCleave _ _ | castSunder _ _ | castIntoTheVoid _ _ | castUnholyMight _ _ => intro τ hτ; simpa [apply, (hcs _ _ _ _ _).2, (hch _ _).2] using hτ
      | castFester _ | castDismember _ | castWildCardDmg _ => intro τ hτ; simpa [apply, (hdm _ _ _).2, (hch _ _).2] using hτ
      | castUnsummon _ | castWildCardUnsummon _ => intro τ hτ; simpa [apply, (hun _ _ _).2, (hch _ _).2] using hτ
      | castTrap _ _ => intro τ hτ; simp only [apply] at hτ; split_ifs at hτ <;> (rw [(hdm _ _ _).2, (hch _ _).2] at hτ; exact hτ)
      | moveCycle _ _ | exile _ | discard _ => intro _ hτ; exact hτ
      | _ => intro τ hτ; simpa [apply, (hch _ _).2] using hτ
  induction hex with
  | nil _ => exact ⟨id, fun _ h => h⟩
  | @cons x _ a tl hen _ ih =>
    have h1 := hstep hwa hpos (hnoM a List.mem_cons_self) hen
    have h2 := ih h1.1 h1.2.1 (fun z hz => hnoM z (List.mem_cons_of_mem _ hz))
    exact ⟨fun hb => h2.1 (h1.2.2.1 hb), fun τ hτ => h1.2.2.2 τ (h2.2 τ hτ)⟩

/-- **Lemma B1 (`commute_exile_past_block`)**: Commute `.exile w` past clean block `L` that never
mentions `w` and never targets `s.fPos w`, preserving ALL state up to `SameExceptMoveRem ∅`! -/
theorem commute_exile_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.exile w))
    (hex_L : FullExec I (apply I s (.exile w)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hnoM : ∀ a ∈ L, actMentionsW a w = false)
    (hnoH : ∀ a ∈ L, actTargetsHex a (s.fPos w) = false) :
    ∃ s_mid', FullExec I s (L ++ [.exile w]) s_mid' ∧ SameExceptMoveRem ∅ s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s (.exile w)) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  let spec : SpatialSkipSpec U S H T := { optSp := none, optReinf := none, T_hide := {w}, optAnc := none, optVac := some (s.fPos w), optMovedW := none }
  have hinit : SpatialSkipRel spec s (apply I s (.exile w)) := by
    refine ⟨⟨rfl, rfl, rfl, rfl⟩, rfl, ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩,
            fun u hu => ?_, fun _ _ _ => ⟨Iff.rfl, rfl, rfl⟩, ?_, ⟨hnost, hnost⟩, (fun _ h => by simp [spec] at h),
            ⟨fun _ _ _ => le_rfl, rfl⟩⟩
    · have hne : u ≠ w := by simpa [spec] using hu
      exact ⟨by simp [apply, hne], rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, rfl, rfl, Iff.rfl, rfl, rfl⟩
    · intro u huT _; have hEq : u = w := by simpa [spec] using huT
      subst hEq; exact Or.inr rfl
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => by have hEq : u = w := (by simpa [spec] using hu); subst hEq; exact hnoM a ha,
     (fun _ h => by simp [spec] at h), (fun h' hEq => by simp [spec] at hEq; subst hEq; exact hnoH a ha)⟩
  obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
  have hu_d := fullExec_unmentioned_unit_eq I w hnoM hex_d
  have hu_a := fullExec_unmentioned_unit_eq I w hnoM hex_L
  have hen_end : enabled I sd_end (.exile w) :=
    ⟨hen_p.1, hu_d.1.mpr hen_p.2.1, by unfold fIsMinion at *; rw [hu_d.2.2.1]; exact hen_p.2.2⟩
  let s_mid' := apply I sd_end (.exile w)
  have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
    apply fullTurnSt_eq_except_moveRem
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_a.1]
      · have huT : u ∉ spec.T_hide := by simp [spec, hEq]
        simp [s_mid', apply, hEq, (hR_end.2.2.2.1 u huT).1]
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.1.trans hu_a.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.1.trans hu_a.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1).symm
    · ext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.1.trans hu_a.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1).symm
    · ext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.1.trans hu_a.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1).symm
    · ext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1).symm
    · ext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1).symm
    · ext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.2).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1).symm
    · funext u; by_cases hEq : u = w
      · subst hEq; exact hu_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hu_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact ((hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2).symm
    · exact hR_end.2.2.1.1.symm
    · exact hR_end.2.2.1.2.1.symm
    · exact hR_end.2.2.1.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hR_end.1.2.2.1
    · exact hR_end.2.1
    · exact hR_end.1.2.2.2
    · exact hR_end.1.1
    · exact hR_end.1.2.1
    · exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
  refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), ⟨hst, fun u _ hua => ?_, fun u _ _ hlm => Or.inl (hR_end.2.2.2.2.2.2.2.2.2.trans hlm)⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩
  have hne : u ≠ w := fun hEq => by subst hEq; simp [hu_a.1, apply] at hua
  exact hR_end.2.2.2.2.2.2.2.2.1 u (by simp [spec, hne]) hua

/-- **Lemma B2 (`commute_shift_past_block`)**: Commute `.castReposition w h` or `.castRetreat w h`
past clean block `L` that never mentions `w` and never targets `s.fPos w`! Produces `s_mid'` with
`w ∈ s_mid.fExhausted` and `SameExceptMoveRem {w} s_mid s_mid'` (which lifts ANY tail unconditionally!). -/
theorem commute_shift_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S) (h : H)
    {s s_mid : FullTurnSt U E S H T} {p : FullAct U E S H T} {L : List (FullAct U E S H T)}
    (hp : p = .castReposition w h ∨ p = .castRetreat w h)
    (hen_p : enabled I s p)
    (hex_L : FullExec I (apply I s p) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hrep0 : s.repeatActive = false)
    (hrep_mid : s_mid.repeatActive = false)
    (hnoM : ∀ a ∈ L, actMentionsW a w = false)
    (hnoH : ∀ a ∈ L, actTargetsHex a (s.fPos w) = false) :
    ∃ s_mid', FullExec I s (L ++ [p]) s_mid' ∧ w ∈ s_mid.fExhausted ∧ SameExceptMoveRem {w} s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s p) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  have hch_eq : ∀ sp (x : FullTurnSt U E S H T),
      (chargeSpell x sp 0).fAlive = x.fAlive ∧ (chargeSpell x sp 0).fPos = x.fPos ∧
      (chargeSpell x sp 0).fType = x.fType ∧ (chargeSpell x sp 0).fMoved = x.fMoved ∧
      (chargeSpell x sp 0).fAttacked = x.fAttacked ∧ (chargeSpell x sp 0).fExhausted = x.fExhausted ∧
      (chargeSpell x sp 0).fSpawned = x.fSpawned ∧ (chargeSpell x sp 0).fLastTarget = x.fLastTarget ∧
      (chargeSpell x sp 0).fDur = x.fDur ∧ (chargeSpell x sp 0).fSpawnGrant = x.fSpawnGrant ∧
      (chargeSpell x sp 0).fLesserGrant = x.fLesserGrant ∧ (chargeSpell x sp 0).fFarGrant = x.fFarGrant ∧
      (chargeSpell x sp 0).fMoveRem = x.fMoveRem ∧ (chargeSpell x sp 0).fFlurryRem = x.fFlurryRem ∧
      (chargeSpell x sp 0).fStarRem = x.fStarRem ∧ (chargeSpell x sp 0).lastMover = x.lastMover ∧
      (chargeSpell x sp 0).reinf = x.reinf ∧ (chargeSpell x sp 0).eFate = x.eFate ∧
      (chargeSpell x sp 0).ePos = x.ePos ∧ (chargeSpell x sp 0).eDmg = x.eDmg ∧
      (chargeSpell x sp 0).eCrit = x.eCrit ∧ (chargeSpell x sp 0).eForceBack = x.eForceBack ∧
      (chargeSpell x sp 0).eAbsorb = x.eAbsorb ∧ (chargeSpell x sp 0).eUndying = x.eUndying ∧
      (chargeSpell x sp 0).eSoulCatcher = x.eSoulCatcher ∧ (chargeSpell x sp 0).eTaunt = x.eTaunt ∧
      (chargeSpell x sp 0).eSticky = x.eSticky ∧ (chargeSpell x sp 0).eDur = x.eDur ∧
      (chargeSpell x sp 0).terrains = x.terrains ∧ (chargeSpell x sp 0).blockades = x.blockades ∧
      (chargeSpell x sp 0).oppManaDrains = x.oppManaDrains ∧ (chargeSpell x sp 0).necroWin = x.necroWin ∧
      (chargeSpell x sp 0).souls = x.souls ∧ (chargeSpell x sp 0).infMana = x.infMana := by
    intro sp x; unfold chargeSpell; split_ifs <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  let sp : SpellId := match p with | .castReposition _ _ => .reposition | _ => .retreat
  let spec : SpatialSkipSpec U S H T := { optSp := some sp, optReinf := none, T_hide := {w}, optAnc := none, optVac := some (s.fPos w), optMovedW := none }
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => by have hEq : u = w := (by simpa [spec] using hu); subst hEq; exact hnoM a ha,
     (fun _ h => by simp [spec] at h), (fun h' hEq => by simp [spec] at hEq; subst hEq; exact hnoH a ha)⟩
  rcases hp with rfl | rfl
  · have hc0 := hch_eq .reposition s
    have hinit : SpatialSkipRel spec s (apply I s (.castReposition w h)) := by
      refine ⟨skipSpellPay_init s .reposition 0 hrep0 hen_p.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm,
              ⟨hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩,
              fun u hu => ?_, fun u _ _ => ⟨by rw [apply, hc0.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.1]⟩,
              fun u huT _ => by have hEq : u = w := (by simpa [spec] using huT); subst hEq; exact Or.inr rfl,
              ⟨hnost, fun u => by simp [apply, hc0.2.2.2.2.2.2.2.2.1, hnost u]⟩, (fun _ h => by simp [spec] at h),
              ⟨fun u _ _ => by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩⟩
      have hne : u ≠ w := by simpa [spec] using hu
      exact ⟨by simp [apply, hc0.1], by simp [apply, hc0.2.1, Function.update_of_ne hne], by simp [apply, hc0.2.2.1],
             by simp [apply, hc0.2.2.2.1], by simp [apply, hc0.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.1, hne],
             by simp [apply, hc0.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩
    have hphi0 : 0 ≤ (apply I s (.castReposition w h)).mana + ((apply I s (.castReposition w h)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
    have hu_d := fullExec_unmentioned_unit_eq I w hnoM hex_d
    have hu_a := fullExec_unmentioned_unit_eq I w hnoM hex_L
    have hprot := fullExec_occupied_hex_protected I w h (by simp [apply, hc0.1, hen_p.1]) (by simp [apply])
      (fun u hu hne => by simp only [apply, hc0.1, hc0.2.1, Function.update_of_ne hne] at hu ⊢; intro hEq; exact hen_p.2.2.2.1 (Or.inl ⟨u, hu, hEq⟩))
      (fun e hk => by simp only [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] at hk ⊢; intro hEq; exact hen_p.2.2.2.1 (Or.inr ⟨e, hk, hEq⟩))
      hnoM hex_L
    have hno_occ_end : ¬ isOccupied sd_end h := by
      rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
      · by_cases hEq : u = w
        · subst u; exact hen_p.2.2.2.1 (Or.inl ⟨w, hen_p.1, hu_d.2.1.symm.trans hup⟩)
        · have hu0 := hR_end.2.2.2.1 u (by simp [spec, hEq])
          exact hprot.1 u (hu0.1.mpr hua) hEq (hu0.2.1.trans hup)
      · exact hprot.2.1 e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.1.symm ▸ hep)
    have hce_end : canEnterHex (fStats I sd_end w) I.water sd_end.terrains sd_end.blockades h := by
      have hfs_w : fStats I sd_end w = fStats I s w := by unfold fStats; rw [hu_d.2.2.1, hu_d.2.2.2.2.2.2.2.2.1]; simp [hu_d.2.2.2.2.2.2.2.2.2.1]
      rw [hfs_w]; obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.2.1
      refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hprot.2.2.1 (by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hb0]), hw0, fun τ hτ => ?_⟩
      exact ht0 τ (by simpa [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] using hprot.2.2.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castReposition w h) :=
      ⟨hu_d.1.mpr hen_p.1, by unfold fIsMinion at *; rw [hu_d.2.2.1]; exact hen_p.2.1,
       hu_d.2.1.symm ▸ hen_p.2.2.1, hno_occ_end, hce_end, hpay⟩
    let s_mid' := apply I sd_end (.castReposition w h)
    have hce := hch_eq .reposition sd_end
    have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
      apply fullTurnSt_eq_except_moveRem
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.1, hu_d.1, hu_a.1, hc0.1]
        · simp [s_mid', apply, hce.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hu_a.2.1]
        · simp [s_mid', apply, hce.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.1, hu_d.2.2.1, hu_a.2.2.1, hc0.2.2.1]
        · simp [s_mid', apply, hce.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.1, hu_d.2.2.2.1, hu_a.2.2.2.1, hc0.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.1, hu_d.2.2.2.2.1, hu_a.2.2.2.2.1, hc0.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hu_a.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.1, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.2]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2]
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hh
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.1
      · exact hm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.trans hR_end.1.1
      · exact hr.trans hrep_mid.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
    exact ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), hu_a.2.2.2.2.2.1.mpr (by simp [apply]), ⟨hst,
           fun u hu hua => by simp only [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR_end.2.2.2.2.2.2.2.2.1 u hu hua,
           fun u _ _ hlm => Or.inl (hR_end.2.2.2.2.2.2.2.2.2.trans (hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm.trans hlm))⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩
  · have hc0 := hch_eq .retreat s
    have hinit : SpatialSkipRel spec s (apply I s (.castRetreat w h)) := by
      refine ⟨skipSpellPay_init s .retreat 0 hrep0 hen_p.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm,
              ⟨hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
               hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩,
              fun u hu => ?_, fun u _ _ => ⟨by rw [apply, hc0.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.1]⟩,
              fun u huT _ => by have hEq : u = w := (by simpa [spec] using huT); subst hEq; exact Or.inr rfl,
              ⟨hnost, fun u => by simp [apply, hc0.2.2.2.2.2.2.2.2.1, hnost u]⟩, (fun _ h => by simp [spec] at h),
              ⟨fun u _ _ => by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩⟩
      have hne : u ≠ w := by simpa [spec] using hu
      exact ⟨by simp [apply, hc0.1], by simp [apply, hc0.2.1, Function.update_of_ne hne], by simp [apply, hc0.2.2.1],
             by simp [apply, hc0.2.2.2.1], by simp [apply, hc0.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.1, hne],
             by simp [apply, hc0.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩
    have hphi0 : 0 ≤ (apply I s (.castRetreat w h)).mana + ((apply I s (.castRetreat w h)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
    have hu_d := fullExec_unmentioned_unit_eq I w hnoM hex_d
    have hu_a := fullExec_unmentioned_unit_eq I w hnoM hex_L
    have hprot := fullExec_occupied_hex_protected I w h (by simp [apply, hc0.1, hen_p.1]) (by simp [apply])
      (fun u hu hne => by simp only [apply, hc0.1, hc0.2.1, Function.update_of_ne hne] at hu ⊢; intro hEq; exact hen_p.2.2.2.2.1 (Or.inl ⟨u, hu, hEq⟩))
      (fun e hk => by simp only [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] at hk ⊢; intro hEq; exact hen_p.2.2.2.2.1 (Or.inr ⟨e, hk, hEq⟩))
      hnoM hex_L
    have hno_occ_end : ¬ isOccupied sd_end h := by
      rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
      · by_cases hEq : u = w
        · subst u; exact hen_p.2.2.2.2.1 (Or.inl ⟨w, hen_p.1, hu_d.2.1.symm.trans hup⟩)
        · have hu0 := hR_end.2.2.2.1 u (by simp [spec, hEq])
          exact hprot.1 u (hu0.1.mpr hua) hEq (hu0.2.1.trans hup)
      · exact hprot.2.1 e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.1.symm ▸ hep)
    have hce_end : canEnterHex (fStats I sd_end w) I.water sd_end.terrains sd_end.blockades h := by
      have hfs_w : fStats I sd_end w = fStats I s w := by unfold fStats; rw [hu_d.2.2.1, hu_d.2.2.2.2.2.2.2.2.1]; simp [hu_d.2.2.2.2.2.2.2.2.2.1]
      rw [hfs_w]; obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.2.2.1
      refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hprot.2.2.1 (by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hb0]), hw0, fun τ hτ => ?_⟩
      exact ht0 τ (by simpa [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] using hprot.2.2.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castRetreat w h) :=
      ⟨hu_d.1.mpr hen_p.1, by unfold fIsMinion at *; rw [hu_d.2.2.1]; exact hen_p.2.1,
       hu_d.2.2.2.2.1.mpr hen_p.2.2.1, hu_d.2.1.symm ▸ hen_p.2.2.2.1, hno_occ_end, hce_end, hpay⟩
    let s_mid' := apply I sd_end (.castRetreat w h)
    have hce := hch_eq .retreat sd_end
    have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
      apply fullTurnSt_eq_except_moveRem
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.1, hu_d.1, hu_a.1, hc0.1]
        · simp [s_mid', apply, hce.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hu_a.2.1]
        · simp [s_mid', apply, hce.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.1, hu_d.2.2.1, hu_a.2.2.1, hc0.2.2.1]
        · simp [s_mid', apply, hce.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.1, hu_d.2.2.2.1, hu_a.2.2.2.1, hc0.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.1, hu_d.2.2.2.2.1, hu_a.2.2.2.2.1, hc0.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hu_a.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.1, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1]
      · ext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.2]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1]
      · funext u; by_cases hEq : u = w
        · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2]
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
      · exact hh
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.1
      · exact hm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.trans hR_end.1.1
      · exact hr.trans hrep_mid.symm
      · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
    exact ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), hu_a.2.2.2.2.2.1.mpr (by simp [apply]), ⟨hst,
           fun u hu hua => by simp only [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR_end.2.2.2.2.2.2.2.2.1 u hu hua,
           fun u _ _ hlm => Or.inl (hR_end.2.2.2.2.2.2.2.2.2.trans (hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm.trans hlm))⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩

/-- **Lemma B3 (`commute_portal_past_block`)**: Commute `.castPortal w₁ w₂` past clean block `L`
that never mentions `w₁` or `w₂`! ZERO vacated hexes! Produces `s_mid'` with
`w₁ ∈ s_mid.fExhausted ∧ w₂ ∈ s_mid.fExhausted` and `SameExceptMoveRem {w₁, w₂} s_mid s_mid'`! -/
theorem commute_portal_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w₁ w₂ : FUnit U S)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castPortal w₁ w₂))
    (hex_L : FullExec I (apply I s (.castPortal w₁ w₂)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hrep0 : s.repeatActive = false)
    (hrep_mid : s_mid.repeatActive = false)
    (hnoM1 : ∀ a ∈ L, actMentionsW a w₁ = false)
    (hnoM2 : ∀ a ∈ L, actMentionsW a w₂ = false) :
    ∃ s_mid', FullExec I s (L ++ [.castPortal w₁ w₂]) s_mid' ∧
      w₁ ∈ s_mid.fExhausted ∧ w₂ ∈ s_mid.fExhausted ∧ SameExceptMoveRem {w₁, w₂} s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s (.castPortal w₁ w₂)) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  have hch_eq : ∀ (x : FullTurnSt U E S H T),
      (chargeSpell x .portal 0).fAlive = x.fAlive ∧ (chargeSpell x .portal 0).fPos = x.fPos ∧
      (chargeSpell x .portal 0).fType = x.fType ∧ (chargeSpell x .portal 0).fMoved = x.fMoved ∧
      (chargeSpell x .portal 0).fAttacked = x.fAttacked ∧ (chargeSpell x .portal 0).fExhausted = x.fExhausted ∧
      (chargeSpell x .portal 0).fSpawned = x.fSpawned ∧ (chargeSpell x .portal 0).fLastTarget = x.fLastTarget ∧
      (chargeSpell x .portal 0).fDur = x.fDur ∧ (chargeSpell x .portal 0).fSpawnGrant = x.fSpawnGrant ∧
      (chargeSpell x .portal 0).fLesserGrant = x.fLesserGrant ∧ (chargeSpell x .portal 0).fFarGrant = x.fFarGrant ∧
      (chargeSpell x .portal 0).fMoveRem = x.fMoveRem ∧ (chargeSpell x .portal 0).fFlurryRem = x.fFlurryRem ∧
      (chargeSpell x .portal 0).fStarRem = x.fStarRem ∧ (chargeSpell x .portal 0).lastMover = x.lastMover ∧
      (chargeSpell x .portal 0).reinf = x.reinf ∧ (chargeSpell x .portal 0).eFate = x.eFate ∧
      (chargeSpell x .portal 0).ePos = x.ePos ∧ (chargeSpell x .portal 0).eDmg = x.eDmg ∧
      (chargeSpell x .portal 0).eCrit = x.eCrit ∧ (chargeSpell x .portal 0).eForceBack = x.eForceBack ∧
      (chargeSpell x .portal 0).eAbsorb = x.eAbsorb ∧ (chargeSpell x .portal 0).eUndying = x.eUndying ∧
      (chargeSpell x .portal 0).eSoulCatcher = x.eSoulCatcher ∧ (chargeSpell x .portal 0).eTaunt = x.eTaunt ∧
      (chargeSpell x .portal 0).eSticky = x.eSticky ∧ (chargeSpell x .portal 0).eDur = x.eDur ∧
      (chargeSpell x .portal 0).terrains = x.terrains ∧ (chargeSpell x .portal 0).blockades = x.blockades ∧
      (chargeSpell x .portal 0).oppManaDrains = x.oppManaDrains ∧ (chargeSpell x .portal 0).necroWin = x.necroWin ∧
      (chargeSpell x .portal 0).souls = x.souls ∧ (chargeSpell x .portal 0).infMana = x.infMana := by
    intro x; unfold chargeSpell; split_ifs <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  let spec : SpatialSkipSpec U S H T := { optSp := some .portal, optReinf := none, T_hide := {w₁, w₂}, optAnc := none, optVac := none, optMovedW := none }
  have hc0 := hch_eq s
  have hne12 : w₁ ≠ w₂ := hen_p.2.2.1
  have hinit : SpatialSkipRel spec s (apply I s (.castPortal w₁ w₂)) := by
    refine ⟨skipSpellPay_init s .portal 0 hrep0 hen_p.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm,
            ⟨hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
             hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩,
            fun u hu => ?_, fun u _ _ => ⟨by rw [apply, hc0.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.1], by rw [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.1]⟩,
            ?_, ⟨hnost, fun u => by simp [apply, hc0.2.2.2.2.2.2.2.2.1, hnost u]⟩, (fun _ h => by simp [spec] at h),
            ⟨fun u _ _ => by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩⟩
    · have hne : u ≠ w₁ ∧ u ≠ w₂ := by simpa [spec] using hu
      exact ⟨by simp [apply, hc0.1], by simp [apply, hc0.2.1, Function.update_of_ne hne.2, Function.update_of_ne hne.1],
             by simp [apply, hc0.2.2.1], by simp [apply, hc0.2.2.2.1], by simp [apply, hc0.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.1, hne.1, hne.2], by simp [apply, hc0.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩
    · intro u huT _
      rcases (by simpa [spec] using huT : u = w₁ ∨ u = w₂) with rfl | rfl
      · exact Or.inl ⟨w₂, by simp [spec], by simp [apply, hc0.1, hen_p.2.1], by simp [apply, hc0.2.1]⟩
      · exact Or.inl ⟨w₁, by simp [spec], by simp [apply, hc0.1, hen_p.1], by simp [apply, hc0.2.1, Function.update_of_ne hne12]⟩
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => (by have h12 : u = w₁ ∨ u = w₂ := (by simpa [spec] using hu); exact h12.elim (fun h => h ▸ hnoM1 a ha) (fun h => h ▸ hnoM2 a ha)),
     (fun _ h => by simp [spec] at h), (fun _ h => by simp [spec] at h)⟩
  have hphi0 : 0 ≤ (apply I s (.castPortal w₁ w₂)).mana + ((apply I s (.castPortal w₁ w₂)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2.2.2.2
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
  have hu1_d := fullExec_unmentioned_unit_eq I w₁ hnoM1 hex_d
  have hu2_d := fullExec_unmentioned_unit_eq I w₂ hnoM2 hex_d
  have hu1_a := fullExec_unmentioned_unit_eq I w₁ hnoM1 hex_L
  have hu2_a := fullExec_unmentioned_unit_eq I w₂ hnoM2 hex_L
  have hce_h2 := fullExec_occupied_hex_canEnter I w₁ (s.fPos w₂) (by simp [apply, hc0.1, hen_p.1]) (by simp [apply, hc0.2.1, Function.update_of_ne hne12]) hnoM1 hex_L
  have hce_h1 := fullExec_occupied_hex_canEnter I w₂ (s.fPos w₁) (by simp [apply, hc0.1, hen_p.2.1]) (by simp [apply, hc0.2.1]) hnoM2 hex_L
  have hce1 : canEnterHex (fStats I sd_end w₁) I.water sd_end.terrains sd_end.blockades (sd_end.fPos w₂) := by
    have hfs1 : fStats I sd_end w₁ = fStats I s w₁ := by unfold fStats; rw [hu1_d.2.2.1, hu1_d.2.2.2.2.2.2.2.2.1]; simp [hu1_d.2.2.2.2.2.2.2.2.2.1]
    rw [hfs1, hu2_d.2.1]; obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.2.2.1
    refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hce_h2.1 (by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hb0]), hw0, fun τ hτ => ?_⟩
    exact ht0 τ (by simpa [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] using hce_h2.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
  have hce2 : canEnterHex (fStats I sd_end w₂) I.water sd_end.terrains sd_end.blockades (sd_end.fPos w₁) := by
    have hfs2 : fStats I sd_end w₂ = fStats I s w₂ := by unfold fStats; rw [hu2_d.2.2.1, hu2_d.2.2.2.2.2.2.2.2.1]; simp [hu2_d.2.2.2.2.2.2.2.2.2.1]
    rw [hfs2, hu1_d.2.1]; obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.2.2.2.1
    refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hce_h1.1 (by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hb0]), hw0, fun τ hτ => ?_⟩
    exact ht0 τ (by simpa [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] using hce_h1.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castPortal w₁ w₂) :=
    ⟨hu1_d.1.mpr hen_p.1, hu2_d.1.mpr hen_p.2.1, hne12,
     by unfold fIsMinion at *; rw [hu1_d.2.2.1]; exact hen_p.2.2.2.1,
     by unfold fIsMinion at *; rw [hu2_d.2.2.1]; exact hen_p.2.2.2.2.1, hce1, hce2, hpay⟩
  let s_mid' := apply I sd_end (.castPortal w₁ w₂)
  have hce := hch_eq sd_end
  have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
    apply fullTurnSt_eq_except_moveRem
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.1, hu1_d.1, hu1_a.1, hc0.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.1, hu2_d.1, hu2_a.1, hc0.1]
        · simp [s_mid', apply, hce.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).1]
    · funext u; by_cases h2 : u = w₂
      · subst h2; simp [s_mid', apply, hce.2.1, hu1_d.2.1, hu2_a.2.1, hc0.2.1]
      · by_cases h1 : u = w₁
        · subst h1; simp [s_mid', apply, hce.2.1, Function.update_of_ne hne12, hu2_d.2.1, hu1_a.2.1, hc0.2.1]
        · simp [s_mid', apply, hce.2.1, Function.update_of_ne h2, Function.update_of_ne h1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.1, hu1_d.2.2.1, hu1_a.2.2.1, hc0.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.1, hu2_d.2.2.1, hu2_a.2.2.1, hc0.2.2.1]
        · simp [s_mid', apply, hce.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.1]
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.1, hu1_d.2.2.2.1, hu1_a.2.2.2.1, hc0.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.1, hu2_d.2.2.2.1, hu2_a.2.2.2.1, hc0.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.1]
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.1, hu1_d.2.2.2.2.1, hu1_a.2.2.2.2.1, hc0.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.1, hu2_d.2.2.2.2.1, hu2_a.2.2.2.2.1, hc0.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.1]
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hu1_a.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hu2_a.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.1, h1, h2, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.1]
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, h1, h2]) (by simp [spec])).1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.2.1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.2.2.1]
    · ext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.2.2.2.1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, h1, h2]) (by simp [spec])).2.1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, h1, h2]) (by simp [spec])).2.2]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.2.2.2.2.1]
    · funext u; by_cases h1 : u = w₁
      · subst h1; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu1_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu1_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases h2 : u = w₂
        · subst h2; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu2_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu2_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, h1, h2])).2.2.2.2.2.2.2.2.2.2]
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · exact hh
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.1
    · exact hm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.trans hR_end.1.1
    · exact hr.trans hrep_mid.symm
    · exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
  exact ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)),
         hu1_a.2.2.2.2.2.1.mpr (by simp [apply]), hu2_a.2.2.2.2.2.1.mpr (by simp [apply]), ⟨hst,
         fun u hu hua => by simp only [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hR_end.2.2.2.2.2.2.2.2.1 u hu hua,
         fun u _ _ hlm => Or.inl (hR_end.2.2.2.2.2.2.2.2.2.trans (hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm.trans hlm))⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩

/-- **Lemma C1 (`commute_spawn_past_block`)**: Commute `.spawnUnit slot t h anc` past clean block `L`
that never mentions `Sum.inr slot` and never moves/exhausts/exiles/uses-grants of `anc`! -/
theorem commute_spawn_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (slot : S) (t : T) (h : H) (anc : FUnit U S)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.spawnUnit slot t h anc))
    (hex_L : FullExec I (apply I s (.spawnUnit slot t h anc)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hnoS : ∀ a ∈ L, actMentionsW a (.inr slot) = false)
    (hnoAnc : ∀ a ∈ L, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) :
    ∃ s_mid', FullExec I s (L ++ [.spawnUnit slot t h anc]) s_mid' ∧
      SameExceptMoveRem (activeLastMoverFinset s_mid) s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s (.spawnUnit slot t h anc)) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  let spec : SpatialSkipSpec U S H T := { optSp := none, optReinf := some t, T_hide := {.inr slot}, optAnc := some anc, optVac := none, optMovedW := none }
  have hne_as : anc ≠ Sum.inr slot := fun hEq => hen_p.1 (hEq ▸ hen_p.2.2.2.2.1)
  have hinit : SpatialSkipRel spec s (apply I s (.spawnUnit slot t h anc)) := by
    refine ⟨⟨by simp [apply], by simp [apply], by simp [apply], by simp [apply]⟩,
            by simp [spec, apply]; rw [add_comm, Multiset.singleton_add, Multiset.cons_erase hen_p.2.1],
            ⟨by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply]⟩,
            fun u hu => ?_, fun u hu hna => ?_, ?_, ⟨hnost, fun u => if hEq : u = .inr slot then by subst hEq; simp [apply, FriendlyDurs.empty] else by simp [apply, Function.update_of_ne hEq, hnost u]⟩,
            (fun a0 hEq => by simp [spec] at hEq; subst hEq; exact ⟨by simp [spec, hne_as], hen_p.2.2.2.2.1⟩),
            ⟨fun u hu _ => by
              have hne : u ≠ .inr slot := by simpa [spec] using hu
              simp only [apply, Function.update_of_ne hne]; exact noteAction_fMoveRem_le s anc u,
             by simp only [apply, noteAction_lastMover_eq]⟩⟩
    · have hne : u ≠ .inr slot := by simpa [spec] using hu
      exact ⟨by simp [apply, hne], by simp [apply, Function.update_of_ne hne],
             by simp [apply, Function.update_of_ne hne], by simp [apply], by simp [apply],
             by simp [apply, hne], by simp [apply], by simp [apply, Function.update_of_ne hne],
             by simp [apply], by simp [apply, Function.update_of_ne hne], by simp [apply, Function.update_of_ne hne]⟩
    · have hna' : u ≠ anc := fun hEq => hna (congrArg some hEq.symm)
      exact ⟨by simp [apply, hna'], by simp [apply]; split_ifs <;> simp [Function.update_of_ne hna'],
             by simp [apply]; split_ifs <;> simp [Function.update_of_ne hna']⟩
    · intro u huT hua; have hEq : u = .inr slot := by simpa [spec] using huT
      subst hEq; exact False.elim (hen_p.1 hua)
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => by have hEq : u = .inr slot := (by simpa [spec] using hu); subst hEq; exact hnoS a ha,
     (fun a0 hEq => by simp [spec] at hEq; subst hEq; exact hnoAnc a ha), (fun _ h => by simp [spec] at h)⟩
  obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
  have huS_d := fullExec_unmentioned_unit_eq I (.inr slot) hnoS hex_d
  have huS_a := fullExec_unmentioned_unit_eq I (.inr slot) hnoS hex_L
  have hanc_d := fullExec_preserves_anchor I anc hen_p.2.2.2.2.1 hnoAnc hex_d
  have hanc_a := fullExec_preserves_anchor I anc (by simp [apply, hen_p.2.2.2.2.1]) hnoAnc hex_L
  have hprot := fullExec_occupied_hex_protected I (.inr slot) h (by simp [apply]) (by simp [apply])
    (fun u hu hne => by
      simp [apply, Finset.mem_insert, Function.update_of_ne hne] at hu ⊢
      have hu' : u ∈ s.fAlive := hu.resolve_left hne
      intro hEq; exact hen_p.2.2.1 (Or.inl ⟨u, hu', hEq⟩))
    (fun e hk => by simp [apply] at hk ⊢; intro hEq; exact hen_p.2.2.1 (Or.inr ⟨e, hk, hEq⟩))
    hnoS hex_L
  have hno_occ_end : ¬ isOccupied sd_end h := by
    rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
    · have hne : u ≠ .inr slot := fun hEq => hen_p.1 (huS_d.1.mp (hEq ▸ hua))
      have hu0 := hR_end.2.2.2.1 u (by simp [spec, hne])
      exact hprot.1 u (hu0.1.mpr hua) hne (hu0.2.1.trans hup)
    · exact hprot.2.1 e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.1.symm ▸ hep)
  have hce_end : canEnterHex (I.typeStats t) I.water sd_end.terrains sd_end.blockades h := by
    obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.1
    refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hprot.2.2.1 (by simp [apply, hb0]), hw0, fun τ hτ => ?_⟩
    exact ht0 τ (by simpa [apply] using hprot.2.2.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
  have hspawn_eq : (fStats I sd_end anc).spawn = (fStats I s anc).spawn := by
    unfold fStats effectiveFriendlyStats; rw [hanc_d.2.2.2.1]; simp [hanc_d.2.2.2.2.2.1]
  have hen_end : enabled I sd_end (.spawnUnit slot t h anc) :=
    ⟨fun h1 => hen_p.1 (huS_d.1.mp h1), by rw [hR_end.2.1]; exact Multiset.mem_add.mpr (Or.inr (Multiset.mem_singleton_self t)),
     hno_occ_end, hce_end, hanc_d.1, hanc_d.2.1 hen_p.2.2.2.2.2.1,
     by rw [hspawn_eq, hanc_d.2.2.1, hanc_d.2.2.2.2.2.2.1, hanc_d.2.2.2.2.2.2.2]; exact hen_p.2.2.2.2.2.2⟩
  let s_mid' := apply I sd_end (.spawnUnit slot t h anc)
  have hspawn_na : (fStats I (noteAction sd_end anc) anc).spawn = (fStats I (noteAction s anc) anc).spawn := by
    simp [fStats, effectiveFriendlyStats, hanc_d.2.2.2.1, hanc_d.2.2.2.2.2.1]
  have hpos_na : (noteAction sd_end anc).fPos anc = (noteAction s anc).fPos anc := by simp [hanc_d.2.2.1]
  have hlg_na : (noteAction sd_end anc).fLesserGrant anc = (noteAction s anc).fLesserGrant anc := by simp [hanc_d.2.2.2.2.2.2.1]
  have hfg_na : (noteAction sd_end anc).fFarGrant anc = (noteAction s anc).fFarGrant anc := by simp [hanc_d.2.2.2.2.2.2.2]
  have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
    apply fullTurnSt_eq_except_moveRem
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.1]
      · simp [s_mid', apply, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_d.2.2.2.1, huS_a.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_d.2.2.2.2.1, huS_a.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.1]
      · simp [s_mid', apply, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, Ne.symm hne_as, huS_d.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; simp [s_mid', apply, hanc_a.2.2.2.2.1]
        · simp [s_mid', apply, ha, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_d.2.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_d.2.2.2.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; rw [huS_a.2.2.2.2.2.2.2.2.2.2.1]; simp [s_mid', apply]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne_as), huS_d.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; rw [hanc_a.2.2.2.2.2.2.1]; simp only [s_mid', apply, hspawn_na, hpos_na, hlg_na]; split_ifs <;> simp [hlg_na]
        · have hv1 := (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).2.1
          simp [s_mid', apply]; split_ifs <;> simp [Function.update_of_ne ha, hv1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; rw [huS_a.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s_mid', apply]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne_as), huS_d.2.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; rw [hanc_a.2.2.2.2.2.2.2]; simp only [s_mid', apply, hspawn_na, hpos_na, hlg_na, hfg_na]; split_ifs <;> simp [hfg_na]
        · have hv1 := (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).2.2
          simp [s_mid', apply]; split_ifs <;> simp [Function.update_of_ne ha, hv1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2]
    · simp [s_mid', apply]; exact hR_end.2.2.1.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.1.2.2.1
    · simp [s_mid', apply]; rw [hR_end.2.1, add_comm, Multiset.singleton_add, Multiset.erase_cons_head]
    · simp [s_mid', apply]; exact hR_end.1.2.2.2
    · simp [s_mid', apply]; exact hR_end.1.1
    · simp [s_mid', apply]; exact hR_end.1.2.1
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
  refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), ⟨hst, fun u hu hua => ?_, fun u _ _ hlm => Or.inl ?_⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩
  · by_cases hEq : u = .inr slot
    · subst hEq; have hz := huS_a.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (by simp [apply]); rw [hz]; exact Nat.zero_le _
    · simp only [s_mid', apply, Function.update_of_ne hEq]
      by_cases hlm : sd_end.lastMover = some u
      · have hlm_mid : s_mid.lastMover = some u := hR_end.2.2.2.2.2.2.2.2.2.trans hlm
        have hz : s_mid.fMoveRem u = 0 := by
          unfold activeLastMoverFinset at hu; rw [hlm_mid] at hu; dsimp only at hu
          split_ifs at hu with hpos
          · simp at hu
          · omega
        rw [hz]; exact Nat.zero_le _
      · have hna_eq : (noteAction sd_end anc).fMoveRem u = sd_end.fMoveRem u :=
          (noteAction_preserves_moveRem_lastMover sd_end anc u hlm).1
        rw [hna_eq]; exact hR_end.2.2.2.2.2.2.2.2.1 u (by simp [spec, hEq]) hua
  · simp only [s_mid', apply, noteAction_lastMover_eq] at hlm
    exact hR_end.2.2.2.2.2.2.2.2.2.trans hlm

/-- **Lemma C2 (`commute_raiseZombie_past_block`)**: Commute `.castRaiseZombie anc slot h` past
clean block `L` that never mentions `Sum.inr slot` and never moves/exhausts/exiles/uses-grants of `anc`! -/
theorem commute_raiseZombie_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (anc : FUnit U S) (slot : S) (h : H)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castRaiseZombie anc slot h))
    (hex_L : FullExec I (apply I s (.castRaiseZombie anc slot h)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hrep0 : s.repeatActive = false)
    (hrep_mid : s_mid.repeatActive = false)
    (hnoS : ∀ a ∈ L, actMentionsW a (.inr slot) = false)
    (hnoAnc : ∀ a ∈ L, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false ∧ actUsesGrantOrBanner a anc = false) :
    ∃ s_mid', FullExec I s (L ++ [.castRaiseZombie anc slot h]) s_mid' ∧
      SameExceptMoveRem (activeLastMoverFinset s_mid) s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s (.castRaiseZombie anc slot h)) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  have hch_eq : ∀ (x : FullTurnSt U E S H T),
      (chargeSpell x .raise_zombie 0).fAlive = x.fAlive ∧ (chargeSpell x .raise_zombie 0).fPos = x.fPos ∧
      (chargeSpell x .raise_zombie 0).fType = x.fType ∧ (chargeSpell x .raise_zombie 0).fMoved = x.fMoved ∧
      (chargeSpell x .raise_zombie 0).fAttacked = x.fAttacked ∧ (chargeSpell x .raise_zombie 0).fExhausted = x.fExhausted ∧
      (chargeSpell x .raise_zombie 0).fSpawned = x.fSpawned ∧ (chargeSpell x .raise_zombie 0).fLastTarget = x.fLastTarget ∧
      (chargeSpell x .raise_zombie 0).fDur = x.fDur ∧ (chargeSpell x .raise_zombie 0).fSpawnGrant = x.fSpawnGrant ∧
      (chargeSpell x .raise_zombie 0).fLesserGrant = x.fLesserGrant ∧ (chargeSpell x .raise_zombie 0).fFarGrant = x.fFarGrant ∧
      (chargeSpell x .raise_zombie 0).fMoveRem = x.fMoveRem ∧ (chargeSpell x .raise_zombie 0).fFlurryRem = x.fFlurryRem ∧
      (chargeSpell x .raise_zombie 0).fStarRem = x.fStarRem ∧ (chargeSpell x .raise_zombie 0).lastMover = x.lastMover ∧
      (chargeSpell x .raise_zombie 0).reinf = x.reinf ∧ (chargeSpell x .raise_zombie 0).eFate = x.eFate ∧
      (chargeSpell x .raise_zombie 0).ePos = x.ePos ∧ (chargeSpell x .raise_zombie 0).eDmg = x.eDmg ∧
      (chargeSpell x .raise_zombie 0).eCrit = x.eCrit ∧ (chargeSpell x .raise_zombie 0).eForceBack = x.eForceBack ∧
      (chargeSpell x .raise_zombie 0).eAbsorb = x.eAbsorb ∧ (chargeSpell x .raise_zombie 0).eUndying = x.eUndying ∧
      (chargeSpell x .raise_zombie 0).eSoulCatcher = x.eSoulCatcher ∧ (chargeSpell x .raise_zombie 0).eTaunt = x.eTaunt ∧
      (chargeSpell x .raise_zombie 0).eSticky = x.eSticky ∧ (chargeSpell x .raise_zombie 0).eDur = x.eDur ∧
      (chargeSpell x .raise_zombie 0).terrains = x.terrains ∧ (chargeSpell x .raise_zombie 0).blockades = x.blockades ∧
      (chargeSpell x .raise_zombie 0).oppManaDrains = x.oppManaDrains ∧ (chargeSpell x .raise_zombie 0).necroWin = x.necroWin ∧
      (chargeSpell x .raise_zombie 0).souls = x.souls ∧ (chargeSpell x .raise_zombie 0).infMana = x.infMana := by
    intro x; unfold chargeSpell; split_ifs <;>
      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  let spec : SpatialSkipSpec U S H T := { optSp := some .raise_zombie, optReinf := none, T_hide := {.inr slot}, optAnc := some anc, optVac := none, optMovedW := none }
  have hne_as : anc ≠ Sum.inr slot := fun hEq => hen_p.1 (hEq ▸ hen_p.2.1)
  have hc0 := hch_eq s
  have hinit : SpatialSkipRel spec s (apply I s (.castRaiseZombie anc slot h)) := by
    refine ⟨by have h0 := skipSpellPay_init s .raise_zombie 0 hrep0 hen_p.2.2.2.2.2.2.2.1; unfold SkipSpellPay at h0 ⊢; simp [apply]; exact h0,
            by simp [spec, apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
            ⟨by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩,
            fun u hu => ?_, fun u hu hna => ?_, ?_, ⟨hnost, fun u => if hEq : u = .inr slot then by subst hEq; simp [apply, FriendlyDurs.empty] else by simp [apply, hc0.2.2.2.2.2.2.2.2.1, Function.update_of_ne hEq, hnost u]⟩,
            (fun a0 hEq => by simp [spec] at hEq; subst hEq; exact ⟨by simp [spec, hne_as], hen_p.2.1⟩),
            ⟨fun u hu _ => by
              have hne : u ≠ .inr slot := by simpa [spec] using hu
              simp only [apply, Function.update_of_ne hne]; exact (noteAction_fMoveRem_le _ anc u).trans (by rw [hc0.2.2.2.2.2.2.2.2.2.2.2.2.1]),
             by simp only [apply, noteAction_lastMover_eq, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]⟩⟩
    · have hne : u ≠ .inr slot := by simpa [spec] using hu
      exact ⟨by simp [apply, hc0.1, hne], by simp [apply, hc0.2.1, Function.update_of_ne hne],
             by simp [apply, hc0.2.2.1, Function.update_of_ne hne], by simp [apply, hc0.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.1, hne],
             by simp [apply, hc0.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.1, Function.update_of_ne hne],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.1], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne hne],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne hne]⟩
    · have hna' : u ≠ anc := fun hEq => hna (congrArg some hEq.symm)
      exact ⟨by simp [apply, hc0.2.2.2.2.2.2.1, hna'], by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.1],
             by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.1]; split_ifs <;> simp [Function.update_of_ne hna']⟩
    · intro u huT hua; have hEq : u = .inr slot := by simpa [spec] using huT
      subst hEq; exact False.elim (hen_p.1 hua)
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => by have hEq : u = .inr slot := (by simpa [spec] using hu); subst hEq; exact hnoS a ha,
     (fun a0 hEq => by simp [spec] at hEq; subst hEq; exact hnoAnc a ha), (fun _ h => by simp [spec] at h)⟩
  have hphi0 : 0 ≤ (apply I s (.castRaiseZombie anc slot h)).mana + ((apply I s (.castRaiseZombie anc slot h)).hand.card : ℤ) := by
    have h0 := canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2.2.2.2
    simp [apply]; exact h0
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
  have huS_d := fullExec_unmentioned_unit_eq I (.inr slot) hnoS hex_d
  have huS_a := fullExec_unmentioned_unit_eq I (.inr slot) hnoS hex_L
  have hanc_d := fullExec_preserves_anchor I anc hen_p.2.1 hnoAnc hex_d
  have hanc_a := fullExec_preserves_anchor I anc (by simp [apply, hc0.1, hen_p.2.1]) hnoAnc hex_L
  have hprot := fullExec_occupied_hex_protected I (.inr slot) h (by simp [apply]) (by simp [apply])
    (fun u hu hne => by
      simp [apply, hc0.1, hc0.2.1, Finset.mem_insert, Function.update_of_ne hne] at hu ⊢
      have hu' : u ∈ s.fAlive := hu.resolve_left hne
      intro hEq; exact hen_p.2.2.2.2.2.1 (Or.inl ⟨u, hu', hEq⟩))
    (fun e hk => by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] at hk ⊢; intro hEq; exact hen_p.2.2.2.2.2.1 (Or.inr ⟨e, hk, hEq⟩))
    hnoS hex_L
  have hno_occ_end : ¬ isOccupied sd_end h := by
    rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
    · have hne : u ≠ .inr slot := fun hEq => hen_p.1 (huS_d.1.mp (hEq ▸ hua))
      have hu0 := hR_end.2.2.2.1 u (by simp [spec, hne])
      exact hprot.1 u (hu0.1.mpr hua) hne (hu0.2.1.trans hup)
    · exact hprot.2.1 e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.1.symm ▸ hep)
  have hce_end : canEnterHex (I.typeStats I.zombieType) I.water sd_end.terrains sd_end.blockades h := by
    obtain ⟨hb0, hw0, ht0⟩ := hen_p.2.2.2.2.2.2.1
    refine ⟨hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1 ▸ hprot.2.2.1 (by simp [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hb0]), hw0, fun τ hτ => ?_⟩
    exact ht0 τ (by simpa [apply, hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] using hprot.2.2.2 τ (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm ▸ hτ))
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castRaiseZombie anc slot h) :=
    ⟨fun h1 => hen_p.1 (huS_d.1.mp h1), hanc_d.1, by unfold fIsMinion at *; rw [hanc_d.2.2.2.1]; exact hen_p.2.2.1,
     hanc_d.2.1 hen_p.2.2.2.1, by rw [hanc_d.2.2.1, hanc_d.2.2.2.2.2.2.2]; exact hen_p.2.2.2.2.1,
     hno_occ_end, hce_end, hpay⟩
  let s_mid' := apply I sd_end (.castRaiseZombie anc slot h)
  have hce := hch_eq sd_end
  have hpos_na : (noteAction (chargeSpell sd_end .raise_zombie 0) anc).fPos anc = (noteAction (chargeSpell s .raise_zombie 0) anc).fPos anc := by
    simp [hce.2.1, hc0.2.1, hanc_d.2.2.1]
  have hfg_na : (noteAction (chargeSpell sd_end .raise_zombie 0) anc).fFarGrant anc = (noteAction (chargeSpell s .raise_zombie 0) anc).fFarGrant anc := by
    simp [hce.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1, hanc_d.2.2.2.2.2.2.2]
  have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
    apply fullTurnSt_eq_except_moveRem
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.1]
      · simp [s_mid', apply, hce.1, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.1]
      · simp [s_mid', apply, hce.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.1]
      · simp [s_mid', apply, hce.2.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.1, huS_d.2.2.2.1, huS_a.2.2.2.1, hc0.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.2.1, huS_d.2.2.2.2.1, huS_a.2.2.2.2.1, hc0.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.1, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.1, Ne.symm hne_as, huS_d.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; simp [s_mid', apply, hanc_a.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.1, ha, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, huS_d.2.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1]
    · ext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, huS_d.2.2.2.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, huS_d.2.2.2.2.2.2.2.2.2.2.1, huS_a.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, hanc_d.2.2.2.2.2.2.1, hanc_a.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.1]
        · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.1, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; rw [huS_a.2.2.2.2.2.2.2.2.2.2.2.1]; simp [s_mid', apply]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne_as), hce.2.2.2.2.2.2.2.2.2.2.2.1, huS_d.2.2.2.2.2.2.2.2.2.2.2.1, hc0.2.2.2.2.2.2.2.2.2.2.2.1]
      · by_cases ha : u = anc
        · subst ha; rw [hanc_a.2.2.2.2.2.2.2]; simp only [s_mid', apply, hpos_na, hfg_na]; split_ifs <;> simp [hfg_na]
        · have hv1 := (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (fun h0 => ha (Option.some.inj h0).symm)).2.2
          simp [s_mid', apply]; split_ifs <;> simp [hce.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne ha, hv1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = .inr slot
      · subst hEq; simp [s_mid', apply, huS_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2]
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hh
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.1
    · simp [s_mid', apply]; exact hm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.trans hR_end.1.1
    · simp [s_mid', apply]; exact hr.trans hrep_mid.symm
    · simp [s_mid', apply]; exact hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.trans hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
  refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), ⟨hst, fun u hu hua => ?_, fun u _ _ hlm => Or.inl ?_⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩
  · by_cases hEq : u = .inr slot
    · subst hEq; have hz := huS_a.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (by simp [apply]); rw [hz]; exact Nat.zero_le _
    · simp only [s_mid', apply, Function.update_of_ne hEq]
      by_cases hlm : sd_end.lastMover = some u
      · have hlm_mid : s_mid.lastMover = some u := hR_end.2.2.2.2.2.2.2.2.2.trans hlm
        have hz : s_mid.fMoveRem u = 0 := by
          unfold activeLastMoverFinset at hu; rw [hlm_mid] at hu; dsimp only at hu
          split_ifs at hu with hpos
          · simp at hu
          · omega
        rw [hz]; exact Nat.zero_le _
      · have hlm_c : (chargeSpell sd_end .raise_zombie 0).lastMover ≠ some u := by rw [hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hlm
        have hna_eq : (noteAction (chargeSpell sd_end .raise_zombie 0) anc).fMoveRem u = sd_end.fMoveRem u :=
          ((noteAction_preserves_moveRem_lastMover (chargeSpell sd_end .raise_zombie 0) anc u hlm_c).1).trans (congrFun hce.2.2.2.2.2.2.2.2.2.2.2.2.1 u)
        rw [hna_eq]; exact hR_end.2.2.2.2.2.2.2.2.1 u (by simp [spec, hEq]) hua
  · simp only [s_mid', apply, noteAction_lastMover_eq, hce.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1] at hlm
    exact hR_end.2.2.2.2.2.2.2.2.2.trans hlm

/-- **Lemma C3 (`commute_move_past_block`)**: Commute non-combat `.move w h steps` past clean
block `L` when `s.lastMover ≠ some w`, `L` never mentions `w` and never targets `s.fPos w`, and
`w`'s walk path & non-sticky condition still hold at `s_mid`! -/
theorem commute_move_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S) (h : H) (steps : ℕ)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.move w h steps))
    (hex_L : FullExec I (apply I s (.move w h steps)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hlm0 : s.lastMover ≠ some w)
    (hnoM : ∀ a ∈ L, actMentionsW a w = false)
    (hnoH : ∀ a ∈ L, actTargetsHex a (s.fPos w) = false)
    (hwp_mid : WalkPath I.adj (fStats I s w) I.water s_mid.terrains s_mid.blockades (enemyHexes s_mid) steps (s.fPos w) h)
    (hns_mid : ∀ e, s_mid.eFate e = .keep → e ∈ s_mid.eSticky → I.adj (s.fPos w) (s_mid.ePos e) = false) :
    ∃ s_mid', FullExec I s (L ++ [.move w h steps]) s_mid' ∧
      SameExceptMoveRem (activeLastMoverFinset s_mid) s_mid s_mid' ∧
      (∀ L1 L2 sm1 sd1, L = L1 ++ L2 → FullExec I (apply I s (.move w h steps)) L1 sm1 → FullExec I s L1 sd1 → sd1.eFate = sm1.eFate) := by
  let spec : SpatialSkipSpec U S H T := { optSp := none, optReinf := none, T_hide := {w}, optAnc := none, optVac := some (s.fPos w), optMovedW := some (w, s.fMoveRem w - steps) }
  have hmr_w0 : (noteAction s w).fMoveRem w = s.fMoveRem w := (noteAction_preserves_moveRem_lastMover s w w hlm0).1
  have hinit : SpatialSkipRel spec s (apply I s (.move w h steps)) := by
    refine ⟨⟨by simp [apply], by simp [apply], by simp [apply], by simp [apply]⟩,
            by simp [spec, apply],
            ⟨by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply],
             by simp [apply], by simp [apply], by simp [apply], by simp [apply]⟩,
            fun u hu => ?_, fun _ _ _ => ⟨by simp [apply], by simp [apply], by simp [apply]⟩,
            fun u huT _ => by have hEq : u = w := (by simpa [spec] using huT); subst hEq; exact Or.inr rfl,
            ⟨hnost, fun u => by simp [apply, hnost u]⟩, (fun _ h => by simp [spec] at h),
            ⟨by simp [spec], by simp [apply, hen_p.1], hlm0,
             fun u hu _ => by
               have hne : u ≠ w := by simpa [spec] using hu
               simp only [apply, Function.update_of_ne hne]; exact noteAction_fMoveRem_le s w u,
             fun u hu hua hdl => by
               have hne : u ≠ w := by simpa [spec] using hu
               have hua' : u ∈ s.fAlive := by simpa [apply] using hua
               right; simp only [apply, Function.update_of_ne hne]; unfold noteAction; rw [hdl]; dsimp only
               have hc : u ≠ w ∧ u ∈ s.fAlive := ⟨hne, hua'⟩; simp [hc.1, hc.2],
             fun _ => by simp [apply, hmr_w0],
             fun hne => False.elim (hne (by simp [apply]))⟩⟩
    have hne : u ≠ w := by simpa [spec] using hu
    exact ⟨by simp [apply], by simp [apply, Function.update_of_ne hne], by simp [apply],
           by simp [apply, hne], by simp [apply], by simp [apply], by simp [apply],
           by simp [apply], by simp [apply], by simp [apply], by simp [apply]⟩
  have hcl : ∀ a ∈ L, SpatialActClean spec a := fun a ha =>
    ⟨(hclean a ha).1, (hclean a ha).2.1, (hclean a ha).2.2,
     fun u hu => by have hEq : u = w := (by simpa [spec] using hu); subst hEq; exact hnoM a ha,
     (fun _ h => by simp [spec] at h), (fun h' hEq => by simp [spec] at hEq; subst hEq; exact hnoH a ha)⟩
  obtain ⟨sd_end, hex_d, hR_end⟩ := fullExec_lift_spatialSkipRel I spec hinit hcl hex_L
  have hu_d := fullExec_unmentioned_unit_eq I w hnoM hex_d
  have hu_a := fullExec_unmentioned_unit_eq I w hnoM hex_L
  have hpr_d := (fullExec_preserves_unit I w hex_d).2.2 hen_p.1 hnoM
  have hmr_d : sd_end.fMoveRem w = s.fMoveRem w := (hpr_d.2.2.2.2.2.2.2.2 hlm0).1
  have hlm_d : sd_end.lastMover ≠ some w := (hpr_d.2.2.2.2.2.2.2.2 hlm0).2
  have hprot := fullExec_occupied_hex_protected I w h (by simp [apply, hen_p.1]) (by simp [apply])
    (fun u hu hne => by simp [apply, Function.update_of_ne hne] at hu ⊢; intro hEq; exact hen_p.2.2.2.2.2.2.2 (Or.inl ⟨u, hu, hEq⟩))
    (fun e hk => by simp [apply] at hk ⊢; intro hEq; exact hen_p.2.2.2.2.2.2.2 (Or.inr ⟨e, hk, hEq⟩))
    hnoM hex_L
  have hno_occ_end : ¬ isOccupied sd_end h := by
    rintro (⟨u, hua, hup⟩ | ⟨e, hef, hep⟩)
    · by_cases hEq : u = w
      · subst u; exact hen_p.2.2.2.2.2.2.2 (Or.inl ⟨w, hen_p.1, hu_d.2.1.symm.trans hup⟩)
      · have hu0 := hR_end.2.2.2.1 u (by simp [spec, hEq])
        exact hprot.1 u (hu0.1.mpr hua) hEq (hu0.2.1.trans hup)
    · exact hprot.2.1 e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.1.symm ▸ hep)
  have hfs_w : fStats I sd_end w = fStats I s w := by
    unfold fStats; rw [hu_d.2.2.1, hu_d.2.2.2.2.2.2.2.2.1]; simp [hu_d.2.2.2.2.2.2.2.2.2.1]
  have hEh_eq : enemyHexes sd_end = enemyHexes s_mid := by
    unfold enemyHexes livingEnemies; rw [hR_end.2.2.1.1, hR_end.2.2.1.2.1]
  have hen_end : enabled I sd_end (.move w h steps) := by
    refine ⟨hu_d.1.mpr hen_p.1, fun h1 => hen_p.2.1 (hu_d.2.2.2.2.2.1.mp h1),
            fun h1 => hen_p.2.2.1 (hu_d.2.2.2.2.1.mp h1), fun h1 => hen_p.2.2.2.1 (hu_d.2.2.2.2.2.2.1.mp h1),
            ?_, hmr_d.symm ▸ hen_p.2.2.2.2.2.1,
            by rw [hfs_w, hu_d.2.1, ← hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1, ← hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1, hEh_eq]; exact hwp_mid,
            hno_occ_end⟩
    rintro ⟨_, e, hef, hst_e, hadj⟩
    have h1 := hns_mid e (hR_end.2.2.1.1.symm ▸ hef) (hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm ▸ hst_e)
    rw [hu_d.2.1, ← hR_end.2.2.1.2.1] at hadj; rw [hadj] at h1; cases h1
  let s_mid' := apply I sd_end (.move w h steps)
  have hst : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
    apply fullTurnSt_eq_except_moveRem
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.1, hu_a.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_a.2.1]
      · simp [s_mid', apply, Function.update_of_ne hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.1, hu_a.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.1]
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_a.2.2.2.1]
      · simp [s_mid', apply, hEq, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.1]
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.1, hu_a.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.1]
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.1, hu_a.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.1]
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.1]
    · ext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.2.1 u (by simp [spec, hEq]) (by simp [spec])).2.2]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.1]
    · funext u; by_cases hEq : u = w
      · subst hEq; simp [s_mid', apply, hu_d.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hu_a.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp [s_mid', apply, (hR_end.2.2.2.1 u (by simp [spec, hEq])).2.2.2.2.2.2.2.2.2.2]
    · simp [s_mid', apply]; exact hR_end.2.2.1.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.symm
    · simp [s_mid', apply]; exact hR_end.1.2.2.1
    · simp [s_mid', apply]; exact hR_end.2.1
    · simp [s_mid', apply]; exact hR_end.1.2.2.2
    · simp [s_mid', apply]; exact hR_end.1.1
    · simp [s_mid', apply]; exact hR_end.1.2.1
    · simp [s_mid', apply]; exact hR_end.2.2.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.symm
  obtain ⟨_, _, _, hle, hlm_u, hrem, hneq⟩ := hR_end.2.2.2.2.2.2.2.2
  refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), ⟨hst, fun u hu hua => ?_, fun u _ _ hlm => ?_⟩, fun L1 L2 sm1 sd1 hEq h1 h2 => by
      obtain ⟨sd1', hex1, hR1⟩ := fullExec_lift_spatialSkipRel I spec hinit (fun a ha => hcl a (hEq ▸ List.mem_append_left _ ha)) h1
      rw [fullExec_det h2 hex1, hR1.2.2.1.1]⟩
  · by_cases hEq : u = w
    · subst u
      have hmr_e : s_mid'.fMoveRem w = s.fMoveRem w - steps := by
        simp only [s_mid', apply, Function.update_self]
        rw [(noteAction_preserves_moveRem_lastMover sd_end w w hlm_d).1, hmr_d]
      rw [hmr_e]
      by_cases hlm_m : s_mid.lastMover = some w
      · exact hrem hlm_m
      · rw [(hneq hlm_m).1]; exact Nat.zero_le _
    · simp only [s_mid', apply, Function.update_of_ne hEq]
      by_cases hdl : sd_end.lastMover = some u
      · rcases hlm_u u (by simp [spec, hEq]) hua hdl with hal | hz
        · have hz' : s_mid.fMoveRem u = 0 := by
            unfold activeLastMoverFinset at hu; rw [hal] at hu; dsimp only at hu
            split_ifs at hu with hpos
            · simp at hu
            · omega
          rw [hz']; exact Nat.zero_le _
        · rw [hz]; exact Nat.zero_le _
      · rw [(noteAction_preserves_moveRem_lastMover sd_end w u hdl).1]
        exact hle u (by simp [spec, hEq]) hua
  · simp only [s_mid', apply] at hlm
    have hEq : w = u := Option.some.inj hlm
    subst hEq
    by_cases hlm_m : s_mid.lastMover = some w
    · exact Or.inl hlm_m
    · exact Or.inr (hneq hlm_m).1


-- =========================================================================
-- SECTION 8: STAGE-3 COMBAT SPELLS COMMUTATION (LEMMAS D1 & D2)
-- =========================================================================

theorem fullExec_no_repeat_preserves_repeatActive_false {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hr0 : s₁.repeatActive = false)
    (hnoR : ∀ a ∈ ls, a ≠ .castRepeat)
    (hex : FullExec I s₁ ls s₂) : s₂.repeatActive = false := by
  have hstep : ∀ (x : FullTurnSt U E S H T) (a : FullAct U E S H T),
      x.repeatActive = false → a ≠ .castRepeat → (apply I x a).repeatActive = false := by
    intro x a hx hnr
    have hch : ∀ sp wc, (chargeSpell x sp wc).repeatActive = false := by
      intro sp wc; unfold chargeSpell; split_ifs <;> simp [hx]
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).repeatActive = s0.repeatActive := by
      intro s0 e; unfold applyKillCore; split_ifs <;> rfl
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).repeatActive = s0.repeatActive := by
      intro s0 e; unfold applyKillEnemy; dsimp only; split_ifs <;> first | rfl | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).repeatActive = s0.repeatActive := by
      intro s0 e d; unfold applyDirectDmg; dsimp only; split_ifs <;> first | rfl | exact hke _ e
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').repeatActive = s0.repeatActive := by
      intro s0 e p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | rfl | exact hdm _ e _ | exact hke _ e
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, (applyCombatStrike I s0 u e d isSt).repeatActive = s0.repeatActive := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; simp
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact (hdm _ e _).trans (noteAction_repeatActive _ _)
        · simp only [↓reduceIte]; exact (hun _ e _).trans (noteAction_repeatActive _ _)
    cases a with
    | castRepeat => exact False.elim (hnr rfl)
    | move _ _ _ | spawnUnit _ _ _ _ => simp [apply, hx]
    | moveCycle _ _ | exile _ | discard _ => exact hx
    | attack _ _ _ => simp only [apply]; split_ifs <;> simp [hcs, hx]
    | castCleave _ _ | castSunder _ _ | castIntoTheVoid _ _ | castUnholyMight _ _ => simp [apply, hcs, hch]
    | castFester _ | castDismember _ | castWildCardDmg _ => simp [apply, hdm, hch]
    | castUnsummon _ | castWildCardUnsummon _ => simp [apply, hun, hch]
    | castTrap _ _ => simp only [apply]; split_ifs <;> simp [hdm, hch]
    | castRaiseZombie _ _ _ | castTerrain _ _ _ | castTerraformFriendly _ _ _ => simp [apply, hch]
    | _ => simp [apply, hch]
  induction hex with
  | nil _ => exact hr0
  | cons _ _ ih =>
    exact ih (hstep _ _ hr0 (hnoR _ List.mem_cons_self)) (fun z hz => hnoR z (List.mem_cons_of_mem _ hz))

/-- Whether operational action `a` reads or modifies enemy `e`'s state (`eFate`, `ePos`, `eDmg`, `eDur`, `eSticky`, `eTaunt`, etc.). -/
def actTouchesEnemy {U E S H T : Type} [DecidableEq E] (a : FullAct U E S H T) (e : E) : Bool :=
  match a with
  | .attack _ e' _ | .castFester e' | .castDismember e' | .castUnsummon e'
  | .castCriticalHit e' | .castCleave _ e' | .castSunder _ e'
  | .castIntoTheVoid _ e' | .castUnholyMight _ e'
  | .castStumble e' _ | .castDoubleStumble e' _ | .castForceBack e' _
  | .castWildCardDmg e' | .castWildCardUnsummon e' | .castWildCardMove e' _
  | .castTrap e' _ | .castImpendingDoom e'
  | .castTerraformEnemy _ e' _
  | .castWeaken e' | .castNerf e' | .castRayOfEnfeeblement e'
  | .castFreezeRay e' | .castLumbering e' | .castShackle e' | .castWingClip e' => decide (e' = e)
  | _ => false

theorem fullExec_unmentioned_enemy_eq {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hnoE : ∀ a ∈ ls, actTouchesEnemy a e = false)
    (hex : FullExec I sa ls sb) :
    sb.eFate e = sa.eFate e ∧ sb.ePos e = sa.ePos e ∧ sb.eDmg e = sa.eDmg e ∧
    sb.eDur e = sa.eDur e ∧ (e ∈ sb.eSticky ↔ e ∈ sa.eSticky) ∧ (e ∈ sb.eTaunt ↔ e ∈ sa.eTaunt) := by
  have hstep : ∀ (x : FullTurnSt U E S H T) (a : FullAct U E S H T),
      actTouchesEnemy a e = false →
      (apply I x a).eFate e = x.eFate e ∧ (apply I x a).ePos e = x.ePos e ∧
      (apply I x a).eDmg e = x.eDmg e ∧ (apply I x a).eDur e = x.eDur e ∧
      (e ∈ (apply I x a).eSticky ↔ e ∈ x.eSticky) ∧ (e ∈ (apply I x a).eTaunt ↔ e ∈ x.eTaunt) := by
    intro x a hne
    have hch : ∀ sp wc, (chargeSpell x sp wc).eFate e = x.eFate e ∧ (chargeSpell x sp wc).ePos e = x.ePos e ∧
        (chargeSpell x sp wc).eDmg e = x.eDmg e ∧ (chargeSpell x sp wc).eDur e = x.eDur e ∧
        (e ∈ (chargeSpell x sp wc).eSticky ↔ e ∈ x.eSticky) ∧ (e ∈ (chargeSpell x sp wc).eTaunt ↔ e ∈ x.eTaunt) := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e', e' ≠ e →
        (applyKillCore I s0 e').eFate e = s0.eFate e ∧ (applyKillCore I s0 e').ePos e = s0.ePos e ∧
        (applyKillCore I s0 e').eDmg e = s0.eDmg e ∧ (applyKillCore I s0 e').eDur e = s0.eDur e ∧
        (e ∈ (applyKillCore I s0 e').eSticky ↔ e ∈ s0.eSticky) ∧ (e ∈ (applyKillCore I s0 e').eTaunt ↔ e ∈ s0.eTaunt) := by
      intro s0 e' hne'; unfold applyKillCore; split_ifs
      · exact ⟨rfl, rfl, Function.update_of_ne (Ne.symm hne') _ _, rfl,
               by simp [Finset.mem_erase, Ne.symm hne'], by simp [Finset.mem_erase, Ne.symm hne']⟩
      · exact ⟨Function.update_of_ne (Ne.symm hne') _ _, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e', e' ≠ e →
        (applyKillEnemy I s0 e').eFate e = s0.eFate e ∧ (applyKillEnemy I s0 e').ePos e = s0.ePos e ∧
        (applyKillEnemy I s0 e').eDmg e = s0.eDmg e ∧ (applyKillEnemy I s0 e').eDur e = s0.eDur e ∧
        (e ∈ (applyKillEnemy I s0 e').eSticky ↔ e ∈ s0.eSticky) ∧ (e ∈ (applyKillEnemy I s0 e').eTaunt ↔ e ∈ s0.eTaunt) := by
      intro s0 e' hne'; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨Function.update_of_ne (Ne.symm hne') _ _, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
      · simpa [Function.update_of_ne (Ne.symm hne')] using
          hkc { s0 with eSoulCatcher := s0.eSoulCatcher.erase e', eDur := Function.update s0.eDur e' { s0.eDur e' with impendingDoom := false } } e' hne'
      · exact ⟨Function.update_of_ne (Ne.symm hne') _ _, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
      · exact hkc s0 e' hne'
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e' d, e' ≠ e →
        (applyDirectDmg I s0 e' d).eFate e = s0.eFate e ∧ (applyDirectDmg I s0 e' d).ePos e = s0.ePos e ∧
        (applyDirectDmg I s0 e' d).eDmg e = s0.eDmg e ∧ (applyDirectDmg I s0 e' d).eDur e = s0.eDur e ∧
        (e ∈ (applyDirectDmg I s0 e' d).eSticky ↔ e ∈ s0.eSticky) ∧ (e ∈ (applyDirectDmg I s0 e' d).eTaunt ↔ e ∈ s0.eTaunt) := by
      intro s0 e' d hne'; unfold applyDirectDmg; dsimp only; split_ifs
      · simpa [Function.update_of_ne (Ne.symm hne')] using
          hke { s0 with eDmg := Function.update s0.eDmg e' (s0.eDmg e' + d) } e' hne'
      · exact ⟨rfl, rfl, Function.update_of_ne (Ne.symm hne') _ _, rfl, Iff.rfl, Iff.rfl⟩
    have hun : ∀ (s0 : FullTurnSt U E S H T) e' p', e' ≠ e →
        (applyUnsummonEnemy I s0 e' p').eFate e = s0.eFate e ∧ (applyUnsummonEnemy I s0 e' p').ePos e = s0.ePos e ∧
        (applyUnsummonEnemy I s0 e' p').eDmg e = s0.eDmg e ∧ (applyUnsummonEnemy I s0 e' p').eDur e = s0.eDur e ∧
        (e ∈ (applyUnsummonEnemy I s0 e' p').eSticky ↔ e ∈ s0.eSticky) ∧ (e ∈ (applyUnsummonEnemy I s0 e' p').eTaunt ↔ e ∈ s0.eTaunt) := by
      intro s0 e' p' hne'; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm s0 e' (max 1 p') hne'
      · exact ⟨rfl, rfl, Function.update_of_ne (Ne.symm hne') _ _, rfl, Iff.rfl, Iff.rfl⟩
      · simpa [Function.update_of_ne (Ne.symm hne')] using
          hke { s0 with eDur := Function.update s0.eDur e' { s0.eDur e' with impendingDoom := false } } e' hne'
      · exact ⟨Function.update_of_ne (Ne.symm hne') _ _, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e' d isSt, e' ≠ e →
        (applyCombatStrike I s0 u e' d isSt).eFate e = s0.eFate e ∧ (applyCombatStrike I s0 u e' d isSt).ePos e = s0.ePos e ∧
        (applyCombatStrike I s0 u e' d isSt).eDmg e = s0.eDmg e ∧ (applyCombatStrike I s0 u e' d isSt).eDur e = s0.eDur e ∧
        (e ∈ (applyCombatStrike I s0 u e' d isSt).eSticky ↔ e ∈ s0.eSticky) ∧ (e ∈ (applyCombatStrike I s0 u e' d isSt).eTaunt ↔ e ∈ s0.eTaunt) := by
      intro s0 u e' d isSt hne'; unfold applyCombatStrike; dsimp only
      by_cases hA : e' ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; simp
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; simpa using hdm _ e' _ hne'
        · simp only [↓reduceIte]; simpa using hun _ e' _ hne'
    cases a with
    | attack u e' fa =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]; split_ifs <;> exact hcs _ u e' _ _ hne'
    | castCleave u e' | castSunder u e' | castIntoTheVoid u e' | castUnholyMight u e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]
      exact ⟨(hcs _ u e' _ _ hne').1.trans (hch _ _).1, (hcs _ u e' _ _ hne').2.1.trans (hch _ _).2.1,
             (hcs _ u e' _ _ hne').2.2.1.trans (hch _ _).2.2.1, (hcs _ u e' _ _ hne').2.2.2.1.trans (hch _ _).2.2.2.1,
             (hcs _ u e' _ _ hne').2.2.2.2.1.trans (hch _ _).2.2.2.2.1, (hcs _ u e' _ _ hne').2.2.2.2.2.trans (hch _ _).2.2.2.2.2⟩
    | castFester e' | castDismember e' | castWildCardDmg e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]
      exact ⟨(hdm _ e' _ hne').1.trans (hch _ _).1, (hdm _ e' _ hne').2.1.trans (hch _ _).2.1,
             (hdm _ e' _ hne').2.2.1.trans (hch _ _).2.2.1, (hdm _ e' _ hne').2.2.2.1.trans (hch _ _).2.2.2.1,
             (hdm _ e' _ hne').2.2.2.2.1.trans (hch _ _).2.2.2.2.1, (hdm _ e' _ hne').2.2.2.2.2.trans (hch _ _).2.2.2.2.2⟩
    | castUnsummon e' | castWildCardUnsummon e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]
      exact ⟨(hun _ e' _ hne').1.trans (hch _ _).1, (hun _ e' _ hne').2.1.trans (hch _ _).2.1,
             (hun _ e' _ hne').2.2.1.trans (hch _ _).2.2.1, (hun _ e' _ hne').2.2.2.1.trans (hch _ _).2.2.2.1,
             (hun _ e' _ hne').2.2.2.2.1.trans (hch _ _).2.2.2.2.1, (hun _ e' _ hne').2.2.2.2.2.trans (hch _ _).2.2.2.2.2⟩
    | castTrap e' _ =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have c := hch .trap (I.typeStats (I.eType e')).ward
      have h1 := hdm (chargeSpell x .trap (I.typeStats (I.eType e')).ward) e' 1 hne'
      simp only [apply]; split_ifs
      · exact ⟨h1.1.trans c.1, by simp [Function.update_of_ne (Ne.symm hne'), h1.2.1, c.2.1],
               h1.2.2.1.trans c.2.2.1, h1.2.2.2.1.trans c.2.2.2.1, h1.2.2.2.2.1.trans c.2.2.2.2.1, h1.2.2.2.2.2.trans c.2.2.2.2.2⟩
      · exact ⟨h1.1.trans c.1, h1.2.1.trans c.2.1, h1.2.2.1.trans c.2.2.1, h1.2.2.2.1.trans c.2.2.2.1,
               h1.2.2.2.2.1.trans c.2.2.2.2.1, h1.2.2.2.2.2.trans c.2.2.2.2.2⟩
    | castStumble e' _ | castDoubleStumble e' _ | castForceBack e' _ | castWildCardMove e' _ =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]
      exact ⟨(hch _ _).1, by simp [Function.update_of_ne (Ne.symm hne'), (hch _ _).2.1],
             (hch _ _).2.2.1, (hch _ _).2.2.2.1, (hch _ _).2.2.2.2.1, (hch _ _).2.2.2.2.2⟩
    | castImpendingDoom e' | castWeaken e' | castNerf e' | castRayOfEnfeeblement e'
    | castFreezeRay e' | castLumbering e' | castShackle e' | castWingClip e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      simp only [apply]
      exact ⟨(hch _ _).1, (hch _ _).2.1, (hch _ _).2.2.1,
             by simp [Function.update_of_ne (Ne.symm hne'), (hch _ _).2.2.2.1],
             (hch _ _).2.2.2.2.1, (hch _ _).2.2.2.2.2⟩
    | move _ _ _ | spawnUnit _ _ _ _ => simp [apply]
    | moveCycle _ _ | exile _ | discard _ => exact ⟨rfl, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
    | castRaiseZombie _ _ _ | castTerrain _ _ _ | castTerraformFriendly _ _ _ =>
      simp only [apply, noteAction_eFate, noteAction_ePos, noteAction_eDmg, noteAction_eDur, noteAction_eSticky, noteAction_eTaunt]
      exact hch _ _
    | _ => simp only [apply]; exact hch _ _
  induction hex with
  | nil _ => exact ⟨rfl, rfl, rfl, rfl, Iff.rfl, Iff.rfl⟩
  | @cons x _ a _ _ _ ih =>
    have h1 := hstep x a (hnoE a List.mem_cons_self)
    have h2 := ih (fun z hz => hnoE z (List.mem_cons_of_mem _ hz))
    exact ⟨h2.1.trans h1.1, h2.2.1.trans h1.2.1, h2.2.2.1.trans h1.2.2.1, h2.2.2.2.1.trans h1.2.2.2.1,
           h2.2.2.2.2.1.trans h1.2.2.2.2.1, h2.2.2.2.2.2.trans h1.2.2.2.2.2⟩

/-- Anchor alive + position + unexhausted preservation (weaker than `fullExec_preserves_anchor`:
does NOT require `actUsesGrantOrBanner = false`, ideal for friendly-anchored terrains!). -/
theorem fullExec_preserves_alive_pos_unexh {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (anc : FUnit U S)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (ha0 : anc ∈ sa.fAlive)
    (hnoA : ∀ a ∈ ls, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false)
    (hex : FullExec I sa ls sb) :
    anc ∈ sb.fAlive ∧ (anc ∉ sa.fExhausted → anc ∉ sb.fExhausted) ∧ sb.fPos anc = sa.fPos anc := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      anc ∈ x.fAlive → actMovesW a anc = false → actExhaustsOrExiles a anc = false → enabled I x a →
      anc ∈ (apply I x a).fAlive ∧ (anc ∉ x.fExhausted → anc ∉ (apply I x a).fExhausted) ∧ (apply I x a).fPos anc = x.fPos anc := by
    intro x a hxa hnm hne hen
    have hch : ∀ sp wc, (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fExhausted = x.fExhausted ∧ (chargeSpell x sp wc).fPos = x.fPos := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillCore I s0 e).fAlive = s0.fAlive ∧ (applyKillCore I s0 e).fExhausted = s0.fExhausted ∧ (applyKillCore I s0 e).fPos = s0.fPos :=
      fun s0 e => by unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, (applyKillEnemy I s0 e).fAlive = s0.fAlive ∧ (applyKillEnemy I s0 e).fExhausted = s0.fExhausted ∧ (applyKillEnemy I s0 e).fPos = s0.fPos :=
      fun s0 e => by unfold applyKillEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl⟩ | exact hkc _ e
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, (applyDirectDmg I s0 e d).fAlive = s0.fAlive ∧ (applyDirectDmg I s0 e d).fExhausted = s0.fExhausted ∧ (applyDirectDmg I s0 e d).fPos = s0.fPos :=
      fun s0 e d => by unfold applyDirectDmg; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl⟩ | exact hke _ e
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', (applyUnsummonEnemy I s0 e p').fAlive = s0.fAlive ∧ (applyUnsummonEnemy I s0 e p').fExhausted = s0.fExhausted ∧ (applyUnsummonEnemy I s0 e p').fPos = s0.fPos :=
      fun s0 e p' => by unfold applyUnsummonEnemy; dsimp only; split_ifs <;> first | exact ⟨rfl, rfl, rfl⟩ | exact hdm _ e _ | exact hke _ e
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, (applyCombatStrike I s0 u e d isSt).fAlive = s0.fAlive ∧ (applyCombatStrike I s0 u e d isSt).fExhausted = s0.fExhausted ∧ (applyCombatStrike I s0 u e d isSt).fPos = s0.fPos := by
      intro s0 u e d isSt; unfold applyCombatStrike; dsimp only
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; simp
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨(hdm _ e _).1.trans (noteAction_fAlive _ _), (hdm _ e _).2.1.trans (noteAction_fExhausted _ _), (hdm _ e _).2.2.trans (noteAction_fPos _ _)⟩
        · simp only [↓reduceIte]; exact ⟨(hun _ e _).1.trans (noteAction_fAlive _ _), (hun _ e _).2.1.trans (noteAction_fExhausted _ _), (hun _ e _).2.2.trans (noteAction_fPos _ _)⟩
    cases a with
    | move u _ _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actMovesW] at hnm
      exact ⟨by simp [apply, hxa], by simp [apply], by simp [apply, Function.update_of_ne (Ne.symm hne')]⟩
    | moveCycle M _ =>
      have hnm' : anc ∉ M := fun hIn => by simp [actMovesW, hIn] at hnm
      exact ⟨hxa, id, by simp [apply, hnm']⟩
    | attack u e fa =>
      simp only [apply]; split_ifs <;> exact ⟨(hcs _ u e _ _).1.symm ▸ hxa, fun h => (hcs _ u e _ _).2.1.symm ▸ h, congrFun (hcs _ u e _ _).2.2 anc⟩
    | exile u =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      exact ⟨Finset.mem_erase.mpr ⟨Ne.symm hne', hxa⟩, id, rfl⟩
    | spawnUnit slot _ _ _ =>
      have hns : Sum.inr slot ≠ anc := fun hEq => hen.1 (hEq ▸ hxa)
      exact ⟨by simp [apply, hxa], fun h => by simp [apply, Ne.symm hns, h], by simp [apply, Function.update_of_ne (Ne.symm hns)]⟩
    | castRaiseZombie _ slot _ =>
      have hns : Sum.inr slot ≠ anc := fun hEq => hen.1 (hEq ▸ hxa)
      have c := hch .raise_zombie 0
      exact ⟨by simp [apply, c.1, hxa], fun h => by simp [apply, c.2.1, Ne.symm hns, h], by simp [apply, c.2.2, Function.update_of_ne (Ne.symm hns)]⟩
    | castReposition u _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      have c := hch .reposition 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne', h], by simp [apply, c.2.2, Function.update_of_ne (Ne.symm hne')]⟩
    | castRetreat u _ =>
      have hne' : u ≠ anc := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hne
      have c := hch .retreat 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne', h], by simp [apply, c.2.2, Function.update_of_ne (Ne.symm hne')]⟩
    | castPortal u₁ u₂ =>
      have hne' : u₁ ≠ anc ∧ u₂ ≠ anc := by simp [actExhaustsOrExiles] at hne; exact hne
      have c := hch .portal 0
      exact ⟨c.1.symm ▸ hxa, fun h => by simp [apply, c.2.1, Ne.symm hne'.1, Ne.symm hne'.2, h],
             by simp [apply, c.2.2, Function.update_of_ne (Ne.symm hne'.2), Function.update_of_ne (Ne.symm hne'.1)]⟩
    | castCleave u e | castSunder u e | castIntoTheVoid u e | castUnholyMight u e =>
      simp only [apply]
      exact ⟨((hcs _ u e _ _).1.trans (hch _ _).1).symm ▸ hxa, fun h => ((hcs _ u e _ _).2.1.trans (hch _ _).2.1).symm ▸ h,
             (congrFun (hcs _ u e _ _).2.2 anc).trans (congrFun (hch _ _).2.2 anc)⟩
    | castFester e | castDismember e | castWildCardDmg e =>
      simp only [apply]
      exact ⟨((hdm _ e _).1.trans (hch _ _).1).symm ▸ hxa, fun h => ((hdm _ e _).2.1.trans (hch _ _).2.1).symm ▸ h,
             (congrFun (hdm _ e _).2.2 anc).trans (congrFun (hch _ _).2.2 anc)⟩
    | castUnsummon e | castWildCardUnsummon e =>
      simp only [apply]
      exact ⟨((hun _ e _).1.trans (hch _ _).1).symm ▸ hxa, fun h => ((hun _ e _).2.1.trans (hch _ _).2.1).symm ▸ h,
             (congrFun (hun _ e _).2.2 anc).trans (congrFun (hch _ _).2.2 anc)⟩
    | castTrap e _ =>
      have c := hch .trap (I.typeStats (I.eType e)).ward
      simp only [apply]; split_ifs <;>
        exact ⟨((hdm _ e 1).1.trans c.1).symm ▸ hxa, fun h => ((hdm _ e 1).2.1.trans c.2.1).symm ▸ h,
               (congrFun (hdm _ e 1).2.2 anc).trans (congrFun c.2.2 anc)⟩
    | castTerrain _ _ _ | castTerraformFriendly _ _ _ =>
      simp only [apply, noteAction_fAlive, noteAction_fExhausted, noteAction_fPos]
      exact ⟨(hch _ _).1.symm ▸ hxa, fun h => (hch _ _).2.1.symm ▸ h, congrFun (hch _ _).2.2 anc⟩
    | discard _ => exact ⟨hxa, id, rfl⟩
    | _ => simp only [apply]; exact ⟨(hch _ _).1.symm ▸ hxa, fun h => (hch _ _).2.1.symm ▸ h, congrFun (hch _ _).2.2 anc⟩
  induction hex with
  | nil _ => exact ⟨ha0, id, rfl⟩
  | cons hen _ ih =>
    have h1 := hstep ha0 (hnoA _ List.mem_cons_self).1 (hnoA _ List.mem_cons_self).2 hen
    have h2 := ih h1.1 (fun z hz => hnoA z (List.mem_cons_of_mem _ hz))
    exact ⟨h2.1, fun h => h2.2.1 (h1.2.1 h), h2.2.2.trans h1.2.2⟩

/-- Any `FullExec` that neither targets `h` nor touches terrains preserves `isEmptyPlain I s h`! -/
theorem fullExec_untargeted_emptyPlain_preserved {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (h : H)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hemp0 : isEmptyPlain I sa h)
    (hnoH : ∀ a ∈ ls, actTargetsHex a h = false)
    (hnoT : ∀ a ∈ ls, ∀ τ', actTouchesTerrain a τ' = false)
    (hex : FullExec I sa ls sb) :
    isEmptyPlain I sb h := by
  have hstep : ∀ {x : FullTurnSt U E S H T} {a : FullAct U E S H T},
      isEmptyPlain I x h → actTargetsHex a h = false → (∀ τ', actTouchesTerrain a τ' = false) → enabled I x a →
      isEmptyPlain I (apply I x a) h := by
    intro x a ⟨hunocc, hwat, hnoblk, hnoter⟩ hnh hnt hen
    have hch : ∀ sp wc, (chargeSpell x sp wc).fAlive = x.fAlive ∧ (chargeSpell x sp wc).fPos = x.fPos ∧
        (chargeSpell x sp wc).eFate = x.eFate ∧ (chargeSpell x sp wc).ePos = x.ePos ∧
        (chargeSpell x sp wc).terrains = x.terrains ∧ (chargeSpell x sp wc).blockades = x.blockades := by
      intro sp wc; unfold chargeSpell; split_ifs <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    have hkc : ∀ (s0 : FullTurnSt U E S H T) e, isEmptyPlain I s0 h → isEmptyPlain I (applyKillCore I s0 e) h := by
      intro s0 e ⟨ho, hw, ht, hb⟩; unfold applyKillCore; split_ifs
      · exact ⟨ho, hw, ht, hb⟩
      · refine ⟨?_, hw, ht, hb⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
        · exact ho (Or.inl ⟨u, hu, hp⟩)
        · by_cases hEq : e' = e
          · subst hEq; simp at hef
          · simp only [Function.update_of_ne hEq] at hef; exact ho (Or.inr ⟨e', hef, hp⟩)
    have hke : ∀ (s0 : FullTurnSt U E S H T) e, isEmptyPlain I s0 h → isEmptyPlain I (applyKillEnemy I s0 e) h := by
      intro s0 e ⟨ho, hw, ht, hb⟩; unfold applyKillEnemy; dsimp only; split_ifs
      · refine ⟨?_, hw, ht, hb⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
        · exact ho (Or.inl ⟨u, hu, hp⟩)
        · by_cases hEq : e' = e
          · subst hEq; simp at hef
          · simp only [Function.update_of_ne hEq] at hef; exact ho (Or.inr ⟨e', hef, hp⟩)
      · exact hkc _ e ⟨ho, hw, ht, hb⟩
      · refine ⟨?_, hw, ht, hb⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
        · exact ho (Or.inl ⟨u, hu, hp⟩)
        · by_cases hEq : e' = e
          · subst hEq; simp at hef
          · simp only [Function.update_of_ne hEq] at hef; exact ho (Or.inr ⟨e', hef, hp⟩)
      · exact hkc s0 e ⟨ho, hw, ht, hb⟩
    have hdm : ∀ (s0 : FullTurnSt U E S H T) e d, isEmptyPlain I s0 h → isEmptyPlain I (applyDirectDmg I s0 e d) h := by
      intro s0 e d h0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke _ e h0
      · exact h0
    have hun : ∀ (s0 : FullTurnSt U E S H T) e p', isEmptyPlain I s0 h → isEmptyPlain I (applyUnsummonEnemy I s0 e p') h := by
      intro s0 e p' h0; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm s0 e _ h0
      · exact h0
      · exact hke _ e h0
      · obtain ⟨ho, hw, ht, hb⟩ := h0
        refine ⟨?_, hw, ht, hb⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
        · exact ho (Or.inl ⟨u, hu, hp⟩)
        · by_cases hEq : e' = e
          · subst hEq; simp at hef
          · simp only [Function.update_of_ne hEq] at hef; exact ho (Or.inr ⟨e', hef, hp⟩)
    have hcs : ∀ (s0 : FullTurnSt U E S H T) u e d isSt, isEmptyPlain I s0 h → isEmptyPlain I (applyCombatStrike I s0 u e d isSt) h := by
      intro s0 u e d isSt ⟨ho, hw, ht, hb⟩; unfold applyCombatStrike; dsimp only
      have hna_ep : isEmptyPlain I (noteAction s0 u) h := by
        refine ⟨?_, hw, by simpa using ht, by simpa using hb⟩
        rintro (⟨v, hv, hp⟩ | ⟨e', hef, hp⟩)
        · simp at hv hp; exact ho (Or.inl ⟨v, hv, hp⟩)
        · simp at hef hp; exact ho (Or.inr ⟨e', hef, hp⟩)
      by_cases hA : e ∈ (noteAction s0 u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact hna_ep
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm _ e _ hna_ep
        · simp only [↓reduceIte]; exact hun _ e _ hna_ep
    cases a with
    | castNormalize τ0 | castTerrain τ0 _ _ | castTerraformFriendly τ0 _ _ | castTerraformEnemy τ0 _ _ =>
      have := hnt τ0; simp [actTouchesTerrain] at this
    | move w h' _ =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      refine ⟨?_, hwat, by simpa [apply] using hnoblk, by simpa [apply] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · simp only [apply, noteAction_fAlive] at hu; simp only [apply] at hp
        by_cases hEq : u = w
        · subst hEq; simp only [Function.update_self] at hp; exact hne hp
        · simp only [Function.update_of_ne hEq, noteAction_fPos] at hp; exact hunocc (Or.inl ⟨u, hu, hp⟩)
      · simp [apply] at hef hp; exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | moveCycle M dest =>
      refine ⟨?_, hwat, hnoblk, hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · simp only [apply] at hu hp
        by_cases hm : u ∈ M
        · simp only [hm, ↓reduceIte] at hp
          obtain ⟨u', hu'M, hdest⟩ := hen.2.2.2.1 u hm
          exact hunocc (Or.inl ⟨u', (hen.2.2.1 u' hu'M).1, hdest.symm.trans hp⟩)
        · simp only [hm, ↓reduceIte] at hp; exact hunocc (Or.inl ⟨u, hu, hp⟩)
      · exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | exile w =>
      refine ⟨?_, hwat, hnoblk, hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · exact hunocc (Or.inl ⟨u, Finset.mem_of_mem_erase hu, hp⟩)
      · exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | spawnUnit slot _ h' _ =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      refine ⟨?_, hwat, by simpa [apply] using hnoblk, by simpa [apply] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · simp only [apply, Finset.mem_insert, noteAction_fAlive] at hu; simp only [apply] at hp
        by_cases hEq : u = .inr slot
        · subst hEq; simp only [Function.update_self] at hp; exact hne hp
        · simp only [Function.update_of_ne hEq, noteAction_fPos] at hp
          exact hunocc (Or.inl ⟨u, hu.resolve_left hEq, hp⟩)
      · simp [apply] at hef hp; exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | castRaiseZombie _ slot h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      have c := hch .raise_zombie 0
      refine ⟨?_, hwat, by simpa [apply, c.2.2.2.2.2] using hnoblk, by simpa [apply, c.2.2.2.2.1] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · simp only [apply, Finset.mem_insert, noteAction_fAlive, c.1] at hu; simp only [apply] at hp
        by_cases hEq : u = .inr slot
        · subst hEq; simp only [Function.update_self] at hp; exact hne hp
        · simp only [Function.update_of_ne hEq, noteAction_fPos, c.2.1] at hp
          exact hunocc (Or.inl ⟨u, hu.resolve_left hEq, hp⟩)
      · simp [apply, c.2.2.1, c.2.2.2.1] at hef hp; exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | castReposition w h' | castRetreat w h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]
      refine ⟨?_, hwat, by simpa [(hch _ 0).2.2.2.2.2] using hnoblk, by simpa [(hch _ 0).2.2.2.2.1] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · rw [(hch _ 0).1] at hu
        by_cases hEq : u = w
        · subst hEq; simp only [Function.update_self] at hp; exact hne hp
        · simp only [Function.update_of_ne hEq, (hch _ 0).2.1] at hp; exact hunocc (Or.inl ⟨u, hu, hp⟩)
      · rw [(hch _ 0).2.2.1] at hef; rw [(hch _ 0).2.2.2.1] at hp; exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | castPortal w₁ w₂ =>
      have c := hch .portal 0
      refine ⟨?_, hwat, by simpa [apply, c.2.2.2.2.2] using hnoblk, by simpa [apply, c.2.2.2.2.1] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hef, hp⟩)
      · simp only [apply, c.1] at hu; simp only [apply] at hp
        by_cases h2 : u = w₂
        · subst h2; simp only [Function.update_self, c.2.1] at hp; exact hunocc (Or.inl ⟨w₁, hen.1, hp⟩)
        · simp only [Function.update_of_ne h2] at hp
          by_cases h1 : u = w₁
          · subst h1; simp only [Function.update_self, c.2.1] at hp; exact hunocc (Or.inl ⟨w₂, hen.2.1, hp⟩)
          · simp only [Function.update_of_ne h1, c.2.1] at hp; exact hunocc (Or.inl ⟨u, hu, hp⟩)
      · simp [apply, c.2.2.1, c.2.2.2.1] at hef hp; exact hunocc (Or.inr ⟨e, hef, hp⟩)
    | castBlockade _ h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      have c := hch .blockade 0
      refine ⟨by simpa [apply, isOccupied, c.1, c.2.1, c.2.2.1, c.2.2.2.1] using hunocc, hwat,
              hnoblk,
              by simpa [apply, c.2.2.2.2.1] using hnoter⟩
    | castStumble e h' | castDoubleStumble e h' | castForceBack e h' | castWildCardMove e h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]
      refine ⟨?_, hwat, by simpa [(hch _ _).2.2.2.2.2] using hnoblk, by simpa [(hch _ _).2.2.2.2.1] using hnoter⟩
      rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
      · rw [(hch _ _).1] at hu; rw [(hch _ _).2.1] at hp; exact hunocc (Or.inl ⟨u, hu, hp⟩)
      · rw [(hch _ _).2.2.1] at hef
        by_cases hEq : e' = e
        · subst hEq; simp only [Function.update_self] at hp; exact hne hp
        · simp only [Function.update_of_ne hEq, (hch _ _).2.2.2.1] at hp; exact hunocc (Or.inr ⟨e', hef, hp⟩)
    | castTrap e h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      have c := hch .trap (I.typeStats (I.eType e)).ward
      have hep_c : isEmptyPlain I (chargeSpell x .trap (I.typeStats (I.eType e)).ward) h :=
        ⟨by simpa [isOccupied, c.1, c.2.1, c.2.2.1, c.2.2.2.1] using hunocc, hwat,
         by simpa [c.2.2.2.2.2] using hnoblk, by simpa [c.2.2.2.2.1] using hnoter⟩
      have hep_d := hdm _ e 1 hep_c
      simp only [apply]; split_ifs
      · obtain ⟨ho, hw, ht, hb⟩ := hep_d
        refine ⟨?_, hw, ht, hb⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hef, hp⟩)
        · exact ho (Or.inl ⟨u, hu, hp⟩)
        · by_cases hEq : e' = e
          · subst hEq; simp only [Function.update_self] at hp; exact hne hp
          · simp only [Function.update_of_ne hEq] at hp; exact ho (Or.inr ⟨e', hef, hp⟩)
      · exact hep_d
    | attack u e fa =>
      simp only [apply]; split_ifs <;> exact hcs _ u e _ _ ⟨hunocc, hwat, hnoblk, hnoter⟩
    | castCleave u e | castSunder u e | castIntoTheVoid u e | castUnholyMight u e =>
      simp only [apply]
      exact hcs _ u e _ _ ⟨by simpa [isOccupied, (hch _ _).1, (hch _ _).2.1, (hch _ _).2.2.1, (hch _ _).2.2.2.1] using hunocc, hwat,
                           by simpa [(hch _ _).2.2.2.2.2] using hnoblk, by simpa [(hch _ _).2.2.2.2.1] using hnoter⟩
    | castFester e | castDismember e | castWildCardDmg e =>
      simp only [apply]
      exact hdm _ e _ ⟨by simpa [isOccupied, (hch _ _).1, (hch _ _).2.1, (hch _ _).2.2.1, (hch _ _).2.2.2.1] using hunocc, hwat,
                       by simpa [(hch _ _).2.2.2.2.2] using hnoblk, by simpa [(hch _ _).2.2.2.2.1] using hnoter⟩
    | castUnsummon e | castWildCardUnsummon e =>
      simp only [apply]
      exact hun _ e _ ⟨by simpa [isOccupied, (hch _ _).1, (hch _ _).2.1, (hch _ _).2.2.1, (hch _ _).2.2.2.1] using hunocc, hwat,
                       by simpa [(hch _ _).2.2.2.2.2] using hnoblk, by simpa [(hch _ _).2.2.2.2.1] using hnoter⟩
    | discard _ => exact ⟨hunocc, hwat, hnoblk, hnoter⟩
    | _ =>
      simp only [apply]
      exact ⟨by simpa [isOccupied, (hch _ _).1, (hch _ _).2.1, (hch _ _).2.2.1, (hch _ _).2.2.2.1] using hunocc, hwat,
             by simpa [(hch _ _).2.2.2.2.2] using hnoblk, by simpa [(hch _ _).2.2.2.2.1] using hnoter⟩
  induction hex with
  | nil _ => exact hemp0
  | cons hen _ ih =>
    exact ih (hstep hemp0 (hnoH _ List.mem_cons_self) (hnoT _ List.mem_cons_self) hen)
      (fun z hz => hnoH z (List.mem_cons_of_mem _ hz)) (fun z hz => hnoT z (List.mem_cons_of_mem _ hz))

/-- Coupling relation for commuting a fresh singleton terrain (`sd.terrains τ = none`) past a
terrain-free, repeat-free block `L`. -/
def TerrainSkipRel {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    (τ : Terrain4) (h : H) (sp : SpellId) (wc : ℕ)
    (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay sp wc sd sa ∧
  sd.terrains τ = none ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 terrains := Function.update sd.terrains τ (some h), fMoveRem := sa.fMoveRem } ∧
  (∀ u, sa.fMoveRem u ≤ sd.fMoveRem u)

/-- **Lemma D1 (`commute_terrain_past_block`)**: Commute `.castTerrain τ anc h`,
`.castTerraformFriendly τ anc h`, or `.castTerraformEnemy τ e h` (when `s.terrains τ = none`)
past a clean, repeat-free, terrain-free block `L` that never targets `h` and preserves the anchor! -/
theorem commute_terrain_past_block {U E S H T : Type}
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
    (hnone0 : s.terrains τ = none)
    (hnoH : ∀ a ∈ L, actTargetsHex a h = false)
    (hnoT : ∀ a ∈ L, ∀ τ', actTouchesTerrain a τ' = false) :
    ∃ s_mid', FullExec I s (L ++ [p]) s_mid' ∧
      SameExceptMoveRem (match p with | .castTerraformEnemy _ _ _ => ∅ | _ => activeLastMoverFinset s_mid) s_mid s_mid' := by
  have hrun : ∀ (sp : SpellId) (wc : ℕ) {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      TerrainSkipRel τ h sp wc sd sa → CoreBlockClean ls →
      (∀ a ∈ ls, a ≠ .castRepeat) → (∀ a ∈ ls, ∀ τ', actTouchesTerrain a τ' = false) →
      FullExec I sa ls sm → ∃ sd_end, FullExec I sd ls sd_end ∧ TerrainSkipRel τ h sp wc sd_end sm := by
    intro sp wc sd sa sm ls hR hcl hnr hnt hex
    have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
        TerrainSkipRel τ h sp wc xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
        a ≠ .castRepeat → (∀ τ', actTouchesTerrain a τ' = false) → enabled I xa a →
        enabled I xd a ∧ TerrainSkipRel τ h sp wc (apply I xd a) (apply I xa a) := by
      intro xd xa a ⟨hpayR, htnone, hst, hmr⟩ hnd hnmw hnrA hntA hen
      have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          canPaySpell ya sp' wc' →
          TerrainSkipRel τ h sp wc (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
        intro sp' wc' yd ya ⟨hp0, ht0, hst0, hmr0⟩ hcp
        have hsp' := skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1
        have hcd : (chargeSpell yd sp' wc') = { yd with hand := (chargeSpell yd sp' wc').hand, mana := (chargeSpell yd sp' wc').mana, repeatActive := (chargeSpell yd sp' wc').repeatActive } := by
          unfold chargeSpell; split_ifs <;> rfl
        have hca : (chargeSpell ya sp' wc') = { ya with hand := (chargeSpell ya sp' wc').hand, mana := (chargeSpell ya sp' wc').mana, repeatActive := (chargeSpell ya sp' wc').repeatActive } := by
          unfold chargeSpell; split_ifs <;> rfl
        refine ⟨hsp', by rw [hcd]; exact ht0, ?_, by intro u; rw [hcd, hca]; exact hmr0 u⟩
        generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
        generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
        rw [hca, hcd, hst0]
      have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (noteAction yd u) (noteAction ya u) := by
        intro u yd ya ⟨hp0, ht0, hst0, hmr0⟩
        have hna_d := noteAction_eq_struct yd u; have hna_a := noteAction_eq_struct ya u
        refine ⟨by unfold SkipSpellPay at hp0 ⊢; simp [hp0.1, hp0.2.1, hp0.2.2.1, hp0.2.2.2], by simp [ht0], ?_, ?_⟩
        · have hlm : (noteAction ya u).lastMover = (noteAction yd u).lastMover := by rw [noteAction_lastMover_eq, noteAction_lastMover_eq, hst0]
          generalize (noteAction yd u).fMoveRem = mrd at hna_d
          generalize (noteAction ya u).fMoveRem = mra at hna_a
          rw [hna_a, hlm, hna_d, hst0]
        · intro v; unfold noteAction
          have hlm : ya.lastMover = yd.lastMover := by rw [hst0]
          have hfa : ya.fAlive = yd.fAlive := by rw [hst0]
          rw [hlm, hfa]; cases yd.lastMover with
          | none => exact hmr0 v
          | some prev =>
            dsimp only; split_ifs
            · by_cases hEq : v = prev
              · subst hEq; simp
              · simp [Function.update_of_ne hEq, hmr0 v]
            · exact hmr0 v
      have hkc : ∀ (e : E) {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (applyKillCore I yd e) (applyKillCore I ya e) := by
        intro e yd ya ⟨hp0, ht0, hst0, hmr0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra, ya.fMoveRem = mra at hp0 hst0 hmr0
        subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, ht0, rfl, hmr0⟩
      have hke : ∀ (e : E) {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (applyKillEnemy I yd e) (applyKillEnemy I ya e) := by
        intro e yd ya hr
        obtain ⟨hp0, ht0, hst0, hmr0⟩ := hr
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra, ya.fMoveRem = mra at hp0 hst0 hmr0
        subst hst0; unfold applyKillEnemy; dsimp only; split_ifs
        · exact ⟨hp0, ht0, rfl, hmr0⟩
        · exact hkc e ⟨hp0, ht0, rfl, hmr0⟩
        · exact ⟨hp0, ht0, rfl, hmr0⟩
        · exact hkc e ⟨hp0, ht0, rfl, hmr0⟩
      have hdm : ∀ (e : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (applyDirectDmg I yd e d) (applyDirectDmg I ya e d) := by
        intro e d yd ya ⟨hp0, ht0, hst0, hmr0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra, ya.fMoveRem = mra at hp0 hst0 hmr0
        subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
        · exact hke e ⟨hp0, ht0, rfl, hmr0⟩
        · exact ⟨hp0, ht0, rfl, hmr0⟩
      have hun : ∀ (e : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (applyUnsummonEnemy I yd e p') (applyUnsummonEnemy I ya e p') := by
        intro e p' yd ya ⟨hp0, ht0, hst0, hmr0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra, ya.fMoveRem = mra at hp0 hst0 hmr0
        subst hst0; unfold applyUnsummonEnemy; dsimp only; split_ifs
        · exact hdm e _ ⟨hp0, ht0, rfl, hmr0⟩
        · exact ⟨hp0, ht0, rfl, hmr0⟩
        · exact hke e ⟨hp0, ht0, rfl, hmr0⟩
        · exact ⟨hp0, ht0, rfl, hmr0⟩
      have hcs : ∀ (u : FUnit U S) (e : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
          TerrainSkipRel τ h sp wc yd ya →
          TerrainSkipRel τ h sp wc (applyCombatStrike I yd u e d isSt) (applyCombatStrike I ya u e d isSt) := by
        intro u e d isSt yd ya hr
        have hn := hna u hr
        obtain ⟨hp0, ht0, hst0, hmr0⟩ := hn
        have hst1 := hst0
        generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra, (noteAction ya u).fMoveRem = mra at hp0 hst1 hmr0
        have hbase : TerrainSkipRel τ h sp wc
            { noteAction yd u with
              fAttacked := insert u (noteAction yd u).fAttacked
              fLastTarget := Function.update (noteAction yd u).fLastTarget u (some e)
              eCrit := if decide (0 < (noteAction yd u).eCrit e) then Function.update (noteAction yd u).eCrit e ((noteAction yd u).eCrit e - 1) else (noteAction yd u).eCrit }
            { noteAction ya u with
              fAttacked := insert u (noteAction ya u).fAttacked
              fLastTarget := Function.update (noteAction ya u).fLastTarget u (some e)
              eCrit := if decide (0 < (noteAction ya u).eCrit e) then Function.update (noteAction ya u).eCrit e ((noteAction ya u).eCrit e - 1) else (noteAction ya u).eCrit } := by
          refine ⟨?_, ht0, by rw [hst1], fun v => by rw [hst1]; exact hmr0 v⟩
          unfold SkipSpellPay at hp0 ⊢
          rw [hst1] at hp0 ⊢
          exact hp0
        unfold applyCombatStrike; dsimp only
        rw [hst1] at hbase ⊢; dsimp only at hbase ⊢
        by_cases hA : e ∈ (noteAction yd u).eAbsorb
        · simp only [hA, ↓reduceIte]; exact ⟨hbase.1, hbase.2.1, rfl, hbase.2.2.2⟩
        · simp only [hA, ↓reduceIte]; cases isSt
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e _ hbase
          · simp only [↓reduceIte]; exact hun e _ hbase
      have hr0 : TerrainSkipRel τ h sp wc xd xa := ⟨hpayR, htnone, hst, hmr⟩
      generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra, xa.fMoveRem = mra at hpayR hst hmr hen hr0
      subst hst
      have htsub : ∀ τ' h', xd.terrains τ' = some h' → Function.update xd.terrains τ (some h) τ' = some h' := by
        intro τ' h' hEq; by_cases ht' : τ' = τ
        · subst ht'; rw [htnone] at hEq; cases hEq
        · rw [Function.update_of_ne ht']; exact hEq
      have hce : ∀ st h', canEnterHex st I.water (Function.update xd.terrains τ (some h)) xd.blockades h' →
          canEnterHex st I.water xd.terrains xd.blockades h' :=
        fun st h' h0 => canEnterHex_of_terrains_sub id (fun τ' hEq => htsub τ' h' hEq) h0
      have hep : ∀ h', isEmptyPlain I { xd with hand := ha, mana := ma, repeatActive := ra, terrains := Function.update xd.terrains τ (some h), fMoveRem := mra } h' →
          isEmptyPlain I xd h' := by
        intro h' ⟨ho, hw, hb, ht⟩; exact ⟨ho, hw, hb, fun ⟨τ', hEq⟩ => ht ⟨τ', htsub τ' h' hEq⟩⟩
      cases a with
      | discard sp' => exact False.elim (hnd sp' rfl)
      | castManaWell => exact False.elim (hnmw rfl)
      | castRepeat => exact False.elim (hnrA rfl)
      | castNormalize τ0 | castTerrain τ0 _ _ | castTerraformFriendly τ0 _ _ | castTerraformEnemy τ0 _ _ =>
        have := hntA τ0; simp [actTouchesTerrain] at this
      | move w h' steps =>
        have hen_d : enabled I xd (.move w h' steps) :=
          ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, le_trans hen.2.2.2.2.2.1 (hmr w),
           walkPath_of_terrains_sub (fun x τ' hEq => htsub τ' x hEq) hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩
        have hn := hna w hr0
        refine ⟨hen_d, hn.1, hn.2.1, by simp only [apply]; rw [hn.2.2.1], fun u => ?_⟩
        simp only [apply]; by_cases hEq : u = w
        · subst u; simp only [Function.update_self]; exact Nat.sub_le_sub_right (hn.2.2.2 w) steps
        · simp only [Function.update_of_ne hEq]; exact hn.2.2.2 u
      | moveCycle M dest =>
        have hen_d : enabled I xd (.moveCycle M dest) :=
          ⟨hen.1, hen.2.1, fun u hu =>
            let ⟨h1, h2, h3, h4, h5, h6⟩ := hen.2.2.1 u hu
            ⟨h1, h2, h3, h4, h5, walkPath_mono_steps (hmr u) (walkPath_of_terrains_sub (fun x τ' hEq => htsub τ' x hEq) h6)⟩,
           hen.2.2.2.1, hen.2.2.2.2⟩
        refine ⟨hen_d, hpayR, htnone, rfl, fun u => ?_⟩
        simp only [apply]; split_ifs <;> first | exact le_rfl | exact hmr u
      | attack u e fa =>
        refine ⟨hen, ?_⟩
        have hfs : fStats I { xd with hand := ha, mana := ma, repeatActive := ra, terrains := Function.update xd.terrains τ (some h), fMoveRem := mra } u = fStats I xd u := rfl
        simp only [apply, hfs]; split_ifs
        · exact hcs u e 1 true (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, htnone, rfl, hmr⟩
        · exact hcs u e fa false (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, htnone, rfl, hmr⟩
        · exact hcs u e (fStats I xd u).attack false hr0
      | exile w => exact ⟨hen, hpayR, htnone, rfl, hmr⟩
      | spawnUnit slot t h' anc =>
        have hen_d : enabled I xd (.spawnUnit slot t h' anc) :=
          ⟨hen.1, hen.2.1, hen.2.2.1, hce _ _ hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2⟩
        have hn := hna anc hr0
        have hst1 := hn.2.2.1
        refine ⟨hen_d, hn.1, hn.2.1, ?_, fun u => ?_⟩
        · simp only [apply]
          generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, terrains := Function.update xd.terrains τ (some h), fMoveRem := mra } anc = ny at hst1 ⊢
          generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1, ny.fMoveRem = mr1 at hst1
          rw [hst1]; rfl
        · simp only [apply]; by_cases hEq : u = .inr slot
          · subst hEq; simp
          · simp only [Function.update_of_ne hEq]; exact hn.2.2.2 u
      | castRaiseZombie anc slot h' =>
        have hen_d : enabled I xd (.castRaiseZombie anc slot h') :=
          ⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
           hce _ _ hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩
        have hn := hna anc (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
        have hst1 := hn.2.2.1
        refine ⟨hen_d, hn.1, hn.2.1, ?_, fun u => ?_⟩
        · simp only [apply]
          generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, terrains := Function.update xd.terrains τ (some h), fMoveRem := mra } .raise_zombie 0) anc = ny at hst1 ⊢
          generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1, ny.fMoveRem = mr1 at hst1
          rw [hst1]
        · simp only [apply]; by_cases hEq : u = .inr slot
          · subst hEq; simp
          · simp only [Function.update_of_ne hEq]; exact hn.2.2.2 u
      | castCleave u e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e 1 false (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castSunder u e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e 2 false (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castIntoTheVoid u e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e 1 true (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castUnholyMight u e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e 1 true (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castFester e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e 1 (hch .fester _ hr0 hen.2.2.2)⟩
      | castDismember e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e 3 (hch .dismember _ hr0 hen.2.2.2)⟩
      | castUnsummon e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e 1 (hch .unsummon _ hr0 hen.2.2.2)⟩
      | castWildCardDmg e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castWildCardUnsummon e =>
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castStumble e h' =>
        have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castDoubleStumble e h' =>
        have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castForceBack e h' =>
        have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castWildCardMove e h' =>
        have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castTrap e h' =>
        have hc := hch .trap _ hr0 hen.2.2.2.2
        have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, terrains := Function.update xd.terrains τ (some h), fMoveRem := mra } .trap (I.typeStats (I.eType e)).ward).eDmg =
                   (chargeSpell xd .trap (I.typeStats (I.eType e)).ward).eDmg := by rw [hc.2.2.1]
        refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, fun hlt => let h0 := hen.2.2.2.1 hlt; ⟨h0.1, h0.2.1, hce _ _ h0.2.2⟩,
                 skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
        simp only [apply, hed]; split_ifs
        · have hd := hdm e 1 hc; exact ⟨hd.1, hd.2.1, by rw [hd.2.2.1], hd.2.2.2⟩
        · exact hdm e 1 hc
      | castReposition w h' =>
        have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hce _ _ hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castRetreat w h' =>
        have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castPortal w₁ w₂ =>
        have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1,
                hce _ _ hen.2.2.2.2.2.1, hce _ _ hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castBlockade anc h' =>
        have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hep h' hen.2.2.2.1, hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castWingClip e =>
        have hc := hch .wing_clip _ hr0 hen.2.2.2.2
        have hnoter_d : ¬ hasTerrain xd.terrains (xd.ePos e) := fun ⟨τ', hτ'⟩ => hen.2.2.2.1 ⟨τ', htsub τ' _ hτ'⟩
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hnoter_d, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castImpendingDoom e =>
        have hc := hch .impending_doom _ hr0 hen.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castLesserSpawn w =>
        have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castFarspawn w =>
        have hc := hch .farspawn 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castTaunt w =>
        have hc := hch .taunt 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castSticky w =>
        have hc := hch .sticky 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castAbsorb w =>
        have hc := hch .absorb 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castUndying w =>
        have hc := hch .undying 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castSoulCatcher w =>
        have hc := hch .soul_catcher 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castDrain =>
        have hc := hch .drain 0 hr0 hen
        exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castCriticalHit e =>
        have hc := hch .critical_hit _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castSpawnGrant w =>
        have hc := hch .spawn 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castShield w =>
        have hc := hch .shield 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castProtection w =>
        have hc := hch .protection 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castPersistent w =>
        have hc := hch .persistent 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castWeaken e =>
        have hc := hch .weaken _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castNerf e =>
        have hc := hch .nerf _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castRayOfEnfeeblement e =>
        have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castFreezeRay e =>
        have hc := hch .freeze_ray _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castLumbering e =>
        have hc := hch .lumbering _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
      | castShackle e =>
        have hc := hch .shackle _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, hc.2.1, by simp only [apply]; rw [hc.2.2.1], hc.2.2.2⟩⟩
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hnt a List.mem_cons_self) hen
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnr z (List.mem_cons_of_mem _ hz)) (fun z hz => hnt z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  have hrep_a : (apply I s p).repeatActive = false := by
    rcases hp with ⟨anc, rfl | rfl, _⟩ | ⟨e, rfl, _⟩ <;>
      · simp only [apply, noteAction_repeatActive]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  rcases hp with ⟨anc, rfl | rfl, hnoAnc⟩ | ⟨e, rfl, hnoE⟩
  · -- Subcase 1: `.castTerrain τ anc h`
    have hch0 : chargeSpell s τ.spellId 0 = { s with hand := (chargeSpell s τ.spellId 0).hand, mana := (chargeSpell s τ.spellId 0).mana, repeatActive := (chargeSpell s τ.spellId 0).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    have hinit : TerrainSkipRel τ h τ.spellId 0 s (apply I s (.castTerrain τ anc h)) := by
      refine ⟨by have h0 := skipSpellPay_init s τ.spellId 0 hrep0 hen_p.2.2.2.2.1; unfold SkipSpellPay at h0 ⊢; simp [apply]; exact h0,
              hnone0, ?_, fun u => by simp only [apply]; exact (noteAction_fMoveRem_le _ anc u).trans (by rw [hch0])⟩
      have hna0 := noteAction_eq_struct (chargeSpell s τ.spellId 0) anc
      have hlm0 : (noteAction (chargeSpell s τ.spellId 0) anc).lastMover = s.lastMover := by rw [noteAction_lastMover_eq, hch0]
      simp only [apply]; rw [hna0, hlm0, hch0]
    have hphi0 : 0 ≤ (apply I s (.castTerrain τ anc h)).mana + ((apply I s (.castTerrain τ anc h)).hand.card : ℤ) := by
      have h0 := canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2; simp [apply]; exact h0
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun τ.spellId 0 hinit hclean hnoRep hnoT hex_L
    have hanc := fullExec_preserves_alive_pos_unexh I anc hen_p.1 hnoAnc hex_d
    have hemp_end := fullExec_untargeted_emptyPlain_preserved I h hen_p.2.2.2.1 hnoH hnoT hex_d
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castTerrain τ anc h) :=
      ⟨hanc.1, hanc.2.1 hen_p.2.1, hanc.2.2.symm ▸ hen_p.2.2.1, hemp_end, hpay⟩
    let s_mid' := apply I sd_end (.castTerrain τ anc h)
    have hche : chargeSpell sd_end τ.spellId 0 = { sd_end with hand := (chargeSpell sd_end τ.spellId 0).hand, mana := (chargeSpell sd_end τ.spellId 0).mana, repeatActive := (chargeSpell sd_end τ.spellId 0).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    have hst' : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
      have hna_e := noteAction_eq_struct (chargeSpell sd_end τ.spellId 0) anc
      have hsm := hR_end.2.2.1
      have hhr := hr.trans hrep_mid.symm
      generalize s_mid.hand = sm_h, s_mid.mana = sm_m, s_mid.repeatActive = sm_r, s_mid.fMoveRem = sm_mr at hsm hh hm hhr
      subst hsm
      simp only [s_mid', apply]
      generalize (noteAction (chargeSpell sd_end τ.spellId 0) anc).fMoveRem = mr_e at hna_e ⊢
      rw [hna_e, noteAction_lastMover_eq, hche]; dsimp only
      rw [hh, hm, hhr]
    refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), hst', fun u hu _ => ?_, fun u _ _ hlm => Or.inl ?_⟩
    · simp only [s_mid', apply]
      by_cases hlm : sd_end.lastMover = some u
      · have hlm_mid : s_mid.lastMover = some u := by rw [hR_end.2.2.1]; exact hlm
        have hz : s_mid.fMoveRem u = 0 := by
          unfold activeLastMoverFinset at hu; rw [hlm_mid] at hu; dsimp only at hu
          split_ifs at hu with hpos
          · simp at hu
          · omega
        rw [hz]; exact Nat.zero_le _
      · have hlm_c : (chargeSpell sd_end τ.spellId 0).lastMover ≠ some u := by rw [hche]; exact hlm
        rw [(noteAction_preserves_moveRem_lastMover _ anc u hlm_c).1, hche]; exact hR_end.2.2.2 u
    · simp only [s_mid', apply, noteAction_lastMover_eq] at hlm
      rw [hche] at hlm; rw [hR_end.2.2.1]; exact hlm
  · -- Subcase 2: `.castTerraformFriendly τ anc h`
    have hch0 : chargeSpell s .terraform 0 = { s with hand := (chargeSpell s .terraform 0).hand, mana := (chargeSpell s .terraform 0).mana, repeatActive := (chargeSpell s .terraform 0).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    have hinit : TerrainSkipRel τ h .terraform 0 s (apply I s (.castTerraformFriendly τ anc h)) := by
      refine ⟨by have h0 := skipSpellPay_init s .terraform 0 hrep0 hen_p.2.2.2.2.1; unfold SkipSpellPay at h0 ⊢; simp [apply]; exact h0,
              hnone0, ?_, fun u => by simp only [apply]; exact (noteAction_fMoveRem_le _ anc u).trans (by rw [hch0])⟩
      have hna0 := noteAction_eq_struct (chargeSpell s .terraform 0) anc
      have hlm0 : (noteAction (chargeSpell s .terraform 0) anc).lastMover = s.lastMover := by rw [noteAction_lastMover_eq, hch0]
      simp only [apply]; rw [hna0, hlm0, hch0]
    have hphi0 : 0 ≤ (apply I s (.castTerraformFriendly τ anc h)).mana + ((apply I s (.castTerraformFriendly τ anc h)).hand.card : ℤ) := by
      have h0 := canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2; simp [apply]; exact h0
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun .terraform 0 hinit hclean hnoRep hnoT hex_L
    have hanc := fullExec_preserves_alive_pos_unexh I anc hen_p.1 hnoAnc hex_d
    have hemp_end := fullExec_untargeted_emptyPlain_preserved I h hen_p.2.2.2.1 hnoH hnoT hex_d
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castTerraformFriendly τ anc h) :=
      ⟨hanc.1, hanc.2.1 hen_p.2.1, hanc.2.2.symm ▸ hen_p.2.2.1, hemp_end, hpay⟩
    let s_mid' := apply I sd_end (.castTerraformFriendly τ anc h)
    have hche : chargeSpell sd_end .terraform 0 = { sd_end with hand := (chargeSpell sd_end .terraform 0).hand, mana := (chargeSpell sd_end .terraform 0).mana, repeatActive := (chargeSpell sd_end .terraform 0).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    have hst' : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
      have hna_e := noteAction_eq_struct (chargeSpell sd_end .terraform 0) anc
      have hsm := hR_end.2.2.1
      have hhr := hr.trans hrep_mid.symm
      generalize s_mid.hand = sm_h, s_mid.mana = sm_m, s_mid.repeatActive = sm_r, s_mid.fMoveRem = sm_mr at hsm hh hm hhr
      subst hsm
      simp only [s_mid', apply]
      generalize (noteAction (chargeSpell sd_end .terraform 0) anc).fMoveRem = mr_e at hna_e ⊢
      rw [hna_e, noteAction_lastMover_eq, hche]; dsimp only
      rw [hh, hm, hhr]
    refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), hst', fun u hu _ => ?_, fun u _ _ hlm => Or.inl ?_⟩
    · simp only [s_mid', apply]
      by_cases hlm : sd_end.lastMover = some u
      · have hlm_mid : s_mid.lastMover = some u := by rw [hR_end.2.2.1]; exact hlm
        have hz : s_mid.fMoveRem u = 0 := by
          unfold activeLastMoverFinset at hu; rw [hlm_mid] at hu; dsimp only at hu
          split_ifs at hu with hpos
          · simp at hu
          · omega
        rw [hz]; exact Nat.zero_le _
      · have hlm_c : (chargeSpell sd_end .terraform 0).lastMover ≠ some u := by rw [hche]; exact hlm
        rw [(noteAction_preserves_moveRem_lastMover _ anc u hlm_c).1, hche]; exact hR_end.2.2.2 u
    · simp only [s_mid', apply, noteAction_lastMover_eq] at hlm
      rw [hche] at hlm; rw [hR_end.2.2.1]; exact hlm
  · -- Subcase 3: `.castTerraformEnemy τ e h` (no `noteAction`, EXACT state equality!)
    have hch0 : chargeSpell s .terraform (I.typeStats (I.eType e)).ward =
        { s with hand := (chargeSpell s .terraform (I.typeStats (I.eType e)).ward).hand,
                 mana := (chargeSpell s .terraform (I.typeStats (I.eType e)).ward).mana,
                 repeatActive := (chargeSpell s .terraform (I.typeStats (I.eType e)).ward).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    have hinit : TerrainSkipRel τ h .terraform (I.typeStats (I.eType e)).ward s (apply I s (.castTerraformEnemy τ e h)) :=
      ⟨skipSpellPay_init s .terraform (I.typeStats (I.eType e)).ward hrep0 hen_p.2.2.2.1,
       hnone0, by simp only [apply]; rw [hch0], fun u => by simp only [apply]; rw [hch0]⟩
    have hphi0 : 0 ≤ (apply I s (.castTerraformEnemy τ e h)).mana + ((apply I s (.castTerraformEnemy τ e h)).hand.card : ℤ) :=
      canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun .terraform (I.typeStats (I.eType e)).ward hinit hclean hnoRep hnoT hex_L
    have he_eq := fullExec_unmentioned_enemy_eq I e hnoE hex_d
    have hemp_end := fullExec_untargeted_emptyPlain_preserved I h hen_p.2.2.1 hnoH hnoT hex_d
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end (.castTerraformEnemy τ e h) :=
      ⟨he_eq.1.trans hen_p.1, he_eq.2.1.symm ▸ hen_p.2.1, hemp_end, hpay⟩
    have hche : chargeSpell sd_end .terraform (I.typeStats (I.eType e)).ward =
        { sd_end with hand := (chargeSpell sd_end .terraform (I.typeStats (I.eType e)).ward).hand,
                      mana := (chargeSpell sd_end .terraform (I.typeStats (I.eType e)).ward).mana,
                      repeatActive := (chargeSpell sd_end .terraform (I.typeStats (I.eType e)).ward).repeatActive } := by
      unfold chargeSpell; split_ifs <;> rfl
    let s_mid' := apply I sd_end (.castTerraformEnemy τ e h)
    have hst' : s_mid' = { s_mid with fMoveRem := s_mid'.fMoveRem, lastMover := s_mid'.lastMover } := by
      have hsm := hR_end.2.2.1
      have hhr := hr.trans hrep_mid.symm
      simp only [s_mid', apply]; rw [hche]; dsimp only
      rw [hh, hm, hhr]
      generalize s_mid.hand = sm_h, s_mid.mana = sm_m, s_mid.repeatActive = sm_r, s_mid.fMoveRem = sm_mr at hsm ⊢
      conv_rhs => rw [hsm]
    refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), hst',
            fun u _ _ => by simp only [s_mid', apply]; rw [hche]; exact hR_end.2.2.2 u,
            fun u _ _ hlm => Or.inl (by simp only [s_mid', apply] at hlm; rw [hche] at hlm; rw [hR_end.2.2.1]; exact hlm)⟩

/-- Coupling relation for commuting `.castImpendingDoom e` past an enemy-`e`-disjoint,
repeat-free block `L`. -/
def DoomSkipRel {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay .impending_doom (I.typeStats (I.eType e)).ward sd sa ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 eDur := Function.update sd.eDur e { sd.eDur e with impendingDoom := true } }

/-- **Lemma D2 (`commute_doom_past_block`)**: Commute `.castImpendingDoom e` past a clean,
repeat-free block `L` that never touches enemy `e` — producing the **EXACT** same final state! -/
theorem commute_doom_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castImpendingDoom e))
    (hex_L : FullExec I (apply I s (.castImpendingDoom e)) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoE : ∀ a ∈ L, actTouchesEnemy a e = false) :
    FullExec I s (L ++ [.castImpendingDoom e]) s_mid := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      DoomSkipRel I e xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      a ≠ .castRepeat → actTouchesEnemy a e = false → enabled I xa a →
      enabled I xd a ∧ DoomSkipRel I e (apply I xd a) (apply I xa a) := by
    intro xd xa a ⟨hpayR, hst⟩ hnd hnmw hnr hne hen
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, DoomSkipRel I e yd ya → canPaySpell ya sp' wc' →
        DoomSkipRel I e (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hp0, hst0⟩ hcp
      have hcd : chargeSpell yd sp' wc' = { yd with hand := (chargeSpell yd sp' wc').hand, mana := (chargeSpell yd sp' wc').mana, repeatActive := (chargeSpell yd sp' wc').repeatActive } := by
        unfold chargeSpell; split_ifs <;> rfl
      have hca : chargeSpell ya sp' wc' = { ya with hand := (chargeSpell ya sp' wc').hand, mana := (chargeSpell ya sp' wc').mana, repeatActive := (chargeSpell ya sp' wc').repeatActive } := by
        unfold chargeSpell; split_ifs <;> rfl
      refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, ?_⟩
      generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
      generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
      rw [hca, hcd, hst0]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, DoomSkipRel I e yd ya →
        DoomSkipRel I e (noteAction yd u) (noteAction ya u) := by
      intro u yd ya ⟨hp0, hst0⟩
      have hna_d := noteAction_eq_struct yd u; have hna_a := noteAction_eq_struct ya u
      refine ⟨by unfold SkipSpellPay at hp0 ⊢; simp only [noteAction_infMana, noteAction_repeatActive, noteAction_hand, noteAction_mana]; exact hp0, ?_⟩
      have hlm : (noteAction ya u).lastMover = (noteAction yd u).lastMover := by rw [noteAction_lastMover_eq, noteAction_lastMover_eq, hst0]
      have hmr : (noteAction ya u).fMoveRem = (noteAction yd u).fMoveRem := by
        unfold noteAction
        have h1 : ya.lastMover = yd.lastMover := by rw [hst0]
        have h2 : ya.fAlive = yd.fAlive := by rw [hst0]
        have h3 : ya.fMoveRem = yd.fMoveRem := by rw [hst0]
        rw [h1, h2, h3]; cases yd.lastMover with | none => exact h3 | some prev => dsimp only; split_ifs <;> first | rfl | exact h3
      generalize (noteAction yd u).fMoveRem = mrd at hna_d hmr
      rw [hna_a, hlm, hmr, hna_d, hst0]
    have hupd_comm_gen : ∀ (ed : E → EnemyDurs) (e' : E) (f : EnemyDurs → EnemyDurs), e' ≠ e →
        Function.update (Function.update ed e { ed e with impendingDoom := true }) e' (f ((Function.update ed e { ed e with impendingDoom := true }) e')) =
        Function.update (Function.update ed e' (f (ed e'))) e { (Function.update ed e' (f (ed e'))) e with impendingDoom := true } := by
      intro ed e' f hne'; funext x
      by_cases h1 : x = e'
      · subst h1; simp [Function.update_of_ne hne']
      · by_cases h2 : x = e
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, DoomSkipRel I e yd ya →
        DoomSkipRel I e (applyKillCore I yd e') (applyKillCore I ya e') := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, e' ≠ e → DoomSkipRel I e yd ya →
        DoomSkipRel I e (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
      intro e' yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillEnemy; dsimp only
      simp only [Function.update_of_ne hne']; split_ifs
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, by congr 1; simpa [Function.update_of_ne hne'] using hupd_comm_gen yd.eDur e' (fun d => { d with impendingDoom := false }) hne'⟩
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e → DoomSkipRel I e yd ya →
        DoomSkipRel I e (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
      intro e' d yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' hne' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e → DoomSkipRel I e yd ya →
        DoomSkipRel I e (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
      intro e' p' yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyUnsummonEnemy; dsimp only
      simp only [Function.update_of_ne hne']; split_ifs
      · exact hdm e' _ hne' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
      · exact hke e' hne' ⟨hp0, by congr 1; simpa [Function.update_of_ne hne'] using hupd_comm_gen yd.eDur e' (fun d => { d with impendingDoom := false }) hne'⟩
      · exact ⟨hp0, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        e' ≠ e → DoomSkipRel I e yd ya →
        DoomSkipRel I e (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
      intro u e' d isSt yd ya hne' hr
      have hn := hna u hr
      obtain ⟨hp0, hst0⟩ := hn
      generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
      have hbase : DoomSkipRel I e
          { noteAction yd u with
            fAttacked := insert u (noteAction yd u).fAttacked
            fLastTarget := Function.update (noteAction yd u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction yd u).eCrit e') then Function.update (noteAction yd u).eCrit e' ((noteAction yd u).eCrit e' - 1) else (noteAction yd u).eCrit }
          { noteAction ya u with
            fAttacked := insert u (noteAction ya u).fAttacked
            fLastTarget := Function.update (noteAction ya u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction ya u).eCrit e') then Function.update (noteAction ya u).eCrit e' ((noteAction ya u).eCrit e' - 1) else (noteAction ya u).eCrit } := by
        refine ⟨?_, by rw [hst0]⟩
        unfold SkipSpellPay at hp0 ⊢; rw [hst0] at hp0 ⊢; exact hp0
      unfold applyCombatStrike; dsimp only
      rw [hst0] at hbase ⊢; dsimp only at hbase ⊢
      by_cases hA : e' ∈ (noteAction yd u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨hbase.1, rfl⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ hne' hbase
        · simp only [↓reduceIte]; exact hun e' _ hne' hbase
    have hr0 : DoomSkipRel I e xd xa := ⟨hpayR, hst⟩
    generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hpayR hst hen hr0
    subst hst
    have hed_ne : ∀ e', e' ≠ e → (Function.update xd.eDur e { xd.eDur e with impendingDoom := true }) e' = xd.eDur e' :=
      fun e' hne' => Function.update_of_ne hne' _ _
    have hes_ne : ∀ e', e' ≠ e → eStats I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } e' = eStats I xd e' :=
      fun e' hne' => by unfold eStats enemyStickyAdj; dsimp only; rw [hed_ne e' hne']
    have hbc_ne : ∀ e', e' ≠ e → eBannerCount I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } e' = eBannerCount I xd e' :=
      fun e' hne' => by unfold eBannerCount; dsimp only; rw [hed_ne e' hne']
    have hupd_comm : ∀ (e' : E) (f : EnemyDurs → EnemyDurs), e' ≠ e →
        Function.update (Function.update xd.eDur e { xd.eDur e with impendingDoom := true }) e' (f ((Function.update xd.eDur e { xd.eDur e with impendingDoom := true }) e')) =
        Function.update (Function.update xd.eDur e' (f (xd.eDur e'))) e { (Function.update xd.eDur e' (f (xd.eDur e'))) e with impendingDoom := true } := by
      intro e' f hne'; funext x
      by_cases h1 : x = e'
      · subst h1; simp [Function.update_of_ne hne']
      · by_cases h2 : x = e
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castRepeat => exact False.elim (hnr rfl)
    | move w h' steps =>
      have hn := hna w hr0
      exact ⟨hen, ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | moveCycle M dest => exact ⟨hen, hpayR, rfl⟩
    | exile w => exact ⟨hen, hpayR, rfl⟩
    | attack u e' fa =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      refine ⟨hen, ?_⟩
      have hfs : fStats I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } u = fStats I xd u := rfl
      simp only [apply, hfs]; split_ifs
      · exact hcs u e' 1 true hne' (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, rfl⟩
      · exact hcs u e' fa false hne' (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, rfl⟩
      · exact hcs u e' (fStats I xd u).attack false hne' hr0
    | spawnUnit slot t h' anc =>
      have hn := hna anc hr0
      have hst1 := hn.2
      refine ⟨hen, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } anc = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]; rfl
    | castRaiseZombie anc slot h' =>
      have hn := hna anc (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
      have hst1 := hn.2
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } .raise_zombie 0) anc = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]
    | castTerrain τ anc h' =>
      have hn := hna anc (hch τ.spellId 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformFriendly τ anc h' =>
      have hn := hna anc (hch .terraform 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformEnemy τ e' h' =>
      have hc := hch .terraform _ hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castCleave u e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 false hne' (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castSunder u e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 2 false hne' (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castIntoTheVoid u e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true hne' (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castUnholyMight u e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true hne' (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castFester e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 hne' (hch .fester _ hr0 hen.2.2.2)⟩
    | castDismember e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 3 hne' (hch .dismember _ hr0 hen.2.2.2)⟩
    | castUnsummon e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 hne' (hch .unsummon _ hr0 hen.2.2.2)⟩
    | castWildCardDmg e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 hne' (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castWildCardUnsummon e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 hne' (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castStumble e' h' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_ne e' hne' ▸ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castDoubleStumble e' h' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_ne e' hne' ▸ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castForceBack e' h' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_ne e' hne' ▸ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWildCardMove e' h' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_ne e' hne' ▸ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castTrap e' h' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .trap _ hr0 hen.2.2.2.2
      have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with impendingDoom := true } } .trap (I.typeStats (I.eType e')).ward).eDmg =
                 (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2]
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, fun hlt => let h0 := hen.2.2.2.1 hlt; ⟨h0.1, h0.2.1, hes_ne e' hne' ▸ h0.2.2⟩,
               skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
      simp only [apply, hed]; split_ifs
      · have hd := hdm e' 1 hne' hc; exact ⟨hd.1, by rw [hd.2]⟩
      · exact hdm e' 1 hne' hc
    | castImpendingDoom e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .impending_doom _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hbc_ne e' hne' ▸ hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with impendingDoom := true }) hne'⟩⟩
    | castWeaken e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .weaken _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with weakenCount := d.weakenCount + 1 }) hne'⟩⟩
    | castNerf e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .nerf _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with nerfCount := d.nerfCount + 1 }) hne'⟩⟩
    | castRayOfEnfeeblement e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with rayOfEnfeeblement := true }) hne'⟩⟩
    | castFreezeRay e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .freeze_ray _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with freezeRay := true }) hne'⟩⟩
    | castLumbering e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .lumbering _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with lumbering := true }) hne'⟩⟩
    | castShackle e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .shackle _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with shackle := true }) hne'⟩⟩
    | castWingClip e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .wing_clip _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm e' (fun d => { d with wingClip := true }) hne'⟩⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castNormalize τ =>
      have hc := hch .normalize 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castReposition w h' =>
      have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castRetreat w h' =>
      have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPortal w₁ w₂ =>
      have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSpawnGrant w =>
      have hc := hch .spawn 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castLesserSpawn w =>
      have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castFarspawn w =>
      have hc := hch .farspawn 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castBlockade anc h' =>
      have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castShield w =>
      have hc := hch .shield 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castProtection w =>
      have hc := hch .protection 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPersistent w =>
      have hc := hch .persistent 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castDrain =>
      have hc := hch .drain 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castTaunt w =>
      have hc := hch .taunt 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSticky w =>
      have hc := hch .sticky 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castAbsorb w =>
      have hc := hch .absorb 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castUndying w =>
      have hc := hch .undying 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSoulCatcher w =>
      have hc := hch .soul_catcher 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
  have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      DoomSkipRel I e sd sa → CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
      (∀ a ∈ ls, actTouchesEnemy a e = false) → FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ DoomSkipRel I e sd_end sm := by
    intro sd sa sm ls hR hcl hnr hne hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hne a List.mem_cons_self) hen
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnr z (List.mem_cons_of_mem _ hz)) (fun z hz => hne z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  have hch0 : chargeSpell s .impending_doom (I.typeStats (I.eType e)).ward =
      { s with hand := (chargeSpell s .impending_doom (I.typeStats (I.eType e)).ward).hand,
               mana := (chargeSpell s .impending_doom (I.typeStats (I.eType e)).ward).mana,
               repeatActive := (chargeSpell s .impending_doom (I.typeStats (I.eType e)).ward).repeatActive } := by
    unfold chargeSpell; split_ifs <;> rfl
  have hinit : DoomSkipRel I e s (apply I s (.castImpendingDoom e)) :=
    ⟨skipSpellPay_init s .impending_doom (I.typeStats (I.eType e)).ward hrep0 hen_p.2.2.2.2.1,
     by simp only [apply]; rw [hch0]⟩
  have hrep_a : (apply I s (.castImpendingDoom e)).repeatActive = false := by
    simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  have hphi0 : 0 ≤ (apply I s (.castImpendingDoom e)).mana + ((apply I s (.castImpendingDoom e)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit hclean hnoRep hnoE hex_L
  have he_eq := fullExec_unmentioned_enemy_eq I e hnoE hex_d
  have hbc_end : eBannerCount I sd_end e = eBannerCount I s e := by
    unfold eBannerCount; rw [he_eq.2.2.2.1]
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castImpendingDoom e) :=
    ⟨he_eq.1.trans hen_p.1, hen_p.2.1, he_eq.2.2.1.symm ▸ hen_p.2.2.1, hbc_end.symm ▸ hen_p.2.2.2.1, hpay⟩
  have hche : chargeSpell sd_end .impending_doom (I.typeStats (I.eType e)).ward =
      { sd_end with hand := (chargeSpell sd_end .impending_doom (I.typeStats (I.eType e)).ward).hand,
                    mana := (chargeSpell sd_end .impending_doom (I.typeStats (I.eType e)).ward).mana,
                    repeatActive := (chargeSpell sd_end .impending_doom (I.typeStats (I.eType e)).ward).repeatActive } := by
    unfold chargeSpell; split_ifs <;> rfl
  have heq : apply I sd_end (.castImpendingDoom e) = s_mid := by
    simp only [apply]; rw [hche]; dsimp only
    rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2]
  rw [← heq]
  exact fullExec_append hex_d (.cons hen_end (.nil _))

-- =========================================================================
-- SECTION 9: `Stage2CausallyMinimal` & STRONG-INDUCTION PASS 4 DRIVER
-- =========================================================================

theorem sameExceptMoveRem_to_univ {U E S H T : Type} [Fintype U] [Fintype S] [DecidableEq U] [DecidableEq S]
    {B : Finset (FUnit U S)} {s₁ s₂ : FullTurnSt U E S H T}
    (h : SameExceptMoveRem B s₁ s₂) : SameExceptMoveRem Finset.univ s₁ s₂ :=
  ⟨h.1, fun _ h' => absurd (Finset.mem_univ _) h', fun _ h' => absurd (Finset.mem_univ _) h'⟩

theorem sameExceptMoveRem_eFate_fht {U E S H T : Type} [DecidableEq U] [DecidableEq S] [DecidableEq H]
    {B : Finset (FUnit U S)} {s₁ s₂ : FullTurnSt U E S H T}
    (h : SameExceptMoveRem B s₁ s₂) :
    s₂.eFate = s₁.eFate ∧ friendlyHexType s₂ = friendlyHexType s₁ := by
  refine ⟨by rw [h.1], funext fun hx => ?_⟩
  unfold friendlyHexType; rw [h.1]


end Pass4Commutation

end Minions.SpellPipelineComplete
