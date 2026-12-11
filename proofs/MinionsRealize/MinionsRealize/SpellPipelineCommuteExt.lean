import MinionsRealize.SpellPipelineCommute

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

section Pass4CommuteExt

attribute [local simp] noteAction_fLastTarget noteAction_fFlurryRem noteAction_fStarRem
  noteAction_eDmg noteAction_eCrit noteAction_eForceBack noteAction_eAbsorb noteAction_eUndying
  noteAction_eSoulCatcher noteAction_eTaunt noteAction_eDur noteAction_oppManaDrains
  noteAction_necroWin noteAction_souls

-- =========================================================================
-- SHARED STRUCTURAL HELPERS FOR EXTENDED PASS 4 COMMUTATION (B2-RESIDUAL)
-- =========================================================================

theorem chargeSpell_eq_struct {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wc : ℕ) :
    chargeSpell s sp wc =
      { s with hand := (chargeSpell s sp wc).hand,
               mana := (chargeSpell s sp wc).mana,
               repeatActive := (chargeSpell s sp wc).repeatActive } := by
  unfold chargeSpell; split_ifs <;> rfl

/-- Along any `FullExec I sa ls sb` where no action targets hex `h` (`actTargetsHex a h = false`):
- `¬ isOccupied sa h → ¬ isOccupied sb h`
- `h ∉ sa.blockades → h ∉ sb.blockades`
- `∀ τ, sb.terrains τ = some h → sa.terrains τ = some h` (no new terrain placed on `h`).
In particular, this preserves BOTH `isEmptyPlain I _ h ∧ h ∉ blockades` (for `castBlockade`)
AND `¬ isOccupied _ h ∧ canEnterHex st I.water terrains blockades h` (for Cat 2a displacements)! -/
theorem fullExec_untargeted_hex_preserved {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (h : H)
    {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)}
    (hno0 : ¬ isOccupied sa h)
    (hnoH : ∀ a ∈ ls, actTargetsHex a h = false)
    (hex : FullExec I sa ls sb) :
    ¬ isOccupied sb h ∧
    (h ∉ sa.blockades → h ∉ sb.blockades) ∧
    (∀ τ, sb.terrains τ = some h → sa.terrains τ = some h) := by
  have hstep : ∀ (x : FullTurnSt U E S H T) (a : FullAct U E S H T),
      enabled I x a → ¬ isOccupied x h → actTargetsHex a h = false →
      ¬ isOccupied (apply I x a) h ∧
      (h ∉ x.blockades → h ∉ (apply I x a).blockades) ∧
      (∀ τ, (apply I x a).terrains τ = some h → x.terrains τ = some h) := by
    intro x a hen hno hnh
    have hkc : ∀ (y : FullTurnSt U E S H T) e', ¬ isOccupied y h →
        ¬ isOccupied (applyKillCore I y e') h ∧
        (applyKillCore I y e').blockades = y.blockades ∧
        (applyKillCore I y e').terrains = y.terrains := by
      intro y e' hno'; unfold applyKillCore; split_ifs
      · exact ⟨hno', rfl, rfl⟩
      · refine ⟨?_, rfl, rfl⟩
        rintro (⟨w, hw, hp⟩ | ⟨e, hf, hp⟩)
        · exact hno' (Or.inl ⟨w, hw, hp⟩)
        · by_cases heq : e = e'
          · subst heq; simp at hf
          · dsimp only at hf; rw [Function.update_of_ne heq] at hf; exact hno' (Or.inr ⟨e, hf, hp⟩)
    have hke : ∀ (y : FullTurnSt U E S H T) e', ¬ isOccupied y h →
        ¬ isOccupied (applyKillEnemy I y e') h ∧
        (applyKillEnemy I y e').blockades = y.blockades ∧
        (applyKillEnemy I y e').terrains = y.terrains := by
      intro y e' hno'; unfold applyKillEnemy; dsimp only; split_ifs
      · refine ⟨?_, rfl, rfl⟩
        rintro (⟨w, hw, hp⟩ | ⟨e, hf, hp⟩)
        · exact hno' (Or.inl ⟨w, hw, hp⟩)
        · by_cases heq : e = e'
          · subst heq; simp at hf
          · dsimp only at hf; rw [Function.update_of_ne heq] at hf; exact hno' (Or.inr ⟨e, hf, hp⟩)
      · exact hkc _ e' hno'
      · refine ⟨?_, rfl, rfl⟩
        rintro (⟨w, hw, hp⟩ | ⟨e, hf, hp⟩)
        · exact hno' (Or.inl ⟨w, hw, hp⟩)
        · by_cases heq : e = e'
          · subst heq; simp at hf
          · dsimp only at hf; rw [Function.update_of_ne heq] at hf; exact hno' (Or.inr ⟨e, hf, hp⟩)
      · exact hkc _ e' hno'
    have hdm : ∀ (y : FullTurnSt U E S H T) e' d, ¬ isOccupied y h →
        ¬ isOccupied (applyDirectDmg I y e' d) h ∧
        (applyDirectDmg I y e' d).blockades = y.blockades ∧
        (applyDirectDmg I y e' d).terrains = y.terrains := by
      intro y e' d hno'; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke _ e' hno'
      · exact ⟨hno', rfl, rfl⟩
    have hun : ∀ (y : FullTurnSt U E S H T) e' p', ¬ isOccupied y h →
        ¬ isOccupied (applyUnsummonEnemy I y e' p') h ∧
        (applyUnsummonEnemy I y e' p').blockades = y.blockades ∧
        (applyUnsummonEnemy I y e' p').terrains = y.terrains := by
      intro y e' p' hno'; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm _ e' _ hno'
      · exact ⟨hno', rfl, rfl⟩
      · exact hke _ e' hno'
      · refine ⟨?_, rfl, rfl⟩
        rintro (⟨w, hw, hp⟩ | ⟨e, hf, hp⟩)
        · exact hno' (Or.inl ⟨w, hw, hp⟩)
        · by_cases heq : e = e'
          · subst heq; simp at hf
          · dsimp only at hf; rw [Function.update_of_ne heq] at hf; exact hno' (Or.inr ⟨e, hf, hp⟩)
    have hcs : ∀ (y : FullTurnSt U E S H T) u e' d isSt, ¬ isOccupied y h →
        ¬ isOccupied (applyCombatStrike I y u e' d isSt) h ∧
        (applyCombatStrike I y u e' d isSt).blockades = y.blockades ∧
        (applyCombatStrike I y u e' d isSt).terrains = y.terrains := by
      intro y u e' d isSt hno'
      have hno0' : ¬ isOccupied (noteAction y u) h := by rw [noteAction_eq_struct]; exact hno'
      have hb0' : (noteAction y u).blockades = y.blockades := noteAction_blockades y u
      have ht0' : (noteAction y u).terrains = y.terrains := noteAction_terrains y u
      unfold applyCombatStrike; dsimp only
      by_cases hA : e' ∈ (noteAction y u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨hno0', hb0', ht0'⟩
      · simp only [hA, ↓reduceIte]
        let s2 := { noteAction y u with
          fAttacked := insert u (noteAction y u).fAttacked
          fLastTarget := Function.update (noteAction y u).fLastTarget u (some e')
          eCrit := if decide (0 < (noteAction y u).eCrit e') then Function.update (noteAction y u).eCrit e' ((noteAction y u).eCrit e' - 1) else (noteAction y u).eCrit }
        have hno2 : ¬ isOccupied s2 h := hno0'
        cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have r := hdm s2 e' (if decide (0 < (noteAction y u).eCrit e') then 2 * d else d) hno2
          exact ⟨r.1, r.2.1.trans hb0', r.2.2.trans ht0'⟩
        · simp only [↓reduceIte]
          have r := hun s2 e' (if decide (0 < (noteAction y u).eCrit e') then 2 else 1) hno2
          exact ⟨r.1, r.2.1.trans hb0', r.2.2.trans ht0'⟩
    have hch_no : ∀ sp wc, ¬ isOccupied (chargeSpell x sp wc) h := by
      intro sp wc; rw [chargeSpell_eq_struct]; exact hno
    have hch_bt : ∀ sp wc, (chargeSpell x sp wc).blockades = x.blockades ∧ (chargeSpell x sp wc).terrains = x.terrains := by
      intro sp wc; rw [chargeSpell_eq_struct]; exact ⟨rfl, rfl⟩
    cases a with
    | move w h' steps =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      refine ⟨?_, fun hb => by simpa [apply, noteAction_blockades] using hb,
              fun τ hτ => by simpa [apply, noteAction_terrains] using hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · simp only [apply, noteAction_fAlive, noteAction_fPos] at hu hp
        by_cases hwu : u = w
        · subst hwu; simp [Function.update_self] at hp; exact hne hp
        · rw [Function.update_of_ne hwu] at hp; exact hno (Or.inl ⟨u, hu, hp⟩)
      · exact hno (Or.inr ⟨e, by simpa [apply, noteAction_eFate] using hf, by simpa [apply, noteAction_ePos] using hp⟩)
    | moveCycle M dest =>
      have hne : ∀ u ∈ M, dest u ≠ h := fun u hu hEq => by
        simp only [actTargetsHex, decide_eq_false_iff_not, not_exists, not_and] at hnh; exact hnh u hu hEq
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · simp only [apply] at hu hp; split_ifs at hp with hM
        · exact hne u hM hp
        · exact hno (Or.inl ⟨u, hu, hp⟩)
      · exact hno (Or.inr ⟨e, hf, hp⟩)
    | attack w e fa =>
      simp only [apply]; split_ifs
      · have r := hcs { x with fStarRem := Function.update x.fStarRem w (x.fStarRem w - 1) } w e 1 true hno
        exact ⟨r.1, fun hb => by rw [r.2.1]; exact hb, fun τ hτ => by rw [← r.2.2]; exact hτ⟩
      · have r := hcs { x with fFlurryRem := Function.update x.fFlurryRem w (x.fFlurryRem w - fa) } w e fa false hno
        exact ⟨r.1, fun hb => by rw [r.2.1]; exact hb, fun τ hτ => by rw [← r.2.2]; exact hτ⟩
      · have r := hcs x w e (fStats I x w).attack false hno
        exact ⟨r.1, fun hb => by rw [r.2.1]; exact hb, fun τ hτ => by rw [← r.2.2]; exact hτ⟩
    | exile w =>
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · exact hno (Or.inl ⟨u, Finset.mem_of_mem_erase hu, hp⟩)
      · exact hno (Or.inr ⟨e, hf, hp⟩)
    | spawnUnit slot t h' anc =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      refine ⟨?_, fun hb => by simpa [apply, noteAction_blockades] using hb,
              fun τ hτ => by simpa [apply, noteAction_terrains] using hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · simp only [apply, Finset.mem_insert, noteAction_fAlive, noteAction_fPos] at hu hp
        rcases hu with rfl | hu'
        · simp [Function.update_self] at hp; exact hne hp
        · by_cases hEq : u = Sum.inr slot
          · subst hEq; simp [Function.update_self] at hp; exact hne hp
          · rw [Function.update_of_ne hEq] at hp; exact hno (Or.inl ⟨u, hu', hp⟩)
      · exact hno (Or.inr ⟨e, by simpa [apply, noteAction_eFate] using hf, by simpa [apply, noteAction_ePos] using hp⟩)
    | discard _ => exact ⟨hno, id, fun _ hτ => hτ⟩
    | castFester e =>
      have r := hdm (chargeSpell x .fester (I.typeStats (I.eType e)).ward) e 1 (hch_no .fester (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .fester (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castDismember e =>
      have r := hdm (chargeSpell x .dismember (I.typeStats (I.eType e)).ward) e 3 (hch_no .dismember (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .dismember (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castUnsummon e =>
      have r := hun (chargeSpell x .unsummon (I.typeStats (I.eType e)).ward) e 1 (hch_no .unsummon (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .unsummon (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castWildCardDmg e =>
      have r := hdm (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1 (hch_no .wild_card (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .wild_card (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castWildCardUnsummon e =>
      have r := hun (chargeSpell x .wild_card (I.typeStats (I.eType e)).ward) e 1 (hch_no .wild_card (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .wild_card (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castCleave w e =>
      have r := hcs (chargeSpell x .cleave (I.typeStats (I.eType e)).ward) w e 1 false (hch_no .cleave (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .cleave (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castSunder w e =>
      have r := hcs (chargeSpell x .sunder (I.typeStats (I.eType e)).ward) w e 2 false (hch_no .sunder (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .sunder (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castIntoTheVoid w e =>
      have r := hcs (chargeSpell x .into_the_void (I.typeStats (I.eType e)).ward) w e 1 true (hch_no .into_the_void (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .into_the_void (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castUnholyMight w e =>
      have r := hcs (chargeSpell x .unholy_might (I.typeStats (I.eType e)).ward) w e 1 true (hch_no .unholy_might (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .unholy_might (I.typeStats (I.eType e)).ward
      exact ⟨r.1, fun hb => by rw [apply, r.2.1, bt.1]; exact hb, fun τ hτ => by rw [apply, r.2.2, bt.2] at hτ; exact hτ⟩
    | castStumble e h' | castDoubleStumble e h' | castForceBack e h' | castWildCardMove e h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [chargeSpell_eq_struct]
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e', hf, hp⟩)
      · exact hno (Or.inl ⟨u, hu, hp⟩)
      · dsimp only at hf hp; by_cases hEq : e' = e
        · subst hEq; simp [Function.update_self] at hp; exact hne hp
        · rw [Function.update_of_ne hEq] at hp; exact hno (Or.inr ⟨e', hf, hp⟩)
    | castTrap e h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      have r := hdm (chargeSpell x .trap (I.typeStats (I.eType e)).ward) e 1 (hch_no .trap (I.typeStats (I.eType e)).ward)
      have bt := hch_bt .trap (I.typeStats (I.eType e)).ward
      simp only [apply]; split_ifs
      · refine ⟨?_, fun hb => by dsimp only; rw [r.2.1, bt.1]; exact hb,
                fun τ hτ => by dsimp only at hτ; rw [r.2.2, bt.2] at hτ; exact hτ⟩
        rintro (⟨u, hu, hp⟩ | ⟨e', hf, hp⟩)
        · exact r.1 (Or.inl ⟨u, hu, hp⟩)
        · dsimp only at hf hp; by_cases hEq : e' = e
          · subst hEq; simp [Function.update_self] at hp; exact hne hp
          · rw [Function.update_of_ne hEq] at hp; exact r.1 (Or.inr ⟨e', hf, hp⟩)
      · exact ⟨r.1, fun hb => by rw [r.2.1, bt.1]; exact hb, fun τ hτ => by rw [r.2.2, bt.2] at hτ; exact hτ⟩
    | castNormalize τ =>
      simp only [apply]; rw [chargeSpell_eq_struct]
      refine ⟨hno, id, fun τ' hτ' => ?_⟩
      by_cases hEq : τ' = τ
      · subst hEq; simp [Function.update_self] at hτ'
      · rw [Function.update_of_ne hEq] at hτ'; exact hτ'
    | castTerrain τ anc h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [noteAction_eq_struct, chargeSpell_eq_struct]
      refine ⟨hno, id, fun τ' hτ' => ?_⟩
      by_cases hEq : τ' = τ
      · subst hEq; simp [Function.update_self] at hτ'; exact absurd hτ' hne
      · rw [Function.update_of_ne hEq] at hτ'; exact hτ'
    | castTerraformFriendly τ anc h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [noteAction_eq_struct, chargeSpell_eq_struct]
      refine ⟨hno, id, fun τ' hτ' => ?_⟩
      by_cases hEq : τ' = τ
      · subst hEq; simp [Function.update_self] at hτ'; exact absurd hτ' hne
      · rw [Function.update_of_ne hEq] at hτ'; exact hτ'
    | castTerraformEnemy τ e h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [chargeSpell_eq_struct]
      refine ⟨hno, id, fun τ' hτ' => ?_⟩
      by_cases hEq : τ' = τ
      · subst hEq; simp [Function.update_self] at hτ'; exact absurd hτ' hne
      · rw [Function.update_of_ne hEq] at hτ'; exact hτ'
    | castReposition w h' | castRetreat w h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [chargeSpell_eq_struct]
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · dsimp only at hu hp; by_cases hwu : u = w
        · subst hwu; simp [Function.update_self] at hp; exact hne hp
        · rw [Function.update_of_ne hwu] at hp; exact hno (Or.inl ⟨u, hu, hp⟩)
      · exact hno (Or.inr ⟨e, hf, hp⟩)
    | castPortal w₁ w₂ =>
      simp only [apply]; rw [chargeSpell_eq_struct]
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · dsimp only at hu hp; by_cases h2 : u = w₂
        · subst h2; simp [Function.update_self] at hp; exact hno (Or.inl ⟨w₁, hen.1, hp⟩)
        · rw [Function.update_of_ne h2] at hp
          by_cases h1 : u = w₁
          · subst h1; simp [Function.update_self] at hp; exact hno (Or.inl ⟨w₂, hen.2.1, hp⟩)
          · rw [Function.update_of_ne h1] at hp; exact hno (Or.inl ⟨u, hu, hp⟩)
      · exact hno (Or.inr ⟨e, hf, hp⟩)
    | castRaiseZombie anc slot h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [noteAction_eq_struct, chargeSpell_eq_struct]
      refine ⟨?_, id, fun _ hτ => hτ⟩
      rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · dsimp only at hu hp; simp only [Finset.mem_insert] at hu
        rcases hu with rfl | hu'
        · simp [Function.update_self] at hp; exact hne hp
        · by_cases hEq : u = Sum.inr slot
          · subst hEq; simp [Function.update_self] at hp; exact hne hp
          · rw [Function.update_of_ne hEq] at hp; exact hno (Or.inl ⟨u, hu', hp⟩)
      · exact hno (Or.inr ⟨e, hf, hp⟩)
    | castBlockade anc h' =>
      have hne : h' ≠ h := fun hEq => by subst hEq; simp [actTargetsHex] at hnh
      simp only [apply]; rw [chargeSpell_eq_struct]
      exact ⟨hno, fun hb hmem => by simp only [Finset.mem_insert] at hmem; rcases hmem with rfl | hb'; exact hne rfl; exact hb hb',
             fun _ hτ => hτ⟩
    | _ => simp only [apply]; rw [chargeSpell_eq_struct]; exact ⟨hno, id, fun _ hτ => hτ⟩
  induction hex with
  | nil _ => exact ⟨hno0, id, fun _ hτ => hτ⟩
  | @cons x _ a tl hen _ ih =>
    have h1 := hstep x a hen hno0 (hnoH a List.mem_cons_self)
    have h2 := ih h1.1 (fun z hz => hnoH z (List.mem_cons_of_mem _ hz))
    exact ⟨h2.1, fun hb => h2.2.1 (h1.2.1 hb), fun τ hτ => h1.2.2 τ (h2.2.2 τ hτ)⟩

-- =========================================================================
-- FAMILY 1: `.castBlockade anc h` → COMMUTE PAST `L4` TO STAGE 4 (`t_pcb`)
-- =========================================================================

def BlockadeSkipRel {U E S H T : Type} [DecidableEq H]
    (h : H) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay .blockade 0 sd sa ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 blockades := insert h sd.blockades }

/-- **Family 1 (`commute_blockade_past_block`)**: Commute `.castBlockade anc h` past any clean,
repeat-free block `L` that never targets `h` and never moves/exhausts/exiles `anc`, producing the
**EXACT** same final state! -/
theorem commute_blockade_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (anc : FUnit U S) (h : H)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castBlockade anc h))
    (hex_L : FullExec I (apply I s (.castBlockade anc h)) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoH : ∀ a ∈ L, actTargetsHex a h = false)
    (hnoAnc : ∀ a ∈ L, actMovesW a anc = false ∧ actExhaustsOrExiles a anc = false) :
    FullExec I s (L ++ [.castBlockade anc h]) s_mid ∧
    (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s (.castBlockade anc h)) l₁ xa →
      FullExec I s l₁ xd → xd.eFate = xa.eFate) := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      BlockadeSkipRel h xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      a ≠ .castRepeat → actTargetsHex a h = false → enabled I xa a →
      enabled I xd a ∧ BlockadeSkipRel h (apply I xd a) (apply I xa a) := by
    intro xd xa a ⟨hpayR, hst⟩ hnd hnmw hnr hnh hen
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya → canPaySpell ya sp' wc' →
        BlockadeSkipRel h (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hp0, hst0⟩ hcp
      have hcd := chargeSpell_eq_struct yd sp' wc'
      have hca := chargeSpell_eq_struct ya sp' wc'
      refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, ?_⟩
      generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
      generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
      rw [hca, hcd, hst0]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (noteAction yd u) (noteAction ya u) := by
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
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (applyKillCore I yd e') (applyKillCore I ya e') := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
      intro e' d yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
      intro e' p' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm e' _ ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
      · exact hke e' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        BlockadeSkipRel h yd ya →
        BlockadeSkipRel h (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
      intro u e' d isSt yd ya hr
      have hn := hna u hr; obtain ⟨hp0, hst0⟩ := hn
      generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
      have hbase : BlockadeSkipRel h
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
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ hbase
        · simp only [↓reduceIte]; exact hun e' _ hbase
    have hr0 : BlockadeSkipRel h xd xa := ⟨hpayR, hst⟩
    have hBsub : xd.blockades ⊆ insert h xd.blockades := Finset.subset_insert h xd.blockades
    have hce_sub : ∀ st h', canEnterHex st I.water xd.terrains (insert h xd.blockades) h' →
        canEnterHex st I.water xd.terrains xd.blockades h' :=
      fun _ _ hc => ⟨fun hb => hc.1 (hBsub hb), hc.2.1, hc.2.2⟩
    have hwp_sub : ∀ st k h1 h2,
        WalkPath I.adj st I.water xd.terrains (insert h xd.blockades) (enemyHexes xd) k h1 h2 →
        WalkPath I.adj st I.water xd.terrains xd.blockades (enemyHexes xd) k h1 h2 :=
      fun _ _ _ _ hw => walkPath_mono_obstacles hBsub Finset.Subset.rfl (fun _ _ hτ => hτ) hw
    generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hpayR hst hen hr0
    subst hst
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castRepeat => exact False.elim (hnr rfl)
    | move w h' steps =>
      have hn := hna w hr0
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hwp_sub _ _ _ _ hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | moveCycle M dest =>
      exact ⟨⟨hen.1, hen.2.1, fun w hw => let h0 := hen.2.2.1 w hw;
                ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, hwp_sub _ _ _ _ h0.2.2.2.2.2⟩,
              hen.2.2.2.1, hen.2.2.2.2⟩,
             hpayR, rfl⟩
    | exile w => exact ⟨hen, hpayR, rfl⟩
    | attack u e' fa =>
      refine ⟨hen, ?_⟩
      have hfs : fStats I { xd with hand := ha, mana := ma, repeatActive := ra, blockades := insert h xd.blockades } u = fStats I xd u := rfl
      simp only [apply, hfs]; split_ifs
      · exact hcs u e' 1 true (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, rfl⟩
      · exact hcs u e' fa false (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, rfl⟩
      · exact hcs u e' (fStats I xd u).attack false hr0
    | spawnUnit slot t h' anc' =>
      have hn := hna anc' hr0; have hst1 := hn.2
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hce_sub _ _ hen.2.2.2.1, hen.2.2.2.2⟩, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, blockades := insert h xd.blockades } anc' = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]; rfl
    | castRaiseZombie anc' slot h' =>
      have hn := hna anc' (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
      have hst1 := hn.2
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
               hce_sub _ _ hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, blockades := insert h xd.blockades } .raise_zombie 0) anc' = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]
    | castTerrain τ anc' h' =>
      have hn := hna anc' (hch τ.spellId 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformFriendly τ anc' h' =>
      have hn := hna anc' (hch .terraform 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformEnemy τ e' h' =>
      have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castCleave u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 false (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castSunder u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 2 false (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castIntoTheVoid u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castUnholyMight u e' =>
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castFester e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .fester _ hr0 hen.2.2.2)⟩
    | castDismember e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 3 (hch .dismember _ hr0 hen.2.2.2)⟩
    | castUnsummon e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .unsummon _ hr0 hen.2.2.2)⟩
    | castWildCardDmg e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castWildCardUnsummon e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castStumble e' h' =>
      have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castDoubleStumble e' h' =>
      have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castForceBack e' h' =>
      have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWildCardMove e' h' =>
      have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castTrap e' h' =>
      have hc := hch .trap _ hr0 hen.2.2.2.2
      have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, blockades := insert h xd.blockades } .trap (I.typeStats (I.eType e')).ward).eDmg =
                 (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2]
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, fun hlt => let h0 := hen.2.2.2.1 hlt; ⟨h0.1, h0.2.1, hce_sub _ _ h0.2.2⟩,
               skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
      simp only [apply, hed]; split_ifs
      · have hd := hdm e' 1 hc; exact ⟨hd.1, by rw [hd.2]⟩
      · exact hdm e' 1 hc
    | castReposition w h' =>
      have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hce_sub _ _ hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castRetreat w h' =>
      have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPortal w₁ w₂ =>
      have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.1, hce_sub _ _ hen.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castBlockade anc' h' =>
      have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, fun hb => hen.2.2.2.2.1 (hBsub hb), skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact Finset.insert_comm h' h _⟩⟩
    | castImpendingDoom e' =>
      have hc := hch .impending_doom _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castNormalize τ =>
      have hc := hch .normalize 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castSpawnGrant w =>
      have hc := hch .spawn 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castLesserSpawn w =>
      have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castFarspawn w =>
      have hc := hch .farspawn 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castShield w =>
      have hc := hch .shield 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castProtection w =>
      have hc := hch .protection 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castPersistent w =>
      have hc := hch .persistent 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWeaken e' =>
      have hc := hch .weaken _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castNerf e' =>
      have hc := hch .nerf _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castRayOfEnfeeblement e' =>
      have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castFreezeRay e' =>
      have hc := hch .freeze_ray _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castLumbering e' =>
      have hc := hch .lumbering _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castShackle e' =>
      have hc := hch .shackle _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    | castWingClip e' =>
      have hc := hch .wing_clip _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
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
      BlockadeSkipRel h sd sa → CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
      (∀ a ∈ ls, actTargetsHex a h = false) → FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ BlockadeSkipRel h sd_end sm := by
    intro sd sa sm ls hR hcl hnr hnh hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hnh a List.mem_cons_self) hen
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnr z (List.mem_cons_of_mem _ hz)) (fun z hz => hnh z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  have hinit : BlockadeSkipRel h s (apply I s (.castBlockade anc h)) :=
    ⟨skipSpellPay_init s .blockade 0 hrep0 hen_p.2.2.2.2.2.1,
     by simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrep_a : (apply I s (.castBlockade anc h)).repeatActive = false := by
    simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  have hphi0 : 0 ≤ (apply I s (.castBlockade anc h)).mana + ((apply I s (.castBlockade anc h)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2.2
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit hclean hnoRep hnoH hex_L
  have hanc_end := fullExec_preserves_alive_pos_unexh I anc hen_p.1 hnoAnc hex_d
  have hhex_end := fullExec_untargeted_hex_preserved I h hen_p.2.2.2.1.1 hnoH hex_d
  have hemp_end : isEmptyPlain I sd_end h :=
    ⟨hhex_end.1, hen_p.2.2.2.1.2.1, hen_p.2.2.2.1.2.2.1,
     fun ⟨τ, hτ⟩ => hen_p.2.2.2.1.2.2.2 ⟨τ, hhex_end.2.2 τ hτ⟩⟩
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castBlockade anc h) :=
    ⟨hanc_end.1, hanc_end.2.1 hen_p.2.1, hanc_end.2.2.symm ▸ hen_p.2.2.1, hemp_end, hhex_end.2.1 hen_p.2.2.2.2.1, hpay⟩
  have heq : apply I sd_end (.castBlockade anc h) = s_mid := by
    simp only [apply]; rw [chargeSpell_eq_struct]; dsimp only
    rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2]
  refine ⟨by rw [← heq]; exact fullExec_append hex_d (.cons hen_end (.nil _)), ?_⟩
  intro l₁ l₂ xa xd hL hex_a hex_d1
  obtain ⟨xd', hex_d1', hR1⟩ := hrun hinit
    (fun z hz => hclean z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoRep z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoH z (hL ▸ List.mem_append_left _ hz)) hex_a
  have hdet := fullExec_det hex_d1 hex_d1'; subst hdet
  rw [hR1.2]

-- =========================================================================
-- FAMILY 2: `.castShield w` / `.castProtection w` / `.castPersistent w`
-- → COMMUTE PAST `L4` TO STAGE 4 (`t_pcb`)
-- =========================================================================

def FDurBuffSkipRel {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (sp : SpellId) (w : FUnit U S) (f : FriendlyDurs → FriendlyDurs)
    (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay sp 0 sd sa ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 fDur := Function.update sd.fDur w (f (sd.fDur w)) }

/-- **Family 2 (`commute_fDurBuff_past_block`)**: Commute `.castShield w`, `.castProtection w`, or
`.castPersistent w` past any clean, repeat-free block `L` that never mentions `w` (`actMentionsW a w = false`),
producing the **EXACT** same final state! -/
theorem commute_fDurBuff_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {p : FullAct U E S H T} {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hp : p = .castShield w ∨ p = .castProtection w ∨ p = .castPersistent w)
    (hen_p : enabled I s p)
    (hex_L : FullExec I (apply I s p) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoW : ∀ a ∈ L, actMentionsW a w = false) :
    FullExec I s (L ++ [p]) s_mid ∧
    (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s p) l₁ xa →
      FullExec I s l₁ xd → xd.eFate = xa.eFate) := by
  have hgen : ∀ (sp : SpellId) (f : FriendlyDurs → FriendlyDurs),
      (∀ d, (f d).sticky = d.sticky) →
      (∀ d, (f d).bannerCount = d.bannerCount) →
      (enabled I s p ↔ w ∈ s.fAlive ∧ fIsMinion I s w = true ∧ canPaySpell s sp 0) →
      (∀ x, enabled I x p ↔ w ∈ x.fAlive ∧ fIsMinion I x w = true ∧ canPaySpell x sp 0) →
      (∀ x, apply I x p = let s1 := chargeSpell x sp 0; { s1 with fDur := Function.update s1.fDur w (f (s1.fDur w)) }) →
      FullExec I s (L ++ [p]) s_mid ∧
      (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s p) l₁ xa →
        FullExec I s l₁ xd → xd.eFate = xa.eFate) := by
    intro sp f hf_st hf_bc _ hen_iff happ_eq
    have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
        FDurBuffSkipRel sp w f xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
        a ≠ .castRepeat → actMentionsW a w = false → enabled I xa a →
        enabled I xd a ∧ FDurBuffSkipRel sp w f (apply I xd a) (apply I xa a) := by
      intro xd xa a ⟨hpayR, hst⟩ hnd hnmw hnr hnw hen
      have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya → canPaySpell ya sp' wc' →
          FDurBuffSkipRel sp w f (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
        intro sp' wc' yd ya ⟨hp0, hst0⟩ hcp
        have hcd := chargeSpell_eq_struct yd sp' wc'
        have hca := chargeSpell_eq_struct ya sp' wc'
        refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, ?_⟩
        generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
        generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
        rw [hca, hcd, hst0]
      have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (noteAction yd u) (noteAction ya u) := by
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
      have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (applyKillCore I yd e') (applyKillCore I ya e') := by
        intro e' yd ya ⟨hp0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, rfl⟩
      have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
        intro e' yd ya ⟨hp0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyKillEnemy; dsimp only; split_ifs
        · exact ⟨hp0, rfl⟩
        · exact hkc e' ⟨hp0, rfl⟩
        · exact ⟨hp0, rfl⟩
        · exact hkc e' ⟨hp0, rfl⟩
      have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
        intro e' d yd ya ⟨hp0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
        · exact hke e' ⟨hp0, rfl⟩
        · exact ⟨hp0, rfl⟩
      have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
        intro e' p' yd ya ⟨hp0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyUnsummonEnemy; dsimp only; split_ifs
        · exact hdm e' _ ⟨hp0, rfl⟩
        · exact ⟨hp0, rfl⟩
        · exact hke e' ⟨hp0, rfl⟩
        · exact ⟨hp0, rfl⟩
      have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
          FDurBuffSkipRel sp w f yd ya →
          FDurBuffSkipRel sp w f (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
        intro u e' d isSt yd ya hr
        have hn := hna u hr; obtain ⟨hp0, hst0⟩ := hn
        generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
        have hbase : FDurBuffSkipRel sp w f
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
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ hbase
          · simp only [↓reduceIte]; exact hun e' _ hbase
      have hr0 : FDurBuffSkipRel sp w f xd xa := ⟨hpayR, hst⟩
      generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hpayR hst hen hr0
      subst hst
      have hfd_ne : ∀ u, u ≠ w → (Function.update xd.fDur w (f (xd.fDur w))) u = xd.fDur u :=
        fun u hne => Function.update_of_ne hne _ _
      have hfs_ne : ∀ u, u ≠ w → fStats I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } u = fStats I xd u :=
        fun u hne => by unfold fStats; dsimp only; rw [hfd_ne u hne]
      have hbc_ne : ∀ u, u ≠ w → fBannerCount I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } u = fBannerCount I xd u :=
        fun u hne => by unfold fBannerCount; dsimp only; rw [hfd_ne u hne]
      have hes_eq : ∀ e', eStats I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } e' = eStats I xd e' := by
        intro e'; unfold eStats enemyStickyAdj; dsimp only; congr 1
        apply decide_eq_decide.mpr; constructor <;> rintro ⟨u, hu, hs, ha'⟩ <;> refine ⟨u, hu, ?_, ha'⟩
        · by_cases hwu : u = w
          · subst hwu; simpa [Function.update_self, hf_st] using hs
          · simpa [Function.update_of_ne hwu] using hs
        · by_cases hwu : u = w
          · subst hwu; simpa [Function.update_self, hf_st] using hs
          · simpa [Function.update_of_ne hwu] using hs
      have hupd_comm : ∀ (fd : FUnit U S → FriendlyDurs) (u : FUnit U S) (g : FriendlyDurs → FriendlyDurs), u ≠ w →
          Function.update (Function.update fd w (f (fd w))) u (g ((Function.update fd w (f (fd w))) u)) =
          Function.update (Function.update fd u (g (fd u))) w (f ((Function.update fd u (g (fd u))) w)) := by
        intro fd u g hne; funext x
        by_cases h1 : x = u
        · subst h1; simp [Function.update_of_ne hne]
        · by_cases h2 : x = w
          · subst h2; simp [Function.update_of_ne h1]
          · simp [Function.update_of_ne h1, Function.update_of_ne h2]
      have hupd_const : ∀ (u : FUnit U S) (v : FriendlyDurs), u ≠ w →
          Function.update (Function.update xd.fDur w (f (xd.fDur w))) u v =
          Function.update (Function.update xd.fDur u v) w (f ((Function.update xd.fDur u v) w)) := by
        intro u v hne; funext x
        by_cases h1 : x = u
        · subst h1; simp [Function.update_of_ne hne]
        · by_cases h2 : x = w
          · subst h2; simp [Function.update_of_ne h1]
          · simp [Function.update_of_ne h1, Function.update_of_ne h2]
      cases a with
      | discard sp' => exact False.elim (hnd sp' rfl)
      | castManaWell => exact False.elim (hnmw rfl)
      | castRepeat => exact False.elim (hnr rfl)
      | move u h' steps =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hn := hna u hr0
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
                hfs_ne u hne ▸ hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩,
               ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
      | moveCycle M dest =>
        have hne : ∀ u ∈ M, u ≠ w := fun u hu hEq => by subst hEq; simp [actMentionsW, hu] at hnw
        exact ⟨⟨hen.1, hen.2.1, fun u hu => let h0 := hen.2.2.1 u hu;
                  ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, hfs_ne u (hne u hu) ▸ h0.2.2.2.2.2⟩,
                hen.2.2.2.1, hen.2.2.2.2⟩, hpayR, rfl⟩
      | exile u => exact ⟨hen, hpayR, rfl⟩
      | attack u e' fa =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hfs := hfs_ne u hne
        refine ⟨by simp only [enabled] at hen ⊢; rw [hfs] at hen; exact hen, ?_⟩
        simp only [apply, hfs]; split_ifs
        · exact hcs u e' 1 true (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, rfl⟩
        · exact hcs u e' fa false (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, rfl⟩
        · exact hcs u e' (fStats I xd u).attack false hr0
      | spawnUnit slot t h' anc' =>
        have hne_a : anc' ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hne_s : Sum.inr slot ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hn := hna anc' hr0; have hst1 := hn.2
        have hfs_a := hfs_ne anc' hne_a
        refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
                 by rcases hen.2.2.2.2.2.2 with h1 | h2 | h3; exact Or.inl (hfs_a ▸ h1); exact Or.inr (Or.inl h2); exact Or.inr (Or.inr h3)⟩,
                hn.1, ?_⟩
        simp only [apply]
        have hfs_na : fStats I (noteAction { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } anc') anc' =
                      fStats I (noteAction xd anc') anc' := by
          unfold fStats; simp only [noteAction_fType, noteAction_fDur, noteAction_fSpawnGrant]; rw [hfd_ne anc' hne_a]
        rw [hfs_na]
        generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } anc' = ny at hst1 ⊢
        generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
        rw [hst1]; dsimp only; congr 1
        have hfd_na : (noteAction xd anc').fDur = xd.fDur := noteAction_fDur xd anc'
        rw [hfd_na]; exact hupd_const (Sum.inr slot) FriendlyDurs.empty hne_s
      | castRaiseZombie anc' slot h' =>
        have hne_s : Sum.inr slot ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hn := hna anc' (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
        have hst1 := hn.2
        refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
                 hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, hn.1, ?_⟩
        simp only [apply]
        generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } .raise_zombie 0) anc' = ny at hst1 ⊢
        generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
        rw [hst1]; dsimp only; congr 1
        have hfd_na : (noteAction (chargeSpell xd .raise_zombie 0) anc').fDur = xd.fDur := by
          rw [noteAction_fDur, chargeSpell_eq_struct]
        rw [hfd_na]; exact hupd_const (Sum.inr slot) FriendlyDurs.empty hne_s
      | castTerrain τ anc' h' =>
        have hn := hna anc' (hch τ.spellId 0 hr0 hen.2.2.2.2)
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
      | castTerraformFriendly τ anc' h' =>
        have hn := hna anc' (hch .terraform 0 hr0 hen.2.2.2.2)
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
      | castTerraformEnemy τ e' h' =>
        have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castCleave u e' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 false (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castSunder u e' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 2 false (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castIntoTheVoid u e' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 true (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castUnholyMight u e' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
                hfs_ne u hne ▸ hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 true (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castFester e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .fester _ hr0 hen.2.2.2)⟩
      | castDismember e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 3 (hch .dismember _ hr0 hen.2.2.2)⟩
      | castUnsummon e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .unsummon _ hr0 hen.2.2.2)⟩
      | castWildCardDmg e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castWildCardUnsummon e' => exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castStumble e' h' =>
        have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castDoubleStumble e' h' =>
        have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castForceBack e' h' =>
        have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castWildCardMove e' h' =>
        have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castTrap e' h' =>
        have hc := hch .trap _ hr0 hen.2.2.2.2
        have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w (f (xd.fDur w)) } .trap (I.typeStats (I.eType e')).ward).eDmg =
                   (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2]
        refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, fun hlt => let h0 := hen.2.2.2.1 hlt; ⟨h0.1, h0.2.1, hes_eq e' ▸ h0.2.2⟩,
                 skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
        simp only [apply, hed]; split_ifs
        · have hd := hdm e' 1 hc; exact ⟨hd.1, by rw [hd.2]⟩
        · exact hdm e' 1 hc
      | castReposition u h' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castRetreat u h' =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hfs_ne u hne ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castPortal w₁ w₂ =>
        have hne1 : w₁ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hne2 : w₂ ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hfs_ne w₁ hne1 ▸ hen.2.2.2.2.2.1,
                hfs_ne w₂ hne2 ▸ hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castLesserSpawn u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hbc_ne u hne ▸ hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castFarspawn u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .farspawn 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castShield u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .shield 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with defMult := 2 * d.defMult, defAdd := 2 * d.defAdd, wardBonus := d.wardBonus + 1 }) hne⟩⟩
      | castProtection u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .protection 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with defAdd := d.defAdd + 3 }) hne⟩⟩
      | castPersistent u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .persistent 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with persistent := true }) hne⟩⟩
      | castTaunt u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .taunt 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with taunt := true }) hne⟩⟩
      | castSticky u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .sticky 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with sticky := true }) hne⟩⟩
      | castAbsorb u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .absorb 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with absorb := true }) hne⟩⟩
      | castUndying u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .undying 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with undying := true }) hne⟩⟩
      | castSoulCatcher u =>
        have hne : u ≠ w := fun hEq => by subst hEq; simp [actMentionsW] at hnw
        have hc := hch .soul_catcher 0 hr0 hen.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with soulCatcher := true }) hne⟩⟩
      | castImpendingDoom e' =>
        have hc := hch .impending_doom _ hr0 hen.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castCriticalHit e' =>
        have hc := hch .critical_hit _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castNormalize τ =>
        have hc := hch .normalize 0 hr0 hen
        exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castSpawnGrant u =>
        have hc := hch .spawn 0 hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castBlockade anc' h' =>
        have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castWeaken e' =>
        have hc := hch .weaken _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castNerf e' =>
        have hc := hch .nerf _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castRayOfEnfeeblement e' =>
        have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castFreezeRay e' =>
        have hc := hch .freeze_ray _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castLumbering e' =>
        have hc := hch .lumbering _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castShackle e' =>
        have hc := hch .shackle _ hr0 hen.2.2
        exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castWingClip e' =>
        have hc := hch .wing_clip _ hr0 hen.2.2.2.2
        exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
      | castDrain =>
        have hc := hch .drain 0 hr0 hen
        exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩⟩
    have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
        FDurBuffSkipRel sp w f sd sa → CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
        (∀ a ∈ ls, actMentionsW a w = false) → FullExec I sa ls sm →
        ∃ sd_end, FullExec I sd ls sd_end ∧ FDurBuffSkipRel sp w f sd_end sm := by
      intro sd sa sm ls hR hcl hnr hnw hex
      induction hex generalizing sd with
      | nil _ => exact ⟨sd, .nil sd, hR⟩
      | @cons xa _ a tl hen _ ih =>
        have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
          (hnr a List.mem_cons_self) (hnw a List.mem_cons_self) hen
        obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
          (fun z hz => hnr z (List.mem_cons_of_mem _ hz)) (fun z hz => hnw z (List.mem_cons_of_mem _ hz))
        exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
    have hen_p' := (hen_iff s).mp hen_p
    have hinit : FDurBuffSkipRel sp w f s (apply I s p) :=
      ⟨by rw [happ_eq s]; exact skipSpellPay_init s sp 0 hrep0 hen_p'.2.2.1,
       by rw [happ_eq s, chargeSpell_eq_struct]⟩
    have hrep_a : (apply I s p).repeatActive = false := by
      rw [happ_eq s]; unfold chargeSpell; split_ifs <;> simp [hrep0]
    have hrep_mid : s_mid.repeatActive = false :=
      fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
    have hphi0 : 0 ≤ (apply I s p).mana + ((apply I s p).hand.card : ℤ) := by
      rw [happ_eq s]; exact canPaySpell_chargeSpell_phi_nonneg hen_p'.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit hclean hnoRep hnoW hex_L
    have hw_eq := fullExec_unmentioned_unit_eq I w hnoW hex_d
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end p := (hen_iff sd_end).mpr
      ⟨hw_eq.1.mpr hen_p'.1, by unfold fIsMinion at hen_p' ⊢; rw [hw_eq.2.2.1]; exact hen_p'.2.1, hpay⟩
    have heq : apply I sd_end p = s_mid := by
      rw [happ_eq sd_end, chargeSpell_eq_struct]; dsimp only
      rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2]
    refine ⟨by rw [← heq]; exact fullExec_append hex_d (.cons hen_end (.nil _)), ?_⟩
    intro l₁ l₂ xa xd hL hex_a hex_d1
    obtain ⟨xd', hex_d1', hR1⟩ := hrun hinit
      (fun z hz => hclean z (hL ▸ List.mem_append_left _ hz))
      (fun z hz => hnoRep z (hL ▸ List.mem_append_left _ hz))
      (fun z hz => hnoW z (hL ▸ List.mem_append_left _ hz)) hex_a
    have hdet := fullExec_det hex_d1 hex_d1'; subst hdet
    rw [hR1.2]
  rcases hp with rfl | rfl | rfl
  · exact hgen .shield (fun d => { d with defMult := 2 * d.defMult, defAdd := 2 * d.defAdd, wardBonus := d.wardBonus + 1 })
      (fun _ => rfl) (fun _ => rfl) Iff.rfl (fun _ => Iff.rfl) (fun _ => rfl)
  · exact hgen .protection (fun d => { d with defAdd := d.defAdd + 3 })
      (fun _ => rfl) (fun _ => rfl) Iff.rfl (fun _ => Iff.rfl) (fun _ => rfl)
  · exact hgen .persistent (fun d => { d with persistent := true })
      (fun _ => rfl) (fun _ => rfl) Iff.rfl (fun _ => Iff.rfl) (fun _ => rfl)

-- =========================================================================
-- FAMILY 5A: `.castWingClip e` → COMMUTE PAST `L5 = suf ++ t_cspell ++ t_pcb` TO STAGE 5 (`t_end`)
-- =========================================================================

def WingClipSkipRel {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay .wing_clip (I.typeStats (I.eType e)).ward sd sa ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 eDur := Function.update sd.eDur e { sd.eDur e with wingClip := true } }

/-- **Family 5A (`commute_wingClip_past_block`)**: Commute `.castWingClip e` past any clean,
repeat-free block `L` that never touches enemy `e` whenever `¬ hasTerrain s_mid.terrains (s_mid.ePos e)`
holds at the end of `L` — producing the **EXACT** same final state! -/
theorem commute_wingClip_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castWingClip e))
    (hex_L : FullExec I (apply I s (.castWingClip e)) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoE : ∀ a ∈ L, actTouchesEnemy a e = false)
    (hnoTerrEnd : ¬ hasTerrain s_mid.terrains (s_mid.ePos e)) :
    FullExec I s (L ++ [.castWingClip e]) s_mid ∧
    (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s (.castWingClip e)) l₁ xa →
      FullExec I s l₁ xd → xd.eFate = xa.eFate ∧ friendlyHexType xd = friendlyHexType xa) := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      WingClipSkipRel I e xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      a ≠ .castRepeat → actTouchesEnemy a e = false → enabled I xa a →
      enabled I xd a ∧ WingClipSkipRel I e (apply I xd a) (apply I xa a) := by
    intro xd xa a ⟨hpayR, hst⟩ hnd hnmw hnr hne hen
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, WingClipSkipRel I e yd ya → canPaySpell ya sp' wc' →
        WingClipSkipRel I e (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hp0, hst0⟩ hcp
      have hcd := chargeSpell_eq_struct yd sp' wc'
      have hca := chargeSpell_eq_struct ya sp' wc'
      refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, ?_⟩
      generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
      generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
      rw [hca, hcd, hst0]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (noteAction yd u) (noteAction ya u) := by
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
        Function.update (Function.update ed e { ed e with wingClip := true }) e' (f ((Function.update ed e { ed e with wingClip := true }) e')) =
        Function.update (Function.update ed e' (f (ed e'))) e { (Function.update ed e' (f (ed e'))) e with wingClip := true } := by
      intro ed e' f hne'; funext x
      by_cases h1 : x = e'
      · subst h1; simp [Function.update_of_ne hne']
      · by_cases h2 : x = e
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (applyKillCore I yd e') (applyKillCore I ya e') := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, e' ≠ e → WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
      intro e' yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillEnemy; dsimp only
      simp only [Function.update_of_ne hne']; split_ifs
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, by congr 1; simpa [Function.update_of_ne hne'] using hupd_comm_gen yd.eDur e' (fun d => { d with impendingDoom := false }) hne'⟩
      · exact ⟨hp0, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e → WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
      intro e' d yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' hne' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e → WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
      intro e' p' yd ya hne' ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyUnsummonEnemy; dsimp only
      simp only [Function.update_of_ne hne']; split_ifs
      · exact hdm e' _ hne' ⟨hp0, rfl⟩
      · exact ⟨hp0, rfl⟩
      · exact hke e' hne' ⟨hp0, by congr 1; simpa [Function.update_of_ne hne'] using hupd_comm_gen yd.eDur e' (fun d => { d with impendingDoom := false }) hne'⟩
      · exact ⟨hp0, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        e' ≠ e → WingClipSkipRel I e yd ya →
        WingClipSkipRel I e (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
      intro u e' d isSt yd ya hne' hr
      have hn := hna u hr; obtain ⟨hp0, hst0⟩ := hn
      generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
      have hbase : WingClipSkipRel I e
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
    have hr0 : WingClipSkipRel I e xd xa := ⟨hpayR, hst⟩
    generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hpayR hst hen hr0
    subst hst
    have hed_ne : ∀ e', e' ≠ e → (Function.update xd.eDur e { xd.eDur e with wingClip := true }) e' = xd.eDur e' :=
      fun e' hne' => Function.update_of_ne hne' _ _
    have hes_ne : ∀ e', e' ≠ e → eStats I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } e' = eStats I xd e' :=
      fun e' hne' => by unfold eStats enemyStickyAdj; dsimp only; rw [hed_ne e' hne']
    have hbc_ne : ∀ e', e' ≠ e → eBannerCount I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } e' = eBannerCount I xd e' :=
      fun e' hne' => by unfold eBannerCount; dsimp only; rw [hed_ne e' hne']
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
      have hfs : fStats I { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } u = fStats I xd u := rfl
      simp only [apply, hfs]; split_ifs
      · exact hcs u e' 1 true hne' (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, rfl⟩
      · exact hcs u e' fa false hne' (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, rfl⟩
      · exact hcs u e' (fStats I xd u).attack false hne' hr0
    | spawnUnit slot t h' anc =>
      have hn := hna anc hr0; have hst1 := hn.2
      refine ⟨hen, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } anc = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]; rfl
    | castRaiseZombie anc slot h' =>
      have hn := hna anc (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
      have hst1 := hn.2
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩, hn.1, ?_⟩
      simp only [apply]
      generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } .raise_zombie 0) anc = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]
    | castTerrain τ anc h' =>
      have hn := hna anc (hch τ.spellId 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformFriendly τ anc h' =>
      have hn := hna anc (hch .terraform 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hn.1, by simp only [apply]; rw [hn.2]⟩⟩
    | castTerraformEnemy τ e' h' =>
      have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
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
      have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, eDur := Function.update xd.eDur e { xd.eDur e with wingClip := true } } .trap (I.typeStats (I.eType e')).ward).eDmg =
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
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with impendingDoom := true }) hne'⟩⟩
    | castWeaken e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .weaken _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with weakenCount := d.weakenCount + 1 }) hne'⟩⟩
    | castNerf e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .nerf _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with nerfCount := d.nerfCount + 1 }) hne'⟩⟩
    | castRayOfEnfeeblement e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with rayOfEnfeeblement := true }) hne'⟩⟩
    | castFreezeRay e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .freeze_ray _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with freezeRay := true }) hne'⟩⟩
    | castLumbering e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .lumbering _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with lumbering := true }) hne'⟩⟩
    | castShackle e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .shackle _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with shackle := true }) hne'⟩⟩
    | castWingClip e' =>
      have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
      have hc := hch .wing_clip _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]; dsimp only; congr 1; exact hupd_comm_gen xd.eDur e' (fun d => { d with wingClip := true }) hne'⟩⟩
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
      WingClipSkipRel I e sd sa → CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
      (∀ a ∈ ls, actTouchesEnemy a e = false) → FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ WingClipSkipRel I e sd_end sm := by
    intro sd sa sm ls hR hcl hnr hne hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hne a List.mem_cons_self) hen
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnr z (List.mem_cons_of_mem _ hz)) (fun z hz => hne z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  have hinit : WingClipSkipRel I e s (apply I s (.castWingClip e)) :=
    ⟨skipSpellPay_init s .wing_clip (I.typeStats (I.eType e)).ward hrep0 hen_p.2.2.2.2.1,
     by simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrep_a : (apply I s (.castWingClip e)).repeatActive = false := by
    simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  have hphi0 : 0 ≤ (apply I s (.castWingClip e)).mana + ((apply I s (.castWingClip e)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2.2
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit hclean hnoRep hnoE hex_L
  have he_eq := fullExec_unmentioned_enemy_eq I e hnoE hex_d
  have hterr_eq : sd_end.terrains = s_mid.terrains := by rw [hR_end.2]
  have hpos_eq : sd_end.ePos = s_mid.ePos := by rw [hR_end.2]
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castWingClip e) :=
    ⟨he_eq.1.trans hen_p.1, hen_p.2.1, he_eq.2.1.symm ▸ hen_p.2.2.1,
     by rw [hterr_eq, hpos_eq]; exact hnoTerrEnd, hpay⟩
  have heq : apply I sd_end (.castWingClip e) = s_mid := by
    simp only [apply]; rw [chargeSpell_eq_struct]; dsimp only
    rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2]
  refine ⟨by rw [← heq]; exact fullExec_append hex_d (.cons hen_end (.nil _)), ?_⟩
  intro l₁ l₂ xa xd hL hex_a hex_d1
  obtain ⟨xd', hex_d1', hR1⟩ := hrun hinit
    (fun z hz => hclean z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoRep z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoE z (hL ▸ List.mem_append_left _ hz)) hex_a
  have hdet := fullExec_det hex_d1 hex_d1'; subst hdet
  exact ⟨by rw [hR1.2], funext fun hx => by unfold friendlyHexType; rw [hR1.2]⟩

-- =========================================================================
-- FAMILY 5B: RESIDUAL `.castSoulCatcher w` → COMMUTE PAST `L5` TO STAGE 5 (`t_end`)
-- =========================================================================

def SoulCatcherSkipRel {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (w : FUnit U S) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay .soul_catcher 0 sd sa ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 fDur := Function.update sd.fDur w { sd.fDur w with soulCatcher := true } }

/-- **Family 5B (`commute_soulCatcher_past_block`)**: Commute any residual un-exiled `.castSoulCatcher w`
past a clean, repeat-free block `L` that never exiles/exhausts `w` and never uses grants/banners on `w`
— producing the **EXACT** same final state! -/
theorem commute_soulCatcher_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (w : FUnit U S)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castSoulCatcher w))
    (hex_L : FullExec I (apply I s (.castSoulCatcher w)) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoW : ∀ a ∈ L, actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) :
    FullExec I s (L ++ [.castSoulCatcher w]) s_mid ∧
    (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s (.castSoulCatcher w)) l₁ xa →
      FullExec I s l₁ xd → xd.eFate = xa.eFate ∧ friendlyHexType xd = friendlyHexType xa) := by
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      SoulCatcherSkipRel w xd xa → w ∈ xd.fAlive →
      (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell → a ≠ .castRepeat →
      actExhaustsOrExiles a w = false → actUsesGrantOrBanner a w = false → enabled I xa a →
      enabled I xd a ∧ SoulCatcherSkipRel w (apply I xd a) (apply I xa a) ∧
      w ∈ (apply I xd a).fAlive ∧ (apply I xd a).fType w = xd.fType w ∧
      fBannerCount I (apply I xd a) w = fBannerCount I xd w := by
    intro xd xa a ⟨hpayR, hst⟩ hal hnd hnmw hnr hnex hngb hen
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya → canPaySpell ya sp' wc' →
        SoulCatcherSkipRel w (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hp0, hst0⟩ hcp
      have hcd := chargeSpell_eq_struct yd sp' wc'
      have hca := chargeSpell_eq_struct ya sp' wc'
      refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, ?_⟩
      generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
      generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
      rw [hca, hcd, hst0]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (noteAction yd u) (noteAction ya u) := by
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
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (applyKillCore I yd e') (applyKillCore I ya e') ∧
        (applyKillCore I yd e').fAlive = yd.fAlive ∧ (applyKillCore I yd e').fType = yd.fType ∧
        fBannerCount I (applyKillCore I yd e') w = fBannerCount I yd w := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (applyKillEnemy I yd e') (applyKillEnemy I ya e') ∧
        (applyKillEnemy I yd e').fAlive = yd.fAlive ∧ (applyKillEnemy I yd e').fType = yd.fType ∧
        fBannerCount I (applyKillEnemy I yd e') w = fBannerCount I yd w := by
      intro e' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
      · exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
      · exact hkc e' ⟨hp0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) ∧
        (applyDirectDmg I yd e' d).fAlive = yd.fAlive ∧ (applyDirectDmg I yd e' d).fType = yd.fType ∧
        fBannerCount I (applyDirectDmg I yd e' d) w = fBannerCount I yd w := by
      intro e' d yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' ⟨hp0, rfl⟩
      · exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') ∧
        (applyUnsummonEnemy I yd e' p').fAlive = yd.fAlive ∧ (applyUnsummonEnemy I yd e' p').fType = yd.fType ∧
        fBannerCount I (applyUnsummonEnemy I yd e' p') w = fBannerCount I yd w := by
      intro e' p' yd ya ⟨hp0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm e' _ ⟨hp0, rfl⟩
      · exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
      · exact hke e' ⟨hp0, rfl⟩
      · exact ⟨⟨hp0, rfl⟩, rfl, rfl, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        SoulCatcherSkipRel w yd ya →
        SoulCatcherSkipRel w (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) ∧
        (applyCombatStrike I yd u e' d isSt).fAlive = yd.fAlive ∧ (applyCombatStrike I yd u e' d isSt).fType = yd.fType ∧
        fBannerCount I (applyCombatStrike I yd u e' d isSt) w = fBannerCount I yd w := by
      intro u e' d isSt yd ya hr
      have hn := hna u hr; obtain ⟨hp0, hst0⟩ := hn
      generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
      have hbase : SoulCatcherSkipRel w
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
      have hbc_na : fBannerCount I (noteAction yd u) w = fBannerCount I yd w := by
        unfold fBannerCount; rw [noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
      unfold applyCombatStrike; dsimp only
      rw [hst0] at hbase ⊢; dsimp only at hbase ⊢
      by_cases hA : e' ∈ (noteAction yd u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨⟨hbase.1, rfl⟩, noteAction_fAlive yd u, noteAction_fType yd u, hbc_na⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have r := hdm e' (if decide (0 < (noteAction yd u).eCrit e') then 2 * d else d) hbase
          exact ⟨r.1, r.2.1.trans (noteAction_fAlive yd u), r.2.2.1.trans (noteAction_fType yd u), r.2.2.2.trans hbc_na⟩
        · simp only [↓reduceIte]
          have r := hun e' (if decide (0 < (noteAction yd u).eCrit e') then 2 else 1) hbase
          exact ⟨r.1, r.2.1.trans (noteAction_fAlive yd u), r.2.2.1.trans (noteAction_fType yd u), r.2.2.2.trans hbc_na⟩
    have hr0 : SoulCatcherSkipRel w xd xa := ⟨hpayR, hst⟩
    generalize xa.hand = ha, xa.mana = ma, xa.repeatActive = ra at hpayR hst hen hr0
    subst hst
    have hfs_eq : ∀ u, fStats I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } u = fStats I xd u := by
      intro u; unfold fStats effectiveFriendlyStats; dsimp only
      by_cases hu : u = w
      · subst hu; simp [Function.update_self]
      · simp [Function.update_of_ne hu]
    have hbc_ne : ∀ u, u ≠ w → fBannerCount I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } u = fBannerCount I xd u :=
      fun u hne => by unfold fBannerCount; dsimp only; rw [Function.update_of_ne hne]
    have hes_eq : ∀ e', eStats I { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } e' = eStats I xd e' := by
      intro e'; unfold eStats enemyStickyAdj; dsimp only; congr 1
      apply decide_eq_decide.mpr; constructor <;> rintro ⟨u, hu, hs, ha'⟩ <;> refine ⟨u, hu, ?_, ha'⟩
      · by_cases hwu : u = w
        · subst hwu; simpa [Function.update_self] using hs
        · simpa [Function.update_of_ne hwu] using hs
      · by_cases hwu : u = w
        · subst hwu; simpa [Function.update_self] using hs
        · simpa [Function.update_of_ne hwu] using hs
    have hupd_comm : ∀ (fd : FUnit U S → FriendlyDurs) (u : FUnit U S) (g : FriendlyDurs → FriendlyDurs), u ≠ w →
        Function.update (Function.update fd w { fd w with soulCatcher := true }) u (g ((Function.update fd w { fd w with soulCatcher := true }) u)) =
        Function.update (Function.update fd u (g (fd u))) w { (Function.update fd u (g (fd u))) w with soulCatcher := true } := by
      intro fd u g hne; funext x
      by_cases h1 : x = u
      · subst h1; simp [Function.update_of_ne hne]
      · by_cases h2 : x = w
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    have hupd_same_comm : ∀ (fd : FUnit U S → FriendlyDurs) (u : FUnit U S) (g : FriendlyDurs → FriendlyDurs),
        (∀ d, (g d).soulCatcher = d.soulCatcher) →
        (∀ d, g { d with soulCatcher := true } = { g d with soulCatcher := true }) →
        Function.update (Function.update fd w { fd w with soulCatcher := true }) u (g ((Function.update fd w { fd w with soulCatcher := true }) u)) =
        Function.update (Function.update fd u (g (fd u))) w { (Function.update fd u (g (fd u))) w with soulCatcher := true } := by
      intro fd u g _ hcomm; by_cases hne : u = w
      · subst hne; funext x; by_cases hx : x = u
        · subst hx; simp [Function.update_self, hcomm]
        · simp [Function.update_of_ne hx]
      · exact hupd_comm fd u g hne
    have hupd_const : ∀ (u : FUnit U S) (v : FriendlyDurs), u ≠ w →
        Function.update (Function.update xd.fDur w { xd.fDur w with soulCatcher := true }) u v =
        Function.update (Function.update xd.fDur u v) w { (Function.update xd.fDur u v) w with soulCatcher := true } := by
      intro u v hne; funext x
      by_cases h1 : x = u
      · subst h1; simp [Function.update_of_ne hne]
      · by_cases h2 : x = w
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castRepeat => exact False.elim (hnr rfl)
    | move u h' steps =>
      have hn := hna u hr0
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
              hfs_eq u ▸ hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩,
             by simp [apply, noteAction_fAlive, hal], by simp [apply, noteAction_fType],
             by unfold fBannerCount; simp [apply, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]⟩
    | moveCycle M dest =>
      exact ⟨⟨hen.1, hen.2.1, fun u hu => let h0 := hen.2.2.1 u hu;
                ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, hfs_eq u ▸ h0.2.2.2.2.2⟩,
              hen.2.2.2.1, hen.2.2.2.2⟩, ⟨hpayR, rfl⟩, hal, rfl, rfl⟩
    | exile u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actExhaustsOrExiles] at hnex
      exact ⟨hen, ⟨hpayR, rfl⟩, Finset.mem_erase.mpr ⟨Ne.symm hne, hal⟩, rfl, rfl⟩
    | attack u e' fa =>
      have hfs := hfs_eq u
      refine ⟨by simp only [enabled] at hen ⊢; rw [hfs] at hen; exact hen, ?_⟩
      simp only [apply, hfs]; split_ifs
      · have r := hcs u e' 1 true
          (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) })
          (ya := { { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) })
          ⟨⟨hpayR.1, hpayR.2.1, hpayR.2.2.1, hpayR.2.2.2⟩, rfl⟩
        exact ⟨r.1, r.2.1.symm ▸ hal, congrFun r.2.2.1 w, r.2.2.2⟩
      · have r := hcs u e' fa false
          (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) })
          (ya := { { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) })
          ⟨⟨hpayR.1, hpayR.2.1, hpayR.2.2.1, hpayR.2.2.2⟩, rfl⟩
        exact ⟨r.1, r.2.1.symm ▸ hal, congrFun r.2.2.1 w, r.2.2.2⟩
      · have r := hcs u e' (fStats I xd u).attack false hr0
        exact ⟨r.1, r.2.1.symm ▸ hal, congrFun r.2.2.1 w, r.2.2.2⟩
    | spawnUnit slot t h' anc' =>
      have hne_a : anc' ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hne_s : Sum.inr slot ≠ w := fun hEq => by subst hEq; exact hen.1 hal
      have hn := hna anc' hr0; have hst1 := hn.2
      have hfs_a := hfs_eq anc'
      have hfs_na : fStats I (noteAction { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } anc') anc' =
                    fStats I (noteAction xd anc') anc' := by
        unfold fStats effectiveFriendlyStats; simp only [noteAction_fType, noteAction_fDur, noteAction_fSpawnGrant]
        rw [Function.update_of_ne hne_a]
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
               by rcases hen.2.2.2.2.2.2 with h1 | h2 | h3; exact Or.inl (hfs_a ▸ h1); exact Or.inr (Or.inl h2); exact Or.inr (Or.inr h3)⟩,
              ⟨hn.1, ?_⟩,
              by simp [apply, Finset.mem_insert, noteAction_fAlive, hal],
              by simp [apply, Function.update_of_ne (Ne.symm hne_s), noteAction_fType],
              by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne_s), noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
                 split_ifs <;> simp [Function.update_of_ne (Ne.symm hne_a)]⟩
      simp only [apply, hfs_na]
      generalize hny : noteAction { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } anc' = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]; dsimp only; congr 1
      rw [noteAction_fDur]; exact hupd_const (Sum.inr slot) FriendlyDurs.empty hne_s
    | castRaiseZombie anc' slot h' =>
      have hne_a : anc' ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hne_s : Sum.inr slot ≠ w := fun hEq => by subst hEq; exact hen.1 hal
      have hn := hna anc' (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
      have hst1 := hn.2
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1,
               hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
              ⟨hn.1, ?_⟩,
              by simp only [apply, Finset.mem_insert, noteAction_fAlive]; rw [chargeSpell_eq_struct]; exact Or.inr hal,
              by simp only [apply, Function.update_of_ne (Ne.symm hne_s), noteAction_fType]; rw [chargeSpell_eq_struct],
              by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne_s), noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
                 rw [chargeSpell_eq_struct]; split_ifs <;> simp [Function.update_of_ne (Ne.symm hne_a)]⟩
      simp only [apply]
      generalize hny : noteAction (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } .raise_zombie 0) anc' = ny at hst1 ⊢
      generalize ny.hand = ha1, ny.mana = ma1, ny.repeatActive = ra1 at hst1
      rw [hst1]; dsimp only; congr 1
      have hfd_na : (noteAction (chargeSpell xd .raise_zombie 0) anc').fDur = xd.fDur := by rw [noteAction_fDur, chargeSpell_eq_struct]
      rw [hfd_na]; exact hupd_const (Sum.inr slot) FriendlyDurs.empty hne_s
    | castTerrain τ anc' h' =>
      have hn := hna anc' (hch τ.spellId 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩,
             by simp only [apply, noteAction_fAlive]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, noteAction_fType]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]; rw [chargeSpell_eq_struct]⟩
    | castTerraformFriendly τ anc' h' =>
      have hn := hna anc' (hch .terraform 0 hr0 hen.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply]; rw [hn.2]⟩,
             by simp only [apply, noteAction_fAlive]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, noteAction_fType]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]; rw [chargeSpell_eq_struct]⟩
    | castTerraformEnemy τ e' h' =>
      have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castCleave u e' =>
      have r := hcs u e' 1 false (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             r.1, by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castSunder u e' =>
      have r := hcs u e' 2 false (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             r.1, by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castIntoTheVoid u e' =>
      have r := hcs u e' 1 true (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             r.1, by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castUnholyMight u e' =>
      have r := hcs u e' 1 true (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hen.2.2.2.2.2.1, hen.2.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2.2.2.1,
              hfs_eq u ▸ hen.2.2.2.2.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             r.1, by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castFester e' =>
      have r := hdm e' 1 (hch .fester _ hr0 hen.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, r.1,
             by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castDismember e' =>
      have r := hdm e' 3 (hch .dismember _ hr0 hen.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, r.1,
             by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castUnsummon e' =>
      have r := hun e' 1 (hch .unsummon _ hr0 hen.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, r.1,
             by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castWildCardDmg e' =>
      have r := hdm e' 1 (hch .wild_card _ hr0 hen.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, r.1,
             by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castWildCardUnsummon e' =>
      have r := hun e' 1 (hch .wild_card _ hr0 hen.2.2.2)
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, r.1,
             by simp only [apply, r.2.1]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply, r.2.2.1]; rw [chargeSpell_eq_struct],
             by simp only [apply, r.2.2.2]; unfold fBannerCount; rw [chargeSpell_eq_struct]⟩
    | castStumble e' h' =>
      have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castDoubleStumble e' h' =>
      have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castForceBack e' h' =>
      have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWildCardMove e' h' =>
      have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hes_eq e' ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castTrap e' h' =>
      have hc := hch .trap _ hr0 hen.2.2.2.2
      have hed : (chargeSpell { xd with hand := ha, mana := ma, repeatActive := ra, fDur := Function.update xd.fDur w { xd.fDur w with soulCatcher := true } } .trap (I.typeStats (I.eType e')).ward).eDmg =
                 (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2]
      have r := hdm e' 1 hc
      refine ⟨⟨hen.1, hen.2.1, hen.2.2.1, fun hlt => let h0 := hen.2.2.2.1 hlt; ⟨h0.1, h0.2.1, hes_eq e' ▸ h0.2.2⟩,
               skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_, ?_, ?_, ?_⟩
      · simp only [apply, hed]; split_ifs; exact ⟨r.1.1, by rw [r.1.2]⟩; exact r.1
      · simp only [apply]; split_ifs <;> (rw [r.2.1, chargeSpell_eq_struct]; exact hal)
      · simp only [apply]; split_ifs <;> (rw [r.2.2.1, chargeSpell_eq_struct])
      · simp only [apply]; split_ifs <;> (unfold fBannerCount at r ⊢; rw [r.2.2.2, chargeSpell_eq_struct])
    | castReposition u h' =>
      have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castRetreat u h' =>
      have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hfs_eq u ▸ hen.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castPortal w₁ w₂ =>
      have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, hfs_eq w₁ ▸ hen.2.2.2.2.2.1,
              hfs_eq w₂ ▸ hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castSpawnGrant u =>
      have hc := hch .spawn 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castLesserSpawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hbc_ne u hne ▸ hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castFarspawn u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .farspawn 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castShield u =>
      have hc := hch .shield 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1
                       exact hupd_same_comm _ u (fun d => { d with defMult := 2 * d.defMult, defAdd := 2 * d.defAdd, wardBonus := d.wardBonus + 1 }) (fun _ => rfl) (fun _ => rfl)⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]
                by_cases hu : u = w; · subst hu; simp [Function.update_self, FriendlyDurs.bannerCount]
                · simp [Function.update_of_ne (Ne.symm hu)]⟩
    | castProtection u =>
      have hc := hch .protection 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1
                       exact hupd_same_comm _ u (fun d => { d with defAdd := d.defAdd + 3 }) (fun _ => rfl) (fun _ => rfl)⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]
                by_cases hu : u = w; · subst hu; simp [Function.update_self, FriendlyDurs.bannerCount]
                · simp [Function.update_of_ne (Ne.symm hu)]⟩
    | castPersistent u =>
      have hc := hch .persistent 0 hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1
                       exact hupd_same_comm _ u (fun d => { d with persistent := true }) (fun _ => rfl) (fun _ => rfl)⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]
                by_cases hu : u = w; · subst hu; simp [Function.update_self, FriendlyDurs.bannerCount]
                · simp [Function.update_of_ne (Ne.symm hu)]⟩
    | castTaunt u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .taunt 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with taunt := true }) hne⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castSticky u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .sticky 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with sticky := true }) hne⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castAbsorb u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .absorb 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with absorb := true }) hne⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castUndying u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .undying 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with undying := true }) hne⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castSoulCatcher u =>
      have hne : u ≠ w := fun hEq => by subst hEq; simp [actUsesGrantOrBanner] at hngb
      have hc := hch .soul_catcher 0 hr0 hen.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hbc_ne u hne ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [hc.2, chargeSpell_eq_struct]; dsimp only; congr 1; exact hupd_comm xd.fDur u (fun d => { d with soulCatcher := true }) hne⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal,
             by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply, Function.update_of_ne (Ne.symm hne)]; rw [chargeSpell_eq_struct]⟩
    | castImpendingDoom e' =>
      have hc := hch .impending_doom _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castNormalize τ =>
      have hc := hch .normalize 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castBlockade anc h' =>
      have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWeaken e' =>
      have hc := hch .weaken _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castNerf e' =>
      have hc := hch .nerf _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castRayOfEnfeeblement e' =>
      have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castFreezeRay e' =>
      have hc := hch .freeze_ray _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castLumbering e' =>
      have hc := hch .lumbering _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castShackle e' =>
      have hc := hch .shackle _ hr0 hen.2.2
      exact ⟨⟨hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWingClip e' =>
      have hc := hch .wing_clip _ hr0 hen.2.2.2.2
      exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castDrain =>
      have hc := hch .drain 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen, ⟨hc.1, by simp only [apply]; rw [hc.2]⟩,
             by simp only [apply]; rw [chargeSpell_eq_struct]; exact hal, by simp only [apply]; rw [chargeSpell_eq_struct],
             by unfold fBannerCount; simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      SoulCatcherSkipRel w sd sa → w ∈ sd.fAlive →
      CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
      (∀ a ∈ ls, actExhaustsOrExiles a w = false ∧ actUsesGrantOrBanner a w = false) →
      FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ SoulCatcherSkipRel w sd_end sm ∧
        w ∈ sd_end.fAlive ∧ sd_end.fType w = sd.fType w ∧ fBannerCount I sd_end w = fBannerCount I sd w := by
    intro sd sa sm ls hR hal hcl hnr hnw hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR, hal, rfl, rfl⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR', hal', hty', hbc'⟩ := hstep hR hal (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hnw a List.mem_cons_self).1 (hnw a List.mem_cons_self).2 hen
      obtain ⟨sd_end, hex_d, hR_end, hal_e, hty_e, hbc_e⟩ := ih hR' hal'
        (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnr z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnw z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end, hal_e, hty_e.trans hty', hbc_e.trans hbc'⟩
  have hinit : SoulCatcherSkipRel w s (apply I s (.castSoulCatcher w)) :=
    ⟨skipSpellPay_init s .soul_catcher 0 hrep0 hen_p.2.2.2.1,
     by simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrep_a : (apply I s (.castSoulCatcher w)).repeatActive = false := by
    simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  have hphi0 : 0 ≤ (apply I s (.castSoulCatcher w)).mana + ((apply I s (.castSoulCatcher w)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p.2.2.2
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end, hal_e, hty_e, hbc_e⟩ := hrun hinit hen_p.1 hclean hnoRep hnoW hex_L
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castSoulCatcher w) :=
    ⟨hal_e, by have hmin := hen_p.2.1; unfold fIsMinion at hmin ⊢; rw [hty_e]; exact hmin, hbc_e.symm ▸ hen_p.2.2.1, hpay⟩
  have heq : apply I sd_end (.castSoulCatcher w) = s_mid := by
    simp only [apply]; rw [chargeSpell_eq_struct]; dsimp only
    rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2]
  refine ⟨by rw [← heq]; exact fullExec_append hex_d (.cons hen_end (.nil _)), ?_⟩
  intro l₁ l₂ xa xd hL hex_a hex_d1
  obtain ⟨xd', hex_d1', hR1, _, _, _⟩ := hrun hinit hen_p.1
    (fun z hz => hclean z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoRep z (hL ▸ List.mem_append_left _ hz))
    (fun z hz => hnoW z (hL ▸ List.mem_append_left _ hz)) hex_a
  have hdet := fullExec_det hex_d1 hex_d1'; subst hdet
  exact ⟨by rw [hR1.2], funext fun hx => by unfold friendlyHexType; rw [hR1.2]⟩

-- =========================================================================
-- FAMILY 3: NON-COMBAT `.moveCycle M dest` → COMMUTE PAST `L4` TO STAGE 4 (`t_pcb`)
-- =========================================================================

def CycleSkipRel {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (M : Finset (FUnit U S)) (dest : FUnit U S → H)
    (sd sa : FullTurnSt U E S H T) : Prop :=
  sa = { sd with
    fPos := fun u => if u ∈ M then dest u else sd.fPos u
    fMoved := sd.fMoved ∪ M
    fMoveRem := sa.fMoveRem
    lastMover := sa.lastMover } ∧
  (∀ w ∈ M, w ∈ sd.fAlive ∧ sd.lastMover ≠ some w ∧ sa.fMoveRem w = 0) ∧
  (∀ w ∈ M, ∃ v ∈ M, dest w = sd.fPos v) ∧
  (∀ w₁ ∈ M, ∀ w₂ ∈ M, dest w₁ = dest w₂ → w₁ = w₂) ∧
  (∀ u, u ∉ M → u ∈ sd.fAlive → sa.fMoveRem u ≤ sd.fMoveRem u) ∧
  (∀ u, u ∉ M → u ∈ sd.fAlive → sd.lastMover = some u → sa.lastMover = some u ∨ sa.fMoveRem u = 0)

/-- **Family 3 (`commute_moveCycle_past_block`)**: Commute a non-combat `.moveCycle M dest` past a
clean block `L` that never mentions any `w ∈ M`, when `M` is not the active `lastMover` at `s` and
each `w ∈ M` still has a valid `WalkPath` and is not enemy-sticky-locked at `s_mid` — producing
`s_mid'` related to `s_mid` by `SameExceptMoveRem (activeLastMoverFinset s_mid)`! -/
theorem commute_moveCycle_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (M : Finset (FUnit U S)) (dest : FUnit U S → H)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.moveCycle M dest))
    (hex_L : FullExec I (apply I s (.moveCycle M dest)) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hlm0 : ∀ w ∈ M, s.lastMover ≠ some w)
    (hnoM : ∀ a ∈ L, ∀ w ∈ M, actMentionsW a w = false)
    (hwp_mid : ∀ w ∈ M, WalkPath I.adj (fStats I s w) I.water s_mid.terrains s_mid.blockades (enemyHexes s_mid) (s.fMoveRem w) (s.fPos w) (dest w))
    (hns_mid : ∀ w ∈ M, ∀ e, s_mid.eFate e = .keep → e ∈ s_mid.eSticky → I.adj (s.fPos w) (s_mid.ePos e) = false) :
    ∃ s_mid', FullExec I s (L ++ [.moveCycle M dest]) s_mid' ∧
      SameExceptMoveRem (activeLastMoverFinset s_mid) s_mid s_mid' ∧
      (∀ l₁ l₂ xa xd, L = l₁ ++ l₂ → FullExec I (apply I s (.moveCycle M dest)) l₁ xa →
        FullExec I s l₁ xd → xd.eFate = xa.eFate) := by
  have hocc_iff : ∀ {xd xa : FullTurnSt U E S H T}, CycleSkipRel M dest xd xa →
      ∀ h, isOccupied xa h ↔ isOccupied xd h := by
    intro xd xa ⟨hst, hMal, hsurj, hinj, _, _⟩ h
    have himg : M.image dest = M.image xd.fPos := by
      apply Finset.eq_of_subset_of_card_le
      · intro x hx; rcases Finset.mem_image.mp hx with ⟨w, hw, rfl⟩
        obtain ⟨v, hv, hdv⟩ := hsurj w hw
        exact Finset.mem_image.mpr ⟨v, hv, hdv.symm⟩
      · rw [Finset.card_image_of_injOn (fun a ha b hb hab => hinj a ha b hb hab)]
        exact Finset.card_image_le
    have hfa : xa.fAlive = xd.fAlive := by rw [hst]
    have hef : xa.eFate = xd.eFate := by rw [hst]
    have hep : xa.ePos = xd.ePos := by rw [hst]
    have hfp : ∀ u, xa.fPos u = if u ∈ M then dest u else xd.fPos u := fun u => by rw [hst]
    constructor
    · rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · rw [hfa] at hu; rw [hfp] at hp; split_ifs at hp with hM
        · have hm : h ∈ M.image xd.fPos := himg ▸ Finset.mem_image.mpr ⟨u, hM, hp⟩
          rcases Finset.mem_image.mp hm with ⟨v, hv, hvp⟩
          exact Or.inl ⟨v, (hMal v hv).1, hvp⟩
        · exact Or.inl ⟨u, hu, hp⟩
      · exact Or.inr ⟨e, hef ▸ hf, hep ▸ hp⟩
    · rintro (⟨u, hu, hp⟩ | ⟨e, hf, hp⟩)
      · by_cases hM : u ∈ M
        · have hm : h ∈ M.image dest := himg.symm ▸ Finset.mem_image.mpr ⟨u, hM, hp⟩
          rcases Finset.mem_image.mp hm with ⟨v, hv, hvp⟩
          exact Or.inl ⟨v, hfa.symm ▸ (hMal v hv).1, by simp [hfp, hv, hvp]⟩
        · exact Or.inl ⟨u, hfa.symm ▸ hu, by simp [hfp, hM, hp]⟩
      · exact Or.inr ⟨e, hef.symm ▸ hf, hep.symm ▸ hp⟩
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      CycleSkipRel M dest xd xa → (∀ u, (xd.fDur u).sticky = false) →
      (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell → (∀ u, a ≠ .castSticky u) →
      (∀ w ∈ M, actMentionsW a w = false) → enabled I xa a →
      enabled I xd a ∧ CycleSkipRel M dest (apply I xd a) (apply I xa a) ∧
      (∀ w ∈ M, (apply I xd a).fMoveRem w = xd.fMoveRem w) := by
    intro xd xa a hR hns hnd hnmw hnstk hnm hen
    have hocc := hocc_iff hR
    obtain ⟨hst, hMal, hsurj, hinj, hmr_le, hlm_rel⟩ := hR
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hst0, h1, h2, h3, h4, h5⟩
      have hcd := chargeSpell_eq_struct yd sp' wc'; have hca := chargeSpell_eq_struct ya sp' wc'
      have hh : (chargeSpell ya sp' wc').hand = (chargeSpell yd sp' wc').hand := by unfold chargeSpell; rw [hst0]
      have hm : (chargeSpell ya sp' wc').mana = (chargeSpell yd sp' wc').mana := by unfold chargeSpell; rw [hst0]
      have hr : (chargeSpell ya sp' wc').repeatActive = (chargeSpell yd sp' wc').repeatActive := by unfold chargeSpell; rw [hst0]
      refine ⟨?_, ?_, ?_, h3, ?_, ?_⟩
      · rw [hca, hh, hm, hr, hcd, hst0]
      · intro w hw; rw [hca, hcd]; exact h1 w hw
      · intro w hw; rw [hcd]; exact h2 w hw
      · intro u hu hal; rw [hcd] at hal ⊢; rw [hca]; exact h4 u hu hal
      · intro u hu hal hlm; rw [hcd] at hal hlm; rw [hca]; exact h5 u hu hal hlm
    have hna : ∀ (u : FUnit U S), u ∉ M → ∀ {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (noteAction yd u) (noteAction ya u) ∧
        (∀ w ∈ M, (noteAction yd u).fMoveRem w = yd.fMoveRem w) := by
      intro u huM yd ya ⟨hst0, h1, h2, h3, h4, h5⟩
      have hna_d := noteAction_eq_struct yd u; have hna_a := noteAction_eq_struct ya u
      have hmr_M : ∀ w ∈ M, (noteAction yd u).fMoveRem w = yd.fMoveRem w := by
        intro w hw; unfold noteAction
        cases hlm : yd.lastMover with
        | none => rfl
        | some prev =>
          dsimp only; split_ifs with hc
          · have hpw : prev ≠ w := fun hEq => by subst prev; exact (h1 w hw).2.1 hlm
            exact Function.update_of_ne (Ne.symm hpw) _ _
          · rfl
      refine ⟨⟨?_, ?_, ?_, h3, ?_, ?_⟩, hmr_M⟩
      · rw [hna_a, hna_d, hst0]
      · intro w hw
        refine ⟨by rw [noteAction_fAlive]; exact (h1 w hw).1,
                by rw [noteAction_lastMover_eq]; exact (h1 w hw).2.1,
                by have hle := noteAction_fMoveRem_le ya u w; have h0 := (h1 w hw).2.2; omega⟩
      · intro w hw; rw [noteAction_fPos]; exact h2 w hw
      · intro x hxM hal
        rw [noteAction_fAlive] at hal
        have hxle := h4 x hxM hal
        unfold noteAction
        cases hlm_d : yd.lastMover with
        | none =>
          cases hlm_a : ya.lastMover with
          | none => exact hxle
          | some pa =>
            dsimp only; split_ifs
            · dsimp only; by_cases hxp : x = pa
              · subst hxp; simp [Function.update_self]
              · rw [Function.update_of_ne hxp]; exact hxle
            · exact hxle
        | some pd =>
          dsimp only; split_ifs with hcd
          · dsimp only; by_cases hxpd : x = pd
            · subst hxpd
              rcases h5 x hxM hal hlm_d with hlma | h0
              · rw [hlma]; dsimp only
                have hca : x ≠ u ∧ x ∈ ya.fAlive := ⟨hcd.1, by rw [hst0]; exact hcd.2⟩
                simp [hca, Function.update_self]
              · have := noteAction_fMoveRem_le ya u x; unfold noteAction at this; omega
            · rw [Function.update_of_ne hxpd]
              have := noteAction_fMoveRem_le ya u x; unfold noteAction at this; omega
          · have := noteAction_fMoveRem_le ya u x; unfold noteAction at this; omega
      · intro x hxM hal hlm_d
        rw [noteAction_fAlive] at hal
        rw [noteAction_lastMover_eq] at hlm_d
        rcases h5 x hxM hal hlm_d with hlma | h0
        · exact Or.inl (by rw [noteAction_lastMover_eq]; exact hlma)
        · exact Or.inr (by have := noteAction_fMoveRem_le ya u x; omega)
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (applyKillCore I yd e') (applyKillCore I ya e') ∧
        (applyKillCore I yd e').fMoveRem = yd.fMoveRem := by
      intro e' yd ya ⟨hst0, h1, h2, h3, h4, h5⟩
      have heu : ya.eUndying = yd.eUndying := by rw [hst0]
      unfold applyKillCore; rw [heu]; split_ifs
      · exact ⟨⟨by rw [hst0], h1, h2, h3, h4, h5⟩, rfl⟩
      · exact ⟨⟨by rw [hst0], h1, h2, h3, h4, h5⟩, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (applyKillEnemy I yd e') (applyKillEnemy I ya e') ∧
        (applyKillEnemy I yd e').fMoveRem = yd.fMoveRem := by
      intro e' yd ya hr
      have hsc : ya.eSoulCatcher = yd.eSoulCatcher := by rw [hr.1]
      have hed : ya.eDur = yd.eDur := by rw [hr.1]
      unfold applyKillEnemy; dsimp only; rw [hsc, hed]; split_ifs
      · exact ⟨⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩, rfl⟩
      · exact hkc e' ⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩
      · exact ⟨⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩, rfl⟩
      · exact hkc e' hr
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) ∧
        (applyDirectDmg I yd e' d).fMoveRem = yd.fMoveRem := by
      intro e' d yd ya hr
      have hdmg : ya.eDmg = yd.eDmg := by rw [hr.1]
      unfold applyDirectDmg; dsimp only; rw [hdmg]; split_ifs
      · exact hke e' ⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩
      · exact ⟨⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') ∧
        (applyUnsummonEnemy I yd e' p').fMoveRem = yd.fMoveRem := by
      intro e' p' yd ya hr
      have hed : ya.eDur = yd.eDur := by rw [hr.1]
      unfold applyUnsummonEnemy; dsimp only; rw [hed]; split_ifs
      · exact hdm e' _ hr
      · exact ⟨⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩, rfl⟩
      · exact hke e' ⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩
      · exact ⟨⟨by rw [hr.1], hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2⟩, rfl⟩
    have hcs : ∀ (u : FUnit U S), u ∉ M → ∀ (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        CycleSkipRel M dest yd ya →
        CycleSkipRel M dest (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) ∧
        (∀ w ∈ M, (applyCombatStrike I yd u e' d isSt).fMoveRem w = yd.fMoveRem w) := by
      intro u huM e' d isSt yd ya hr
      obtain ⟨hn, hmr_na⟩ := hna u huM hr
      have hab : (noteAction ya u).eAbsorb = (noteAction yd u).eAbsorb := by rw [hn.1]
      have hcr : (noteAction ya u).eCrit = (noteAction yd u).eCrit := by rw [hn.1]
      have hbase : CycleSkipRel M dest
          { noteAction yd u with
            fAttacked := insert u (noteAction yd u).fAttacked
            fLastTarget := Function.update (noteAction yd u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction yd u).eCrit e') then Function.update (noteAction yd u).eCrit e' ((noteAction yd u).eCrit e' - 1) else (noteAction yd u).eCrit }
          { noteAction ya u with
            fAttacked := insert u (noteAction ya u).fAttacked
            fLastTarget := Function.update (noteAction ya u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction ya u).eCrit e') then Function.update (noteAction ya u).eCrit e' ((noteAction ya u).eCrit e' - 1) else (noteAction ya u).eCrit } := by
        refine ⟨by rw [hn.1], hn.2.1, hn.2.2.1, hn.2.2.2.1, hn.2.2.2.2.1, hn.2.2.2.2.2⟩
      unfold applyCombatStrike; dsimp only; rw [hcr] at hbase; rw [hcr]
      by_cases hA : e' ∈ (noteAction yd u).eAbsorb
      · have hAa : e' ∈ (noteAction ya u).eAbsorb := by rw [hab]; exact hA
        simp only [hA, hAa, ↓reduceIte]
        exact ⟨⟨by rw [hn.1], hn.2.1, hn.2.2.1, hn.2.2.2.1, hn.2.2.2.2.1, hn.2.2.2.2.2⟩, hmr_na⟩
      · have hAa : e' ∉ (noteAction ya u).eAbsorb := by rw [hab]; exact hA
        simp only [hA, hAa, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have r := hdm e' (if decide (0 < (noteAction yd u).eCrit e') then 2 * d else d) hbase; exact ⟨r.1, fun w hw => (congrFun r.2 w).trans (hmr_na w hw)⟩
        · simp only [↓reduceIte]
          have r := hun e' (if decide (0 < (noteAction yd u).eCrit e') then 2 else 1) hbase; exact ⟨r.1, fun w hw => (congrFun r.2 w).trans (hmr_na w hw)⟩
    have hfp_ne : ∀ u, u ∉ M → xa.fPos u = xd.fPos u := fun u hu => by rw [hst]; simp [hu]
    have hfm_ne : ∀ u, u ∉ M → (u ∈ xa.fMoved ↔ u ∈ xd.fMoved) := fun u hu => by rw [hst]; simp [hu]
    have hfs_eq : ∀ u, fStats I xa u = fStats I xd u := fun u => by unfold fStats; rw [hst]
    have hfim_eq : ∀ u, fIsMinion I xa u = fIsMinion I xd u := fun u => by unfold fIsMinion; rw [hst]
    have hes_eq : ∀ e', eStats I xa e' = eStats I xd e' := by
      intro e'; unfold eStats enemyStickyAdj
      have h1 : xa.eDur e' = xd.eDur e' := by rw [hst]
      rw [h1]; congr 1; apply decide_eq_decide.mpr; constructor
      · rintro ⟨u, _, hst_u, _⟩; have : (xa.fDur u).sticky = false := by rw [hst]; exact hns u
        rw [this] at hst_u; cases hst_u
      · rintro ⟨u, _, hst_u, _⟩; rw [hns u] at hst_u; cases hst_u
    have hst_lk : ∀ u, u ∉ M → (friendlyStickyLocked I xa u ↔ friendlyStickyLocked I xd u) := fun u hu => by
      unfold friendlyStickyLocked; rw [hfim_eq u, hfp_ne u hu, hst]
    have htaunt_iff : ∀ u e', u ∉ M → (tauntAllows I xa u e' ↔ tauntAllows I xd u e') := fun u e' hu => by
      unfold tauntAllows; rw [hfim_eq u, hfp_ne u hu, hst]
    have hr0 : CycleSkipRel M dest xd xa := ⟨hst, hMal, hsurj, hinj, hmr_le, hlm_rel⟩
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castSticky u => exact False.elim (hnstk u rfl)
    | move u h' steps =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hal_u : u ∈ xd.fAlive := by rw [hst] at hen; exact hen.1
      have hle_u : xa.fMoveRem u ≤ xd.fMoveRem u := hmr_le u huM hal_u
      have hen_d : enabled I xd (.move u h' steps) := by
        refine ⟨hal_u, by rw [hst] at hen; exact hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.1, (hst_lk u huM).mpr.mt hen.2.2.2.2.1,
                le_trans hen.2.2.2.2.2.1 hle_u, ?_, (hocc h').mpr.mt hen.2.2.2.2.2.2.2⟩
        have hwp := hen.2.2.2.2.2.2.1
        rw [hfs_eq u, hfp_ne u huM] at hwp
        have htr : xa.terrains = xd.terrains := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
        rw [htr, hbl, heh] at hwp; exact hwp
      obtain ⟨hn, hmr_na⟩ := hna u huM hr0
      refine ⟨hen_d, ⟨?_, ?_, ?_, hinj, ?_, ?_⟩, ?_⟩
      · simp only [apply]; rw [hn.1]; dsimp only; congr 1
        · funext x; by_cases hM : x ∈ M
          · have hxu : x ≠ u := fun hEq => huM (hEq ▸ hM)
            simp [hM, Function.update_of_ne hxu]
          · by_cases hxu : x = u
            · subst hxu; simp [hM, Function.update_self]
            · simp [hM, Function.update_of_ne hxu]
        · ext x; simp only [Finset.mem_insert, Finset.mem_union]; tauto
      · intro w hw
        have hwu : w ≠ u := fun hEq => huM (hEq ▸ hw)
        exact ⟨by simp only [apply]; exact (hn.2.1 w hw).1, by simp [apply]; exact Ne.symm hwu,
               by simp [apply, Function.update_of_ne hwu, (hn.2.1 w hw).2.2]⟩
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hn.2.2.1 w hw
        have hvu : v ≠ u := fun hEq => huM (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hvu, hdv]⟩
      · intro x hxM hal_x
        simp only [apply, noteAction_fAlive] at hal_x ⊢
        have hxle := hn.2.2.2.2.1 x hxM (by rw [noteAction_fAlive]; exact hal_x)
        by_cases hxu : x = u
        · subst hxu; simp only [Function.update_self]; omega
        · simp only [Function.update_of_ne hxu]; exact hxle
      · intro x hxM _ hlm_d; simp only [apply] at hlm_d ⊢; exact Or.inl hlm_d
      · intro w hw
        have hwu : w ≠ u := fun hEq => huM (hEq ▸ hw)
        simp only [apply, Function.update_of_ne hwu]; exact hmr_na w hw
    | moveCycle M' dest' =>
      have hdisj : ∀ u ∈ M', u ∉ M := fun u hu hM => by have := hnm u hM; simp [actMentionsW, hu] at this
      have hen_d : enabled I xd (.moveCycle M' dest') := by
        refine ⟨hen.1, hen.2.1, fun u hu => ?_, fun u hu => ?_, hen.2.2.2.2⟩
        · have huM := hdisj u hu; have h0 := hen.2.2.1 u hu
          have hal_u : u ∈ xd.fAlive := by rw [hst] at h0; exact h0.1
          have hle_u := hmr_le u huM hal_u
          have hwp := h0.2.2.2.2.2
          rw [hfs_eq u, hfp_ne u huM] at hwp
          have htr : xa.terrains = xd.terrains := by rw [hst]
          have hbl : xa.blockades = xd.blockades := by rw [hst]
          have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
          rw [htr, hbl, heh] at hwp
          exact ⟨hal_u, by rw [hst] at h0; exact h0.2.1, by rw [hst] at h0; exact h0.2.2.1,
                 by rw [hst] at h0; exact h0.2.2.2.1, (hst_lk u huM).mpr.mt h0.2.2.2.2.1,
                 walkPath_mono_steps hle_u hwp⟩
        · obtain ⟨v, hv, hdv⟩ := hen.2.2.2.1 u hu
          exact ⟨v, hv, hdv.trans (hfp_ne v (hdisj v hv))⟩
      refine ⟨hen_d, ⟨?_, ?_, ?_, hinj, ?_, ?_⟩, ?_⟩
      · simp only [apply]; rw [hst]; dsimp only; congr 1
        · funext x; by_cases hM : x ∈ M
          · have hxM' : x ∉ M' := fun h' => hdisj x h' hM
            simp [hM, hxM']
          · by_cases hxM' : x ∈ M' <;> simp [hM, hxM']
        · ext x; simp only [Finset.mem_union]; tauto
      · intro w hw
        have hwM' : w ∉ M' := fun h' => hdisj w h' hw
        exact ⟨(hMal w hw).1, by simp [apply], by simp [apply, hwM', (hMal w hw).2.2]⟩
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hsurj w hw
        have hvM' : v ∉ M' := fun h' => hdisj v h' hv
        exact ⟨v, hv, by simp [apply, hvM', hdv]⟩
      · intro x hxM hal_x
        simp only [apply] at hal_x ⊢
        by_cases hxM' : x ∈ M'
        · simp [hxM']
        · simp only [hxM', ↓reduceIte]
          by_cases hlm_a : xa.lastMover = some x
          · simp [hlm_a]
          · simp only [hlm_a, ↓reduceIte]
            by_cases hlm_d : xd.lastMover = some x
            · simp only [hlm_d, ↓reduceIte]
              rcases hlm_rel x hxM hal_x hlm_d with hlma | h0
              · exact absurd hlma hlm_a
              · omega
            · simp only [hlm_d, ↓reduceIte]; exact hmr_le x hxM hal_x
      · intro x _ _ hlm_d; simp only [apply] at hlm_d; cases hlm_d
      · intro w hw
        have hwM' : w ∉ M' := fun h' => hdisj w h' hw
        simp only [apply, hwM', ↓reduceIte, (hMal w hw).2.1]
    | exile u =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.exile u) := by
        rw [enabled] at hen ⊢; rw [hfim_eq u] at hen; rw [hst] at hen; exact hen
      refine ⟨hen_d, ⟨by simp only [apply]; rw [hst], ?_, hsurj, hinj, ?_, ?_⟩, fun _ _ => rfl⟩
      · intro w hw
        have hwu : w ≠ u := fun hEq => huM (hEq ▸ hw)
        exact ⟨Finset.mem_erase.mpr ⟨hwu, (hMal w hw).1⟩, (hMal w hw).2.1, (hMal w hw).2.2⟩
      · intro x hxM hal_x; exact hmr_le x hxM (Finset.mem_of_mem_erase hal_x)
      · intro x hxM hal_x hlm; exact hlm_rel x hxM (Finset.mem_of_mem_erase hal_x) hlm
    | attack u e' fa =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.attack u e' fa) := by
        simp only [enabled] at hen ⊢
        rw [hfs_eq u, hfp_ne u huM, htaunt_iff u e' huM] at hen
        refine ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1,
                fun hl => (hfm_ne u huM).mpr.mt (hen.2.2.2.2.2.1 hl),
                by rw [hst] at hen; exact hen.2.2.2.2.2.2.1, hen.2.2.2.2.2.2.2⟩
      refine ⟨hen_d, ?_⟩
      simp only [apply, hfs_eq u]; split_ifs
      · exact hcs u huM e' 1 true (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) })
          ⟨by rw [hst], hMal, hsurj, hinj, hmr_le, hlm_rel⟩
      · exact hcs u huM e' fa false (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) })
          ⟨by rw [hst], hMal, hsurj, hinj, hmr_le, hlm_rel⟩
      · exact hcs u huM e' (fStats I xd u).attack false hr0
    | spawnUnit slot t h' anc =>
      have haM : anc ∉ M := fun hM => by have := hnm anc hM; simp [actMentionsW] at this
      have hsM : Sum.inr slot ∉ M := fun hM => by have := hnm (Sum.inr slot) hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.spawnUnit slot t h' anc) := by
        refine ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                (hocc h').mpr.mt hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1, ?_⟩
        have h0 := hen.2.2.2.2.2.2; rw [hfs_eq anc, hfp_ne anc haM] at h0
        have hlg : xa.fLesserGrant = xd.fLesserGrant := by rw [hst]
        have hfg : xa.fFarGrant = xd.fFarGrant := by rw [hst]
        rw [hlg, hfg] at h0; exact h0
      obtain ⟨hn, hmr_na⟩ := hna anc haM hr0
      have hfs_na : fStats I (noteAction xa anc) anc = fStats I (noteAction xd anc) anc := by unfold fStats; rw [hn.1]
      have hfp_na : (noteAction xa anc).fPos anc = (noteAction xd anc).fPos anc := by rw [hn.1]; simp [haM]
      have hlg_na : (noteAction xa anc).fLesserGrant = (noteAction xd anc).fLesserGrant := by rw [hn.1]
      refine ⟨hen_d, ⟨?_, ?_, ?_, hinj, ?_, ?_⟩, ?_⟩
      · simp only [apply, hfs_na, hfp_na, hlg_na]; rw [hn.1]; dsimp only; congr 1
        funext x; by_cases hM : x ∈ M
        · have hxs : x ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hM)
          simp [hM, Function.update_of_ne hxs]
        · by_cases hxs : x = Sum.inr slot
          · subst hxs; simp [hM, Function.update_self]
          · simp [hM, Function.update_of_ne hxs]
      · intro w hw
        have hws : w ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hw)
        exact ⟨by simp only [apply, Finset.mem_insert]; exact Or.inr (hn.2.1 w hw).1, (hn.2.1 w hw).2.1,
               by simp [apply, Function.update_of_ne hws, (hn.2.1 w hw).2.2]⟩
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hn.2.2.1 w hw
        have hvs : v ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hvs, hdv]⟩
      · intro x hxM hal_x; simp only [apply, Finset.mem_insert] at hal_x ⊢
        by_cases hxs : x = Sum.inr slot
        · subst hxs; simp [Function.update_self]
        · simp only [Function.update_of_ne hxs]
          rcases hal_x with rfl | hal_x'; exact absurd rfl hxs; exact hn.2.2.2.2.1 x hxM hal_x'
      · intro x hxM hal_x hlm_d; simp only [apply, Finset.mem_insert] at hal_x hlm_d ⊢
        by_cases hxs : x = Sum.inr slot
        · subst hxs; right; simp [Function.update_self]
        · simp only [Function.update_of_ne hxs]
          rcases hal_x with rfl | hal_x'; exact absurd rfl hxs; exact hn.2.2.2.2.2 x hxM hal_x' hlm_d
      · intro w hw
        have hws : w ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hw)
        simp only [apply, Function.update_of_ne hws]; exact hmr_na w hw
    | castRaiseZombie anc slot h' =>
      have haM : anc ∉ M := fun hM => by have := hnm anc hM; simp [actMentionsW] at this
      have hsM : Sum.inr slot ∉ M := fun hM => by have := hnm (Sum.inr slot) hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castRaiseZombie anc slot h') := by
        refine ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                hfim_eq anc ▸ hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1, ?_,
                (hocc h').mpr.mt hen.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2⟩
        have h0 := hen.2.2.2.2.1; rw [hfp_ne anc haM] at h0
        have hfg : xa.fFarGrant = xd.fFarGrant := by rw [hst]
        rw [hfg] at h0; exact h0
      obtain ⟨hn, hmr_na⟩ := hna anc haM (hch .raise_zombie 0 hr0)
      have hfp_na : (noteAction (chargeSpell xa .raise_zombie 0) anc).fPos anc =
                    (noteAction (chargeSpell xd .raise_zombie 0) anc).fPos anc := by rw [hn.1]; simp [haM]
      refine ⟨hen_d, ⟨?_, ?_, ?_, hinj, ?_, ?_⟩, ?_⟩
      · simp only [apply, hfp_na]; rw [hn.1]; dsimp only; congr 1
        funext x; by_cases hM : x ∈ M
        · have hxs : x ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hM)
          simp [hM, Function.update_of_ne hxs]
        · by_cases hxs : x = Sum.inr slot
          · subst hxs; simp [hM, Function.update_self]
          · simp [hM, Function.update_of_ne hxs]
      · intro w hw
        have hws : w ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hw)
        exact ⟨by simp only [apply, Finset.mem_insert]; exact Or.inr (hn.2.1 w hw).1, (hn.2.1 w hw).2.1,
               by simp [apply, Function.update_of_ne hws, (hn.2.1 w hw).2.2]⟩
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hn.2.2.1 w hw
        have hvs : v ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hvs, hdv]⟩
      · intro x hxM hal_x; simp only [apply, Finset.mem_insert] at hal_x ⊢
        by_cases hxs : x = Sum.inr slot
        · subst hxs; simp [Function.update_self]
        · simp only [Function.update_of_ne hxs]
          rcases hal_x with rfl | hal_x'; exact absurd rfl hxs; exact hn.2.2.2.2.1 x hxM hal_x'
      · intro x hxM hal_x hlm_d; simp only [apply, Finset.mem_insert] at hal_x hlm_d ⊢
        by_cases hxs : x = Sum.inr slot
        · subst hxs; right; simp [Function.update_self]
        · simp only [Function.update_of_ne hxs]
          rcases hal_x with rfl | hal_x'; exact absurd rfl hxs; exact hn.2.2.2.2.2 x hxM hal_x' hlm_d
      · intro w hw
        have hws : w ≠ Sum.inr slot := fun hEq => hsM (hEq ▸ hw)
        simp only [apply, Function.update_of_ne hws]
        rw [hmr_na w hw, chargeSpell_eq_struct]
    | castTerrain τ anc h' =>
      have haM : anc ∉ M := fun hM => by have := hnm anc hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castTerrain τ anc h') := by
        refine ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                hfp_ne anc haM ▸ hen.2.2.1,
                ⟨(hocc h').mpr.mt hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
                by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2⟩
      obtain ⟨hn, hmr_na⟩ := hna anc haM (hch τ.spellId 0 hr0)
      exact ⟨hen_d, ⟨by simp only [apply]; rw [hn.1], hn.2.1, hn.2.2.1, hinj, hn.2.2.2.2.1, hn.2.2.2.2.2⟩,
             fun w hw => by simp only [apply]; rw [hmr_na w hw, chargeSpell_eq_struct]⟩
    | castTerraformFriendly τ anc h' =>
      have haM : anc ∉ M := fun hM => by have := hnm anc hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castTerraformFriendly τ anc h') := by
        refine ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                hfp_ne anc haM ▸ hen.2.2.1,
                ⟨(hocc h').mpr.mt hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
                by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2⟩
      obtain ⟨hn, hmr_na⟩ := hna anc haM (hch .terraform 0 hr0)
      exact ⟨hen_d, ⟨by simp only [apply]; rw [hn.1], hn.2.1, hn.2.2.1, hinj, hn.2.2.2.2.1, hn.2.2.2.2.2⟩,
             fun w hw => by simp only [apply]; rw [hmr_na w hw, chargeSpell_eq_struct]⟩
    | castTerraformEnemy τ e' h' =>
      have hen_d : enabled I xd (.castTerraformEnemy τ e' h') :=
        ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
         ⟨(hocc h').mpr.mt hen.2.2.1.1, hen.2.2.1.2.1, hen.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.1.2.2.2⟩,
         by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2⟩
      have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0
      exact ⟨hen_d, ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castBlockade anc h' =>
      have haM : anc ∉ M := fun hM => by have := hnm anc hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castBlockade anc h') :=
        ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
         hfp_ne anc haM ▸ hen.2.2.1,
         ⟨(hocc h').mpr.mt hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
         by rw [hst] at hen; exact hen.2.2.2.2.1, by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2⟩
      have hc := hch .blockade 0 hr0
      exact ⟨hen_d, ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castReposition u h' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castReposition u h') :=
        ⟨by rw [hst] at hen; exact hen.1, hfim_eq u ▸ hen.2.1, hfp_ne u huM ▸ hen.2.2.1,
         (hocc h').mpr.mt hen.2.2.2.1, by simp only [enabled] at hen; rw [hfs_eq u] at hen; rw [hst] at hen; exact hen.2.2.2.2.1,
         by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2⟩
      have hc := hch .reposition 0 hr0
      refine ⟨hen_d, ⟨?_, hc.2.1, ?_, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩, fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
      · simp only [apply]; rw [hc.1]; dsimp only; congr 1
        funext x; by_cases hM : x ∈ M
        · have hxu : x ≠ u := fun hEq => huM (hEq ▸ hM)
          simp [hM, Function.update_of_ne hxu]
        · by_cases hxu : x = u
          · subst hxu; simp [hM, Function.update_self]
          · simp [hM, Function.update_of_ne hxu]
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hc.2.2.1 w hw
        have hvu : v ≠ u := fun hEq => huM (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hvu, hdv]⟩
    | castRetreat u h' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castRetreat u h') :=
        ⟨by rw [hst] at hen; exact hen.1, hfim_eq u ▸ hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
         hfp_ne u huM ▸ hen.2.2.2.1, (hocc h').mpr.mt hen.2.2.2.2.1,
         by simp only [enabled] at hen; rw [hfs_eq u] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
         by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩
      have hc := hch .retreat 0 hr0
      refine ⟨hen_d, ⟨?_, hc.2.1, ?_, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩, fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
      · simp only [apply]; rw [hc.1]; dsimp only; congr 1
        funext x; by_cases hM : x ∈ M
        · have hxu : x ≠ u := fun hEq => huM (hEq ▸ hM)
          simp [hM, Function.update_of_ne hxu]
        · by_cases hxu : x = u
          · subst hxu; simp [hM, Function.update_self]
          · simp [hM, Function.update_of_ne hxu]
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hc.2.2.1 w hw
        have hvu : v ≠ u := fun hEq => huM (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hvu, hdv]⟩
    | castPortal w₁ w₂ =>
      have h1M : w₁ ∉ M := fun hM => by have := hnm w₁ hM; simp [actMentionsW] at this
      have h2M : w₂ ∉ M := fun hM => by have := hnm w₂ hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castPortal w₁ w₂) :=
        ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, hen.2.2.1,
         hfim_eq w₁ ▸ hen.2.2.2.1, hfim_eq w₂ ▸ hen.2.2.2.2.1,
         by simp only [enabled] at hen; rw [hfs_eq w₁, hfp_ne w₂ h2M] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
         by simp only [enabled] at hen; rw [hfs_eq w₂, hfp_ne w₁ h1M] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.1,
         by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2⟩
      have hc := hch .portal 0 hr0
      have hp1 : (chargeSpell xa .portal 0).fPos w₁ = (chargeSpell xd .portal 0).fPos w₁ := by rw [hc.1]; simp [h1M]
      have hp2 : (chargeSpell xa .portal 0).fPos w₂ = (chargeSpell xd .portal 0).fPos w₂ := by rw [hc.1]; simp [h2M]
      refine ⟨hen_d, ⟨?_, hc.2.1, ?_, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩, fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
      · simp only [apply, hp1, hp2]; rw [hc.1]; dsimp only; congr 1
        funext x; by_cases hM : x ∈ M
        · have hx1 : x ≠ w₁ := fun hEq => h1M (hEq ▸ hM)
          have hx2 : x ≠ w₂ := fun hEq => h2M (hEq ▸ hM)
          simp [hM, Function.update_of_ne hx2, Function.update_of_ne hx1]
        · by_cases hx2 : x = w₂
          · subst hx2; simp [hM, Function.update_self]
          · by_cases hx1 : x = w₁
            · subst hx1; simp [hM, Function.update_of_ne hx2, Function.update_self]
            · simp [hM, Function.update_of_ne hx2, Function.update_of_ne hx1]
      · intro w hw; obtain ⟨v, hv, hdv⟩ := hc.2.2.1 w hw
        have hv1 : v ≠ w₁ := fun hEq => h1M (hEq ▸ hv)
        have hv2 : v ≠ w₂ := fun hEq => h2M (hEq ▸ hv)
        exact ⟨v, hv, by simp [apply, Function.update_of_ne hv2, Function.update_of_ne hv1, hdv]⟩
    | castCleave u e' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castCleave u e') := by
        simp only [enabled] at hen ⊢
        rw [hfim_eq u, hfs_eq u, hfp_ne u huM, htaunt_iff u e' huM] at hen
        unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen
      have r := hcs u huM e' 1 false (hch .cleave (I.typeStats (I.eType e')).ward hr0)
      exact ⟨hen_d, r.1, fun w hw => (r.2 w hw).trans (by rw [chargeSpell_eq_struct])⟩
    | castSunder u e' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castSunder u e') := by
        simp only [enabled] at hen ⊢
        rw [hfim_eq u, hfs_eq u, hfp_ne u huM, htaunt_iff u e' huM] at hen
        unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen
      have r := hcs u huM e' 2 false (hch .sunder (I.typeStats (I.eType e')).ward hr0)
      exact ⟨hen_d, r.1, fun w hw => (r.2 w hw).trans (by rw [chargeSpell_eq_struct])⟩
    | castIntoTheVoid u e' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castIntoTheVoid u e') := by
        simp only [enabled] at hen ⊢
        rw [hfim_eq u, hfs_eq u, hfp_ne u huM, htaunt_iff u e' huM] at hen
        unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen
      have r := hcs u huM e' 1 true (hch .into_the_void (I.typeStats (I.eType e')).ward hr0)
      exact ⟨hen_d, r.1, fun w hw => (r.2 w hw).trans (by rw [chargeSpell_eq_struct])⟩
    | castUnholyMight u e' =>
      have huM : u ∉ M := fun hM => by have := hnm u hM; simp [actMentionsW] at this
      have hen_d : enabled I xd (.castUnholyMight u e') := by
        simp only [enabled] at hen ⊢
        rw [hfim_eq u, hfs_eq u, hfp_ne u huM] at hen
        unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen
      have r := hcs u huM e' 1 true (hch .unholy_might (I.typeStats (I.eType e')).ward hr0)
      exact ⟨hen_d, r.1, fun w hw => (r.2 w hw).trans (by rw [chargeSpell_eq_struct])⟩
    | castFester e' =>
      have r := hdm e' 1 (hch .fester (I.typeStats (I.eType e')).ward hr0)
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen, r.1,
             fun w _ => (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])⟩
    | castDismember e' =>
      have r := hdm e' 3 (hch .dismember (I.typeStats (I.eType e')).ward hr0)
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen, r.1,
             fun w _ => (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])⟩
    | castUnsummon e' =>
      have r := hun e' 1 (hch .unsummon (I.typeStats (I.eType e')).ward hr0)
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen, r.1,
             fun w _ => (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])⟩
    | castWildCardDmg e' =>
      have r := hdm e' 1 (hch .wild_card (I.typeStats (I.eType e')).ward hr0)
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen, r.1,
             fun w _ => (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])⟩
    | castWildCardUnsummon e' =>
      have r := hun e' 1 (hch .wild_card (I.typeStats (I.eType e')).ward hr0)
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen, r.1,
             fun w _ => (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])⟩
    | castStumble e' h' =>
      have hc := hch .stumble (I.typeStats (I.eType e')).ward hr0
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.1, (hocc h').mpr.mt hen.2.2.2.2.1,
              by simp only [enabled] at hen; rw [hes_eq e'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castDoubleStumble e' h' =>
      have hc := hch .double_stumble (I.typeStats (I.eType e')).ward hr0
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.1, (hocc h').mpr.mt hen.2.2.2.2.1,
              by simp only [enabled] at hen; rw [hes_eq e'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castForceBack e' h' =>
      have hc := hch .force_back (I.typeStats (I.eType e')).ward hr0
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.1, (hocc h').mpr.mt hen.2.2.2.2.1,
              by simp only [enabled] at hen; rw [hes_eq e'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWildCardMove e' h' =>
      have hc := hch .wild_card (I.typeStats (I.eType e')).ward hr0
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.1, (hocc h').mpr.mt hen.2.2.2.2.1,
              by simp only [enabled] at hen; rw [hes_eq e'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castTrap e' h' =>
      have hc := hch .trap (I.typeStats (I.eType e')).ward hr0
      have hdmg : (chargeSpell xa .trap (I.typeStats (I.eType e')).ward).eDmg =
                  (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.1]
      have r := hdm e' 1 hc
      refine ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
               fun hlt => let h0 := hen.2.2.2.1 (by rw [hst]; exact hlt);
                 ⟨by rw [hst] at h0; exact h0.1, (hocc h').mpr.mt h0.2.1, by rw [hes_eq e'] at h0; rw [hst] at h0; exact h0.2.2⟩,
               by simp only [enabled] at hen; unfold canPaySpell at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2⟩, ?_, ?_⟩
      · simp only [apply, hdmg]; split_ifs
        · exact ⟨by rw [r.1.1], r.1.2.1, r.1.2.2.1, hinj, r.1.2.2.2.2.1, r.1.2.2.2.2.2⟩
        · exact r.1
      · intro w _; simp only [apply]; split_ifs <;> exact (congrFun r.2 w).trans (by rw [chargeSpell_eq_struct])
    | castImpendingDoom e' =>
      have hc := hch .impending_doom (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell, eBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castNormalize τ =>
      have hc := hch .normalize 0 hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castSpawnGrant u =>
      have hc := hch .spawn 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castLesserSpawn u =>
      have hc := hch .lesser_spawn 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castFarspawn u =>
      have hc := hch .farspawn 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castShield u =>
      have hc := hch .shield 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castProtection u =>
      have hc := hch .protection 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castPersistent u =>
      have hc := hch .persistent 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWeaken e' =>
      have hc := hch .weaken (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castNerf e' =>
      have hc := hch .nerf (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castRayOfEnfeeblement e' =>
      have hc := hch .ray_of_enfeeblement (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castFreezeRay e' =>
      have hc := hch .freeze_ray (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castLumbering e' =>
      have hc := hch .lumbering (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castShackle e' =>
      have hc := hch .shackle (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castWingClip e' =>
      have hc := hch .wing_clip (I.typeStats (I.eType e')).ward hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castDrain =>
      have hc := hch .drain 0 hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castTaunt u =>
      have hc := hch .taunt 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castAbsorb u =>
      have hc := hch .absorb 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castUndying u =>
      have hc := hch .undying 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castSoulCatcher u =>
      have hc := hch .soul_catcher 0 hr0
      exact ⟨by simp only [enabled, canPaySpell, fIsMinion, fBannerCount] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
    | castRepeat =>
      have hc := hch .repeat 0 hr0
      exact ⟨by simp only [enabled, canPaySpell] at hen ⊢; rw [hst] at hen; exact hen,
             ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hinj, hc.2.2.2.2.1, hc.2.2.2.2.2⟩,
             fun w _ => by simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      CycleSkipRel M dest sd sa → (∀ u, (sd.fDur u).sticky = false) →
      CoreBlockClean ls → (∀ a ∈ ls, ∀ w ∈ M, actMentionsW a w = false) → FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ CycleSkipRel M dest sd_end sm ∧
        (∀ w ∈ M, sd_end.fMoveRem w = sd.fMoveRem w) := by
    intro sd sa sm ls hR hns hcl hnm hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR, fun _ _ => rfl⟩
    | @cons xa _ a tl hen _ ih =>
      have hcl0 := hcl a List.mem_cons_self
      have ⟨hen_d, hR', hmr'⟩ := hstep hR hns hcl0.1 hcl0.2.1 hcl0.2.2 (hnm a List.mem_cons_self) hen
      have hns' : ∀ u, ((apply I sd a).fDur u).sticky = false :=
        fullExec_preserves_no_sticky I hns (fun z hz => by simp at hz; subst hz; exact hcl0.2.2) (.cons hen_d (.nil _))
      obtain ⟨sd_end, hex_d, hR_end, hmr_e⟩ := ih hR' hns'
        (fun z hz => hcl z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnm z (List.mem_cons_of_mem _ hz))
      exact ⟨sd_end, .cons hen_d hex_d, hR_end, fun w hw => (hmr_e w hw).trans (hmr' w hw)⟩
  have hinit : CycleSkipRel M dest s (apply I s (.moveCycle M dest)) := by
    refine ⟨by simp [apply], fun w hw => ⟨(hen_p.2.2.1 w hw).1, hlm0 w hw, by simp [apply, hw]⟩,
            hen_p.2.2.2.1, hen_p.2.2.2.2, ?_, ?_⟩
    · intro u huM _; simp only [apply, huM, ↓reduceIte]; split_ifs; exact Nat.zero_le _; exact le_rfl
    · intro u huM _ hlm; right; simp [apply, huM, hlm]
  obtain ⟨sd_end, hex_d, hR_end, hmr_end⟩ := hrun hinit hnost hclean hnoM hex_L
  have hen_end : enabled I sd_end (.moveCycle M dest) := by
    refine ⟨hen_p.1, hen_p.2.1, fun w hw => ?_, hR_end.2.2.1, hR_end.2.2.2.1⟩
    have hw_eq := fullExec_unmentioned_unit_eq I w (fun a ha => hnoM a ha w hw) hex_d
    have h0 := hen_p.2.2.1 w hw
    have hfs_w : fStats I sd_end w = fStats I s w := by
      unfold fStats; rw [hw_eq.2.2.1, hw_eq.2.2.2.2.2.2.2.2.1]
      congr 1; simp [hw_eq.2.2.2.2.2.2.2.2.2.1]
    have htr : sd_end.terrains = s_mid.terrains := by rw [hR_end.1]
    have hbl : sd_end.blockades = s_mid.blockades := by rw [hR_end.1]
    have heh : enemyHexes sd_end = enemyHexes s_mid := by unfold enemyHexes livingEnemies; rw [hR_end.1]
    have hef : sd_end.eFate = s_mid.eFate := by rw [hR_end.1]
    have hes : sd_end.eSticky = s_mid.eSticky := by rw [hR_end.1]
    have hep : sd_end.ePos = s_mid.ePos := by rw [hR_end.1]
    refine ⟨hw_eq.1.mpr h0.1, hw_eq.2.2.2.2.2.1.mp.mt h0.2.1, hw_eq.2.2.2.2.1.mp.mt h0.2.2.1,
            hw_eq.2.2.2.2.2.2.1.mp.mt h0.2.2.2.1, ?_, ?_⟩
    · rintro ⟨_, e, hfe, hse, hadj⟩
      rw [hef] at hfe; rw [hes] at hse; rw [hw_eq.2.1, hep] at hadj
      have := hns_mid w hw e hfe hse; rw [hadj] at this; cases this
    · rw [hfs_w, htr, hbl, heh, hmr_end w hw, hw_eq.2.1]; exact hwp_mid w hw
  let s_mid' := apply I sd_end (.moveCycle M dest)
  refine ⟨s_mid', fullExec_append hex_d (.cons hen_end (.nil _)), ⟨?_, ?_, ?_⟩, ?_⟩
  · simp only [s_mid', apply]; rw [hR_end.1]
  · intro u hu_not hal_u
    have hal_d : u ∈ sd_end.fAlive := by rw [hR_end.1] at hal_u; exact hal_u
    by_cases huM : u ∈ M
    · have h0 := (hR_end.2.1 u huM).2.2; simp only [s_mid', apply, huM, ↓reduceIte]; omega
    · simp only [s_mid', apply, huM, ↓reduceIte]
      split_ifs with hlm_d
      · rcases hR_end.2.2.2.2.2 u huM hal_d hlm_d with hlm_a | h0
        · by_cases hpos : 0 < s_mid.fMoveRem u
          · exfalso; apply hu_not; simp [activeLastMoverFinset, hlm_a, hpos]
          · omega
        · omega
      · exact hR_end.2.2.2.2.1 u huM hal_d
  · intro u _ _ hlm'; simp only [s_mid', apply] at hlm'; cases hlm'
  · intro l₁ l₂ xa xd hL hex_a hex_d1
    obtain ⟨xd', hex_d1', hR1, _⟩ := hrun hinit hnost
      (fun z hz => hclean z (hL ▸ List.mem_append_left _ hz))
      (fun z hz => hnoM z (hL ▸ List.mem_append_left _ hz)) hex_a
    have hdet := fullExec_det hex_d1 hex_d1'; subst hdet
    rw [hR1.1]

-- =========================================================================
-- FAMILY 4A: NON-LETHAL CAT 2a DISPLACEMENTS → COMMUTE PAST `suf` TO STAGE 3 (`t_cspell`)
-- =========================================================================

/-- Step-level non-interference predicate for commuting a non-lethal Cat 2a displacement of enemy `e`
from `h_old` to `h'` past an action `a` at intermediate state `s_a` in `suf`. -/
def DispStepOk {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (h_old : H) (isSticky isTaunt : Prop)
    (s_a : FullTurnSt U E S H T) (a : FullAct U E S H T) : Prop :=
  match a with
  | .move w dst steps =>
      WalkPath I.adj (fStats I s_a w) I.water s_a.terrains s_a.blockades (insert h_old (enemyHexes s_a)) steps (s_a.fPos w) dst ∧
      (isSticky → I.adj (s_a.fPos w) h_old = false)
  | .moveCycle M dest =>
      ∀ w ∈ M,
        WalkPath I.adj (fStats I s_a w) I.water s_a.terrains s_a.blockades (insert h_old (enemyHexes s_a)) (s_a.fMoveRem w) (s_a.fPos w) (dest w) ∧
        (isSticky → I.adj (s_a.fPos w) h_old = false)
  | .attack w _ _ | .castCleave w _ | .castSunder w _ | .castIntoTheVoid w _ =>
      isTaunt → I.adj (s_a.fPos w) h_old = false
  | _ => True

def DispSkipRel {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (sp : SpellId) (e : E) (h_old h' : H)
    (isFB isTrap : Bool) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay sp (I.typeStats (I.eType e)).ward sd sa ∧
  sd.eFate e = .keep ∧ sd.ePos e = h_old ∧
  sa = { sd with
    hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
    ePos := Function.update sd.ePos e h',
    eForceBack := if isFB then insert e sd.eForceBack else sd.eForceBack,
    eDmg := if isTrap then Function.update sd.eDmg e (sd.eDmg e + 1) else sd.eDmg }

/-- **Family 4A (`commute_disp_past_block`)**: Commute any non-lethal Cat 2a displacement
(`.castStumble e h'`, `.castDoubleStumble e h'`, `.castForceBack e h'`, `.castWildCardMove e h'`,
or non-lethal `.castTrap e h'` with `s.eDmg e + 1 < I.eHp e`) past a clean, repeat-free block `L`
that never touches `e`, never targets `s.ePos e` or `h'`, and satisfies `DispStepOk` at every step
of `L` — producing the **EXACT** same final state! -/
theorem commute_disp_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (e : E) (h' : H)
    {p : FullAct U E S H T} {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hp : p = .castStumble e h' ∨ p = .castDoubleStumble e h' ∨ p = .castForceBack e h' ∨
          p = .castWildCardMove e h' ∨ (p = .castTrap e h' ∧ s.eDmg e + 1 < I.eHp e))
    (hen_p : enabled I s p)
    (hex_L : FullExec I (apply I s p) L s_mid)
    (hclean : CoreBlockClean L)
    (hnost : ∀ u, (s.fDur u).sticky = false)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoE : ∀ a ∈ L, actTouchesEnemy a e = false)
    (hnoOld : ∀ a ∈ L, actTargetsHex a (s.ePos e) = false)
    (hnoNew : ∀ a ∈ L, actTargetsHex a h' = false)
    (hstepOk : ∀ (l₁ l₂ : List (FullAct U E S H T)) (a : FullAct U E S H T) (s_a : FullTurnSt U E S H T),
      L = l₁ ++ [a] ++ l₂ → FullExec I (apply I s p) l₁ s_a →
      DispStepOk I (s.ePos e) (e ∈ s.eSticky) (e ∈ s.eTaunt) s_a a) :
    FullExec I s (L ++ [p]) s_mid := by
  let h_old := s.ePos e
  have hgen : ∀ (sp : SpellId) (isFB isTrap : Bool),
      (sp = .stumble ∨ sp = .double_stumble ∨ sp = .force_back ∨ sp = .wild_card ∨ sp = .trap) →
      (isTrap = true → s.eDmg e + 1 < I.eHp e) →
      (s.eFate e = .keep ∧ I.eNecro e = false ∧ 0 < s.eDmg e ∧
        ¬ isOccupied s h' ∧ canEnterHex (eStats I s e) I.water s.terrains s.blockades h' ∧
        canPaySpell s sp (I.typeStats (I.eType e)).ward) →
      (∀ x, x.eFate e = .keep → x.ePos e = h_old → x.eDmg e = s.eDmg e →
        ¬ isOccupied x h' → canEnterHex (eStats I x e) I.water x.terrains x.blockades h' →
        canPaySpell x sp (I.typeStats (I.eType e)).ward → enabled I x p) →
      (∀ x, (isTrap = true → x.eDmg e + 1 < I.eHp e) →
        apply I x p = let s1 := chargeSpell x sp (I.typeStats (I.eType e)).ward
          { s1 with
            ePos := Function.update s1.ePos e h',
            eForceBack := if isFB then insert e s1.eForceBack else s1.eForceBack,
            eDmg := if isTrap then Function.update s1.eDmg e (s1.eDmg e + 1) else s1.eDmg }) →
      FullExec I s (L ++ [p]) s_mid := by
    intro sp isFB isTrap _ htrap_lt hen0 hen_mk happ_eq
    have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
        DispSkipRel I sp e h_old h' isFB isTrap xd xa →
        (e ∈ xd.eSticky ↔ e ∈ s.eSticky) → (e ∈ xd.eTaunt ↔ e ∈ s.eTaunt) →
        (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell → a ≠ .castRepeat →
        actTouchesEnemy a e = false → actTargetsHex a h_old = false →
        DispStepOk I h_old (e ∈ s.eSticky) (e ∈ s.eTaunt) xa a → enabled I xa a →
        enabled I xd a ∧ DispSkipRel I sp e h_old h' isFB isTrap (apply I xd a) (apply I xa a) := by
      intro xd xa a ⟨hpayR, hfe, hpe, hst⟩ hst_e hta_e hnd hnmw hnr hne hnoO hok hen
      have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T},
          DispSkipRel I sp e h_old h' isFB isTrap yd ya → canPaySpell ya sp' wc' →
          DispSkipRel I sp e h_old h' isFB isTrap (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
        intro sp' wc' yd ya ⟨hp0, hfe0, hpe0, hst0⟩ hcp
        have hcd := chargeSpell_eq_struct yd sp' wc'; have hca := chargeSpell_eq_struct ya sp' wc'
        refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, by rw [hcd]; exact hfe0, by rw [hcd]; exact hpe0, ?_⟩
        generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
        generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
        rw [hca, hcd, hst0]
      have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T},
          DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (noteAction yd u) (noteAction ya u) := by
        intro u yd ya ⟨hp0, hfe0, hpe0, hst0⟩
        have hna_d := noteAction_eq_struct yd u; have hna_a := noteAction_eq_struct ya u
        refine ⟨by unfold SkipSpellPay at hp0 ⊢; simp only [noteAction_infMana, noteAction_repeatActive, noteAction_hand, noteAction_mana]; exact hp0,
                by rw [noteAction_eFate]; exact hfe0, by rw [noteAction_ePos]; exact hpe0, ?_⟩
        have hlm : (noteAction ya u).lastMover = (noteAction yd u).lastMover := by rw [noteAction_lastMover_eq, noteAction_lastMover_eq, hst0]
        have hmr : (noteAction ya u).fMoveRem = (noteAction yd u).fMoveRem := by
          unfold noteAction
          have h1 : ya.lastMover = yd.lastMover := by rw [hst0]
          have h2 : ya.fAlive = yd.fAlive := by rw [hst0]
          have h3 : ya.fMoveRem = yd.fMoveRem := by rw [hst0]
          rw [h1, h2, h3]; cases yd.lastMover with | none => exact h3 | some prev => dsimp only; split_ifs <;> first | rfl | exact h3
        generalize (noteAction yd u).fMoveRem = mrd at hna_d hmr
        rw [hna_a, hlm, hmr, hna_d, hst0]
      have hupd_dmg_comm : ∀ (dm : E → ℕ) (e' : E) (v : ℕ), e' ≠ e →
          (if isTrap then Function.update (Function.update dm e' v) e ((Function.update dm e' v) e + 1) else Function.update dm e' v) =
          Function.update (if isTrap then Function.update dm e (dm e + 1) else dm) e' v := by
        intro dm e' v hne'; cases isTrap
        · rfl
        · simp only [↓reduceIte]; funext x
          by_cases h1 : x = e'
          · subst h1; simp [Function.update_of_ne hne']
          · by_cases h2 : x = e
            · subst h2; simp [Function.update_of_ne h1]
            · simp [Function.update_of_ne h1, Function.update_of_ne h2]
      have hupd_pos_comm : ∀ (ep : E → H) (e' : E) (v : H), e' ≠ e →
          Function.update (Function.update ep e' v) e h' = Function.update (Function.update ep e h') e' v := by
        intro ep e' v hne'; funext x
        by_cases h1 : x = e'
        · subst h1; simp [Function.update_of_ne hne']
        · by_cases h2 : x = e
          · subst h2; simp [Function.update_of_ne h1]
          · simp [Function.update_of_ne h1, Function.update_of_ne h2]
      have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, e' ≠ e →
          DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (applyKillCore I yd e') (applyKillCore I ya e') := by
        intro e' yd ya hne' ⟨hp0, hfe0, hpe0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyKillCore; dsimp only
        by_cases hU : e' ∈ yd.eUndying
        · simp only [hU, ↓reduceIte]
          exact ⟨hp0, hfe0, hpe0, by congr 1; exact (hupd_dmg_comm yd.eDmg e' 0 hne').symm⟩
        · simp only [hU, ↓reduceIte]
          exact ⟨hp0, by change Function.update yd.eFate e' .kill e = .keep; rw [Function.update_of_ne (Ne.symm hne')]; exact hfe0, hpe0, rfl⟩
      have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, e' ≠ e →
          DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
        intro e' yd ya hne' ⟨hp0, hfe0, hpe0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyKillEnemy; dsimp only
        cases hN : I.eNecro e'
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hSC : e' ∈ yd.eSoulCatcher
          · simp only [hSC, ↓reduceIte]
            cases hD : (yd.eDur e').impendingDoom
            · simp only [Bool.false_eq_true, ↓reduceIte]
              exact ⟨hp0, by change Function.update yd.eFate e' .unsummon e = .keep; rw [Function.update_of_ne (Ne.symm hne')]; exact hfe0, hpe0, rfl⟩
            · simp only [↓reduceIte]; exact hkc e' hne' ⟨hp0, hfe0, hpe0, rfl⟩
          · simp only [hSC, ↓reduceIte]; exact hkc e' hne' ⟨hp0, hfe0, hpe0, rfl⟩
        · simp only [↓reduceIte]
          exact ⟨hp0, by change Function.update yd.eFate e' .kill e = .keep; rw [Function.update_of_ne (Ne.symm hne')]; exact hfe0, hpe0, rfl⟩
      have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e →
          DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
        intro e' d yd ya hne' ⟨hp0, hfe0, hpe0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyDirectDmg; dsimp only
        have hd_ne : (if isTrap = true then Function.update yd.eDmg e (yd.eDmg e + 1) else yd.eDmg) e' = yd.eDmg e' := by
          cases isTrap; rfl; exact Function.update_of_ne hne' _ _
        rw [hd_ne]
        by_cases hL : I.eHp e' ≤ yd.eDmg e' + d
        · simp only [hL, ↓reduceIte]
          exact hke e' hne' ⟨hp0, hfe0, hpe0, by congr 1; exact (hupd_dmg_comm yd.eDmg e' (yd.eDmg e' + d) hne').symm⟩
        · simp only [hL, ↓reduceIte]
          exact ⟨hp0, hfe0, hpe0, by congr 1; exact (hupd_dmg_comm yd.eDmg e' (yd.eDmg e' + d) hne').symm⟩
      have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, e' ≠ e →
          DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
        intro e' p' yd ya hne' ⟨hp0, hfe0, hpe0, hst0⟩
        generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
        subst hst0; unfold applyUnsummonEnemy; dsimp only
        cases hP : (I.typeStats (I.eType e')).persistent
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases hN : I.eNecro e'
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hD : (yd.eDur e').impendingDoom
            · simp only [Bool.false_eq_true, ↓reduceIte]
              exact ⟨hp0, by change Function.update yd.eFate e' .unsummon e = .keep; rw [Function.update_of_ne (Ne.symm hne')]; exact hfe0, hpe0, rfl⟩
            · simp only [↓reduceIte]; exact hke e' hne' ⟨hp0, hfe0, hpe0, rfl⟩
          · simp only [↓reduceIte]
            have hd_ne : (if isTrap = true then Function.update yd.eDmg e (yd.eDmg e + 1) else yd.eDmg) e' = yd.eDmg e' := by
              cases isTrap; rfl; exact Function.update_of_ne hne' _ _
            rw [hd_ne]
            exact ⟨hp0, hfe0, hpe0, by congr 1; exact (hupd_dmg_comm yd.eDmg e' (yd.eDmg e' + 1) hne').symm⟩
        · simp only [↓reduceIte]; exact hdm e' (max 1 p') hne' ⟨hp0, hfe0, hpe0, rfl⟩
      have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
          e' ≠ e → DispSkipRel I sp e h_old h' isFB isTrap yd ya →
          DispSkipRel I sp e h_old h' isFB isTrap (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
        intro u e' d isSt yd ya hne' hr
        have hn := hna u hr; obtain ⟨hp0, hfe0, hpe0, hst0⟩ := hn
        generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
        have hbase : DispSkipRel I sp e h_old h' isFB isTrap
            { noteAction yd u with
              fAttacked := insert u (noteAction yd u).fAttacked
              fLastTarget := Function.update (noteAction yd u).fLastTarget u (some e')
              eCrit := if decide (0 < (noteAction yd u).eCrit e') then Function.update (noteAction yd u).eCrit e' ((noteAction yd u).eCrit e' - 1) else (noteAction yd u).eCrit }
            { noteAction ya u with
              fAttacked := insert u (noteAction ya u).fAttacked
              fLastTarget := Function.update (noteAction ya u).fLastTarget u (some e')
              eCrit := if decide (0 < (noteAction ya u).eCrit e') then Function.update (noteAction ya u).eCrit e' ((noteAction ya u).eCrit e' - 1) else (noteAction ya u).eCrit } := by
          refine ⟨?_, hfe0, hpe0, by rw [hst0]⟩
          unfold SkipSpellPay at hp0 ⊢; rw [hst0] at hp0 ⊢; exact hp0
        unfold applyCombatStrike; dsimp only
        rw [hst0] at hbase ⊢; dsimp only at hbase ⊢
        by_cases hA : e' ∈ (noteAction yd u).eAbsorb
        · simp only [hA, ↓reduceIte]; exact ⟨hbase.1, hfe0, hpe0, rfl⟩
        · simp only [hA, ↓reduceIte]; cases isSt
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ hne' hbase
          · simp only [↓reduceIte]; exact hun e' _ hne' hbase
      have hr0 : DispSkipRel I sp e h_old h' isFB isTrap xd xa := ⟨hpayR, hfe, hpe, hst⟩
      have hocc_sub : ∀ x, x ≠ h_old → ¬ isOccupied xa x → ¬ isOccupied xd x := by
        intro x hx hno hocc_d; apply hno
        rcases hocc_d with ⟨u, hu, hpos⟩ | ⟨e', hf, hpos⟩
        · exact Or.inl ⟨u, by rw [hst]; exact hu, by rw [hst]; exact hpos⟩
        · have hne' : e' ≠ e := fun hEq => by subst hEq; exact hx (hpos.symm.trans hpe)
          exact Or.inr ⟨e', by rw [hst]; exact hf, by rw [hst]; simp [Function.update_of_ne hne', hpos]⟩
      have heh_sub : enemyHexes xd ⊆ insert h_old (enemyHexes xa) := by
        intro x hx; rcases Finset.mem_image.mp hx with ⟨e', he', rfl⟩
        simp only [livingEnemies, Finset.mem_filter, Finset.mem_univ, true_and] at he'
        by_cases hEq : e' = e
        · subst hEq; simp [hpe]
        · apply Finset.mem_insert_of_mem
          refine Finset.mem_image.mpr ⟨e', ?_, ?_⟩
          · simp only [livingEnemies, Finset.mem_filter, Finset.mem_univ, true_and]; rw [hst]; exact he'
          · rw [hst]; exact Function.update_of_ne hEq _ _
      have hst_lk_sub : ∀ u, (e ∈ s.eSticky → I.adj (xa.fPos u) h_old = false) →
          ¬ friendlyStickyLocked I xa u → ¬ friendlyStickyLocked I xd u := by
        intro u hadj hnl ⟨hmin, e', hf, hse, ha'⟩
        by_cases hEq : e' = e
        · subst hEq
          have h1 := hadj (hst_e.mp hse)
          have hfp : xa.fPos u = xd.fPos u := by rw [hst]
          rw [hfp, ← hpe] at h1; rw [ha'] at h1; cases h1
        · apply hnl; refine ⟨by unfold fIsMinion at hmin ⊢; rw [hst]; exact hmin, e', by rw [hst]; exact hf,
            by rw [hst]; exact hse, by rw [hst]; simp [Function.update_of_ne hEq, ha']⟩
      have htaunt_sub : ∀ u e', e' ≠ e → (e ∈ s.eTaunt → I.adj (xa.fPos u) h_old = false) →
          tauntAllows I xa u e' → tauntAllows I xd u e' := by
        intro u e' hne' hadj ht hmin ⟨e'', hf, hte, ha''⟩
        by_cases hEq : e'' = e
        · subst hEq
          have h1 := hadj (hta_e.mp hte)
          have hfp : xa.fPos u = xd.fPos u := by rw [hst]
          rw [hfp, ← hpe] at h1; rw [ha''] at h1; cases h1
        · have hres := ht (by unfold fIsMinion at hmin ⊢; rw [hst]; exact hmin)
            ⟨e'', by rw [hst]; exact hf, by rw [hst]; exact hte, by rw [hst]; simp [Function.update_of_ne hEq, ha'']⟩
          exact ⟨by rw [hst] at hres; exact hres.1, by rw [hst] at hres; simpa [Function.update_of_ne hne'] using hres.2⟩
      have hfb_ne : ∀ e', e' ≠ e → (e' ∈ xa.eForceBack ↔ e' ∈ xd.eForceBack) := by
        intro e' hne'; rw [hst]; dsimp only; split_ifs; simp [hne']; rfl
      have hdmg_ne : ∀ e', e' ≠ e → xa.eDmg e' = xd.eDmg e' := by
        intro e' hne'; rw [hst]; dsimp only; split_ifs; exact Function.update_of_ne hne' _ _; rfl
      have hep_ne : ∀ e', e' ≠ e → xa.ePos e' = xd.ePos e' := fun e' hne' => by rw [hst]; exact Function.update_of_ne hne' _ _
      have hes_ne : ∀ e', e' ≠ e → eStats I xa e' = eStats I xd e' := fun e' hne' => by
        unfold eStats enemyStickyAdj; rw [hep_ne e' hne']; rw [hst]
      cases a with
      | discard sp' => exact False.elim (hnd sp' rfl)
      | castManaWell => exact False.elim (hnmw rfl)
      | castRepeat => exact False.elim (hnr rfl)
      | move w dst steps =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hn := hna w hr0
        refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                 by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                 hst_lk_sub w hok.2 hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1, ?_,
                 hocc_sub dst hdst_ne hen.2.2.2.2.2.2.2⟩,
                ⟨hn.1, by simp only [apply, noteAction_eFate]; exact hfe,
                 by simp only [apply, noteAction_ePos]; exact hpe, by simp only [apply]; rw [hn.2.2.2]⟩⟩
        have hwp := walkPath_mono_obstacles Finset.Subset.rfl heh_sub (fun _ _ hτ => hτ) hok.1
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have htr : xa.terrains = xd.terrains := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        rw [hfs, hfp, htr, hbl] at hwp; exact hwp
      | moveCycle M dest =>
        have htr : xa.terrains = xd.terrains := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        refine ⟨⟨hen.1, hen.2.1, fun w hw => ?_, by rw [hst] at hen; exact hen.2.2.2.1, hen.2.2.2.2⟩,
                ⟨hpayR, hfe, hpe, by simp only [apply]; rw [hst]⟩⟩
        have h0 := hen.2.2.1 w hw; have hok_w := hok w hw
        have hwp := walkPath_mono_obstacles Finset.Subset.rfl heh_sub (fun _ _ hτ => hτ) hok_w.1
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have hmr : xa.fMoveRem w = xd.fMoveRem w := by rw [hst]
        rw [hfs, hfp, htr, hbl, hmr] at hwp
        exact ⟨by rw [hst] at h0; exact h0.1, by rw [hst] at h0; exact h0.2.1, by rw [hst] at h0; exact h0.2.2.1,
               by rw [hst] at h0; exact h0.2.2.2.1, hst_lk_sub w hok_w.2 h0.2.2.2.2.1, hwp⟩
      | exile w => exact ⟨by simp only [enabled, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen, ⟨hpayR, hfe, hpe, by simp only [apply]; rw [hst]⟩⟩
      | attack u e' fa =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hen_d : enabled I xd (.attack u e' fa) := by
          simp only [enabled] at hen ⊢
          have hfs : fStats I xa u = fStats I xd u := by unfold fStats; rw [hst]
          rw [hfs, hep_ne e' hne', hfb_ne e' hne'] at hen
          exact ⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                 by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                 hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                 by rw [hst] at hen; exact hen.2.2.2.2.2.2.1, htaunt_sub u e' hne' hok hen.2.2.2.2.2.2.2⟩
        refine ⟨hen_d, ?_⟩
        have hfs : fStats I xa u = fStats I xd u := by unfold fStats; rw [hst]
        simp only [apply, hfs]; split_ifs
        · exact hcs u e' 1 true hne' (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, hfe, hpe, by rw [hst]⟩
        · exact hcs u e' fa false hne' (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, hfe, hpe, by rw [hst]⟩
        · exact hcs u e' (fStats I xd u).attack false hne' hr0
      | spawnUnit slot t dst anc =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hn := hna anc hr0; have hst1 := hn.2.2.2
        refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                 hocc_sub dst hdst_ne hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                 by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                 by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
                ⟨hn.1, by simp only [apply, noteAction_eFate]; exact hfe,
                 by simp only [apply, noteAction_ePos]; exact hpe, ?_⟩⟩
        simp only [apply]
        have hfs_na : fStats I (noteAction xa anc) anc = fStats I (noteAction xd anc) anc := by unfold fStats; rw [hst1]
        have hfp_na : (noteAction xa anc).fPos anc = (noteAction xd anc).fPos anc := by rw [hst1]
        have hlg_na : (noteAction xa anc).fLesserGrant = (noteAction xd anc).fLesserGrant := by rw [hst1]
        rw [hfs_na, hfp_na, hlg_na, hst1]
      | castRaiseZombie anc slot dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hn := hna anc (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
        have hst1 := hn.2.2.2
        refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                 by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.1,
                 by rw [hst] at hen; exact hen.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.1,
                 hocc_sub dst hdst_ne hen.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.1,
                 skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
                ⟨hn.1, by simp only [apply, noteAction_eFate]; rw [chargeSpell_eq_struct]; exact hfe,
                 by simp only [apply, noteAction_ePos]; rw [chargeSpell_eq_struct]; exact hpe, ?_⟩⟩
        simp only [apply]
        have hfp_na : (noteAction (chargeSpell xa .raise_zombie 0) anc).fPos anc =
                      (noteAction (chargeSpell xd .raise_zombie 0) anc).fPos anc := by rw [hst1]
        rw [hfp_na, hst1]
      | castTerrain τ anc dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hn := hna anc (hch τ.spellId 0 hr0 hen.2.2.2.2)
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1,
                ⟨hocc_sub dst hdst_ne hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
                skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hn.1, by simp only [apply, noteAction_eFate]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply, noteAction_ePos]; rw [chargeSpell_eq_struct]; exact hpe,
                by simp only [apply]; rw [hn.2.2.2]⟩⟩
      | castTerraformFriendly τ anc dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hn := hna anc (hch .terraform 0 hr0 hen.2.2.2.2)
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1,
                ⟨hocc_sub dst hdst_ne hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
                skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hn.1, by simp only [apply, noteAction_eFate]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply, noteAction_ePos]; rw [chargeSpell_eq_struct]; exact hpe,
                by simp only [apply]; rw [hn.2.2.2]⟩⟩
      | castTerraformEnemy τ e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hep_ne e' hne' ▸ hen.2.1,
                ⟨hocc_sub dst hdst_ne hen.2.2.1.1, hen.2.2.1.2.1, hen.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.1.2.2.2⟩,
                skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castBlockade anc dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1,
                ⟨hocc_sub dst hdst_ne hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1.2.2.2⟩,
                by rw [hst] at hen; exact hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castCleave u e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.1, (hfb_ne e' hne').mpr.mt hen.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
                htaunt_sub u e' hne' hok hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 false hne' (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castSunder u e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.1, (hfb_ne e' hne').mpr.mt hen.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
                htaunt_sub u e' hne' hok hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 2 false hne' (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castIntoTheVoid u e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.1, (hfb_ne e' hne').mpr.mt hen.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
                htaunt_sub u e' hne' hok hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 true hne' (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castUnholyMight u e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
                hen.2.2.2.2.2.2.1, (hfb_ne e' hne').mpr.mt hen.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
               hcs u e' 1 true hne' (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
      | castFester e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               hdm e' 1 hne' (hch .fester _ hr0 hen.2.2.2)⟩
      | castDismember e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               hdm e' 3 hne' (hch .dismember _ hr0 hen.2.2.2)⟩
      | castUnsummon e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               hun e' 1 hne' (hch .unsummon _ hr0 hen.2.2.2)⟩
      | castWildCardDmg e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               hdm e' 1 hne' (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castWildCardUnsummon e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               hun e' 1 hne' (hch .wild_card _ hr0 hen.2.2.2)⟩
      | castStumble e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, hep_ne e' hne' ▸ hen.2.2.2.1,
                hocc_sub dst hdst_ne hen.2.2.2.2.1, by simp only [enabled] at hen; rw [hes_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact hpe,
                by simp only [apply]; rw [hc.2.2.2]; dsimp only; congr 1; exact (hupd_pos_comm _ e' dst hne').symm⟩⟩
      | castDoubleStumble e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, hep_ne e' hne' ▸ hen.2.2.2.1,
                hocc_sub dst hdst_ne hen.2.2.2.2.1, by simp only [enabled] at hen; rw [hes_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact hpe,
                by simp only [apply]; rw [hc.2.2.2]; dsimp only; congr 1; exact (hupd_pos_comm _ e' dst hne').symm⟩⟩
      | castForceBack e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
        refine ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, hep_ne e' hne' ▸ hen.2.2.2.1,
                 hocc_sub dst hdst_ne hen.2.2.2.2.1, by simp only [enabled] at hen; rw [hes_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                 skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
                ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                 by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact hpe, ?_⟩⟩
        simp only [apply]; rw [hc.2.2.2]; dsimp only; congr 1
        · exact (hupd_pos_comm _ e' dst hne').symm
        · cases isFB; rfl; simp only [↓reduceIte]; exact Finset.insert_comm e' e _
      | castWildCardMove e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1, hep_ne e' hne' ▸ hen.2.2.2.1,
                hocc_sub dst hdst_ne hen.2.2.2.2.1, by simp only [enabled] at hen; rw [hes_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact hpe,
                by simp only [apply]; rw [hc.2.2.2]; dsimp only; congr 1; exact (hupd_pos_comm _ e' dst hne').symm⟩⟩
      | castTrap e' dst =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .trap _ hr0 hen.2.2.2.2
        have hed : (chargeSpell xa .trap (I.typeStats (I.eType e')).ward).eDmg e' =
                   (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg e' := by
          rw [chargeSpell_eq_struct, chargeSpell_eq_struct]; exact hdmg_ne e' hne'
        refine ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1,
                 fun hlt => let h0 := hen.2.2.2.1 (by rw [hdmg_ne e' hne']; exact hlt);
                   ⟨hep_ne e' hne' ▸ h0.1, hocc_sub dst hdst_ne h0.2.1,
                    by rw [hes_ne e' hne'] at h0; rw [hst] at h0; exact h0.2.2⟩,
                 skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
        simp only [apply, hed]; split_ifs
        · have hd := hdm e' 1 hne' hc
          exact ⟨hd.1, hd.2.1, by simp [Function.update_of_ne (Ne.symm hne'), hd.2.2.1],
                 by rw [hd.2.2.2]; dsimp only; congr 1; exact (hupd_pos_comm _ e' dst hne').symm⟩
        · exact hdm e' 1 hne' hc
      | castReposition w dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, hocc_sub dst hdst_ne hen.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castRetreat w dst =>
        have hdst_ne : dst ≠ h_old := fun hEq => by subst hEq; simp [actTargetsHex] at hnoO
        have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
                hocc_sub dst hdst_ne hen.2.2.2.2.1, by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castPortal w₁ w₂ =>
        have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, hen.2.2.1,
                by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1,
                by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.1,
                by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castImpendingDoom e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hc := hch .impending_doom _ hr0 hen.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hdmg_ne e' hne' ▸ hen.2.2.1,
                by simp only [enabled] at hen; unfold eBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castWingClip e' =>
        have hne' : e' ≠ e := fun hEq => by subst hEq; simp [actTouchesEnemy] at hne
        have hc := hch .wing_clip _ hr0 hen.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hep_ne e' hne' ▸ hen.2.2.1,
                by simp only [enabled] at hen; rw [hep_ne e' hne'] at hen; rw [hst] at hen; exact hen.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castCriticalHit e' =>
        have hc := hch .critical_hit _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castNormalize τ =>
        have hc := hch .normalize 0 hr0 hen
        exact ⟨skipSpellPay_canPay hpayR hen,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castSpawnGrant w =>
        have hc := hch .spawn 0 hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castLesserSpawn w =>
        have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by rw [hst] at hen; exact hen.2.2.1, by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1,
                skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castFarspawn w =>
        have hc := hch .farspawn 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castShield w =>
        have hc := hch .shield 0 hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castProtection w =>
        have hc := hch .protection 0 hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castPersistent w =>
        have hc := hch .persistent 0 hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castWeaken e' =>
        have hc := hch .weaken _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castNerf e' =>
        have hc := hch .nerf _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castRayOfEnfeeblement e' =>
        have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castFreezeRay e' =>
        have hc := hch .freeze_ray _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castLumbering e' =>
        have hc := hch .lumbering _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castShackle e' =>
        have hc := hch .shackle _ hr0 hen.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castDrain =>
        have hc := hch .drain 0 hr0 hen
        exact ⟨skipSpellPay_canPay hpayR hen,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castTaunt w =>
        have hc := hch .taunt 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castSticky w =>
        have hc := hch .sticky 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castAbsorb w =>
        have hc := hch .absorb 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castUndying w =>
        have hc := hch .undying 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
      | castSoulCatcher w =>
        have hc := hch .soul_catcher 0 hr0 hen.2.2.2
        exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
                by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
               ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact hfe,
                by simp only [apply]; rw [chargeSpell_eq_struct]; exact hpe, by simp only [apply]; rw [hc.2.2.2]⟩⟩
    have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
        DispSkipRel I sp e h_old h' isFB isTrap sd sa →
        (e ∈ sd.eSticky ↔ e ∈ s.eSticky) → (e ∈ sd.eTaunt ↔ e ∈ s.eTaunt) →
        CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
        (∀ a ∈ ls, actTouchesEnemy a e = false) → (∀ a ∈ ls, actTargetsHex a h_old = false) →
        (∀ l₁ l₂ a s_a, ls = l₁ ++ [a] ++ l₂ → FullExec I sa l₁ s_a →
          DispStepOk I h_old (e ∈ s.eSticky) (e ∈ s.eTaunt) s_a a) →
        FullExec I sa ls sm →
        ∃ sd_end, FullExec I sd ls sd_end ∧ DispSkipRel I sp e h_old h' isFB isTrap sd_end sm := by
      intro sd sa sm ls hR hste htae hcl hnr hne hnoO hoks hex
      induction hex generalizing sd with
      | nil _ => exact ⟨sd, .nil sd, hR⟩
      | @cons xa _ a tl hen _ ih =>
        have hok0 := hoks [] tl a xa (by simp) (.nil xa)
        have ⟨hen_d, hR'⟩ := hstep hR hste htae (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
          (hnr a List.mem_cons_self) (hne a List.mem_cons_self) (hnoO a List.mem_cons_self) hok0 hen
        have he1 := fullExec_unmentioned_enemy_eq I e (fun z hz => by simp at hz; subst z; exact hne a List.mem_cons_self) (.cons hen_d (.nil _))
        obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR' (he1.2.2.2.2.1.trans hste) (he1.2.2.2.2.2.trans htae)
          (fun z hz => hcl z (List.mem_cons_of_mem _ hz)) (fun z hz => hnr z (List.mem_cons_of_mem _ hz))
          (fun z hz => hne z (List.mem_cons_of_mem _ hz)) (fun z hz => hnoO z (List.mem_cons_of_mem _ hz))
          (fun l₁ l₂ b s_b hEq hex_l1 => hoks (a :: l₁) l₂ b s_b (by simpa [List.cons_append] using hEq) (.cons hen hex_l1))
        exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
    have hinit : DispSkipRel I sp e h_old h' isFB isTrap s (apply I s p) :=
      ⟨by rw [happ_eq s htrap_lt]; exact skipSpellPay_init s sp (I.typeStats (I.eType e)).ward hrep0 hen0.2.2.2.2.2.1,
       hen0.1, rfl, by rw [happ_eq s htrap_lt, chargeSpell_eq_struct]⟩
    have hrep_a : (apply I s p).repeatActive = false := by
      rw [happ_eq s htrap_lt]; unfold chargeSpell; split_ifs <;> simp [hrep0]
    have hrep_mid : s_mid.repeatActive = false :=
      fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
    have hphi0 : 0 ≤ (apply I s p).mana + ((apply I s p).hand.card : ℤ) := by
      rw [happ_eq s htrap_lt]; exact canPaySpell_chargeSpell_phi_nonneg hen0.2.2.2.2.2
    have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
    obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit Iff.rfl Iff.rfl hclean hnoRep hnoE hnoOld hstepOk hex_L
    have he_eq := fullExec_unmentioned_enemy_eq I e hnoE hex_d
    have hhex_end := fullExec_untargeted_hex_preserved I h' hen0.2.2.2.1 hnoNew hex_d
    have hnost_end : ∀ u, (sd_end.fDur u).sticky = false :=
      fullExec_preserves_no_sticky I hnost (fun a ha => (hclean a ha).2.2) hex_d
    have hes_end : eStats I sd_end e = eStats I s e := by
      unfold eStats enemyStickyAdj; rw [he_eq.2.2.2.1]
      congr 1; apply decide_eq_decide.mpr; constructor
      · rintro ⟨u, _, hs, _⟩; rw [hnost_end u] at hs; cases hs
      · rintro ⟨u, _, hs, _⟩; rw [hnost u] at hs; cases hs
    have hce_end : canEnterHex (eStats I sd_end e) I.water sd_end.terrains sd_end.blockades h' := by
      rw [hes_end]; exact canEnterHex_of_terrains_sub hhex_end.2.1 hhex_end.2.2 hen0.2.2.2.2.1
    obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
    have hen_end : enabled I sd_end p :=
      hen_mk sd_end (he_eq.1.trans hen0.1) he_eq.2.1 he_eq.2.2.1 hhex_end.1 hce_end hpay
    have heq : apply I sd_end p = s_mid := by
      rw [happ_eq sd_end (fun ht => by rw [he_eq.2.2.1]; exact htrap_lt ht), chargeSpell_eq_struct]; dsimp only
      rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2.2.2]
    rw [← heq]
    exact fullExec_append hex_d (.cons hen_end (.nil _))
  rcases hp with rfl | rfl | rfl | rfl | ⟨rfl, hlt⟩
  · exact hgen .stumble false false (Or.inl rfl) (by intro h; cases h)
      ⟨hen_p.1, hen_p.2.1, hen_p.2.2.1, hen_p.2.2.2.2.1, hen_p.2.2.2.2.2.1, hen_p.2.2.2.2.2.2⟩
      (fun x hf hp hd hno hce hpay => ⟨hf, hen_p.2.1, hd.symm ▸ hen_p.2.2.1, hp.symm ▸ hen_p.2.2.2.1, hno, hce, hpay⟩)
      (fun _ _ => rfl)
  · exact hgen .double_stumble false false (Or.inr (Or.inl rfl)) (by intro h; cases h)
      ⟨hen_p.1, hen_p.2.1, hen_p.2.2.1, hen_p.2.2.2.2.1, hen_p.2.2.2.2.2.1, hen_p.2.2.2.2.2.2⟩
      (fun x hf hp hd hno hce hpay => ⟨hf, hen_p.2.1, hd.symm ▸ hen_p.2.2.1, hp.symm ▸ hen_p.2.2.2.1, hno, hce, hpay⟩)
      (fun _ _ => rfl)
  · exact hgen .force_back true false (Or.inr (Or.inr (Or.inl rfl))) (by intro h; cases h)
      ⟨hen_p.1, hen_p.2.1, hen_p.2.2.1, hen_p.2.2.2.2.1, hen_p.2.2.2.2.2.1, hen_p.2.2.2.2.2.2⟩
      (fun x hf hp hd hno hce hpay => ⟨hf, hen_p.2.1, hd.symm ▸ hen_p.2.2.1, hp.symm ▸ hen_p.2.2.2.1, hno, hce, hpay⟩)
      (fun _ _ => rfl)
  · exact hgen .wild_card false false (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) (by intro h; cases h)
      ⟨hen_p.1, hen_p.2.1, hen_p.2.2.1, hen_p.2.2.2.2.1, hen_p.2.2.2.2.2.1, hen_p.2.2.2.2.2.2⟩
      (fun x hf hp hd hno hce hpay => ⟨hf, hen_p.2.1, hd.symm ▸ hen_p.2.2.1, hp.symm ▸ hen_p.2.2.2.1, hno, hce, hpay⟩)
      (fun _ _ => rfl)
  · have htr := hen_p.2.2.2.1 hlt
    exact hgen .trap false true (Or.inr (Or.inr (Or.inr (Or.inr rfl)))) (fun _ => hlt)
      ⟨hen_p.1, hen_p.2.1, hen_p.2.2.1, htr.2.1, htr.2.2, hen_p.2.2.2.2⟩
      (fun x hf hp hd hno hce hpay => ⟨hf, hen_p.2.1, hd.symm ▸ hen_p.2.2.1, fun _ => ⟨hp.symm ▸ htr.1, hno, hce⟩, hpay⟩)
      (fun x hlt_x => by
        have hd_ch : (chargeSpell x .trap (I.typeStats (I.eType e)).ward).eDmg e = x.eDmg e := by rw [chargeSpell_eq_struct]
        have hlt' : (chargeSpell x .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := hd_ch.symm ▸ hlt_x rfl
        have hnot_ge : ¬ (I.eHp e ≤ (chargeSpell x .trap (I.typeStats (I.eType e)).ward).eDmg e + 1) := by omega
        simp only [apply, hlt', ↓reduceIte, applyDirectDmg, hnot_ge, Bool.false_eq_true])

-- =========================================================================
-- FAMILY 4B: `.castNormalize τ` → COMMUTE PAST `suf` TO STAGE 3 (`t_cspell`)
-- =========================================================================

/-- Step-level non-interference predicate for commuting `.castNormalize τ` when `s.terrains τ = some h_τ`
past an action `a` at intermediate state `s_a` in `suf`. -/
def NormStepOk {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (τ : Terrain4) (h_τ : H)
    (s_a : FullTurnSt U E S H T) (a : FullAct U E S H T) : Prop :=
  match a with
  | .move w dst steps =>
      WalkPath I.adj (fStats I s_a w) I.water (Function.update s_a.terrains τ (some h_τ)) s_a.blockades (enemyHexes s_a) steps (s_a.fPos w) dst
  | .moveCycle M dest =>
      ∀ w ∈ M, WalkPath I.adj (fStats I s_a w) I.water (Function.update s_a.terrains τ (some h_τ)) s_a.blockades (enemyHexes s_a) (s_a.fMoveRem w) (s_a.fPos w) (dest w)
  | .castPortal w₁ w₂ => s_a.fPos w₁ ≠ h_τ ∧ s_a.fPos w₂ ≠ h_τ
  | .castWingClip e => s_a.ePos e ≠ h_τ
  | _ => True

def NormSkipRel {U E S H T : Type}
    (τ : Terrain4) (optH : Option H) (sd sa : FullTurnSt U E S H T) : Prop :=
  SkipSpellPay .normalize 0 sd sa ∧
  sd.terrains τ = optH ∧
  sa = { sd with hand := sa.hand, mana := sa.mana, repeatActive := sa.repeatActive,
                 terrains := Function.update sd.terrains τ none }

/-- **Family 4B (`commute_normalize_past_block`)**: Commute `.castNormalize τ` past a clean,
repeat-free block `L` that never touches terrain `τ`, and (when `s.terrains τ = some h_τ`) never
targets `h_τ` and satisfies `NormStepOk` at every step of `L` — producing the **EXACT** same final state! -/
theorem commute_normalize_past_block {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (τ : Terrain4)
    {s s_mid : FullTurnSt U E S H T} {L : List (FullAct U E S H T)}
    (hen_p : enabled I s (.castNormalize τ))
    (hex_L : FullExec I (apply I s (.castNormalize τ)) L s_mid)
    (hclean : CoreBlockClean L)
    (hrep0 : s.repeatActive = false)
    (hnoRep : ∀ a ∈ L, a ≠ .castRepeat)
    (hnoT : ∀ a ∈ L, actTouchesTerrain a τ = false)
    (hopt : ∀ h_τ, s.terrains τ = some h_τ →
      (∀ a ∈ L, actTargetsHex a h_τ = false) ∧
      (∀ (l₁ l₂ : List (FullAct U E S H T)) (a : FullAct U E S H T) (s_a : FullTurnSt U E S H T),
        L = l₁ ++ [a] ++ l₂ → FullExec I (apply I s (.castNormalize τ)) l₁ s_a →
        NormStepOk I τ h_τ s_a a)) :
    FullExec I s (L ++ [.castNormalize τ]) s_mid := by
  let optH := s.terrains τ
  have hstep : ∀ {xd xa : FullTurnSt U E S H T} {a : FullAct U E S H T},
      NormSkipRel τ optH xd xa → (∀ sp', a ≠ .discard sp') → a ≠ .castManaWell →
      a ≠ .castRepeat → actTouchesTerrain a τ = false →
      (∀ h_τ, optH = some h_τ → actTargetsHex a h_τ = false ∧ NormStepOk I τ h_τ xa a) →
      enabled I xa a →
      enabled I xd a ∧ NormSkipRel τ optH (apply I xd a) (apply I xa a) := by
    intro xd xa a ⟨hpayR, ht_eq, hst⟩ hnd hnmw hnr hnt hok hen
    have hch : ∀ sp' wc' {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya → canPaySpell ya sp' wc' →
        NormSkipRel τ optH (chargeSpell yd sp' wc') (chargeSpell ya sp' wc') := by
      intro sp' wc' yd ya ⟨hp0, ht0, hst0⟩ hcp
      have hcd := chargeSpell_eq_struct yd sp' wc'; have hca := chargeSpell_eq_struct ya sp' wc'
      refine ⟨skipSpellPay_chargeSpell (wc' := wc') hp0 hcp.1, by rw [hcd]; exact ht0, ?_⟩
      generalize (chargeSpell yd sp' wc').hand = hd, (chargeSpell yd sp' wc').mana = md, (chargeSpell yd sp' wc').repeatActive = rd at hcd
      generalize (chargeSpell ya sp' wc').hand = ha, (chargeSpell ya sp' wc').mana = ma, (chargeSpell ya sp' wc').repeatActive = ra at hca
      rw [hca, hcd, hst0]
    have hna : ∀ (u : FUnit U S) {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (noteAction yd u) (noteAction ya u) := by
      intro u yd ya ⟨hp0, ht0, hst0⟩
      have hna_d := noteAction_eq_struct yd u; have hna_a := noteAction_eq_struct ya u
      refine ⟨by unfold SkipSpellPay at hp0 ⊢; simp only [noteAction_infMana, noteAction_repeatActive, noteAction_hand, noteAction_mana]; exact hp0,
              by rw [noteAction_terrains]; exact ht0, ?_⟩
      have hlm : (noteAction ya u).lastMover = (noteAction yd u).lastMover := by rw [noteAction_lastMover_eq, noteAction_lastMover_eq, hst0]
      have hmr : (noteAction ya u).fMoveRem = (noteAction yd u).fMoveRem := by
        unfold noteAction
        have h1 : ya.lastMover = yd.lastMover := by rw [hst0]
        have h2 : ya.fAlive = yd.fAlive := by rw [hst0]
        have h3 : ya.fMoveRem = yd.fMoveRem := by rw [hst0]
        rw [h1, h2, h3]; cases yd.lastMover with | none => exact h3 | some prev => dsimp only; split_ifs <;> first | rfl | exact h3
      generalize (noteAction yd u).fMoveRem = mrd at hna_d hmr
      rw [hna_a, hlm, hmr, hna_d, hst0]
    have hkc : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (applyKillCore I yd e') (applyKillCore I ya e') := by
      intro e' yd ya ⟨hp0, ht0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillCore; split_ifs <;> exact ⟨hp0, ht0, rfl⟩
    have hke : ∀ (e' : E) {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (applyKillEnemy I yd e') (applyKillEnemy I ya e') := by
      intro e' yd ya ⟨hp0, ht0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyKillEnemy; dsimp only; split_ifs
      · exact ⟨hp0, ht0, rfl⟩
      · exact hkc e' ⟨hp0, ht0, rfl⟩
      · exact ⟨hp0, ht0, rfl⟩
      · exact hkc e' ⟨hp0, ht0, rfl⟩
    have hdm : ∀ (e' : E) (d : ℕ) {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (applyDirectDmg I yd e' d) (applyDirectDmg I ya e' d) := by
      intro e' d yd ya ⟨hp0, ht0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyDirectDmg; dsimp only; split_ifs
      · exact hke e' ⟨hp0, ht0, rfl⟩
      · exact ⟨hp0, ht0, rfl⟩
    have hun : ∀ (e' : E) (p' : ℕ) {yd ya : FullTurnSt U E S H T}, NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (applyUnsummonEnemy I yd e' p') (applyUnsummonEnemy I ya e' p') := by
      intro e' p' yd ya ⟨hp0, ht0, hst0⟩
      generalize ya.hand = ha, ya.mana = ma, ya.repeatActive = ra at hp0 hst0
      subst hst0; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm e' _ ⟨hp0, ht0, rfl⟩
      · exact ⟨hp0, ht0, rfl⟩
      · exact hke e' ⟨hp0, ht0, rfl⟩
      · exact ⟨hp0, ht0, rfl⟩
    have hcs : ∀ (u : FUnit U S) (e' : E) (d : ℕ) (isSt : Bool) {yd ya : FullTurnSt U E S H T},
        NormSkipRel τ optH yd ya →
        NormSkipRel τ optH (applyCombatStrike I yd u e' d isSt) (applyCombatStrike I ya u e' d isSt) := by
      intro u e' d isSt yd ya hr
      have hn := hna u hr; obtain ⟨hp0, ht0, hst0⟩ := hn
      generalize (noteAction ya u).hand = ha, (noteAction ya u).mana = ma, (noteAction ya u).repeatActive = ra at hp0 hst0
      have hbase : NormSkipRel τ optH
          { noteAction yd u with
            fAttacked := insert u (noteAction yd u).fAttacked
            fLastTarget := Function.update (noteAction yd u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction yd u).eCrit e') then Function.update (noteAction yd u).eCrit e' ((noteAction yd u).eCrit e' - 1) else (noteAction yd u).eCrit }
          { noteAction ya u with
            fAttacked := insert u (noteAction ya u).fAttacked
            fLastTarget := Function.update (noteAction ya u).fLastTarget u (some e')
            eCrit := if decide (0 < (noteAction ya u).eCrit e') then Function.update (noteAction ya u).eCrit e' ((noteAction ya u).eCrit e' - 1) else (noteAction ya u).eCrit } := by
        refine ⟨?_, ht0, by rw [hst0]⟩
        unfold SkipSpellPay at hp0 ⊢; rw [hst0] at hp0 ⊢; exact hp0
      unfold applyCombatStrike; dsimp only
      rw [hst0] at hbase ⊢; dsimp only at hbase ⊢
      by_cases hA : e' ∈ (noteAction yd u).eAbsorb
      · simp only [hA, ↓reduceIte]; exact ⟨hbase.1, ht0, rfl⟩
      · simp only [hA, ↓reduceIte]; cases isSt
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdm e' _ hbase
        · simp only [↓reduceIte]; exact hun e' _ hbase
    have hupd_t_comm : ∀ (tm : Terrain4 → Option H) (τ' : Terrain4) (v : Option H), τ' ≠ τ →
        Function.update (Function.update tm τ' v) τ none = Function.update (Function.update tm τ none) τ' v := by
      intro tm τ' v hne'; funext x
      by_cases h1 : x = τ'
      · subst h1; simp [Function.update_of_ne hne']
      · by_cases h2 : x = τ
        · subst h2; simp [Function.update_of_ne h1]
        · simp [Function.update_of_ne h1, Function.update_of_ne h2]
    have hterr_sub : ∀ x, (∀ h_τ, optH = some h_τ → x ≠ h_τ) →
        ∀ τ', xd.terrains τ' = some x → xa.terrains τ' = some x := by
      intro x hx τ' hτ'
      by_cases hEq : τ' = τ
      · subst hEq; rw [ht_eq] at hτ'; exact absurd rfl (hx x hτ')
      · rw [hst]; simp [Function.update_of_ne hEq, hτ']
    have hce_hex : ∀ st x, (∀ h_τ, optH = some h_τ → x ≠ h_τ) →
        canEnterHex st I.water xa.terrains xa.blockades x →
        canEnterHex st I.water xd.terrains xd.blockades x := fun st x hx hc =>
      ⟨by rw [hst] at hc; exact hc.1, hc.2.1, fun τ' hτ' => hc.2.2 τ' (hterr_sub x hx τ' hτ')⟩
    have hnt_hex : ∀ x, (∀ h_τ, optH = some h_τ → x ≠ h_τ) →
        ¬ hasTerrain xa.terrains x → ¬ hasTerrain xd.terrains x := fun x hx hnt' ⟨τ', hτ'⟩ =>
      hnt' ⟨τ', hterr_sub x hx τ' hτ'⟩
    have hterr_restore : ∀ h_τ, optH = some h_τ → Function.update xa.terrains τ (some h_τ) = xd.terrains := by
      intro h_τ hEq; funext τ'; rw [hst]; dsimp only
      by_cases h1 : τ' = τ
      · subst h1; simp [Function.update_self, ht_eq, hEq]
      · simp [Function.update_of_ne h1]
    have hterr_none : optH = none → xa.terrains = xd.terrains := by
      intro hEq; funext τ'; rw [hst]; dsimp only
      by_cases h1 : τ' = τ
      · subst h1; simp [Function.update_self, ht_eq, hEq]
      · simp [Function.update_of_ne h1]
    have hr0 : NormSkipRel τ optH xd xa := ⟨hpayR, ht_eq, hst⟩
    cases a with
    | discard sp' => exact False.elim (hnd sp' rfl)
    | castManaWell => exact False.elim (hnmw rfl)
    | castRepeat => exact False.elim (hnr rfl)
    | move w dst steps =>
      have hn := hna w hr0
      refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
               by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
               by simp only [enabled] at hen; unfold friendlyStickyLocked fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
               by rw [hst] at hen; exact hen.2.2.2.2.2.1, ?_, by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2⟩,
              ⟨hn.1, by simp only [apply, noteAction_terrains]; exact ht_eq, by simp only [apply]; rw [hn.2.2]⟩⟩
      cases hopt_eq : optH with
      | none =>
        have hwp := hen.2.2.2.2.2.2.1; rw [hterr_none hopt_eq] at hwp
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
        rw [hfs, hfp, hbl, heh] at hwp; exact hwp
      | some h_τ =>
        have hwp := (hok h_τ hopt_eq).2; simp only [NormStepOk] at hwp
        rw [hterr_restore h_τ hopt_eq] at hwp
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
        rw [hfs, hfp, hbl, heh] at hwp; exact hwp
    | moveCycle M dest =>
      refine ⟨⟨hen.1, hen.2.1, fun w hw => ?_, by rw [hst] at hen; exact hen.2.2.2.1, hen.2.2.2.2⟩,
              ⟨hpayR, ht_eq, by simp only [apply]; rw [hst]⟩⟩
      have h0 := hen.2.2.1 w hw
      refine ⟨by rw [hst] at h0; exact h0.1, by rw [hst] at h0; exact h0.2.1, by rw [hst] at h0; exact h0.2.2.1,
              by rw [hst] at h0; exact h0.2.2.2.1,
              by unfold friendlyStickyLocked fIsMinion at h0 ⊢; rw [hst] at h0; exact h0.2.2.2.2.1, ?_⟩
      cases hopt_eq : optH with
      | none =>
        have hwp := h0.2.2.2.2.2; rw [hterr_none hopt_eq] at hwp
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
        have hmr : xa.fMoveRem w = xd.fMoveRem w := by rw [hst]
        rw [hfs, hfp, hbl, heh, hmr] at hwp; exact hwp
      | some h_τ =>
        have hwp := (hok h_τ hopt_eq).2 w hw; rw [hterr_restore h_τ hopt_eq] at hwp
        have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
        have hfp : xa.fPos w = xd.fPos w := by rw [hst]
        have hbl : xa.blockades = xd.blockades := by rw [hst]
        have heh : enemyHexes xa = enemyHexes xd := by unfold enemyHexes livingEnemies; rw [hst]
        have hmr : xa.fMoveRem w = xd.fMoveRem w := by rw [hst]
        rw [hfs, hfp, hbl, heh, hmr] at hwp; exact hwp
    | exile w => exact ⟨by simp only [enabled, fIsMinion] at hen ⊢; rw [hst] at hen; exact hen, ⟨hpayR, ht_eq, by simp only [apply]; rw [hst]⟩⟩
    | attack u e' fa =>
      have hfs : fStats I xa u = fStats I xd u := by unfold fStats; rw [hst]
      refine ⟨by simp only [enabled, tauntAllows, fIsMinion] at hen ⊢; rw [hfs] at hen; rw [hst] at hen; exact hen, ?_⟩
      simp only [apply, hfs]; split_ifs
      · exact hcs u e' 1 true (yd := { xd with fStarRem := Function.update xd.fStarRem u (xd.fStarRem u - 1) }) ⟨hpayR, ht_eq, by rw [hst]⟩
      · exact hcs u e' fa false (yd := { xd with fFlurryRem := Function.update xd.fFlurryRem u (xd.fFlurryRem u - fa) }) ⟨hpayR, ht_eq, by rw [hst]⟩
      · exact hcs u e' (fStats I xd u).attack false hr0
    | spawnUnit slot t dst anc =>
      have hn := hna anc hr0; have hst1 := hn.2.2
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
               by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.1,
               hce_hex _ dst hdst_ne hen.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.1,
               by rw [hst] at hen; exact hen.2.2.2.2.2.1, by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2⟩,
              ⟨hn.1, by simp only [apply, noteAction_terrains]; exact ht_eq, ?_⟩⟩
      simp only [apply]
      have hfs_na : fStats I (noteAction xa anc) anc = fStats I (noteAction xd anc) anc := by unfold fStats; rw [hst1]
      have hfp_na : (noteAction xa anc).fPos anc = (noteAction xd anc).fPos anc := by rw [hst1]
      have hlg_na : (noteAction xa anc).fLesserGrant = (noteAction xd anc).fLesserGrant := by rw [hst1]
      rw [hfs_na, hfp_na, hlg_na, hst1]
    | castRaiseZombie anc slot dst =>
      have hn := hna anc (hch .raise_zombie 0 hr0 hen.2.2.2.2.2.2.2)
      have hst1 := hn.2.2
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      refine ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
               by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.1,
               by rw [hst] at hen; exact hen.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.1,
               by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.1,
               hce_hex _ dst hdst_ne hen.2.2.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
              ⟨hn.1, by simp only [apply, noteAction_terrains]; rw [chargeSpell_eq_struct]; exact ht_eq, ?_⟩⟩
      simp only [apply]
      have hfp_na : (noteAction (chargeSpell xa .raise_zombie 0) anc).fPos anc =
                    (noteAction (chargeSpell xd .raise_zombie 0) anc).fPos anc := by rw [hst1]
      rw [hfp_na, hst1]
    | castNormalize τ' =>
      have hne' : τ' ≠ τ := fun hEq => by subst hEq; simp [actTouchesTerrain] at hnt
      have hc := hch .normalize 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen,
             ⟨hc.1, by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact ht_eq,
              by simp only [apply]; rw [hc.2.2]; dsimp only; congr 1; exact (hupd_t_comm _ τ' none hne').symm⟩⟩
    | castTerrain τ' anc dst =>
      have hne' : τ' ≠ τ := fun hEq => by subst hEq; simp [actTouchesTerrain] at hnt
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hn := hna anc (hch τ'.spellId 0 hr0 hen.2.2.2.2)
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              ⟨by simp only [enabled, isEmptyPlain] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1,
               hnt_hex dst hdst_ne hen.2.2.2.1.2.2.2⟩, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply, Function.update_of_ne (Ne.symm hne'), noteAction_terrains]; rw [chargeSpell_eq_struct]; exact ht_eq,
              by simp only [apply]; rw [hn.2.2]; dsimp only; congr 1; exact (hupd_t_comm _ τ' (some dst) hne').symm⟩⟩
    | castTerraformFriendly τ' anc dst =>
      have hne' : τ' ≠ τ := fun hEq => by subst hEq; simp [actTouchesTerrain] at hnt
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hn := hna anc (hch .terraform 0 hr0 hen.2.2.2.2)
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              ⟨by simp only [enabled, isEmptyPlain] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1,
               hnt_hex dst hdst_ne hen.2.2.2.1.2.2.2⟩, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hn.1, by simp only [apply, Function.update_of_ne (Ne.symm hne'), noteAction_terrains]; rw [chargeSpell_eq_struct]; exact ht_eq,
              by simp only [apply]; rw [hn.2.2]; dsimp only; congr 1; exact (hupd_t_comm _ τ' (some dst) hne').symm⟩⟩
    | castTerraformEnemy τ' e' dst =>
      have hne' : τ' ≠ τ := fun hEq => by subst hEq; simp [actTouchesTerrain] at hnt
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .terraform (I.typeStats (I.eType e')).ward hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
              ⟨by simp only [enabled, isEmptyPlain] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.1.1, hen.2.2.1.2.1, hen.2.2.1.2.2.1,
               hnt_hex dst hdst_ne hen.2.2.1.2.2.2⟩, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply, Function.update_of_ne (Ne.symm hne')]; rw [chargeSpell_eq_struct]; exact ht_eq,
              by simp only [apply]; rw [hc.2.2]; dsimp only; congr 1; exact (hupd_t_comm _ τ' (some dst) hne').symm⟩⟩
    | castBlockade anc dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .blockade 0 hr0 hen.2.2.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              ⟨by simp only [enabled, isEmptyPlain] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1.1, hen.2.2.2.1.2.1, hen.2.2.2.1.2.2.1,
               hnt_hex dst hdst_ne hen.2.2.2.1.2.2.2⟩, by rw [hst] at hen; exact hen.2.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castStumble e' dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .stumble _ hr0 hen.2.2.2.2.2.2
      have hes : eStats I xa e' = eStats I xd e' := by unfold eStats enemyStickyAdj; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ dst hdst_ne (hes ▸ hen.2.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castDoubleStumble e' dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .double_stumble _ hr0 hen.2.2.2.2.2.2
      have hes : eStats I xa e' = eStats I xd e' := by unfold eStats enemyStickyAdj; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ dst hdst_ne (hes ▸ hen.2.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castForceBack e' dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .force_back _ hr0 hen.2.2.2.2.2.2
      have hes : eStats I xa e' = eStats I xd e' := by unfold eStats enemyStickyAdj; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ dst hdst_ne (hes ▸ hen.2.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castWildCardMove e' dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .wild_card _ hr0 hen.2.2.2.2.2.2
      have hes : eStats I xa e' = eStats I xd e' := by unfold eStats enemyStickyAdj; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ dst hdst_ne (hes ▸ hen.2.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castTrap e' dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .trap _ hr0 hen.2.2.2.2
      have hes : eStats I xa e' = eStats I xd e' := by unfold eStats enemyStickyAdj; rw [hst]
      have hed : (chargeSpell xa .trap (I.typeStats (I.eType e')).ward).eDmg =
                 (chargeSpell xd .trap (I.typeStats (I.eType e')).ward).eDmg := by rw [hc.2.2]
      refine ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
               fun hlt => let h0 := hen.2.2.2.1 (by rw [hst]; exact hlt);
                 ⟨by rw [hst] at h0; exact h0.1, by unfold isOccupied at h0 ⊢; rw [hst] at h0; exact h0.2.1,
                  hce_hex _ dst hdst_ne (hes ▸ h0.2.2)⟩,
               skipSpellPay_canPay hpayR hen.2.2.2.2⟩, ?_⟩
      simp only [apply, hed]; split_ifs
      · have hd := hdm e' 1 hc; exact ⟨hd.1, hd.2.1, by rw [hd.2.2]⟩
      · exact hdm e' 1 hc
    | castReposition w dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .reposition 0 hr0 hen.2.2.2.2.2
      have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1,
              hce_hex _ dst hdst_ne (hfs ▸ hen.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castRetreat w dst =>
      have hdst_ne : ∀ h_τ, optH = some h_τ → dst ≠ h_τ := fun h_τ hEq hdst => by
        subst dst; have := (hok h_τ hEq).1; simp [actTargetsHex] at this
      have hc := hch .retreat 0 hr0 hen.2.2.2.2.2.2
      have hfs : fStats I xa w = fStats I xd w := by unfold fStats; rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold isOccupied at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ dst hdst_ne (hfs ▸ hen.2.2.2.2.2.1), skipSpellPay_canPay hpayR hen.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castPortal w₁ w₂ =>
      have hc := hch .portal 0 hr0 hen.2.2.2.2.2.2.2
      have hfs1 : fStats I xa w₁ = fStats I xd w₁ := by unfold fStats; rw [hst]
      have hfs2 : fStats I xa w₂ = fStats I xd w₂ := by unfold fStats; rw [hst]
      have hp1 : xa.fPos w₁ = xd.fPos w₁ := by rw [hst]
      have hp2 : xa.fPos w₂ = xd.fPos w₂ := by rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1, hen.2.2.1,
              by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1,
              by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.1,
              hce_hex _ (xd.fPos w₂) (fun h_τ hEq => hp2 ▸ (hok h_τ hEq).2.2) (hfs1 ▸ hp2 ▸ hen.2.2.2.2.2.1),
              hce_hex _ (xd.fPos w₁) (fun h_τ hEq => hp1 ▸ (hok h_τ hEq).2.1) (hfs2 ▸ hp1 ▸ hen.2.2.2.2.2.2.1),
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castWingClip e' =>
      have hc := hch .wing_clip _ hr0 hen.2.2.2.2
      have hep : xa.ePos e' = xd.ePos e' := by rw [hst]
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, hep ▸ hen.2.2.1,
              hnt_hex (xd.ePos e') (fun h_τ hEq => hep ▸ (hok h_τ hEq).2) (hep ▸ hen.2.2.2.1),
              skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castCleave u e' =>
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold tauntAllows fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 false (hch .cleave _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castSunder u e' =>
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold tauntAllows fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 2 false (hch .sunder _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castIntoTheVoid u e' =>
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold tauntAllows fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .into_the_void _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castUnholyMight u e' =>
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by rw [hst] at hen; exact hen.2.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.1,
              hen.2.2.2.2.2.2.1, by rw [hst] at hen; exact hen.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.1,
              by rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.1,
              by simp only [enabled] at hen; unfold fStats at hen ⊢; rw [hst] at hen; exact hen.2.2.2.2.2.2.2.2.2.2.1,
              skipSpellPay_canPay hpayR hen.2.2.2.2.2.2.2.2.2.2.2⟩,
             hcs u e' 1 true (hch .unholy_might _ hr0 hen.2.2.2.2.2.2.2.2.2.2.2)⟩
    | castFester e' => exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .fester _ hr0 hen.2.2.2)⟩
    | castDismember e' => exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 3 (hch .dismember _ hr0 hen.2.2.2)⟩
    | castUnsummon e' => exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .unsummon _ hr0 hen.2.2.2)⟩
    | castWildCardDmg e' => exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hdm e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castWildCardUnsummon e' => exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩, hun e' 1 (hch .wild_card _ hr0 hen.2.2.2)⟩
    | castImpendingDoom e' =>
      have hc := hch .impending_doom _ hr0 hen.2.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, by rw [hst] at hen; exact hen.2.2.1,
              by simp only [enabled] at hen; unfold eBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castCriticalHit e' =>
      have hc := hch .critical_hit _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castSpawnGrant w =>
      have hc := hch .spawn 0 hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castLesserSpawn w =>
      have hc := hch .lesser_spawn 0 hr0 hen.2.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by rw [hst] at hen; exact hen.2.2.1, by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castFarspawn w =>
      have hc := hch .farspawn 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castShield w =>
      have hc := hch .shield 0 hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castProtection w =>
      have hc := hch .protection 0 hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castPersistent w =>
      have hc := hch .persistent 0 hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castWeaken e' =>
      have hc := hch .weaken _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castNerf e' =>
      have hc := hch .nerf _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castRayOfEnfeeblement e' =>
      have hc := hch .ray_of_enfeeblement _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castFreezeRay e' =>
      have hc := hch .freeze_ray _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castLumbering e' =>
      have hc := hch .lumbering _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castShackle e' =>
      have hc := hch .shackle _ hr0 hen.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, hen.2.1, skipSpellPay_canPay hpayR hen.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castDrain =>
      have hc := hch .drain 0 hr0 hen
      exact ⟨skipSpellPay_canPay hpayR hen,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castTaunt w =>
      have hc := hch .taunt 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castSticky w =>
      have hc := hch .sticky 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castAbsorb w =>
      have hc := hch .absorb 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castUndying w =>
      have hc := hch .undying 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
    | castSoulCatcher w =>
      have hc := hch .soul_catcher 0 hr0 hen.2.2.2
      exact ⟨⟨by rw [hst] at hen; exact hen.1, by simp only [enabled] at hen; unfold fIsMinion at hen ⊢; rw [hst] at hen; exact hen.2.1,
              by simp only [enabled] at hen; unfold fBannerCount at hen ⊢; rw [hst] at hen; exact hen.2.2.1, skipSpellPay_canPay hpayR hen.2.2.2⟩,
             ⟨hc.1, by simp only [apply]; rw [chargeSpell_eq_struct]; exact ht_eq, by simp only [apply]; rw [hc.2.2]⟩⟩
  have hrun : ∀ {sd sa sm : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      NormSkipRel τ optH sd sa → CoreBlockClean ls → (∀ a ∈ ls, a ≠ .castRepeat) →
      (∀ a ∈ ls, actTouchesTerrain a τ = false) →
      (∀ h_τ, optH = some h_τ → (∀ a ∈ ls, actTargetsHex a h_τ = false) ∧
        (∀ l₁ l₂ a s_a, ls = l₁ ++ [a] ++ l₂ → FullExec I sa l₁ s_a → NormStepOk I τ h_τ s_a a)) →
      FullExec I sa ls sm →
      ∃ sd_end, FullExec I sd ls sd_end ∧ NormSkipRel τ optH sd_end sm := by
    intro sd sa sm ls hR hcl hnr hnt hoks hex
    induction hex generalizing sd with
    | nil _ => exact ⟨sd, .nil sd, hR⟩
    | @cons xa _ a tl hen _ ih =>
      have ⟨hen_d, hR'⟩ := hstep hR (hcl a List.mem_cons_self).1 (hcl a List.mem_cons_self).2.1
        (hnr a List.mem_cons_self) (hnt a List.mem_cons_self)
        (fun h_τ hEq => ⟨(hoks h_τ hEq).1 a List.mem_cons_self, (hoks h_τ hEq).2 [] tl a xa (by simp) (.nil xa)⟩) hen
      obtain ⟨sd_end, hex_d, hR_end⟩ := ih hR'
        (fun z hz => hcl z (List.mem_cons_of_mem _ hz)) (fun z hz => hnr z (List.mem_cons_of_mem _ hz))
        (fun z hz => hnt z (List.mem_cons_of_mem _ hz))
        (fun h_τ hEq => ⟨fun z hz => (hoks h_τ hEq).1 z (List.mem_cons_of_mem _ hz),
          fun l₁ l₂ b s_b hE hex_l1 => (hoks h_τ hEq).2 (a :: l₁) l₂ b s_b (by simpa [List.cons_append] using hE) (.cons hen hex_l1)⟩)
      exact ⟨sd_end, .cons hen_d hex_d, hR_end⟩
  have hinit : NormSkipRel τ optH s (apply I s (.castNormalize τ)) :=
    ⟨skipSpellPay_init s .normalize 0 hrep0 hen_p.1, rfl, by simp only [apply]; rw [chargeSpell_eq_struct]⟩
  have hrep_a : (apply I s (.castNormalize τ)).repeatActive = false := by
    simp only [apply]; unfold chargeSpell; split_ifs <;> simp [hrep0]
  have hrep_mid : s_mid.repeatActive = false :=
    fullExec_no_repeat_preserves_repeatActive_false I hrep_a hnoRep hex_L
  have hphi0 : 0 ≤ (apply I s (.castNormalize τ)).mana + ((apply I s (.castNormalize τ)).hand.card : ℤ) :=
    canPaySpell_chargeSpell_phi_nonneg hen_p
  have hphi_mid := fullExec_preserves_phi_nonneg I hphi0 hex_L
  obtain ⟨sd_end, hex_d, hR_end⟩ := hrun hinit hclean hnoRep hnoT hopt hex_L
  obtain ⟨hpay, hh, hm, hr⟩ := skipSpellPay_replay hR_end.1 hrep_mid hphi_mid
  have hen_end : enabled I sd_end (.castNormalize τ) := hpay
  have heq : apply I sd_end (.castNormalize τ) = s_mid := by
    simp only [apply]; rw [chargeSpell_eq_struct]; dsimp only
    rw [hh, hm, hr.trans hrep_mid.symm, ← hR_end.2.2]
  rw [← heq]
  exact fullExec_append hex_d (.cons hen_end (.nil _))

end Pass4CommuteExt

end Minions.SpellPipelineComplete
