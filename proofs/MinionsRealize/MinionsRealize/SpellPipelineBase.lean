import MinionsRealize.SpellPipelineModel
import MinionsRealize.SpellPipelinePCB

namespace Minions.SpellPipelineComplete

set_option linter.unusedSectionVars false

open Finset

/-! ## Section 6: Monotone Potential `Φ`, `CardSettlement` & Theorem 4 -/

/-- Exact `game.py:7911` mana-debt potential `Φ(m, H) = m + |H|`. -/
def phi (m : ℤ) (h : Multiset SpellId) : ℤ :=
  m + (h.card : ℤ)

/-- Voluntary non-cantrip discard leaves `Φ` invariant (`ΔΦ = 0`). -/
theorem phi_discard {m : ℤ} {h : Multiset SpellId} {sp : SpellId} (hmem : sp ∈ h) :
    phi (m + 1) (h.erase sp) = phi m h := by
  unfold phi
  have hcard : ((h.erase sp).card : ℤ) + 1 = (h.card : ℤ) := by
    exact_mod_cast Multiset.card_erase_add_one hmem
  omega

/-- Every non-repeated spell cast satisfies `ΔΦ ≤ 0`, and `canPaySpell` is literally `0 ≤ Φ_after`. -/
theorem canPaySpell_iff_phi_nonneg {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wardCost : ℕ) :
    canPaySpell s sp wardCost ↔
      sp ∈ s.hand ∧
      0 ≤ (s.mana + (if sp.isCantrip then (1 : ℤ) else 0) -
            (if s.infMana then (0 : ℤ) else ((sp.manaCost + wardCost : ℕ) : ℤ))) +
          ((s.hand.card - 1 : ℕ) : ℤ) := by
  unfold canPaySpell
  constructor <;> rintro ⟨hm, hle⟩ <;> exact ⟨hm, by linarith⟩

/-- Monotonicity of `Φ` on any non-repeated spell cast (`ΔΦ ≤ 0`). -/
theorem phi_chargeSpell_le {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wardCost : ℕ)
    (hmem : sp ∈ s.hand) (hnorep : s.repeatActive = false ∨ sp.isDuration = true) :
    phi (chargeSpell s sp wardCost).mana (chargeSpell s sp wardCost).hand ≤ phi s.mana s.hand := by
  have hrep : (s.repeatActive && !sp.isDuration) = false := by
    rcases hnorep with h | h <;> simp [h]
  unfold phi chargeSpell
  simp only [hrep, Bool.false_eq_true, ↓reduceIte]
  have hcard : ((s.hand.erase sp).card : ℤ) + 1 = (s.hand.card : ℤ) := by
    exact_mod_cast Multiset.card_erase_add_one hmem
  split_ifs <;> omega

/-- Net `Φ` change of a paired `repeat` (`-2` in `Φ`, or `-1` under `infMana`) followed by a
non-duration spell `sp` (which bounces `sp` back to hand) is ALWAYS `≤ 0` (`ΔΦ ≤ -1` when
`!infMana` or `!sp.isCantrip`, and `ΔΦ ≤ 0` even for a Cantrip under `infMana`)! -/
theorem phi_repeat_pair_le {U E S H T : Type}
    (s : FullTurnSt U E S H T) (sp : SpellId) (wardCost : ℕ)
    (hrepMem : SpellId.repeat ∈ s.hand)
    (hnorep : s.repeatActive = false)
    (hnonDur : sp.isDuration = false) :
    let s1 := { chargeSpell s .repeat 0 with repeatActive := true }
    let s2 := chargeSpell s1 sp wardCost
    phi s2.mana s2.hand ≤ phi s.mana s.hand := by
  intro s1 s2
  have hcard : ((s.hand.erase .repeat).card : ℤ) + 1 = (s.hand.card : ℤ) := by
    exact_mod_cast Multiset.card_erase_add_one hrepMem
  have h1 : s1.hand = s.hand.erase .repeat := by
    simp [s1, chargeSpell, hnorep]
  have h2 : s2.hand = s1.hand := by
    simp [s2, chargeSpell, s1, hnonDur]
  unfold phi
  rw [h2, h1]
  simp only [s2, s1, chargeSpell, hnorep, hnonDur, SpellId.isCantrip, SpellId.manaCost,
    Bool.false_and, Bool.false_eq_true, ↓reduceIte, Bool.not_false, Bool.and_self]
  split_ifs <;> omega

/-- Effective mana-debt potential accounting for a pending `repeat` bounce:
`Φ_eff(m, H, rep) = m + |H| + (if rep then 1 else 0)`.
Monotonically non-increasing on EVERY non-discard action across all 46 spells (including `.repeat`
and repeated Cantrips under `infMana = true`!), and strictly drops by `≥ 1` on every non-Cantrip
spell `sp ≠ .repeat` (including `mana_well` even when bounced by `repeat`!). -/
def phiEff (m : ℤ) (h : Multiset SpellId) (rep : Bool) : ℤ :=
  phi m h + (if rep then 1 else 0)

/-- Single-step spell economy update (matching `chargeSpell` + `.castRepeat`). -/
def stepSpellEcon (infMana : Bool) (st : ℤ × Multiset SpellId × Bool) (p : SpellId × ℕ) :
    ℤ × Multiset SpellId × Bool :=
  let (m, h, rep) := st
  let cantripBonus : ℤ := if p.1.isCantrip then 1 else 0
  let effCost : ℤ := if infMana then 0 else ((p.1.manaCost + p.2 : ℕ) : ℤ)
  let repeatThis : Bool := rep && !p.1.isDuration
  let m' := m + cantripBonus - effCost
  let h' := if repeatThis then h else h.erase p.1
  let rep' := if p.1 == .repeat then true else if repeatThis then false else rep
  (m', h', rep')

theorem phiEff_stepSpellEcon_le (infMana : Bool) (m : ℤ) (h : Multiset SpellId) (rep : Bool)
    (p : SpellId × ℕ) (hmem : p.1 ∈ h) :
    let st' := stepSpellEcon infMana (m, h, rep) p
    phiEff st'.1 st'.2.1 st'.2.2 ≤ phiEff m h rep := by
  rcases p with ⟨sp, w⟩
  have hcard : ((h.erase sp).card : ℤ) + 1 = (h.card : ℤ) := by
    exact_mod_cast Multiset.card_erase_add_one hmem
  unfold phiEff phi stepSpellEcon
  cases sp <;> cases rep <;> cases infMana <;>
    simp only [SpellId.isCantrip, SpellId.isDuration, SpellId.manaCost,
      Bool.false_and, Bool.true_and, Bool.not_false, Bool.not_true,
      Bool.false_eq_true, ↓reduceIte, beq_iff_eq, reduceCtorEq] <;> omega

/-- **Prefix-iff-Final Settlement Theorem with `repeat` (`settlement_prefix_iff_final_with_repeat`)**:
For ANY sequence of spell casts `(sp_i, ward_i)` INCLUDING `.repeat` and non-duration bounces
(with `infMana` fixed), if each spell is held in hand when cast:
1. `0 ≤ phi stEnd` guarantees `0 ≤ phiEff stAfter` at EVERY prefix step `k` (hence `canPaySpell`
   at every step where `repeatActive` is `false` after the step, without needing any extra cards!),
2. `1 ≤ phi stEnd` (1 headroom card for any pending `repeat` bounce) guarantees `canPaySpell` at
   EVERY prefix step `k` (for all non-redundant casts `stK.2.2 = true → p.1 ≠ .repeat`)! -/
theorem settlement_prefix_iff_final_with_repeat (infMana : Bool) :
    ∀ (casts : List (SpellId × ℕ)) (m : ℤ) (h : Multiset SpellId) (rep : Bool),
      (∀ (k : ℕ) (hk : k < casts.length),
        let stK := (casts.take k).foldl (stepSpellEcon infMana) (m, h, rep)
        (casts[k]'hk).1 ∈ stK.2.1) →
      ∀ (k : ℕ) (hk : k < casts.length),
        let stK := (casts.take k).foldl (stepSpellEcon infMana) (m, h, rep)
        let p := casts[k]'hk
        let stAfter := stepSpellEcon infMana stK p
        let stEnd := casts.foldl (stepSpellEcon infMana) (m, h, rep)
        p.1 ∈ stK.2.1 ∧
        phiEff stEnd.1 stEnd.2.1 stEnd.2.2 ≤ phiEff stAfter.1 stAfter.2.1 stAfter.2.2 ∧
        ((stK.2.2 = false ∧ p.1 ≠ .repeat ∧ 0 ≤ phi stEnd.1 stEnd.2.1) ∨
         ((stK.2.2 = false ∨ p.1 ≠ .repeat) ∧ 1 ≤ phi stEnd.1 stEnd.2.1) →
         0 ≤ (stK.1 + (if p.1.isCantrip then (1 : ℤ) else 0) -
               (if infMana then (0 : ℤ) else ((p.1.manaCost + p.2 : ℕ) : ℤ))) +
             ((stK.2.1.card - 1 : ℕ) : ℤ)) := by
  intro casts
  induction casts with
  | nil => intro _ _ _ _ k hk; simp at hk
  | cons hd tl ih =>
    intro m h rep hheld k hk
    have hhd_mem : hd.1 ∈ h := by
      have h0 := hheld 0 (Nat.zero_lt_succ _)
      simpa only [List.take_zero, List.foldl_nil, List.getElem_cons_zero] using h0
    set st1 := stepSpellEcon infMana (m, h, rep) hd
    have hheld1 : ∀ (j : ℕ) (hj : j < tl.length),
        (tl[j]'hj).1 ∈ ((tl.take j).foldl (stepSpellEcon infMana) st1).2.1 := by
      intro j hj
      have hj' := hheld (j + 1) (Nat.succ_lt_succ hj)
      simpa only [List.take_succ_cons, List.foldl_cons, List.getElem_cons_succ, st1] using hj'
    have hmono : ∀ (ls : List (SpellId × ℕ)) (st : ℤ × Multiset SpellId × Bool),
        (∀ (j : ℕ) (hj : j < ls.length), (ls[j]'hj).1 ∈ ((ls.take j).foldl (stepSpellEcon infMana) st).2.1) →
        let stE := ls.foldl (stepSpellEcon infMana) st
        phiEff stE.1 stE.2.1 stE.2.2 ≤ phiEff st.1 st.2.1 st.2.2 := by
      intro ls
      induction ls with
      | nil => intro st _; exact le_rfl
      | cons a rest ih' =>
        intro st hha
        have ha0 : a.1 ∈ st.2.1 := by
          have h0 := hha 0 (Nat.zero_lt_succ _)
          simpa only [List.take_zero, List.foldl_nil, List.getElem_cons_zero] using h0
        have hstep := phiEff_stepSpellEcon_le infMana st.1 st.2.1 st.2.2 a ha0
        have hrec := ih' (stepSpellEcon infMana st a) fun j hj => by
          have hj' := hha (j + 1) (Nat.succ_lt_succ hj)
          simpa only [List.take_succ_cons, List.foldl_cons, List.getElem_cons_succ] using hj'
        simpa [List.foldl_cons] using le_trans hrec hstep
    cases k with
    | zero =>
      simp only [List.take_zero, List.foldl_nil, List.getElem_cons_zero, List.foldl_cons]
      have hle_end := hmono tl st1 hheld1
      refine ⟨hhd_mem, hle_end, ?_⟩
      intro hcond
      have hcard_er : (h.erase hd.1).card = h.card - 1 := Multiset.card_erase_of_mem hhd_mem
      have hcard_pos : 1 ≤ h.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hhd_mem; simp at hhd_mem)
      have heff_ge_phi : phi (tl.foldl (stepSpellEcon infMana) st1).1 (tl.foldl (stepSpellEcon infMana) st1).2.1 ≤
          phiEff st1.1 st1.2.1 st1.2.2 := by
        have : phi (tl.foldl (stepSpellEcon infMana) st1).1 (tl.foldl (stepSpellEcon infMana) st1).2.1 ≤
            phiEff (tl.foldl (stepSpellEcon infMana) st1).1 (tl.foldl (stepSpellEcon infMana) st1).2.1
              (tl.foldl (stepSpellEcon infMana) st1).2.2 := by
          unfold phiEff; split_ifs <;> omega
        exact le_trans this hle_end
      have hst1_m : st1.1 = m + (if hd.1.isCantrip then (1 : ℤ) else 0) -
          (if infMana then (0 : ℤ) else ((hd.1.manaCost + hd.2 : ℕ) : ℤ)) := rfl
      rcases hcond with ⟨hrepF, hneRep, h0⟩ | ⟨hnr, h1⟩
      · have hneB : (hd.1 == .repeat) = false := beq_false_of_ne hneRep
        have hst1_eq : st1.2.1 = h.erase hd.1 ∧ st1.2.2 = false := by
          simp [st1, stepSpellEcon, hrepF, hneB]
        unfold phiEff phi at heff_ge_phi
        rw [hst1_eq.1, hst1_eq.2, hcard_er] at heff_ge_phi
        simp only [Bool.false_eq_true, ↓reduceIte, add_zero] at heff_ge_phi
        exact le_trans h0 heff_ge_phi
      · have h1' : 1 ≤ phi (tl.foldl (stepSpellEcon infMana) st1).1 (tl.foldl (stepSpellEcon infMana) st1).2.1 := h1
        have hge1 : 1 ≤ phiEff st1.1 st1.2.1 st1.2.2 := le_trans h1' heff_ge_phi
        by_cases hrepF : rep = false
        · have hst1_hand : st1.2.1 = h.erase hd.1 := by simp [st1, stepSpellEcon, hrepF]
          unfold phiEff phi at hge1
          rw [hst1_m, hst1_hand, hcard_er] at hge1
          split_ifs at hge1 ⊢ <;> omega
        · have hrepT : rep = true := Bool.eq_true_of_not_eq_false hrepF
          have hneRep : hd.1 ≠ .repeat := hnr.resolve_left hrepF
          have hneB : (hd.1 == .repeat) = false := beq_false_of_ne hneRep
          by_cases hdur : hd.1.isDuration = true
          · have hst1_eq : st1.2.1 = h.erase hd.1 ∧ st1.2.2 = true := by
              simp [st1, stepSpellEcon, hrepT, hdur, hneB]
            unfold phiEff phi at hge1
            rw [hst1_m, hst1_eq.1, hst1_eq.2, hcard_er] at hge1
            simp only [↓reduceIte] at hge1
            omega
          · have hdurF : hd.1.isDuration = false := Bool.eq_false_iff.mpr hdur
            have hst1_eq : st1.2.1 = h ∧ st1.2.2 = false := by
              simp [st1, stepSpellEcon, hrepT, hdurF, hneB]
            unfold phiEff phi at hge1
            rw [hst1_m, hst1_eq.1, hst1_eq.2] at hge1
            simp only [Bool.false_eq_true, ↓reduceIte, add_zero] at hge1
            omega
    | succ j =>
      have hj : j < tl.length := by simp at hk; omega
      simpa [List.take_succ_cons, List.foldl_cons, List.getElem_cons_succ, st1] using
        ih st1.1 st1.2.1 st1.2.2 hheld1 j hj

/-- **Prefix-iff-Final Settlement Theorem (`settlement_prefix_iff_final`)**:
For any list of non-repeated spell casts `(sp_i, ward_i)` (with `infMana` fixed), if the total
cards cast are a sub-multiset of `hand₀` and the final potential `Φ_final ≥ 0`, then EVERY prefix
automatically satisfies `canPaySpell` (`mana_after ≥ -remaining_cards`) — justifying 100% deferral
of voluntary discards to `Stage::CardSettlement`! -/
theorem settlement_prefix_iff_final (infMana : Bool) :
    ∀ (casts : List (SpellId × ℕ)) (m : ℤ) (h : Multiset SpellId),
      (casts.map Prod.fst : Multiset SpellId) ≤ h →
      (let mEnd := casts.foldl (fun acc p =>
            acc + (if p.1.isCantrip then (1 : ℤ) else 0) -
            (if infMana then (0 : ℤ) else ((p.1.manaCost + p.2 : ℕ) : ℤ))) m
       let hEnd := h - (casts.map Prod.fst : Multiset SpellId)
       0 ≤ phi mEnd hEnd) →
      ∀ (k : ℕ) (hk : k < casts.length),
        let pref := casts.take k
        let p := casts[k]'hk
        let mK := pref.foldl (fun acc q =>
              acc + (if q.1.isCantrip then (1 : ℤ) else 0) -
              (if infMana then (0 : ℤ) else ((q.1.manaCost + q.2 : ℕ) : ℤ))) m
        let hK := h - (pref.map Prod.fst : Multiset SpellId)
        p.1 ∈ hK ∧
        0 ≤ (mK + (if p.1.isCantrip then (1 : ℤ) else 0) -
              (if infMana then (0 : ℤ) else ((p.1.manaCost + p.2 : ℕ) : ℤ))) +
            ((hK.card - 1 : ℕ) : ℤ) := by
  intro casts
  induction casts with
  | nil => intro _ _ _ _ k hk; simp at hk
  | cons hd tl ih =>
    intro m h hsub hfin k hk
    have hhd_mem : hd.1 ∈ h := by
      have h1 : ({hd.1} : Multiset SpellId) ≤ h :=
        le_trans (Multiset.singleton_le.mpr (by simp)) hsub
      exact Multiset.singleton_le.mp h1
    let m1 : ℤ := m + (if hd.1.isCantrip then (1 : ℤ) else 0) -
        (if infMana then (0 : ℤ) else ((hd.1.manaCost + hd.2 : ℕ) : ℤ))
    let h1 : Multiset SpellId := h.erase hd.1
    have hsub1 : (tl.map Prod.fst : Multiset SpellId) ≤ h1 := by
      have hcons : (hd.1 ::ₘ (tl.map Prod.fst : Multiset SpellId)) ≤ h := hsub
      exact Multiset.le_iff_count.mpr fun a => by
        have hc := Multiset.le_iff_count.mp hcons a
        by_cases ha : a = hd.1
        · subst ha
          rw [Multiset.count_cons_self] at hc
          rw [Multiset.count_erase_self]
          omega
        · rw [Multiset.count_cons_of_ne ha] at hc
          rw [Multiset.count_erase_of_ne ha]
          exact hc
    have hEnd_eq : h - ((hd :: tl).map Prod.fst : Multiset SpellId) =
        h1 - (tl.map Prod.fst : Multiset SpellId) := by
      ext a
      have hcoe : (((hd :: tl).map Prod.fst : List SpellId) : Multiset SpellId) =
          hd.1 ::ₘ ((tl.map Prod.fst : List SpellId) : Multiset SpellId) := rfl
      rw [hcoe, Multiset.count_sub, Multiset.count_sub]
      by_cases ha : a = hd.1
      · subst ha; rw [Multiset.count_cons_self]; simp only [h1, Multiset.count_erase_self]; omega
      · rw [Multiset.count_cons_of_ne ha]; simp only [h1, Multiset.count_erase_of_ne ha]
    have hfin1 : 0 ≤ phi (tl.foldl (fun acc p =>
          acc + (if p.1.isCantrip then (1 : ℤ) else 0) -
          (if infMana then (0 : ℤ) else ((p.1.manaCost + p.2 : ℕ) : ℤ))) m1)
        (h1 - (tl.map Prod.fst : Multiset SpellId)) := by
      dsimp only [m1] at *
      rw [← hEnd_eq]
      simpa [List.foldl_cons] using hfin
    -- Monotonicity along `tl`: `phi mEnd hEnd ≤ phi m1 h1`.
    have hmono : ∀ (ls : List (SpellId × ℕ)) (m' : ℤ) (h' : Multiset SpellId),
        (ls.map Prod.fst : Multiset SpellId) ≤ h' →
        phi (ls.foldl (fun acc p =>
              acc + (if p.1.isCantrip then (1 : ℤ) else 0) -
              (if infMana then (0 : ℤ) else ((p.1.manaCost + p.2 : ℕ) : ℤ))) m')
            (h' - (ls.map Prod.fst : Multiset SpellId)) ≤ phi m' h' := by
      intro ls
      induction ls with
      | nil => intro m' h' _; simp [phi]
      | cons a rest ih' =>
        intro m' h' hle'
        have ha_mem : a.1 ∈ h' := Multiset.singleton_le.mp (le_trans (Multiset.singleton_le.mpr (by simp)) hle')
        have hcoe' : (((a :: rest).map Prod.fst : List SpellId) : Multiset SpellId) =
            a.1 ::ₘ ((rest.map Prod.fst : List SpellId) : Multiset SpellId) := rfl
        have hsub' : (rest.map Prod.fst : Multiset SpellId) ≤ h'.erase a.1 :=
          Multiset.le_iff_count.mpr fun x => by
            have hc := Multiset.le_iff_count.mp (hcoe' ▸ hle') x
            by_cases hx : x = a.1
            · subst hx; rw [Multiset.count_cons_self] at hc; rw [Multiset.count_erase_self]; omega
            · rw [Multiset.count_cons_of_ne hx] at hc; rw [Multiset.count_erase_of_ne hx]; exact hc
        have hsubEq : h' - ((a :: rest).map Prod.fst : Multiset SpellId) =
            h'.erase a.1 - (rest.map Prod.fst : Multiset SpellId) := by
          ext x
          rw [hcoe', Multiset.count_sub, Multiset.count_sub]
          by_cases hx : x = a.1
          · subst hx; rw [Multiset.count_cons_self, Multiset.count_erase_self]; omega
          · rw [Multiset.count_cons_of_ne hx, Multiset.count_erase_of_ne hx]
        let m'' : ℤ := m' + (if a.1.isCantrip then (1 : ℤ) else 0) -
            (if infMana then (0 : ℤ) else ((a.1.manaCost + a.2 : ℕ) : ℤ))
        have hstep1 := ih' m'' (h'.erase a.1) hsub'
        have hcard' : ((h'.erase a.1).card : ℤ) + 1 = (h'.card : ℤ) := by
          exact_mod_cast Multiset.card_erase_add_one ha_mem
        have hstep2 : phi m'' (h'.erase a.1) ≤ phi m' h' := by
          unfold phi m''; split_ifs <;> omega
        rw [List.foldl_cons, hsubEq]
        exact le_trans hstep1 hstep2
    cases k with
    | zero =>
      simp only [List.take_zero, List.map_nil, Multiset.coe_nil, tsub_zero, List.foldl_nil,
        List.getElem_cons_zero]
      refine ⟨hhd_mem, ?_⟩
      have hle := le_trans hfin1 (hmono tl m1 h1 hsub1)
      have hcard : h1.card = h.card - 1 := Multiset.card_erase_of_mem hhd_mem
      unfold phi at hle
      rw [hcard] at hle
      exact hle
    | succ j =>
      have hj : j < tl.length := by simp at hk; omega
      have hrec := ih m1 h1 hsub1 hfin1 j hj
      have htakeEq : h - (((hd :: tl).take (j + 1)).map Prod.fst : Multiset SpellId) =
          h1 - ((tl.take j).map Prod.fst : Multiset SpellId) := by
        ext x
        have hcoe : ((((hd :: tl).take (j + 1)).map Prod.fst : List SpellId) : Multiset SpellId) =
            hd.1 ::ₘ (((tl.take j).map Prod.fst : List SpellId) : Multiset SpellId) := rfl
        rw [hcoe, Multiset.count_sub, Multiset.count_sub]
        by_cases hx : x = hd.1
        · subst hx; rw [Multiset.count_cons_self]; simp only [h1, Multiset.count_erase_self]; omega
        · rw [Multiset.count_cons_of_ne hx]; simp only [h1, Multiset.count_erase_of_ne hx]
      dsimp only at hrec ⊢
      rw [htakeEq, List.take_succ_cons, List.foldl_cons, List.getElem_cons_succ]
      exact hrec

/-- A card-realization summary `(spent, manaDelta)` representing the multiset of cards spent
(accounting for `repeat` bounces) and net mana change (before `CardSettlement` discards) of a
board-equivalent spell realization in `M_combat`. -/
structure CardRealization where
  spent : Multiset SpellId
  manaDelta : ℤ
  deriving DecidableEq

/-- `r₁` weakly dominates `r₂` as a card realization: spends a sub-multiset of cards AND leaves
weakly higher mana (`r₁.spent ≤ r₂.spent ∧ r₂.manaDelta ≤ r₁.manaDelta`). -/
def CardRealization.Le (r₁ r₂ : CardRealization) : Prop :=
  r₁.spent ≤ r₂.spent ∧ r₂.manaDelta ≤ r₁.manaDelta

instance (r₁ r₂ : CardRealization) : Decidable (CardRealization.Le r₁ r₂) := by
  unfold CardRealization.Le; infer_instance

/-- The Pareto-minimal frontier `ParetoMin M` of a family `M` of board-equivalent card
realizations: those `r ∈ M` not strictly dominated by any other `r' ∈ M`. -/
def ParetoMin (M : Finset CardRealization) : Finset CardRealization :=
  M.filter (fun r => ∀ r' ∈ M, r'.Le r → r.Le r')

/-- Every element of a finite family `M` is weakly dominated by some Pareto-minimal element in
`ParetoMin M`. -/
theorem pareto_min_dominates (M : Finset CardRealization) :
    ∀ r ∈ M, ∃ rStar ∈ ParetoMin M, rStar.Le r := by
  suffices h : ∀ n (r : CardRealization), r ∈ M →
      (M.filter (fun r' => r'.Le r ∧ ¬ r.Le r')).card ≤ n →
      ∃ rStar ∈ ParetoMin M, rStar.Le r by
    intro r hr
    exact h (M.filter (fun r' => r'.Le r ∧ ¬ r.Le r')).card r hr le_rfl
  intro n
  induction n with
  | zero =>
    intro r hr h0
    have hempty := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero h0)
    refine ⟨r, Finset.mem_filter.mpr ⟨hr, ?_⟩, ⟨le_rfl, le_rfl⟩⟩
    intro r' hr' hle
    by_contra hnot
    have : r' ∈ M.filter (fun x => x.Le r ∧ ¬ r.Le x) := Finset.mem_filter.mpr ⟨hr', hle, hnot⟩
    rw [hempty] at this; simp at this
  | succ m ih =>
    intro r hr hcard
    by_cases hmin : ∀ r' ∈ M, r'.Le r → r.Le r'
    · exact ⟨r, Finset.mem_filter.mpr ⟨hr, hmin⟩, ⟨le_rfl, le_rfl⟩⟩
    · push Not at hmin
      obtain ⟨r', hr'M, hle, hnot⟩ := hmin
      have hsub : M.filter (fun x => x.Le r' ∧ ¬ r'.Le x) ⊂
                  M.filter (fun x => x.Le r ∧ ¬ r.Le x) := by
        rw [Finset.ssubset_iff_subset_ne]
        refine ⟨?_, ?_⟩
        · intro x hx
          simp only [mem_filter] at hx ⊢
          refine ⟨hx.1, ⟨le_trans hx.2.1.1 hle.1, le_trans hle.2 hx.2.1.2⟩, ?_⟩
          intro hrx
          exact hx.2.2 ⟨le_trans hle.1 hrx.1, le_trans hrx.2 hle.2⟩
        · intro hEq
          have : r' ∈ M.filter (fun x => x.Le r ∧ ¬ r.Le x) := Finset.mem_filter.mpr ⟨hr'M, hle, hnot⟩
          rw [← hEq, mem_filter] at this
          exact this.2.2 ⟨le_rfl, le_rfl⟩
      have hcard' : (M.filter (fun x => x.Le r' ∧ ¬ r'.Le x)).card ≤ m := by
        have hlt := Finset.card_lt_card hsub
        omega
      obtain ⟨rStar, hrStar, hleStar⟩ := ih r' hr'M hcard'
      exact ⟨rStar, hrStar, ⟨le_trans hleStar.1 hle.1, le_trans hle.2 hleStar.2⟩⟩

/-- **Theorem 4 (`card_settlement_dominance_complete`)**:
For any starting `(initMana, initHand)`, any finite family `M` of board-equivalent card
realizations, and any settled turn `(r, disc)` using `r ∈ M` and debt/voluntary discards `disc`
satisfying `r.spent + disc ≤ initHand` and `0 ≤ initMana + r.manaDelta + disc.card`,
there exists a **Pareto-minimal** realization `rStar ∈ ParetoMin M` and a sub-multiset of
minimal discards `discStar ≤ disc` settling debt (`0 ≤ initMana + rStar.manaDelta + discStar.card`)
whose remaining hand `initHand - (rStar.spent + discStar)` **dominates (supersets)**
`initHand - (r.spent + disc)`! -/
theorem card_settlement_dominance_complete
    (initMana : ℤ) (initHand : Multiset SpellId)
    (M : Finset CardRealization) {r : CardRealization} (hr : r ∈ M)
    {disc : Multiset SpellId}
    (hfit : r.spent + disc ≤ initHand)
    (hsettled : 0 ≤ initMana + r.manaDelta + (disc.card : ℤ)) :
    ∃ (rStar : CardRealization) (discStar : Multiset SpellId),
      rStar ∈ ParetoMin M ∧
      discStar ≤ disc ∧
      rStar.spent + discStar ≤ initHand ∧
      0 ≤ initMana + rStar.manaDelta + (discStar.card : ℤ) ∧
      initHand - (r.spent + disc) ≤ initHand - (rStar.spent + discStar) := by
  obtain ⟨rStar, hrStar, hsp_le, hman_le⟩ := pareto_min_dominates M r hr
  let deficit : ℕ := Int.toNat (-(initMana + rStar.manaDelta))
  let discStar : Multiset SpellId := ((disc.toList.take deficit : List SpellId) : Multiset SpellId)
  have hdisc_le : discStar ≤ disc := by
    have h1 : List.Sublist (disc.toList.take deficit) disc.toList := List.take_sublist _ _
    have h2 : ((disc.toList.take deficit : List SpellId) : Multiset SpellId) ≤
              ((disc.toList : List SpellId) : Multiset SpellId) :=
      Multiset.coe_le.mpr h1.subperm
    simpa [discStar] using h2
  have hdef_le_card : deficit ≤ disc.card := by
    have : -(initMana + rStar.manaDelta) ≤ (disc.card : ℤ) := by linarith
    omega
  have hdiscStar_card : discStar.card = deficit := by
    simp [discStar, List.length_take, Nat.min_eq_left hdef_le_card]
  have hsum_le : rStar.spent + discStar ≤ r.spent + disc := add_le_add hsp_le hdisc_le
  refine ⟨rStar, discStar, hrStar, hdisc_le, le_trans hsum_le hfit, ?_, ?_⟩
  · rw [hdiscStar_card]; omega
  · exact Multiset.le_iff_count.mpr fun sp => by
      simp only [Multiset.count_sub]
      have hc := Multiset.le_iff_count.mp hsum_le sp
      omega

/-- Execute a list of genuine non-cantrip `.discard` actions (`game.py:7943-7947`, ZERO
fictitious `settleDebt`!), bringing `mana` to `s.mana + ds.length` and subtracting `ds` from `s.hand`. -/
theorem exec_discard_list {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) :
    ∀ (ds : List SpellId) (s : FullTurnSt U E S H T),
      (ds : Multiset SpellId) ≤ s.hand →
      (∀ sp ∈ ds, sp.isCantrip = false) →
      ∃ s', FullExec I s (ds.map FullAct.discard) s' ∧
        s' = { s with hand := s.hand - (ds : Multiset SpellId), mana := s.mana + (ds.length : ℤ) } := by
  intro ds
  induction ds with
  | nil =>
    intro s _ _
    exact ⟨s, .nil s, by simp⟩
  | cons sp rest ih =>
    intro s hsub hnc
    have hmem : sp ∈ s.hand :=
      Multiset.singleton_le.mp (le_trans (Multiset.singleton_le.mpr (by simp)) hsub)
    have hsp_nc : sp.isCantrip = false := hnc sp List.mem_cons_self
    have hen : enabled I s (.discard sp) := ⟨hmem, hsp_nc⟩
    have hsub1 : (rest : Multiset SpellId) ≤ s.hand.erase sp :=
      multiset_le_erase_of_cons_le hsub
    obtain ⟨s', hex', hs'⟩ := ih (apply I s (.discard sp)) hsub1
      (fun x hx => hnc x (List.mem_cons_of_mem _ hx))
    have hhandEq : s.hand.erase sp - (rest : Multiset SpellId) =
        s.hand - ((sp :: rest : List SpellId) : Multiset SpellId) := by
      ext x
      have hcoe : ((sp :: rest : List SpellId) : Multiset SpellId) = sp ::ₘ (rest : Multiset SpellId) := rfl
      rw [hcoe, Multiset.count_sub, Multiset.count_sub]
      by_cases hx : x = sp
      · subst hx; rw [Multiset.count_cons_self, Multiset.count_erase_self]; omega
      · rw [Multiset.count_cons_of_ne hx, Multiset.count_erase_of_ne hx]
    refine ⟨s', .cons hen hex', ?_⟩
    rw [hs']
    simp only [apply, hhandEq, List.length_cons, Nat.cast_add, Nat.cast_one]
    congr 1; ring

/-- Hand multiset is monotonically non-increasing across every `FullExec` trace! -/
theorem fullExec_hand_le {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hexec : FullExec I s₁ acts s₂) : s₂.hand ≤ s₁.hand := by
  have hch : ∀ (s : FullTurnSt U E S H T) sp w, (chargeSpell s sp w).hand ≤ s.hand := by
    intro s sp w; unfold chargeSpell; dsimp only; split_ifs
    · exact le_rfl
    · exact Multiset.erase_le sp s.hand
  have hna : ∀ (s : FullTurnSt U E S H T) (w : FUnit U S), (noteAction s w).hand = s.hand := by
    intro s w; unfold noteAction; cases s.lastMover <;> [rfl; (dsimp only; split_ifs <;> rfl)]
  have hkc : ∀ (s : FullTurnSt U E S H T) e, (applyKillCore I s e).hand = s.hand := by
    intro s e; unfold applyKillCore; split_ifs <;> rfl
  have hke : ∀ (s : FullTurnSt U E S H T) e, (applyKillEnemy I s e).hand = s.hand := by
    intro s e; unfold applyKillEnemy; dsimp only; split_ifs <;> try rfl
    · exact hkc _ e
    · exact hkc _ e
  have hdm : ∀ (s : FullTurnSt U E S H T) e d, (applyDirectDmg I s e d).hand = s.hand := by
    intro s e d; unfold applyDirectDmg; dsimp only; split_ifs; exact hke _ e; rfl
  have hun : ∀ (s : FullTurnSt U E S H T) e p, (applyUnsummonEnemy I s e p).hand = s.hand := by
    intro s e p; unfold applyUnsummonEnemy; dsimp only; split_ifs
    · exact hdm _ e _
    · rfl
    · exact hke _ e
    · rfl
  have hcs : ∀ (s : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I s w e d isSt).hand = s.hand := by
    intro s w e d isSt; unfold applyCombatStrike; dsimp only
    split_ifs <;> simp [hun, hdm]
  induction hexec with
  | nil _ => exact le_rfl
  | @cons s _ a _ _ _ ih =>
    refine le_trans ih ?_
    cases a with
    | move w _ _ => simp [apply]
    | moveCycle _ _ => exact le_rfl
    | attack w e _ =>
      simp only [apply]; split_ifs <;> simp [hcs]
    | exile _ => exact le_rfl
    | spawnUnit _ _ _ a' => simp [apply]
    | discard sp => exact Multiset.erase_le sp s.hand
    | castFester e | castDismember e | castWildCardDmg e =>
      rw [apply, hdm]; exact hch s _ _
    | castUnsummon e | castWildCardUnsummon e =>
      rw [apply, hun]; exact hch s _ _
    | castCleave w e | castSunder w e | castIntoTheVoid w e | castUnholyMight w e =>
      rw [apply, hcs]; exact hch s _ _
    | castTrap e _ =>
      simp only [apply]; split_ifs <;> [rw [hdm]; rw [hdm]] <;> exact hch s _ _
    | castTerrain _ a' _ | castTerraformFriendly _ a' _ | castRaiseZombie a' _ _ =>
      simp only [apply, hna]; exact hch s _ _
    | _ => simp only [apply]; exact hch s _ _

/-- Two pre-settlement states are board-equivalent (`BoardEquivState`) if their `EndOfTurnSummary`
agrees on every tactical/board/reinf/souls field (everything except `hand` and `mana`). -/
def BoardEquivState {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (s₁ s₂ : FullTurnSt U E S H T) : Prop :=
  (eotSummary I s₁).friendlyAt = (eotSummary I s₂).friendlyAt ∧
  (eotSummary I s₁).enemyFate = (eotSummary I s₂).enemyFate ∧
  (eotSummary I s₁).enemyPos = (eotSummary I s₂).enemyPos ∧
  (eotSummary I s₁).enemyDur = (eotSummary I s₂).enemyDur ∧
  (eotSummary I s₁).terrains = (eotSummary I s₂).terrains ∧
  (eotSummary I s₁).blockades = (eotSummary I s₂).blockades ∧
  (eotSummary I s₁).oppManaDrains = (eotSummary I s₂).oppManaDrains ∧
  (eotSummary I s₁).necroWin = (eotSummary I s₂).necroWin ∧
  (eotSummary I s₁).reinf = (eotSummary I s₂).reinf ∧
  (eotSummary I s₁).souls = (eotSummary I s₂).souls

/-- **Theorem 4b (`card_settlement_fullExec_dominance_complete`)**:
Operational `FullExec` bridge for Theorem 4 (`ParetoMin` + `CardSettlement`):
Given ANY finite family `M : Finset CardRealization` where every `c ∈ M` is realized by a legal
`FullExec` from `initSt I` achieving a target board state `BoardEquivState I s_mid s_target`,
and ANY settled operational turn `(c, ds)` (`c ∈ M`, non-cantrip discards `ds` achieving
`LegalEndTurn s_end`), there exists a **Pareto-minimal** realization `cStar ∈ ParetoMin M` with
its legal `FullExec` realization `actsStar` AND a minimal non-cantrip discard list `dsStar`
(`FullExec I s_midStar (dsStar.map .discard) s_endStar`, `LegalEndTurn s_endStar`,
`dsStar.length = Int.toNat (-s_midStar.mana)`) whose end-of-turn summary **dominates** `s_end`! -/
theorem card_settlement_fullExec_dominance_complete {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    (s_target : FullTurnSt U E S H T)
    (M : Finset CardRealization)
    (hM_real : ∀ c ∈ M, ∃ (acts : List (FullAct U E S H T)) (s_mid : FullTurnSt U E S H T),
      FullExec I (initSt I) acts s_mid ∧
      BoardEquivState I s_mid s_target ∧
      s_mid.hand = I.initHand - c.spent ∧
      c.spent ≤ I.initHand ∧
      s_mid.mana = I.initMana + c.manaDelta)
    {c : CardRealization} (hc : c ∈ M)
    {s_mid s_end : FullTurnSt U E S H T} {ds : List SpellId}
    (hbeq : BoardEquivState I s_mid s_target)
    (hmid_hand : s_mid.hand = I.initHand - c.spent)
    (hc_le : c.spent ≤ I.initHand)
    (hmid_mana : s_mid.mana = I.initMana + c.manaDelta)
    (hds_nc : ∀ sp ∈ ds, sp.isCantrip = false)
    (hdisc_exec : FullExec I s_mid (ds.map FullAct.discard) s_end)
    (hlegal : LegalEndTurn s_end) :
    ∃ (cStar : CardRealization) (actsStar : List (FullAct U E S H T))
      (dsStar : List SpellId) (s_midStar s_endStar : FullTurnSt U E S H T),
      cStar ∈ ParetoMin M ∧
      FullExec I (initSt I) actsStar s_midStar ∧
      FullExec I s_midStar (dsStar.map FullAct.discard) s_endStar ∧
      (∀ sp ∈ dsStar, sp.isCantrip = false) ∧
      dsStar.length = Int.toNat (-s_midStar.mana) ∧
      LegalEndTurn s_endStar ∧
      Dominates (eotSummary I s_endStar) (eotSummary I s_end) := by
  -- Extract exact effect of `ds.map .discard` on `(hand, mana)` and board!
  have hdisc_eff : ∀ (l : List SpellId) (sa sb : FullTurnSt U E S H T),
      FullExec I sa (l.map FullAct.discard) sb →
      (l : Multiset SpellId) ≤ sa.hand ∧
      sb = { sa with hand := sa.hand - (l : Multiset SpellId), mana := sa.mana + (l.length : ℤ) } := by
    intro l
    induction l with
    | nil => intro sa sb hex; cases hex; exact ⟨by simp, by simp⟩
    | cons sp tl ih =>
      intro sa sb hex
      cases hex with
      | cons hen htl =>
        obtain ⟨hle1, hst1⟩ := ih _ sb htl
        have hmem : sp ∈ sa.hand := hen.1
        have hle_all : ((sp :: tl : List SpellId) : Multiset SpellId) ≤ sa.hand := by
          have h1 : sp ::ₘ (tl : Multiset SpellId) ≤ sp ::ₘ sa.hand.erase sp := Multiset.cons_le_cons sp hle1
          rwa [Multiset.cons_erase hmem] at h1
        refine ⟨hle_all, ?_⟩
        rw [hst1]; simp only [apply, List.length_cons, Nat.cast_add, Nat.cast_one]
        congr 1
        · ext x
          have hcoe : ((sp :: tl : List SpellId) : Multiset SpellId) = sp ::ₘ (tl : Multiset SpellId) := rfl
          rw [hcoe, Multiset.count_sub, Multiset.count_sub]
          by_cases hx : x = sp
          · subst hx; rw [Multiset.count_cons_self, Multiset.count_erase_self]; omega
          · rw [Multiset.count_cons_of_ne hx, Multiset.count_erase_of_ne hx]
        · ring
  obtain ⟨hds_le_mid, hst_end⟩ := hdisc_eff ds s_mid s_end hdisc_exec
  have hfit : c.spent + (ds : Multiset SpellId) ≤ I.initHand := by
    rw [hmid_hand] at hds_le_mid
    exact Multiset.le_iff_count.mpr fun sp => by
      have h1 := Multiset.le_iff_count.mp hds_le_mid sp
      have h2 := Multiset.le_iff_count.mp hc_le sp
      rw [Multiset.count_sub] at h1; rw [Multiset.count_add]; omega
  have hsettled : 0 ≤ I.initMana + c.manaDelta + ((ds : Multiset SpellId).card : ℤ) := by
    have hleg' : 0 ≤ s_mid.mana + (ds.length : ℤ) := by rw [hst_end] at hlegal; exact hlegal
    simpa [hmid_mana] using hleg'
  obtain ⟨cStar, hcStar, hsp_le, hman_le⟩ := pareto_min_dominates M c hc
  obtain ⟨actsStar, s_midStar, hexStar, hbeqStar, hmidHStar, hcStar_le, hmidMStar⟩ :=
    hM_real cStar (Finset.mem_filter.mp hcStar).1
  let k : ℕ := Int.toNat (-s_midStar.mana)
  let dsStar : List SpellId := ds.take k
  have hk_le : k ≤ ds.length := by
    have hcard_eq : (ds : Multiset SpellId).card = ds.length := Multiset.coe_card ds
    have : -(I.initMana + cStar.manaDelta) ≤ (ds.length : ℤ) := by rw [← hcard_eq]; linarith
    dsimp only [k]; rw [hmidMStar]; omega
  have hdsStar_len : dsStar.length = k := by simp [dsStar, List.length_take, Nat.min_eq_left hk_le]
  have hdsStar_nc : ∀ sp ∈ dsStar, sp.isCantrip = false :=
    fun sp hsp => hds_nc sp (List.mem_of_mem_take hsp)
  have hdsStar_le_ds : (dsStar : Multiset SpellId) ≤ (ds : Multiset SpellId) :=
    Multiset.coe_le.mpr (List.take_sublist k ds).subperm
  have hsum_le : cStar.spent + (dsStar : Multiset SpellId) ≤ c.spent + (ds : Multiset SpellId) :=
    add_le_add hsp_le hdsStar_le_ds
  have hdsStar_le_mid : (dsStar : Multiset SpellId) ≤ s_midStar.hand := by
    rw [hmidHStar]
    have hfitStar : cStar.spent + (dsStar : Multiset SpellId) ≤ I.initHand := le_trans hsum_le hfit
    exact Multiset.le_iff_count.mpr fun sp => by
      have h1 := Multiset.le_iff_count.mp hfitStar sp
      rw [Multiset.count_add] at h1; rw [Multiset.count_sub]; omega
  obtain ⟨s_endStar, hdiscStar_exec, hst_endStar⟩ :=
    exec_discard_list I dsStar s_midStar hdsStar_le_mid hdsStar_nc
  have hlegStar : LegalEndTurn s_endStar := by
    unfold LegalEndTurn; rw [hst_endStar]; dsimp only; rw [hdsStar_len]; omega
  have heot_disc : ∀ (s1 s2 : FullTurnSt U E S H T) (l : List SpellId),
      s2 = { s1 with hand := s1.hand - (l : Multiset SpellId), mana := s1.mana + (l.length : ℤ) } →
      BoardEquivState I s2 s1 := by
    intro s1 s2 l hEq; subst hEq
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hbeq1 := heot_disc s_midStar s_endStar dsStar hst_endStar
  have hbeq2 := heot_disc s_mid s_end ds hst_end
  have hhand_dom : s_end.hand ≤ s_endStar.hand := by
    rw [hst_end, hst_endStar]; dsimp only; rw [hmid_hand, hmidHStar]
    exact Multiset.le_iff_count.mpr fun sp => by
      simp only [Multiset.count_sub]
      have h1 := Multiset.le_iff_count.mp hsum_le sp
      simp only [Multiset.count_add] at h1
      omega
  refine ⟨cStar, actsStar, dsStar, s_midStar, s_endStar, hcStar, hexStar, hdiscStar_exec,
          hdsStar_nc, hdsStar_len, hlegStar, ?_⟩
  refine ⟨hbeq1.1.trans (hbeqStar.1.trans (hbeq.1.symm.trans hbeq2.1.symm)),
          hbeq1.2.1.trans (hbeqStar.2.1.trans (hbeq.2.1.symm.trans hbeq2.2.1.symm)),
          hbeq1.2.2.1.trans (hbeqStar.2.2.1.trans (hbeq.2.2.1.symm.trans hbeq2.2.2.1.symm)),
          hbeq1.2.2.2.1.trans (hbeqStar.2.2.2.1.trans (hbeq.2.2.2.1.symm.trans hbeq2.2.2.2.1.symm)),
          hbeq1.2.2.2.2.1.trans (hbeqStar.2.2.2.2.1.trans (hbeq.2.2.2.2.1.symm.trans hbeq2.2.2.2.2.1.symm)),
          hbeq1.2.2.2.2.2.1.trans (hbeqStar.2.2.2.2.2.1.trans (hbeq.2.2.2.2.2.1.symm.trans hbeq2.2.2.2.2.2.1.symm)),
          hbeq1.2.2.2.2.2.2.1.trans (hbeqStar.2.2.2.2.2.2.1.trans (hbeq.2.2.2.2.2.2.1.symm.trans hbeq2.2.2.2.2.2.2.1.symm)),
          hbeq1.2.2.2.2.2.2.2.1.trans (hbeqStar.2.2.2.2.2.2.2.1.trans (hbeq.2.2.2.2.2.2.2.1.symm.trans hbeq2.2.2.2.2.2.2.2.1.symm)),
          by simpa [eotSummary, endTurn] using hhand_dom,
          by rw [hbeq1.2.2.2.2.2.2.2.2.1, hbeqStar.2.2.2.2.2.2.2.2.1, ← hbeq.2.2.2.2.2.2.2.2.1, ← hbeq2.2.2.2.2.2.2.2.2.1],
          by rw [hbeq1.2.2.2.2.2.2.2.2.2, hbeqStar.2.2.2.2.2.2.2.2.2, ← hbeq.2.2.2.2.2.2.2.2.2, ← hbeq2.2.2.2.2.2.2.2.2.2]⟩

/-! ### Strict Dominance of Card Wastes (4 Concrete Machine-Checked Theorems on `FullExec` + `LegalEndTurn`) -/

/-- Helper: if `s₁` and `s₂` agree on all EOT-observable fields except `hand`, with `s₂.hand = s₁.hand.erase sp`
for some `sp ∈ s₁.hand`, then `StrictlyDominates (eotSummary I s₁) (eotSummary I s₂)`. -/
theorem strictlyDominates_of_hand_erase {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T}
    (hwf : WellFormedPos s₁)
    (hA : s₂.fAlive = s₁.fAlive) (hP : s₂.fPos = s₁.fPos)
    (hTy : s₂.fType = s₁.fType) (hDu : s₂.fDur = s₁.fDur)
    (hF : s₂.eFate = s₁.eFate) (hEP : s₂.ePos = s₁.ePos) (hED : s₂.eDur = s₁.eDur)
    (hTr : s₂.terrains = s₁.terrains) (hBl : s₂.blockades = s₁.blockades)
    (hDr : s₂.oppManaDrains = s₁.oppManaDrains) (hWn : s₂.necroWin = s₁.necroWin)
    (hRe : s₂.reinf = s₁.reinf) (hSo : s₂.souls = s₁.souls)
    {sp : SpellId} (hsp : sp ∈ s₁.hand) (hHa : s₂.hand = s₁.hand.erase sp) :
    StrictlyDominates (eotSummary I s₁) (eotSummary I s₂) := by
  have hwf₂ : WellFormedPos s₂ := by
    refine ⟨by simpa [hA, hP] using hwf.1, by simpa [hF, hEP] using hwf.2.1,
            by simpa [hA, hP, hF, hEP] using hwf.2.2⟩
  have heq_same_hand : eotSummary I { s₂ with hand := s₁.hand } = eotSummary I s₁ := by
    apply eot_type_equiv_invariant I (s₁ := { s₂ with hand := s₁.hand }) hwf₂ hwf
    exact ⟨⟨Equiv.refl _, fun _ => by simp [hA], fun _ _ => ⟨hP ▸ rfl, hTy ▸ rfl, hDu ▸ rfl⟩⟩,
           hF, fun _ _ => ⟨hEP ▸ rfl, hED ▸ rfl⟩, hTr, hBl, hDr, hWn, rfl, hRe, hSo⟩
  have hboard : eotSummary I s₂ = { eotSummary I s₁ with hand := s₁.hand.erase sp } := by
    rw [← heq_same_hand]
    apply EndOfTurnSummary.ext <;> simp [eotSummary, endTurn, hHa]
  have hle : s₁.hand.erase sp ≤ s₁.hand := Multiset.erase_le sp s₁.hand
  have hnotle : ¬ s₁.hand ≤ s₁.hand.erase sp := by
    intro h
    have hc := Multiset.le_iff_count.mp h sp
    rw [Multiset.count_erase_self] at hc
    have hpos : 0 < s₁.hand.count sp := Multiset.count_pos.mpr hsp
    omega
  rw [hboard]
  refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hle, le_rfl, le_rfl⟩, ?_⟩
  intro hdom
  exact hnotle hdom.2.2.2.2.2.2.2.2.1

/-- **Waste 1 (`strict_dom_unused_mana_well`)**: On ANY reachable legal end-of-turn state `s`
(`FullExec I (initSt I) T s`, `LegalEndTurn s`: `0 ≤ s.mana`), appending an unused `.castManaWell`
produces another legal end-of-turn state (`LegalEndTurn (apply I s .castManaWell)`) that is
**strictly dominated** by stopping at `s` (keeping `mana_well` in hand). -/
theorem strict_dom_unused_mana_well {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {T_acts : List (FullAct U E S H T)} {s : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s)
    (hwf : WellFormedPos s) (hlegal : LegalEndTurn s)
    (hen : enabled I s .castManaWell) (hnorep : s.repeatActive = false) :
    FullExec I (initSt I) (T_acts ++ [.castManaWell]) (apply I s .castManaWell) ∧
    LegalEndTurn (apply I s .castManaWell) ∧
    StrictlyDominates (eotSummary I s) (eotSummary I (apply I s .castManaWell)) := by
  have hrep : (s.repeatActive && !SpellId.mana_well.isDuration) = false := by simp [hnorep]
  refine ⟨fullExec_append hexec (.cons hen (.nil _)), ?_,
          strictlyDominates_of_hand_erase I hwf rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
            hen.1 (by simp [apply, chargeSpell, hrep])⟩
  unfold LegalEndTurn at hlegal ⊢
  simp only [apply, chargeSpell, SpellId.isCantrip, SpellId.manaCost, add_zero, Nat.cast_zero,
    Bool.false_eq_true, ↓reduceIte]
  split_ifs <;> omega

/-- **Waste 2 (`strict_dom_unnecessary_discard`)**: On ANY reachable legal end-of-turn state `s`
where mana is ALREADY settled (`LegalEndTurn s`: `0 ≤ s.mana`), appending a voluntary non-cantrip
`.discard sp` produces a legal end-of-turn state that is **strictly dominated** by stopping at `s`! -/
theorem strict_dom_unnecessary_discard {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {T_acts : List (FullAct U E S H T)} {s : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s)
    (hwf : WellFormedPos s) (hlegal : LegalEndTurn s)
    (sp : SpellId) (hen : enabled I s (.discard sp)) :
    FullExec I (initSt I) (T_acts ++ [.discard sp]) (apply I s (.discard sp)) ∧
    LegalEndTurn (apply I s (.discard sp)) ∧
    StrictlyDominates (eotSummary I s) (eotSummary I (apply I s (.discard sp))) := by
  refine ⟨fullExec_append hexec (.cons hen (.nil _)), ?_,
          strictlyDominates_of_hand_erase I hwf rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
            hen.1 rfl⟩
  unfold LegalEndTurn at hlegal ⊢
  simp only [apply]; omega

/-- **Waste 3 (`strict_dom_redundant_binary_dur`)**: On ANY reachable legal end-of-turn state `s`
(`LegalEndTurn s`), appending a duplicate binary duration `.castPersistent w` on a minion that
already has `persistent = true` produces a legal end-of-turn state that is **strictly dominated**
by stopping at `s`! -/
theorem strict_dom_redundant_binary_dur {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {T_acts : List (FullAct U E S H T)} {s : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s)
    (hwf : WellFormedPos s) (hlegal : LegalEndTurn s) (w : FUnit U S)
    (halready : (s.fDur w).persistent = true) (hen : enabled I s (.castPersistent w)) :
    FullExec I (initSt I) (T_acts ++ [.castPersistent w]) (apply I s (.castPersistent w)) ∧
    LegalEndTurn (apply I s (.castPersistent w)) ∧
    StrictlyDominates (eotSummary I s) (eotSummary I (apply I s (.castPersistent w))) := by
  have hdur_eq : Function.update s.fDur w { s.fDur w with persistent := true } = s.fDur := by
    funext w'
    by_cases hEq : w' = w
    · subst hEq; simp only [Function.update_self]; cases hd : s.fDur w'; simp_all
    · simp [Function.update_of_ne hEq]
  refine ⟨fullExec_append hexec (.cons hen (.nil _)), ?_,
          strictlyDominates_of_hand_erase I hwf rfl rfl rfl hdur_eq rfl rfl rfl rfl rfl rfl rfl rfl rfl
            hen.2.2.1 (by simp [apply, chargeSpell, SpellId.isDuration])⟩
  unfold LegalEndTurn at hlegal ⊢
  simp only [apply, chargeSpell, SpellId.isCantrip, SpellId.manaCost, add_zero, Nat.cast_zero,
    Bool.false_eq_true, ↓reduceIte]
  split_ifs <;> omega

/-- **Waste 4 (`strict_dom_unexploited_keep_chip`)**: On ANY reachable legal end-of-turn state `s`
(`LegalEndTurn s`), spending `fester` to deal non-lethal chip damage (`s.eDmg e + 1 < I.eHp e`)
to a surviving `Keep` enemy without exploiting it for removal, displacement, or `impending_doom`
is **strictly dominated** by stopping at `s` because `end_turn` heals `eDmg` to `0`! -/
theorem strict_dom_unexploited_keep_chip {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {T_acts : List (FullAct U E S H T)} {s : FullTurnSt U E S H T}
    (hexec : FullExec I (initSt I) T_acts s)
    (hwf : WellFormedPos s) (_hlegal : LegalEndTurn s) (e : E)
    (hnonlethal : s.eDmg e + 1 < I.eHp e)
    (hen : enabled I s (.castFester e)) (hnorep : s.repeatActive = false)
    (hlegal' : LegalEndTurn (apply I s (.castFester e))) :
    FullExec I (initSt I) (T_acts ++ [.castFester e]) (apply I s (.castFester e)) ∧
    LegalEndTurn (apply I s (.castFester e)) ∧
    StrictlyDominates (eotSummary I s) (eotSummary I (apply I s (.castFester e))) := by
  have hrep : (s.repeatActive && !SpellId.fester.isDuration) = false := by simp [hnorep]
  have hnotge : ¬ I.eHp e ≤ s.eDmg e + 1 := by omega
  refine ⟨fullExec_append hexec (.cons hen (.nil _)), hlegal',
          strictlyDominates_of_hand_erase I hwf
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            (by simp [apply, applyDirectDmg, chargeSpell, hnotge])
            hen.2.2.2.1 (by simp [apply, applyDirectDmg, chargeSpell, hrep, hnotge])⟩

/-! ## Section 7: 6-Stage T2 Pipeline (`Pipeline6`) & Theorem 5 (`pipeline_6stage_dominance_complete`) -/

/-! ### Pass 1: Defer ALL Voluntary Non-Cantrip Discards to Stage 6 (`CardSettlement`) -/

/-- Whether an action is a voluntary non-cantrip discard (`.discard sp`, `game.py:7943-7947`). -/
def IsDiscardAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .discard _ => True
  | _ => False

/-- Relation tracking deferred non-cantrip discards `D : Multiset SpellId`: `s_def` and `s_orig`
have 100% identical board/unit/spell-flag state, `s_def.hand = s_orig.hand + D`,
`s_orig.mana = s_def.mana + D.card` (preserving `Φ` identically!), and every `sp ∈ D` is
non-cantrip (`sp.isCantrip = false`). -/
def DeferredDiscRel {U E S H T : Type}
    (s_def s_orig : FullTurnSt U E S H T) (D : Multiset SpellId) : Prop :=
  s_orig = { s_def with hand := s_orig.hand, mana := s_orig.mana } ∧
  s_def.hand = s_orig.hand + D ∧
  s_orig.mana = s_def.mana + (D.card : ℤ) ∧
  ∀ sp ∈ D, sp.isCantrip = false

theorem deferredDiscRel_canPaySpell {U E S H T : Type}
    {s_def s_orig : FullTurnSt U E S H T} {D : Multiset SpellId}
    (hrel : DeferredDiscRel s_def s_orig D) {sp : SpellId} {w : ℕ}
    (hpay : canPaySpell s_orig sp w) :
    canPaySpell s_def sp w := by
  obtain ⟨hstruct, hhand, hmana, _⟩ := hrel
  obtain ⟨hmem, hphi⟩ := hpay
  have hinf : s_orig.infMana = s_def.infMana := by rw [hstruct]
  have hmem_def : sp ∈ s_def.hand := by rw [hhand]; exact Multiset.mem_add.mpr (Or.inl hmem)
  have hpos_orig : 1 ≤ s_orig.hand.card :=
    Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
  have hcard : s_def.hand.card = s_orig.hand.card + D.card := by rw [hhand, Multiset.card_add]
  refine ⟨hmem_def, ?_⟩
  rw [hinf] at hphi
  have hsub : ((s_def.hand.card - 1 : ℕ) : ℤ) = ((s_orig.hand.card - 1 : ℕ) : ℤ) + (D.card : ℤ) := by
    omega
  linarith

theorem deferredDiscRel_chargeSpell {U E S H T : Type}
    {s_def s_orig : FullTurnSt U E S H T} {D : Multiset SpellId}
    (hrel : DeferredDiscRel s_def s_orig D) {sp : SpellId} {w : ℕ}
    (hmem : sp ∈ s_orig.hand) :
    DeferredDiscRel (chargeSpell s_def sp w) (chargeSpell s_orig sp w) D := by
  obtain ⟨hstruct, hhand, hmana, hnc⟩ := hrel
  generalize hO_def : s_orig.hand = hO at hstruct hhand hmem
  generalize mO_def : s_orig.mana = mO at hstruct hmana
  clear hO_def mO_def
  subst hstruct
  refine ⟨rfl, ?_, ?_, hnc⟩
  · dsimp only [chargeSpell]
    split_ifs
    · exact hhand
    · rw [hhand]; exact Multiset.erase_add_left_pos D hmem
  · dsimp only [chargeSpell]
    rw [hmana]; ring

/-- Helper: general economy-transfer lemma! Whenever two states `s₁, s₂` agree on ALL non-economy
fields (`s₂ = { s₁ with hand := s₂.hand, mana := s₂.mana, infMana := s₂.infMana }`), ANY relation
`R : FullTurnSt → FullTurnSt → Prop` that lifts `canPaySpell` and is preserved by `chargeSpell`
and record-updates on non-economy fields automatically lifts ALL non-discard actions! -/
theorem econRel_step_general {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    (R : FullTurnSt U E S H T → FullTurnSt U E S H T → Prop)
    (hstruct_of : ∀ {s₁ s₂}, R s₁ s₂ →
      s₂ = { s₁ with hand := s₂.hand, mana := s₂.mana, infMana := s₂.infMana })
    (hR_of_econ : ∀ {s₁ s₂ s₁' s₂' : FullTurnSt U E S H T},
      R s₁ s₂ →
      s₂' = { s₁' with hand := s₂'.hand, mana := s₂'.mana, infMana := s₂'.infMana } →
      s₁'.hand = s₁.hand → s₁'.mana = s₁.mana → s₁'.infMana = s₁.infMana → s₁'.repeatActive = s₁.repeatActive →
      s₂'.hand = s₂.hand → s₂'.mana = s₂.mana → s₂'.infMana = s₂.infMana → s₂'.repeatActive = s₂.repeatActive →
      R s₁' s₂')
    {s₁ s₂ : FullTurnSt U E S H T} (hR : R s₁ s₂)
    {a : FullAct U E S H T} (hnd : ¬ IsDiscardAct a) (hnmw : a ≠ .castManaWell)
    (hpay_lift : ∀ {sp w}, sp ≠ .mana_well → sp ≠ .repeat → canPaySpell s₂ sp w →
      (apply I s₂ a).mana = (chargeSpell s₂ sp w).mana →
      (apply I s₂ a).hand = (chargeSpell s₂ sp w).hand →
      (apply I s₂ a).repeatActive = (chargeSpell s₂ sp w).repeatActive →
      canPaySpell s₁ sp w)
    (hcharge_R : ∀ {sp w}, sp ≠ .mana_well → sp ≠ .repeat → sp ∈ s₂.hand →
      R (chargeSpell s₁ sp w) (chargeSpell s₂ sp w))
    (hcastRep_lift : a = .castRepeat → canPaySpell s₂ .repeat 0 →
      canPaySpell s₁ .repeat 0 ∧
      R { chargeSpell s₁ .repeat 0 with repeatActive := true }
        { chargeSpell s₂ .repeat 0 with repeatActive := true })
    (hen : enabled I s₂ a) :
    enabled I s₁ a ∧ R (apply I s₁ a) (apply I s₂ a) := by
  have hna_ec : ∀ (sa : FullTurnSt U E S H T) u,
      (noteAction sa u).mana = sa.mana ∧ (noteAction sa u).hand = sa.hand ∧ (noteAction sa u).repeatActive = sa.repeatActive := by
    intro sa u; unfold noteAction; cases sa.lastMover <;> [exact ⟨rfl, rfl, rfl⟩; (dsimp only; split_ifs <;> exact ⟨rfl, rfl, rfl⟩)]
  have hkc_ec : ∀ (sa : FullTurnSt U E S H T) e,
      (applyKillCore I sa e).mana = sa.mana ∧ (applyKillCore I sa e).hand = sa.hand ∧ (applyKillCore I sa e).repeatActive = sa.repeatActive := by
    intro sa e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
  have hke_ec : ∀ (sa : FullTurnSt U E S H T) e,
      (applyKillEnemy I sa e).mana = sa.mana ∧ (applyKillEnemy I sa e).hand = sa.hand ∧ (applyKillEnemy I sa e).repeatActive = sa.repeatActive := by
    intro sa e; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_ec]
  have hdm_ec : ∀ (sa : FullTurnSt U E S H T) e d,
      (applyDirectDmg I sa e d).mana = sa.mana ∧ (applyDirectDmg I sa e d).hand = sa.hand ∧ (applyDirectDmg I sa e d).repeatActive = sa.repeatActive := by
    intro sa e d; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_ec]
  have hun_ec : ∀ (sa : FullTurnSt U E S H T) e p,
      (applyUnsummonEnemy I sa e p).mana = sa.mana ∧ (applyUnsummonEnemy I sa e p).hand = sa.hand ∧ (applyUnsummonEnemy I sa e p).repeatActive = sa.repeatActive := by
    intro sa e p; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_ec, hke_ec]
  have hcs_ec : ∀ (sa : FullTurnSt U E S H T) w e d isSt,
      (applyCombatStrike I sa w e d isSt).mana = sa.mana ∧ (applyCombatStrike I sa w e d isSt).hand = sa.hand ∧ (applyCombatStrike I sa w e d isSt).repeatActive = sa.repeatActive := by
    intro sa w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_ec, hdm_ec]
  have hna_R : ∀ {sa sb} (actor : FUnit U S), R sa sb → R (noteAction sa actor) (noteAction sb actor) := by
    intro sa sb actor hRab
    have hs := hstruct_of hRab
    have h1 : noteAction sb actor = { noteAction sa actor with hand := (noteAction sb actor).hand, mana := (noteAction sb actor).mana, infMana := (noteAction sb actor).infMana } := by
      rw [noteAction_hand, noteAction_mana, noteAction_infMana]
      conv_lhs => rw [hs]
      cases hlm : sa.lastMover with
      | none => simp only [noteAction, hlm]
      | some prev => simp only [noteAction, hlm]; split_ifs <;> simp [hlm]
    exact hR_of_econ hRab h1 (noteAction_hand sa actor) (noteAction_mana sa actor) (noteAction_infMana sa actor)
      (noteAction_repeatActive sa actor) (noteAction_hand sb actor) (noteAction_mana sb actor)
      (noteAction_infMana sb actor) (noteAction_repeatActive sb actor)
  have hkc_R : ∀ e {sa sb}, R sa sb → R (applyKillCore I sa e) (applyKillCore I sb e) := by
    intro e sa sb hRab
    have hs := hstruct_of hRab
    generalize sb.hand = hB, sb.mana = mB, sb.infMana = iB at hs
    subst hs; unfold applyKillCore; split_ifs <;> exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
  have hke_R : ∀ e {sa sb}, R sa sb → R (applyKillEnemy I sa e) (applyKillEnemy I sb e) := by
    intro e sa sb hRab
    have hs := hstruct_of hRab
    generalize sb.hand = hB, sb.mana = mB, sb.infMana = iB at hs
    subst hs; unfold applyKillEnemy; dsimp only; split_ifs
    · exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
    · exact hkc_R e (hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl)
    · exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
    · exact hkc_R e hRab
  have hdm_R : ∀ e d {sa sb}, R sa sb → R (applyDirectDmg I sa e d) (applyDirectDmg I sb e d) := by
    intro e d sa sb hRab
    have hs := hstruct_of hRab
    generalize sb.hand = hB, sb.mana = mB, sb.infMana = iB at hs
    subst hs; unfold applyDirectDmg; dsimp only; split_ifs
    · exact hke_R e (hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl)
    · exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
  have hun_R : ∀ e p {sa sb}, R sa sb → R (applyUnsummonEnemy I sa e p) (applyUnsummonEnemy I sb e p) := by
    intro e p sa sb hRab
    have hs := hstruct_of hRab
    generalize sb.hand = hB, sb.mana = mB, sb.infMana = iB at hs
    subst hs; unfold applyUnsummonEnemy; dsimp only; split_ifs
    · exact hdm_R e (max 1 p) hRab
    · exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
    · exact hke_R e (hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl)
    · exact hR_of_econ hRab rfl rfl rfl rfl rfl rfl rfl rfl rfl
  have hcs_R : ∀ w e dmg isSt {sa sb}, R sa sb → R (applyCombatStrike I sa w e dmg isSt) (applyCombatStrike I sb w e dmg isSt) := by
    intro w e dmg isSt sa sb hRab
    have hna := hna_R w hRab
    unfold applyCombatStrike; dsimp only
    generalize hA : noteAction sa w = sA at hna ⊢
    generalize hB : noteAction sb w = sB at hna ⊢
    clear hA hB
    have hs : sB = { sA with hand := sB.hand, mana := sB.mana, infMana := sB.infMana } := hstruct_of hna
    have h0 : R { sA with
        fAttacked := insert w sA.fAttacked
        fLastTarget := Function.update sA.fLastTarget w (some e)
        eCrit := if decide (0 < sA.eCrit e) then Function.update sA.eCrit e (sA.eCrit e - 1) else sA.eCrit }
      { sB with
        fAttacked := insert w sB.fAttacked
        fLastTarget := Function.update sB.fLastTarget w (some e)
        eCrit := if decide (0 < sB.eCrit e) then Function.update sB.eCrit e (sB.eCrit e - 1) else sB.eCrit } :=
      hR_of_econ hna (by conv_lhs => rw [hs]) rfl rfl rfl rfl rfl rfl rfl rfl
    have hcr : sB.eCrit e = sA.eCrit e := by rw [hs]
    have hab : sB.eAbsorb = sA.eAbsorb := by rw [hs]
    have h1B : e ∈ sB.eAbsorb ↔ e ∈ sA.eAbsorb := by rw [hab]
    by_cases h1 : e ∈ sA.eAbsorb
    · simp only [h1, h1B, ↓reduceIte]
      exact hR_of_econ h0 (by conv_lhs => rw [hs]) rfl rfl rfl rfl rfl rfl rfl rfl
    · simp only [h1, h1B, ↓reduceIte]
      by_cases h2 : isSt = true
      · simp only [h2]
        have hc2 : (if decide (0 < sB.eCrit e) = true then (2 : ℕ) else 1) =
            (if decide (0 < sA.eCrit e) = true then 2 else 1) := by rw [hcr]
        rw [hc2]; exact hun_R e _ h0
      · simp only [h2]
        have hc2 : (if decide (0 < sB.eCrit e) = true then 2 * dmg else dmg) =
            (if decide (0 < sA.eCrit e) = true then 2 * dmg else dmg) := by rw [hcr]
        rw [hc2]; exact hdm_R e _ h0
  have hs := hstruct_of hR
  generalize h2_eq : s₂.hand = hB at hs hR hpay_lift hcharge_R hcastRep_lift hen
  generalize m2_eq : s₂.mana = mB at hs hR hpay_lift hcharge_R hcastRep_lift hen
  generalize i2_eq : s₂.infMana = iB at hs hR hpay_lift hcharge_R hcastRep_lift hen
  clear h2_eq m2_eq i2_eq
  subst hs
  cases a with
  | discard _ => exact absurd trivial hnd
  | castManaWell => exact absurd rfl hnmw
  | move w _ _ =>
    refine ⟨hen, ?_⟩
    have hna := hna_R w hR
    simp only [apply]
    exact hR_of_econ hna (by conv_lhs => rw [hstruct_of hna]) rfl rfl rfl rfl rfl rfl rfl rfl
  | moveCycle _ _ => exact ⟨hen, hR_of_econ hR rfl rfl rfl rfl rfl rfl rfl rfl rfl⟩
  | attack w e fa =>
    refine ⟨hen, ?_⟩; simp only [apply]
    have hfs : fStats I { s₁ with hand := hB, mana := mB, infMana := iB } w = fStats I s₁ w := rfl
    rw [hfs]
    by_cases hst : 0 < (fStats I s₁ w).starCount
    · simp only [hst, ↓reduceIte]
      exact hcs_R w e 1 true (hR_of_econ hR rfl rfl rfl rfl rfl rfl rfl rfl rfl)
    · simp only [hst, ↓reduceIte]
      by_cases hfl : (fStats I s₁ w).flurry = true
      · simp only [hfl]
        exact hcs_R w e fa false (hR_of_econ hR rfl rfl rfl rfl rfl rfl rfl rfl rfl)
      · simp only [hfl]
        exact hcs_R w e (fStats I s₁ w).attack false hR
  | exile _ => exact ⟨hen, hR_of_econ hR rfl rfl rfl rfl rfl rfl rfl rfl rfl⟩
  | spawnUnit _ _ _ anc =>
    refine ⟨hen, ?_⟩
    have hna := hna_R anc hR
    have hfs : fStats I (noteAction { s₁ with hand := hB, mana := mB, infMana := iB } anc) anc =
        fStats I (noteAction s₁ anc) anc := by rw [hstruct_of hna]; rfl
    simp only [apply]
    exact hR_of_econ hna (by conv_lhs => rw [hfs, hstruct_of hna]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castFester e =>
    have hec := hdm_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .fester (I.typeStats (I.eType e)).ward) e 1
    exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hpay_lift (by decide) (by decide) hen.2.2.2 hec.1 hec.2.1 hec.2.2⟩,
           hdm_R e 1 (hcharge_R (by decide) (by decide) hen.2.2.2.1)⟩
  | castDismember e =>
    have hec := hdm_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .dismember (I.typeStats (I.eType e)).ward) e 3
    exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hpay_lift (by decide) (by decide) hen.2.2.2 hec.1 hec.2.1 hec.2.2⟩,
           hdm_R e 3 (hcharge_R (by decide) (by decide) hen.2.2.2.1)⟩
  | castUnsummon e =>
    have hec := hun_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .unsummon (I.typeStats (I.eType e)).ward) e 1
    exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hpay_lift (by decide) (by decide) hen.2.2.2 hec.1 hec.2.1 hec.2.2⟩,
           hun_R e 1 (hcharge_R (by decide) (by decide) hen.2.2.2.1)⟩
  | castCriticalHit e =>
    have hc := hcharge_R (sp := .critical_hit) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castCleave w e =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := hen
    have hec := hcs_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .cleave (I.typeStats (I.eType e)).ward) w e 1 false
    exact ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩,
           hcs_R w e 1 false (hcharge_R (by decide) (by decide) hpay.1)⟩
  | castSunder w e =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := hen
    have hec := hcs_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .sunder (I.typeStats (I.eType e)).ward) w e 2 false
    exact ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩,
           hcs_R w e 2 false (hcharge_R (by decide) (by decide) hpay.1)⟩
  | castIntoTheVoid w e =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := hen
    have hec := hcs_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .into_the_void (I.typeStats (I.eType e)).ward) w e 1 true
    exact ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩,
           hcs_R w e 1 true (hcharge_R (by decide) (by decide) hpay.1)⟩
  | castUnholyMight w e =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := hen
    have hec := hcs_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .unholy_might (I.typeStats (I.eType e)).ward) w e 1 true
    exact ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩,
           hcs_R w e 1 true (hcharge_R (by decide) (by decide) hpay.1)⟩
  | castStumble e _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := hen
    have hc := hcharge_R (sp := .stumble) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castDoubleStumble e _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := hen
    have hc := hcharge_R (sp := .double_stumble) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castForceBack e _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := hen
    have hc := hcharge_R (sp := .force_back) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castWildCardDmg e =>
    have hec := hdm_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .wild_card (I.typeStats (I.eType e)).ward) e 1
    exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hpay_lift (by decide) (by decide) hen.2.2.2 hec.1 hec.2.1 hec.2.2⟩,
           hdm_R e 1 (hcharge_R (by decide) (by decide) hen.2.2.2.1)⟩
  | castWildCardUnsummon e =>
    have hec := hun_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .wild_card (I.typeStats (I.eType e)).ward) e 1
    exact ⟨⟨hen.1, hen.2.1, hen.2.2.1, hpay_lift (by decide) (by decide) hen.2.2.2 hec.1 hec.2.1 hec.2.2⟩,
           hun_R e 1 (hcharge_R (by decide) (by decide) hen.2.2.2.1)⟩
  | castWildCardMove e _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := hen
    have hc := hcharge_R (sp := .wild_card) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castTrap e h =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hc := hcharge_R (sp := .trap) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    have hec_t : (apply I { s₁ with hand := hB, mana := mB, infMana := iB } (.castTrap e h)).mana =
        (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .trap (I.typeStats (I.eType e)).ward).mana ∧
        (apply I { s₁ with hand := hB, mana := mB, infMana := iB } (.castTrap e h)).hand =
        (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .trap (I.typeStats (I.eType e)).ward).hand ∧
        (apply I { s₁ with hand := hB, mana := mB, infMana := iB } (.castTrap e h)).repeatActive =
        (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .trap (I.typeStats (I.eType e)).ward).repeatActive := by
      simp only [apply]; split_ifs <;> exact hdm_ec _ e 1
    refine ⟨⟨h1, h2, h3, h4, hpay_lift (by decide) (by decide) hpay hec_t.1 hec_t.2.1 hec_t.2.2⟩, ?_⟩
    simp only [apply]
    by_cases hlt : s₁.eDmg e + 1 < I.eHp e
    · have hlt1 : (chargeSpell s₁ .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := hlt
      have hlt2 : (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := hlt
      simp only [hlt1, hlt2, ↓reduceIte]
      have hd := hdm_R e 1 hc
      exact hR_of_econ hd (by conv_lhs => rw [hstruct_of hd]) rfl rfl rfl rfl rfl rfl rfl rfl
    · have hlt1 : ¬ (chargeSpell s₁ .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := hlt
      have hlt2 : ¬ (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e := hlt
      simp only [hlt1, hlt2, ↓reduceIte]; exact hdm_R e 1 hc
  | castImpendingDoom e =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hc := hcharge_R (sp := .impending_doom) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castNormalize _ =>
    have hc := hcharge_R (sp := .normalize) (w := 0) (by decide) (by decide) hen.1
    refine ⟨hpay_lift (by decide) (by decide) hen rfl rfl rfl, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castTerrain τ anc _ =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hne1 : τ.spellId ≠ .mana_well := by cases τ <;> decide
    have hne2 : τ.spellId ≠ .repeat := by cases τ <;> decide
    have hna := hna_R anc (hcharge_R (sp := τ.spellId) (w := 0) hne1 hne2 hpay.1)
    have hec := hna_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } τ.spellId 0) anc
    refine ⟨⟨h1, h2, h3, h4, hpay_lift hne1 hne2 hpay hec.1 hec.2.1 hec.2.2⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hna (by conv_lhs => rw [hstruct_of hna]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castTerraformFriendly _ anc _ =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hna := hna_R anc (hcharge_R (sp := .terraform) (w := 0) (by decide) (by decide) hpay.1)
    have hec := hna_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .terraform 0) anc
    refine ⟨⟨h1, h2, h3, h4, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hna (by conv_lhs => rw [hstruct_of hna]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castTerraformEnemy _ anc _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .terraform) (w := (I.typeStats (I.eType anc)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castReposition _ _ =>
    obtain ⟨h1, h2, h3, h4, h5, hpay⟩ := hen
    have hc := hcharge_R (sp := .reposition) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castPortal _ _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, hpay⟩ := hen
    have hc := hcharge_R (sp := .portal) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, h7, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castRetreat _ _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := hen
    have hc := hcharge_R (sp := .retreat) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, h6, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castSpawnGrant _ =>
    have hc := hcharge_R (sp := .spawn) (w := 0) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castLesserSpawn _ =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hc := hcharge_R (sp := .lesser_spawn) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castFarspawn _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .farspawn) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castRaiseZombie anc _ _ =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, hpay⟩ := hen
    have hna := hna_R anc (hcharge_R (sp := .raise_zombie) (w := 0) (by decide) (by decide) hpay.1)
    have hec := hna_ec (chargeSpell { s₁ with hand := hB, mana := mB, infMana := iB } .raise_zombie 0) anc
    refine ⟨⟨h1, h2, h3, h4, h5, h6, h7, hpay_lift (by decide) (by decide) hpay hec.1 hec.2.1 hec.2.2⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hna (by conv_lhs => rw [hstruct_of hna]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castShield _ =>
    have hc := hcharge_R (sp := .shield) (w := 0) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castProtection _ =>
    have hc := hcharge_R (sp := .protection) (w := 0) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castPersistent _ =>
    have hc := hcharge_R (sp := .persistent) (w := 0) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castWeaken e =>
    have hc := hcharge_R (sp := .weaken) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castNerf e =>
    have hc := hcharge_R (sp := .nerf) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castRayOfEnfeeblement e =>
    have hc := hcharge_R (sp := .ray_of_enfeeblement) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castFreezeRay e =>
    have hc := hcharge_R (sp := .freeze_ray) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castLumbering e =>
    have hc := hcharge_R (sp := .lumbering) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castShackle e =>
    have hc := hcharge_R (sp := .shackle) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hen.2.2.1
    refine ⟨⟨hen.1, hen.2.1, hpay_lift (by decide) (by decide) hen.2.2 rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castWingClip e =>
    obtain ⟨h1, h2, h3, h4, hpay⟩ := hen
    have hc := hcharge_R (sp := .wing_clip) (w := (I.typeStats (I.eType e)).ward) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castDrain =>
    have hc := hcharge_R (sp := .drain) (w := 0) (by decide) (by decide) hen.1
    refine ⟨hpay_lift (by decide) (by decide) hen rfl rfl rfl, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castTaunt _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .taunt) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castSticky _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .sticky) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castAbsorb _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .absorb) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castUndying _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .undying) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castSoulCatcher _ =>
    obtain ⟨h1, h2, h3, hpay⟩ := hen
    have hc := hcharge_R (sp := .soul_catcher) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castBlockade _ _ =>
    obtain ⟨h1, h2, h3, h4, h5, hpay⟩ := hen
    have hc := hcharge_R (sp := .blockade) (w := 0) (by decide) (by decide) hpay.1
    refine ⟨⟨h1, h2, h3, h4, h5, hpay_lift (by decide) (by decide) hpay rfl rfl rfl⟩, ?_⟩
    simp only [apply]; exact hR_of_econ hc (by conv_lhs => rw [hstruct_of hc]) rfl rfl rfl rfl rfl rfl rfl rfl
  | castRepeat => exact hcastRep_lift rfl hen

theorem deferredDiscRel_step {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s_def s_orig : FullTurnSt U E S H T} {D : Multiset SpellId}
    (hrel : DeferredDiscRel s_def s_orig D)
    {a : FullAct U E S H T} (hnd : ¬ IsDiscardAct a)
    (hen : enabled I s_orig a) :
    enabled I s_def a ∧ DeferredDiscRel (apply I s_def a) (apply I s_orig a) D := by
  by_cases hmw : a = .castManaWell
  · subst hmw
    have hc := deferredDiscRel_chargeSpell hrel (sp := .mana_well) (w := 0) hen.1
    refine ⟨deferredDiscRel_canPaySpell hrel hen, ?_⟩
    obtain ⟨hs, hh, hm, hnc⟩ := hc
    generalize (chargeSpell s_orig .mana_well 0).hand = hO, (chargeSpell s_orig .mana_well 0).mana = mO at hs hh hm
    simp only [apply]; rw [hs]; exact ⟨rfl, hh, hm, hnc⟩
  · exact econRel_step_general I (fun sa sb => DeferredDiscRel sa sb D)
      (fun h => by obtain ⟨hs, _, _, _⟩ := h; rw [hs])
      (fun {s₁ s₂ s₁' s₂'} h hst h1h h1m h1i _ h2h h2m h2i _ => by
        obtain ⟨hs, hh, hm, hnc⟩ := h
        have hi : s₂'.infMana = s₁'.infMana := by rw [h2i, h1i, hs]
        exact ⟨by rw [hst, hi], by rw [h1h, h2h, hh], by rw [h2m, h1m, hm], hnc⟩)
      hrel hnd hmw
      (fun _ _ hp _ _ _ => deferredDiscRel_canPaySpell hrel hp)
      (fun _ _ hm => deferredDiscRel_chargeSpell hrel hm)
      (fun _ hp => by
        have hc := deferredDiscRel_chargeSpell hrel (sp := .repeat) (w := 0) hp.1
        obtain ⟨hs, hh, hm, hnc⟩ := hc
        generalize (chargeSpell s_orig .repeat 0).hand = hO, (chargeSpell s_orig .repeat 0).mana = mO at hs hh hm
        exact ⟨deferredDiscRel_canPaySpell hrel hp, by rw [hs]; exact ⟨rfl, hh, hm, hnc⟩⟩)
      hen

/-- **Pass 1 (`defer_discards_and_settle_dominates`)**:
For ANY legal 46-spell operational turn `FullExec I s₀ acts s_end` with `LegalEndTurn s_end`,
there exists a legal operational turn `nonDisc ++ ds.map .discard` using ONLY genuine non-cantrip
`.discard` actions (`game.py:7943-7947`, ZERO fictitious `settleDebt`!) such that:
1. `nonDisc` contains ZERO `.discard` actions;
2. `∀ sp ∈ ds, sp.isCantrip = false` and `ds.length = Int.toNat (-s_mid.mana)` (strictly minimal!);
3. `LegalEndTurn s_end'` (`0 ≤ s_end'.mana`) AND `Dominates (eotSummary I s_end') (eotSummary I s_end)`! -/
theorem defer_discards_and_settle_dominates {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s₀ s_end : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hexec : FullExec I s₀ acts s_end) (hlegal : LegalEndTurn s_end) :
    ∃ (nonDisc : List (FullAct U E S H T)) (ds : List SpellId) (s_mid s_end' : FullTurnSt U E S H T),
      (∀ a ∈ nonDisc, ¬ IsDiscardAct a) ∧
      (∀ sp ∈ ds, sp.isCantrip = false) ∧
      ds.length = Int.toNat (-s_mid.mana) ∧
      FullExec I s₀ nonDisc s_mid ∧
      FullExec I s_mid (ds.map FullAct.discard) s_end' ∧
      LegalEndTurn s_end' ∧
      Dominates (eotSummary I s_end') (eotSummary I s_end) := by
  suffices hgen : ∀ {s_orig s_e : FullTurnSt U E S H T} {ts : List (FullAct U E S H T)},
      FullExec I s_orig ts s_e → LegalEndTurn s_e →
      ∀ (s_def : FullTurnSt U E S H T) (D : Multiset SpellId),
        DeferredDiscRel s_def s_orig D →
        ∃ (nonDisc : List (FullAct U E S H T)) (ds : List SpellId) (s_mid s_end' : FullTurnSt U E S H T),
          (∀ a ∈ nonDisc, ¬ IsDiscardAct a) ∧
          (∀ sp ∈ ds, sp.isCantrip = false) ∧
          ds.length = Int.toNat (-s_mid.mana) ∧
          FullExec I s_def nonDisc s_mid ∧
          FullExec I s_mid (ds.map FullAct.discard) s_end' ∧
          LegalEndTurn s_end' ∧
          Dominates (eotSummary I s_end') (eotSummary I s_e) by
    exact hgen hexec hlegal s₀ 0 ⟨rfl, by simp, by simp, by simp⟩
  intro s_orig s_e ts hts hleg
  induction hts with
  | nil s =>
    intro s_def D hrel
    let k : ℕ := Int.toNat (-s_def.mana)
    let ds : List SpellId := D.toList.take k
    have hk_le : k ≤ D.card := by
      have hm : 0 ≤ s_def.mana + (D.card : ℤ) := by rw [← hrel.2.2.1]; exact hleg
      omega
    have hds_len : ds.length = k := by simp [ds, List.length_take, Nat.min_eq_left hk_le]
    have hds_le_D : (ds : Multiset SpellId) ≤ D := by
      have h1 : List.Sublist ds D.toList := List.take_sublist _ _
      simpa using (Multiset.coe_le.mpr h1.subperm : ((ds : List SpellId) : Multiset SpellId) ≤ ((D.toList : List SpellId) : Multiset SpellId))
    have hds_nc : ∀ sp ∈ ds, sp.isCantrip = false := fun sp hsp =>
      hrel.2.2.2 sp (Multiset.mem_toList.mp (List.mem_of_mem_take hsp))
    have hds_le_hand : (ds : Multiset SpellId) ≤ s_def.hand := by
      rw [hrel.2.1]; exact le_trans hds_le_D (Multiset.le_add_left D s.hand)
    obtain ⟨s_end', hdisc_exec, hs_end'⟩ := exec_discard_list I ds s_def hds_le_hand hds_nc
    have hleg' : LegalEndTurn s_end' := by
      unfold LegalEndTurn; rw [hs_end']; dsimp only; rw [hds_len]; omega
    have hhand_dom : s.hand ≤ s_end'.hand := by
      rw [hs_end']; dsimp only; rw [hrel.2.1]
      exact Multiset.le_iff_count.mpr fun sp => by
        simp only [Multiset.count_sub, Multiset.count_add]
        have hc := Multiset.le_iff_count.mp hds_le_D sp; omega
    have hboard_eq : { s_end' with hand := s.hand, mana := s.mana } = s := by
      rw [hs_end']; dsimp only; exact hrel.1.symm
    have heot_same : eotSummary I { s_end' with hand := s.hand, mana := s.mana } = eotSummary I s :=
      congrArg (eotSummary I) hboard_eq
    have hdom : Dominates (eotSummary I s_end') (eotSummary I s) := by
      rw [← heot_same]
      refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, le_rfl, le_rfl⟩
      simpa [eotSummary, endTurn] using hhand_dom
    exact ⟨[], ds, s_def, s_end', by simp, hds_nc, hds_len, .nil s_def, hdisc_exec, hleg', hdom⟩
  | @cons s₁ s₂ a rest hen _ ih =>
    intro s_def D hrel
    by_cases hdisc : IsDiscardAct a
    · cases a with
      | discard sp =>
        have hmem : sp ∈ s₁.hand := hen.1
        have hnc_sp : sp.isCantrip = false := hen.2
        have hrel' : DeferredDiscRel s_def (apply I s₁ (.discard sp)) (sp ::ₘ D) := by
          obtain ⟨hs, hh, hm, hnc⟩ := hrel
          refine ⟨?_, ?_, ?_, ?_⟩
          · simp only [apply]; rw [hs]
          · simp only [apply, hh]
            rw [Multiset.add_cons, ← Multiset.cons_add, Multiset.cons_erase hmem]
          · simp only [apply, hm, Multiset.card_cons, Nat.cast_add, Nat.cast_one]; ring
          · intro x hx; rcases Multiset.mem_cons.mp hx with rfl | hx'; exact hnc_sp; exact hnc x hx'
        exact ih hleg s_def (sp ::ₘ D) hrel'
      | _ => simp [IsDiscardAct] at hdisc
    · obtain ⟨hen_def, hrel'⟩ := deferredDiscRel_step I hrel hdisc hen
      obtain ⟨nonDisc, ds, s_mid, s_end', hnd, hds_nc, hlen, hex1, hex2, hleg', hdom⟩ :=
        ih hleg (apply I s_def a) D hrel'
      exact ⟨a :: nonDisc, ds, s_mid, s_end',
             by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact hdisc; exact hnd x hx',
             hds_nc, hlen, .cons hen_def hex1, hex2, hleg', hdom⟩

/-! ### Pass 2: Hoist `mana_well` to Stage 0 (`t_pre`) & Eliminate All Redundant `mana_well`s -/

/-- Economy dominance relation `EconGeRel s_hi s_lo`: identical non-economy state,
`s_lo.hand ≤ s_hi.hand`, `s_lo.mana ≤ s_hi.mana`, and `s_lo.infMana = true → s_hi.infMana = true`. -/
def EconGeRel {U E S H T : Type} (s_hi s_lo : FullTurnSt U E S H T) : Prop :=
  s_lo = { s_hi with hand := s_lo.hand, mana := s_lo.mana, infMana := s_lo.infMana } ∧
  s_lo.hand ≤ s_hi.hand ∧
  s_lo.mana ≤ s_hi.mana ∧
  (s_lo.infMana = true → s_hi.infMana = true)

theorem econGeRel_canPaySpell {U E S H T : Type} {s_hi s_lo : FullTurnSt U E S H T}
    (h : EconGeRel s_hi s_lo) {sp : SpellId} {w : ℕ} (hpay : canPaySpell s_lo sp w) :
    canPaySpell s_hi sp w := by
  obtain ⟨_, hhand, hmana, hinf⟩ := h
  obtain ⟨hmem, hphi⟩ := hpay
  have hmem' : sp ∈ s_hi.hand := Multiset.subset_of_le hhand hmem
  have hcard : s_lo.hand.card ≤ s_hi.hand.card := Multiset.card_le_card hhand
  have hpos : 1 ≤ s_lo.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
  refine ⟨hmem', ?_⟩
  by_cases hi : s_lo.infMana = true
  · have hi' := hinf hi; simp only [hi, hi', ↓reduceIte] at hphi ⊢; omega
  · have hiF : s_lo.infMana = false := Bool.eq_false_iff.mpr hi
    simp only [hiF, Bool.false_eq_true, ↓reduceIte] at hphi
    split_ifs at hphi ⊢ <;> omega

theorem econGeRel_chargeSpell {U E S H T : Type} {s_hi s_lo : FullTurnSt U E S H T}
    (h : EconGeRel s_hi s_lo) {sp : SpellId} {w : ℕ} :
    EconGeRel (chargeSpell s_hi sp w) (chargeSpell s_lo sp w) := by
  obtain ⟨hs, hh, hm, hi⟩ := h
  generalize s_lo.hand = hL, s_lo.mana = mL, s_lo.infMana = iL at hs hh hm hi
  subst hs
  refine ⟨by simp [chargeSpell], ?_, ?_, hi⟩
  · dsimp only [chargeSpell]; split_ifs
    · exact hh
    · exact Multiset.erase_le_erase sp hh
  · dsimp only [chargeSpell]
    by_cases h1 : iL = true
    · have h2 := hi h1; simp only [h1, h2, ↓reduceIte]; omega
    · have h1F : iL = false := Bool.eq_false_iff.mpr h1
      simp only [h1F, Bool.false_eq_true, ↓reduceIte]; split_ifs <;> omega

theorem econGeRel_step {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s_hi s_lo : FullTurnSt U E S H T}
    (h : EconGeRel s_hi s_lo) {a : FullAct U E S H T} (hnd : ¬ IsDiscardAct a)
    (hen : enabled I s_lo a) :
    enabled I s_hi a ∧ EconGeRel (apply I s_hi a) (apply I s_lo a) := by
  by_cases hmw : a = .castManaWell
  · subst hmw
    have hc := econGeRel_chargeSpell h (sp := .mana_well) (w := 0)
    obtain ⟨hs, hh, hm, _⟩ := hc
    generalize (chargeSpell s_lo .mana_well 0).hand = hL, (chargeSpell s_lo .mana_well 0).mana = mL,
      (chargeSpell s_lo .mana_well 0).infMana = iL at hs hh hm
    refine ⟨econGeRel_canPaySpell h hen, ?_⟩
    simp only [apply]; rw [hs]; exact ⟨rfl, hh, hm, fun _ => rfl⟩
  · exact econRel_step_general I EconGeRel (fun x => x.1)
      (fun x hst h1h h1m h1i _ h2h h2m h2i _ =>
        ⟨hst, by rw [h1h, h2h]; exact x.2.1, by rw [h1m, h2m]; exact x.2.2.1,
         fun h1 => by rw [h1i]; rw [h2i] at h1; exact x.2.2.2 h1⟩)
      h hnd hmw
      (fun _ _ hp _ _ _ => econGeRel_canPaySpell h hp)
      (fun _ _ _ => econGeRel_chargeSpell h)
      (fun _ hp => by
        have hc := econGeRel_chargeSpell h (sp := .repeat) (w := 0)
        obtain ⟨hs, hh, hm, hi⟩ := hc
        generalize (chargeSpell s_lo .repeat 0).hand = hL, (chargeSpell s_lo .repeat 0).mana = mL,
          (chargeSpell s_lo .repeat 0).infMana = iL at hs hh hm hi
        exact ⟨econGeRel_canPaySpell h hp, by rw [hs]; exact ⟨rfl, hh, hm, hi⟩⟩)
      hen

/-- Helper: per-action lower bound on the drop of `phiEff` (strict `1` on `.castManaWell` and
on non-redundant `.castRepeat` when `infMana = false`). -/
def phiEffStepDrop {U E S H T : Type} (infM repA : Bool) : FullAct U E S H T → ℤ
  | .castManaWell => 1
  | .castRepeat => match infM, repA with | false, false => 1 | _, _ => 0
  | _ => 0

theorem phiEffStepDrop_nonneg {U E S H T : Type} (infM repA : Bool) (a : FullAct U E S H T) :
    0 ≤ phiEffStepDrop infM repA a := by
  cases a with
  | castManaWell => simp [phiEffStepDrop]
  | castRepeat => cases infM <;> cases repA <;> simp [phiEffStepDrop]
  | _ => simp [phiEffStepDrop]

/-- Helper: `phiEff` is monotonically non-increasing on every discard-free `FullAct` step,
and drops strictly by `1` on `.castManaWell` (and by `1` on non-redundant `.castRepeat` when `infMana = false`). -/
theorem phiEff_step_le {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s : FullTurnSt U E S H T} {a : FullAct U E S H T}
    (hnd : ¬ IsDiscardAct a) (hen : enabled I s a) :
    phiEff (apply I s a).mana (apply I s a).hand (apply I s a).repeatActive +
      phiEffStepDrop s.infMana s.repeatActive a ≤
    phiEff s.mana s.hand s.repeatActive := by
  have hch_le : ∀ sp w, sp ∈ s.hand → sp ≠ .repeat →
      phiEff (chargeSpell s sp w).mana (chargeSpell s sp w).hand (chargeSpell s sp w).repeatActive +
        (if sp.isCantrip = false then 1 else 0) ≤ phiEff s.mana s.hand s.repeatActive := by
    intro sp w hmem _
    have hcard : ((s.hand.erase sp).card : ℤ) + 1 = (s.hand.card : ℤ) := by
      exact_mod_cast Multiset.card_erase_add_one hmem
    unfold phiEff phi chargeSpell
    cases hrep : s.repeatActive <;> cases hdur : sp.isDuration <;> cases hcan : sp.isCantrip <;> cases hinf : s.infMana <;>
      simp only [Bool.false_and, Bool.true_and, Bool.not_false, Bool.not_true,
        Bool.false_eq_true, ↓reduceIte, reduceCtorEq] <;> omega
  have hna_econ : ∀ (sa : FullTurnSt U E S H T) (w : FUnit U S),
      (noteAction sa w).mana = sa.mana ∧ (noteAction sa w).hand = sa.hand ∧ (noteAction sa w).repeatActive = sa.repeatActive := by
    intro sa w; exact ⟨noteAction_mana sa w, noteAction_hand sa w, noteAction_repeatActive sa w⟩
  have hkc_e : ∀ (sa : FullTurnSt U E S H T) e,
      (applyKillCore I sa e).mana = sa.mana ∧ (applyKillCore I sa e).hand = sa.hand ∧ (applyKillCore I sa e).repeatActive = sa.repeatActive := by
    intro sa e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl, rfl⟩
  have hke_e : ∀ (sa : FullTurnSt U E S H T) e,
      (applyKillEnemy I sa e).mana = sa.mana ∧ (applyKillEnemy I sa e).hand = sa.hand ∧ (applyKillEnemy I sa e).repeatActive = sa.repeatActive := by
    intro sa e; unfold applyKillEnemy; dsimp only; split_ifs <;> try exact ⟨rfl, rfl, rfl⟩
    · exact hkc_e _ e
    · exact hkc_e _ e
  have hdm_e : ∀ (sa : FullTurnSt U E S H T) e d,
      (applyDirectDmg I sa e d).mana = sa.mana ∧ (applyDirectDmg I sa e d).hand = sa.hand ∧ (applyDirectDmg I sa e d).repeatActive = sa.repeatActive := by
    intro sa e d; unfold applyDirectDmg; dsimp only; split_ifs; exact hke_e _ e; exact ⟨rfl, rfl, rfl⟩
  have hun_e : ∀ (sa : FullTurnSt U E S H T) e p,
      (applyUnsummonEnemy I sa e p).mana = sa.mana ∧ (applyUnsummonEnemy I sa e p).hand = sa.hand ∧ (applyUnsummonEnemy I sa e p).repeatActive = sa.repeatActive := by
    intro sa e p; unfold applyUnsummonEnemy; dsimp only; split_ifs
    · exact hdm_e _ e _
    · exact ⟨rfl, rfl, rfl⟩
    · exact hke_e _ e
    · exact ⟨rfl, rfl, rfl⟩
  have hcs_e : ∀ (sa : FullTurnSt U E S H T) w e d isSt,
      (applyCombatStrike I sa w e d isSt).mana = sa.mana ∧ (applyCombatStrike I sa w e d isSt).hand = sa.hand ∧ (applyCombatStrike I sa w e d isSt).repeatActive = sa.repeatActive := by
    intro sa w e d isSt; unfold applyCombatStrike; dsimp only
    split_ifs <;> simp [hun_e, hdm_e]
  cases a with
  | discard _ => exact absurd trivial hnd
  | move w _ _ => simp [apply, phiEffStepDrop]
  | moveCycle _ _ => simp [apply, phiEffStepDrop]
  | attack w e fa =>
    simp only [apply, phiEffStepDrop, add_zero]; split_ifs <;> simp [hcs_e]
  | exile _ => simp [apply, phiEffStepDrop]
  | spawnUnit _ _ _ anc => simp [apply, phiEffStepDrop]
  | castManaWell =>
    have h1 := hch_le .mana_well 0 hen.1 (by decide)
    simpa [apply, phiEffStepDrop, SpellId.isCantrip] using h1
  | castRepeat =>
    have hcard : ((s.hand.erase .repeat).card : ℤ) + 1 = (s.hand.card : ℤ) := by
      exact_mod_cast Multiset.card_erase_add_one hen.1
    unfold phiEff phi; simp only [apply, phiEffStepDrop, chargeSpell, SpellId.isCantrip, SpellId.isDuration, SpellId.manaCost,
      add_zero, Bool.not_false, Bool.and_true, Bool.false_eq_true, ↓reduceIte]
    cases s.repeatActive <;> cases s.infMana <;>
      simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  | castFester e => have h := hch_le .fester (I.typeStats (I.eType e)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hdm_e, add_zero]; omega
  | castDismember e => have h := hch_le .dismember (I.typeStats (I.eType e)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hdm_e, add_zero]; omega
  | castUnsummon e => have h := hch_le .unsummon (I.typeStats (I.eType e)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hun_e, add_zero]; omega
  | castCriticalHit e => have h := hch_le .critical_hit (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castCleave _ e => have h := hch_le .cleave (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hcs_e, add_zero]; omega
  | castSunder _ e => have h := hch_le .sunder (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hcs_e, add_zero]; omega
  | castIntoTheVoid _ e => have h := hch_le .into_the_void (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hcs_e, add_zero]; omega
  | castUnholyMight _ e => have h := hch_le .unholy_might (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hcs_e, add_zero]; omega
  | castStumble e _ => have h := hch_le .stumble (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castDoubleStumble e _ => have h := hch_le .double_stumble (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castForceBack e _ => have h := hch_le .force_back (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castWildCardDmg e => have h := hch_le .wild_card (I.typeStats (I.eType e)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hdm_e, add_zero]; omega
  | castWildCardUnsummon e => have h := hch_le .wild_card (I.typeStats (I.eType e)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hun_e, add_zero]; omega
  | castWildCardMove e _ => have h := hch_le .wild_card (I.typeStats (I.eType e)).ward hen.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castTrap e _ =>
    have h := hch_le .trap (I.typeStats (I.eType e)).ward hen.2.2.2.2.1 (by decide)
    simp only [apply, phiEffStepDrop, add_zero]
    split_ifs <;> simp only [hdm_e] <;> omega
  | castImpendingDoom e => have h := hch_le .impending_doom (I.typeStats (I.eType e)).ward hen.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castNormalize _ => have h := hch_le .normalize 0 hen.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castTerrain τ anc _ => have h := hch_le τ.spellId 0 hen.2.2.2.2.1 (by cases τ <;> decide); simp only [apply, phiEffStepDrop, hna_econ, add_zero]; omega
  | castTerraformFriendly _ anc _ => have h := hch_le .terraform 0 hen.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hna_econ, add_zero]; omega
  | castTerraformEnemy _ anc _ => have h := hch_le .terraform (I.typeStats (I.eType anc)).ward hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castReposition _ _ => have h := hch_le .reposition 0 hen.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castPortal _ _ => have h := hch_le .portal 0 hen.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castRetreat _ _ => have h := hch_le .retreat 0 hen.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castSpawnGrant _ => have h := hch_le .spawn 0 hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castLesserSpawn _ => have h := hch_le .lesser_spawn 0 hen.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castFarspawn _ => have h := hch_le .farspawn 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castRaiseZombie anc _ _ => have h := hch_le .raise_zombie 0 hen.2.2.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, hna_econ, add_zero]; omega
  | castShield _ => have h := hch_le .shield 0 hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castProtection _ => have h := hch_le .protection 0 hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castPersistent _ => have h := hch_le .persistent 0 hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castWeaken e => have h := hch_le .weaken (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castNerf e => have h := hch_le .nerf (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castRayOfEnfeeblement e => have h := hch_le .ray_of_enfeeblement (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castFreezeRay e => have h := hch_le .freeze_ray (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castLumbering e => have h := hch_le .lumbering (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castShackle e => have h := hch_le .shackle (I.typeStats (I.eType e)).ward hen.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castWingClip e => have h := hch_le .wing_clip (I.typeStats (I.eType e)).ward hen.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castDrain => have h := hch_le .drain 0 hen.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castTaunt _ => have h := hch_le .taunt 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castSticky _ => have h := hch_le .sticky 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castAbsorb _ => have h := hch_le .absorb 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castUndying _ => have h := hch_le .undying 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castSoulCatcher _ => have h := hch_le .soul_catcher 0 hen.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega
  | castBlockade _ _ => have h := hch_le .blockade 0 hen.2.2.2.2.2.1 (by decide); simp only [apply, phiEffStepDrop, add_zero]; omega

/-- Whether an action does NOT consume `repeatActive` (board actions and Duration spells). -/
def ignoresRepeat {U E S H T : Type} : FullAct U E S H T → Bool
  | .move _ _ _ | .moveCycle _ _ | .attack _ _ _ | .exile _ | .spawnUnit _ _ _ _ | .discard _ => true
  | .castImpendingDoom _ | .castShield _ | .castProtection _ | .castPersistent _
  | .castWeaken _ | .castNerf _ | .castRayOfEnfeeblement _ | .castFreezeRay _
  | .castLumbering _ | .castShackle _ | .castWingClip _ | .castDrain
  | .castTaunt _ | .castSticky _ | .castAbsorb _ | .castUndying _ | .castSoulCatcher _
  | .castBlockade _ _ => true
  | _ => false

/-- Look ahead past `ignoresRepeat` actions and redundant `.castRepeat`s: returns `true` iff the
first non-repeat, non-duration spell cast is `.castManaWell` (or none exists). -/
def nextNonDurIsMW {U E S H T : Type} : List (FullAct U E S H T) → Bool
  | [] => false
  | a :: tl =>
      match a with
      | .castManaWell => true
      | .castRepeat => nextNonDurIsMW tl
      | _ => if ignoresRepeat a then nextNonDurIsMW tl else false

/-- Helper: every `ignoresRepeat a = true` action (`¬ IsDiscardAct a`, `a ≠ .castManaWell`) is
completely independent of `repeatActive` (both `enabled` and `apply` ignore and preserve `repeatActive`). -/
theorem ignoresRepeat_step_lift {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s_hi s_lo : FullTurnSt U E S H T}
    (hs : s_lo = { s_hi with hand := s_lo.hand, mana := s_lo.mana, infMana := s_lo.infMana, repeatActive := s_lo.repeatActive })
    (hh : s_lo.hand ≤ s_hi.hand) (hm : s_lo.mana ≤ s_hi.mana)
    (hi : s_lo.infMana = true → s_hi.infMana = true)
    {a : FullAct U E S H T} (hnd : ¬ IsDiscardAct a) (hign : ignoresRepeat a = true)
    (hen : enabled I s_lo a) :
    enabled I s_hi a ∧
    apply I s_lo a = { apply I s_hi a with
      hand := (apply I s_lo a).hand, mana := (apply I s_lo a).mana,
      infMana := (apply I s_lo a).infMana, repeatActive := (apply I s_lo a).repeatActive } ∧
    (apply I s_lo a).hand ≤ (apply I s_hi a).hand ∧
    (apply I s_lo a).mana ≤ (apply I s_hi a).mana ∧
    ((apply I s_lo a).infMana = true → (apply I s_hi a).infMana = true) ∧
    (apply I s_hi a).repeatActive = s_hi.repeatActive ∧
    (apply I s_lo a).repeatActive = s_lo.repeatActive := by
  -- Notice: changing `s_lo.repeatActive` to `s_hi.repeatActive` does NOT change `enabled` or `apply`
  -- on any `ignoresRepeat a = true` action!
  let s_mid : FullTurnSt U E S H T := { s_lo with repeatActive := s_hi.repeatActive }
  have hE : EconGeRel s_hi s_mid := by
    refine ⟨?_, hh, hm, hi⟩
    dsimp only [s_mid]; rw [hs]
  have hna_rep : ∀ (s : FullTurnSt U E S H T) (u : FUnit U S),
      noteAction { s with repeatActive := s_hi.repeatActive } u =
      { noteAction s u with repeatActive := s_hi.repeatActive } ∧
      (noteAction s u).repeatActive = s.repeatActive := by
    intro s u
    refine ⟨?_, noteAction_repeatActive s u⟩
    cases hlm : s.lastMover with
    | none => simp only [noteAction, hlm]
    | some prev => simp only [noteAction, hlm]; split_ifs <;> simp [hlm]
  have hkc_rep : ∀ (s : FullTurnSt U E S H T) e,
      applyKillCore I { s with repeatActive := s_hi.repeatActive } e =
      { applyKillCore I s e with repeatActive := s_hi.repeatActive } ∧
      (applyKillCore I s e).repeatActive = s.repeatActive := by
    intro s e; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl⟩
  have hke_rep : ∀ (s : FullTurnSt U E S H T) e,
      applyKillEnemy I { s with repeatActive := s_hi.repeatActive } e =
      { applyKillEnemy I s e with repeatActive := s_hi.repeatActive } ∧
      (applyKillEnemy I s e).repeatActive = s.repeatActive := by
    intro s e; unfold applyKillEnemy; dsimp only; split_ifs
    · exact ⟨rfl, rfl⟩
    · exact hkc_rep { s with eSoulCatcher := s.eSoulCatcher.erase e, eDur := Function.update s.eDur e { s.eDur e with impendingDoom := false } } e
    · exact ⟨rfl, rfl⟩
    · exact hkc_rep s e
  have hdm_rep : ∀ (s : FullTurnSt U E S H T) e d,
      applyDirectDmg I { s with repeatActive := s_hi.repeatActive } e d =
      { applyDirectDmg I s e d with repeatActive := s_hi.repeatActive } ∧
      (applyDirectDmg I s e d).repeatActive = s.repeatActive := by
    intro s e d; unfold applyDirectDmg; dsimp only; split_ifs
    · exact hke_rep { s with eDmg := Function.update s.eDmg e (s.eDmg e + d) } e
    · exact ⟨rfl, rfl⟩
  have hun_rep : ∀ (s : FullTurnSt U E S H T) e p,
      applyUnsummonEnemy I { s with repeatActive := s_hi.repeatActive } e p =
      { applyUnsummonEnemy I s e p with repeatActive := s_hi.repeatActive } ∧
      (applyUnsummonEnemy I s e p).repeatActive = s.repeatActive := by
    intro s e p; unfold applyUnsummonEnemy; dsimp only; split_ifs
    · exact hdm_rep s e (max 1 p)
    · exact ⟨rfl, rfl⟩
    · exact hke_rep { s with eDur := Function.update s.eDur e { s.eDur e with impendingDoom := false } } e
    · exact ⟨rfl, rfl⟩
  have hcs_rep : ∀ (s : FullTurnSt U E S H T) w e d isSt,
      applyCombatStrike I { s with repeatActive := s_hi.repeatActive } w e d isSt =
      { applyCombatStrike I s w e d isSt with repeatActive := s_hi.repeatActive } ∧
      (applyCombatStrike I s w e d isSt).repeatActive = s.repeatActive := by
    intro s w e d isSt; unfold applyCombatStrike; dsimp only
    rw [(hna_rep s w).1]
    have hna2 := (hna_rep s w).2
    generalize noteAction s w = sNA at hna2 ⊢
    by_cases h1 : e ∈ sNA.eAbsorb
    · simp only [h1, ↓reduceIte]; exact ⟨trivial, hna2⟩
    · simp only [h1, ↓reduceIte]
      by_cases h2 : isSt = true
      · simp only [h2]
        have hu := hun_rep { sNA with
          fAttacked := insert w sNA.fAttacked
          fLastTarget := Function.update sNA.fLastTarget w (some e)
          eCrit := if decide (0 < sNA.eCrit e) then Function.update sNA.eCrit e (sNA.eCrit e - 1) else sNA.eCrit } e
          (if decide (0 < sNA.eCrit e) = true then 2 else 1)
        exact ⟨hu.1, hu.2.trans hna2⟩
      · simp only [h2]
        have hd := hdm_rep { sNA with
          fAttacked := insert w sNA.fAttacked
          fLastTarget := Function.update sNA.fLastTarget w (some e)
          eCrit := if decide (0 < sNA.eCrit e) then Function.update sNA.eCrit e (sNA.eCrit e - 1) else sNA.eCrit } e
          (if decide (0 < sNA.eCrit e) = true then 2 * d else d)
        exact ⟨hd.1, hd.2.trans hna2⟩
  have hen_mid : enabled I s_mid a := by
    cases a <;> simp [ignoresRepeat] at hign <;> exact hen
  have happ_mid : apply I s_mid a = { apply I s_lo a with repeatActive := s_hi.repeatActive } ∧
      (apply I s_lo a).repeatActive = s_lo.repeatActive := by
    cases a with
    | discard _ => exact absurd trivial hnd
    | move w _ _ =>
      have h1 := hna_rep s_lo w
      exact ⟨by simp only [apply, s_mid, h1.1], h1.2⟩
    | moveCycle _ _ => exact ⟨rfl, rfl⟩
    | attack w e fa =>
      simp only [apply, s_mid]
      have hfs : fStats I { s_lo with repeatActive := s_hi.repeatActive } w = fStats I s_lo w := rfl
      rw [hfs]
      by_cases hst : 0 < (fStats I s_lo w).starCount
      · simp only [hst, ↓reduceIte]
        exact hcs_rep { s_lo with fStarRem := Function.update s_lo.fStarRem w (s_lo.fStarRem w - 1) } w e 1 true
      · simp only [hst, ↓reduceIte]
        by_cases hfl : (fStats I s_lo w).flurry = true
        · simp only [hfl]
          exact hcs_rep { s_lo with fFlurryRem := Function.update s_lo.fFlurryRem w (s_lo.fFlurryRem w - fa) } w e fa false
        · simp only [hfl]
          exact hcs_rep s_lo w e (fStats I s_lo w).attack false
    | exile _ => exact ⟨rfl, rfl⟩
    | spawnUnit _ _ _ anc =>
      have h1 := hna_rep s_lo anc
      have hfs : fStats I (noteAction s_mid anc) anc = fStats I (noteAction s_lo anc) anc := by rw [h1.1]; rfl
      exact ⟨by simp only [apply]; rw [hfs]; simp only [s_mid, h1.1], h1.2⟩
    | castImpendingDoom _ | castShield _ | castProtection _ | castPersistent _
    | castWeaken _ | castNerf _ | castRayOfEnfeeblement _ | castFreezeRay _
    | castLumbering _ | castShackle _ | castWingClip _ | castDrain
    | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ | castSoulCatcher _
    | castBlockade _ _ =>
      exact ⟨by simp [apply, s_mid, chargeSpell, SpellId.isDuration],
             by simp [apply, chargeSpell, SpellId.isDuration]⟩
    | _ => simp [ignoresRepeat] at hign
  obtain ⟨hen_hi, hE'⟩ := econGeRel_step I hE hnd hen_mid
  have hrep_hi : (apply I s_hi a).repeatActive = s_hi.repeatActive := by
    have h1 := congrArg FullTurnSt.repeatActive hE'.1
    rw [happ_mid.1] at h1; exact h1.symm
  refine ⟨hen_hi, ?_, ?_, ?_, ?_, hrep_hi, happ_mid.2⟩
  · have h1 := hE'.1; rw [happ_mid.1] at h1
    have h2 : apply I s_lo a = { { apply I s_lo a with repeatActive := s_hi.repeatActive } with repeatActive := (apply I s_lo a).repeatActive } := rfl
    rw [h2, h1]
  · have h1 := hE'.2.1; rw [happ_mid.1] at h1; exact h1
  · have h1 := hE'.2.2.1; rw [happ_mid.1] at h1; exact h1
  · have h1 := hE'.2.2.2; rw [happ_mid.1] at h1; exact h1

/-- Sub-lemma 2a (`strip_mana_well_when_infMana`): whenever `s.infMana = true`, EVERY
`.castManaWell` (and any `.castRepeat` whose sole non-duration target is `.castManaWell`)
is eliminated from a discard-free trace while preserving identical board state and weakly
dominating `(hand, mana)`! -/
theorem strip_mana_well_when_infMana {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) :
    ∀ {s_lo s_end : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)},
      FullExec I s_lo acts s_end →
      (∀ a ∈ acts, ¬ IsDiscardAct a) →
      s_lo.infMana = true →
      ∀ (s_hi : FullTurnSt U E S H T) (dropRep : Bool),
        (dropRep = false → EconGeRel s_hi s_lo ∧ (s_lo.repeatActive = true → nextNonDurIsMW acts = false)) →
        (dropRep = true →
          s_lo = { s_hi with hand := s_lo.hand, mana := s_lo.mana, infMana := s_lo.infMana, repeatActive := true } ∧
          s_hi.repeatActive = false ∧ s_hi.infMana = true ∧
          s_lo.hand ≤ s_hi.hand ∧ s_lo.mana ≤ s_hi.mana ∧ nextNonDurIsMW acts = true) →
        ∃ (acts' : List (FullAct U E S H T)) (s_end' : FullTurnSt U E S H T),
          FullExec I s_hi acts' s_end' ∧
          (∀ a ∈ acts', ¬ IsDiscardAct a ∧ a ≠ .castManaWell) ∧
          s_end = { s_end' with hand := s_end.hand, mana := s_end.mana, infMana := s_end.infMana, repeatActive := s_end.repeatActive } ∧
          s_end.hand ≤ s_end'.hand ∧
          s_end.mana ≤ s_end'.mana := by
  intro s_lo s_end acts hexec
  induction hexec with
  | nil s =>
    intro _ _ s_hi dropRep hF hT
    cases dropRep with
    | false =>
      obtain ⟨⟨hs, hh, hm, _⟩, _⟩ := hF rfl
      exact ⟨[], s_hi, .nil s_hi, by simp, by rw [hs], hh, hm⟩
    | true =>
      have h := hT rfl; simp [nextNonDurIsMW] at h
  | @cons s₁ s₂ a tl hen _ ih =>
    intro hnd hinf s_hi dropRep hF hT
    have ha_nd := hnd a List.mem_cons_self
    have htl_nd := fun x hx => hnd x (List.mem_cons_of_mem _ hx)
    have hinf1 : (apply I s₁ a).infMana = true := by
      have hkc_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').infMana = sb.infMana := by
        intro sb e'; unfold applyKillCore; split_ifs <;> rfl
      have hke_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').infMana = sb.infMana := by
        intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_i]
      have hdm_i : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').infMana = sb.infMana := by
        intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_i]
      have hun_i : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').infMana = sb.infMana := by
        intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_i, hke_i]
      have hcs_i : ∀ (sb : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb w e d isSt).infMana = sb.infMana := by
        intro sb w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_i, hdm_i]
      cases a <;> try (simp [apply, chargeSpell, hinf, hdm_i, hun_i, hcs_i]; done)
      · simp only [apply]; split_ifs <;> simp [hcs_i, hinf]
      · simp only [apply]; split_ifs <;> simp [hdm_i, chargeSpell, hinf]
    cases dropRep with
    | false =>
      obtain ⟨hE, hrep_nmw⟩ := hF rfl
      by_cases hmw : a = .castManaWell
      · subst hmw
        have hrepF : s₁.repeatActive = false := by
          by_contra hr; exact Bool.false_ne_true ((hrep_nmw (Bool.eq_true_of_not_eq_false hr)).symm.trans rfl)
        have hE' : EconGeRel s_hi (apply I s₁ .castManaWell) := by
          obtain ⟨hs, hh, hm, hi⟩ := hE
          have hhi_rep : s_hi.repeatActive = false := by have := congrArg FullTurnSt.repeatActive hs; rw [hrepF] at this; exact this.symm
          refine ⟨?_, ?_, ?_, fun _ => hi hinf⟩
          · simp only [apply, chargeSpell, hrepF, SpellId.isDuration, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            rw [hs]; simp [hhi_rep]
          · simp only [apply, chargeSpell, hrepF, SpellId.isDuration, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            exact le_trans (Multiset.erase_le _ _) hh
          · simp only [apply, chargeSpell, hinf, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte, add_zero, sub_zero]
            exact hm
        exact ih htl_nd hinf1 s_hi false
          (fun _ => ⟨hE', fun h => by simp [apply, chargeSpell, hrepF] at h⟩) (fun h => by cases h)
      · by_cases hrepA : a = .castRepeat
        · subst hrepA
          by_cases hmw_next : nextNonDurIsMW tl = true
          · -- Skip `.castRepeat` and enter `dropRep = true`!
            have hrepF : s₁.repeatActive = false := by
              by_contra hr
              have h1 := hrep_nmw (Bool.eq_true_of_not_eq_false hr)
              simp [nextNonDurIsMW, hmw_next] at h1
            obtain ⟨hs, hh, hm, hi⟩ := hE
            have hhi_rep : s_hi.repeatActive = false := by have := congrArg FullTurnSt.repeatActive hs; rw [hrepF] at this; exact this.symm
            exact ih htl_nd hinf1 s_hi true (fun h => by cases h) (fun _ =>
              ⟨by simp only [apply, chargeSpell]; rw [hs],
               hhi_rep, hi hinf,
               by simp only [apply, chargeSpell, hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
                  exact le_trans (Multiset.erase_le _ _) hh,
               by simp only [apply, chargeSpell, hinf, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte, add_zero, sub_zero]
                  exact hm,
               hmw_next⟩)
          · -- Keep `.castRepeat`!
            obtain ⟨hen_hi, hE'⟩ := econGeRel_step I hE ha_nd hen
            obtain ⟨acts', s_end', hex', hclean', hst', hh', hm'⟩ :=
              ih htl_nd hinf1 (apply I s_hi .castRepeat) false
                (fun _ => ⟨hE', fun _ => Bool.eq_false_iff.mpr hmw_next⟩) (fun h => by cases h)
            exact ⟨.castRepeat :: acts', s_end', .cons hen_hi hex',
                   by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'
                      · exact ⟨by simp [IsDiscardAct], by intro h; cases h⟩
                      · exact hclean' x hx',
                   hst', hh', hm'⟩
        · obtain ⟨hen_hi, hE'⟩ := econGeRel_step I hE ha_nd hen
          have hrep1 : (apply I s₁ a).repeatActive = true → nextNonDurIsMW tl = false := by
            intro hr1
            by_cases hign : ignoresRepeat a = true
            · have hrep_eq : s₁.repeatActive = true := by
                have := (ignoresRepeat_step_lift I (s_hi := s₁) rfl le_rfl le_rfl id ha_nd hign hen).2.2.2.2.2.2
                rwa [this] at hr1
              have h0 := hrep_nmw hrep_eq
              cases a <;> simp [nextNonDurIsMW, ignoresRepeat] at hign h0 ⊢ <;> exact h0
            · exfalso
              have hch_f : ∀ sp w, sp.isDuration = false → (chargeSpell s₁ sp w).repeatActive = false := by
                intro sp w hd; unfold chargeSpell; cases s₁.repeatActive <;> simp [hd]
              have hkc_r : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').repeatActive = sb.repeatActive := by
                intro sb e'; unfold applyKillCore; split_ifs <;> rfl
              have hke_r : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').repeatActive = sb.repeatActive := by
                intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_r]
              have hdm_r : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').repeatActive = sb.repeatActive := by
                intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_r]
              have hun_r : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').repeatActive = sb.repeatActive := by
                intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_r, hke_r]
              have hcs_r : ∀ (sb : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb w e d isSt).repeatActive = sb.repeatActive := by
                intro sb w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_r, hdm_r]
              cases a with
              | castManaWell => exact absurd rfl hmw
              | castRepeat => exact absurd rfl hrepA
              | discard _ => exact absurd trivial ha_nd
              | castTrap _ _ =>
                simp only [apply] at hr1
                split_ifs at hr1 <;>
                  (try dsimp only at hr1
                   simp only [hdm_r, chargeSpell, SpellId.isDuration, Bool.not_false, Bool.and_true] at hr1
                   cases s₁.repeatActive <;> simp at hr1)
              | castTerrain τ _ _ =>
                simp only [apply, noteAction_repeatActive] at hr1
                have hτ : τ.spellId.isDuration = false := by cases τ <;> rfl
                rw [hch_f _ 0 hτ] at hr1; cases hr1
              | _ =>
                first
                | (exact hign rfl)
                | (simp only [apply, hdm_r, hun_r, hcs_r, noteAction_repeatActive, chargeSpell, SpellId.isDuration,
                     Bool.not_false, Bool.and_true] at hr1
                   cases s₁.repeatActive <;> simp at hr1)
          obtain ⟨acts', s_end', hex', hclean', hst', hh', hm'⟩ :=
            ih htl_nd hinf1 (apply I s_hi a) false (fun _ => ⟨hE', hrep1⟩) (fun h => by cases h)
          exact ⟨a :: acts', s_end', .cons hen_hi hex',
                 by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ⟨ha_nd, hmw⟩; exact hclean' x hx',
                 hst', hh', hm'⟩
    | true =>
      obtain ⟨hs, hhi_rep, hhi_inf, hh, hm, hmw_next⟩ := hT rfl
      have hs1_rep : s₁.repeatActive = true := by rw [hs]
      by_cases hmw : a = .castManaWell
      · subst hmw
        have hE' : EconGeRel s_hi (apply I s₁ .castManaWell) := by
          refine ⟨?_, ?_, ?_, fun _ => hhi_inf⟩
          · simp only [apply, chargeSpell, hs1_rep, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]
            rw [hs]; simp [hhi_rep]
          · simp only [apply, chargeSpell, hs1_rep, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]
            exact hh
          · simp only [apply, chargeSpell, hinf, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte, add_zero, sub_zero]
            exact hm
        exact ih htl_nd hinf1 s_hi false
          (fun _ => ⟨hE', fun h => by simp [apply, chargeSpell, hs1_rep, SpellId.isDuration] at h⟩) (fun h => by cases h)
      · by_cases hrepA : a = .castRepeat
        · subst hrepA
          have hmw_tl : nextNonDurIsMW tl = true := by simpa [nextNonDurIsMW] using hmw_next
          exact ih htl_nd hinf1 s_hi true (fun h => by cases h) (fun _ =>
            ⟨by simp only [apply, chargeSpell]; rw [hs],
             hhi_rep, hhi_inf,
             by simp only [apply, chargeSpell, hs1_rep, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]; exact hh,
             by simp only [apply, chargeSpell, hinf, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte, add_zero, sub_zero]; exact hm,
             hmw_tl⟩)
        · have hign : ignoresRepeat a = true := by
            cases a <;> (try exact absurd rfl hmw) <;> (try exact absurd rfl hrepA) <;>
              simp [nextNonDurIsMW, ignoresRepeat] at hmw_next ⊢
          have hmw_tl : nextNonDurIsMW tl = true := by
            cases a <;> simp [nextNonDurIsMW, ignoresRepeat] at hign hmw_next ⊢ <;> exact hmw_next
          obtain ⟨hen_hi, hs', hh', hm', hi', hrep_hi', hrep_lo'⟩ :=
            ignoresRepeat_step_lift I (by rw [hs]) hh hm (fun _ => hhi_inf) ha_nd hign hen
          obtain ⟨acts', s_end', hex', hclean', hstE, hhE, hmE⟩ :=
            ih htl_nd hinf1 (apply I s_hi a) true (fun h => by cases h) (fun _ =>
              ⟨by rw [hs', hrep_lo', hs1_rep], hrep_hi'.trans hhi_rep, hi' hinf1, hh', hm', hmw_tl⟩)
          exact ⟨a :: acts', s_end', .cons hen_hi hex',
                 by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ⟨ha_nd, hmw⟩; exact hclean' x hx',
                 hstE, hhE, hmE⟩

/-- Helper: `phiEff` monotonicity along an arbitrary discard-free `FullExec`, tracking whether
`.castManaWell` appears in the trace (strict `-1` drop) or `.castRepeat` while `infMana = false`. -/
theorem phiEff_fullExec_le {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hexec : FullExec I s₁ acts s₂) (hnd : ∀ a ∈ acts, ¬ IsDiscardAct a) :
    phiEff s₂.mana s₂.hand s₂.repeatActive ≤ phiEff s₁.mana s₁.hand s₁.repeatActive := by
  induction hexec with
  | nil _ => exact le_rfl
  | @cons s _ a _ hen _ ih =>
    have hstep := phiEff_step_le I (hnd a List.mem_cons_self) hen
    have hih := ih (fun x hx => hnd x (List.mem_cons_of_mem _ hx))
    have hnn := phiEffStepDrop_nonneg s.infMana s.repeatActive a
    omega

/-- Helper: `infMana` stays `false` along a trace containing no `.castManaWell`. -/
theorem fullExec_noMW_infMana_false {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hexec : FullExec I s₁ acts s₂) (hnmw : ∀ a ∈ acts, a ≠ .castManaWell)
    (hf : s₁.infMana = false) : s₂.infMana = false := by
  have hstep : ∀ (s : FullTurnSt U E S H T) a, a ≠ .castManaWell → s.infMana = false → (apply I s a).infMana = false := by
    intro s a hne h0
    have hkc_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').infMana = sb.infMana := by
      intro sb e'; unfold applyKillCore; split_ifs <;> rfl
    have hke_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').infMana = sb.infMana := by
      intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_i]
    have hdm_i : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').infMana = sb.infMana := by
      intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_i]
    have hun_i : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').infMana = sb.infMana := by
      intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_i, hke_i]
    have hcs_i : ∀ (sb : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb w e d isSt).infMana = sb.infMana := by
      intro sb w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_i, hdm_i]
    cases a with
    | castManaWell => exact absurd rfl hne
    | attack _ _ _ => simp only [apply]; split_ifs <;> simp [hcs_i, h0]
    | castTrap _ _ => simp only [apply]; split_ifs <;> simp [hdm_i, chargeSpell, h0]
    | _ => simp [apply, chargeSpell, hdm_i, hun_i, hcs_i, h0]
  induction hexec with
  | nil _ => exact hf
  | @cons s _ a _ _ _ ih =>
    exact ih (fun x hx => hnmw x (List.mem_cons_of_mem _ hx)) (hstep s a (hnmw a List.mem_cons_self) hf)

/-- Execution trace in which every `.castRepeat` fires strictly when `repeatActive = false`
(zero redundant `.castRepeat` casts). -/
inductive NoRedRepExec {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) :
    FullTurnSt U E S H T → List (FullAct U E S H T) → FullTurnSt U E S H T → Prop where
  | nil (s : FullTurnSt U E S H T) : NoRedRepExec I s [] s
  | cons {s₁ s₃ : FullTurnSt U E S H T} {a : FullAct U E S H T} {tl : List (FullAct U E S H T)} :
      enabled I s₁ a →
      (a = .castRepeat → s₁.repeatActive = false) →
      NoRedRepExec I (apply I s₁ a) tl s₃ →
      NoRedRepExec I s₁ (a :: tl) s₃

theorem noRedRepExec_to_fullExec {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (h : NoRedRepExec I s₁ acts s₂) : FullExec I s₁ acts s₂ := by
  induction h with
  | nil s => exact .nil s
  | cons hen _ _ ih => exact .cons hen ih

/-- Strip all redundant `.castRepeat` actions (fired while `repeatActive = true`), strictly
improving or preserving economy (`EconGeRel`) while producing a `NoRedRepExec` trace! -/
theorem strip_redundant_repeat {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₀ s_mid : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hex : FullExec I s₀ acts s_mid) (hnd : ∀ a ∈ acts, ¬ IsDiscardAct a) :
    ∃ (acts' : List (FullAct U E S H T)) (s_mid' : FullTurnSt U E S H T),
      NoRedRepExec I s₀ acts' s_mid' ∧
      (∀ a ∈ acts', ¬ IsDiscardAct a) ∧
      EconGeRel s_mid' s_mid := by
  suffices hgen : ∀ {so se : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      FullExec I so ls se → (∀ a ∈ ls, ¬ IsDiscardAct a) →
      ∀ sh : FullTurnSt U E S H T, EconGeRel sh so →
      ∃ (ls' : List (FullAct U E S H T)) (se' : FullTurnSt U E S H T),
        NoRedRepExec I sh ls' se' ∧ (∀ a ∈ ls', ¬ IsDiscardAct a) ∧ EconGeRel se' se by
    exact hgen hex hnd s₀ ⟨rfl, le_rfl, le_rfl, id⟩
  intro so se ls hls
  induction hls with
  | nil s => intro _ sh hE; exact ⟨[], sh, .nil sh, by simp, hE⟩
  | @cons sa _ a tl hen _ ih =>
    intro hcl sh hE
    have ha_nd := hcl a List.mem_cons_self
    have htl_nd := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
    by_cases hred : a = .castRepeat ∧ sa.repeatActive = true
    · rcases hred with ⟨rfl, hrep⟩
      have hE' : EconGeRel sh (apply I sa .castRepeat) := by
        obtain ⟨hs, hh, hm, hi⟩ := hE
        have hsh_rep : sh.repeatActive = true := by have := congrArg FullTurnSt.repeatActive hs; rw [hrep] at this; exact this.symm
        refine ⟨?_, ?_, ?_, hi⟩
        · simp only [apply, chargeSpell]; rw [hs]; simp [hsh_rep]
        · simp only [apply, chargeSpell, hrep, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]; exact hh
        · simp only [apply, chargeSpell, SpellId.isCantrip, Bool.false_eq_true, ↓reduceIte, add_zero]
          split_ifs <;> omega
      exact ih htl_nd sh hE'
    · obtain ⟨hen_sh, hE'⟩ := econGeRel_step I hE ha_nd hen
      obtain ⟨tl', se', hnr', hcl', hE_end⟩ := ih htl_nd (apply I sh a) hE'
      have hrep_ok : a = .castRepeat → sh.repeatActive = false := by
        intro hEq
        have hsa_rep : sa.repeatActive = false := Bool.eq_false_iff.mpr (fun hr => hred ⟨hEq, hr⟩)
        have := congrArg FullTurnSt.repeatActive hE.1
        rw [hsa_rep] at this; exact this.symm
      exact ⟨a :: tl', se', .cons hen_sh hrep_ok hnr',
             by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ha_nd; exact hcl' x hx',
             hE_end⟩

/-- **Pass 2 (`hoist_mana_well_dominates`)**:
Given any discard-free `FullExec I s₀ nonDisc s_mid` (`s₀.repeatActive = false`) settled by
non-cantrip discards `ds` (`LegalEndTurn s_end`), hoists the FIRST `.castManaWell` (paired with
`.castRepeat` if it was repeated!) to Stage 0 (`t_pre`), eliminates ALL subsequent `.castManaWell`s,
and dominates `eotSummary I s_end`!
- `usedMW = false → t_pre = []`,
- `usedMW = true → t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]`,
- `∀ a ∈ body, ¬ IsDiscardAct a ∧ a ≠ .castManaWell` (so `infMana` is CONSTANT across `body`!). -/
theorem hoist_mana_well_dominates {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s₀ s_mid s_end : FullTurnSt U E S H T} {nonDisc : List (FullAct U E S H T)} {ds : List SpellId}
    (hrep0 : s₀.repeatActive = false)
    (hnd : ∀ a ∈ nonDisc, ¬ IsDiscardAct a)
    (hex_nd : FullExec I s₀ nonDisc s_mid)
    (hds_nc : ∀ sp ∈ ds, sp.isCantrip = false)
    (hex_ds : FullExec I s_mid (ds.map FullAct.discard) s_end)
    (hlegal : LegalEndTurn s_end) :
    ∃ (usedMW : Bool) (t_pre body : List (FullAct U E S H T)) (ds' : List SpellId)
      (s1 s_mid' s_end' : FullTurnSt U E S H T),
      (usedMW = false → t_pre = []) ∧
      (usedMW = true → t_pre = [.castManaWell] ∨ t_pre = [.castRepeat, .castManaWell]) ∧
      (∀ a ∈ body, ¬ IsDiscardAct a ∧ a ≠ .castManaWell) ∧
      FullExec I s₀ t_pre s1 ∧
      FullExec I s1 body s_mid' ∧
      (∀ sp ∈ ds', sp.isCantrip = false) ∧
      ds'.length = Int.toNat (-s_mid'.mana) ∧
      FullExec I s_mid' (ds'.map FullAct.discard) s_end' ∧
      LegalEndTurn s_end' ∧
      Dominates (eotSummary I s_end') (eotSummary I s_end) := by
  -- Extract exact effect of `ds` on `s_mid → s_end`!
  have hdisc_eff : ∀ (l : List SpellId) (sa sb : FullTurnSt U E S H T),
      FullExec I sa (l.map FullAct.discard) sb →
      (l : Multiset SpellId) ≤ sa.hand ∧
      sb = { sa with hand := sa.hand - (l : Multiset SpellId), mana := sa.mana + (l.length : ℤ) } := by
    intro l
    induction l with
    | nil => intro sa sb h; cases h; exact ⟨by simp, by simp⟩
    | cons sp tl ih =>
      intro sa sb h; cases h with
      | cons hen htl =>
        obtain ⟨hle1, hst1⟩ := ih _ sb htl
        have hle_all : ((sp :: tl : List SpellId) : Multiset SpellId) ≤ sa.hand := by
          have h1 := Multiset.cons_le_cons sp hle1; simp only [apply] at h1; rwa [Multiset.cons_erase hen.1] at h1
        refine ⟨hle_all, ?_⟩
        rw [hst1]; simp only [apply, List.length_cons, Nat.cast_add, Nat.cast_one]
        congr 1
        · ext x; have hcoe : ((sp :: tl : List SpellId) : Multiset SpellId) = sp ::ₘ (tl : Multiset SpellId) := rfl
          rw [hcoe, Multiset.count_sub, Multiset.count_sub]
          by_cases hx : x = sp
          · subst hx; rw [Multiset.count_cons_self, Multiset.count_erase_self]; omega
          · rw [Multiset.count_cons_of_ne hx, Multiset.count_erase_of_ne hx]
        · ring
  obtain ⟨hds_le_mid, hst_end⟩ := hdisc_eff ds s_mid s_end hex_ds
  -- Pre-pass: strip all redundant `.castRepeat` casts from `nonDisc`!
  obtain ⟨nonDisc0, s_mid0, hnr0, hnd0, hE_mid0⟩ := strip_redundant_repeat I hex_nd hnd
  have hex_nd0 : FullExec I s₀ nonDisc0 s_mid0 := noRedRepExec_to_fullExec I hnr0
  have hphi_mid0 : 0 ≤ phi s_mid0.mana s_mid0.hand := by
    have hleg' : 0 ≤ s_mid.mana + (ds.length : ℤ) := by rw [hst_end] at hlegal; exact hlegal
    have hcard : ds.length ≤ s_mid0.hand.card := by
      have h1 := Multiset.card_le_card (le_trans hds_le_mid hE_mid0.2.1); simpa using h1
    have hm := hE_mid0.2.2.1
    unfold phi; omega
  -- Helper: given `s_mid'` with same board as `s_mid0`, `s_mid0.hand ≤ s_mid'.hand`, `s_mid0.mana ≤ s_mid'.mana`,
  -- settle `s_mid'` with minimal `ds' := ds.take (Int.toNat (-s_mid'.mana))` and dominate `s_end`!
  have finishSettle : ∀ (s_mid' : FullTurnSt U E S H T),
      s_mid0 = { s_mid' with hand := s_mid0.hand, mana := s_mid0.mana, infMana := s_mid0.infMana, repeatActive := s_mid0.repeatActive } →
      s_mid0.hand ≤ s_mid'.hand → s_mid0.mana ≤ s_mid'.mana →
      ∃ (ds' : List SpellId) (s_end' : FullTurnSt U E S H T),
        (∀ sp ∈ ds', sp.isCantrip = false) ∧
        ds'.length = Int.toNat (-s_mid'.mana) ∧
        FullExec I s_mid' (ds'.map FullAct.discard) s_end' ∧
        LegalEndTurn s_end' ∧
        Dominates (eotSummary I s_end') (eotSummary I s_end) := by
    intro s_mid' hst0 hh0 hm0
    have hh : s_mid.hand ≤ s_mid'.hand := le_trans hE_mid0.2.1 hh0
    have hm : s_mid.mana ≤ s_mid'.mana := le_trans hE_mid0.2.2.1 hm0
    have hst : s_mid = { s_mid' with hand := s_mid.hand, mana := s_mid.mana, infMana := s_mid.infMana, repeatActive := s_mid.repeatActive } := by
      have h0 := hE_mid0.1
      rw [h0, hst0]
    let k : ℕ := Int.toNat (-s_mid'.mana)
    let ds' : List SpellId := ds.take k
    have hk_le : k ≤ ds.length := by
      have hleg' : 0 ≤ s_mid.mana + (ds.length : ℤ) := by rw [hst_end] at hlegal; exact hlegal
      omega
    have hlen' : ds'.length = k := by simp [ds', List.length_take, Nat.min_eq_left hk_le]
    have hnc' : ∀ sp ∈ ds', sp.isCantrip = false := fun sp h => hds_nc sp (List.mem_of_mem_take h)
    have hsub_ds : (ds' : Multiset SpellId) ≤ (ds : Multiset SpellId) :=
      Multiset.coe_le.mpr (List.take_sublist k ds).subperm
    obtain ⟨s_end', hex', hs_end'⟩ := exec_discard_list I ds' s_mid' (le_trans hsub_ds (le_trans hds_le_mid hh)) hnc'
    have hleg' : LegalEndTurn s_end' := by unfold LegalEndTurn; rw [hs_end']; dsimp only; rw [hlen']; omega
    have hhand_dom : s_end.hand ≤ s_end'.hand := by
      rw [hst_end, hs_end']; dsimp only
      exact Multiset.le_iff_count.mpr fun sp => by
        simp only [Multiset.count_sub]
        have h1 := Multiset.le_iff_count.mp hh sp
        have h2 := Multiset.le_iff_count.mp hsub_ds sp
        omega
    have hboard : { s_end' with hand := s_end.hand, mana := s_end.mana, infMana := s_end.infMana, repeatActive := s_end.repeatActive } = s_end := by
      rw [hst_end, hs_end']; dsimp only; conv_rhs => rw [hst]
    have hdom : Dominates (eotSummary I s_end') (eotSummary I s_end) := by
      have heq : eotSummary I { s_end' with hand := s_end.hand, mana := s_end.mana, infMana := s_end.infMana, repeatActive := s_end.repeatActive } = eotSummary I s_end :=
        congrArg (eotSummary I) hboard
      rw [← heq]
      refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, le_rfl, le_rfl⟩
      simpa [eotSummary, endTurn] using hhand_dom
    exact ⟨ds', s_end', hnc', hlen', hex', hleg', hdom⟩
  -- Branch 1: `s₀.infMana = true` already → strip all `.castManaWell`s with `t_pre = []`!
  by_cases hinf0 : s₀.infMana = true
  · obtain ⟨body, s_mid', hexB, hcleanB, hstB, hhB, hmB⟩ :=
      strip_mana_well_when_infMana I hex_nd0 hnd0 hinf0 s₀ false
        (fun _ => ⟨⟨rfl, le_rfl, le_rfl, id⟩, fun h => by rw [hrep0] at h; cases h⟩) (fun h => by cases h)
    obtain ⟨ds', s_end', hnc', hlen', hexD', hleg', hdom'⟩ := finishSettle s_mid' hstB hhB hmB
    exact ⟨false, [], body, ds', s₀, s_mid', s_end', fun _ => rfl, (fun h => by cases h),
           hcleanB, .nil s₀, hexB, hnc', hlen', hexD', hleg', hdom'⟩
  -- Branch 2: `s₀.infMana = false`! Check if `.castManaWell` appears in `nonDisc0`!
  have hinf0F : s₀.infMana = false := Bool.eq_false_iff.mpr hinf0
  by_cases hhasMW : FullAct.castManaWell ∈ nonDisc0
  · -- Split `NoRedRepExec I s₀ nonDisc0 s_mid0` at the FIRST occurrence of `.castManaWell`!
    have hsplit : ∀ {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
        NoRedRepExec I sa ls sb → FullAct.castManaWell ∈ ls →
        ∃ (pre post : List (FullAct U E S H T)) (sk : FullTurnSt U E S H T),
          ls = pre ++ .castManaWell :: post ∧
          (∀ a ∈ pre, a ≠ .castManaWell) ∧
          NoRedRepExec I sa pre sk ∧
          enabled I sk .castManaWell ∧
          FullExec I (apply I sk .castManaWell) post sb := by
      intro sa sb ls h
      induction h with
      | nil _ => intro hm; simp at hm
      | @cons s _ a tl hen hrep htl ih =>
        intro hm
        by_cases ha : a = .castManaWell
        · subst ha; exact ⟨[], tl, s, rfl, by simp, .nil s, hen, noRedRepExec_to_fullExec I htl⟩
        · have hm' : FullAct.castManaWell ∈ tl := (List.mem_cons.mp hm).resolve_left (Ne.symm ha)
          obtain ⟨pre, post, sk, heq, hnp, hpre, henk, hpost⟩ := ih hm'
          exact ⟨a :: pre, post, sk, by simp [heq],
                 by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ha; exact hnp x hx',
                 .cons hen hrep hpre, henk, hpost⟩
    obtain ⟨pre, post, sk, heq_nd, hpre_nmw, hnr_pre, hen_mw, hex_post⟩ := hsplit hnr0 hhasMW
    have hex_pre : FullExec I s₀ pre sk := noRedRepExec_to_fullExec I hnr_pre
    have hpre_nd : ∀ a ∈ pre, ¬ IsDiscardAct a := fun a ha => hnd0 a (heq_nd ▸ List.mem_append_left _ ha)
    have hpost_nd : ∀ a ∈ post, ¬ IsDiscardAct a := fun a ha => hnd0 a (heq_nd ▸ List.mem_append_right _ (List.mem_cons_of_mem _ ha))
    have hsk_infF : sk.infMana = false := fullExec_noMW_infMana_false I hex_pre hpre_nmw hinf0F
    have hphiEff_sk1 : 0 ≤ phiEff (apply I sk .castManaWell).mana (apply I sk .castManaWell).hand
        (apply I sk .castManaWell).repeatActive := by
      have h1 := phiEff_fullExec_le I hex_post hpost_nd
      have h2 : phi s_mid0.mana s_mid0.hand ≤ phiEff s_mid0.mana s_mid0.hand s_mid0.repeatActive := by
        unfold phiEff; split_ifs <;> omega
      omega
    have hphiEff_sk_ge1 : 1 ≤ phiEff sk.mana sk.hand sk.repeatActive := by
      have h1 := phiEff_step_le I (by simp [IsDiscardAct]) hen_mw
      simp only [phiEffStepDrop] at h1; omega
    -- Subcase 2.1: `sk.repeatActive = false` → hoist `t_pre = [.castManaWell]`!
    by_cases hsk_rep : sk.repeatActive = false
    · have hmw_mem0 : SpellId.mana_well ∈ s₀.hand :=
        Multiset.subset_of_le (fullExec_hand_le I hex_pre) hen_mw.1
      have hphi0_ge1 : 1 ≤ phiEff s₀.mana s₀.hand s₀.repeatActive :=
        le_trans hphiEff_sk_ge1 (phiEff_fullExec_le I hex_pre hpre_nd)
      have hen_mw0 : enabled I s₀ .castManaWell := by
        refine ⟨hmw_mem0, ?_⟩
        unfold phiEff phi at hphi0_ge1
        rw [hrep0] at hphi0_ge1
        have hpos : 1 ≤ s₀.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmw_mem0; simp at hmw_mem0)
        simp only [SpellId.isCantrip, SpellId.manaCost, add_zero, Nat.cast_zero, hinf0F, Bool.false_eq_true, ↓reduceIte] at hphi0_ge1 ⊢
        omega
      -- Replay `pre` from `s1 := apply I s₀ .castManaWell` using `HoistMWRel`!
      set s1 := apply I s₀ .castManaWell
      have hreplay_pre : ∀ {so skt : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
          NoRedRepExec I so ls skt →
          skt.repeatActive = false →
          SpellId.mana_well ∈ skt.hand →
          1 ≤ phiEff skt.mana skt.hand skt.repeatActive →
          (∀ a ∈ ls, ¬ IsDiscardAct a ∧ a ≠ .castManaWell) →
          so.infMana = false →
          ∀ sh : FullTurnSt U E S H T,
            so = { sh with hand := so.hand, mana := so.mana, infMana := false } →
            sh.infMana = true →
            SpellId.mana_well ∈ so.hand →
            sh.hand = so.hand.erase .mana_well →
            so.mana + (if so.repeatActive then 1 else 0) ≤ sh.mana →
            ∃ sk' : FullTurnSt U E S H T,
              FullExec I sh ls sk' ∧
              skt = { sk' with hand := skt.hand, mana := skt.mana, infMana := false } ∧
              sk'.infMana = true ∧
              sk'.hand = skt.hand.erase .mana_well ∧
              skt.mana ≤ sk'.mana := by
        intro so skt ls hls
        induction hls with
        | nil s =>
          intro hskt_rep _ _ _ _ sh hst hsh_i _ hsh_h hsh_m
          rw [hskt_rep] at hsh_m
          exact ⟨sh, .nil sh, hst, hsh_i, hsh_h, by simpa using hsh_m⟩
        | @cons sa skt a rest henA hrepA hrest ih =>
          intro hskt_rep hskt_mw hskt_phi hcl hinfA sh hst hsh_i hmwA hsh_h hsh_m
          have ha_cl := hcl a List.mem_cons_self
          have hrest_cl := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
          have hex_rest := noRedRepExec_to_fullExec I hrest
          have hinfA' : (apply I sa a).infMana = false :=
            fullExec_noMW_infMana_false I (.cons henA (.nil _)) (by simp [ha_cl.2]) hinfA
          have hmwA' : SpellId.mana_well ∈ (apply I sa a).hand :=
            Multiset.subset_of_le (fullExec_hand_le I hex_rest) hskt_mw
          have hphi_after : 1 ≤ phiEff (apply I sa a).mana (apply I sa a).hand (apply I sa a).repeatActive :=
            le_trans hskt_phi (phiEff_fullExec_le I hex_rest (fun x hx => (hrest_cl x hx).1))
          let HoistR : FullTurnSt U E S H T → FullTurnSt U E S H T → Prop := fun x y =>
            y = { x with hand := y.hand, mana := y.mana, infMana := false } ∧
            x.infMana = true ∧ y.infMana = false ∧
            x.hand = y.hand.erase .mana_well ∧
            y.mana + (if y.repeatActive then 1 else 0) ≤ x.mana
          have hHoist_init : HoistR sh sa := ⟨hst, hsh_i, hinfA, hsh_h, hsh_m⟩
          have hstep := econRel_step_general I HoistR
            (fun h => by obtain ⟨hs, _, hyi, _, _⟩ := h; rw [hyi]; exact hs)
            (fun h hst' h1h h1m h1i h1r h2h h2m h2i h2r => by
              obtain ⟨_, hxi, hyi, hxh, hxm⟩ := h
              exact ⟨by rw [h2i, hyi] at hst'; exact hst', by rw [h1i, hxi], by rw [h2i, hyi],
                     by rw [h1h, h2h, hxh], by rw [h2m, h2r, h1m]; exact hxm⟩)
            hHoist_init ha_cl.1 ha_cl.2
            (fun {sp w} hneMW hneRep hpay hm_eq hh_eq hr_eq => by
              obtain ⟨hmem, hle⟩ := hpay
              have hmem_sh : sp ∈ sh.hand := by rw [hsh_h]; exact (Multiset.mem_erase_of_ne hneMW).mpr hmem
              have hcard_sh : sh.hand.card + 1 = sa.hand.card := by rw [hsh_h]; exact Multiset.card_erase_add_one hmwA
              have hpos_sh : 1 ≤ sh.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem_sh; simp at hmem_sh)
              refine ⟨hmem_sh, ?_⟩
              simp only [hsh_i, ↓reduceIte, sub_zero]
              simp only [hinfA, Bool.false_eq_true, ↓reduceIte] at hle
              rw [hm_eq, hh_eq, hr_eq] at hphi_after
              unfold phiEff phi chargeSpell at hphi_after
              simp only [hinfA, Bool.false_eq_true, ↓reduceIte] at hphi_after
              have hcard_er : (sa.hand.erase sp).card + 1 = sa.hand.card := Multiset.card_erase_add_one hmem
              by_cases hrep : sa.repeatActive = true
              · simp only [hrep, ↓reduceIte] at hsh_m; omega
              · have hrepF : sa.repeatActive = false := Bool.eq_false_iff.mpr hrep
                simp only [hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, add_zero] at hsh_m hphi_after
                by_cases hcan : sp.isCantrip = true
                · simp only [hcan, ↓reduceIte] at hphi_after ⊢; omega
                · have hcanF : sp.isCantrip = false := Bool.eq_false_iff.mpr hcan
                  simp only [hcanF, Bool.false_eq_true, ↓reduceIte, add_zero] at hphi_after ⊢; omega)
            (fun {sp w} hneMW _ hmem => by
              have hsh_rep : sh.repeatActive = sa.repeatActive := (congrArg FullTurnSt.repeatActive hst).symm
              refine ⟨?_, by simp [chargeSpell, hsh_i], by simp [chargeSpell, hinfA], ?_, ?_⟩
              · simp only [chargeSpell, hsh_rep]; rw [hst]
              · simp only [chargeSpell, hsh_rep]; split_ifs
                · exact hsh_h
                · rw [hsh_h, Multiset.erase_comm]
              · simp only [chargeSpell, hsh_i, hinfA, Bool.false_eq_true, ↓reduceIte, sub_zero]
                by_cases hrep : sa.repeatActive = true
                · by_cases hdur : sp.isDuration = true
                  · simp only [hrep, hdur, ↓reduceIte] at hsh_m ⊢; omega
                  · have hdurF : sp.isDuration = false := Bool.eq_false_iff.mpr hdur
                    simp only [hrep, hdurF, ↓reduceIte] at hsh_m ⊢; omega
                · have hrepF : sa.repeatActive = false := Bool.eq_false_iff.mpr hrep
                  simp only [hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, add_zero] at hsh_m ⊢
                  cases sp.isCantrip <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega)
            (fun hEq hp => by
              have hrepF : sa.repeatActive = false := hrepA hEq
              have hsh_rep : sh.repeatActive = false := by rw [← (congrArg FullTurnSt.repeatActive hst), hrepF]
              obtain ⟨hmem, hle⟩ := hp
              have hmem_sh : SpellId.repeat ∈ sh.hand := by rw [hsh_h]; exact (Multiset.mem_erase_of_ne (by decide)).mpr hmem
              have hcard_sh : sh.hand.card + 1 = sa.hand.card := by rw [hsh_h]; exact Multiset.card_erase_add_one hmwA
              have hpos_sh : 1 ≤ sh.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem_sh; simp at hmem_sh)
              refine ⟨⟨hmem_sh, ?_⟩, ?_, by simp [chargeSpell, hsh_i], by simp [chargeSpell, hinfA], ?_, ?_⟩
              · simp only [hsh_i, ↓reduceIte, sub_zero]
                simp only [hinfA, Bool.false_eq_true, ↓reduceIte, SpellId.manaCost, SpellId.isCantrip, add_zero, Nat.cast_one] at hle ⊢
                simp only [hrepF, Bool.false_eq_true, ↓reduceIte, add_zero] at hsh_m; omega
              · simp only [chargeSpell, hsh_rep, hrepF]; rw [hst]
              · simp only [chargeSpell, hsh_rep, hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hsh_h, Multiset.erase_comm]
              · simp only [chargeSpell, hsh_i, hinfA, hrepF, Bool.false_eq_true, ↓reduceIte, sub_zero, add_zero,
                           SpellId.manaCost, SpellId.isCantrip, Nat.cast_one] at hsh_m ⊢; omega)
            henA
          obtain ⟨hen_sh, hst', hsh_i', _, hsh_h', hsh_m'⟩ := hstep
          obtain ⟨sk', hex', hstk, hski, hskh, hskm⟩ := ih hskt_rep hskt_mw hskt_phi hrest_cl hinfA' (apply I sh a) hst' hsh_i' hmwA' hsh_h' hsh_m'
          exact ⟨sk', .cons hen_sh hex', hstk, hski, hskh, hskm⟩
      obtain ⟨sk', hex_pre', hst_sk, hsk'_inf, hsk'_h, hsk'_m⟩ :=
        hreplay_pre hnr_pre hsk_rep hen_mw.1 hphiEff_sk_ge1 (fun a ha => ⟨hpre_nd a ha, hpre_nmw a ha⟩) hinf0F s1
          (by simp only [s1, apply, chargeSpell, hrep0, SpellId.isDuration, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
              cases s₀; simp only [FullTurnSt.mk.injEq, true_and, and_true] at hinf0F hrep0 ⊢; exact ⟨hinf0F, hrep0⟩)
          (by simp [s1, apply]) hmw_mem0
          (by simp [s1, apply, chargeSpell, hrep0])
          (by simp [s1, apply, chargeSpell, hrep0, hinf0F, SpellId.isCantrip, SpellId.manaCost])
      -- Now `EconGeRel sk' (apply I sk .castManaWell)`!
      have hE_k1 : EconGeRel sk' (apply I sk .castManaWell) := by
        refine ⟨?_, ?_, ?_, fun _ => hsk'_inf⟩
        · simp only [apply, chargeSpell, hsk_rep, SpellId.isDuration, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          rw [hst_sk]; have : sk'.repeatActive = false := by have := congrArg FullTurnSt.repeatActive hst_sk; rw [hsk_rep] at this; exact this.symm
          simp [this]
        · simp only [apply, chargeSpell, hsk_rep, SpellId.isDuration, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hsk'_h]; exact le_rfl
        · simp only [apply, chargeSpell, hsk_infF, SpellId.isCantrip, SpellId.manaCost, add_zero, Nat.cast_zero, Bool.false_eq_true, ↓reduceIte, sub_zero]
          exact hsk'_m
      obtain ⟨post', s_mid', hex_post', hclean_post', hst_mid, hh_mid, hm_mid⟩ :=
        strip_mana_well_when_infMana I hex_post hpost_nd (by simp [apply]) sk' false
          (fun _ => ⟨hE_k1, fun h => by simp [apply, chargeSpell, hsk_rep] at h⟩) (fun h => by cases h)
      obtain ⟨ds', s_end', hnc', hlen', hexD', hleg', hdom'⟩ := finishSettle s_mid' hst_mid hh_mid hm_mid
      exact ⟨true, [.castManaWell], pre ++ post', ds', s1, s_mid', s_end',
             (fun h => by cases h), fun _ => Or.inl rfl,
             by intro a ha; rcases List.mem_append.mp ha with h1 | h2
                · exact ⟨hpre_nd a h1, hpre_nmw a h1⟩
                · exact hclean_post' a h2,
             .cons hen_mw0 (.nil _), fullExec_append hex_pre' hex_post',
             hnc', hlen', hexD', hleg', hdom'⟩
    · -- Subcase 2.2: `sk.repeatActive = true` → hoist `t_pre = [.castRepeat, .castManaWell]`!
      have hsk_repT : sk.repeatActive = true := Bool.eq_true_of_not_eq_false hsk_rep
      -- Split `pre` at its LAST `.castRepeat`: `pre = pre₁ ++ .castRepeat :: pre₂`, with all of `pre₂` ignoring repeat!
      have hsplit_rep : ∀ {sa sb : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
          NoRedRepExec I sa ls sb →
          (∀ a ∈ ls, ¬ IsDiscardAct a ∧ a ≠ .castManaWell) →
          sb.repeatActive = true →
          ((∀ a ∈ ls, ignoresRepeat a = true ∧ a ≠ .castRepeat) ∧ sa.repeatActive = true) ∨
          (∃ (pre₁ pre₂ : List (FullAct U E S H T)) (sj : FullTurnSt U E S H T),
            ls = pre₁ ++ .castRepeat :: pre₂ ∧
            NoRedRepExec I sa pre₁ sj ∧
            sj.repeatActive = false ∧
            enabled I sj .castRepeat ∧
            FullExec I (apply I sj .castRepeat) pre₂ sb ∧
            ∀ a ∈ pre₂, ignoresRepeat a = true ∧ ¬ IsDiscardAct a ∧ a ≠ .castManaWell ∧ a ≠ .castRepeat) := by
        intro sa sb ls hls
        induction hls with
        | nil s => intro _ hrt; exact Or.inl ⟨by simp, hrt⟩
        | @cons s _ a tl henA hrepA htl ih =>
          intro hcl hrt
          have ha_cl := hcl a List.mem_cons_self
          have htl_cl := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
          rcases ih htl_cl hrt with ⟨htl_ign, hrep_aft⟩ | ⟨pre₁, pre₂, sj, hEq, hnr1, hsjr, henj, hpost2, hign2⟩
          · by_cases hEq : a = .castRepeat
            · subst hEq
              exact Or.inr ⟨[], tl, s, rfl, .nil s, hrepA rfl, henA, noRedRepExec_to_fullExec I htl,
                fun x hx => ⟨(htl_ign x hx).1, (htl_cl x hx).1, (htl_cl x hx).2, (htl_ign x hx).2⟩⟩
            · have hign_a : ignoresRepeat a = true := by
                by_contra hni
                have hch_f : ∀ sp w, sp.isDuration = false → (chargeSpell s sp w).repeatActive = false := by
                  intro sp w hd; unfold chargeSpell; cases s.repeatActive <;> simp [hd]
                have hna_r : ∀ (sb' : FullTurnSt U E S H T) u, (noteAction sb' u).repeatActive = sb'.repeatActive := by intro sb' u; exact noteAction_repeatActive sb' u
                have hkc_r : ∀ (sb' : FullTurnSt U E S H T) e', (applyKillCore I sb' e').repeatActive = sb'.repeatActive := by intro sb' e'; unfold applyKillCore; split_ifs <;> rfl
                have hke_r : ∀ (sb' : FullTurnSt U E S H T) e', (applyKillEnemy I sb' e').repeatActive = sb'.repeatActive := by intro sb' e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_r]
                have hdm_r : ∀ (sb' : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb' e' d').repeatActive = sb'.repeatActive := by intro sb' e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_r]
                have hun_r : ∀ (sb' : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb' e' p').repeatActive = sb'.repeatActive := by intro sb' e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_r, hke_r]
                have hcs_r : ∀ (sb' : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb' w e d isSt).repeatActive = sb'.repeatActive := by
                  intro sb' w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_r, hdm_r]
                cases a with
                | discard _ => exact ha_cl.1 trivial
                | castManaWell => exact ha_cl.2 rfl
                | castRepeat => exact hEq rfl
                | castTrap _ _ =>
                  simp only [apply] at hrep_aft
                  split_ifs at hrep_aft <;>
                    (try dsimp only at hrep_aft
                     simp only [hdm_r, chargeSpell, SpellId.isDuration, Bool.not_false, Bool.and_true] at hrep_aft
                     cases s.repeatActive <;> simp at hrep_aft)
                | castTerrain τ _ _ =>
                  simp only [apply, hna_r] at hrep_aft
                  have hτ : τ.spellId.isDuration = false := by cases τ <;> rfl
                  rw [hch_f _ 0 hτ] at hrep_aft; cases hrep_aft
                | _ =>
                  first
                  | (exact hni rfl)
                  | (simp only [apply, hdm_r, hun_r, hcs_r, hna_r, chargeSpell, SpellId.isDuration,
                       Bool.not_false, Bool.and_true] at hrep_aft
                     cases s.repeatActive <;> simp at hrep_aft)
              have hs_rep : s.repeatActive = true := by
                have := (ignoresRepeat_step_lift I (s_hi := s) rfl le_rfl le_rfl id ha_cl.1 hign_a henA).2.2.2.2.2.2
                rwa [this] at hrep_aft
              exact Or.inl ⟨by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ⟨hign_a, hEq⟩; exact htl_ign x hx', hs_rep⟩
          · exact Or.inr ⟨a :: pre₁, pre₂, sj, by simp [hEq], .cons henA hrepA hnr1, hsjr, henj, hpost2, hign2⟩
      obtain ⟨pre₁, pre₂, sj, hpre_eq, hnr_pre1, hsj_repF, hen_repj, hex_pre2, hpre2_cl⟩ :=
        (hsplit_rep hnr_pre (fun a ha => ⟨hpre_nd a ha, hpre_nmw a ha⟩) hsk_repT).resolve_left
          (fun h => by rw [hrep0] at h; cases h.2)
      have hex_pre1 : FullExec I s₀ pre₁ sj := noRedRepExec_to_fullExec I hnr_pre1
      have hpre1_cl : ∀ a ∈ pre₁, ¬ IsDiscardAct a ∧ a ≠ .castManaWell := fun a ha =>
        ⟨hpre_nd a (hpre_eq ▸ List.mem_append_left _ ha), hpre_nmw a (hpre_eq ▸ List.mem_append_left _ ha)⟩
      have hsj_infF : sj.infMana = false :=
        fullExec_noMW_infMana_false I hex_pre1 (fun a ha => (hpre1_cl a ha).2) hinf0F
      -- Exact `phiEff` bounds: `2 ≤ phiEff sk ≤ phiEff sj1` and `3 ≤ phiEff sj ≤ phiEff s₀`!
      have hphi_sk_ge2 : 2 ≤ phiEff sk.mana sk.hand sk.repeatActive := by
        obtain ⟨hmw_k, hpay_k⟩ := hen_mw
        have hpos_k : 1 ≤ sk.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmw_k; simp at hmw_k)
        unfold phiEff phi
        simp only [hsk_repT, ↓reduceIte]
        simp only [hsk_infF, Bool.false_eq_true, ↓reduceIte, SpellId.manaCost, SpellId.isCantrip, add_zero, Nat.cast_zero, sub_zero] at hpay_k
        omega
      have hphi_sj1_ge2 : 2 ≤ phiEff (apply I sj .castRepeat).mana (apply I sj .castRepeat).hand
          (apply I sj .castRepeat).repeatActive :=
        le_trans hphi_sk_ge2 (phiEff_fullExec_le I hex_pre2 (fun a ha => (hpre2_cl a ha).2.1))
      have hphi_sj_ge3 : 3 ≤ phiEff sj.mana sj.hand sj.repeatActive := by
        have h1 := phiEff_step_le I (by simp [IsDiscardAct]) hen_repj
        simp only [phiEffStepDrop, hsj_infF, hsj_repF] at h1 ⊢; omega
      have hphi_s0_ge3 : 3 ≤ phiEff s₀.mana s₀.hand s₀.repeatActive :=
        le_trans hphi_sj_ge3 (phiEff_fullExec_le I hex_pre1 (fun a ha => (hpre1_cl a ha).1))
      -- Verify `t_pre = [.castRepeat, .castManaWell]` is enabled at `s₀`!
      have hrep_mem0 : SpellId.repeat ∈ s₀.hand :=
        Multiset.subset_of_le (fullExec_hand_le I hex_pre1) hen_repj.1
      have hmw_mem_sj1 : SpellId.mana_well ∈ (apply I sj .castRepeat).hand :=
        Multiset.subset_of_le (fullExec_hand_le I hex_pre2) hen_mw.1
      have hsj1_hand : (apply I sj .castRepeat).hand = sj.hand.erase .repeat := by
        simp [apply, chargeSpell, hsj_repF]
      have hmw_mem_s0_er : SpellId.mana_well ∈ s₀.hand.erase .repeat := by
        rw [hsj1_hand] at hmw_mem_sj1
        exact Multiset.subset_of_le (Multiset.erase_le_erase .repeat (fullExec_hand_le I hex_pre1)) hmw_mem_sj1
      have hcard_s0_er : (s₀.hand.erase .repeat).card + 1 = s₀.hand.card := Multiset.card_erase_add_one hrep_mem0
      have hpos_s0_er : 1 ≤ (s₀.hand.erase .repeat).card :=
        Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmw_mem_s0_er; simp at hmw_mem_s0_er)
      have hen_rep0 : enabled I s₀ .castRepeat := by
        refine ⟨hrep_mem0, ?_⟩
        unfold phiEff phi at hphi_s0_ge3
        simp only [hrep0, hinf0F, Bool.false_eq_true, ↓reduceIte, add_zero, SpellId.manaCost, SpellId.isCantrip, Nat.cast_one] at hphi_s0_ge3 ⊢
        omega
      set s_r := apply I s₀ .castRepeat
      have hen_mw_r : enabled I s_r .castManaWell := by
        refine ⟨by simp [s_r, apply, chargeSpell, hrep0, hmw_mem_s0_er], ?_⟩
        unfold phiEff phi at hphi_s0_ge3
        simp only [s_r, apply, chargeSpell, hrep0, hinf0F, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
                   add_zero, sub_zero, SpellId.manaCost, SpellId.isCantrip, Nat.cast_zero, Nat.cast_one] at hphi_s0_ge3 ⊢
        omega
      set s1 := apply I s_r .castManaWell
      -- Step A: Replay `pre₁` from `s1` to `sj'` using `HoistRepMWRel`!
      have hreplay_pre1 : ∀ {so sjt : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
          NoRedRepExec I so ls sjt →
          sjt.repeatActive = false →
          SpellId.repeat ∈ sjt.hand →
          3 ≤ phiEff sjt.mana sjt.hand sjt.repeatActive →
          (∀ a ∈ ls, ¬ IsDiscardAct a ∧ a ≠ .castManaWell) →
          so.infMana = false →
          ∀ sh : FullTurnSt U E S H T,
            so = { sh with hand := so.hand, mana := so.mana, infMana := false } →
            sh.infMana = true →
            SpellId.repeat ∈ so.hand →
            sh.hand = so.hand.erase .repeat →
            so.mana + (if so.repeatActive then 1 else 0) ≤ sh.mana + 1 →
            ∃ sj' : FullTurnSt U E S H T,
              FullExec I sh ls sj' ∧
              sjt = { sj' with hand := sjt.hand, mana := sjt.mana, infMana := false } ∧
              sj'.infMana = true ∧
              sj'.hand = sjt.hand.erase .repeat ∧
              sjt.mana ≤ sj'.mana + 1 := by
        intro so sjt ls hls
        induction hls with
        | nil s =>
          intro hsjt_rep _ _ _ _ sh hst hsh_i _ hsh_h hsh_m
          rw [hsjt_rep] at hsh_m
          exact ⟨sh, .nil sh, hst, hsh_i, hsh_h, by simpa using hsh_m⟩
        | @cons sa sjt a rest henA hrepA hrest ih =>
          intro hsjt_rep hsjt_rm hsjt_phi hcl hinfA sh hst hsh_i hrepMemA hsh_h hsh_m
          have ha_cl := hcl a List.mem_cons_self
          have hrest_cl := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
          have hex_rest := noRedRepExec_to_fullExec I hrest
          have hinfA' : (apply I sa a).infMana = false :=
            fullExec_noMW_infMana_false I (.cons henA (.nil _)) (by simp [ha_cl.2]) hinfA
          have hrepMemA' : SpellId.repeat ∈ (apply I sa a).hand :=
            Multiset.subset_of_le (fullExec_hand_le I hex_rest) hsjt_rm
          have hphi_after : 3 ≤ phiEff (apply I sa a).mana (apply I sa a).hand (apply I sa a).repeatActive :=
            le_trans hsjt_phi (phiEff_fullExec_le I hex_rest (fun x hx => (hrest_cl x hx).1))
          let HoistRepR : FullTurnSt U E S H T → FullTurnSt U E S H T → Prop := fun x y =>
            y = { x with hand := y.hand, mana := y.mana, infMana := false } ∧
            x.infMana = true ∧ y.infMana = false ∧
            x.hand = y.hand.erase .repeat ∧
            y.mana + (if y.repeatActive then 1 else 0) ≤ x.mana + 1
          have hHR_init : HoistRepR sh sa := ⟨hst, hsh_i, hinfA, hsh_h, hsh_m⟩
          have hstep := econRel_step_general I HoistRepR
            (fun h => by obtain ⟨hs, _, hyi, _, _⟩ := h; rw [hyi]; exact hs)
            (fun h hst' h1h h1m h1i h1r h2h h2m h2i h2r => by
              obtain ⟨_, hxi, hyi, hxh, hxm⟩ := h
              exact ⟨by rw [h2i, hyi] at hst'; exact hst', by rw [h1i, hxi], by rw [h2i, hyi],
                     by rw [h1h, h2h, hxh], by rw [h2m, h2r, h1m]; exact hxm⟩)
            hHR_init ha_cl.1 ha_cl.2
            (fun {sp w} hneMW hneRep hpay hm_eq hh_eq hr_eq => by
              obtain ⟨hmem, _⟩ := hpay
              have hmem_sh : sp ∈ sh.hand := by rw [hsh_h]; exact (Multiset.mem_erase_of_ne hneRep).mpr hmem
              have hcard_sh : sh.hand.card + 1 = sa.hand.card := by rw [hsh_h]; exact Multiset.card_erase_add_one hrepMemA
              have hpos_sh : 1 ≤ sh.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem_sh; simp at hmem_sh)
              refine ⟨hmem_sh, ?_⟩
              simp only [hsh_i, ↓reduceIte, sub_zero]
              rw [hm_eq, hh_eq, hr_eq] at hphi_after
              unfold phiEff phi chargeSpell at hphi_after
              simp only [hinfA, Bool.false_eq_true, ↓reduceIte] at hphi_after
              have hcard_er : (sa.hand.erase sp).card + 1 = sa.hand.card := Multiset.card_erase_add_one hmem
              by_cases hrep : sa.repeatActive = true
              · simp only [hrep, ↓reduceIte] at hsh_m hphi_after
                by_cases hdur : sp.isDuration = true
                · simp only [hdur, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte] at hphi_after; omega
                · have hdurF : sp.isDuration = false := Bool.eq_false_iff.mpr hdur
                  simp only [hdurF, Bool.not_false, Bool.and_self, Bool.false_eq_true, ↓reduceIte, add_zero] at hphi_after; omega
              · have hrepF : sa.repeatActive = false := Bool.eq_false_iff.mpr hrep
                simp only [hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, add_zero] at hsh_m hphi_after; omega)
            (fun {sp w} _ hneRep _ => by
              have hsh_rep : sh.repeatActive = sa.repeatActive := (congrArg FullTurnSt.repeatActive hst).symm
              refine ⟨?_, by simp [chargeSpell, hsh_i], by simp [chargeSpell, hinfA], ?_, ?_⟩
              · simp only [chargeSpell, hsh_rep]; rw [hst]
              · simp only [chargeSpell, hsh_rep]; split_ifs
                · exact hsh_h
                · rw [hsh_h, Multiset.erase_comm]
              · simp only [chargeSpell, hsh_i, hinfA, Bool.false_eq_true, ↓reduceIte, sub_zero]
                by_cases hrep : sa.repeatActive = true
                · by_cases hdur : sp.isDuration = true
                  · simp only [hrep, hdur, ↓reduceIte] at hsh_m ⊢; omega
                  · have hdurF : sp.isDuration = false := Bool.eq_false_iff.mpr hdur
                    simp only [hrep, hdurF, ↓reduceIte] at hsh_m ⊢; omega
                · have hrepF : sa.repeatActive = false := Bool.eq_false_iff.mpr hrep
                  simp only [hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, add_zero] at hsh_m ⊢
                  cases sp.isCantrip <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega)
            (fun hEq hp => by
              have hrepF : sa.repeatActive = false := hrepA hEq
              have hsh_rep : sh.repeatActive = false := by rw [← (congrArg FullTurnSt.repeatActive hst), hrepF]
              subst hEq
              have hmem_sh : SpellId.repeat ∈ sh.hand := by
                rw [hsh_h]; simpa [apply, chargeSpell, hrepF] using hrepMemA'
              have hcard_sh : sh.hand.card + 1 = sa.hand.card := by rw [hsh_h]; exact Multiset.card_erase_add_one hrepMemA
              have hpos_sh : 1 ≤ sh.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem_sh; simp at hmem_sh)
              refine ⟨⟨hmem_sh, ?_⟩, ?_, by simp [chargeSpell, hsh_i], by simp [chargeSpell, hinfA], ?_, ?_⟩
              · simp only [hsh_i, ↓reduceIte, sub_zero]
                unfold phiEff phi at hphi_after
                simp only [apply, chargeSpell, hinfA, hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
                           SpellId.manaCost, SpellId.isCantrip, add_zero, Nat.cast_one] at hphi_after hsh_m ⊢
                rw [← hsh_h] at hphi_after
                omega
              · simp only [chargeSpell, hsh_rep, hrepF]; rw [hst]
              · simp only [chargeSpell, hsh_rep, hrepF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hsh_h]
              · simp only [chargeSpell, hsh_i, hinfA, hrepF, Bool.false_eq_true, ↓reduceIte, sub_zero, add_zero,
                           SpellId.manaCost, SpellId.isCantrip, Nat.cast_one] at hsh_m ⊢; omega)
            henA
          obtain ⟨hen_sh, hst', hsh_i', _, hsh_h', hsh_m'⟩ := hstep
          obtain ⟨sj', hex', hstj, hsji, hsjh, hsjm⟩ := ih hsjt_rep hsjt_rm hsjt_phi hrest_cl hinfA' (apply I sh a) hst' hsh_i' hrepMemA' hsh_h' hsh_m'
          exact ⟨sj', .cons hen_sh hex', hstj, hsji, hsjh, hsjm⟩
      obtain ⟨sj', hex_pre1', hst_sj, hsj'_inf, hsj'_h, hsj'_m⟩ :=
        hreplay_pre1 hnr_pre1 hsj_repF hen_repj.1 hphi_sj_ge3 hpre1_cl hinf0F s1
          (by simp only [s1, s_r, apply, chargeSpell, hrep0, SpellId.isDuration, Bool.false_and, Bool.not_false, Bool.and_self, Bool.false_eq_true, ↓reduceIte]
              cases s₀; simp only [FullTurnSt.mk.injEq, true_and, and_true] at hinf0F hrep0 ⊢; exact ⟨hinf0F, hrep0⟩)
          (by simp [s1, apply]) hrep_mem0
          (by simp [s1, s_r, apply, chargeSpell, hrep0, SpellId.isDuration])
          (by simp [s1, s_r, apply, chargeSpell, hrep0, hinf0F, SpellId.isDuration, SpellId.isCantrip, SpellId.manaCost])
      -- Step B: Skip `.castRepeat` at `sj` and replay `pre₂` from `sj'` to `sk'` via `ignoresRepeat_step_lift`!
      have hsj'_repF : sj'.repeatActive = false := by
        have := congrArg FullTurnSt.repeatActive hst_sj; rw [hsj_repF] at this; exact this.symm
      have hreplay_pre2 : ∀ {so skt : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
          FullExec I so ls skt →
          (∀ a ∈ ls, ignoresRepeat a = true ∧ ¬ IsDiscardAct a ∧ a ≠ .castManaWell ∧ a ≠ .castRepeat) →
          so.repeatActive = true →
          ∀ sh : FullTurnSt U E S H T,
            so = { sh with hand := so.hand, mana := so.mana, infMana := so.infMana, repeatActive := true } →
            sh.repeatActive = false → sh.infMana = true →
            so.hand ≤ sh.hand → so.mana ≤ sh.mana →
            ∃ sk' : FullTurnSt U E S H T,
              FullExec I sh ls sk' ∧
              skt = { sk' with hand := skt.hand, mana := skt.mana, infMana := skt.infMana, repeatActive := true } ∧
              sk'.repeatActive = false ∧ sk'.infMana = true ∧
              skt.hand ≤ sk'.hand ∧ skt.mana ≤ sk'.mana := by
        intro so skt ls hls
        induction hls with
        | nil s => intro _ _ sh hst hshr hshi hh hm; exact ⟨sh, .nil sh, hst, hshr, hshi, hh, hm⟩
        | @cons sa skt a rest henA _ ih =>
          intro hcl hrepT sh hst hshr hshi hh hm
          have ha_cl := hcl a List.mem_cons_self
          have hrest_cl := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
          obtain ⟨hen_sh, hst', hh', hm', hi', hrep_sh', hrep_sa'⟩ :=
            ignoresRepeat_step_lift I (by rw [hst]) hh hm (fun _ => hshi) ha_cl.2.1 ha_cl.1 henA
          have hinf_sh' : (apply I sh a).infMana = true := by
            have h1 : (apply I sh a).infMana = sh.infMana := by
              have hkc_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').infMana = sb.infMana := by
                intro sb e'; unfold applyKillCore; split_ifs <;> rfl
              have hke_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').infMana = sb.infMana := by
                intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_i]
              have hdm_i : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').infMana = sb.infMana := by
                intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_i]
              have hun_i : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').infMana = sb.infMana := by
                intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_i, hke_i]
              have hcs_i : ∀ (sb : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb w e d isSt).infMana = sb.infMana := by
                intro sb w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_i, hdm_i]
              cases a with
              | castManaWell => exact absurd rfl ha_cl.2.2.1
              | attack _ _ _ => simp only [apply]; split_ifs <;> simp [hcs_i]
              | castTrap _ _ => simp only [apply]; split_ifs <;> simp [hdm_i, chargeSpell]
              | _ => simp [apply, chargeSpell, hdm_i, hun_i, hcs_i]
            rw [h1, hshi]
          have hrep_saT : (apply I sa a).repeatActive = true := hrep_sa'.trans hrepT
          obtain ⟨sk', hex', hstk, hskr, hski, hskh, hskm⟩ :=
            ih hrest_cl hrep_saT (apply I sh a) (by rw [hst', hrep_saT]) (hrep_sh'.trans hshr) hinf_sh' hh' hm'
          exact ⟨sk', .cons hen_sh hex', hstk, hskr, hski, hskh, hskm⟩
      obtain ⟨sk', hex_pre2', hst_sk, hsk'_repF, hsk'_inf, hsk'_h, hsk'_m⟩ :=
        hreplay_pre2 hex_pre2 hpre2_cl (by simp [apply]) sj'
          (by simp only [apply, chargeSpell]; rw [hst_sj])
          hsj'_repF hsj'_inf
          (by simp only [apply, chargeSpell, hsj_repF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hsj'_h]; exact le_rfl)
          (by simp only [apply, chargeSpell, hsj_infF, Bool.false_eq_true, ↓reduceIte, SpellId.manaCost, SpellId.isCantrip, add_zero, Nat.cast_one]; omega)
      -- Step C: Skip `.castManaWell` at `sk` (`sk.repeatActive = true` bounced it!) → `EconGeRel sk' (apply I sk .castManaWell)`!
      have hE_k1 : EconGeRel sk' (apply I sk .castManaWell) := by
        refine ⟨?_, ?_, ?_, fun _ => hsk'_inf⟩
        · simp only [apply, chargeSpell, hsk_repT, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]
          rw [hst_sk]; simp [hsk'_repF]
        · simp only [apply, chargeSpell, hsk_repT, SpellId.isDuration, Bool.not_false, Bool.and_self, ↓reduceIte]
          exact hsk'_h
        · simp only [apply, chargeSpell, hsk_infF, SpellId.isCantrip, SpellId.manaCost, add_zero, Nat.cast_zero, Bool.false_eq_true, ↓reduceIte, sub_zero]
          exact hsk'_m
      obtain ⟨post', s_mid', hex_post', hclean_post', hst_mid, hh_mid, hm_mid⟩ :=
        strip_mana_well_when_infMana I hex_post hpost_nd (by simp [apply]) sk' false
          (fun _ => ⟨hE_k1, fun h => by simp [apply, chargeSpell, hsk_repT, SpellId.isDuration] at h⟩) (fun h => by cases h)
      obtain ⟨ds', s_end', hnc', hlen', hexD', hleg', hdom'⟩ := finishSettle s_mid' hst_mid hh_mid hm_mid
      exact ⟨true, [.castRepeat, .castManaWell], pre₁ ++ pre₂ ++ post', ds', s1, s_mid', s_end',
             (fun h => by cases h), fun _ => Or.inr rfl,
             by intro a ha
                rcases List.mem_append.mp ha with h12 | h3
                · rcases List.mem_append.mp h12 with h1 | h2
                  · exact hpre1_cl a h1
                  · exact ⟨(hpre2_cl a h2).2.1, (hpre2_cl a h2).2.2.1⟩
                · exact hclean_post' a h3,
             .cons hen_rep0 (.cons hen_mw_r (.nil _)),
             fullExec_append (fullExec_append hex_pre1' hex_pre2') hex_post',
             hnc', hlen', hexD', hleg', hdom'⟩
  · -- No `.castManaWell` in `nonDisc0` → `usedMW = false, t_pre = [], body = nonDisc0`!
    obtain ⟨ds', s_end', hnc', hlen', hexD', hleg', hdom'⟩ := finishSettle s_mid0 rfl le_rfl le_rfl
    exact ⟨false, [], nonDisc0, ds', s₀, s_mid0, s_end', fun _ => rfl, (fun h => by cases h),
           fun a ha => ⟨hnd0 a ha, fun hEq => hhasMW (hEq ▸ ha)⟩,
           .nil s₀, hex_nd0, hnc', hlen', hexD', hleg', hdom'⟩

/-! ### Pass 3: Defer Pure Stage 5 EOT Durations & Drop Dominated Non-Cantrip Duration Waste -/

/-- The 12 pure end-of-turn duration actions that can be deferred to Stage 5 (`EndDurations`). -/
def IsStage5PureDurAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castDrain => True
  | .castWeaken _ | .castNerf _
  | .castRayOfEnfeeblement _ | .castFreezeRay _ | .castLumbering _ | .castShackle _
  | .castTaunt _ | .castSticky _ | .castAbsorb _ | .castUndying _ | .castSoulCatcher _ => True
  | _ => False

/-- Actions strictly forbidden from appearing before Stage 5 after Pass 3 normalization:
all `.castDrain`, all surviving `.castWeaken`/`.castNerf`, all 4 non-cantrip enemy debuffs
(`ray_of_enfeeblement`, `freeze_ray`, `lumbering`, `shackle`), and all 4 non-cantrip friendly
banners (`taunt`, `sticky`, `absorb`, `undying`). -/
def IsDeferredStage5Act {U E S H T : Type} (fate : E → EnemyFate) : FullAct U E S H T → Prop
  | .castDrain => True
  | .castWeaken e | .castNerf e => fate e = .keep
  | .castRayOfEnfeeblement _ | .castFreezeRay _ | .castLumbering _ | .castShackle _ => True
  | .castTaunt _ | .castSticky _ | .castAbsorb _ | .castUndying _ => True
  | _ => False

/-- Spell ID of a pure Stage 5 duration action (default `.drain` for non-pure actions). -/
def pureDurSpellId {U E S H T : Type} : FullAct U E S H T → SpellId
  | .castDrain => .drain
  | .castWeaken _ => .weaken
  | .castNerf _ => .nerf
  | .castRayOfEnfeeblement _ => .ray_of_enfeeblement
  | .castFreezeRay _ => .freeze_ray
  | .castLumbering _ => .lumbering
  | .castShackle _ => .shackle
  | .castTaunt _ => .taunt
  | .castSticky _ => .sticky
  | .castAbsorb _ => .absorb
  | .castUndying _ => .undying
  | .castSoulCatcher _ => .soul_catcher
  | _ => .drain

/-- Ward surcharge of a pure Stage 5 duration action. -/
def pureDurWard {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) : FullAct U E S H T → ℕ
  | .castWeaken e | .castNerf e
  | .castRayOfEnfeeblement e | .castFreezeRay e | .castLumbering e | .castShackle e =>
      (I.typeStats (I.eType e)).ward
  | _ => 0

/-- Net mana cost `(effCost - cantripBonus)` of a pure Stage 5 duration action under `infMana = infM`. -/
def pureDurNetCost {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (infM : Bool) (a : FullAct U E S H T) : ℤ :=
  let sp := pureDurSpellId a
  let w := pureDurWard I a
  (if infM then 0 else ((sp.manaCost + w : ℕ) : ℤ)) - (if sp.isCantrip then 1 else 0)

def defCards {U E S H T : Type} (Q : List (FullAct U E S H T)) : Multiset SpellId :=
  (Q.map pureDurSpellId : Multiset SpellId)

def defNetCost {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (infM : Bool)
    (Q : List (FullAct U E S H T)) : ℤ :=
  (Q.map (pureDurNetCost I infM)).sum

theorem defCards_add_netCost_nonneg {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) (infM : Bool) (Q : List (FullAct U E S H T)) :
    0 ≤ ((defCards Q).card : ℤ) + defNetCost I infM Q := by
  induction Q with
  | nil => simp [defCards, defNetCost]
  | cons a tl ih =>
    have h1 : 0 ≤ (1 : ℤ) + pureDurNetCost I infM a := by
      unfold pureDurNetCost; dsimp only; split_ifs <;> omega
    have hc : (defCards (a :: tl)).card = (defCards tl).card + 1 := by
      simp [defCards]
    have hs : defNetCost I infM (a :: tl) = pureDurNetCost I infM a + defNetCost I infM tl := by
      simp [defNetCost]
    omega

-- Exact per-field effect counters for a deferred pure-duration queue `Q`.
def qDrainCount {U E S H T : Type} : List (FullAct U E S H T) → ℕ
  | [] => 0
  | .castDrain :: tl => qDrainCount tl + 1
  | _ :: tl => qDrainCount tl

def qWeakenCount {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → ℕ
  | [] => 0
  | .castWeaken e' :: tl => qWeakenCount e tl + (if e' = e then 1 else 0)
  | _ :: tl => qWeakenCount e tl

def qNerfCount {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → ℕ
  | [] => 0
  | .castNerf e' :: tl => qNerfCount e tl + (if e' = e then 1 else 0)
  | _ :: tl => qNerfCount e tl

def qHasRay {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castRayOfEnfeeblement e' :: tl => decide (e' = e) || qHasRay e tl
  | _ :: tl => qHasRay e tl

def qHasFreeze {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castFreezeRay e' :: tl => decide (e' = e) || qHasFreeze e tl
  | _ :: tl => qHasFreeze e tl

def qHasLumb {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castLumbering e' :: tl => decide (e' = e) || qHasLumb e tl
  | _ :: tl => qHasLumb e tl

def qHasShackle {U E S H T : Type} [DecidableEq E] (e : E) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castShackle e' :: tl => decide (e' = e) || qHasShackle e tl
  | _ :: tl => qHasShackle e tl

def qHasTaunt {U E S H T : Type} [DecidableEq U] [DecidableEq S] (w : FUnit U S) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castTaunt w' :: tl => decide (w' = w) || qHasTaunt w tl
  | _ :: tl => qHasTaunt w tl

def qHasSticky {U E S H T : Type} [DecidableEq U] [DecidableEq S] (w : FUnit U S) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castSticky w' :: tl => decide (w' = w) || qHasSticky w tl
  | _ :: tl => qHasSticky w tl

def qHasAbsorb {U E S H T : Type} [DecidableEq U] [DecidableEq S] (w : FUnit U S) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castAbsorb w' :: tl => decide (w' = w) || qHasAbsorb w tl
  | _ :: tl => qHasAbsorb w tl

def qHasUndying {U E S H T : Type} [DecidableEq U] [DecidableEq S] (w : FUnit U S) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castUndying w' :: tl => decide (w' = w) || qHasUndying w tl
  | _ :: tl => qHasUndying w tl

def qHasSC {U E S H T : Type} [DecidableEq U] [DecidableEq S] (w : FUnit U S) : List (FullAct U E S H T) → Bool
  | [] => false
  | .castSoulCatcher w' :: tl => decide (w' = w) || qHasSC w tl
  | _ :: tl => qHasSC w tl

private theorem qHasRay_of_mem {U E S H T : Type} [DecidableEq E] {e : E} {Q : List (FullAct U E S H T)}
    (h : FullAct.castRayOfEnfeeblement e ∈ Q) : qHasRay e Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasRay]
    cases x with | castRayOfEnfeeblement _ => simp [qHasRay, ih hm] | _ => exact ih hm

private theorem qHasFreeze_of_mem {U E S H T : Type} [DecidableEq E] {e : E} {Q : List (FullAct U E S H T)}
    (h : FullAct.castFreezeRay e ∈ Q) : qHasFreeze e Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasFreeze]
    cases x with | castFreezeRay _ => simp [qHasFreeze, ih hm] | _ => exact ih hm

private theorem qHasLumb_of_mem {U E S H T : Type} [DecidableEq E] {e : E} {Q : List (FullAct U E S H T)}
    (h : FullAct.castLumbering e ∈ Q) : qHasLumb e Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasLumb]
    cases x with | castLumbering _ => simp [qHasLumb, ih hm] | _ => exact ih hm

private theorem qHasShackle_of_mem {U E S H T : Type} [DecidableEq E] {e : E} {Q : List (FullAct U E S H T)}
    (h : FullAct.castShackle e ∈ Q) : qHasShackle e Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasShackle]
    cases x with | castShackle _ => simp [qHasShackle, ih hm] | _ => exact ih hm

private theorem qHasTaunt_of_mem {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : FullAct.castTaunt w ∈ Q) : qHasTaunt w Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasTaunt]
    cases x with | castTaunt _ => simp [qHasTaunt, ih hm] | _ => exact ih hm

private theorem qHasSticky_of_mem {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : FullAct.castSticky w ∈ Q) : qHasSticky w Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasSticky]
    cases x with | castSticky _ => simp [qHasSticky, ih hm] | _ => exact ih hm

private theorem qHasAbsorb_of_mem {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : FullAct.castAbsorb w ∈ Q) : qHasAbsorb w Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasAbsorb]
    cases x with | castAbsorb _ => simp [qHasAbsorb, ih hm] | _ => exact ih hm

private theorem qHasUndying_of_mem {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : FullAct.castUndying w ∈ Q) : qHasUndying w Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasUndying]
    cases x with | castUndying _ => simp [qHasUndying, ih hm] | _ => exact ih hm

private theorem exists_idx_of_qHasTaunt {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : qHasTaunt w Q = true) : ∃ j, ∃ hj : j < Q.length, Q[j] = .castTaunt w := by
  induction Q with | nil => simp [qHasTaunt] at h | cons x xt ih =>
    cases x with
    | castTaunt w' =>
      simp [qHasTaunt] at h; rcases h with rfl | ht
      · exact ⟨0, Nat.zero_lt_succ _, rfl⟩
      · obtain ⟨j, hj, hx⟩ := ih ht; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩
    | _ => obtain ⟨j, hj, hx⟩ := ih h; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩

private theorem exists_idx_of_qHasSticky {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : qHasSticky w Q = true) : ∃ j, ∃ hj : j < Q.length, Q[j] = .castSticky w := by
  induction Q with | nil => simp [qHasSticky] at h | cons x xt ih =>
    cases x with
    | castSticky w' =>
      simp [qHasSticky] at h; rcases h with rfl | ht
      · exact ⟨0, Nat.zero_lt_succ _, rfl⟩
      · obtain ⟨j, hj, hx⟩ := ih ht; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩
    | _ => obtain ⟨j, hj, hx⟩ := ih h; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩

private theorem exists_idx_of_qHasAbsorb {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : qHasAbsorb w Q = true) : ∃ j, ∃ hj : j < Q.length, Q[j] = .castAbsorb w := by
  induction Q with | nil => simp [qHasAbsorb] at h | cons x xt ih =>
    cases x with
    | castAbsorb w' =>
      simp [qHasAbsorb] at h; rcases h with rfl | ht
      · exact ⟨0, Nat.zero_lt_succ _, rfl⟩
      · obtain ⟨j, hj, hx⟩ := ih ht; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩
    | _ => obtain ⟨j, hj, hx⟩ := ih h; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩

private theorem exists_idx_of_qHasUndying {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : qHasUndying w Q = true) : ∃ j, ∃ hj : j < Q.length, Q[j] = .castUndying w := by
  induction Q with | nil => simp [qHasUndying] at h | cons x xt ih =>
    cases x with
    | castUndying w' =>
      simp [qHasUndying] at h; rcases h with rfl | ht
      · exact ⟨0, Nat.zero_lt_succ _, rfl⟩
      · obtain ⟨j, hj, hx⟩ := ih ht; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩
    | _ => obtain ⟨j, hj, hx⟩ := ih h; exact ⟨j + 1, Nat.succ_lt_succ hj, hx⟩

private theorem qHasSC_of_mem {U E S H T : Type} [DecidableEq U] [DecidableEq S] {w : FUnit U S} {Q : List (FullAct U E S H T)}
    (h : FullAct.castSoulCatcher w ∈ Q) : qHasSC w Q = true := by
  induction Q with | nil => cases h | cons x xt ih =>
    rcases List.mem_cons.mp h with rfl | hm; simp [qHasSC]
    cases x with | castSoulCatcher _ => simp [qHasSC, ih hm] | _ => exact ih hm

/-- Helper: once `fBannerCount I s w ≤ 3`, every subsequent legal `FullExec` step preserves
`fBannerCount I s' w ≤ 3`! -/
theorem fullExec_fBannerCount_le_three {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hex : FullExec I s₁ acts s₂) (w : FUnit U S) (hle : fBannerCount I s₁ w ≤ 3) :
    fBannerCount I s₂ w ≤ 3 := by
  have hstep : ∀ (s : FullTurnSt U E S H T) (a : FullAct U E S H T),
      enabled I s a → fBannerCount I s w ≤ 3 → fBannerCount I (apply I s a) w ≤ 3 := by
    intro s a hen h0
    have hna_b : ∀ (sb : FullTurnSt U E S H T) u, fBannerCount I (noteAction sb u) w = fBannerCount I sb w := by
      intro sb u; simp [fBannerCount]
    have hkc_b : ∀ (sb : FullTurnSt U E S H T) e', fBannerCount I (applyKillCore I sb e') w = fBannerCount I sb w := by
      intro sb e'; unfold applyKillCore; split_ifs <;> rfl
    have hke_b : ∀ (sb : FullTurnSt U E S H T) e', fBannerCount I (applyKillEnemy I sb e') w = fBannerCount I sb w := by
      intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> (try rfl) <;> exact hkc_b _ e'
    have hdm_b : ∀ (sb : FullTurnSt U E S H T) e' d', fBannerCount I (applyDirectDmg I sb e' d') w = fBannerCount I sb w := by
      intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs; exact hke_b _ e'; rfl
    have hun_b : ∀ (sb : FullTurnSt U E S H T) e' p', fBannerCount I (applyUnsummonEnemy I sb e' p') w = fBannerCount I sb w := by
      intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs
      · exact hdm_b _ e' _
      · rfl
      · exact hke_b _ e'
      · rfl
    have hcs_b : ∀ (sb : FullTurnSt U E S H T) w' e d isSt, fBannerCount I (applyCombatStrike I sb w' e d isSt) w = fBannerCount I sb w := by
      intro sb w' e d isSt; unfold applyCombatStrike; dsimp only
      by_cases h1 : e ∈ (noteAction sb w').eAbsorb
      · simp only [h1, ↓reduceIte]; exact hna_b sb w'
      · simp only [h1, ↓reduceIte]
        cases isSt with
        | true => simp only [↓reduceIte]; rw [hun_b]; simp only [fBannerCount, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
        | false => simp only [Bool.false_eq_true, ↓reduceIte]; rw [hdm_b]; simp only [fBannerCount, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
    have hch_b : ∀ (sb : FullTurnSt U E S H T) sp wc, fBannerCount I (chargeSpell sb sp wc) w = fBannerCount I sb w := by
      intro sb sp wc; rfl
    cases a with
    | spawnUnit slot _ h anc =>
      unfold fBannerCount at h0 ⊢
      simp only [apply, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
      have hL_le : (if (!((fStats I (noteAction s anc) anc).spawn && I.adj ((noteAction s anc).fPos anc) h) &&
          decide (0 < s.fLesserGrant anc) && I.adj ((noteAction s anc).fPos anc) h) = true then
          Function.update s.fLesserGrant anc (s.fLesserGrant anc - 1) else s.fLesserGrant) w ≤ s.fLesserGrant w := by
        split_ifs
        · by_cases ha : w = anc
          · subst ha; simp
          · simp [Function.update_of_ne ha]
        · exact le_rfl
      have hF_le : (if (!((fStats I (noteAction s anc) anc).spawn && I.adj ((noteAction s anc).fPos anc) h) &&
          !(!((fStats I (noteAction s anc) anc).spawn && I.adj ((noteAction s anc).fPos anc) h) &&
            decide (0 < s.fLesserGrant anc) && I.adj ((noteAction s anc).fPos anc) h)) = true then
          Function.update s.fFarGrant anc (s.fFarGrant anc - 1) else s.fFarGrant) w ≤ s.fFarGrant w := by
        split_ifs
        · by_cases ha : w = anc
          · subst ha; simp
          · simp [Function.update_of_ne ha]
        · exact le_rfl
      by_cases hw : w = Sum.inr slot
      · subst hw; simp only [Function.update_self, FriendlyDurs.bannerCount, FriendlyDurs.empty, Bool.false_eq_true, ↓reduceIte, add_zero] at h0 ⊢
        omega
      · rw [Function.update_of_ne hw]; omega
    | castRaiseZombie anc slot h =>
      unfold fBannerCount at h0 ⊢
      simp only [apply, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]
      have hF_le : (if (!I.adj ((noteAction (chargeSpell s .raise_zombie 0) anc).fPos anc) h) = true then
          Function.update (chargeSpell s .raise_zombie 0).fFarGrant anc ((chargeSpell s .raise_zombie 0).fFarGrant anc - 1)
          else (chargeSpell s .raise_zombie 0).fFarGrant) w ≤ s.fFarGrant w := by
        split_ifs
        · by_cases ha : w = anc
          · subst ha; simp [chargeSpell]
          · simp [Function.update_of_ne ha, chargeSpell]
        · simp [chargeSpell]
      have hL_eq : (chargeSpell s .raise_zombie 0).fLesserGrant w = s.fLesserGrant w := rfl
      have hD_eq : (chargeSpell s .raise_zombie 0).fDur = s.fDur := rfl
      rw [hL_eq, hD_eq]
      by_cases hw : w = Sum.inr slot
      · subst hw; simp only [Function.update_self, FriendlyDurs.bannerCount, FriendlyDurs.empty, Bool.false_eq_true, ↓reduceIte, add_zero] at h0 ⊢
        omega
      · rw [Function.update_of_ne hw]; omega
    | castLesserSpawn w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.2.1; unfold fBannerCount at hlt ⊢; simp [apply, chargeSpell]; omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castFarspawn w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount at hlt ⊢; simp [apply, chargeSpell]; omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castTaunt w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount FriendlyDurs.bannerCount at hlt ⊢
        simp only [apply, chargeSpell, Function.update_self]; split_ifs at hlt ⊢ <;> omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castSticky w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount FriendlyDurs.bannerCount at hlt ⊢
        simp only [apply, chargeSpell, Function.update_self]; split_ifs at hlt ⊢ <;> omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castAbsorb w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount FriendlyDurs.bannerCount at hlt ⊢
        simp only [apply, chargeSpell, Function.update_self]; split_ifs at hlt ⊢ <;> omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castUndying w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount FriendlyDurs.bannerCount at hlt ⊢
        simp only [apply, chargeSpell, Function.update_self]; split_ifs at hlt ⊢ <;> omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castSoulCatcher w' =>
      by_cases hw : w = w'
      · subst hw; have hlt := hen.2.2.1; unfold fBannerCount FriendlyDurs.bannerCount at hlt ⊢
        simp only [apply, chargeSpell, Function.update_self]; split_ifs at hlt ⊢ <;> omega
      · unfold fBannerCount at h0 ⊢; simp [apply, chargeSpell, Function.update_of_ne hw]; exact h0
    | castShield w' =>
      unfold fBannerCount FriendlyDurs.bannerCount at h0 ⊢
      by_cases hw : w = w'
      · subst hw; simpa [apply, chargeSpell] using h0
      · simpa [apply, chargeSpell, Function.update_of_ne hw] using h0
    | castProtection w' =>
      unfold fBannerCount FriendlyDurs.bannerCount at h0 ⊢
      by_cases hw : w = w'
      · subst hw; simpa [apply, chargeSpell] using h0
      · simpa [apply, chargeSpell, Function.update_of_ne hw] using h0
    | castPersistent w' =>
      unfold fBannerCount FriendlyDurs.bannerCount at h0 ⊢
      by_cases hw : w = w'
      · subst hw; simpa [apply, chargeSpell] using h0
      · simpa [apply, chargeSpell, Function.update_of_ne hw] using h0
    | attack _ _ _ =>
      simp only [apply]; split_ifs <;> (rw [hcs_b]; exact h0)
    | castTrap e h =>
      simp only [apply]; split_ifs
      · have h1 : fBannerCount I { applyDirectDmg I (chargeSpell s .trap (I.typeStats (I.eType e)).ward) e 1 with
            ePos := Function.update (applyDirectDmg I (chargeSpell s .trap (I.typeStats (I.eType e)).ward) e 1).ePos e h } w =
            fBannerCount I (applyDirectDmg I (chargeSpell s .trap (I.typeStats (I.eType e)).ward) e 1) w := rfl
        rw [h1, hdm_b, hch_b]; exact h0
      · rw [hdm_b, hch_b]; exact h0
    | _ =>
      first
      | (simp only [apply, hdm_b, hun_b, hcs_b, hch_b]; exact h0)
      | (unfold fBannerCount at h0 ⊢; simp only [apply, chargeSpell, noteAction_fDur, noteAction_fLesserGrant, noteAction_fFarGrant]; exact h0)
  induction hex with
  | nil _ => exact hle
  | cons hen _ ih => exact ih (hstep _ _ hen hle)

/-- Helper: `eFate` is monotone (`eFate e = .keep` at end implies `eFate e = .keep` earlier),
and `fType`/`fAlive` on a non-exiled living unit stays invariant along any `FullExec`. -/
theorem fullExec_unit_persists_no_exile {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T) {s₁ s₂ : FullTurnSt U E S H T} {acts : List (FullAct U E S H T)}
    (hex : FullExec I s₁ acts s₂) (w : FUnit U S)
    (hal : w ∈ s₁.fAlive) (hnoex : FullAct.exile w ∉ acts) :
    w ∈ s₂.fAlive ∧ s₂.fType w = s₁.fType w := by
  have hstep : ∀ (s : FullTurnSt U E S H T) (a : FullAct U E S H T),
      enabled I s a → w ∈ s.fAlive → a ≠ .exile w →
      w ∈ (apply I s a).fAlive ∧ (apply I s a).fType w = s.fType w := by
    intro s a hen hw hne
    have hna_at : ∀ (sb : FullTurnSt U E S H T) u, (noteAction sb u).fAlive = sb.fAlive ∧ (noteAction sb u).fType = sb.fType := by
      intro sb u; exact ⟨noteAction_fAlive sb u, noteAction_fType sb u⟩
    have hkc_at : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').fAlive = sb.fAlive ∧ (applyKillCore I sb e').fType = sb.fType := by
      intro sb e'; unfold applyKillCore; split_ifs <;> exact ⟨rfl, rfl⟩
    have hke_at : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').fAlive = sb.fAlive ∧ (applyKillEnemy I sb e').fType = sb.fType := by
      intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_at]
    have hdm_at : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').fAlive = sb.fAlive ∧ (applyDirectDmg I sb e' d').fType = sb.fType := by
      intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_at]
    have hun_at : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').fAlive = sb.fAlive ∧ (applyUnsummonEnemy I sb e' p').fType = sb.fType := by
      intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_at, hke_at]
    have hcs_at : ∀ (sb : FullTurnSt U E S H T) w' e d isSt, (applyCombatStrike I sb w' e d isSt).fAlive = sb.fAlive ∧ (applyCombatStrike I sb w' e d isSt).fType = sb.fType := by
      intro sb w' e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_at, hdm_at]
    cases a with
    | exile w' =>
      have hww : w ≠ w' := fun h => hne (by rw [h])
      exact ⟨Finset.mem_erase.mpr ⟨hww, hw⟩, rfl⟩
    | spawnUnit slot _ _ anc =>
      have hne_s : w ≠ Sum.inr slot := fun h => hen.1 (h ▸ hw)
      exact ⟨by simp [apply, hw], by simp [apply, Function.update_of_ne hne_s]⟩
    | castRaiseZombie anc slot _ =>
      have hne_s : w ≠ Sum.inr slot := fun h => hen.1 (h ▸ hw)
      exact ⟨by simp [apply, chargeSpell, hw], by simp [apply, Function.update_of_ne hne_s, chargeSpell]⟩
    | attack _ _ _ =>
      simp only [apply]; split_ifs <;> simp [hcs_at, hw]
    | castTrap _ _ =>
      simp only [apply]; split_ifs <;> simp [hdm_at, chargeSpell, hw]
    | _ => simp [apply, chargeSpell, hdm_at, hun_at, hcs_at, hw]
  induction hex with
  | nil _ => exact ⟨hal, rfl⟩
  | @cons s _ a tl hen _ ih =>
    have hne : a ≠ .exile w := fun h => hnoex (h ▸ List.mem_cons_self)
    have hnoex_tl : FullAct.exile w ∉ tl := fun h => hnoex (List.mem_cons_of_mem _ h)
    have ⟨hal', hty'⟩ := hstep s a hen hal hne
    have ⟨hal2, hty2⟩ := ih hal' hnoex_tl
    exact ⟨hal2, hty2.trans hty'⟩

set_option maxHeartbeats 1600000 in
/-- **Pass 3 (`defer_stage5_durations_dominates`)**:
Given a discard-free, mana-well-free execution `FullExec I s1 body s_mid` starting from clean
initial durations (`∀ w, s1.fDur w = FriendlyDurs.empty` and `∀ e, s1.eDur e = EnemyDurs.empty`),
settled by non-cantrip discards `ds`:
defers ALL pure Stage 5 EOT durations (`.castDrain`, surviving `.castWeaken`/`.castNerf`,
deduplicated surviving `.castRayOfEnfeeblement`/`.castFreezeRay`/`.castLumbering`/`.castShackle`,
deduplicated surviving un-exiled `.castTaunt`/`.castSticky`/`.castAbsorb`/`.castUndying`, and
single-occurrence surviving un-exiled `.castSoulCatcher`) to `t_end_def` AFTER `core`, drops all
dead-target/duplicate non-cantrip durations as strictly dominated waste, preserves `s_core.eFate = s_mid'.eFate`,
and dominates `eotSummary I s_end`! -/
theorem defer_stage5_durations_dominates {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    (I : FullTurnInst U E S H T)
    {s1 s_mid s_end : FullTurnSt U E S H T} {body : List (FullAct U E S H T)} {ds : List SpellId}
    (hfDur1 : ∀ w, s1.fDur w = FriendlyDurs.empty)
    (heDur1 : ∀ e, s1.eDur e = EnemyDurs.empty)
    (hclean : ∀ a ∈ body, ¬ IsDiscardAct a ∧ a ≠ .castManaWell)
    (hex_body : FullExec I s1 body s_mid)
    (hds_nc : ∀ sp ∈ ds, sp.isCantrip = false)
    (hex_ds : FullExec I s_mid (ds.map FullAct.discard) s_end)
    (hlegal : LegalEndTurn s_end) :
    ∃ (core t_end_def : List (FullAct U E S H T)) (ds' : List SpellId)
      (s_core s_mid' s_end' : FullTurnSt U E S H T),
      (∀ a ∈ core, ¬ IsDiscardAct a ∧ a ≠ .castManaWell ∧ ¬ IsDeferredStage5Act s_mid'.eFate a) ∧
      (∀ a ∈ t_end_def, IsStage5PureDurAct a) ∧
      FullExec I s1 core s_core ∧
      FullExec I s_core t_end_def s_mid' ∧
      s_core.eFate = s_mid'.eFate ∧
      friendlyHexType s_core = friendlyHexType s_mid' ∧
      (∀ sp ∈ ds', sp.isCantrip = false) ∧
      ds'.length = Int.toNat (-s_mid'.mana) ∧
      FullExec I s_mid' (ds'.map FullAct.discard) s_end' ∧
      LegalEndTurn s_end' ∧
      Dominates (eotSummary I s_end') (eotSummary I s_end) := by
  let fate := s_mid.eFate
  let aliveFin := s_mid.fAlive
  -- Step 0: Extract `ds` effect and `0 ≤ phi s_mid.mana s_mid.hand`!
  have hdisc_eff : ∀ (l : List SpellId) (sa sb : FullTurnSt U E S H T),
      FullExec I sa (l.map FullAct.discard) sb →
      (l : Multiset SpellId) ≤ sa.hand ∧
      sb = { sa with hand := sa.hand - (l : Multiset SpellId), mana := sa.mana + (l.length : ℤ) } := by
    intro l
    induction l with
    | nil => intro sa sb h; cases h; exact ⟨by simp, by simp⟩
    | cons sp tl ih =>
      intro sa sb h; cases h with
      | cons hen htl =>
        obtain ⟨hle1, hst1⟩ := ih _ sb htl
        have hle_all : ((sp :: tl : List SpellId) : Multiset SpellId) ≤ sa.hand := by
          have h1 := Multiset.cons_le_cons sp hle1; simp only [apply] at h1; rwa [Multiset.cons_erase hen.1] at h1
        refine ⟨hle_all, ?_⟩
        rw [hst1]; simp only [apply, List.length_cons, Nat.cast_add, Nat.cast_one]
        congr 1
        · ext x; have hcoe : ((sp :: tl : List SpellId) : Multiset SpellId) = sp ::ₘ (tl : Multiset SpellId) := rfl
          rw [hcoe, Multiset.count_sub, Multiset.count_sub]
          by_cases hx : x = sp
          · subst hx; rw [Multiset.count_cons_self, Multiset.count_erase_self]; omega
          · rw [Multiset.count_cons_of_ne hx, Multiset.count_erase_of_ne hx]
        · ring
  obtain ⟨hds_le_mid, hst_end⟩ := hdisc_eff ds s_mid s_end hex_ds
  have hphi_mid : 0 ≤ phi s_mid.mana s_mid.hand := by
    have hleg' : 0 ≤ s_mid.mana + (ds.length : ℤ) := by rw [hst_end] at hlegal; exact hlegal
    have hcard : ds.length ≤ s_mid.hand.card := by simpa using Multiset.card_le_card hds_le_mid
    unfold phi; omega
  -- Helper: `infMana` is CONSTANT across `body` (since no `.castManaWell` in `body`).
  have hinf_step : ∀ (s : FullTurnSt U E S H T) (a : FullAct U E S H T),
      a ≠ .castManaWell → (apply I s a).infMana = s.infMana := by
    intro s a hne
    have hkc_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillCore I sb e').infMana = sb.infMana := by
      intro sb e'; unfold applyKillCore; split_ifs <;> rfl
    have hke_i : ∀ (sb : FullTurnSt U E S H T) e', (applyKillEnemy I sb e').infMana = sb.infMana := by
      intro sb e'; unfold applyKillEnemy; dsimp only; split_ifs <;> simp [hkc_i]
    have hdm_i : ∀ (sb : FullTurnSt U E S H T) e' d', (applyDirectDmg I sb e' d').infMana = sb.infMana := by
      intro sb e' d'; unfold applyDirectDmg; dsimp only; split_ifs <;> simp [hke_i]
    have hun_i : ∀ (sb : FullTurnSt U E S H T) e' p', (applyUnsummonEnemy I sb e' p').infMana = sb.infMana := by
      intro sb e' p'; unfold applyUnsummonEnemy; dsimp only; split_ifs <;> simp [hdm_i, hke_i]
    have hcs_i : ∀ (sb : FullTurnSt U E S H T) w e d isSt, (applyCombatStrike I sb w e d isSt).infMana = sb.infMana := by
      intro sb w e d isSt; unfold applyCombatStrike; dsimp only; split_ifs <;> simp [hun_i, hdm_i]
    cases a with
    | castManaWell => exact absurd rfl hne
    | attack _ _ _ => simp only [apply]; split_ifs <;> simp [hcs_i]
    | castTrap _ _ => simp only [apply]; split_ifs <;> simp [hdm_i, chargeSpell]
    | _ => simp [apply, chargeSpell, hdm_i, hun_i, hcs_i]
  -- Core invariant `DeferRel s_def s_orig rest Q DropC DropM` along `body`!
  let DeferRel : FullTurnSt U E S H T → FullTurnSt U E S H T → List (FullAct U E S H T) →
      List (FullAct U E S H T) → Multiset SpellId → ℤ → Prop :=
    fun sd so rest Q dropC dropM =>
      so = { sd with hand := so.hand, mana := so.mana, oppManaDrains := so.oppManaDrains,
                     eDur := so.eDur, fDur := so.fDur } ∧
      sd.hand = so.hand + defCards Q + dropC ∧
      sd.mana = so.mana + defNetCost I sd.infMana Q + dropM ∧
      0 ≤ dropM ∧
      (∀ sp ∈ dropC, sp.isCantrip = false) ∧
      sd.oppManaDrains + qDrainCount Q = so.oppManaDrains ∧
      (∀ e, (sd.eDur e).impendingDoom = (so.eDur e).impendingDoom ∧
            (sd.eDur e).wingClip = (so.eDur e).wingClip ∧
            ((sd.eDur e).shackle = false ∧ (sd.eDur e).lumbering = false) ∧
            (fate e = .keep →
              (sd.eDur e).weakenCount + qWeakenCount e Q = (so.eDur e).weakenCount ∧
              (sd.eDur e).nerfCount + qNerfCount e Q = (so.eDur e).nerfCount ∧
              (sd.eDur e).rayOfEnfeeblement = false ∧ qHasRay e Q = (so.eDur e).rayOfEnfeeblement ∧
              (sd.eDur e).freezeRay = false ∧ qHasFreeze e Q = (so.eDur e).freezeRay ∧
              (sd.eDur e).lumbering = false ∧ qHasLumb e Q = (so.eDur e).lumbering ∧
              qHasShackle e Q = (so.eDur e).shackle)) ∧
      (∀ w, (sd.fDur w).defMult = (so.fDur w).defMult ∧
            (sd.fDur w).defAdd = (so.fDur w).defAdd ∧
            (sd.fDur w).wardBonus = (so.fDur w).wardBonus ∧
            (sd.fDur w).persistent = (so.fDur w).persistent ∧
            (sd.fDur w).taunt = false ∧ (sd.fDur w).sticky = false ∧
            (sd.fDur w).absorb = false ∧ (sd.fDur w).undying = false ∧
            ((sd.fDur w).soulCatcher = true → (so.fDur w).soulCatcher = true) ∧
            (w ∈ so.fAlive → w ∈ aliveFin → FullAct.exile w ∉ rest →
              qHasTaunt w Q = (so.fDur w).taunt ∧
              qHasSticky w Q = (so.fDur w).sticky ∧
              qHasAbsorb w Q = (so.fDur w).absorb ∧
              qHasUndying w Q = (so.fDur w).undying ∧
              ((sd.fDur w).soulCatcher || qHasSC w Q) = (so.fDur w).soulCatcher)) ∧
      -- Well-formedness of queued pure Stage 5 durations `Q`:
      (∀ q ∈ Q, IsStage5PureDurAct q ∧
        (match q with
         | .castWeaken e | .castNerf e | .castRayOfEnfeeblement e | .castFreezeRay e
         | .castLumbering e | .castShackle e => fate e = .keep ∧ I.eNecro e = false
         | .castTaunt w | .castSticky w | .castAbsorb w | .castUndying w | .castSoulCatcher w =>
             w ∈ so.fAlive ∧ w ∈ aliveFin ∧ FullAct.exile w ∉ rest ∧
             fIsMinion I so w = true ∧ fBannerCount I so w ≤ 3
         | _ => True)) ∧
      -- Uniqueness of binary/banner deferred durations in `Q`:
      (∀ (i j : ℕ) (hi : i < Q.length) (hj : j < Q.length), i ≠ j →
        match Q[i], Q[j] with
        | .castRayOfEnfeeblement e₁, .castRayOfEnfeeblement e₂ => e₁ ≠ e₂
        | .castFreezeRay e₁, .castFreezeRay e₂ => e₁ ≠ e₂
        | .castLumbering e₁, .castLumbering e₂ => e₁ ≠ e₂
        | .castShackle e₁, .castShackle e₂ => e₁ ≠ e₂
        | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
        | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
        | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
        | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
        | .castSoulCatcher w₁, .castSoulCatcher w₂ => w₁ ≠ w₂
        | _, _ => True) ∧
      (∀ w, qHasSC w Q = false)
  -- Helper: `qHas*` implies membership in `Q`, and `List.getElem` uniqueness extension on `cons`.
  have hQ_not_in_of_dead : ∀ {so rest Q dropC dropM sd},
      DeferRel sd so rest Q dropC dropM → ∀ w, w ∉ so.fAlive →
      qHasTaunt w Q = false ∧ qHasSticky w Q = false ∧ qHasAbsorb w Q = false ∧
      qHasUndying w Q = false ∧ qHasSC w Q = false := by
    intro so rest Q dropC dropM sd hrel w hna
    have hQw := hrel.2.2.2.2.2.2.2.2.1
    clear hrel
    induction Q with
    | nil => exact ⟨rfl, rfl, rfl, rfl, rfl⟩
    | cons q qt ih =>
      have hq := hQw q List.mem_cons_self
      have hqt := ih (fun x hx => hQw x (List.mem_cons_of_mem _ hx))
      cases q <;> simp only [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, Bool.or_false,
        hqt.1, hqt.2.1, hqt.2.2.1, hqt.2.2.2.1, hqt.2.2.2.2] <;>
        refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
        first
        | trivial
        | (apply decide_eq_false; intro hEq; subst hEq; exact hna hq.2.1)
  -- Step 1: Forward sweep over `body`, deferring/dropping pure Stage 5 durations!
  have hpair_symm : ∀ (x y : FullAct U E S H T),
      (match x, y with
       | .castRayOfEnfeeblement e₁, .castRayOfEnfeeblement e₂ => e₁ ≠ e₂
       | .castFreezeRay e₁, .castFreezeRay e₂ => e₁ ≠ e₂
       | .castLumbering e₁, .castLumbering e₂ => e₁ ≠ e₂
       | .castShackle e₁, .castShackle e₂ => e₁ ≠ e₂
       | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
       | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
       | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
       | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
       | .castSoulCatcher w₁, .castSoulCatcher w₂ => w₁ ≠ w₂
       | _, _ => True) →
      (match y, x with
       | .castRayOfEnfeeblement e₁, .castRayOfEnfeeblement e₂ => e₁ ≠ e₂
       | .castFreezeRay e₁, .castFreezeRay e₂ => e₁ ≠ e₂
       | .castLumbering e₁, .castLumbering e₂ => e₁ ≠ e₂
       | .castShackle e₁, .castShackle e₂ => e₁ ≠ e₂
       | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
       | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
       | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
       | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
       | .castSoulCatcher w₁, .castSoulCatcher w₂ => w₁ ≠ w₂
       | _, _ => True) := by
    intro x y h
    cases x with
    | castRayOfEnfeeblement _ => cases y with | castRayOfEnfeeblement _ => exact Ne.symm h | _ => trivial
    | castFreezeRay _ => cases y with | castFreezeRay _ => exact Ne.symm h | _ => trivial
    | castLumbering _ => cases y with | castLumbering _ => exact Ne.symm h | _ => trivial
    | castShackle _ => cases y with | castShackle _ => exact Ne.symm h | _ => trivial
    | castTaunt _ => cases y with | castTaunt _ => exact Ne.symm h | _ => trivial
    | castSticky _ => cases y with | castSticky _ => exact Ne.symm h | _ => trivial
    | castAbsorb _ => cases y with | castAbsorb _ => exact Ne.symm h | _ => trivial
    | castUndying _ => cases y with | castUndying _ => exact Ne.symm h | _ => trivial
    | castSoulCatcher _ => cases y with | castSoulCatcher _ => exact Ne.symm h | _ => trivial
    | _ => cases y <;> trivial
  have hsweep : ∀ {so st : FullTurnSt U E S H T} {ls : List (FullAct U E S H T)},
      FullExec I so ls st →
      (∀ a ∈ ls, ¬ IsDiscardAct a ∧ a ≠ .castManaWell) →
      ∀ (sd : FullTurnSt U E S H T) (Q : List (FullAct U E S H T)) (dropC : Multiset SpellId) (dropM : ℤ),
        DeferRel sd so ls Q dropC dropM →
        ∃ (core Q' : List (FullAct U E S H T)) (dropC' : Multiset SpellId) (dropM' : ℤ)
          (s_core : FullTurnSt U E S H T),
          (∀ a ∈ core, ¬ IsDiscardAct a ∧ a ≠ .castManaWell ∧ ¬ IsDeferredStage5Act fate a) ∧
          FullExec I sd core s_core ∧
          DeferRel s_core st [] Q' dropC' dropM' := by
    intro so st ls hls
    induction hls with
    | nil s =>
      intro _ sd Q dropC dropM hrel
      exact ⟨[], Q, dropC, dropM, sd, by simp, .nil sd, hrel⟩
    | @cons sa st a tl henA htl ih =>
      intro hcl sd Q dropC dropM hrel
      have ha_cl := hcl a List.mem_cons_self
      have htl_cl := fun x hx => hcl x (List.mem_cons_of_mem _ hx)
      have hQ_step_of_pure : ∀ (w : FUnit U S), w ∈ sa.fAlive → FullAct.exile w ∉ a :: tl →
          w ∈ (apply I sa a).fAlive ∧ fIsMinion I (apply I sa a) w = fIsMinion I sa w ∧
          (fBannerCount I sa w ≤ 3 → fBannerCount I (apply I sa a) w ≤ 3) := by
        intro w hw hnoex
        have hne_ex : a ≠ .exile w := fun h => hnoex (h ▸ List.mem_cons_self)
        have ⟨hal', hty'⟩ := fullExec_unit_persists_no_exile I (.cons henA (.nil _)) w hw (by simp [hne_ex.symm])
        exact ⟨hal', by simp [fIsMinion, hty'],
               fun hle => fullExec_fBannerCount_le_three I (.cons henA (.nil _)) w hle⟩
      -- Helper: DROP a non-cantrip pure duration `a` (`a ≠ .exile _`).
      have hdrop_act : ∀ (sp : SpellId) (wc : ℕ),
          (∀ w, a ≠ .exile w) →
          sp.isCantrip = false → sp.isDuration = true →
          apply I sa a = { chargeSpell sa sp wc with
            oppManaDrains := (apply I sa a).oppManaDrains
            eDur := (apply I sa a).eDur
            fDur := (apply I sa a).fDur } →
          (apply I sa a).oppManaDrains = sa.oppManaDrains →
          (∀ e, ((apply I sa a).eDur e).impendingDoom = (sa.eDur e).impendingDoom ∧
                ((apply I sa a).eDur e).wingClip = (sa.eDur e).wingClip ∧
                (fate e = .keep → (apply I sa a).eDur e = sa.eDur e)) →
          (∀ w, ((apply I sa a).fDur w).defMult = (sa.fDur w).defMult ∧
                ((apply I sa a).fDur w).defAdd = (sa.fDur w).defAdd ∧
                ((apply I sa a).fDur w).wardBonus = (sa.fDur w).wardBonus ∧
                ((apply I sa a).fDur w).persistent = (sa.fDur w).persistent ∧
                ((sa.fDur w).soulCatcher = true → ((apply I sa a).fDur w).soulCatcher = true) ∧
                (w ∈ sa.fAlive → w ∈ aliveFin → FullAct.exile w ∉ tl → (apply I sa a).fDur w = sa.fDur w)) →
          sp ∈ sa.hand →
          ∃ (core Q' : List (FullAct U E S H T)) (dropC' : Multiset SpellId) (dropM' : ℤ)
            (s_core : FullTurnSt U E S H T),
            (∀ a' ∈ core, ¬ IsDiscardAct a' ∧ a' ≠ .castManaWell ∧ ¬ IsDeferredStage5Act fate a') ∧
            FullExec I sd core s_core ∧
            DeferRel s_core st [] Q' dropC' dropM' := by
        intro sp wc hneEx hnc hdur happ hopp heD hfD hmem
        obtain ⟨hst, hh, hm, hdm, hdnc, hqdr, heR, hfR, hQw, hQu, hQsc⟩ := hrel
        have hinf_eq : sa.infMana = sd.infMana := by rw [hst]
        let ec : ℤ := if sd.infMana then 0 else ((sp.manaCost + wc : ℕ) : ℤ)
        have hec_nn : 0 ≤ ec := by dsimp only [ec]; split_ifs <;> omega
        have hch_h : (chargeSpell sa sp wc).hand = sa.hand.erase sp := by simp [chargeSpell, hdur]
        have hch_m : (chargeSpell sa sp wc).mana = sa.mana - ec := by simp [chargeSpell, hnc, hinf_eq, ec]
        have hrel' : DeferRel sd (apply I sa a) tl Q (sp ::ₘ dropC) (dropM + ec) := by
          refine ⟨?_, ?_, ?_, by omega, ?_, ?_, ?_, ?_, ?_, hQu, hQsc⟩
          · rw [happ]; simp only [chargeSpell, hdur, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst]
          · rw [happ]; dsimp only; rw [hch_h, hh]
            rw [Multiset.add_cons, ← Multiset.cons_add, ← Multiset.cons_add, Multiset.cons_erase hmem]
          · rw [happ]; dsimp only; rw [hch_m, hm]; ring
          · intro x hx; rcases Multiset.mem_cons.mp hx with rfl | hx'; exact hnc; exact hdnc x hx'
          · rw [hopp]; exact hqdr
          · intro e; have ⟨h1, h2, h3⟩ := heD e; have h0 := heR e
            refine ⟨h0.1.trans h1.symm, h0.2.1.trans h2.symm, h0.2.2.1, fun hk => ?_⟩
            rw [h3 hk]; exact h0.2.2.2 hk
          · intro w; have ⟨h1, h2, h3, h4, h5, h6⟩ := hfD w; have h0 := hfR w
            refine ⟨h0.1.trans h1.symm, h0.2.1.trans h2.symm, h0.2.2.1.trans h3.symm, h0.2.2.2.1.trans h4.symm,
                    h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1,
                    fun hsc => h5 (h0.2.2.2.2.2.2.2.2.1 hsc), fun hwA hal hnoex => ?_⟩
            have hwA0 : w ∈ sa.fAlive := by rw [happ] at hwA; exact hwA
            rw [h6 hwA0 hal hnoex]
            exact h0.2.2.2.2.2.2.2.2.2 hwA0 hal (by intro hm'; rcases List.mem_cons.mp hm' with hEq | ht; exact hneEx w hEq.symm; exact hnoex ht)
          · intro q hq; have ⟨hp, hspec⟩ := hQw q hq
            refine ⟨hp, ?_⟩
            cases q with
            | castTaunt w | castSticky w | castAbsorb w | castUndying w | castSoulCatcher w =>
              obtain ⟨hwA, hwF, hwNE, hwM, hwB⟩ := hspec
              have hstW := hQ_step_of_pure w hwA hwNE
              exact ⟨hstW.1, hwF, fun h => hwNE (List.mem_cons_of_mem _ h), hstW.2.1.trans hwM, hstW.2.2 hwB⟩
            | _ => exact hspec
        exact ih htl_cl sd Q (sp ::ₘ dropC) (dropM + ec) hrel'
      -- Helper: DEFER a pure Stage 5 duration `a` onto the front of `Q` (`a :: Q`)!
      have hdefer_act : IsStage5PureDurAct a →
          (∀ w, a ≠ .exile w) →
          (pureDurSpellId a).isDuration = true →
          pureDurSpellId a ∈ sa.hand →
          apply I sa a = { chargeSpell sa (pureDurSpellId a) (pureDurWard I a) with
            oppManaDrains := (apply I sa a).oppManaDrains
            eDur := (apply I sa a).eDur
            fDur := (apply I sa a).fDur } →
          sd.oppManaDrains + qDrainCount (a :: Q) = (apply I sa a).oppManaDrains →
          (∀ e, (sd.eDur e).impendingDoom = ((apply I sa a).eDur e).impendingDoom ∧
                (sd.eDur e).wingClip = ((apply I sa a).eDur e).wingClip ∧
                (fate e = .keep →
                  (sd.eDur e).weakenCount + qWeakenCount e (a :: Q) = ((apply I sa a).eDur e).weakenCount ∧
                  (sd.eDur e).nerfCount + qNerfCount e (a :: Q) = ((apply I sa a).eDur e).nerfCount ∧
                  qHasRay e (a :: Q) = ((apply I sa a).eDur e).rayOfEnfeeblement ∧
                  qHasFreeze e (a :: Q) = ((apply I sa a).eDur e).freezeRay ∧
                  qHasLumb e (a :: Q) = ((apply I sa a).eDur e).lumbering ∧
                  qHasShackle e (a :: Q) = ((apply I sa a).eDur e).shackle)) →
          (∀ w, (sd.fDur w).defMult = ((apply I sa a).fDur w).defMult ∧
                (sd.fDur w).defAdd = ((apply I sa a).fDur w).defAdd ∧
                (sd.fDur w).wardBonus = ((apply I sa a).fDur w).wardBonus ∧
                (sd.fDur w).persistent = ((apply I sa a).fDur w).persistent ∧
                ((sd.fDur w).soulCatcher = true → ((apply I sa a).fDur w).soulCatcher = true) ∧
                (w ∈ (apply I sa a).fAlive → w ∈ aliveFin → FullAct.exile w ∉ tl →
                  qHasTaunt w (a :: Q) = ((apply I sa a).fDur w).taunt ∧
                  qHasSticky w (a :: Q) = ((apply I sa a).fDur w).sticky ∧
                  qHasAbsorb w (a :: Q) = ((apply I sa a).fDur w).absorb ∧
                  qHasUndying w (a :: Q) = ((apply I sa a).fDur w).undying ∧
                  ((sd.fDur w).soulCatcher || qHasSC w (a :: Q)) = ((apply I sa a).fDur w).soulCatcher)) →
          (match a with
           | .castWeaken e | .castNerf e | .castRayOfEnfeeblement e | .castFreezeRay e
           | .castLumbering e | .castShackle e => fate e = .keep ∧ I.eNecro e = false
           | .castTaunt w | .castSticky w | .castAbsorb w | .castUndying w | .castSoulCatcher w =>
               w ∈ (apply I sa a).fAlive ∧ w ∈ aliveFin ∧ FullAct.exile w ∉ tl ∧
               fIsMinion I (apply I sa a) w = true ∧ fBannerCount I (apply I sa a) w ≤ 3
           | _ => True) →
          (∀ q ∈ Q, match a, q with
           | .castRayOfEnfeeblement e₁, .castRayOfEnfeeblement e₂ => e₁ ≠ e₂
           | .castFreezeRay e₁, .castFreezeRay e₂ => e₁ ≠ e₂
           | .castLumbering e₁, .castLumbering e₂ => e₁ ≠ e₂
           | .castShackle e₁, .castShackle e₂ => e₁ ≠ e₂
           | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
           | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
           | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
           | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
           | .castSoulCatcher w₁, .castSoulCatcher w₂ => w₁ ≠ w₂
           | _, _ => True) →
          (∀ w, qHasSC w (a :: Q) = false) →
          ∃ (core Q' : List (FullAct U E S H T)) (dropC' : Multiset SpellId) (dropM' : ℤ)
            (s_core : FullTurnSt U E S H T),
            (∀ a' ∈ core, ¬ IsDiscardAct a' ∧ a' ≠ .castManaWell ∧ ¬ IsDeferredStage5Act fate a') ∧
            FullExec I sd core s_core ∧
            DeferRel s_core st [] Q' dropC' dropM' := by
        intro hpure hneEx hdur hmem happ hopp heD hfD haSpec haUniq haSC
        obtain ⟨hst, hh, hm, hdm, hdnc, _, heR, hfR, hQw, hQu, _⟩ := hrel
        have hinf_eq : sa.infMana = sd.infMana := by rw [hst]
        have hch_h : (chargeSpell sa (pureDurSpellId a) (pureDurWard I a)).hand = sa.hand.erase (pureDurSpellId a) := by
          simp [chargeSpell, hdur]
        have hch_m : (chargeSpell sa (pureDurSpellId a) (pureDurWard I a)).mana =
            sa.mana - pureDurNetCost I sd.infMana a := by
          simp only [chargeSpell, pureDurNetCost, hinf_eq]; ring
        have hrel' : DeferRel sd (apply I sa a) tl (a :: Q) dropC dropM := by
          refine ⟨?_, ?_, ?_, hdm, hdnc, hopp, ?_, ?_, ?_, ?_, haSC⟩
          · rw [happ]; simp only [chargeSpell, hdur, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst]
          · rw [happ]; dsimp only; rw [hch_h, hh]
            have h2 : defCards (a :: Q) = pureDurSpellId a ::ₘ defCards Q := rfl
            rw [h2, Multiset.add_cons, ← Multiset.cons_add, Multiset.cons_erase hmem]
          · rw [happ]; dsimp only; rw [hch_m, hm]
            have h2 : defNetCost I sd.infMana (a :: Q) = pureDurNetCost I sd.infMana a + defNetCost I sd.infMana Q := rfl
            rw [h2]; ring
          · intro e; have ⟨h1, h2, h3⟩ := heD e; have h0 := heR e
            refine ⟨h1, h2, h0.2.2.1, fun hk => ?_⟩
            have ⟨hwk, hnf, hray, hfrz, hlum, hsh⟩ := h3 hk
            exact ⟨hwk, hnf, (h0.2.2.2 hk).2.2.1, hray, (h0.2.2.2 hk).2.2.2.2.1, hfrz,
                   (h0.2.2.2 hk).2.2.2.2.2.2.1, hlum, hsh⟩
          · intro w; have ⟨h1, h2, h3, h4, h5, h6⟩ := hfD w; have h0 := hfR w
            exact ⟨h1, h2, h3, h4, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1, h5, h6⟩
          · intro q hq
            rcases List.mem_cons.mp hq with rfl | hqt
            · exact ⟨hpure, haSpec⟩
            · have ⟨hp, hspec⟩ := hQw q hqt
              refine ⟨hp, ?_⟩
              cases q with
              | castTaunt w | castSticky w | castAbsorb w | castUndying w | castSoulCatcher w =>
                obtain ⟨hwA, hwF, hwNE, hwM, hwB⟩ := hspec
                have hstW := hQ_step_of_pure w hwA hwNE
                exact ⟨hstW.1, hwF, fun h => hwNE (List.mem_cons_of_mem _ h), hstW.2.1.trans hwM, hstW.2.2 hwB⟩
              | _ => exact hspec
          · intro i j hi hj hne
            cases i with
            | zero =>
              cases j with
              | zero => exact absurd rfl hne
              | succ j' =>
                simp only [List.getElem_cons_zero, List.getElem_cons_succ]
                exact haUniq (Q[j']'(Nat.lt_of_succ_lt_succ hj)) (List.getElem_mem _)
            | succ i' =>
              cases j with
              | zero =>
                simp only [List.getElem_cons_zero, List.getElem_cons_succ]
                exact hpair_symm a (Q[i']'(Nat.lt_of_succ_lt_succ hi)) (haUniq (Q[i']'(Nat.lt_of_succ_lt_succ hi)) (List.getElem_mem _))
              | succ j' =>
                simp only [List.getElem_cons_succ]
                exact hQu i' j' (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj) (fun h => hne (congrArg Nat.succ h))
        exact ih htl_cl sd (a :: Q) dropC dropM hrel'
      -- Helper: KEEP an action `a` in `core` (not a deferred Stage 5 action)!
      have hkeep : ¬ IsDeferredStage5Act fate a →
          (∀ w, a = .castSoulCatcher w → w ∈ sa.fAlive → w ∈ aliveFin → FullAct.exile w ∉ tl → qHasSC w Q = false) →
          ∃ (core Q' : List (FullAct U E S H T)) (dropC' : Multiset SpellId) (dropM' : ℤ)
            (s_core : FullTurnSt U E S H T),
            (∀ a' ∈ core, ¬ IsDiscardAct a' ∧ a' ≠ .castManaWell ∧ ¬ IsDeferredStage5Act fate a') ∧
            FullExec I sd core s_core ∧
            DeferRel s_core st [] Q' dropC' dropM' := by
        intro hndef hsc_noq
        have ⟨hst, hh, hm, hdm, hdnc, hqdr, heR, hfR, hQw, hQu, hQsc⟩ := hrel
        have hinf_eq : sa.infMana = sd.infMana := by rw [hst]
        have hrep_eq : sa.repeatActive = sd.repeatActive := by rw [hst]
        have hpay_lift : ∀ {sp w}, canPaySpell sa sp w → canPaySpell sd sp w := by
          intro sp w ⟨hmem, hle⟩
          have hmem' : sp ∈ sd.hand := by rw [hh]; exact Multiset.mem_add.mpr (Or.inl (Multiset.mem_add.mpr (Or.inl hmem)))
          have hpos : 1 ≤ sa.hand.card := Multiset.card_pos.mpr (fun h0 => by rw [h0] at hmem; simp at hmem)
          have hcard : sd.hand.card = sa.hand.card + (defCards Q).card + dropC.card := by
            rw [hh, Multiset.card_add, Multiset.card_add]
          have hnn := defCards_add_netCost_nonneg I sd.infMana Q
          refine ⟨hmem', ?_⟩; rw [hinf_eq] at hle; rw [hm]; omega
        have hfStats_eq : ∀ w, fStats I sd w = fStats I sa w := by
          intro w; unfold fStats effectiveFriendlyStats
          have hft : sa.fType w = sd.fType w := by rw [hst]
          have hfsg : (w ∈ sa.fSpawnGrant) ↔ (w ∈ sd.fSpawnGrant) := by rw [hst]
          have hd := hfR w
          simp [hft, hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1, decide_eq_decide.mpr hfsg]
        have hfIsMinion_eq : ∀ w, fIsMinion I sd w = fIsMinion I sa w := by
          intro w; unfold fIsMinion; rw [hst]
        have hfs_sd_eq : ∀ w, fStats I { sd with hand := sa.hand, mana := sa.mana, oppManaDrains := sa.oppManaDrains, eDur := sa.eDur, fDur := sa.fDur } w = fStats I sd w :=
          fun w => by rw [← hst]; exact (hfStats_eq w).symm
        have hmin_sd_eq : ∀ w, fIsMinion I { sd with hand := sa.hand, mana := sa.mana, oppManaDrains := sa.oppManaDrains, eDur := sa.eDur, fDur := sa.fDur } w = fIsMinion I sd w :=
          fun w => by rw [← hst]; exact (hfIsMinion_eq w).symm
        have hfBan_le : ∀ w, fBannerCount I sd w ≤ fBannerCount I sa w := by
          intro w; unfold fBannerCount FriendlyDurs.bannerCount
          have hl : sa.fLesserGrant w = sd.fLesserGrant w := by rw [hst]
          have hf : sa.fFarGrant w = sd.fFarGrant w := by rw [hst]
          have hd := hfR w
          rw [hl, hf, hd.2.2.2.2.1, hd.2.2.2.2.2.1, hd.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2.1]
          simp only [Bool.false_eq_true, ↓reduceIte, zero_add, add_zero]
          by_cases hsc : (sd.fDur w).soulCatcher = true
          · have hsc2 := hd.2.2.2.2.2.2.2.2.1 hsc; simp only [hsc, hsc2, ↓reduceIte]; omega
          · have hscF : (sd.fDur w).soulCatcher = false := Bool.eq_false_iff.mpr hsc
            simp only [hscF, Bool.false_eq_true, ↓reduceIte]; split_ifs <;> omega
        have heBan_eq : ∀ e, eBannerCount I sd e = eBannerCount I sa e := by
          intro e; unfold eBannerCount EnemyDurs.bannerCount; rw [(heR e).1]
        have heCanEnter : ∀ e h, canEnterHex (eStats I sa e) I.water sa.terrains sa.blockades h →
            canEnterHex (eStats I sd e) I.water sd.terrains sd.blockades h := by
          intro e h ⟨hnb, hwat, hter⟩
          have hblk : sa.blockades = sd.blockades := by rw [hst]
          have hterEq : sa.terrains = sd.terrains := by rw [hst]
          have hstickyF : enemyStickyAdj I sd e = false := by
            unfold enemyStickyAdj; apply decide_eq_false
            rintro ⟨w, _, hstW, _⟩; rw [(hfR w).2.2.2.2.2.1] at hstW; cases hstW
          have hshackF : (sd.eDur e).shackle = false := (heR e).2.2.1.1
          have hlumF : (sd.eDur e).lumbering = false := (heR e).2.2.1.2
          have hwcEq : (sd.eDur e).wingClip = (sa.eDur e).wingClip := (heR e).2.1
          refine ⟨hblk ▸ hnb, ?_, ?_⟩
          · intro hw; have h1 := hwat hw; simpa [eStats, effectiveEnemyStats, hwcEq] using h1
          · intro τ hτ; have h1 := hter τ (hterEq ▸ hτ)
            cases τ <;> simp only [terrainAllowsEntry, eStats, effectiveEnemyStats, hwcEq, hstickyF, hshackF,
              Bool.false_eq_true, ↓reduceIte] at h1 ⊢
            · exact h1
            · simp only [decide_eq_true_eq] at h1 ⊢
              cases hst_sa : enemyStickyAdj I sa e <;> cases hsh_sa : (sa.eDur e).shackle <;>
                (simp [hst_sa, hsh_sa] at h1; try omega)
            · exact h1
            · exact h1
        let KeepR : FullTurnSt U E S H T → FullTurnSt U E S H T → Prop := fun x y =>
          y = { x with hand := y.hand, mana := y.mana, oppManaDrains := y.oppManaDrains,
                       eDur := y.eDur, fDur := y.fDur } ∧
          x.hand = y.hand + defCards Q + dropC ∧
          x.mana = y.mana + defNetCost I x.infMana Q + dropM ∧
          x.oppManaDrains + qDrainCount Q = y.oppManaDrains ∧
          (∀ e, (x.eDur e).impendingDoom = (y.eDur e).impendingDoom ∧
                (x.eDur e).wingClip = (y.eDur e).wingClip ∧
                ((x.eDur e).shackle = false ∧ (x.eDur e).lumbering = false) ∧
                (fate e = .keep →
                  (x.eDur e).weakenCount + qWeakenCount e Q = (y.eDur e).weakenCount ∧
                  (x.eDur e).nerfCount + qNerfCount e Q = (y.eDur e).nerfCount ∧
                  (x.eDur e).rayOfEnfeeblement = false ∧ qHasRay e Q = (y.eDur e).rayOfEnfeeblement ∧
                  (x.eDur e).freezeRay = false ∧ qHasFreeze e Q = (y.eDur e).freezeRay ∧
                  (x.eDur e).lumbering = false ∧ qHasLumb e Q = (y.eDur e).lumbering ∧
                  qHasShackle e Q = (y.eDur e).shackle)) ∧
          (∀ w, (x.fDur w).defMult = (y.fDur w).defMult ∧
                (x.fDur w).defAdd = (y.fDur w).defAdd ∧
                (x.fDur w).wardBonus = (y.fDur w).wardBonus ∧
                (x.fDur w).persistent = (y.fDur w).persistent ∧
                (x.fDur w).taunt = false ∧ (x.fDur w).sticky = false ∧
                (x.fDur w).absorb = false ∧ (x.fDur w).undying = false ∧
                ((x.fDur w).soulCatcher = true → (y.fDur w).soulCatcher = true) ∧
                (w ∈ y.fAlive → w ∈ aliveFin → FullAct.exile w ∉ a :: tl →
                  qHasTaunt w Q = (y.fDur w).taunt ∧
                  qHasSticky w Q = (y.fDur w).sticky ∧
                  qHasAbsorb w Q = (y.fDur w).absorb ∧
                  qHasUndying w Q = (y.fDur w).undying ∧
                  ((x.fDur w).soulCatcher || qHasSC w Q) = (y.fDur w).soulCatcher))
        have hK0 : KeepR sd sa := ⟨hst, hh, hm, hqdr, heR, hfR⟩
        have hKeep_of_same : ∀ {x y x' y' : FullTurnSt U E S H T}, KeepR x y →
            y' = { x' with hand := y'.hand, mana := y'.mana, oppManaDrains := y'.oppManaDrains, eDur := y'.eDur, fDur := y'.fDur } →
            x'.hand = x.hand → x'.mana = x.mana → x'.infMana = x.infMana → x'.oppManaDrains = x.oppManaDrains →
            x'.eDur = x.eDur → x'.fDur = x.fDur →
            y'.hand = y.hand → y'.mana = y.mana → y'.oppManaDrains = y.oppManaDrains →
            y'.eDur = y.eDur → y'.fDur = y.fDur → y'.fAlive = y.fAlive → KeepR x' y' := by
          intro x y x' y' hK hst' h1h h1m h1i h1o h1e h1f h2h h2m h2o h2e h2f h2a
          exact ⟨hst', by rw [h1h, h2h]; exact hK.2.1, by rw [h1m, h2m, h1i]; exact hK.2.2.1,
                 by rw [h1o, h2o]; exact hK.2.2.2.1, by rw [h1e, h2e]; exact hK.2.2.2.2.1,
                 by rw [h1f, h2f, h2a]; exact hK.2.2.2.2.2⟩
        have hKeep_na : ∀ {x y} u, KeepR x y → KeepR (noteAction x u) (noteAction y u) := by
          intro x y u hK
          have hstK := hK.1
          have hlmEq : y.lastMover = x.lastMover := by rw [hstK]
          have hfaEq : y.fAlive = x.fAlive := by rw [hstK]
          cases hlm : x.lastMover with
          | none =>
            have hnx : noteAction x u = x := by simp [noteAction, hlm]
            have hny : noteAction y u = y := by simp [noteAction, hlmEq, hlm]
            rw [hnx, hny]; exact hK
          | some prev =>
            by_cases hc : prev ≠ u ∧ prev ∈ x.fAlive
            · have hnx : noteAction x u = { x with fMoveRem := Function.update x.fMoveRem prev 0 } := by
                simp [noteAction, hlm, hc]
              have hny : noteAction y u = { y with fMoveRem := Function.update y.fMoveRem prev 0 } := by
                simp [noteAction, hlmEq, hlm, hfaEq, hc]
              rw [hnx, hny]
              exact hKeep_of_same hK (by conv_lhs => rw [hstK]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
            · have hnx : noteAction x u = x := by simp [noteAction, hlm, hc]
              have hny : noteAction y u = y := by simp [noteAction, hlmEq, hlm, hfaEq, hc]
              rw [hnx, hny]; exact hK
        have hKeep_kc : ∀ e {x y}, KeepR x y → KeepR (applyKillCore I x e) (applyKillCore I y e) := by
          intro e x y hK; have hstK := hK.1
          generalize y.hand = yh, y.mana = ym, y.oppManaDrains = yo, y.eDur = ye, y.fDur = yf at hstK
          subst hstK; unfold applyKillCore; split_ifs <;> exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        have hKeep_ke : ∀ e {x y}, KeepR x y → KeepR (applyKillEnemy I x e) (applyKillEnemy I y e) := by
          intro e x y hK
          have hid : (x.eDur e).impendingDoom = (y.eDur e).impendingDoom := (hK.2.2.2.2.1 e).1
          have hstK := hK.1
          generalize hye_eq : y.eDur = ye at hstK hid
          generalize y.hand = yh, y.mana = ym, y.oppManaDrains = yo, y.fDur = yf at hstK
          subst hstK; unfold applyKillEnemy; dsimp only
          have hupd : KeepR { x with eSoulCatcher := x.eSoulCatcher.erase e, eDur := Function.update x.eDur e { x.eDur e with impendingDoom := false } }
              { x with eSoulCatcher := x.eSoulCatcher.erase e, hand := yh, mana := ym, oppManaDrains := yo,
                       eDur := Function.update ye e { ye e with impendingDoom := false }, fDur := yf } := by
            refine ⟨rfl, hK.2.1, hK.2.2.1, hK.2.2.2.1, ?_, hK.2.2.2.2.2⟩
            intro e'; by_cases hEq : e' = e
            · subst hEq; simp only [Function.update_self]; have h0 := hK.2.2.2.2.1 e'
              rw [hye_eq] at h0; exact ⟨trivial, h0.2.1, h0.2.2.1, fun hk => by simpa using h0.2.2.2 hk⟩
            · simp only [Function.update_of_ne hEq]; have h0 := hK.2.2.2.2.1 e'; rw [hye_eq] at h0; exact h0
          by_cases hn : I.eNecro e = true
          · simp only [hn, ↓reduceIte]; exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
          · simp only [hn, Bool.false_eq_true, ↓reduceIte]
            by_cases hsc : e ∈ x.eSoulCatcher
            · simp only [hsc, ↓reduceIte, hid]
              split_ifs
              · exact hKeep_kc e hupd
              · exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
            · simp only [hsc, ↓reduceIte]; exact hKeep_kc e hK
        have hKeep_dm : ∀ e d {x y}, KeepR x y → KeepR (applyDirectDmg I x e d) (applyDirectDmg I y e d) := by
          intro e d x y hK; have hstK := hK.1
          generalize y.hand = yh, y.mana = ym, y.oppManaDrains = yo, y.eDur = ye, y.fDur = yf at hstK
          subst hstK; unfold applyDirectDmg; dsimp only; split_ifs
          · exact hKeep_ke e (hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)
          · exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        have hKeep_un : ∀ e p {x y}, KeepR x y → KeepR (applyUnsummonEnemy I x e p) (applyUnsummonEnemy I y e p) := by
          intro e p x y hK
          have hid : (x.eDur e).impendingDoom = (y.eDur e).impendingDoom := (hK.2.2.2.2.1 e).1
          have hstK := hK.1
          generalize hye_eq : y.eDur = ye at hstK hid
          generalize y.hand = yh, y.mana = ym, y.oppManaDrains = yo, y.fDur = yf at hstK
          subst hstK; unfold applyUnsummonEnemy; dsimp only
          by_cases hper : (I.typeStats (I.eType e)).persistent = true
          · simp only [hper, ↓reduceIte]; exact hKeep_dm e (max 1 p) hK
          · simp only [hper, Bool.false_eq_true, ↓reduceIte]
            by_cases hn : I.eNecro e = true
            · simp only [hn, ↓reduceIte]; exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
            · simp only [hn, Bool.false_eq_true, ↓reduceIte]
              by_cases hdo : (x.eDur e).impendingDoom = true
              · have hdoY : (ye e).impendingDoom = true := hid.symm.trans hdo
                simp only [hdo, hdoY, ↓reduceIte]
                have hupd : KeepR { x with eDur := Function.update x.eDur e { x.eDur e with impendingDoom := false } }
                    { x with hand := yh, mana := ym, oppManaDrains := yo,
                             eDur := Function.update ye e { ye e with impendingDoom := false }, fDur := yf } := by
                  refine ⟨rfl, hK.2.1, hK.2.2.1, hK.2.2.2.1, ?_, hK.2.2.2.2.2⟩
                  intro e'; by_cases hEq : e' = e
                  · subst hEq; simp only [Function.update_self]; have h0 := hK.2.2.2.2.1 e'
                    rw [hye_eq] at h0; exact ⟨trivial, h0.2.1, h0.2.2.1, fun hk => by simpa using h0.2.2.2 hk⟩
                  · simp only [Function.update_of_ne hEq]; have h0 := hK.2.2.2.2.1 e'; rw [hye_eq] at h0; exact h0
                exact hKeep_ke e hupd
              · have hdoF : (x.eDur e).impendingDoom = false := Bool.eq_false_iff.mpr hdo
                have hdoYF : (ye e).impendingDoom = false := hid.symm.trans hdoF
                simp only [hdoF, hdoYF, Bool.false_eq_true, ↓reduceIte]
                exact hKeep_of_same hK rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
        have hKeep_cs : ∀ w e d isSt {x y}, KeepR x y → KeepR (applyCombatStrike I x w e d isSt) (applyCombatStrike I y w e d isSt) := by
          intro w e d isSt x y hK
          have hna := hKeep_na w hK
          have hstK := hna.1
          generalize hyh : (noteAction y w).hand = yh, hym : (noteAction y w).mana = ym,
            hyo : (noteAction y w).oppManaDrains = yo, hye : (noteAction y w).eDur = ye,
            hyf : (noteAction y w).fDur = yf at hstK
          clear hyh hym hyo hye hyf
          unfold applyCombatStrike; dsimp only; rw [hstK]
          have hna' : KeepR (noteAction x w) { noteAction x w with hand := yh, mana := ym, oppManaDrains := yo, eDur := ye, fDur := yf } := by
            rw [← hstK]; exact hna
          have h0 : KeepR { noteAction x w with
              fAttacked := insert w (noteAction x w).fAttacked
              fLastTarget := Function.update (noteAction x w).fLastTarget w (some e)
              eCrit := if decide (0 < (noteAction x w).eCrit e) then Function.update (noteAction x w).eCrit e ((noteAction x w).eCrit e - 1) else (noteAction x w).eCrit }
            { noteAction x w with
              fAttacked := insert w (noteAction x w).fAttacked
              fLastTarget := Function.update (noteAction x w).fLastTarget w (some e)
              eCrit := if decide (0 < (noteAction x w).eCrit e) then Function.update (noteAction x w).eCrit e ((noteAction x w).eCrit e - 1) else (noteAction x w).eCrit
              hand := yh, mana := ym, oppManaDrains := yo, eDur := ye, fDur := yf } :=
            hKeep_of_same hna' rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
          by_cases h1 : e ∈ (noteAction x w).eAbsorb
          · simp only [h1, ↓reduceIte]; exact hKeep_of_same h0 rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
          · simp only [h1, ↓reduceIte]
            cases isSt with
            | true => simp only [↓reduceIte]; exact hKeep_un e _ h0
            | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact hKeep_dm e _ h0
        have hKeep_ch : ∀ {sp wc}, sp ∈ sa.hand → KeepR (chargeSpell sd sp wc) (chargeSpell sa sp wc) := by
          intro sp wc hmem
          refine ⟨by simp only [chargeSpell, hrep_eq]; rw [hst], ?_, ?_, hqdr, heR, hfR⟩
          · simp only [chargeSpell, hrep_eq]; split_ifs
            · exact hh
            · rw [hh, Multiset.erase_add_left_pos dropC (Multiset.mem_add.mpr (Or.inl hmem)),
                  Multiset.erase_add_left_pos (defCards Q) hmem]
          · simp only [chargeSpell, hinf_eq]; rw [hm]; ring
        -- Convert `KeepR (apply I sd a) (apply I sa a)` (with `a ≠ .exile w` handled in `exile` case) to `DeferRel ... tl`!
        have hfinish : (∀ w, a ≠ .exile w) → KeepR (apply I sd a) (apply I sa a) →
            DeferRel (apply I sd a) (apply I sa a) tl Q dropC dropM := by
          intro hneEx hK
          refine ⟨hK.1, hK.2.1, hK.2.2.1, hdm, hdnc, hK.2.2.2.1, hK.2.2.2.2.1, ?_, ?_, hQu, hQsc⟩
          · intro w; have h0 := hK.2.2.2.2.2 w
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                   h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1,
                   fun hwA hal hnoex => h0.2.2.2.2.2.2.2.2.2 hwA hal
                     (by intro hm'; rcases List.mem_cons.mp hm' with hEq | ht; exact hneEx w hEq.symm; exact hnoex ht)⟩
          · intro q hq; have ⟨hp, hspec⟩ := hQw q hq
            refine ⟨hp, ?_⟩
            cases q with
            | castTaunt w | castSticky w | castAbsorb w | castUndying w | castSoulCatcher w =>
              obtain ⟨hwA, hwF, hwNE, hwM, hwB⟩ := hspec
              have hstW := hQ_step_of_pure w hwA hwNE
              exact ⟨hstW.1, hwF, fun h => hwNE (List.mem_cons_of_mem _ h), hstW.2.1.trans hwM, hstW.2.2 hwB⟩
            | _ => exact hspec
        have hstep_ok : enabled I sd a ∧ DeferRel (apply I sd a) (apply I sa a) tl Q dropC dropM := by
          cases a with
          | discard _ => exact absurd trivial ha_cl.1
          | castManaWell => exact absurd rfl ha_cl.2
          | castDrain | castRayOfEnfeeblement _ | castFreezeRay _ | castLumbering _ | castShackle _
          | castTaunt _ | castSticky _ | castAbsorb _ | castUndying _ =>
            exact absurd trivial hndef
          | exile w =>
            refine ⟨by rw [hst] at henA; exact henA, ?_, hh, hm, hdm, hdnc, hqdr, heR, ?_, ?_, hQu, hQsc⟩
            · simp only [apply]; rw [hst]
            · intro w'; have h0 := hfR w'
              refine ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                      h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hnoex => ?_⟩
              simp only [apply, Finset.mem_erase] at hwA
              exact h0.2.2.2.2.2.2.2.2.2 hwA.2 hal
                (by intro hm'; rcases List.mem_cons.mp hm' with hEq | ht; exact hwA.1 (by injection hEq); exact hnoex ht)
            · intro q hq; have ⟨hp, hspec⟩ := hQw q hq
              refine ⟨hp, ?_⟩
              cases q with
              | castTaunt w' | castSticky w' | castAbsorb w' | castUndying w' | castSoulCatcher w' =>
                obtain ⟨hwA, hwF, hwNE, hwM, hwB⟩ := hspec
                have hneW : w' ≠ w := fun h => hwNE (by rw [h]; exact List.mem_cons_self)
                exact ⟨Finset.mem_erase.mpr ⟨hneW, hwA⟩, hwF, fun h => hwNE (List.mem_cons_of_mem _ h), hwM, hwB⟩
              | _ => exact hspec
          | move w h steps =>
            have hen_sd : enabled I sd (.move w h steps) := by
              obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := henA
              rw [hst] at h1 h2 h3 h4 h6 h8
              refine ⟨h1, h2, h3, h4, ?_, h6, ?_, h8⟩
              · intro hloc; apply h5; unfold friendlyStickyLocked at hloc ⊢
                rw [hst, hmin_sd_eq]; exact hloc
              · rw [hst, hfs_sd_eq] at h7; exact h7
            refine ⟨hen_sd, hfinish (fun _ h => by cases h) ?_⟩
            have hna := hKeep_na w hK0
            have hst' := hna.1
            generalize hyh : (noteAction sa w).hand = yh, hym : (noteAction sa w).mana = ym,
              hyo : (noteAction sa w).oppManaDrains = yo, hye : (noteAction sa w).eDur = ye,
              hyf : (noteAction sa w).fDur = yf at hst'
            clear hyh hym hyo hye hyf
            have hna' : KeepR (noteAction sd w) { noteAction sd w with hand := yh, mana := ym, oppManaDrains := yo, eDur := ye, fDur := yf } := by
              rw [← hst']; exact hna
            simp only [apply]; rw [hst']; exact hKeep_of_same hna' rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
          | moveCycle M dest =>
            have hen_sd : enabled I sd (.moveCycle M dest) := by
              obtain ⟨h1, h2, h3, h4, h5⟩ := henA
              refine ⟨h1, h2, fun w hw => ?_, by rw [hst] at h4; exact h4, h5⟩
              obtain ⟨ha1, ha2, ha3, ha4, ha5, ha6⟩ := h3 w hw
              rw [hst] at ha1 ha2 ha3 ha4
              refine ⟨ha1, ha2, ha3, ha4, ?_, ?_⟩
              · intro hloc; apply ha5; unfold friendlyStickyLocked at hloc ⊢
                rw [hst, hmin_sd_eq]; exact hloc
              · rw [hst, hfs_sd_eq] at ha6; exact ha6
            refine ⟨hen_sd, hfinish (fun _ h => by cases h) ?_⟩
            exact hKeep_of_same hK0 (by simp only [apply]; rw [hst]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
          | attack w e fa =>
            have hen_sd : enabled I sd (.attack w e fa) := by
              obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := henA
              rw [hst] at h1 h2 h4 h5
              refine ⟨h1, h2, ?_, h4, h5, ?_, ?_, ?_⟩
              · rw [hst, hfs_sd_eq] at h3; exact h3
              · rw [hst, hfs_sd_eq] at h6; exact h6
              · rw [hst, hfs_sd_eq] at h7; exact h7
              · unfold tauntAllows at h8 ⊢; rw [hst, hmin_sd_eq] at h8; exact h8
            refine ⟨hen_sd, hfinish (fun _ h => by cases h) ?_⟩
            simp only [apply, hfStats_eq w]
            by_cases hst1 : 0 < (fStats I sa w).starCount
            · simp only [hst1, ↓reduceIte]
              exact hKeep_cs w e 1 true (hKeep_of_same hK0 (by rw [hst]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)
            · simp only [hst1, ↓reduceIte]
              by_cases hfl1 : (fStats I sa w).flurry = true
              · simp only [hfl1, ↓reduceIte]
                exact hKeep_cs w e fa false (hKeep_of_same hK0 (by rw [hst]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)
              · simp only [hfl1]
                exact hKeep_cs w e _ false hK0
          | spawnUnit slot t h anc =>
            have hen_sd : enabled I sd (.spawnUnit slot t h anc) := by
              obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := henA
              rw [hst] at h1 h2 h3 h4 h5 h6
              refine ⟨h1, h2, h3, h4, h5, h6, ?_⟩
              rw [hst, hfs_sd_eq] at h7; exact h7
            refine ⟨hen_sd, hfinish (fun _ h => by cases h) ?_⟩
            have hna := hKeep_na anc hK0
            have hst' := hna.1
            have hnot_in := hQ_not_in_of_dead hrel (Sum.inr slot) henA.1
            have hfs_na : fStats I (noteAction sd anc) anc = fStats I (noteAction sa anc) anc := by
              simp only [fStats, noteAction_fType, noteAction_fDur, noteAction_fSpawnGrant]
              exact hfStats_eq anc
            have hpos_na : (noteAction sa anc).fPos anc = (noteAction sd anc).fPos anc := by rw [hst']
            have hlg_na : (noteAction sa anc).fLesserGrant anc = (noteAction sd anc).fLesserGrant anc := by rw [hst']
            simp only [apply, hfs_na, hpos_na, hlg_na]
            refine ⟨by rw [hst'], hna.2.1, hna.2.2.1, hna.2.2.2.1, hna.2.2.2.2.1, fun w => ?_⟩
            by_cases hw : w = Sum.inr slot
            · subst hw; simp [Function.update_self, FriendlyDurs.empty, hnot_in]
            · simp only [Function.update_of_ne hw]
              have h0 := hna.2.2.2.2.2 w
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hnoex =>
                       h0.2.2.2.2.2.2.2.2.2 ((Finset.mem_insert.mp hwA).resolve_left hw) hal hnoex⟩
          | castFester e =>
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, by rw [hst] at henA; exact henA.2.2.1, hpay_lift henA.2.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_dm e 1 (hKeep_ch henA.2.2.2.1))⟩
          | castDismember e =>
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, by rw [hst] at henA; exact henA.2.2.1, hpay_lift henA.2.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_dm e 3 (hKeep_ch henA.2.2.2.1))⟩
          | castUnsummon e =>
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, by rw [hst] at henA; exact henA.2.2.1, hpay_lift henA.2.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_un e 1 (hKeep_ch henA.2.2.2.1))⟩
          | castCriticalHit e =>
            have hc := hKeep_ch (sp := .critical_hit) (wc := (I.typeStats (I.eType e)).ward) henA.2.2.1
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, hpay_lift henA.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castCleave w e =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := henA
            rw [hst] at h1 h3 h4 h5 h6 h8
            refine ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, h5, h6, h7, h8, hfStats_eq w ▸ h9,
                     by rw [hst, hfs_sd_eq] at h10; exact h10,
                     by unfold tauntAllows at h11 ⊢; rw [hst, hmin_sd_eq] at h11; exact h11,
                     hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) (hKeep_cs w e 1 false (hKeep_ch hpay.1))⟩
          | castSunder w e =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := henA
            rw [hst] at h1 h3 h4 h5 h6 h8
            refine ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, h5, h6, h7, h8, hfStats_eq w ▸ h9,
                     by rw [hst, hfs_sd_eq] at h10; exact h10,
                     by unfold tauntAllows at h11 ⊢; rw [hst, hmin_sd_eq] at h11; exact h11,
                     hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) (hKeep_cs w e 2 false (hKeep_ch hpay.1))⟩
          | castIntoTheVoid w e =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := henA
            rw [hst] at h1 h3 h4 h5 h6 h8
            refine ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, h5, h6, h7, h8, hfStats_eq w ▸ h9,
                     by rw [hst, hfs_sd_eq] at h10; exact h10,
                     by unfold tauntAllows at h11 ⊢; rw [hst, hmin_sd_eq] at h11; exact h11,
                     hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) (hKeep_cs w e 1 true (hKeep_ch hpay.1))⟩
          | castUnholyMight w e =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hpay⟩ := henA
            rw [hst] at h1 h3 h4 h5 h6 h8 h10
            refine ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, h5, h6, h7, h8, hfStats_eq w ▸ h9, h10,
                     by rw [hst, hfs_sd_eq] at h11; exact h11, hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) (hKeep_cs w e 1 true (hKeep_ch hpay.1))⟩
          | castStumble e h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := henA
            have hc := hKeep_ch (sp := .stumble) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3 h4 h5
            exact ⟨⟨h1, h2, h3, h4, h5, heCanEnter e h h6, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castDoubleStumble e h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := henA
            have hc := hKeep_ch (sp := .double_stumble) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3 h4 h5
            exact ⟨⟨h1, h2, h3, h4, h5, heCanEnter e h h6, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castForceBack e h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := henA
            have hc := hKeep_ch (sp := .force_back) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3 h4 h5
            exact ⟨⟨h1, h2, h3, h4, h5, heCanEnter e h h6, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castWildCardDmg e =>
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, by rw [hst] at henA; exact henA.2.2.1, hpay_lift henA.2.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_dm e 1 (hKeep_ch henA.2.2.2.1))⟩
          | castWildCardUnsummon e =>
            exact ⟨⟨by rw [hst] at henA; exact henA.1, henA.2.1, by rw [hst] at henA; exact henA.2.2.1, hpay_lift henA.2.2.2⟩,
                   hfinish (fun _ h => by cases h) (hKeep_un e 1 (hKeep_ch henA.2.2.2.1))⟩
          | castWildCardMove e h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := henA
            have hc := hKeep_ch (sp := .wild_card) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3 h4 h5
            exact ⟨⟨h1, h2, h3, h4, h5, heCanEnter e h h6, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castTrap e h =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hc := hKeep_ch (sp := .trap) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            have hdmgEq : sa.eDmg e = sd.eDmg e := by rw [hst]
            refine ⟨⟨by rw [hst] at h1; exact h1, h2, by rw [hst] at h3; exact h3, fun hlt => ?_, hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) ?_⟩
            · have ⟨ha1, ha2, ha3⟩ := h4 (by rw [hdmgEq]; exact hlt)
              rw [hst] at ha1 ha2; exact ⟨ha1, ha2, heCanEnter e h ha3⟩
            · simp only [apply]
              have hdmgCh : (chargeSpell sa .trap (I.typeStats (I.eType e)).ward).eDmg e =
                  (chargeSpell sd .trap (I.typeStats (I.eType e)).ward).eDmg e := hdmgEq
              rw [hdmgCh]
              by_cases hlt : (chargeSpell sd .trap (I.typeStats (I.eType e)).ward).eDmg e + 1 < I.eHp e
              · simp only [hlt, ↓reduceIte]
                have hd := hKeep_dm e 1 hc
                exact hKeep_of_same hd (by conv_lhs => rw [hd.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
              · simp only [hlt, ↓reduceIte]; exact hKeep_dm e 1 hc
          | castImpendingDoom e =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hc := hKeep_ch (sp := .impending_doom) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3
            refine ⟨⟨h1, h2, h3, heBan_eq e ▸ h4, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, ?_, hc.2.2.2.2.2⟩
            intro e'; by_cases hEq : e' = e
            · subst hEq; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.1 e'
              exact ⟨trivial, h0.2.1, h0.2.2.1, fun hk => by simpa using h0.2.2.2 hk⟩
            · simp only [apply, Function.update_of_ne hEq]; exact hc.2.2.2.2.1 e'
          | castNormalize τ =>
            have hc := hKeep_ch (sp := .normalize) (wc := 0) henA.1
            exact ⟨hpay_lift henA,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castTerrain τ anc h =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hna := hKeep_na anc (hKeep_ch (sp := τ.spellId) (wc := 0) hpay.1)
            rw [hst] at h1 h2 h3 h4
            exact ⟨⟨h1, h2, h3, h4, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hna (by simp only [apply]; rw [hna.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castTerraformFriendly τ anc h =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hna := hKeep_na anc (hKeep_ch (sp := .terraform) (wc := 0) hpay.1)
            rw [hst] at h1 h2 h3 h4
            exact ⟨⟨h1, h2, h3, h4, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hna (by simp only [apply]; rw [hna.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castTerraformEnemy τ anc h =>
            obtain ⟨h1, h2, h3, hpay⟩ := henA
            have hc := hKeep_ch (sp := .terraform) (wc := (I.typeStats (I.eType anc)).ward) hpay.1
            rw [hst] at h1 h2 h3
            exact ⟨⟨h1, h2, h3, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castReposition w h =>
            obtain ⟨h1, h2, h3, h4, h5, hpay⟩ := henA
            have hc := hKeep_ch (sp := .reposition) (wc := 0) hpay.1
            rw [hst] at h1 h3 h4
            exact ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, by rw [hst, hfs_sd_eq] at h5; exact h5, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castPortal w₁ w₂ =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, hpay⟩ := henA
            have hc := hKeep_ch (sp := .portal) (wc := 0) hpay.1
            rw [hst] at h1 h2
            exact ⟨⟨h1, h2, h3, hfIsMinion_eq w₁ ▸ h4, hfIsMinion_eq w₂ ▸ h5,
                    by rw [hst, hfs_sd_eq] at h6; exact h6,
                    by rw [hst, hfs_sd_eq] at h7; exact h7, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castRetreat w h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, hpay⟩ := henA
            have hc := hKeep_ch (sp := .retreat) (wc := 0) hpay.1
            rw [hst] at h1 h3 h4 h5
            exact ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, h4, h5, by rw [hst, hfs_sd_eq] at h6; exact h6, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castSpawnGrant w =>
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .spawn) (wc := 0) hpay.1
            exact ⟨⟨by rw [hst] at h1; exact h1, hfIsMinion_eq w ▸ h2, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castLesserSpawn w =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hc := hKeep_ch (sp := .lesser_spawn) (wc := 0) hpay.1
            rw [hst] at h1 h3
            exact ⟨⟨h1, hfIsMinion_eq w ▸ h2, h3, lt_of_le_of_lt (hfBan_le w) h4, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castFarspawn w =>
            obtain ⟨h1, h2, h3, hpay⟩ := henA
            have hc := hKeep_ch (sp := .farspawn) (wc := 0) hpay.1
            rw [hst] at h1 h2
            exact ⟨⟨h1, h2, lt_of_le_of_lt (hfBan_le w) h3, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castRaiseZombie anc slot h =>
            obtain ⟨h1, h2, h3, h4, h5, h6, h7, hpay⟩ := henA
            have hna := hKeep_na anc (hKeep_ch (sp := .raise_zombie) (wc := 0) hpay.1)
            have hst' := hna.1
            have hnot_in := hQ_not_in_of_dead hrel (Sum.inr slot) h1
            rw [hst] at h1 h2 h4 h5 h6 h7
            refine ⟨⟨h1, h2, hfIsMinion_eq anc ▸ h3, h4, h5, h6, h7, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            have hpos_na : (noteAction (chargeSpell sa .raise_zombie 0) anc).fPos anc =
                (noteAction (chargeSpell sd .raise_zombie 0) anc).fPos anc := by rw [hst']
            simp only [apply, hpos_na]
            refine ⟨by rw [hst'], hna.2.1, hna.2.2.1, hna.2.2.2.1, hna.2.2.2.2.1, fun w => ?_⟩
            by_cases hw : w = Sum.inr slot
            · subst hw; simp [Function.update_self, FriendlyDurs.empty, hnot_in]
            · simp only [Function.update_of_ne hw]
              have h0 := hna.2.2.2.2.2 w
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hnoex =>
                       h0.2.2.2.2.2.2.2.2.2 ((Finset.mem_insert.mp hwA).resolve_left hw) hal hnoex⟩
          | castShield w =>
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .shield) (wc := 0) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, hfIsMinion_eq w ▸ h2, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1, fun w' => ?_⟩
            by_cases hw : w' = w
            · subst hw; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.2 w'
              exact ⟨by rw [h0.1], by rw [h0.2.1], by rw [h0.2.2.1], h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2⟩
            · simp only [apply, Function.update_of_ne hw]; exact hc.2.2.2.2.2 w'
          | castProtection w =>
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .protection) (wc := 0) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, hfIsMinion_eq w ▸ h2, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1, fun w' => ?_⟩
            by_cases hw : w' = w
            · subst hw; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.2 w'
              exact ⟨h0.1, by rw [h0.2.1], h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2⟩
            · simp only [apply, Function.update_of_ne hw]; exact hc.2.2.2.2.2 w'
          | castPersistent w =>
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .persistent) (wc := 0) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, hfIsMinion_eq w ▸ h2, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1, fun w' => ?_⟩
            by_cases hw : w' = w
            · subst hw; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.2 w'
              exact ⟨h0.1, h0.2.1, h0.2.2.1, trivial, h0.2.2.2.2.1, h0.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2⟩
            · simp only [apply, Function.update_of_ne hw]; exact hc.2.2.2.2.2 w'
          | castWeaken e =>
            have hneKeep : fate e ≠ .keep := hndef
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .weaken) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, h2, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, ?_, hc.2.2.2.2.2⟩
            intro e'; by_cases hEq : e' = e
            · subst hEq; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.1 e'
              exact ⟨h0.1, h0.2.1, h0.2.2.1, fun hk => absurd hk hneKeep⟩
            · simp only [apply, Function.update_of_ne hEq]; exact hc.2.2.2.2.1 e'
          | castNerf e =>
            have hneKeep : fate e ≠ .keep := hndef
            obtain ⟨h1, h2, hpay⟩ := henA
            have hc := hKeep_ch (sp := .nerf) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, h2, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, ?_, hc.2.2.2.2.2⟩
            intro e'; by_cases hEq : e' = e
            · subst hEq; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.1 e'
              exact ⟨h0.1, h0.2.1, h0.2.2.1, fun hk => absurd hk hneKeep⟩
            · simp only [apply, Function.update_of_ne hEq]; exact hc.2.2.2.2.1 e'
          | castWingClip e =>
            obtain ⟨h1, h2, h3, h4, hpay⟩ := henA
            have hc := hKeep_ch (sp := .wing_clip) (wc := (I.typeStats (I.eType e)).ward) hpay.1
            rw [hst] at h1 h3 h4
            refine ⟨⟨h1, h2, h3, h4, hpay_lift hpay⟩, hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, ?_, hc.2.2.2.2.2⟩
            intro e'; by_cases hEq : e' = e
            · subst hEq; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.1 e'
              exact ⟨h0.1, trivial, h0.2.2.1, fun hk => by simpa using h0.2.2.2 hk⟩
            · simp only [apply, Function.update_of_ne hEq]; exact hc.2.2.2.2.1 e'
          | castSoulCatcher w =>
            obtain ⟨h1, h2, h3, hpay⟩ := henA
            have hc := hKeep_ch (sp := .soul_catcher) (wc := 0) hpay.1
            refine ⟨⟨by rw [hst] at h1; exact h1, hfIsMinion_eq w ▸ h2, lt_of_le_of_lt (hfBan_le w) h3, hpay_lift hpay⟩,
                    hfinish (fun _ h => by cases h) ?_⟩
            refine ⟨by simp only [apply]; rw [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1, fun w' => ?_⟩
            by_cases hw : w' = w
            · subst hw; simp only [apply, Function.update_self]; have h0 := hc.2.2.2.2.2 w'
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                     h0.2.2.2.2.2.2.2.1, fun _ => trivial, fun hwA hal hnoex => by
                       have hpre := h0.2.2.2.2.2.2.2.2.2 hwA hal hnoex
                       exact ⟨hpre.1, hpre.2.1, hpre.2.2.1, hpre.2.2.2.1, by simp⟩⟩
            · simp only [apply, Function.update_of_ne hw]; exact hc.2.2.2.2.2 w'
          | castBlockade anc h =>
            obtain ⟨h1, h2, h3, h4, h5, hpay⟩ := henA
            have hc := hKeep_ch (sp := .blockade) (wc := 0) hpay.1
            rw [hst] at h1 h2 h3 h4 h5
            exact ⟨⟨h1, h2, h3, h4, h5, hpay_lift hpay⟩,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
          | castRepeat =>
            have hc := hKeep_ch (sp := .repeat) (wc := 0) henA.1
            exact ⟨hpay_lift henA,
                   hfinish (fun _ h => by cases h) (hKeep_of_same hc (by simp only [apply]; rw [hc.1]) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl)⟩
        obtain ⟨hen_sd, hrel'⟩ := hstep_ok
        obtain ⟨core, Q', dropC', dropM', s_core, hcl', hex', hrel_end⟩ :=
          ih htl_cl (apply I sd a) Q dropC dropM hrel'
        exact ⟨a :: core, Q', dropC', dropM', s_core,
               by intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exact ⟨ha_cl.1, ha_cl.2, hndef⟩; exact hcl' x hx',
               .cons hen_sd hex', hrel_end⟩
      -- Now dispatch on `a`!
      cases a with
      | castDrain =>
        exact hdefer_act trivial (fun _ h => by cases h) rfl henA.1 rfl
          (by simp [apply, chargeSpell, qDrainCount, ← hrel.2.2.2.2.2.1]; omega)
          (fun e => by have h0 := hrel.2.2.2.2.2.2.1 e; exact ⟨h0.1, h0.2.1, fun hk => by have h1 := h0.2.2.2 hk; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
          (fun w => by have h0 := hrel.2.2.2.2.2.2.2.1 w; exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩)
          trivial (fun _ _ => trivial) hrel.2.2.2.2.2.2.2.2.2.2
      | castWeaken e =>
        by_cases hk : fate e = .keep
        · exact hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl
            hrel.2.2.2.2.2.1
            (fun e' => by
              have h0 := hrel.2.2.2.2.2.2.1 e'
              by_cases hEq : e' = e
              · subst hEq; simp only [apply, chargeSpell, Function.update_self]
                exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp only [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, ↓reduceIte]; exact ⟨by omega, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩
              · simp only [apply, chargeSpell, Function.update_of_ne hEq]
                have hne' : e ≠ e' := Ne.symm hEq
                exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp only [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', ↓reduceIte, add_zero]; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            (fun w => by have h0 := hrel.2.2.2.2.2.2.2.1 w; exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩)
            ⟨hk, henA.2.1⟩ (fun _ _ => trivial) hrel.2.2.2.2.2.2.2.2.2.2
        · exact hkeep hk (fun _ h => by cases h)
      | castNerf e =>
        by_cases hk : fate e = .keep
        · exact hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl
            hrel.2.2.2.2.2.1
            (fun e' => by
              have h0 := hrel.2.2.2.2.2.2.1 e'
              by_cases hEq : e' = e
              · subst hEq; simp only [apply, chargeSpell, Function.update_self]
                exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp only [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, ↓reduceIte]; exact ⟨h1.1, by omega, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩
              · simp only [apply, chargeSpell, Function.update_of_ne hEq]
                have hne' : e ≠ e' := Ne.symm hEq
                exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp only [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', ↓reduceIte, add_zero]; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            (fun w => by have h0 := hrel.2.2.2.2.2.2.2.1 w; exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩)
            ⟨hk, henA.2.1⟩ (fun _ _ => trivial) hrel.2.2.2.2.2.2.2.2.2.2
        · exact hkeep hk (fun _ h => by cases h)
      | castRayOfEnfeeblement e =>
        by_cases hkeep_q : fate e = .keep ∧ qHasRay e Q = false
        · refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl hrel.2.2.2.2.2.1 ?_ ?_ ⟨hkeep_q.1, henA.2.1⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro e'; have h0 := hrel.2.2.2.2.2.2.1 e'
            by_cases hEq : e' = e
            · subst hEq; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, h1.1, h1.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne' : e ≠ e' := Ne.symm hEq
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
          · intro w; have h0 := hrel.2.2.2.2.2.2.2.1 w
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩
          · intro q hq; cases q with
            | castRayOfEnfeeblement e₂ =>
              intro hEq; subst hEq
              have htrue := qHasRay_of_mem hq
              rw [hkeep_q.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .ray_of_enfeeblement (I.typeStats (I.eType e)).ward (fun _ h => by cases h) rfl rfl rfl rfl ?_ ?_ henA.2.2.1
          · intro e'; by_cases hEq : e' = e
            · subst e'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hk => ?_⟩
              have hqT : qHasRay e Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hk, hf⟩)
              have halr : (sa.eDur e).rayOfEnfeeblement = true := (hrel.2.2.2.2.2.2.1 e).2.2.2 hk |>.2.2.2.1.symm.trans hqT
              simp only [apply, chargeSpell, Function.update_self]
              cases hcur : sa.eDur e; simp [hcur] at halr; simp [halr]
            · simp [apply, chargeSpell, Function.update_of_ne hEq]
          · intro w; exact ⟨rfl, rfl, rfl, rfl, id, fun _ _ _ => rfl⟩
      | castFreezeRay e =>
        by_cases hkeep_q : fate e = .keep ∧ qHasFreeze e Q = false
        · refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl hrel.2.2.2.2.2.1 ?_ ?_ ⟨hkeep_q.1, henA.2.1⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro e'; have h0 := hrel.2.2.2.2.2.2.1 e'
            by_cases hEq : e' = e
            · subst hEq; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne' : e ≠ e' := Ne.symm hEq
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
          · intro w; have h0 := hrel.2.2.2.2.2.2.2.1 w
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩
          · intro q hq; cases q with
            | castFreezeRay e₂ =>
              intro hEq; subst hEq
              have htrue := qHasFreeze_of_mem hq
              rw [hkeep_q.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .freeze_ray (I.typeStats (I.eType e)).ward (fun _ h => by cases h) rfl rfl rfl rfl ?_ ?_ henA.2.2.1
          · intro e'; by_cases hEq : e' = e
            · subst e'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hk => ?_⟩
              have hqT : qHasFreeze e Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hk, hf⟩)
              have halr : (sa.eDur e).freezeRay = true := (hrel.2.2.2.2.2.2.1 e).2.2.2 hk |>.2.2.2.2.2.1.symm.trans hqT
              simp only [apply, chargeSpell, Function.update_self]
              cases hcur : sa.eDur e; simp [hcur] at halr; simp [halr]
            · simp [apply, chargeSpell, Function.update_of_ne hEq]
          · intro w; exact ⟨rfl, rfl, rfl, rfl, id, fun _ _ _ => rfl⟩
      | castLumbering e =>
        by_cases hkeep_q : fate e = .keep ∧ qHasLumb e Q = false
        · refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl hrel.2.2.2.2.2.1 ?_ ?_ ⟨hkeep_q.1, henA.2.1⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro e'; have h0 := hrel.2.2.2.2.2.2.1 e'
            by_cases hEq : e' = e
            · subst hEq; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne' : e ≠ e' := Ne.symm hEq
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
          · intro w; have h0 := hrel.2.2.2.2.2.2.2.1 w
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩
          · intro q hq; cases q with
            | castLumbering e₂ =>
              intro hEq; subst hEq
              have htrue := qHasLumb_of_mem hq
              rw [hkeep_q.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .lumbering (I.typeStats (I.eType e)).ward (fun _ h => by cases h) rfl rfl rfl rfl ?_ ?_ henA.2.2.1
          · intro e'; by_cases hEq : e' = e
            · subst e'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hk => ?_⟩
              have hqT : qHasLumb e Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hk, hf⟩)
              have halr : (sa.eDur e).lumbering = true := (hrel.2.2.2.2.2.2.1 e).2.2.2 hk |>.2.2.2.2.2.2.2.1.symm.trans hqT
              simp only [apply, chargeSpell, Function.update_self]
              cases hcur : sa.eDur e; simp [hcur] at halr; simp [halr]
            · simp [apply, chargeSpell, Function.update_of_ne hEq]
          · intro w; exact ⟨rfl, rfl, rfl, rfl, id, fun _ _ _ => rfl⟩
      | castShackle e =>
        by_cases hkeep_q : fate e = .keep ∧ qHasShackle e Q = false
        · refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.1 rfl hrel.2.2.2.2.2.1 ?_ ?_ ⟨hkeep_q.1, henA.2.1⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro e'; have h0 := hrel.2.2.2.2.2.2.1 e'
            by_cases hEq : e' = e
            · subst hEq; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne' : e ≠ e' := Ne.symm hEq
              exact ⟨h0.1, h0.2.1, fun hk' => by have h1 := h0.2.2.2 hk'; simp [qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, hne', h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2]⟩
          · intro w; have h0 := hrel.2.2.2.2.2.2.2.1 w
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)⟩
          · intro q hq; cases q with
            | castShackle e₂ =>
              intro hEq; subst hEq
              have htrue := qHasShackle_of_mem hq
              rw [hkeep_q.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .shackle (I.typeStats (I.eType e)).ward (fun _ h => by cases h) rfl rfl rfl rfl ?_ ?_ henA.2.2.1
          · intro e'; by_cases hEq : e' = e
            · subst e'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hk => ?_⟩
              have hqT : qHasShackle e Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hk, hf⟩)
              have halr : (sa.eDur e).shackle = true := (hrel.2.2.2.2.2.2.1 e).2.2.2 hk |>.2.2.2.2.2.2.2.2.symm.trans hqT
              simp only [apply, chargeSpell, Function.update_self]
              cases hcur : sa.eDur e; simp [hcur] at halr; simp [halr]
            · simp [apply, chargeSpell, Function.update_of_ne hEq]
          · intro w; exact ⟨rfl, rfl, rfl, rfl, id, fun _ _ _ => rfl⟩
      | castTaunt w =>
        by_cases hkeep_q : w ∈ aliveFin ∧ FullAct.exile w ∉ tl ∧ qHasTaunt w Q = false
        · have hb3 : fBannerCount I (apply I sa (.castTaunt w)) w ≤ 3 :=
            fullExec_fBannerCount_le_three I (.cons henA (.nil _)) w (Nat.le_of_lt henA.2.2.1)
          refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.2.1 rfl hrel.2.2.2.2.2.1
            (fun e => by have h0 := hrel.2.2.2.2.2.2.1 e; exact ⟨h0.1, h0.2.1, fun hk => by have h1 := h0.2.2.2 hk; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            ?_ ⟨henA.1, hkeep_q.1, hkeep_q.2.1, henA.2.1, hb3⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro w'; have h0 := hrel.2.2.2.2.2.2.2.1 w'
            by_cases hw : w' = w
            · subst hw; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne' : w ≠ w' := Ne.symm hw
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, hne', h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
          · intro q hq; cases q with
            | castTaunt w₂ =>
              intro hEq; subst hEq
              have htrue := qHasTaunt_of_mem hq
              rw [hkeep_q.2.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .taunt 0 (fun _ h => by cases h) rfl rfl rfl rfl
            (fun _ => ⟨rfl, rfl, fun _ => rfl⟩) ?_ henA.2.2.2.1
          intro w'; by_cases hw : w' = w
          · subst w'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hwA hal hne => ?_⟩
            have hqT : qHasTaunt w Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hal, hne, hf⟩)
            have halr : (sa.fDur w).taunt = true :=
              ((hrel.2.2.2.2.2.2.2.1 w).2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)).1.symm.trans hqT
            simp only [apply, chargeSpell, Function.update_self]
            cases hcur : sa.fDur w; simp [hcur] at halr; simp [halr]
          · simp [apply, chargeSpell, Function.update_of_ne hw]
      | castSticky w =>
        by_cases hkeep_q : w ∈ aliveFin ∧ FullAct.exile w ∉ tl ∧ qHasSticky w Q = false
        · have hb3 : fBannerCount I (apply I sa (.castSticky w)) w ≤ 3 :=
            fullExec_fBannerCount_le_three I (.cons henA (.nil _)) w (Nat.le_of_lt henA.2.2.1)
          refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.2.1 rfl hrel.2.2.2.2.2.1
            (fun e => by have h0 := hrel.2.2.2.2.2.2.1 e; exact ⟨h0.1, h0.2.1, fun hk => by have h1 := h0.2.2.2 hk; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            ?_ ⟨henA.1, hkeep_q.1, hkeep_q.2.1, henA.2.1, hb3⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro w'; have h0 := hrel.2.2.2.2.2.2.2.1 w'
            by_cases hw : w' = w
            · subst hw; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, h1.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne' : w ≠ w' := Ne.symm hw
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, hne', h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
          · intro q hq; cases q with
            | castSticky w₂ =>
              intro hEq; subst hEq
              have htrue := qHasSticky_of_mem hq
              rw [hkeep_q.2.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .sticky 0 (fun _ h => by cases h) rfl rfl rfl rfl
            (fun _ => ⟨rfl, rfl, fun _ => rfl⟩) ?_ henA.2.2.2.1
          intro w'; by_cases hw : w' = w
          · subst w'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hwA hal hne => ?_⟩
            have hqT : qHasSticky w Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hal, hne, hf⟩)
            have halr : (sa.fDur w).sticky = true :=
              ((hrel.2.2.2.2.2.2.2.1 w).2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)).2.1.symm.trans hqT
            simp only [apply, chargeSpell, Function.update_self]
            cases hcur : sa.fDur w; simp [hcur] at halr; simp [halr]
          · simp [apply, chargeSpell, Function.update_of_ne hw]
      | castAbsorb w =>
        by_cases hkeep_q : w ∈ aliveFin ∧ FullAct.exile w ∉ tl ∧ qHasAbsorb w Q = false
        · have hb3 : fBannerCount I (apply I sa (.castAbsorb w)) w ≤ 3 :=
            fullExec_fBannerCount_le_three I (.cons henA (.nil _)) w (Nat.le_of_lt henA.2.2.1)
          refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.2.1 rfl hrel.2.2.2.2.2.1
            (fun e => by have h0 := hrel.2.2.2.2.2.2.1 e; exact ⟨h0.1, h0.2.1, fun hk => by have h1 := h0.2.2.2 hk; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            ?_ ⟨henA.1, hkeep_q.1, hkeep_q.2.1, henA.2.1, hb3⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro w'; have h0 := hrel.2.2.2.2.2.2.2.1 w'
            by_cases hw : w' = w
            · subst hw; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne' : w ≠ w' := Ne.symm hw
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, hne', h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
          · intro q hq; cases q with
            | castAbsorb w₂ =>
              intro hEq; subst hEq
              have htrue := qHasAbsorb_of_mem hq
              rw [hkeep_q.2.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .absorb 0 (fun _ h => by cases h) rfl rfl rfl rfl
            (fun _ => ⟨rfl, rfl, fun _ => rfl⟩) ?_ henA.2.2.2.1
          intro w'; by_cases hw : w' = w
          · subst w'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hwA hal hne => ?_⟩
            have hqT : qHasAbsorb w Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hal, hne, hf⟩)
            have halr : (sa.fDur w).absorb = true :=
              ((hrel.2.2.2.2.2.2.2.1 w).2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)).2.2.1.symm.trans hqT
            simp only [apply, chargeSpell, Function.update_self]
            cases hcur : sa.fDur w; simp [hcur] at halr; simp [halr]
          · simp [apply, chargeSpell, Function.update_of_ne hw]
      | castUndying w =>
        by_cases hkeep_q : w ∈ aliveFin ∧ FullAct.exile w ∉ tl ∧ qHasUndying w Q = false
        · have hb3 : fBannerCount I (apply I sa (.castUndying w)) w ≤ 3 :=
            fullExec_fBannerCount_le_three I (.cons henA (.nil _)) w (Nat.le_of_lt henA.2.2.1)
          refine hdefer_act trivial (fun _ h => by cases h) rfl henA.2.2.2.1 rfl hrel.2.2.2.2.2.1
            (fun e => by have h0 := hrel.2.2.2.2.2.2.1 e; exact ⟨h0.1, h0.2.1, fun hk => by have h1 := h0.2.2.2 hk; exact ⟨h1.1, h1.2.1, h1.2.2.2.1, h1.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.2⟩⟩)
            ?_ ⟨henA.1, hkeep_q.1, hkeep_q.2.1, henA.2.1, hb3⟩ ?_ hrel.2.2.2.2.2.2.2.2.2.2
          · intro w'; have h0 := hrel.2.2.2.2.2.2.2.1 w'
            by_cases hw : w' = w
            · subst hw; simp only [apply, chargeSpell, Function.update_self]
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.2]⟩
            · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne' : w ≠ w' := Ne.symm hw
              exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, fun hwA hal hne => by
                have h1 := h0.2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)
                simp [qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC, hne', h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2]⟩
          · intro q hq; cases q with
            | castUndying w₂ =>
              intro hEq; subst hEq
              have htrue := qHasUndying_of_mem hq
              rw [hkeep_q.2.2] at htrue; cases htrue
            | _ => trivial
        · refine hdrop_act .undying 0 (fun _ h => by cases h) rfl rfl rfl rfl
            (fun _ => ⟨rfl, rfl, fun _ => rfl⟩) ?_ henA.2.2.2.1
          intro w'; by_cases hw : w' = w
          · subst w'; refine ⟨by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], by simp [apply, chargeSpell], fun hwA hal hne => ?_⟩
            have hqT : qHasUndying w Q = true := Bool.eq_true_of_not_eq_false (fun hf => hkeep_q ⟨hal, hne, hf⟩)
            have halr : (sa.fDur w).undying = true :=
              ((hrel.2.2.2.2.2.2.2.1 w).2.2.2.2.2.2.2.2.2 hwA hal (by intro hm; rcases List.mem_cons.mp hm with hEq | ht; cases hEq; exact hne ht)).2.2.2.1.symm.trans hqT
            simp only [apply, chargeSpell, Function.update_self]
            cases hcur : sa.fDur w; simp [hcur] at halr; simp [halr]
          · simp [apply, chargeSpell, Function.update_of_ne hw]
      | castSoulCatcher w =>
        exact hkeep (by simp [IsDeferredStage5Act]) (fun w' _ _ _ _ => hrel.2.2.2.2.2.2.2.2.2.2 w')
      | _ =>
        exact hkeep (by simp [IsDeferredStage5Act]) (fun _ h => by cases h)
  -- Run Step 1 (`hsweep`) from `s1` with `Q = []`, `dropC = 0`, `dropM = 0`!
  obtain ⟨core, Q', dropC', dropM', s_core, hcore_cl, hex_core, hrel_core⟩ :=
    hsweep hex_body hclean s1 [] 0 0 (by
      refine ⟨rfl, by simp [defCards], by simp [defNetCost], le_rfl, by simp, by simp [qDrainCount],
              fun e => by simp [heDur1, EnemyDurs.empty, qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle],
              fun w => by simp [hfDur1, FriendlyDurs.empty, qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, qHasSC],
              by simp, fun i j hi _ _ => by simp at hi, by simp [qHasSC]⟩)
  -- Step 2: Replay `Q'` from `s_core` to `s_mid'`!
  let ReplayRel : FullTurnSt U E S H T → List (FullAct U E S H T) → Prop := fun sc Qr =>
    s_mid = { sc with hand := s_mid.hand, mana := s_mid.mana, oppManaDrains := s_mid.oppManaDrains,
                      eDur := s_mid.eDur, fDur := s_mid.fDur } ∧
    sc.hand = s_mid.hand + defCards Qr + dropC' ∧
    sc.mana = s_mid.mana + defNetCost I sc.infMana Qr + dropM' ∧
    sc.oppManaDrains + qDrainCount Qr = s_mid.oppManaDrains ∧
    (∀ e, fate e = .keep →
      (sc.eDur e).impendingDoom = (s_mid.eDur e).impendingDoom ∧
      (sc.eDur e).wingClip = (s_mid.eDur e).wingClip ∧
      (sc.eDur e).weakenCount + qWeakenCount e Qr = (s_mid.eDur e).weakenCount ∧
      (sc.eDur e).nerfCount + qNerfCount e Qr = (s_mid.eDur e).nerfCount ∧
      ((sc.eDur e).rayOfEnfeeblement || qHasRay e Qr) = (s_mid.eDur e).rayOfEnfeeblement ∧
      ((sc.eDur e).freezeRay || qHasFreeze e Qr) = (s_mid.eDur e).freezeRay ∧
      ((sc.eDur e).lumbering || qHasLumb e Qr) = (s_mid.eDur e).lumbering ∧
      ((sc.eDur e).shackle || qHasShackle e Qr) = (s_mid.eDur e).shackle) ∧
    (∀ w, w ∈ s_mid.fAlive →
      (sc.fDur w).defMult = (s_mid.fDur w).defMult ∧
      (sc.fDur w).defAdd = (s_mid.fDur w).defAdd ∧
      (sc.fDur w).wardBonus = (s_mid.fDur w).wardBonus ∧
      (sc.fDur w).persistent = (s_mid.fDur w).persistent ∧
      (sc.fDur w).soulCatcher = (s_mid.fDur w).soulCatcher ∧
      ((sc.fDur w).taunt || qHasTaunt w Qr) = (s_mid.fDur w).taunt ∧
      (qHasTaunt w Qr = true → (sc.fDur w).taunt = false) ∧
      ((sc.fDur w).sticky || qHasSticky w Qr) = (s_mid.fDur w).sticky ∧
      (qHasSticky w Qr = true → (sc.fDur w).sticky = false) ∧
      ((sc.fDur w).absorb || qHasAbsorb w Qr) = (s_mid.fDur w).absorb ∧
      (qHasAbsorb w Qr = true → (sc.fDur w).absorb = false) ∧
      ((sc.fDur w).undying || qHasUndying w Qr) = (s_mid.fDur w).undying ∧
      (qHasUndying w Qr = true → (sc.fDur w).undying = false)) ∧
    (∀ q ∈ Qr, IsStage5PureDurAct q ∧
      (∀ w, q ≠ .castSoulCatcher w) ∧
      (match q with
       | .castWeaken e | .castNerf e | .castRayOfEnfeeblement e | .castFreezeRay e
       | .castLumbering e | .castShackle e => fate e = .keep ∧ I.eNecro e = false
       | .castTaunt w | .castSticky w | .castAbsorb w | .castUndying w =>
           w ∈ s_mid.fAlive ∧ fIsMinion I s_mid w = true ∧ fBannerCount I s_mid w ≤ 3
       | _ => True)) ∧
    (∀ (i j : ℕ) (hi : i < Qr.length) (hj : j < Qr.length), i ≠ j →
      match Qr[i], Qr[j] with
      | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
      | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
      | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
      | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
      | _, _ => True)
  have hrep_init : ReplayRel s_core Q' := by
    obtain ⟨hst, hh, hm, hdm, hdnc, hqdr, heR, hfR, hQw, hQu, hnoSC⟩ := hrel_core
    refine ⟨hst, hh, hm, hqdr, fun e hk => ?_, fun w hw => ?_, fun q hq => ?_, fun i j hi hj hne => ?_⟩
    · have h0 := heR e; have h1 := h0.2.2.2 hk
      exact ⟨h0.1, h0.2.1, h1.1, h1.2.1, by simp [h1.2.2.1, h1.2.2.2.1],
             by simp [h1.2.2.2.2.1, h1.2.2.2.2.2.1], by simp [h1.2.2.2.2.2.2.1, h1.2.2.2.2.2.2.2.1],
             by simp [h0.2.2.1.1, h1.2.2.2.2.2.2.2.2]⟩
    · have h0 := hfR w; have h1 := h0.2.2.2.2.2.2.2.2.2 hw hw (by simp)
      have hscF : qHasSC w Q' = false := hnoSC w
      have hscEq : (s_core.fDur w).soulCatcher = (s_mid.fDur w).soulCatcher := by
        have := h1.2.2.2.2; rwa [hscF, Bool.or_false] at this
      exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, hscEq,
             by simp [h0.2.2.2.2.1, h1.1], fun _ => h0.2.2.2.2.1,
             by simp [h0.2.2.2.2.2.1, h1.2.1], fun _ => h0.2.2.2.2.2.1,
             by simp [h0.2.2.2.2.2.2.1, h1.2.2.1], fun _ => h0.2.2.2.2.2.2.1,
             by simp [h0.2.2.2.2.2.2.2.1, h1.2.2.2.1], fun _ => h0.2.2.2.2.2.2.2.1⟩
    · have ⟨hp, hspec⟩ := hQw q hq
      have hneSC : ∀ w, q ≠ .castSoulCatcher w := by
        intro w hEq; subst hEq
        have hT := qHasSC_of_mem hq
        rw [hnoSC w] at hT; cases hT
      refine ⟨hp, hneSC, ?_⟩
      cases q with
      | castWeaken e | castNerf e | castRayOfEnfeeblement e | castFreezeRay e | castLumbering e | castShackle e =>
        exact hspec
      | castTaunt w | castSticky w | castAbsorb w | castUndying w =>
        exact ⟨hspec.1, hspec.2.2.2.1, hspec.2.2.2.2⟩
      | castSoulCatcher w => exact absurd rfl (hneSC w)
      | _ => trivial
    · have h0 := hQu i j hi hj hne
      cases hi_eq : Q'[i] with
      | castTaunt _ => cases hj_eq : Q'[j] with | castTaunt _ => simp only [hi_eq, hj_eq] at h0; exact h0 | _ => trivial
      | castSticky _ => cases hj_eq : Q'[j] with | castSticky _ => simp only [hi_eq, hj_eq] at h0; exact h0 | _ => trivial
      | castAbsorb _ => cases hj_eq : Q'[j] with | castAbsorb _ => simp only [hi_eq, hj_eq] at h0; exact h0 | _ => trivial
      | castUndying _ => cases hj_eq : Q'[j] with | castUndying _ => simp only [hi_eq, hj_eq] at h0; exact h0 | _ => trivial
      | _ => trivial
  have hreplay : ∀ (Qr : List (FullAct U E S H T)) (sc : FullTurnSt U E S H T),
      ReplayRel sc Qr →
      ∃ s_mid' : FullTurnSt U E S H T,
        FullExec I sc Qr s_mid' ∧
        s_mid'.eFate = sc.eFate ∧
        friendlyHexType s_mid' = friendlyHexType sc ∧
        ReplayRel s_mid' [] := by
    intro Qr
    induction Qr with
    | nil => intro sc hR; exact ⟨sc, .nil sc, rfl, rfl, hR⟩
    | cons q Qt ih =>
      intro sc hR
      obtain ⟨hst, hh, hm, hqdr, heR, hfR, hQw, hQu⟩ := hR
      have ⟨hqPure, hqNeSC, hqSpec⟩ := hQw q List.mem_cons_self
      have hQt_w := fun x hx => hQw x (List.mem_cons_of_mem _ hx)
      have hQt_u : ∀ (i j : ℕ) (hi : i < Qt.length) (hj : j < Qt.length), i ≠ j →
          match Qt[i], Qt[j] with
          | .castTaunt w₁, .castTaunt w₂ => w₁ ≠ w₂
          | .castSticky w₁, .castSticky w₂ => w₁ ≠ w₂
          | .castAbsorb w₁, .castAbsorb w₂ => w₁ ≠ w₂
          | .castUndying w₁, .castUndying w₂ => w₁ ≠ w₂
          | _, _ => True :=
        fun i j hi hj hne => hQu (i + 1) (j + 1) (Nat.succ_lt_succ hi) (Nat.succ_lt_succ hj) (fun h => hne (Nat.succ.inj h))
      -- Helper: `canPaySpell sc (pureDurSpellId q) (pureDurWard I q)`!
      have hpay_q : canPaySpell sc (pureDurSpellId q) (pureDurWard I q) := by
        have hmem : pureDurSpellId q ∈ sc.hand := by
          rw [hh]; exact Multiset.mem_add.mpr (Or.inl (Multiset.mem_add.mpr (Or.inr (by simp [defCards]))))
        have hcard : sc.hand.card = s_mid.hand.card + (defCards Qt).card + 1 + dropC'.card := by
          rw [hh, Multiset.card_add, Multiset.card_add]; simp [defCards]; omega
        have hnn := defCards_add_netCost_nonneg I sc.infMana Qt
        have hdm0 := hrel_core.2.2.2.1
        refine ⟨hmem, ?_⟩
        unfold defNetCost at hnn
        rw [hm]; simp only [defNetCost, List.map_cons, List.sum_cons, pureDurNetCost]
        unfold phi at hphi_mid; omega
      -- Helper: `chargeSpell` updates `hand`/`mana` cleanly for any duration `sp`!
      have hch_upd : ∀ (sp : SpellId) (wc : ℕ), sp = pureDurSpellId q → wc = pureDurWard I q → sp.isDuration = true →
          (chargeSpell sc sp wc).hand = s_mid.hand + defCards Qt + dropC' ∧
          (chargeSpell sc sp wc).mana = s_mid.mana + defNetCost I sc.infMana Qt + dropM' ∧
          (chargeSpell sc sp wc).infMana = sc.infMana := by
        intro sp wc hsp hwc hdur
        refine ⟨?_, ?_, rfl⟩
        · simp only [chargeSpell, hdur, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte, hh]
          have h1 : defCards (q :: Qt) = sp ::ₘ defCards Qt := by simp [defCards, hsp]
          rw [h1]; simp only [Multiset.add_cons, Multiset.cons_add, Multiset.erase_cons_head]
        · simp only [chargeSpell, hm, defNetCost, List.map_cons, List.sum_cons, pureDurNetCost, ← hsp, ← hwc]; ring
      -- Helper: banner cap `< 3` for a friendly banner `q` on `w`!
      have hban_lt : ∀ w, w ∈ s_mid.fAlive → fBannerCount I s_mid w ≤ 3 →
          ((sc.fDur w).taunt = false ∧ (s_mid.fDur w).taunt = true ∨
           (sc.fDur w).sticky = false ∧ (s_mid.fDur w).sticky = true ∨
           (sc.fDur w).absorb = false ∧ (s_mid.fDur w).absorb = true ∨
           (sc.fDur w).undying = false ∧ (s_mid.fDur w).undying = true) →
          fBannerCount I sc w < 3 := by
        intro w hw hle3 hstrict
        have h0 := hfR w hw
        have hl : s_mid.fLesserGrant w = sc.fLesserGrant w := by rw [hst]
        have hf : s_mid.fFarGrant w = sc.fFarGrant w := by rw [hst]
        unfold fBannerCount FriendlyDurs.bannerCount at hle3 ⊢
        rw [hl, hf, ← h0.2.2.2.2.1] at hle3
        have ht : (if (sc.fDur w).taunt then 1 else 0) ≤ (if (s_mid.fDur w).taunt then 1 else 0) := by
          cases h : (sc.fDur w).taunt <;> simp [← h0.2.2.2.2.2.1, h]
        have hs : (if (sc.fDur w).sticky then 1 else 0) ≤ (if (s_mid.fDur w).sticky then 1 else 0) := by
          cases h : (sc.fDur w).sticky <;> simp [← h0.2.2.2.2.2.2.2.1, h]
        have ha : (if (sc.fDur w).absorb then 1 else 0) ≤ (if (s_mid.fDur w).absorb then 1 else 0) := by
          cases h : (sc.fDur w).absorb <;> simp [← h0.2.2.2.2.2.2.2.2.2.1, h]
        have hu : (if (sc.fDur w).undying then 1 else 0) ≤ (if (s_mid.fDur w).undying then 1 else 0) := by
          cases h : (sc.fDur w).undying <;> simp [← h0.2.2.2.2.2.2.2.2.2.2.2.1, h]
        rcases hstrict with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> simp [h1, h2] at hle3 ⊢ <;> omega
      -- Step `q` cleanly by casing on `q`!
      have hstep_q : enabled I sc q ∧ (apply I sc q).eFate = sc.eFate ∧
          friendlyHexType (apply I sc q) = friendlyHexType sc ∧ ReplayRel (apply I sc q) Qt := by
        cases q with
        | castDrain =>
          have hch := hch_upd .drain 0 rfl rfl rfl
          refine ⟨hpay_q, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1,
                  by simp only [apply, chargeSpell]; simp [qDrainCount] at hqdr; omega, heR, hfR, hQt_w, hQt_u⟩
        | castWeaken e =>
          have hch := hch_upd .weaken (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qWeakenCount, ↓reduceIte] at h0
            exact ⟨h0.1, h0.2.1, by omega, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qWeakenCount, hne, ↓reduceIte, add_zero] at h0; exact h0
        | castNerf e =>
          have hch := hch_upd .nerf (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qNerfCount, ↓reduceIte] at h0
            exact ⟨h0.1, h0.2.1, h0.2.2.1, by omega, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qNerfCount, hne, ↓reduceIte, add_zero] at h0; exact h0
        | castRayOfEnfeeblement e =>
          have hch := hch_upd .ray_of_enfeeblement (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qHasRay, decide_true, Bool.true_or, Bool.or_true] at h0
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, by simp [h0.2.2.2.2.1], h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qHasRay, hne, decide_false, Bool.false_or] at h0; exact h0
        | castFreezeRay e =>
          have hch := hch_upd .freeze_ray (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qHasFreeze, decide_true, Bool.true_or, Bool.or_true] at h0
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, by simp [h0.2.2.2.2.2.1], h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qHasFreeze, hne, decide_false, Bool.false_or] at h0; exact h0
        | castLumbering e =>
          have hch := hch_upd .lumbering (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qHasLumb, decide_true, Bool.true_or, Bool.or_true] at h0
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, by simp [h0.2.2.2.2.2.2.1], h0.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qHasLumb, hne, decide_false, Bool.false_or] at h0; exact h0
        | castShackle e =>
          have hch := hch_upd .shackle (I.typeStats (I.eType e)).ward rfl rfl rfl
          refine ⟨⟨by rw [← (show s_mid.eFate = sc.eFate by rw [hst])]; exact hqSpec.1, hqSpec.2, hpay_q⟩, rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, fun e' hk => ?_, hfR, hQt_w, hQt_u⟩
          have h0 := heR e' hk
          by_cases hEq : e' = e
          · subst hEq; simp only [apply, chargeSpell, Function.update_self]; simp only [qHasShackle, decide_true, Bool.true_or, Bool.or_true] at h0
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, by simp [h0.2.2.2.2.2.2.2]⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hEq]; have hne : e ≠ e' := Ne.symm hEq
            simp only [qHasShackle, hne, decide_false, Bool.false_or] at h0; exact h0
        | castTaunt w =>
          have hch := hch_upd .taunt 0 rfl rfl rfl
          have h0w := hfR w hqSpec.1
          have hnoQt : qHasTaunt w Qt = false := by
            by_contra hT; have hT' := Bool.eq_true_of_not_eq_false hT
            obtain ⟨j, hj, hEq⟩ := exists_idx_of_qHasTaunt hT'
            have hne := hQu 0 (j + 1) (Nat.zero_lt_succ _) (Nat.succ_lt_succ hj) (Nat.zero_ne_add_one j)
            simp only [List.getElem_cons_zero, List.getElem_cons_succ, hEq] at hne
            exact hne rfl
          have hscF : (sc.fDur w).taunt = false := h0w.2.2.2.2.2.2.1 (by simp [qHasTaunt])
          have hmidT : (s_mid.fDur w).taunt = true := by have := h0w.2.2.2.2.2.1; simp [qHasTaunt] at this; exact this
          refine ⟨⟨by rw [← (show s_mid.fAlive = sc.fAlive by rw [hst])]; exact hqSpec.1,
                   by unfold fIsMinion; rw [← (show s_mid.fType = sc.fType by rw [hst])]; exact hqSpec.2.1,
                   hban_lt w hqSpec.1 hqSpec.2.2 (Or.inl ⟨hscF, hmidT⟩), hpay_q⟩,
                  rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, heR, fun w' hw' => ?_, hQt_w, hQt_u⟩
          have h0 := hfR w' hw'
          by_cases hw : w' = w
          · subst hw; simp only [apply, chargeSpell, Function.update_self]
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, (by simp [hmidT]),
                   (fun h => by rw [hnoQt] at h; cases h), h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1,
                   h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne : w ≠ w' := Ne.symm hw
            simp only [qHasTaunt, hne, decide_false, Bool.false_or] at h0; exact h0
        | castSticky w =>
          have hch := hch_upd .sticky 0 rfl rfl rfl
          have h0w := hfR w hqSpec.1
          have hnoQt : qHasSticky w Qt = false := by
            by_contra hT; have hT' := Bool.eq_true_of_not_eq_false hT
            obtain ⟨j, hj, hEq⟩ := exists_idx_of_qHasSticky hT'
            have hne := hQu 0 (j + 1) (Nat.zero_lt_succ _) (Nat.succ_lt_succ hj) (Nat.zero_ne_add_one j)
            simp only [List.getElem_cons_zero, List.getElem_cons_succ, hEq] at hne
            exact hne rfl
          have hscF : (sc.fDur w).sticky = false := h0w.2.2.2.2.2.2.2.2.1 (by simp [qHasSticky])
          have hmidT : (s_mid.fDur w).sticky = true := by have := h0w.2.2.2.2.2.2.2.1; simp [qHasSticky] at this; exact this
          refine ⟨⟨by rw [← (show s_mid.fAlive = sc.fAlive by rw [hst])]; exact hqSpec.1,
                   by unfold fIsMinion; rw [← (show s_mid.fType = sc.fType by rw [hst])]; exact hqSpec.2.1,
                   hban_lt w hqSpec.1 hqSpec.2.2 (Or.inr (Or.inl ⟨hscF, hmidT⟩)), hpay_q⟩,
                  rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, heR, fun w' hw' => ?_, hQt_w, hQt_u⟩
          have h0 := hfR w' hw'
          by_cases hw : w' = w
          · subst hw; simp only [apply, chargeSpell, Function.update_self]
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                   (by simp [hmidT]), (fun h => by rw [hnoQt] at h; cases h),
                   h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne : w ≠ w' := Ne.symm hw
            simp only [qHasSticky, hne, decide_false, Bool.false_or] at h0; exact h0
        | castAbsorb w =>
          have hch := hch_upd .absorb 0 rfl rfl rfl
          have h0w := hfR w hqSpec.1
          have hnoQt : qHasAbsorb w Qt = false := by
            by_contra hT; have hT' := Bool.eq_true_of_not_eq_false hT
            obtain ⟨j, hj, hEq⟩ := exists_idx_of_qHasAbsorb hT'
            have hne := hQu 0 (j + 1) (Nat.zero_lt_succ _) (Nat.succ_lt_succ hj) (Nat.zero_ne_add_one j)
            simp only [List.getElem_cons_zero, List.getElem_cons_succ, hEq] at hne
            exact hne rfl
          have hscF : (sc.fDur w).absorb = false := h0w.2.2.2.2.2.2.2.2.2.2.1 (by simp [qHasAbsorb])
          have hmidT : (s_mid.fDur w).absorb = true := by have := h0w.2.2.2.2.2.2.2.2.2.1; simp [qHasAbsorb] at this; exact this
          refine ⟨⟨by rw [← (show s_mid.fAlive = sc.fAlive by rw [hst])]; exact hqSpec.1,
                   by unfold fIsMinion; rw [← (show s_mid.fType = sc.fType by rw [hst])]; exact hqSpec.2.1,
                   hban_lt w hqSpec.1 hqSpec.2.2 (Or.inr (Or.inr (Or.inl ⟨hscF, hmidT⟩))), hpay_q⟩,
                  rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, heR, fun w' hw' => ?_, hQt_w, hQt_u⟩
          have h0 := hfR w' hw'
          by_cases hw : w' = w
          · subst hw; simp only [apply, chargeSpell, Function.update_self]
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                   h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, (by simp [hmidT]), (fun h => by rw [hnoQt] at h; cases h),
                   h0.2.2.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.2⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne : w ≠ w' := Ne.symm hw
            simp only [qHasAbsorb, hne, decide_false, Bool.false_or] at h0; exact h0
        | castUndying w =>
          have hch := hch_upd .undying 0 rfl rfl rfl
          have h0w := hfR w hqSpec.1
          have hnoQt : qHasUndying w Qt = false := by
            by_contra hT; have hT' := Bool.eq_true_of_not_eq_false hT
            obtain ⟨j, hj, hEq⟩ := exists_idx_of_qHasUndying hT'
            have hne := hQu 0 (j + 1) (Nat.zero_lt_succ _) (Nat.succ_lt_succ hj) (Nat.zero_ne_add_one j)
            simp only [List.getElem_cons_zero, List.getElem_cons_succ, hEq] at hne
            exact hne rfl
          have hscF : (sc.fDur w).undying = false := h0w.2.2.2.2.2.2.2.2.2.2.2.2 (by simp [qHasUndying])
          have hmidT : (s_mid.fDur w).undying = true := by have := h0w.2.2.2.2.2.2.2.2.2.2.2.1; simp [qHasUndying] at this; exact this
          refine ⟨⟨by rw [← (show s_mid.fAlive = sc.fAlive by rw [hst])]; exact hqSpec.1,
                   by unfold fIsMinion; rw [← (show s_mid.fType = sc.fType by rw [hst])]; exact hqSpec.2.1,
                   hban_lt w hqSpec.1 hqSpec.2.2 (Or.inr (Or.inr (Or.inr ⟨hscF, hmidT⟩))), hpay_q⟩,
                  rfl, rfl,
                  by simp only [apply, chargeSpell, SpellId.isDuration, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]; rw [hst],
                  hch.1, hch.2.1, hqdr, heR, fun w' hw' => ?_, hQt_w, hQt_u⟩
          have h0 := hfR w' hw'
          by_cases hw : w' = w
          · subst hw; simp only [apply, chargeSpell, Function.update_self]
            exact ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1,
                   h0.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.1,
                   (by simp [hmidT]), (fun h => by rw [hnoQt] at h; cases h)⟩
          · simp only [apply, chargeSpell, Function.update_of_ne hw]; have hne : w ≠ w' := Ne.symm hw
            simp only [qHasUndying, hne, decide_false, Bool.false_or] at h0; exact h0
        | castSoulCatcher w => exact absurd rfl (hqNeSC w)
        | _ => simp [IsStage5PureDurAct] at hqPure
      obtain ⟨hen_q, hef_q, hft_q, hR_next⟩ := hstep_q
      obtain ⟨s_mid', hex_qt, hef_qt, hft_qt, hR_end⟩ := ih (apply I sc q) hR_next
      exact ⟨s_mid', .cons hen_q hex_qt, hef_qt.trans hef_q, hft_qt.trans hft_q, hR_end⟩
  obtain ⟨s_mid', hex_Q, hef_Q, hft_Q, hR_fin⟩ := hreplay Q' s_core hrep_init
  -- Step 3: Settle `s_mid'` with minimal `ds' := ds.take (Int.toNat (-s_mid'.mana))` and prove `Dominates`!
  obtain ⟨hst_f, hh_f, hm_f, hqdr_f, heR_f, hfR_f, _, _⟩ := hR_fin
  have hhand_le : s_mid.hand ≤ s_mid'.hand := by
    rw [hh_f]; simp only [defCards, List.map_nil, Multiset.coe_nil, add_zero]
    exact Multiset.le_add_right s_mid.hand dropC'
  have hmana_le : s_mid.mana ≤ s_mid'.mana := by
    rw [hm_f]; simp only [defNetCost, List.map_nil, List.sum_nil, add_zero]
    have := hrel_core.2.2.2.1; omega
  let k : ℕ := Int.toNat (-s_mid'.mana)
  let ds' : List SpellId := ds.take k
  have hk_le : k ≤ ds.length := by
    have hleg' : 0 ≤ s_mid.mana + (ds.length : ℤ) := by rw [hst_end] at hlegal; exact hlegal
    omega
  have hlen' : ds'.length = k := by simp [ds', List.length_take, Nat.min_eq_left hk_le]
  have hnc' : ∀ sp ∈ ds', sp.isCantrip = false := fun sp h => hds_nc sp (List.mem_of_mem_take h)
  have hsub_ds : (ds' : Multiset SpellId) ≤ (ds : Multiset SpellId) :=
    Multiset.coe_le.mpr (List.take_sublist k ds).subperm
  obtain ⟨s_end', hex_ds', hs_end'⟩ := exec_discard_list I ds' s_mid' (le_trans hsub_ds (le_trans hds_le_mid hhand_le)) hnc'
  have hleg' : LegalEndTurn s_end' := by unfold LegalEndTurn; rw [hs_end']; dsimp only; rw [hlen']; omega
  have hdom : Dominates (eotSummary I s_end') (eotSummary I s_end) := by
    have hfatEq : s_end'.eFate = s_end.eFate := by
      rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    have hfaEq : s_end'.fAlive = s_end.fAlive := by
      rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    have hfpEq : s_end'.fPos = s_end.fPos := by
      rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    have hftEq : s_end'.fType = s_end.fType := by
      rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    refine ⟨?_, hfatEq, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · funext h
      simp only [eotSummary, endTurn, hfaEq, hfpEq, hftEq]
      by_cases hEx : ∃ w ∈ s_end.fAlive, s_end.fPos w = h
      · simp only [hEx, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq, true_and]
        let w := Classical.choose hEx
        have hw_mid : w ∈ s_mid.fAlive := by
          have h1 : w ∈ s_end.fAlive := (Classical.choose_spec hEx).1
          have hfa_end : s_end.fAlive = s_mid.fAlive := by rw [hst_end]
          rwa [hfa_end] at h1
        have h0 := hfR_f w hw_mid
        have hfd1 : s_end'.fDur w = s_mid'.fDur w := by rw [hs_end']
        have hfd2 : s_end.fDur w = s_mid.fDur w := by rw [hst_end]
        change s_end'.fDur w = s_end.fDur w
        rw [hfd1, hfd2]
        cases hd1 : s_mid'.fDur w; cases hd2 : s_mid.fDur w
        simp only [hd1, hd2, qHasTaunt, qHasSticky, qHasAbsorb, qHasUndying, Bool.or_false] at h0
        simp [h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.1,
              h0.2.2.2.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2.2.2.2.2.1]
      · simp only [hEx, ↓reduceDIte]
    · funext e; by_cases hk : s_end.eFate e = .keep
      · simp only [eotSummary, endTurn, hfatEq, hk, ↓reduceIte]
        rw [hs_end', hst_end]; dsimp only; rw [hst_f]
      · simp only [eotSummary, endTurn, hfatEq, hk, ↓reduceIte]
    · funext e; by_cases hk : s_end.eFate e = .keep
      · simp only [eotSummary, endTurn, hfatEq, hk, ↓reduceIte]
        have hk_mid : fate e = .keep := by show s_mid.eFate e = .keep; rw [← (show s_end.eFate e = s_mid.eFate e by rw [hst_end])]; exact hk
        have h0 := heR_f e hk_mid
        have hed1 : s_end'.eDur e = s_mid'.eDur e := by rw [hs_end']
        have hed2 : s_end.eDur e = s_mid.eDur e := by rw [hst_end]
        rw [hed1, hed2]
        cases hd1 : s_mid'.eDur e; cases hd2 : s_mid.eDur e
        simp only [hd1, hd2, qWeakenCount, qNerfCount, qHasRay, qHasFreeze, qHasLumb, qHasShackle, add_zero, Bool.or_false] at h0
        simp [h0.1, h0.2.1, h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2.1, h0.2.2.2.2.2.1, h0.2.2.2.2.2.2.1, h0.2.2.2.2.2.2.2]
      · simp only [eotSummary, endTurn, hfatEq, hk, ↓reduceIte]
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only
      simp only [qDrainCount, add_zero] at hqdr_f; exact hqdr_f
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only
      exact Multiset.le_iff_count.mpr fun sp => by
        simp only [Multiset.count_sub]
        have h1 := Multiset.le_iff_count.mp hhand_le sp
        have h2 := Multiset.le_iff_count.mp hsub_ds sp
        omega
    · simp only [eotSummary, endTurn]; rw [hs_end', hst_end]; dsimp only; rw [hst_f]
    · simp only [eotSummary, endTurn, hfaEq, hfpEq]; rw [hs_end', hst_end]; dsimp only; rw [hst_f]
  have hfate_eq : s_mid'.eFate = fate := by show s_mid'.eFate = s_mid.eFate; rw [hst_f]
  exact ⟨core, Q', ds', s_core, s_mid', s_end',
         by intro a ha; have h := hcore_cl a ha; rw [hfate_eq]; exact h,
         fun q hq => (hrep_init.2.2.2.2.2.2.1 q hq).1,
         hex_core, hex_Q, hef_Q.symm, hft_Q.symm, hnc', hlen', hex_ds', hleg', hdom⟩



/-- Stage 5 (`EndDurations`) declaration record, including:
- all 17 Cat 4a–4c EOT durations (`fDurAt`, `eDur`, `blockades`, `oppManaDrains`),
- Hook (b) (`O(1)`): post-board non-combat terrain placements (`terrainsFinal`) & post-board
  `Keep → Chip` Doom/Displacement (`ePosFinal`),
- Hook (c)/(d) (`O(|U|·|H|)`): pre-exhaustion & pre-move anchors for `blockade`/terrain/spawn,
- Hook (f) (`O(1)`): pre-move terrain-entry buffs (`shield`/`protection`/`persistent`) and
  pre-displacement `wing_clip`. -/
structure Stage5EndDurationsDecl (E H : Type) where
  fDurAt : H → Option FriendlyDurs
  eDur : E → EnemyDurs
  blockades : Finset H
  oppManaDrains : ℕ
  terrainsFinal : Terrain4 → Option H
  ePosFinal : E → H

/-- Stage 6 (`CardSettlement`) declaration record:
minimal debt-settlement discards (`discards`, zero excess voluntary discards), plus Cat 4d
`mana_well` / `repeat` & alternative card-spend choices. -/
structure Stage6SettlementDecl where
  discards : List SpellId
  usedManaWell : Bool
  usedRepeat : Bool

/-- Complete **6-Stage T2 Pipeline Declaration (`Pipeline6Decl`)** across ALL 46 spells,
explicitly incorporating all 6 edge-case hooks (a)–(f):
1. `stage1_fates`: `{keep, kill, unsummon}` per enemy `e ∈ E`.
2. `stage2_combatSet`: causal combat set `C ⊆ U` (with Hook (a) combat-relay `reposition`/`retreat`
   survival and Hook (e) dynamic promotion of non-kill `stumble`-chippers / terrain-relocators).
3. `stage3_combatSpells`: post-combat non-lethal Cat 2a displacements & Cat 2b terrains.
4. `stage4_postCombatBoard`: unordered `H → Option T` (Cat 3 D+E incl. `≤ 2` portals + exiles +
   Hook (a) surviving `C`-unit shifts + Hook (c)/(d) ready anchors).
5. `stage5_endDurations`: Cat 4a–4c 17 durations + Hook (b) post-board terrain/`Keep→Chip` +
   Hook (c)/(d) pre-exhaustion/pre-move anchors + Hook (f) pre-move terrain buffs & pre-displacement `wing_clip`.
6. `stage6_settlement`: Pareto-minimal card choices + Cat 4d `mana_well`/`repeat` + minimal debt
   settlement (zero voluntary waste discards). -/
structure Pipeline6Decl (U E H T : Type) where
  stage1_fates : E → EnemyFate
  stage2_combatSet : Finset U
  stage3_combatSpells_terrains : Terrain4 → Option H
  stage4_postCombatBoard : H → Option T
  stage5_endDurations : Stage5EndDurationsDecl E H
  stage6_settlement : Stage6SettlementDecl

/-- Strict Stage 2 (`CombatMoves`) action predicate: discard-free, `mana_well`-free, pure-Stage-5-duration-free,
and NEVER touches any non-combat unit `v ∉ C`! -/
def IsStage2CombatAct {U E S H T : Type} [DecidableEq U] [DecidableEq S]
    (fate : E → EnemyFate) (C : Finset U) (a : FullAct U E S H T) : Prop :=
  ¬ IsDiscardAct a ∧ a ≠ .castManaWell ∧ ¬ IsDeferredStage5Act fate a ∧
  ∀ v : U, v ∉ C → actTouchesU a v = false

/-- Strict Stage 4 (`PostCombatBoard`) action predicate: ONLY friendly movement/cycles/exiles/spawns,
Cat 3a/3b shifts/portals/grants/zombies, Hook (c)/(d) `blockade` anchors, Hook (f) pre-move
`shield`/`protection`/`persistent`, and `repeat` — ZERO enemy attacks, ZERO Cat 1/2a/2b spells,
ZERO pure Stage 5 durations, ZERO `.discard`/`.castManaWell`! -/
def IsStage4PCBAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .move _ _ _ | .moveCycle _ _ | .exile _ | .spawnUnit _ _ _ _
  | .castReposition _ _ | .castPortal _ _ | .castRetreat _ _
  | .castSpawnGrant _ | .castLesserSpawn _ | .castFarspawn _ | .castRaiseZombie _ _ _
  | .castBlockade _ _
  | .castShield _ | .castProtection _ | .castPersistent _
  | .castRepeat => True
  | _ => False

/-- Strict Stage 5 (`EndDurations`) action predicate: ONLY Cat 4a–4c durations (17 spells),
Hook (b) post-board non-combat terrain (`normalize`/`terrain`/`terraform`) and non-lethal
`Keep → Chip` (`attack`/Cat 2a/non-lethal chip), and `repeat` — ZERO friendly movement/exile/spawn/
reposition/portal/retreat (`friendlyHexType` strictly invariant!), ZERO `.discard`/`.castManaWell`! -/
def IsStage5EndDurAct {U E S H T : Type} : FullAct U E S H T → Prop
  | .castShield _ | .castProtection _ | .castPersistent _
  | .castWeaken _ | .castNerf _ | .castRayOfEnfeeblement _ | .castFreezeRay _
  | .castLumbering _ | .castShackle _ | .castWingClip _
  | .castDrain
  | .castTaunt _ | .castSticky _ | .castAbsorb _ | .castUndying _ | .castSoulCatcher _
  | .castBlockade _ _
  | .castNormalize _ | .castTerrain _ _ _ | .castTerraformFriendly _ _ _ | .castTerraformEnemy _ _ _
  | .attack _ _ _ | .castImpendingDoom _ | .castStumble _ _ | .castDoubleStumble _ _
  | .castForceBack _ _ | .castWildCardMove _ _ | .castTrap _ _
  | .castFester _ | .castWildCardDmg _ | .castCriticalHit _ | .castCleave _ _ | .castSunder _ _
  | .castRepeat => True
  | _ => False

/-- Extract the exact causal combat unit set `C ⊆ U` from Stage 2's operational trace `t_combat`. -/
def extractCombatSet {U E S H T : Type}
    [Fintype U] [DecidableEq U] [DecidableEq S]
    (t_combat : List (FullAct U E S H T)) : Finset U :=
  univ.filter fun v => t_combat.any fun a => actTouchesU a v

/-- Helper: split `FullExec I s₀ (l₁ ++ l₂) s₂` at the concatenation boundary. -/
theorem fullExec_split_append {U E S H T : Type}
    [Fintype U] [Fintype E] [Fintype S] [Fintype H] [Fintype T]
    [DecidableEq U] [DecidableEq E] [DecidableEq S] [DecidableEq H] [DecidableEq T]
    {I : FullTurnInst U E S H T} {s₀ s₂ : FullTurnSt U E S H T}
    {l₁ l₂ : List (FullAct U E S H T)}
    (hex : FullExec I s₀ (l₁ ++ l₂) s₂) :
    ∃ s₁, FullExec I s₀ l₁ s₁ ∧ FullExec I s₁ l₂ s₂ := by
  induction l₁ generalizing s₀ with
  | nil => exact ⟨s₀, .nil s₀, hex⟩
  | cons a tl ih =>
    cases hex with
    | cons hen htl =>
      obtain ⟨s₁, h1, h2⟩ := ih htl
      exact ⟨s₁, .cons hen h1, h2⟩


end Minions.SpellPipelineComplete
