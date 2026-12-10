import MinionsRealize.DP
import MinionsRealize.MultiDP

/-!
# Narrowing the `sat_fallback` Gap to `∅` (Reserved-Hex Deferral, Cover Signatures, Leading Blows, Independent MRV)

Machine-checked Lean 4.35.0 formalization extending `DP.lean` (`ExileBoard`, `DPExileReach`) and
`MultiDP.lean` (`MultiExileBoard`, `MultiExileReach`) with the reserved combat-exile relay set

`R_ex(s) := ⋃_{u ∈ combatExiles(s)} { h | reach u h (killed) ∧ ∃ t ∈ killed \ s.dead, dmg u h t > 0 }`

and proving 6 main theorems (zero `sorry`, zero `admit`, zero custom `axiom`, zero `native_decide`):

1. **`uncontested_close_commutes`**: Any enabled non-exiled move `.move v h` with `h ∉ R_ex(s)` commutes
   with realizability (`ExileReach B s ↔ ExileReach B (exileApply B s (.move v h))`).
2. **`single_target_relay_hex_irrelevant`**: For a non-multi combat exile `u` immediately exiling after
   striking `t`, any two currently empty relay hexes `h₁, h₂ ∈ cand(u, t)` with equal moved-strike damage
   produce identical post-exile board states (`exileApply₃ B s u h₁ t = exileApply₃ B s u h₂ t`).
3. **`can_prove_impossible_uncontested_exiles`**: On cycle-free single-shot declarations (`ExileBoard`,
   `multi_mask == 0`, uniform moved-strike damage `RelayDmgUniform`), whenever
   `nonExileDests ∩ R_ex(start) = ∅`, the patched eager-close DP (`EagerDPExileReach B relayPick`, using
   minimal non-exiled killing groups, a single canonical relay hex picker per `(u, e)`, unblocked
   multi-exile leading blows even when `pending = ∅`, and `earlyExile` gated strictly on
   `allDead ∨ orig u ∈ nonExileDests ∪ R_ex(s)`) is BOTH sound and complete (`ExileReach B (exileStart B) ↔
   EagerDPExileReach B relayPick (exileStart B)` and `ExileReach B (exileStart B) ↔ DPExileReach B (exileStart B)`).
   Widening `can_prove_impossible` in Rust `steps.rs:8660` beyond `combat_exiles == 0` requires ALL four
   conditions (`multi_mask == 0`, no declared cycles, unblocked multi-exile leading blows when `pending == 0`,
   and `orig ∈ pending_dests ∪ R_ex(s)` early exiles).
4. **`independent_target_mrv_commutes`**: Even when `pending ≠ ∅` and combat exiles remain, any alive
   declared target `t` whose eligible attackers include no pending mover and no combat exile can be forced
   immediately via a minimal killing group preserving reachability (`↔`).
5. **`reserved_close_dp_complete`** (and `sat_fallback_gap_empty`): With reserved-hex deferral
   (`h ∈ R_ex(s)` branched explicitly), multi-exile cover-signature branching, and multi-exile leading blows
   (unblocked even when `pending = ∅`), pure DP (`ReservedDPReach`) is BOTH sound and complete for ALL
   cycle-free non-necro-kill complete declarations (`MultiExileBoard`; declared movement cycles occupy fixed
   hexes by `Legal.lean::committedStay_always_occupied`, never usable as combat-exile relays) — proving the
   exact mathematical `sat_fallback` gap is `∅`.
6. **`strict_necessity_witnesses`**: Minimal concrete finite boards proving why each of the 3 gaps
   (Gap A: contested relay hex; Gap B: multi-exile distinct cover signatures tying `exile_strike_hex_multi`'s
   cover-count heuristic; Gap C: 2-exile leading-blow chain with `pending = ∅`) caused genuine false
   negatives in the old eager DP — showing the narrowing boundary is tight.
-/

namespace Minions.RealizerNarrow

open Finset

/-! ## Part 1: `R_ex(s)` on `ExileBoard` & Theorem 1 (`uncontested_close_commutes`) -/

section SingleShotExile

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- Declared kill targets on `ExileBoard`. -/
def killedSet (B : ExileBoard U E H) : Finset E :=
  univ.filter fun e => B.kill e = true

/-- Declared destinations of non-exiled units on `ExileBoard`. -/
def nonExileDests (B : ExileBoard U E H) : Finset H :=
  univ.filter fun h => ∃ u, B.dest u = some h

/-- Active combat exiles in state `s` that have not yet moved, attacked, or exiled. -/
def activeCombatExiles (B : ExileBoard U E H) (s : ExileSt U E H) : Finset U :=
  univ.filter fun u =>
    B.dest u = none ∧ (s.pos u).isSome ∧ u ∉ s.moved ∧ u ∉ s.used

/-- Reserved relay hexes `R_ex(s)`: hexes reachable (under relaxed reachability `killedSet B`) by some
active combat exile `u` from which `u` can damage some still-alive declared target `t ∈ killed \ s.dead`. -/
def reservedRelayHexes (B : ExileBoard U E H) (s : ExileSt U E H) : Finset H :=
  (activeCombatExiles B s).biUnion fun u =>
    univ.filter fun h =>
      B.reach u h (killedSet B) = true ∧
      ∃ t ∈ killedSet B \ s.dead, 0 < B.dmg u h t

/-- Standard Minions board well-formedness axioms for `ExileBoard`:
* `reachMono`: dead enemies stop blocking paths (more dead enemies never hurt reachability);
* `destInj`: no two distinct non-exiled units share a declared destination hex;
* `legalExile`: every declared `MOVE_EXILE` unit (`dest u = none`) is permitted to exile (`allowExile ∧ !isNecro`). -/
structure BoardWellFormed (B : ExileBoard U E H) : Prop where
  reachMono : ∀ u h D D', D ⊆ D' → B.reach u h D = true → B.reach u h D' = true
  destInj : ∀ u w d, B.dest u = some d → B.dest w = some d → u = w
  legalExile : ∀ u, B.dest u = none → B.allowExile = true ∧ B.isNecro u = false

/-- Reachable-state invariant on `ExileBoard`. -/
structure ValidExileSt (B : ExileBoard U E H) (s : ExileSt U E H) : Prop where
  dead_sub : s.dead ⊆ killedSet B
  unmoved_at_orig : ∀ u, u ∉ s.moved → (s.pos u).isSome → s.pos u = some (B.orig u)
  nonExile_on_board : ∀ u d, B.dest u = some d → (s.pos u).isSome
  pos_inj : ∀ u w x, s.pos u = some x → s.pos w = some x → u = w
  acc_lt_hp : ∀ e, e ∉ s.dead → s.acc e < B.hp e

theorem validExileSt_start (B : ExileBoard U E H) : ValidExileSt B (exileStart B) where
  dead_sub := empty_subset _
  unmoved_at_orig _ _ _ := rfl
  nonExile_on_board _ _ _ := rfl
  pos_inj u w _ hu hw := by
    simp only [exileStart, Option.some.injEq] at hu hw
    exact B.orig_inj (hu.trans hw.symm)
  acc_lt_hp e _ := B.hp_pos e

theorem validExileSt_step (B : ExileBoard U E H) {s : ExileSt U E H} (hs : ValidExileSt B s)
    {a : ExileAct U E H} (ha : exileEnabled B s a) : ValidExileSt B (exileApply B s a) := by
  cases a with
  | move u h =>
    obtain ⟨⟨c, hpos, _⟩, _, _, _, hempty, _⟩ := ha
    refine ⟨hs.dead_sub, ?_, ?_, ?_, hs.acc_lt_hp⟩
    · intro w hnm hsome
      have hwu : w ≠ u := fun h => hnm (by simp [exileApply, h])
      have hnm' : w ∉ s.moved := fun hm => hnm (by simp [exileApply, hm])
      simp only [exileApply, Function.update_of_ne hwu] at hsome ⊢
      exact hs.unmoved_at_orig w hnm' hsome
    · intro w d hd
      by_cases hwu : w = u
      · subst hwu; simp [exileApply]
      · simp only [exileApply, Function.update_of_ne hwu]
        exact hs.nonExile_on_board w d hd
    · intro w z x hw hz
      by_cases hwu : w = u <;> by_cases hzu : z = u
      · exact hwu.trans hzu.symm
      · subst hwu
        simp only [exileApply, Function.update_self, Option.some.injEq] at hw
        simp only [exileApply, Function.update_of_ne hzu] at hz
        subst hw
        exact absurd hz (hempty z)
      · subst hzu
        simp only [exileApply, Function.update_self, Option.some.injEq] at hz
        simp only [exileApply, Function.update_of_ne hwu] at hw
        subst hz
        exact absurd hw (hempty w)
      · simp only [exileApply, Function.update_of_ne hwu, Function.update_of_ne hzu] at hw hz
        exact hs.pos_inj w z x hw hz
  | atk u e =>
    obtain ⟨h, hpos, _, _, _, hkill, _⟩ := ha
    refine ⟨?_, hs.unmoved_at_orig, hs.nonExile_on_board, hs.pos_inj, ?_⟩
    · intro x hx
      simp only [exileApply] at hx
      split_ifs at hx
      · rcases mem_insert.1 hx with rfl | hx'
        · simp [killedSet, hkill]
        · exact hs.dead_sub hx'
      · exact hs.dead_sub hx
    · intro x hx
      simp only [exileApply, hpos] at hx ⊢
      by_cases hxe : x = e
      · subst hxe
        simp only [Function.update_self]
        by_contra hge
        push Not at hge
        simp [hge] at hx
      · simp only [Function.update_of_ne hxe]
        have hx' : x ∉ s.dead := fun hm => hx (by split_ifs <;> simp [hm])
        exact hs.acc_lt_hp x hx'
  | exile u =>
    obtain ⟨_, _, hdest, _⟩ := ha
    refine ⟨hs.dead_sub, ?_, ?_, ?_, hs.acc_lt_hp⟩
    · intro w hnm hsome
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hsome
      simp only [exileApply, Function.update_of_ne hwu] at hsome ⊢
      exact hs.unmoved_at_orig w hnm hsome
    · intro w d hd
      have hwu : w ≠ u := by rintro rfl; simp [hdest] at hd
      simp only [exileApply, Function.update_of_ne hwu]
      exact hs.nonExile_on_board w d hd
    · intro w z x hw hz
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
      have hzu : z ≠ u := by rintro rfl; simp [exileApply] at hz
      simp only [exileApply, Function.update_of_ne hwu, Function.update_of_ne hzu] at hw hz
      exact hs.pos_inj w z x hw hz

/-- `reservedRelayHexes B s` (`R_ex(s)`) shrinks monotonically along every enabled transition. -/
theorem reservedRelayHexes_step_subset (B : ExileBoard U E H) {s : ExileSt U E H}
    {a : ExileAct U E H} (ha : exileEnabled B s a) :
    reservedRelayHexes B (exileApply B s a) ⊆ reservedRelayHexes B s := by
  intro h hh
  simp only [reservedRelayHexes, mem_biUnion, mem_filter, mem_univ, true_and,
    activeCombatExiles, mem_sdiff] at hh ⊢
  obtain ⟨u, ⟨hdest, hsome, hnm, hnu⟩, hreach, t, ⟨htk, htnd⟩, hdmg⟩ := hh
  refine ⟨u, ⟨hdest, ?_, ?_, ?_⟩, hreach, t, ⟨htk, ?_⟩, hdmg⟩
  · cases a with
    | move w x =>
      by_cases hwu : u = w
      · subst hwu; simp [exileApply] at hnm
      · simpa [exileApply, Function.update_of_ne hwu] using hsome
    | atk w e => exact hsome
    | exile w =>
      by_cases hwu : u = w
      · subst hwu; simp [exileApply] at hsome
      · simpa [exileApply, Function.update_of_ne hwu] using hsome
  · cases a with
    | move w x => exact fun hm => hnm (by simp [exileApply, hm])
    | atk w e => exact hnm
    | exile w => exact hnm
  · cases a with
    | move w x => exact hnu
    | atk w e => exact fun hu => hnu (by simp [exileApply, hu])
    | exile w => exact hnu
  · cases a with
    | move w x => exact htnd
    | atk w e =>
      intro htd; apply htnd
      simp only [exileApply]
      split_ifs
      · exact mem_insert_of_mem htd
      · exact htd
    | exile w => exact htnd

/-- Simulation relation for commuting an enabled uncontested non-exiled move `.move v h` to the front:
`s'` has `v` already at `h`, and any combat exile `u ≠ v` that uselessly moved to `h` in `s` (where it
can damage no remaining target) has instead already exiled in `s'`. -/
private structure AheadAfterMove (B : ExileBoard U E H) (v : U) (h : H)
    (s s' : ExileSt U E H) : Prop where
  dead : s'.dead = s.dead
  acc : s'.acc = s.acc
  used : s'.used = s.used
  dest_v : B.dest v = some h
  v_at_h : s'.pos v = some h
  v_moved : v ∈ s'.moved
  v_rel : (s.pos v = some h ∧ v ∈ s.moved) ∨ (v ∉ s.moved ∧ ∃ c, s.pos v = some c ∧ c ≠ h)
  other : ∀ u, u ≠ v →
    (s'.pos u = s.pos u ∧ ((s.pos u).isSome → (u ∈ s'.moved ↔ u ∈ s.moved))) ∨
    (B.dest u = none ∧ s.pos u = some h ∧ u ∈ s.moved ∧ s'.pos u = none ∧
      ∀ t ∈ killedSet B \ s.dead, B.dmg u h t = 0)

private theorem aheadAfterMove_empty_ne (B : ExileBoard U E H) {v : U} {h : H}
    {s s' : ExileSt U E H} (hsim : AheadAfterMove B v h s s')
    {x : H} (hne : x ≠ h) (hempty : ∀ w, s.pos w ≠ some x) :
    ∀ w, s'.pos w ≠ some x := by
  intro w hw
  by_cases hwv : w = v
  · subst hwv
    rw [hsim.v_at_h, Option.some.injEq] at hw
    exact hne hw.symm
  · rcases hsim.other w hwv with ⟨hpos, _⟩ | ⟨_, _, _, hnone, _⟩
    · exact hempty w (hpos ▸ hw)
    · rw [hnone] at hw; cases hw

private theorem reach_of_aheadAfterMove (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {v : U} {h : H} {s s' : ExileSt U E H}
    (hr : ExileReach B s) (hval : ValidExileSt B s) (hnotR : h ∉ reservedRelayHexes B s)
    (hsim : AheadAfterMove B v h s s') : ExileReach B s' := by
  induction hr generalizing s' with
  | @done s hg =>
    refine ExileReach.done ?_
    rcases hg with ⟨e, he, hne⟩ | ⟨hpos, hkill⟩
    · exact Or.inl ⟨e, hsim.dead ▸ he, hne⟩
    · refine Or.inr ⟨fun u => ?_, fun e he => hsim.dead ▸ hkill e he⟩
      by_cases huv : u = v
      · subst huv; rw [hsim.v_at_h, hsim.dest_v]
      · rcases hsim.other u huv with ⟨hp, _⟩ | ⟨hdest, _, _, hnone, _⟩
        · rw [hp, hpos u]
        · rw [hnone, hdest]
  | @step s a ha _ ih =>
    have hval1 := validExileSt_step B hval ha
    have hnotR1 : h ∉ reservedRelayHexes B (exileApply B s a) :=
      fun hm => hnotR (reservedRelayHexes_step_subset B ha hm)
    cases a with
    | move w x =>
      obtain ⟨⟨c, hwpos, hxc⟩, hwnm, hwnu, hwreach, hxempty, hwdest⟩ := ha
      by_cases hwv : w = v
      · subst hwv
        have hxh : x = h := hwdest h hsim.dest_v
        subst hxh
        refine ih hval1 hnotR1 ⟨hsim.dead, hsim.acc, hsim.used, hsim.dest_v, hsim.v_at_h,
          hsim.v_moved, Or.inl ⟨by simp [exileApply], by simp [exileApply]⟩, ?_⟩
        intro u huv
        rcases hsim.other u huv with ⟨hp, hm⟩ | ⟨hd, hp, hm, hn, h0⟩
        · left
          refine ⟨by simp [exileApply, Function.update_of_ne huv, hp], fun hsome => ?_⟩
          simp only [exileApply, Function.update_of_ne huv] at hsome
          simp [exileApply, huv, hm hsome]
        · right
          exact ⟨hd, by simp [exileApply, Function.update_of_ne huv, hp],
            by simp [exileApply, hm], hn, h0⟩
      · by_cases hxh : x = h
        · subst x
          -- `w ≠ v` moves to `h`: must be a combat exile (`B.dest w = none`) by `destInj`.
          have hw_exile : B.dest w = none := by
            cases hdw : B.dest w with
            | none => rfl
            | some d =>
              have hdh : h = d := hwdest d hdw
              subst d
              exact absurd (hwf.destInj w v h hdw hsim.dest_v) hwv
          -- `w ∉ s.moved`, so `w` must be in the first branch of `hsim.other`.
          have hw_pos' : s'.pos w = some c := by
            rcases hsim.other w hwv with ⟨hp, _⟩ | ⟨_, _, hwm, _, _⟩
            · rw [hp, hwpos]
            · exact absurd hwm hwnm
          -- Since `h ∉ R_ex(s)` and `w` is an active combat exile reaching `h`, `dmg w h t = 0` on all alive targets.
          have hw_zero : ∀ t ∈ killedSet B \ s.dead, B.dmg w h t = 0 := by
            intro t ht
            by_contra hne0
            have hpos_dmg : 0 < B.dmg w h t := Nat.pos_of_ne_zero hne0
            apply hnotR
            simp only [reservedRelayHexes, mem_biUnion, mem_filter, mem_univ, true_and,
              activeCombatExiles]
            refine ⟨w, ⟨hw_exile, by simp [hwpos], hwnm, hwnu⟩,
              hwf.reachMono w h s.dead (killedSet B) hval.dead_sub hwreach, t, ht, hpos_dmg⟩
          have hleg := hwf.legalExile w hw_exile
          have hex_en : exileEnabled B s' (.exile w) :=
            ⟨hleg.1, hleg.2, hw_exile, by simp [hw_pos']⟩
          refine ExileReach.step (.exile w) hex_en (ih hval1 hnotR1 ?_)
          refine ⟨hsim.dead, hsim.acc, hsim.used, hsim.dest_v,
            by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
            hsim.v_moved, ?_, ?_⟩
          · rcases hsim.v_rel with ⟨hp, hm⟩ | ⟨hnm, c', hp, hne'⟩
            · exact Or.inl ⟨by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hp],
                by simp [exileApply, hm]⟩
            · exact Or.inr ⟨by simp [exileApply, Ne.symm hwv, hnm], c',
                by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hp], hne'⟩
          · intro u huv
            by_cases huw : u = w
            · subst huw
              right
              exact ⟨hw_exile, by simp [exileApply], by simp [exileApply], by simp [exileApply], hw_zero⟩
            · rcases hsim.other u huv with ⟨hp, hm⟩ | ⟨hd, hp, hm, hn, h0⟩
              · left
                refine ⟨by simp [exileApply, Function.update_of_ne huw, hp], fun hsome => ?_⟩
                simp only [exileApply, Function.update_of_ne huw] at hsome
                simp [exileApply, huw, hm hsome]
              · right
                exact ⟨hd, by simp [exileApply, Function.update_of_ne huw, hp],
                  by simp [exileApply, hm], by simp [exileApply, Function.update_of_ne huw, hn], h0⟩
        · -- `w ≠ v` and `x ≠ h`: execute `.move w x` directly in `s'`.
          have hw_br1 : s'.pos w = some c ∧ w ∉ s'.moved := by
            rcases hsim.other w hwv with ⟨hp, hm⟩ | ⟨_, _, hwm, _, _⟩
            · exact ⟨hp.trans hwpos, fun hm' => hwnm ((hm (by simp [hwpos])).1 hm')⟩
            · exact absurd hwm hwnm
          have hmv_en : exileEnabled B s' (.move w x) :=
            ⟨⟨c, hw_br1.1, hxc⟩, hw_br1.2, hsim.used ▸ hwnu, hsim.dead ▸ hwreach,
              aheadAfterMove_empty_ne B hsim hxh hxempty, hwdest⟩
          refine ExileReach.step (.move w x) hmv_en (ih hval1 hnotR1 ?_)
          refine ⟨hsim.dead, hsim.acc, hsim.used, hsim.dest_v,
            by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
            by simp [exileApply, hsim.v_moved], ?_, ?_⟩
          · rcases hsim.v_rel with ⟨hp, hm⟩ | ⟨hnm, c', hp, hne'⟩
            · exact Or.inl ⟨by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hp],
                by simp [exileApply, hm]⟩
            · exact Or.inr ⟨by simp [exileApply, Ne.symm hwv, hnm], c',
                by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hp], hne'⟩
          · intro u huv
            by_cases huw : u = w
            · subst huw
              left
              exact ⟨by simp [exileApply], fun _ => by simp [exileApply]⟩
            · rcases hsim.other u huv with ⟨hp, hm⟩ | ⟨hd, hp, hm, hn, h0⟩
              · left
                refine ⟨by simp [exileApply, Function.update_of_ne huw, hp], fun hsome => ?_⟩
                simp only [exileApply, Function.update_of_ne huw] at hsome
                simp [exileApply, huw, hm hsome]
              · right
                exact ⟨hd, by simp [exileApply, Function.update_of_ne huw, hp],
                  by simp [exileApply, hm], by simp [exileApply, Function.update_of_ne huw, hn], h0⟩
    | atk w e =>
      obtain ⟨hwx, hwpos, hwnu, hwm, hend, hekill, hwdmg⟩ := ha
      have hw_pos_eq : s'.pos w = some hwx ∧ (∀ d, B.dest w = some d → d ≠ B.orig w → w ∈ s'.moved) := by
        by_cases hwv : w = v
        · subst hwv
          rcases hsim.v_rel with ⟨hp, _⟩ | ⟨hnm, c, hp, hne'⟩
          · rw [hp] at hwpos; cases hwpos
            exact ⟨hsim.v_at_h, fun _ _ _ => hsim.v_moved⟩
          · have hc : c = B.orig w := by
              have h0 := hval.unmoved_at_orig w hnm (by simp [hp])
              rw [hp, Option.some.injEq] at h0; exact h0
            have hne_orig : h ≠ B.orig w := hc ▸ hne'.symm
            exact absurd (hwm h hsim.dest_v hne_orig) hnm
        · rcases hsim.other w hwv with ⟨hp, hm⟩ | ⟨_, hp, _, _, h0⟩
          · exact ⟨hp.trans hwpos, fun d hd hne => (hm (by simp [hwpos])).2 (hwm d hd hne)⟩
          · rw [hp] at hwpos; cases hwpos
            have hmem : e ∈ killedSet B \ s.dead := mem_sdiff.2 ⟨by simp [killedSet, hekill], hend⟩
            have hz := h0 e hmem
            omega
      have hatk_en : exileEnabled B s' (.atk w e) :=
        ⟨hwx, hw_pos_eq.1, hsim.used ▸ hwnu, hw_pos_eq.2, hsim.dead ▸ hend, hekill, hwdmg⟩
      refine ExileReach.step (.atk w e) hatk_en (ih hval1 hnotR1 ?_)
      have hpos_eq : s'.pos w = s.pos w := hw_pos_eq.1.trans hwpos.symm
      refine ⟨by simp [exileApply, hpos_eq, hsim.acc, hsim.dead],
        by simp [exileApply, hpos_eq, hsim.acc],
        by simp [exileApply, hsim.used],
        hsim.dest_v, hsim.v_at_h, hsim.v_moved, hsim.v_rel, ?_⟩
      intro u huv
      rcases hsim.other u huv with ⟨hp, hm⟩ | ⟨hd, hp, hm, hn, h0⟩
      · exact Or.inl ⟨hp, hm⟩
      · right
        refine ⟨hd, hp, hm, hn, fun t ht => h0 t ?_⟩
        rw [mem_sdiff] at ht ⊢
        refine ⟨ht.1, fun htd => ht.2 ?_⟩
        simp only [exileApply]
        split_ifs
        · exact mem_insert_of_mem htd
        · exact htd
    | exile w =>
      obtain ⟨hall, hnec, hdest, hsome⟩ := ha
      have hwv : w ≠ v := by rintro rfl; simp [hsim.dest_v] at hdest
      rcases hsim.other w hwv with ⟨hp, _⟩ | ⟨_, _, _, hnone, _⟩
      · have hex_en : exileEnabled B s' (.exile w) := ⟨hall, hnec, hdest, hp ▸ hsome⟩
        refine ExileReach.step (.exile w) hex_en (ih hval1 hnotR1 ?_)
        refine ⟨hsim.dead, hsim.acc, hsim.used, hsim.dest_v,
          by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
          hsim.v_moved, ?_, ?_⟩
        · rcases hsim.v_rel with ⟨hpv, hm⟩ | ⟨hnm, c', hpv, hne'⟩
          · exact Or.inl ⟨by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hpv], hm⟩
          · exact Or.inr ⟨hnm, c', by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hpv], hne'⟩
        · intro u huv
          by_cases huw : u = w
          · subst huw; left; exact ⟨by simp [exileApply], fun hs => by simp [exileApply] at hs⟩
          · rcases hsim.other u huv with ⟨hpu, hm⟩ | ⟨hd, hpu, hm, hn, h0⟩
            · left
              refine ⟨by simp [exileApply, Function.update_of_ne huw, hpu], fun hs => ?_⟩
              simp only [exileApply, Function.update_of_ne huw] at hs
              exact hm hs
            · right
              exact ⟨hd, by simp [exileApply, Function.update_of_ne huw, hpu], hm,
                by simp [exileApply, Function.update_of_ne huw, hn], h0⟩
      · -- `w` was already exiled in `s'`: 0 steps!
        refine ih hval1 hnotR1 ⟨hsim.dead, hsim.acc, hsim.used, hsim.dest_v, hsim.v_at_h,
          hsim.v_moved, ?_, ?_⟩
        · rcases hsim.v_rel with ⟨hpv, hm⟩ | ⟨hnm, c', hpv, hne'⟩
          · exact Or.inl ⟨by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hpv], hm⟩
          · exact Or.inr ⟨hnm, c', by simp [exileApply, Function.update_of_ne (Ne.symm hwv), hpv], hne'⟩
        · intro u huv
          by_cases huw : u = w
          · subst huw; left; exact ⟨by simp [exileApply, hnone], fun hs => by simp [exileApply] at hs⟩
          · rcases hsim.other u huv with ⟨hpu, hm⟩ | ⟨hd, hpu, hm, hn, h0⟩
            · left
              refine ⟨by simp [exileApply, Function.update_of_ne huw, hpu], fun hs => ?_⟩
              simp only [exileApply, Function.update_of_ne huw] at hs
              exact hm hs
            · right
              exact ⟨hd, by simp [exileApply, Function.update_of_ne huw, hpu], hm, hn, h0⟩

/-- **Theorem 1 (`uncontested_close_commutes`)**:
For any valid state `s` and enabled non-exiled move `.move v h` (`B.dest v = some h`) whose destination
`h ∉ R_ex(s)` is not a reserved combat-exile relay hex, executing `.move v h` preserves realizability (`↔`). -/
theorem uncontested_close_commutes (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {s : ExileSt U E H} (hval : ValidExileSt B s)
    {v : U} {h : H} (hdest : B.dest v = some h)
    (hen : exileEnabled B s (.move v h))
    (hnotR : h ∉ reservedRelayHexes B s) :
    ExileReach B s ↔ ExileReach B (exileApply B s (.move v h)) := by
  constructor
  · intro hr
    obtain ⟨⟨c, hpos, hne⟩, hnm, _, _, _, _⟩ := hen
    refine reach_of_aheadAfterMove B hwf (v := v) (h := h) hr hval hnotR ?_
    refine ⟨rfl, rfl, rfl, hdest, by simp [exileApply], by simp [exileApply],
      Or.inr ⟨hnm, c, hpos, hne.symm⟩, fun u huv => Or.inl ?_⟩
    exact ⟨by simp [exileApply, Function.update_of_ne huv], fun _ => by simp [exileApply, huv]⟩
  · intro hr'
    exact ExileReach.step (.move v h) hen hr'

/-! ## Part 2: Theorem 2 (`single_target_relay_hex_irrelevant`) -/

/-- Three-step atomic relay strike (`Move u h → Atk u t → Exile u`) on `ExileBoard`. -/
def exileApply₃ (B : ExileBoard U E H) (s : ExileSt U E H) (u : U) (h : H) (t : E) : ExileSt U E H :=
  exileApply B (exileApply B (exileApply B s (.move u h)) (.atk u t)) (.exile u)

/-- Candidate currently empty reachable relay hexes `cand(u, t)` for a combat exile `u` striking `t`. -/
def relayCand (B : ExileBoard U E H) (s : ExileSt U E H) (u : U) (t : E) : Finset H :=
  univ.filter fun h =>
    (∃ c, s.pos u = some c ∧ h ≠ c) ∧
    B.reach u h s.dead = true ∧
    (∀ w, s.pos w ≠ some h) ∧
    0 < B.dmg u h t

/-- Uniform moved-attack damage across non-origin relay hexes (holds in Minions because a unit's attack
damage from any in-range non-origin hex depends only on unit/target stats, not the specific hex). -/
def RelayDmgUniform (B : ExileBoard U E H) : Prop :=
  ∀ u h₁ h₂ t, h₁ ≠ B.orig u → h₂ ≠ B.orig u →
    0 < B.dmg u h₁ t → 0 < B.dmg u h₂ t → B.dmg u h₁ t = B.dmg u h₂ t

theorem exileApply₃_eq_dpRelayStrikeApply (B : ExileBoard U E H) (s : ExileSt U E H)
    (u : U) (h : H) (t : E) :
    exileApply₃ B s u h t = dpRelayStrikeApply B s u h t := by
  ext x <;> simp [exileApply₃, exileApply, dpRelayStrikeApply, Function.update_idem]

/-- **Theorem 2 (`single_target_relay_hex_irrelevant`)**:
For a non-multi combat exile `u` that immediately exiles after striking `t`, any two currently empty
relay hexes `h₁, h₂ ∈ relayCand B s u t` with equal attack damage (`B.dmg u h₁ t = B.dmg u h₂ t`,
automatic under `RelayDmgUniform B`) yield **identical** post-exile board states (`exileApply₃ h₁ = exileApply₃ h₂`). -/
theorem single_target_relay_hex_irrelevant (B : ExileBoard U E H) (s : ExileSt U E H)
    (u : U) (t : E) (h₁ h₂ : H)
    (_hh₁ : h₁ ∈ relayCand B s u t) (_hh₂ : h₂ ∈ relayCand B s u t)
    (hdmg : B.dmg u h₁ t = B.dmg u h₂ t) :
    exileApply₃ B s u h₁ t = exileApply₃ B s u h₂ t := by
  rw [exileApply₃_eq_dpRelayStrikeApply, exileApply₃_eq_dpRelayStrikeApply]
  unfold dpRelayStrikeApply
  rw [hdmg]

theorem single_target_relay_hex_irrelevant_of_uniform (B : ExileBoard U E H)
    (hunif : RelayDmgUniform B) {s : ExileSt U E H} (hval : ValidExileSt B s)
    {u : U} (hnm : u ∉ s.moved) (t : E) {h₁ h₂ : H}
    (hh₁ : h₁ ∈ relayCand B s u t) (hh₂ : h₂ ∈ relayCand B s u t) :
    exileApply₃ B s u h₁ t = exileApply₃ B s u h₂ t := by
  have hh₁' := hh₁; have hh₂' := hh₂
  simp only [relayCand, mem_filter, mem_univ, true_and] at hh₁' hh₂'
  obtain ⟨⟨c₁, hp₁, hne₁⟩, _, _, hd₁⟩ := hh₁'
  obtain ⟨⟨c₂, hp₂, hne₂⟩, _, _, hd₂⟩ := hh₂'
  have hc₁ : c₁ = B.orig u := by
    have h0 := hval.unmoved_at_orig u hnm (by simp [hp₁])
    rw [hp₁, Option.some.injEq] at h0; exact h0
  have hc₂ : c₂ = B.orig u := by
    have h0 := hval.unmoved_at_orig u hnm (by simp [hp₂])
    rw [hp₂, Option.some.injEq] at h0; exact h0
  exact single_target_relay_hex_irrelevant B s u t h₁ h₂ hh₁ hh₂
    (hunif u h₁ h₂ t (hc₁ ▸ hne₁) (hc₂ ▸ hne₂) hd₁ hd₂)

/-! ## Part 3: Theorem 3 (`can_prove_impossible_uncontested_exiles`) -/

/-- Whether all declared kill targets are already dead in state `s` (`all_dead` in `steps.rs:8202`). -/
def allDeadS (B : ExileBoard U E H) (s : ExileSt U E H) : Prop :=
  ∀ e, B.kill e = true → e ∈ s.dead

/-- Attack damage of unit `u` against target `t` from its current hex in state `s` (0 if exiled). -/
def posDmgS (B : ExileBoard U E H) (s : ExileSt U E H) (u : U) (t : E) : ℕ :=
  match s.pos u with
  | some h => B.dmg u h t
  | none => 0

/-- Net state after a non-exiled killing group `G : Finset U` attacks target `t` on `ExileBoard`. -/
def nonExileGroupApplyS (B : ExileBoard U E H) (s : ExileSt U E H) (t : E) (G : Finset U) :
    ExileSt U E H :=
  let a := s.acc t + ∑ u ∈ G, posDmgS B s u t
  { s with
    used := s.used ∪ G
    acc := Function.update s.acc t a
    dead := if B.hp t ≤ a then insert t s.dead else s.dead }

/-- Valid non-exiled killing group `G : Finset U` for target `t` on `ExileBoard`. -/
def nonExileGroupOKS (B : ExileBoard U E H) (s : ExileSt U E H) (t : E) (G : Finset U) : Prop :=
  G.Nonempty ∧ t ∉ s.dead ∧ B.kill t = true ∧
  (∀ u ∈ G,
    (B.dest u).isSome ∧
    (∃ h, s.pos u = some h ∧ 0 < B.dmg u h t) ∧
    u ∉ s.used ∧
    (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved)) ∧
  B.hp t ≤ s.acc t + ∑ u ∈ G, posDmgS B s u t

/-- Minimal single-shot killing group (`steps.rs:8401` `got - mind >= need` pruning). -/
def minimalGroupS (B : ExileBoard U E H) (s : ExileSt U E H) (t : E) (G : Finset U) : Prop :=
  ∀ u ∈ G, s.acc t + ∑ v ∈ G.erase u, posDmgS B s v t < B.hp t

/-- A single-hex canonical relay picker (`exile_strike_hex` in `steps.rs:7771-7786`): selects at most ONE
empty reachable relay hex `h ∈ relayCand B s u e` per `(u, e)` (whenever one exists). -/
def ValidRelayPicker (B : ExileBoard U E H)
    (relayPick : U → ExileSt U E H → E → Option H) : Prop :=
  ∀ u s e,
    (∀ h, relayPick u s e = some h → h ∈ relayCand B s u e) ∧
    ((relayCand B s u e).Nonempty → (relayPick u s e).isSome)

/-- Every `ExileBoard` admits a canonical valid single-hex relay picker. -/
noncomputable def canonicalRelayPicker (B : ExileBoard U E H) :
    U → ExileSt U E H → E → Option H :=
  fun u s e =>
    if h : (relayCand B s u e).Nonempty then some h.choose else none

theorem canonicalRelayPicker_valid (B : ExileBoard U E H) :
    ValidRelayPicker B (canonicalRelayPicker B) := by
  intro u s e
  unfold canonicalRelayPicker
  split_ifs with hne
  · exact ⟨fun h hh => (by cases hh; exact hne.choose_spec), fun _ => rfl⟩
  · exact ⟨fun h hh => (by cases hh), fun h' => absurd h' hne⟩

/-- Patched eager-close single-shot combat-exile DP (`EagerDPExileReach B relayPick`):
faithfully models `steps.rs::dp_realize_outcome_bounded` for cycle-free single-shot (`multi_mask == 0`)
declarations WITH the required patches to soundly widen `can_prove_impossible`:
1. `closeMove`: runs `close()` eagerly on entry before any attack or exile;
2. `nonExileGroup`: fires non-exiled attackers only in `minimalGroupS` killing groups (`steps.rs:8401`);
3. `earlyExile`: gated strictly on `allDeadS B s ∨ B.orig u ∈ nonExileDests B ∪ reservedRelayHexes B s`
   (matching `steps.rs:8220-8237` final exile cleanup + patched `steps.rs:8627` `pending_dests | exile_relay_bb`);
4. `originStrikeExile`: atomic origin `Attack -> Exile` (killing or leading blow, unblocked even when `pending = ∅`);
5. `relayStrikeExile`: atomic relay `Move -> Attack -> Exile` using ONLY the single canonical relay hex
   `relayPick u s e = some h` (connecting Theorem 2 `single_target_relay_hex_irrelevant_of_uniform`!). -/
inductive EagerDPExileReach (B : ExileBoard U E H)
    (relayPick : U → ExileSt U E H → E → Option H) : ExileSt U E H → Prop
  | done {s} : exileGoal B s → EagerDPExileReach B relayPick s
  | closeMove {s} (u : U) (c d : H) :
      B.dest u = some d → s.pos u = some c → d ≠ c → u ∉ s.moved → u ∉ s.used →
      B.reach u d s.dead = true → (∀ w, s.pos w ≠ some d) →
      EagerDPExileReach B relayPick (exileApply B s (.move u d)) → EagerDPExileReach B relayPick s
  | nonExileGroup {s} (t : E) (G : Finset U) :
      (∀ v d, B.dest v = some d → ¬ exileEnabled B s (.move v d)) →
      nonExileGroupOKS B s t G → minimalGroupS B s t G →
      EagerDPExileReach B relayPick (nonExileGroupApplyS B s t G) → EagerDPExileReach B relayPick s
  | earlyExile {s} (u : U) :
      (∀ v d, B.dest v = some d → ¬ exileEnabled B s (.move v d)) →
      (allDeadS B s ∨ B.orig u ∈ nonExileDests B ∪ reservedRelayHexes B s) →
      B.allowExile = true → B.isNecro u = false → B.dest u = none → (s.pos u).isSome →
      EagerDPExileReach B relayPick (exileApply B s (.exile u)) → EagerDPExileReach B relayPick s
  | originStrikeExile {s} (u : U) (c : H) (e : E) :
      (∀ v d, B.dest v = some d → ¬ exileEnabled B s (.move v d)) →
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.used → e ∉ s.dead → B.kill e = true → 0 < B.dmg u c e →
      EagerDPExileReach B relayPick (dpOriginStrikeApply B s u c e) → EagerDPExileReach B relayPick s
  | relayStrikeExile {s} (u : U) (c h : H) (e : E) :
      (∀ v d, B.dest v = some d → ¬ exileEnabled B s (.move v d)) →
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.moved → u ∉ s.used →
      relayPick u s e = some h → e ∉ s.dead → B.kill e = true →
      EagerDPExileReach B relayPick (dpRelayStrikeApply B s u h e) → EagerDPExileReach B relayPick s

private structure ExileBetterS (r r' : ExileSt U E H) : Prop where
  dead : r.dead = r'.dead
  pos : r.pos = r'.pos
  moved : ∀ u, (r.pos u).isSome → (u ∈ r.moved ↔ u ∈ r'.moved)
  used : ∀ u, (r.pos u).isSome → u ∈ r.used → u ∈ r'.used
  acc : ∀ e, e ∉ r.dead → r.acc e = r'.acc e

private theorem dpExileReach_of_betterS (B : ExileBoard U E H) {r r' : ExileSt U E H}
    (hb : ExileBetterS r r') (h : DPExileReach B r') : DPExileReach B r := by
  induction h generalizing r with
  | done hg =>
    refine .done ?_
    unfold exileGoal at *; rw [hb.dead, hb.pos]; exact hg
  | closeMove u c d hdest hpos hne hnm hnu hreach hempty _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    refine .closeMove u c d hdest (hb.pos.symm ▸ hpos) hne
      (fun hm => hnm ((hb.moved u hsome).1 hm)) (fun hu => hnu (hb.used u hsome hu))
      (hb.dead ▸ hreach) (fun w => hb.pos.symm ▸ hempty w) (ih ?_)
    refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
    · intro w hw
      by_cases hwu : w = u
      · subst hwu; simp [exileApply]
      · simp only [exileApply, Function.update_of_ne hwu] at hw ⊢
        simp [hwu, hb.moved w hw]
    · intro w hw hu'
      by_cases hwu : w = u
      · subst hwu; exact hb.used w hsome hu'
      · simp only [exileApply, Function.update_of_ne hwu] at hw
        exact hb.used w hw hu'
  | nonExileAtk u h e hdest hpos hnu hmv hnd hk hdmg _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
    have hacc_e : r.acc e = _ := hb.acc e hnd_r
    refine .nonExileAtk u h e hdest (hb.pos.symm ▸ hpos) (fun hu => hnu (hb.used u hsome hu))
      (fun d hd hne' => (hb.moved u hsome).2 (hmv d hd hne')) hnd_r hk hdmg (ih ?_)
    refine ⟨by simp [exileApply, hb.pos, hacc_e, hb.dead], hb.pos, hb.moved, ?_, ?_⟩
    · intro w hw hu'
      simp only [exileApply, mem_insert] at hu' ⊢
      rcases hu' with rfl | hu''
      · exact Or.inl rfl
      · exact Or.inr (hb.used w hw hu'')
    · intro x hx
      simp only [exileApply, hb.pos, hacc_e] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, hb.acc x hx']
  | earlyExile u hall hnec hdest hsome _ ih =>
    refine .earlyExile u hall hnec hdest (hb.pos.symm ▸ hsome) (ih ?_)
    refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
      simp only [exileApply, Function.update_of_ne hwu] at hw
      exact hb.moved w hw
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
      simp only [exileApply, Function.update_of_ne hwu] at hw
      exact hb.used w hw hu'
  | originStrikeExile u c e hall hnec hdest hpos hnu hnd hk hdmg _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
    have hacc_e : r.acc e = _ := hb.acc e hnd_r
    refine .originStrikeExile u c e hall hnec hdest (hb.pos.symm ▸ hpos)
      (fun hu => hnu (hb.used u hsome hu)) hnd_r hk hdmg (ih ?_)
    refine ⟨by simp [dpOriginStrikeApply, hacc_e, hb.dead],
      by simp [dpOriginStrikeApply, hb.pos], ?_, ?_, ?_⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [dpOriginStrikeApply] at hw
      simp only [dpOriginStrikeApply, Function.update_of_ne hwu] at hw
      exact hb.moved w hw
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [dpOriginStrikeApply] at hw
      simp only [dpOriginStrikeApply, Function.update_of_ne hwu] at hw
      simp only [dpOriginStrikeApply, mem_insert] at hu' ⊢
      rcases hu' with rfl | hu''
      · exact absurd rfl hwu
      · exact Or.inr (hb.used w hw hu'')
    · intro x hx
      simp only [dpOriginStrikeApply, hacc_e] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, hb.acc x hx']
  | relayStrikeExile u c h e hall hnec hdest hpos hne hnm hnu hreach hempty hnd hk hdmg _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
    have hacc_e : r.acc e = _ := hb.acc e hnd_r
    refine .relayStrikeExile u c h e hall hnec hdest (hb.pos.symm ▸ hpos) hne
      (fun hm => hnm ((hb.moved u hsome).1 hm)) (fun hu => hnu (hb.used u hsome hu))
      (hb.dead ▸ hreach) (fun w => hb.pos.symm ▸ hempty w) hnd_r hk hdmg (ih ?_)
    refine ⟨by simp [dpRelayStrikeApply, hacc_e, hb.dead],
      by simp [dpRelayStrikeApply, hb.pos], ?_, ?_, ?_⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [dpRelayStrikeApply] at hw
      simp only [dpRelayStrikeApply, Function.update_of_ne hwu] at hw
      simp [dpRelayStrikeApply, hwu, hb.moved w hw]
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [dpRelayStrikeApply] at hw
      simp only [dpRelayStrikeApply, Function.update_of_ne hwu] at hw
      simp only [dpRelayStrikeApply, mem_insert] at hu' ⊢
      rcases hu' with rfl | hu''
      · exact absurd rfl hwu
      · exact Or.inr (hb.used w hw hu'')
    · intro x hx
      simp only [dpRelayStrikeApply, hacc_e] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, hb.acc x hx']

private theorem dpExileReach_of_nonExileGroupS (B : ExileBoard U E H) {s : ExileSt U E H}
    {t : E} {G : Finset U} (hG : nonExileGroupOKS B s t G)
    (hr : DPExileReach B (nonExileGroupApplyS B s t G)) : DPExileReach B s := by
  induction G using Finset.strongInduction generalizing s with
  | H G ih =>
    obtain ⟨⟨v, hv⟩, hnd, hk, hspec, hsum⟩ := hG
    obtain ⟨hvdest, ⟨hvh, hvpos, hvdmg⟩, hvnu, hvmv⟩ := hspec v hv
    have hpd : posDmgS B s v t = B.dmg v hvh t := by simp [posDmgS, hvpos]
    by_cases hkill_v : B.hp t ≤ s.acc t + B.dmg v hvh t
    · refine .nonExileAtk v hvh t hvdest hvpos hvnu hvmv hnd hk hvdmg (dpExileReach_of_betterS B ?_ hr)
      refine ⟨by simp [exileApply, nonExileGroupApplyS, hvpos, hkill_v, hsum], rfl,
        fun _ _ => Iff.rfl, fun w _ hw => ?_, fun x hx => ?_⟩
      · simp only [exileApply, nonExileGroupApplyS, mem_insert, mem_union] at hw ⊢
        rcases hw with rfl | hw'
        · exact Or.inr hv
        · exact Or.inl hw'
      · simp only [exileApply, nonExileGroupApplyS, hvpos, hkill_v, ite_true] at hx ⊢
        have hxt : x ≠ t := by rintro rfl; simp at hx
        simp [Function.update_of_ne hxt]
    · have hsum_split : ∑ u ∈ G, posDmgS B s u t = B.dmg v hvh t + ∑ u ∈ G.erase v, posDmgS B s u t := by
        rw [← add_sum_erase G _ hv, hpd]
      have hne' : (G.erase v).Nonempty := by
        by_contra h0; rw [not_nonempty_iff_eq_empty] at h0
        rw [h0, sum_empty, add_zero] at hsum_split; omega
      let s1 := exileApply B s (.atk v t)
      have hpos_eq : s1.pos = s.pos := rfl
      have hsd : ∑ u ∈ G.erase v, posDmgS B s1 u t = ∑ u ∈ G.erase v, posDmgS B s u t := by
        simp [posDmgS, hpos_eq]
      have hG' : nonExileGroupOKS B s1 t (G.erase v) := by
        refine ⟨hne', by simp [s1, exileApply, hvpos, hkill_v, hnd], hk, fun u hu => ?_, ?_⟩
        · obtain ⟨h1, h2, h3, h4⟩ := hspec u (mem_of_mem_erase hu)
          exact ⟨h1, h2, by simp [s1, exileApply, ne_of_mem_erase hu, h3], h4⟩
        · rw [hsd]; simp only [s1, exileApply, hvpos, Function.update_self]; omega
      refine .nonExileAtk v hvh t hvdest hvpos hvnu hvmv hnd hk hvdmg
        (ih (G.erase v) (erase_ssubset hv) hG' ?_)
      convert hr using 1
      refine ExileSt.ext rfl ?_ rfl ?_ ?_
      · simp only [nonExileGroupApplyS]
        rw [hsd]
        simp only [exileApply, hvpos, hkill_v, ite_false, Function.update_self]
        have heq : s.acc t + B.dmg v hvh t + ∑ u ∈ G.erase v, posDmgS B s u t =
            s.acc t + ∑ u ∈ G, posDmgS B s u t := by omega
        rw [heq]
      · ext w; simp only [nonExileGroupApplyS, exileApply, mem_union, mem_insert, mem_erase]
        by_cases hwv : w = v
        · subst hwv; simp [hv]
        · simp [hwv]
      · simp only [nonExileGroupApplyS]
        rw [hsd]
        simp only [exileApply, hvpos, Function.update_self, Function.update_idem]
        have heq : s.acc t + B.dmg v hvh t + ∑ u ∈ G.erase v, posDmgS B s u t =
            s.acc t + ∑ u ∈ G, posDmgS B s u t := by omega
        rw [heq]

theorem dpExileReach_of_eagerDPExileReach (B : ExileBoard U E H)
    {relayPick : U → ExileSt U E H → E → Option H} (hpick : ValidRelayPicker B relayPick)
    {s : ExileSt U E H} (h : EagerDPExileReach B relayPick s) : DPExileReach B s := by
  induction h with
  | done hg => exact .done hg
  | closeMove u c d h1 h2 h3 h4 h5 h6 h7 _ ih => exact .closeMove u c d h1 h2 h3 h4 h5 h6 h7 ih
  | nonExileGroup t G _ hG _ _ ih => exact dpExileReach_of_nonExileGroupS B hG ih
  | earlyExile u _ _ h1 h2 h3 h4 _ ih => exact .earlyExile u h1 h2 h3 h4 ih
  | originStrikeExile u c e _ h1 h2 h3 h4 h5 h6 h7 h8 _ ih =>
    exact .originStrikeExile u c e h1 h2 h3 h4 h5 h6 h7 h8 ih
  | @relayStrikeExile s u c h e _ h1 h2 h3 h4 h5 h6 hsp h7 h8 _ ih =>
    have hcand := (hpick u s e).1 h hsp
    simp only [relayCand, mem_filter, mem_univ, true_and] at hcand
    obtain ⟨⟨c', hpos', hne'⟩, hreach, hempty, hdmg⟩ := hcand
    have hcc : c' = c := by rw [h4] at hpos'; cases hpos'; rfl
    subst hcc
    exact .relayStrikeExile u c' h e h1 h2 h3 h4 hne' h5 h6 hreach hempty h7 h8 hdmg ih

theorem exileReach_of_eagerDPExileReach (B : ExileBoard U E H)
    {relayPick : U → ExileSt U E H → E → Option H} (hpick : ValidRelayPicker B relayPick)
    {s : ExileSt U E H} (h : EagerDPExileReach B relayPick s) : ExileReach B s :=
  exileReach_of_dpExileReach B (dpExileReach_of_eagerDPExileReach B hpick h)

/-- Dominance relation after a single-shot combat exile `u` has already been exiled (and possibly dealt
its single blow early): `s'` has more dead enemies, at least as much damage on every still-alive enemy,
fewer used non-`u` units, `s'.pos u = none`, and agrees on all `w ≠ u`. -/
private structure ExileDom (B : ExileBoard U E H) (u : U) (s s' : ExileSt U E H) : Prop where
  dest_u : B.dest u = none
  u_exiled' : s'.pos u = none
  pos_other : ∀ w, w ≠ u → s'.pos w = s.pos w
  moved_other : ∀ w, w ≠ u → (w ∈ s'.moved ↔ w ∈ s.moved)
  used_other : ∀ w, w ≠ u → w ∈ s'.used → w ∈ s.used
  dead_sub : s.dead ⊆ s'.dead
  acc_le : ∀ e, e ∉ s'.dead → s.acc e ≤ s'.acc e

private theorem exileReach_of_exileDom (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {u : U} {s s' : ExileSt U E H}
    (hr : ExileReach B s) (hu_inert : s.pos u = none ∨ u ∈ s.used)
    (hdom : ExileDom B u s s') : ExileReach B s' := by
  induction hr generalizing s' with
  | @done s hg =>
    refine ExileReach.done ?_
    rcases hg with ⟨e, he, hne⟩ | ⟨hpos, hkill⟩
    · exact Or.inl ⟨e, hdom.dead_sub he, hne⟩
    · refine Or.inr ⟨fun w => ?_, fun e he => hdom.dead_sub (hkill e he)⟩
      by_cases hwu : w = u
      · subst hwu; rw [hdom.u_exiled', hdom.dest_u]
      · rw [hdom.pos_other w hwu, hpos w]
  | @step s a ha _ ih =>
    cases a with
    | move w x =>
      obtain ⟨⟨c, hwpos, hxc⟩, hwnm, hwnu, hwreach, hxempty, hwdest⟩ := ha
      have hwu : w ≠ u := by
        rintro rfl
        rcases hu_inert with hnone | hu
        · rw [hnone] at hwpos; cases hwpos
        · exact hwnu hu
      have hmv_en : exileEnabled B s' (.move w x) := by
        refine ⟨⟨c, (hdom.pos_other w hwu).trans hwpos, hxc⟩,
          fun hm => hwnm ((hdom.moved_other w hwu).1 hm),
          fun hu => hwnu (hdom.used_other w hwu hu),
          hwf.reachMono w x s.dead s'.dead hdom.dead_sub hwreach, ?_, hwdest⟩
        intro z hz
        by_cases hzu : z = u
        · subst hzu; rw [hdom.u_exiled'] at hz; cases hz
        · exact hxempty z ((hdom.pos_other z hzu) ▸ hz)
      refine ExileReach.step (.move w x) hmv_en (ih ?_ ?_)
      · rcases hu_inert with hnone | hu
        · exact Or.inl (by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hnone])
        · exact Or.inr hu
      · refine ⟨hdom.dest_u,
          by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hdom.u_exiled'],
          fun z hzu => by
            by_cases hzw : z = w
            · subst hzw; simp [exileApply]
            · simp [exileApply, Function.update_of_ne hzw, hdom.pos_other z hzu],
          fun z hzu => by
            by_cases hzw : z = w
            · subst hzw; simp [exileApply]
            · simp [exileApply, hzw, hdom.moved_other z hzu],
          hdom.used_other, hdom.dead_sub, hdom.acc_le⟩
    | atk w e =>
      obtain ⟨h, hwpos, hwnu, hwm, hend, hekill, hwdmg⟩ := ha
      have hwu : w ≠ u := by
        rintro rfl
        rcases hu_inert with hnone | hu
        · rw [hnone] at hwpos; cases hwpos
        · exact hwnu hu
      have hu_inert' : (exileApply B s (.atk w e)).pos u = none ∨ u ∈ (exileApply B s (.atk w e)).used := by
        rcases hu_inert with hnone | hu
        · exact Or.inl hnone
        · exact Or.inr (by simp [exileApply, hu])
      by_cases hed' : e ∈ s'.dead
      · refine ih hu_inert' ?_
        refine ⟨hdom.dest_u, hdom.u_exiled', hdom.pos_other, hdom.moved_other,
          fun z hzu hz => by simp [exileApply, hdom.used_other z hzu hz], ?_, ?_⟩
        · intro x hx
          simp only [exileApply] at hx
          split_ifs at hx
          · rcases mem_insert.1 hx with rfl | hx'
            · exact hed'
            · exact hdom.dead_sub hx'
          · exact hdom.dead_sub hx
        · intro x hx
          have hxe : x ≠ e := by rintro rfl; exact hx hed'
          simp only [exileApply, Function.update_of_ne hxe]
          exact hdom.acc_le x hx
      · have hatk_en : exileEnabled B s' (.atk w e) :=
          ⟨h, (hdom.pos_other w hwu).trans hwpos, fun hu => hwnu (hdom.used_other w hwu hu),
            fun d hd hne => (hdom.moved_other w hwu).2 (hwm d hd hne), hed', hekill, hwdmg⟩
        refine ExileReach.step (.atk w e) hatk_en (ih hu_inert' ?_)
        have hpos_eq : s'.pos w = some h := (hdom.pos_other w hwu).trans hwpos
        have hacc_e : s.acc e ≤ s'.acc e := hdom.acc_le e hed'
        refine ⟨hdom.dest_u, hdom.u_exiled', hdom.pos_other, hdom.moved_other, ?_, ?_, ?_⟩
        · intro z hzu hz
          simp only [exileApply, mem_insert] at hz ⊢
          rcases hz with rfl | hz'
          · exact Or.inl rfl
          · exact Or.inr (hdom.used_other z hzu hz')
        · intro x hx
          simp only [exileApply, hwpos, hpos_eq] at hx ⊢
          split_ifs at hx with h1
          · have h2 : B.hp e ≤ s'.acc e + B.dmg w h e := by omega
            simp only [h2, ite_true]
            rcases mem_insert.1 hx with rfl | hx'
            · exact mem_insert_self _ _
            · exact mem_insert_of_mem (hdom.dead_sub hx')
          · split_ifs
            · exact mem_insert_of_mem (hdom.dead_sub hx)
            · exact hdom.dead_sub hx
        · intro x hx
          simp only [exileApply, hwpos, hpos_eq] at hx ⊢
          by_cases hxe : x = e
          · subst hxe
            simp only [Function.update_self]
            omega
          · have hx' : x ∉ s'.dead := fun hm => hx (by split_ifs <;> simp [hm])
            simp only [Function.update_of_ne hxe]
            exact hdom.acc_le x hx'
    | exile w =>
      obtain ⟨hall, hnec, hdest, hsome⟩ := ha
      by_cases hwu : w = u
      · subst hwu
        refine ih (Or.inl (by simp [exileApply])) ⟨hdom.dest_u, hdom.u_exiled',
          fun z hzu => by simp [exileApply, Function.update_of_ne hzu, hdom.pos_other z hzu],
          hdom.moved_other, hdom.used_other, hdom.dead_sub, hdom.acc_le⟩
      · have hex_en : exileEnabled B s' (.exile w) :=
          ⟨hall, hnec, hdest, (hdom.pos_other w hwu) ▸ hsome⟩
        refine ExileReach.step (.exile w) hex_en (ih ?_ ?_)
        · rcases hu_inert with hnone | hu
          · exact Or.inl (by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hnone])
          · exact Or.inr hu
        · refine ⟨hdom.dest_u,
            by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hdom.u_exiled'],
            fun z hzu => by
              by_cases hzw : z = w
              · subst hzw; simp [exileApply]
              · simp [exileApply, Function.update_of_ne hzw, hdom.pos_other z hzu],
            hdom.moved_other, hdom.used_other, hdom.dead_sub, hdom.acc_le⟩

/-- Pulling an immobile combat exile `u`'s future single blow (if any) and exile to the front.
If `u` (`B.dest u = none`) is at `h` and already immobile (`u ∈ s.moved`), then from `ExileReach B s`:
* EITHER `u` never attacks, so `ExileReach B (exileApply B s (.exile u))` holds;
* OR `u` attacks some alive `e` (`B.kill e = true`, `0 < B.dmg u h e`), so
  `ExileReach B (dpOriginStrikeApply B s u h e)` holds! -/
private theorem collapse_immobile_exile (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {u : U} {h : H} {s : ExileSt U E H}
    (hr : ExileReach B s) (hdest : B.dest u = none) (hpos : s.pos u = some h)
    (hmv : u ∈ s.moved) (hnu : u ∉ s.used) :
    ExileReach B (exileApply B s (.exile u)) ∨
    ∃ e, e ∉ s.dead ∧ B.kill e = true ∧ 0 < B.dmg u h e ∧
      ExileReach B (dpOriginStrikeApply B s u h e) := by
  induction hr with
  | @done s hg =>
    left
    refine ExileReach.done ?_
    rcases hg with ⟨e, he, hne⟩ | ⟨hp, _⟩
    · exact Or.inl ⟨e, he, hne⟩
    · have := hp u; rw [hpos, hdest] at this; cases this
  | @step s a ha hr_next ih =>
    cases a with
    | move w x =>
      have hwu : w ≠ u := by rintro rfl; exact ha.2.1 hmv
      have hpos1 : (exileApply B s (.move w x)).pos u = some h := by
        simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpos]
      rcases ih hpos1 (by simp [exileApply, hmv]) hnu with h0 | ⟨e, hnd, hk, hd, hr1⟩
      · left
        have hmv_en : exileEnabled B (exileApply B s (.exile u)) (.move w x) := by
          obtain ⟨⟨c, hp, hne⟩, h1, h2, h3, h4, h5⟩ := ha
          refine ⟨⟨c, by simp [exileApply, Function.update_of_ne hwu, hp], hne⟩, h1, h2, h3, ?_, h5⟩
          intro z hz
          by_cases hzu : z = u
          · subst hzu; simp [exileApply] at hz
          · simp [exileApply, Function.update_of_ne hzu] at hz
            exact h4 z hz
        have hcomm : exileApply B (exileApply B s (.exile u)) (.move w x) =
            exileApply B (exileApply B s (.move w x)) (.exile u) := by
          ext z <;> simp [exileApply, Function.update_comm hwu]
        exact ExileReach.step (.move w x) hmv_en (hcomm ▸ h0)
      · right
        refine ⟨e, hnd, hk, hd, ?_⟩
        have hmv_en : exileEnabled B (dpOriginStrikeApply B s u h e) (.move w x) := by
          obtain ⟨⟨c, hp, hne⟩, h1, h2, h3, h4, h5⟩ := ha
          refine ⟨⟨c, by simp [dpOriginStrikeApply, Function.update_of_ne hwu, hp], hne⟩, h1,
            by simp [dpOriginStrikeApply, hwu, h2],
            hwf.reachMono w x s.dead _ (by simp only [dpOriginStrikeApply]; split_ifs <;> simp [subset_insert]) h3,
            ?_, h5⟩
          intro z hz
          by_cases hzu : z = u
          · subst hzu; simp [dpOriginStrikeApply] at hz
          · simp [dpOriginStrikeApply, Function.update_of_ne hzu] at hz
            exact h4 z hz
        have hcomm : exileApply B (dpOriginStrikeApply B s u h e) (.move w x) =
            dpOriginStrikeApply B (exileApply B s (.move w x)) u h e := by
          ext z <;> simp [exileApply, dpOriginStrikeApply, Function.update_comm hwu]
          rfl
        exact ExileReach.step (.move w x) hmv_en (hcomm ▸ hr1)
    | exile w =>
      by_cases hwu : w = u
      · subst hwu; exact Or.inl hr_next
      · have hpos1 : (exileApply B s (.exile w)).pos u = some h := by
          simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpos]
        rcases ih hpos1 hmv hnu with h0 | ⟨e, hnd, hk, hd, hr1⟩
        · left
          obtain ⟨h1, h2, h3, h4⟩ := ha
          have hex_en : exileEnabled B (exileApply B s (.exile u)) (.exile w) :=
            ⟨h1, h2, h3, by simp [exileApply, Function.update_of_ne hwu, h4]⟩
          have hcomm : exileApply B (exileApply B s (.exile u)) (.exile w) =
              exileApply B (exileApply B s (.exile w)) (.exile u) := by
            ext z <;> simp [exileApply, Function.update_comm hwu]
          exact ExileReach.step (.exile w) hex_en (hcomm ▸ h0)
        · right
          refine ⟨e, hnd, hk, hd, ?_⟩
          obtain ⟨h1, h2, h3, h4⟩ := ha
          have hex_en : exileEnabled B (dpOriginStrikeApply B s u h e) (.exile w) :=
            ⟨h1, h2, h3, by simp [dpOriginStrikeApply, Function.update_of_ne hwu, h4]⟩
          have hcomm : exileApply B (dpOriginStrikeApply B s u h e) (.exile w) =
              dpOriginStrikeApply B (exileApply B s (.exile w)) u h e := by
            ext z <;> simp [exileApply, dpOriginStrikeApply, Function.update_comm hwu]
            rfl
          exact ExileReach.step (.exile w) hex_en (hcomm ▸ hr1)
    | atk w e =>
      obtain ⟨hwx, hwpos, hwnu, hwm, hend, hekill, hwdmg⟩ := ha
      by_cases hwu : w = u
      · subst w
        rw [hpos, Option.some.injEq] at hwpos; subst hwpos
        right
        refine ⟨e, hend, hekill, hwdmg, ?_⟩
        refine exileReach_of_exileDom B hwf (u := u) hr_next (Or.inr (by simp [exileApply])) ?_
        refine ⟨hdest, by simp [dpOriginStrikeApply],
          fun z hzu => by simp [dpOriginStrikeApply, exileApply, Function.update_of_ne hzu],
          fun _ _ => Iff.rfl, fun _ _ hz => hz,
          by simp [dpOriginStrikeApply, exileApply, hpos],
          fun x _ => by simp [dpOriginStrikeApply, exileApply, hpos]⟩
      · rcases ih hpos hmv (by simp [exileApply, Ne.symm hwu, hnu]) with h0 | ⟨e', hnd', hk', hd', hr1⟩
        · left
          have hatk_en : exileEnabled B (exileApply B s (.exile u)) (.atk w e) :=
            ⟨hwx, by simp [exileApply, Function.update_of_ne hwu, hwpos], hwnu, hwm, hend, hekill, hwdmg⟩
          have hcomm : exileApply B (exileApply B s (.exile u)) (.atk w e) =
              exileApply B (exileApply B s (.atk w e)) (.exile u) := by
            ext z <;> simp [exileApply, Function.update_of_ne hwu, hwpos]
          exact ExileReach.step (.atk w e) hatk_en (hcomm ▸ h0)
        · right
          have hnd_s : e' ∉ s.dead := by
            intro hm; apply hnd'
            simp only [exileApply]; split_ifs
            · exact mem_insert_of_mem hm
            · exact hm
          refine ⟨e', hnd_s, hk', hd', ?_⟩
          -- Commute `.atk w e` past `dpOriginStrikeApply B s u h e'`!
          by_cases hed_after : e ∈ (dpOriginStrikeApply B s u h e').dead
          · -- `e` already died from `u`'s strike (so `e = e'`), skip `w`'s attack using `ExileDom`!
            have hee' : e = e' := by
              simp only [dpOriginStrikeApply] at hed_after
              split_ifs at hed_after
              · rcases mem_insert.1 hed_after with rfl | hm
                · rfl
                · exact absurd hm hend
              · exact absurd hed_after hend
            subst hee'
            -- `hr1` is from `dpOriginStrikeApply B (exileApply B s (.atk w e)) u h e`, where `u` is already exiled and used!
            refine exileReach_of_exileDom B hwf (u := u) hr1 (Or.inr (by simp [dpOriginStrikeApply])) ?_
            refine ⟨hdest, by simp [dpOriginStrikeApply],
              fun z hzu => by simp [dpOriginStrikeApply, exileApply, Function.update_of_ne hzu],
              fun _ _ => Iff.rfl,
              fun z hzu hz => by
                simp only [dpOriginStrikeApply, exileApply, mem_insert] at hz ⊢
                rcases hz with rfl | hz'
                · exact Or.inl rfl
                · exact Or.inr (Or.inr hz'),
              ?_, ?_⟩
            · intro x hx
              have hkill_u : B.hp e ≤ s.acc e + B.dmg u h e := by
                by_contra hlt
                simp [dpOriginStrikeApply, hlt, hend] at hed_after
              simp only [dpOriginStrikeApply, exileApply, hwpos, hkill_u, ite_true] at hx ⊢
              by_cases hxe : x = e
              · subst hxe; exact mem_insert_self _ _
              · apply mem_insert_of_mem
                split_ifs at hx <;> simp_all
            · intro x hx
              have hxe : x ≠ e := by rintro rfl; exact hx hed_after
              simp [dpOriginStrikeApply, exileApply, Function.update_of_ne hxe]
          · -- `e` is still alive after `u`'s strike: execute `.atk w e`!
            have hatk_en : exileEnabled B (dpOriginStrikeApply B s u h e') (.atk w e) :=
              ⟨hwx, by simp [dpOriginStrikeApply, Function.update_of_ne hwu, hwpos],
               by simp [dpOriginStrikeApply, hwu, hwnu], hwm, hed_after, hekill, hwdmg⟩
            have hcomm : exileApply B (dpOriginStrikeApply B s u h e') (.atk w e) =
                dpOriginStrikeApply B (exileApply B s (.atk w e)) u h e' := by
              by_cases hee' : e = e'
              · subst hee'
                have hnotkill_u : ¬ (B.hp e ≤ s.acc e + B.dmg u h e) := by
                  intro hk; apply hed_after; simp [dpOriginStrikeApply, hk]
                have hnotkill_w : ¬ (B.hp e ≤ s.acc e + B.dmg w hwx e) := by
                  intro hk; apply hnd'; simp [exileApply, hwpos, hk]
                ext z
                · simp [exileApply, dpOriginStrikeApply]
                · simp only [exileApply, dpOriginStrikeApply, hwpos, Function.update_of_ne hwu,
                    hnotkill_u, hnotkill_w, ite_false, Function.update_self]
                  have heq : s.acc e + B.dmg u h e + B.dmg w hwx e =
                      s.acc e + B.dmg w hwx e + B.dmg u h e := by ring
                  rw [heq]
                · simp [exileApply, dpOriginStrikeApply]
                · simp [exileApply, dpOriginStrikeApply, insert_comm]
                · simp only [exileApply, dpOriginStrikeApply, hwpos, Function.update_of_ne hwu,
                    Function.update_self, Function.update_idem]
                  have heq : s.acc e + B.dmg u h e + B.dmg w hwx e =
                      s.acc e + B.dmg w hwx e + B.dmg u h e := by ring
                  rw [heq]
              · ext z
                · simp [exileApply, dpOriginStrikeApply]
                · simp only [exileApply, dpOriginStrikeApply, hwpos, Function.update_of_ne hwu,
                    Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
                  split_ifs <;> simp [insert_comm]
                · simp [exileApply, dpOriginStrikeApply]
                · simp [exileApply, dpOriginStrikeApply, insert_comm]
                · simp only [exileApply, dpOriginStrikeApply, hwpos, Function.update_of_ne hwu,
                    Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
                  rw [Function.update_comm hee']
            exact ExileReach.step (.atk w e) hatk_en (hcomm ▸ hr1)

/-- Termination measure for `EagerDPExileReach`: every macro step strictly decreases it. -/
private def exileMeasure (s : ExileSt U E H) : ℕ :=
  (univ.filter fun u => (s.pos u).isSome).card +
  (univ.filter fun u => u ∉ s.moved).card +
  (univ.filter fun u => u ∉ s.used).card

private theorem card_filter_lt_of_imp {α : Type} [Fintype α] [DecidableEq α]
    {P Q : α → Prop} [DecidablePred P] [DecidablePred Q]
    (hsub : ∀ x, P x → Q x) {a : α} (hQa : Q a) (hnPa : ¬ P a) :
    (univ.filter P).card < (univ.filter Q).card := by
  apply card_lt_card
  refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
    simp only [mem_filter, mem_univ, true_and] at hx ⊢; exact hsub x hx,
    fun heq => by
      have ha : a ∈ univ.filter Q := by simp [hQa]
      rw [← heq] at ha; simp [hnPa] at ha⟩

private theorem card_filter_le_of_imp {α : Type} [Fintype α] [DecidableEq α]
    {P Q : α → Prop} [DecidablePred P] [DecidablePred Q]
    (hsub : ∀ x, P x → Q x) :
    (univ.filter P).card ≤ (univ.filter Q).card :=
  card_le_card fun x hx => by simp only [mem_filter, mem_univ, true_and] at hx ⊢; exact hsub x hx

/-- Intermediate single-shot normal form: non-exiled moves, non-exiled killing groups, early exiles,
and atomic combat-exile origin/relay strikes (no partial non-exiled blows). -/
private inductive SingleNReach (B : ExileBoard U E H) : ExileSt U E H → Prop
  | done {s} : exileGoal B s → SingleNReach B s
  | move {s} (u : U) (d : H) :
      B.dest u = some d → exileEnabled B s (.move u d) →
      SingleNReach B (exileApply B s (.move u d)) → SingleNReach B s
  | nonExileGroup {s} (t : E) (G : Finset U) :
      nonExileGroupOKS B s t G →
      SingleNReach B (nonExileGroupApplyS B s t G) → SingleNReach B s
  | earlyExile {s} (u : U) :
      exileEnabled B s (.exile u) →
      SingleNReach B (exileApply B s (.exile u)) → SingleNReach B s
  | originStrikeExile {s} (u : U) (c : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.used → e ∉ s.dead → B.kill e = true → 0 < B.dmg u c e →
      SingleNReach B (dpOriginStrikeApply B s u c e) → SingleNReach B s
  | relayStrikeExile {s} (u : U) (c h : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → h ≠ c → u ∉ s.moved → u ∉ s.used →
      B.reach u h s.dead = true → (∀ w, s.pos w ≠ some h) →
      e ∉ s.dead → B.kill e = true → 0 < B.dmg u h e →
      SingleNReach B (dpRelayStrikeApply B s u h e) → SingleNReach B s

/-- Gated single-shot normal form: identical to `SingleNReach`, except `earlyExile u` is permitted ONLY
when `allDeadS B s ∨ B.orig u ∈ nonExileDests B ∪ reservedRelayHexes B s`! -/
private inductive SingleNReachGated (B : ExileBoard U E H) : ExileSt U E H → Prop
  | done {s} : exileGoal B s → SingleNReachGated B s
  | move {s} (u : U) (d : H) :
      B.dest u = some d → exileEnabled B s (.move u d) →
      SingleNReachGated B (exileApply B s (.move u d)) → SingleNReachGated B s
  | nonExileGroup {s} (t : E) (G : Finset U) :
      nonExileGroupOKS B s t G →
      SingleNReachGated B (nonExileGroupApplyS B s t G) → SingleNReachGated B s
  | earlyExile {s} (u : U) :
      (allDeadS B s ∨ B.orig u ∈ nonExileDests B ∪ reservedRelayHexes B s) →
      exileEnabled B s (.exile u) →
      SingleNReachGated B (exileApply B s (.exile u)) → SingleNReachGated B s
  | originStrikeExile {s} (u : U) (c : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.used → e ∉ s.dead → B.kill e = true → 0 < B.dmg u c e →
      SingleNReachGated B (dpOriginStrikeApply B s u c e) → SingleNReachGated B s
  | relayStrikeExile {s} (u : U) (c h : H) (e : E) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → h ≠ c → u ∉ s.moved → u ∉ s.used →
      B.reach u h s.dead = true → (∀ w, s.pos w ≠ some h) →
      e ∉ s.dead → B.kill e = true → 0 < B.dmg u h e →
      SingleNReachGated B (dpRelayStrikeApply B s u h e) → SingleNReachGated B s

private theorem exileReach_of_singleNReachGated (B : ExileBoard U E H) {s : ExileSt U E H}
    (h : SingleNReachGated B s) : ExileReach B s := by
  have hdp : DPExileReach B s := by
    induction h with
    | done hg => exact .done hg
    | move u d hdest hen _ ih =>
      obtain ⟨⟨c, hp, hne⟩, h1, h2, h3, h4, _⟩ := hen
      exact .closeMove u c d hdest hp hne h1 h2 h3 h4 ih
    | nonExileGroup t G hG _ ih => exact dpExileReach_of_nonExileGroupS B hG ih
    | earlyExile u _ hen _ ih => exact .earlyExile u hen.1 hen.2.1 hen.2.2.1 hen.2.2.2 ih
    | originStrikeExile u c e h1 h2 h3 h4 h5 h6 h7 h8 _ ih =>
      exact .originStrikeExile u c e h1 h2 h3 h4 h5 h6 h7 h8 ih
    | relayStrikeExile u c h e h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 _ ih =>
      exact .relayStrikeExile u c h e h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 ih
  exact exileReach_of_dpExileReach B hdp

private theorem singleNReach_of_betterS (B : ExileBoard U E H) {r r' : ExileSt U E H}
    (hb : ExileBetterS r r') (h : SingleNReach B r') : SingleNReach B r := by
  induction h generalizing r with
  | done hg =>
    refine .done ?_; unfold exileGoal at *; rw [hb.dead, hb.pos]; exact hg
  | move u d hdest hen _ ih =>
    obtain ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, hdw⟩ := hen
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hen_r : exileEnabled B r (.move u d) :=
      ⟨⟨c, hb.pos.symm ▸ hpos, hne⟩, fun hm => hnm ((hb.moved u hsome).1 hm),
        fun hu => hnu (hb.used u hsome hu), hb.dead ▸ hreach, fun w => hb.pos.symm ▸ hempty w, hdw⟩
    refine .move u d hdest hen_r (ih ?_)
    refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
    · intro w hw
      by_cases hwu : w = u
      · subst hwu; simp [exileApply]
      · simp only [exileApply, Function.update_of_ne hwu] at hw ⊢
        simp [hwu, hb.moved w hw]
    · intro w hw hu'
      by_cases hwu : w = u
      · subst hwu; exact hb.used w hsome hu'
      · simp only [exileApply, Function.update_of_ne hwu] at hw
        exact hb.used w hw hu'
  | @nonExileGroup s' t G hG _ ih =>
    have hsd : ∑ u ∈ G, posDmgS B r u t = ∑ u ∈ G, posDmgS B s' u t := by
      simp [posDmgS, hb.pos]
    have hnd_r : t ∉ r.dead := hb.dead ▸ hG.2.1
    have hacc_t : r.acc t = s'.acc t := hb.acc t hnd_r
    have hG_r : nonExileGroupOKS B r t G := by
      obtain ⟨hne, _, hk, hspec, hsum⟩ := hG
      refine ⟨hne, hnd_r, hk, fun u hu => ?_, by rw [hacc_t, hsd]; exact hsum⟩
      obtain ⟨hd, ⟨h, hpos, hdmg⟩, hnu, hmv⟩ := hspec u hu
      have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
      exact ⟨hd, ⟨h, hb.pos.symm ▸ hpos, hdmg⟩, fun hu' => hnu (hb.used u hsome hu'),
        fun d hdu hne' => (hb.moved u hsome).2 (hmv d hdu hne')⟩
    refine .nonExileGroup t G hG_r (ih ?_)
    have hk0 : B.hp t ≤ r.acc t + ∑ u ∈ G, posDmgS B r u t := hG_r.2.2.2.2
    have hk1 : B.hp t ≤ s'.acc t + ∑ u ∈ G, posDmgS B s' u t := hG.2.2.2.2
    refine ⟨by simp [nonExileGroupApplyS, hk0, hk1, hb.dead], hb.pos, hb.moved, ?_, ?_⟩
    · intro w hw hu'
      simp only [nonExileGroupApplyS, mem_union] at hu' ⊢
      rcases hu' with h1 | h2
      · exact Or.inl (hb.used w hw h1)
      · exact Or.inr h2
    · intro x hx
      simp only [nonExileGroupApplyS, hk0, ite_true] at hx ⊢
      have hxt : x ≠ t := by rintro rfl; simp at hx
      have hxr : x ∉ r.dead := fun hm => hx (mem_insert_of_mem hm)
      simp [Function.update_of_ne hxt, hb.acc x hxr]
  | earlyExile u hen _ ih =>
    have hen_r : exileEnabled B r (.exile u) := ⟨hen.1, hen.2.1, hen.2.2.1, hb.pos.symm ▸ hen.2.2.2⟩
    refine .earlyExile u hen_r (ih ?_)
    refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
      simp only [exileApply, Function.update_of_ne hwu] at hw
      exact hb.moved w hw
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
      simp only [exileApply, Function.update_of_ne hwu] at hw
      exact hb.used w hw hu'
  | originStrikeExile u c e hall hnec hdest hpos hnu hnd hk hdmg _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
    have hacc_e : r.acc e = _ := hb.acc e hnd_r
    refine .originStrikeExile u c e hall hnec hdest (hb.pos.symm ▸ hpos)
      (fun hu => hnu (hb.used u hsome hu)) hnd_r hk hdmg (ih ?_)
    refine ⟨by simp [dpOriginStrikeApply, hacc_e, hb.dead],
      by simp [dpOriginStrikeApply, hb.pos], ?_, ?_, ?_⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [dpOriginStrikeApply] at hw
      simp only [dpOriginStrikeApply, Function.update_of_ne hwu] at hw
      exact hb.moved w hw
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [dpOriginStrikeApply] at hw
      simp only [dpOriginStrikeApply, Function.update_of_ne hwu] at hw
      simp only [dpOriginStrikeApply, mem_insert] at hu' ⊢
      rcases hu' with rfl | hu''
      · exact absurd rfl hwu
      · exact Or.inr (hb.used w hw hu'')
    · intro x hx
      simp only [dpOriginStrikeApply, hacc_e] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, hb.acc x hx']
  | relayStrikeExile u c h e hall hnec hdest hpos hne hnm hnu hreach hempty hnd hk hdmg _ ih =>
    have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
    have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
    have hacc_e : r.acc e = _ := hb.acc e hnd_r
    refine .relayStrikeExile u c h e hall hnec hdest (hb.pos.symm ▸ hpos) hne
      (fun hm => hnm ((hb.moved u hsome).1 hm)) (fun hu => hnu (hb.used u hsome hu))
      (hb.dead ▸ hreach) (fun w => hb.pos.symm ▸ hempty w) hnd_r hk hdmg (ih ?_)
    refine ⟨by simp [dpRelayStrikeApply, hacc_e, hb.dead],
      by simp [dpRelayStrikeApply, hb.pos], ?_, ?_, ?_⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [dpRelayStrikeApply] at hw
      simp only [dpRelayStrikeApply, Function.update_of_ne hwu] at hw
      simp [dpRelayStrikeApply, hwu, hb.moved w hw]
    · intro w hw hu'
      have hwu : w ≠ u := by rintro rfl; simp [dpRelayStrikeApply] at hw
      simp only [dpRelayStrikeApply, Function.update_of_ne hwu] at hw
      simp only [dpRelayStrikeApply, mem_insert] at hu' ⊢
      rcases hu' with rfl | hu''
      · exact absurd rfl hwu
      · exact Or.inr (hb.used w hw hu'')
    · intro x hx
      simp only [dpRelayStrikeApply, hacc_e] at hx ⊢
      by_cases hxe : x = e
      · subst hxe; simp
      · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hxe, hb.acc x hx']

/-- Commuting a non-exiled partial blow `.atk u e` into `SingleNReach`. -/
private theorem singleNReach_of_nonExilePartial (B : ExileBoard U E H)
    {u : U} {h : H} {e : E} {s : ExileSt U E H}
    (hdest_u : (B.dest u).isSome) (ha : exileEnabled B s (.atk u e))
    (hpos_u : s.pos u = some h) (hsurv : ¬ (B.hp e ≤ s.acc e + B.dmg u h e))
    (hr : SingleNReach B (exileApply B s (.atk u e))) : SingleNReach B s := by
  generalize hs1 : exileApply B s (.atk u e) = s1 at hr
  induction hr generalizing s with
  | @done s1 hg =>
    subst hs1; refine .done ?_; unfold exileGoal at *
    simpa [exileApply, hpos_u, hsurv] using hg
  | @move s1 v d hdv hmv _ ih =>
    subst hs1
    have hvu : v ≠ u := by rintro rfl; exact hmv.2.2.1 (by simp [exileApply])
    have hmv_s : exileEnabled B s (.move v d) := by
      obtain ⟨⟨c, hp, hne⟩, h1, h2, h3, h4, h5⟩ := hmv
      exact ⟨⟨c, hp, hne⟩, h1, fun hu' => h2 (by simp [exileApply, hu']),
        by simpa [exileApply, hpos_u, hsurv] using h3, h4, h5⟩
    have ha1 : exileEnabled B (exileApply B s (.move v d)) (.atk u e) := by
      obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      exact ⟨hx, by simp [exileApply, Function.update_of_ne (Ne.symm hvu), hpu], hnu,
        fun d' hd' hne' => by simp [exileApply, hm d' hd' hne'], hnd, hk, hd⟩
    have hcomm : exileApply B (exileApply B s (.move v d)) (.atk u e) =
        exileApply B (exileApply B s (.atk u e)) (.move v d) := by
      refine ExileSt.ext rfl ?_ rfl rfl ?_
      · simp [exileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]
      · simp [exileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]
    exact .move v d hdv hmv_s (ih ha1 (by simp [exileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]) hsurv hcomm)
  | @earlyExile s1 w hex _ ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hex.2.2.1] at hdest_u
    have ha1 : exileEnabled B (exileApply B s (.exile w)) (.atk u e) := by
      obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      exact ⟨hx, by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpu], hnu, hm, hnd, hk, hd⟩
    have hcomm : exileApply B (exileApply B s (.exile w)) (.atk u e) =
        exileApply B (exileApply B s (.atk u e)) (.exile w) := by
      refine ExileSt.ext rfl ?_ rfl rfl ?_
      · simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
      · simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
    exact .earlyExile w hex (ih ha1 (by simp [exileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]) hsurv hcomm)
  | @originStrikeExile s1 w c e' hall hnec hdw hpw hwnu he'nd he'k hwdmg hr1 ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hdw] at hdest_u
    have hdead_eq : (exileApply B s (.atk u e)).dead = s.dead := by simp [exileApply, hpos_u, hsurv]
    have hwnu_s : w ∉ s.used := fun hm => hwnu (by simp [exileApply, hm])
    refine .originStrikeExile w c e' hall hnec hdw hpw hwnu_s (hdead_eq ▸ he'nd) he'k hwdmg ?_
    by_cases hee' : e' = e
    · subst hee'
      by_cases hk_w : B.hp e' ≤ s.acc e' + B.dmg w c e'
      · refine singleNReach_of_betterS B ?_ hr1
        have hk2 : B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w c e' := by omega
        refine ⟨by simp [dpOriginStrikeApply, exileApply, hpos_u, hsurv, hk_w, hk2], rfl,
          fun _ _ => Iff.rfl, ?_, ?_⟩
        · intro z _ hz; simp only [dpOriginStrikeApply, exileApply, mem_insert] at hz ⊢; tauto
        · intro x hx
          have hxe : x ≠ e' := by rintro rfl; simp [dpOriginStrikeApply, hk_w] at hx
          simp [dpOriginStrikeApply, exileApply, Function.update_of_ne hxe]
      · by_cases hk_both : B.hp e' ≤ s.acc e' + B.dmg w c e' + B.dmg u h e'
        · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
          rw [hpos_u, Option.some.injEq] at hpu; subst hpu
          let s' := dpOriginStrikeApply B s w c e'
          have hpos_u' : s'.pos u = some h := by simp [s', dpOriginStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
          have hpd' : posDmgS B s' u e' = B.dmg u h e' := by simp [posDmgS, hpos_u']
          have hG_u : nonExileGroupOKS B s' e' {u} := by
            refine ⟨⟨u, mem_singleton_self u⟩, by simp [s', dpOriginStrikeApply, hk_w, hnd], hk,
              fun z hz => ?_, by rw [sum_singleton, hpd']; simp [s', dpOriginStrikeApply, hk_both]⟩
            rw [mem_singleton.1 hz]
            exact ⟨hdest_u, ⟨h, hpos_u', hd⟩, by simp [s', dpOriginStrikeApply, Ne.symm hwu, hnu], hm⟩
          refine .nonExileGroup e' {u} hG_u ?_
          convert hr1 using 1
          have hk2 : B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w c e' := by omega
          refine ExileSt.ext rfl ?_ rfl ?_ ?_
          · simp [nonExileGroupApplyS, dpOriginStrikeApply, exileApply, posDmgS,
              Function.update_of_ne (Ne.symm hwu), hpos_u, hsurv, hk_w, hk_both, hk2]
          · ext z; simp [nonExileGroupApplyS, dpOriginStrikeApply, exileApply]
          · funext x
            simp only [nonExileGroupApplyS, sum_singleton, dpOriginStrikeApply, exileApply, posDmgS,
              Function.update_of_ne (Ne.symm hwu), hpos_u]
            by_cases hxe : x = e'
            · subst hxe; simp only [Function.update_self]; ring
            · simp [Function.update_of_ne hxe]
        · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
          rw [hpos_u, Option.some.injEq] at hpu; subst hpu
          let s' := dpOriginStrikeApply B s w c e'
          have hpos_u' : s'.pos u = some h := by simp [s', dpOriginStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
          have ha' : exileEnabled B s' (.atk u e') :=
            ⟨h, hpos_u', by simp [s', dpOriginStrikeApply, Ne.symm hwu, hnu], hm,
              by simp [s', dpOriginStrikeApply, hk_w, hnd], hk, hd⟩
          have hsurv' : ¬ (B.hp e' ≤ s'.acc e' + B.dmg u h e') := by
            simpa [s', dpOriginStrikeApply] using hk_both
          have hcomm : exileApply B s' (.atk u e') = dpOriginStrikeApply B (exileApply B s (.atk u e')) w c e' := by
            have hk2 : ¬ (B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w c e') := by omega
            refine ExileSt.ext rfl ?_ rfl ?_ ?_
            · simp only [exileApply, hpos_u', hpos_u]
              simp [s', dpOriginStrikeApply, hsurv, hk_w, hk_both, hk2]
            · ext z; simp [exileApply, s', dpOriginStrikeApply]; tauto
            · funext x
              simp only [exileApply, hpos_u', hpos_u]
              simp only [s', dpOriginStrikeApply]
              by_cases hxe : x = e'
              · subst hxe; simp only [Function.update_self]; ring
              · simp [Function.update_of_ne hxe]
          exact ih ha' hpos_u' hsurv' hcomm
    · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      let s' := dpOriginStrikeApply B s w c e'
      have hpos_u' : s'.pos u = some h := by simp [s', dpOriginStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
      have ha' : exileEnabled B s' (.atk u e) :=
        ⟨h, hpos_u', by simp [s', dpOriginStrikeApply, Ne.symm hwu, hnu], hm,
          by simp only [s', dpOriginStrikeApply]; split_ifs <;> simp [Ne.symm hee', hnd], hk, hd⟩
      have hsurv' : ¬ (B.hp e ≤ s'.acc e + B.dmg u h e) := by
        simpa [s', dpOriginStrikeApply, Function.update_of_ne (Ne.symm hee')] using hsurv
      have hcomm : exileApply B s' (.atk u e) = dpOriginStrikeApply B (exileApply B s (.atk u e)) w c e' := by
        refine ExileSt.ext rfl ?_ rfl ?_ ?_
        · simp only [exileApply, hpos_u', hpos_u]
          simp only [s', dpOriginStrikeApply, hsurv, ite_false,
            Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
        · ext z; simp [exileApply, s', dpOriginStrikeApply]; tauto
        · simp only [exileApply, hpos_u', hpos_u]
          simp only [s', dpOriginStrikeApply,
            Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
          exact (Function.update_comm (Ne.symm hee') _ _ _).symm
      exact ih ha' hpos_u' hsurv' hcomm
  | @relayStrikeExile s1 w c x e' hall hnec hdw hpw hne hwnm hwnu hreach hempty he'nd he'k hwdmg hr1 ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hdw] at hdest_u
    have hdead_eq : (exileApply B s (.atk u e)).dead = s.dead := by simp [exileApply, hpos_u, hsurv]
    have hwnu_s : w ∉ s.used := fun hm => hwnu (by simp [exileApply, hm])
    refine .relayStrikeExile w c x e' hall hnec hdw hpw hne hwnm hwnu_s
      (hdead_eq ▸ hreach) hempty (hdead_eq ▸ he'nd) he'k hwdmg ?_
    by_cases hee' : e' = e
    · subst hee'
      by_cases hk_w : B.hp e' ≤ s.acc e' + B.dmg w x e'
      · refine singleNReach_of_betterS B ?_ hr1
        have hk2 : B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w x e' := by omega
        refine ⟨by simp [dpRelayStrikeApply, exileApply, hpos_u, hsurv, hk_w, hk2], rfl,
          fun _ _ => Iff.rfl, ?_, ?_⟩
        · intro z _ hz; simp only [dpRelayStrikeApply, exileApply, mem_insert] at hz ⊢; tauto
        · intro y hy
          have hye : y ≠ e' := by rintro rfl; simp [dpRelayStrikeApply, hk_w] at hy
          simp [dpRelayStrikeApply, exileApply, Function.update_of_ne hye]
      · by_cases hk_both : B.hp e' ≤ s.acc e' + B.dmg w x e' + B.dmg u h e'
        · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
          rw [hpos_u, Option.some.injEq] at hpu; subst hpu
          let s' := dpRelayStrikeApply B s w x e'
          have hpos_u' : s'.pos u = some h := by simp [s', dpRelayStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
          have hpd' : posDmgS B s' u e' = B.dmg u h e' := by simp [posDmgS, hpos_u']
          have hG_u : nonExileGroupOKS B s' e' {u} := by
            refine ⟨⟨u, mem_singleton_self u⟩, by simp [s', dpRelayStrikeApply, hk_w, hnd], hk,
              fun z hz => ?_, by rw [sum_singleton, hpd']; simp [s', dpRelayStrikeApply, hk_both]⟩
            rw [mem_singleton.1 hz]
            exact ⟨hdest_u, ⟨h, hpos_u', hd⟩, by simp [s', dpRelayStrikeApply, Ne.symm hwu, hnu],
              fun d hd' hne' => by simp [s', dpRelayStrikeApply, hm d hd' hne']⟩
          refine .nonExileGroup e' {u} hG_u ?_
          convert hr1 using 1
          have hk2 : B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w x e' := by omega
          refine ExileSt.ext rfl ?_ rfl ?_ ?_
          · simp [nonExileGroupApplyS, dpRelayStrikeApply, exileApply, posDmgS,
              Function.update_of_ne (Ne.symm hwu), hpos_u, hsurv, hk_w, hk_both, hk2]
          · ext z; simp [nonExileGroupApplyS, dpRelayStrikeApply, exileApply]
          · funext y
            simp only [nonExileGroupApplyS, sum_singleton, dpRelayStrikeApply, exileApply, posDmgS,
              Function.update_of_ne (Ne.symm hwu), hpos_u]
            by_cases hye : y = e'
            · subst hye; simp only [Function.update_self]; ring
            · simp [Function.update_of_ne hye]
        · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
          rw [hpos_u, Option.some.injEq] at hpu; subst hpu
          let s' := dpRelayStrikeApply B s w x e'
          have hpos_u' : s'.pos u = some h := by simp [s', dpRelayStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
          have ha' : exileEnabled B s' (.atk u e') :=
            ⟨h, hpos_u', by simp [s', dpRelayStrikeApply, Ne.symm hwu, hnu],
              fun d hd' hne' => by simp [s', dpRelayStrikeApply, hm d hd' hne'],
              by simp [s', dpRelayStrikeApply, hk_w, hnd], hk, hd⟩
          have hsurv' : ¬ (B.hp e' ≤ s'.acc e' + B.dmg u h e') := by
            simpa [s', dpRelayStrikeApply] using hk_both
          have hcomm : exileApply B s' (.atk u e') = dpRelayStrikeApply B (exileApply B s (.atk u e')) w x e' := by
            have hk2 : ¬ (B.hp e' ≤ s.acc e' + B.dmg u h e' + B.dmg w x e') := by omega
            refine ExileSt.ext rfl ?_ rfl ?_ ?_
            · simp only [exileApply, hpos_u', hpos_u]
              simp [s', dpRelayStrikeApply, hsurv, hk_w, hk_both, hk2]
            · ext z; simp [exileApply, s', dpRelayStrikeApply]; tauto
            · funext y
              simp only [exileApply, hpos_u', hpos_u]
              simp only [s', dpRelayStrikeApply]
              by_cases hye : y = e'
              · subst hye; simp only [Function.update_self]; ring
              · simp [Function.update_of_ne hye]
          exact ih ha' hpos_u' hsurv' hcomm
    · obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      let s' := dpRelayStrikeApply B s w x e'
      have hpos_u' : s'.pos u = some h := by simp [s', dpRelayStrikeApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
      have ha' : exileEnabled B s' (.atk u e) :=
        ⟨h, hpos_u', by simp [s', dpRelayStrikeApply, Ne.symm hwu, hnu],
          fun d hd' hne' => by simp [s', dpRelayStrikeApply, hm d hd' hne'],
          by simp only [s', dpRelayStrikeApply]; split_ifs <;> simp [Ne.symm hee', hnd], hk, hd⟩
      have hsurv' : ¬ (B.hp e ≤ s'.acc e + B.dmg u h e) := by
        simpa [s', dpRelayStrikeApply, Function.update_of_ne (Ne.symm hee')] using hsurv
      have hcomm : exileApply B s' (.atk u e) = dpRelayStrikeApply B (exileApply B s (.atk u e)) w x e' := by
        refine ExileSt.ext rfl ?_ rfl ?_ ?_
        · simp only [exileApply, hpos_u', hpos_u]
          simp only [s', dpRelayStrikeApply, hsurv, ite_false,
            Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
        · ext z; simp [exileApply, s', dpRelayStrikeApply]; tauto
        · simp only [exileApply, hpos_u', hpos_u]
          simp only [s', dpRelayStrikeApply,
            Function.update_of_ne hee', Function.update_of_ne (Ne.symm hee')]
          exact (Function.update_comm (Ne.symm hee') _ _ _).symm
      exact ih ha' hpos_u' hsurv' hcomm
  | @nonExileGroup s1 t G hG hr1 ih =>
    subst hs1
    have hdead_eq : (exileApply B s (.atk u e)).dead = s.dead := by simp [exileApply, hpos_u, hsurv]
    have hsd : ∑ x ∈ G, posDmgS B (exileApply B s (.atk u e)) x t = ∑ x ∈ G, posDmgS B s x t := rfl
    have hu_notG : u ∉ G := fun huG => (hG.2.2.2.1 u huG).2.2.1 (by simp [exileApply])
    by_cases hte : t = e
    · subst hte
      obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      have hpd : posDmgS B s u t = B.dmg u h t := by simp [posDmgS, hpos_u]
      have hsum1 := hG.2.2.2.2
      rw [hsd] at hsum1
      simp only [exileApply, hpos_u, Function.update_self] at hsum1
      have hG' : nonExileGroupOKS B s t (insert u G) := by
        refine ⟨insert_nonempty u G, hnd, hk, fun x hx' => ?_, ?_⟩
        · rcases mem_insert.1 hx' with rfl | hxG
          · exact ⟨hdest_u, ⟨h, hpos_u, hd⟩, hnu, hm⟩
          · obtain ⟨h1, h2, h3, h4⟩ := hG.2.2.2.1 x hxG
            exact ⟨h1, h2, fun hm' => h3 (by simp [exileApply, hm']), h4⟩
        · rw [sum_insert hu_notG, hpd]; omega
      refine .nonExileGroup t (insert u G) hG' ?_
      convert hr1 using 1
      refine ExileSt.ext rfl ?_ rfl ?_ ?_
      · simp only [nonExileGroupApplyS]
        rw [hsd, sum_insert hu_notG, hpd]
        simp only [exileApply, hpos_u, hsurv, ite_false, Function.update_self]
        have heq : s.acc t + (B.dmg u h t + ∑ x ∈ G, posDmgS B s x t) =
            s.acc t + B.dmg u h t + ∑ x ∈ G, posDmgS B s x t := by ring
        rw [heq]
      · ext x; simp [nonExileGroupApplyS, exileApply]
      · simp only [nonExileGroupApplyS]
        rw [hsd, sum_insert hu_notG, hpd]
        simp only [exileApply, hpos_u, Function.update_self, Function.update_idem]
        have heq : s.acc t + (B.dmg u h t + ∑ x ∈ G, posDmgS B s x t) =
            s.acc t + B.dmg u h t + ∑ x ∈ G, posDmgS B s x t := by ring
        rw [heq]
    · have hacc_t : (exileApply B s (.atk u e)).acc t = s.acc t := by
        simp [exileApply, Function.update_of_ne hte]
      have hG_s : nonExileGroupOKS B s t G := by
        obtain ⟨hne, hnd1, hk1, hspec1, hsum1⟩ := hG
        refine ⟨hne, hdead_eq ▸ hnd1, hk1, fun x hx' => ?_, by rw [hacc_t, hsd] at hsum1; exact hsum1⟩
        obtain ⟨h1, h2, h3, h4⟩ := hspec1 x hx'
        exact ⟨h1, h2, fun hm' => h3 (by simp [exileApply, hm']), h4⟩
      refine .nonExileGroup t G hG_s ?_
      let s' := nonExileGroupApplyS B s t G
      obtain ⟨hx, hpu, hnu, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      have ha' : exileEnabled B s' (.atk u e) :=
        ⟨h, hpos_u, by simp [s', nonExileGroupApplyS, hnu, hu_notG], hm,
          by simp [s', nonExileGroupApplyS, hG_s.2.2.2.2, Ne.symm hte, hnd], hk, hd⟩
      have hsurv' : ¬ (B.hp e ≤ s'.acc e + B.dmg u h e) := by
        simpa [s', nonExileGroupApplyS, Function.update_of_ne (Ne.symm hte)] using hsurv
      have hcomm : exileApply B s' (.atk u e) = nonExileGroupApplyS B (exileApply B s (.atk u e)) t G := by
        refine ExileSt.ext rfl ?_ rfl ?_ ?_
        · simp only [nonExileGroupApplyS]
          rw [hsd, hacc_t]
          simp only [exileApply, s', nonExileGroupApplyS, hpos_u, hsurv, ite_false,
            hG_s.2.2.2.2, ite_true, Function.update_of_ne (Ne.symm hte)]
        · ext x; simp [exileApply, s', nonExileGroupApplyS]
        · simp only [nonExileGroupApplyS]
          rw [hsd, hacc_t]
          simp only [exileApply, s', nonExileGroupApplyS, hpos_u, Function.update_of_ne (Ne.symm hte)]
          exact (Function.update_comm (Ne.symm hte) _ _ _).symm
      exact ih ha' hpos_u hsurv' hcomm

/-- Every legal `ExileReach` collapses into `SingleNReach` (by strong induction on `exileMeasure s`). -/
private theorem singleNReach_of_exileReach (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {s : ExileSt U E H} (hr : ExileReach B s) : SingleNReach B s := by
  induction hm : exileMeasure s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    cases hr with
    | done hg => exact .done hg
    | step a ha hr_next =>
      cases a with
      | move u h =>
        cases hdu : B.dest u with
        | some d =>
          have hhd : h = d := ha.2.2.2.2.2 d hdu
          subst h
          have hlt : exileMeasure (exileApply B s (.move u d)) < n := by
            rw [← hm]; unfold exileMeasure
            obtain ⟨⟨c, hpos, _⟩, hnm, _, _, _, _⟩ := ha
            have h1 : (univ.filter fun w => ((exileApply B s (.move u d)).pos w).isSome).card ≤
                (univ.filter fun w => (s.pos w).isSome).card :=
              card_filter_le_of_imp fun w hw => by
                by_cases hwu : w = u
                · subst hwu; simp [hpos]
                · simpa [exileApply, Function.update_of_ne hwu] using hw
            have h2 : (univ.filter fun w => w ∉ (exileApply B s (.move u d)).moved).card <
                (univ.filter fun w => w ∉ s.moved).card :=
              card_filter_lt_of_imp (a := u) (fun w hw hm' => hw (by simp [exileApply, hm'])) hnm
                (by simp [exileApply])
            have h3 : (univ.filter fun w => w ∉ (exileApply B s (.move u d)).used).card =
                (univ.filter fun w => w ∉ s.used).card := rfl
            omega
          exact .move u d hdu ha (ih _ hlt hr_next rfl)
        | none =>
          obtain ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, _⟩ := ha
          have hleg := hwf.legalExile u hdu
          have hcol := collapse_immobile_exile B hwf (u := u) (h := h) hr_next hdu
            (by simp [exileApply]) (by simp [exileApply]) hnu
          rcases hcol with hex0 | ⟨e, hnd, hk, hdmg, hrel⟩
          · have hex_en : exileEnabled B s (.exile u) := ⟨hleg.1, hleg.2, hdu, by simp [hpos]⟩
            have hr_ex : ExileReach B (exileApply B s (.exile u)) := by
              refine exileReach_of_exileDom B hwf (u := u) hex0 (Or.inl (by simp [exileApply])) ?_
              refine ⟨hdu, by simp [exileApply],
                fun z hzu => by simp [exileApply, Function.update_of_ne hzu],
                fun z hzu => by simp [exileApply, hzu],
                fun _ _ hz => hz, Subset.rfl, fun _ _ => le_rfl⟩
            have hlt : exileMeasure (exileApply B s (.exile u)) < n := by
              rw [← hm]; unfold exileMeasure
              have h1 : (univ.filter fun w => ((exileApply B s (.exile u)).pos w).isSome).card <
                  (univ.filter fun w => (s.pos w).isSome).card :=
                card_filter_lt_of_imp (a := u) (fun w hw => by
                  by_cases hwu : w = u
                  · subst hwu; simp [exileApply] at hw
                  · simpa [exileApply, Function.update_of_ne hwu] using hw)
                  (by simp [hpos]) (by simp [exileApply])
              have h2 : (univ.filter fun w => w ∉ (exileApply B s (.exile u)).moved).card =
                  (univ.filter fun w => w ∉ s.moved).card := rfl
              have h3 : (univ.filter fun w => w ∉ (exileApply B s (.exile u)).used).card =
                  (univ.filter fun w => w ∉ s.used).card := rfl
              omega
            exact .earlyExile u hex_en (ih _ hlt hr_ex rfl)
          · have hrel_eq : dpOriginStrikeApply B (exileApply B s (.move u h)) u h e =
                dpRelayStrikeApply B s u h e := by
              ext z <;> simp [dpOriginStrikeApply, dpRelayStrikeApply, exileApply, Function.update_idem]
              rfl
            rw [hrel_eq] at hrel
            have hlt : exileMeasure (dpRelayStrikeApply B s u h e) < n := by
              rw [← hm]; unfold exileMeasure
              have h1 : (univ.filter fun w => ((dpRelayStrikeApply B s u h e).pos w).isSome).card <
                  (univ.filter fun w => (s.pos w).isSome).card :=
                card_filter_lt_of_imp (a := u) (fun w hw => by
                  by_cases hwu : w = u
                  · subst hwu; simp [dpRelayStrikeApply] at hw
                  · simpa [dpRelayStrikeApply, Function.update_of_ne hwu] using hw)
                  (by simp [hpos]) (by simp [dpRelayStrikeApply])
              have h2 : (univ.filter fun w => w ∉ (dpRelayStrikeApply B s u h e).moved).card ≤
                  (univ.filter fun w => w ∉ s.moved).card :=
                card_filter_le_of_imp fun w hw hm' => hw (by simp [dpRelayStrikeApply, hm'])
              have h3 : (univ.filter fun w => w ∉ (dpRelayStrikeApply B s u h e).used).card ≤
                  (univ.filter fun w => w ∉ s.used).card :=
                card_filter_le_of_imp fun w hw hu' => hw (by simp [dpRelayStrikeApply, hu'])
              omega
            exact .relayStrikeExile u c h e hleg.1 hleg.2 hdu hpos hne hnm hnu hreach hempty hnd hk hdmg
              (ih _ hlt hrel rfl)
      | atk u e =>
        have ha' := ha
        obtain ⟨c, hpos, hnu, hwm, hnd, hk, hdmg⟩ := ha'
        cases hdu : B.dest u with
        | some d =>
          have hlt : exileMeasure (exileApply B s (.atk u e)) < n := by
            rw [← hm]; unfold exileMeasure
            have h1 : (univ.filter fun w => ((exileApply B s (.atk u e)).pos w).isSome).card =
                (univ.filter fun w => (s.pos w).isSome).card := rfl
            have h2 : (univ.filter fun w => w ∉ (exileApply B s (.atk u e)).moved).card =
                (univ.filter fun w => w ∉ s.moved).card := rfl
            have h3 : (univ.filter fun w => w ∉ (exileApply B s (.atk u e)).used).card <
                (univ.filter fun w => w ∉ s.used).card :=
              card_filter_lt_of_imp (a := u) (fun w hw hu' => hw (by simp [exileApply, hu'])) hnu
                (by simp [exileApply])
            omega
          have hr_n1 := ih _ hlt hr_next rfl
          by_cases hkill_now : B.hp e ≤ s.acc e + B.dmg u c e
          · have hG : nonExileGroupOKS B s e {u} := by
              refine ⟨⟨u, mem_singleton_self u⟩, hnd, hk, fun z hz => ?_,
                by simp [posDmgS, hpos, hkill_now]⟩
              rw [mem_singleton.1 hz]; exact ⟨by simp [hdu], ⟨c, hpos, hdmg⟩, hnu, hwm⟩
            have heq : nonExileGroupApplyS B s e {u} = exileApply B s (.atk u e) := by
              refine ExileSt.ext rfl ?_ rfl ?_ ?_
              · simp [nonExileGroupApplyS, exileApply, hpos, posDmgS]
              · ext z; simp [nonExileGroupApplyS, exileApply]
              · simp [nonExileGroupApplyS, exileApply, hpos, posDmgS]
            exact .nonExileGroup e {u} hG (heq.symm ▸ hr_n1)
          · exact singleNReach_of_nonExilePartial B (by simp [hdu]) ha hpos hkill_now hr_n1
        | none =>
          have hleg := hwf.legalExile u hdu
          have hr_orig : ExileReach B (dpOriginStrikeApply B s u c e) := by
            refine exileReach_of_exileDom B hwf (u := u) hr_next (Or.inr (by simp [exileApply])) ?_
            refine ⟨hdu, by simp [dpOriginStrikeApply],
              fun z hzu => by simp [dpOriginStrikeApply, exileApply, Function.update_of_ne hzu],
              fun _ _ => Iff.rfl, fun _ _ hz => hz,
              by simp [dpOriginStrikeApply, exileApply, hpos],
              fun x _ => by simp [dpOriginStrikeApply, exileApply, hpos]⟩
          have hlt : exileMeasure (dpOriginStrikeApply B s u c e) < n := by
            rw [← hm]; unfold exileMeasure
            have h1 : (univ.filter fun w => ((dpOriginStrikeApply B s u c e).pos w).isSome).card <
                (univ.filter fun w => (s.pos w).isSome).card :=
              card_filter_lt_of_imp (a := u) (fun w hw => by
                by_cases hwu : w = u
                · subst hwu; simp [dpOriginStrikeApply] at hw
                · simpa [dpOriginStrikeApply, Function.update_of_ne hwu] using hw)
                (by simp [hpos]) (by simp [dpOriginStrikeApply])
            have h2 : (univ.filter fun w => w ∉ (dpOriginStrikeApply B s u c e).moved).card =
                (univ.filter fun w => w ∉ s.moved).card := rfl
            have h3 : (univ.filter fun w => w ∉ (dpOriginStrikeApply B s u c e).used).card ≤
                (univ.filter fun w => w ∉ s.used).card :=
              card_filter_le_of_imp fun w hw hu' => hw (by simp [dpOriginStrikeApply, hu'])
            omega
          exact .originStrikeExile u c e hleg.1 hleg.2 hdu hpos hnu hnd hk hdmg (ih _ hlt hr_orig rfl)
      | exile u =>
        have hlt : exileMeasure (exileApply B s (.exile u)) < n := by
          rw [← hm]; unfold exileMeasure
          have h1 : (univ.filter fun w => ((exileApply B s (.exile u)).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [exileApply] at hw
              · simpa [exileApply, Function.update_of_ne hwu] using hw)
              ha.2.2.2 (by simp [exileApply])
          have h2 : (univ.filter fun w => w ∉ (exileApply B s (.exile u)).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (univ.filter fun w => w ∉ (exileApply B s (.exile u)).used).card =
              (univ.filter fun w => w ∉ s.used).card := rfl
          omega
        exact .earlyExile u ha (ih _ hlt hr_next rfl)

/-- Deferral relation: `s` and `s₁` agree everywhere except on a set `U_ex` of combat exiles that are
already exiled in `s₁` (`s₁.pos u = none`) while still standing at `B.orig u ∉ nonExileDests B ∪ R_ex(s)`
in `s`. -/
private structure DeferExilesRel (B : ExileBoard U E H) (U_ex : Finset U)
    (s s₁ : ExileSt U E H) : Prop where
  dead : s₁.dead = s.dead
  moved : s₁.moved = s.moved
  used : s₁.used = s.used
  acc : s₁.acc = s.acc
  in_ex : ∀ u ∈ U_ex,
    B.dest u = none ∧ s.pos u = some (B.orig u) ∧ s₁.pos u = none ∧
    B.orig u ∉ nonExileDests B ∪ reservedRelayHexes B s
  out_ex : ∀ u ∉ U_ex, s₁.pos u = s.pos u

/-- Once `allDeadS B s` holds, all deferred combat exiles in `U_ex` exile legally under the `allDeadS` branch! -/
private theorem singleNReachGated_finish_deferred (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    (U_ex : Finset U) {s s₁ : ExileSt U E H}
    (hrel : DeferExilesRel B U_ex s s₁) (hall : allDeadS B s) (hg : exileGoal B s₁) :
    SingleNReachGated B s := by
  induction U_ex using Finset.induction_on generalizing s with
  | empty =>
    have heq : s = s₁ := by
      refine ExileSt.ext (funext fun u => (hrel.out_ex u (by simp)).symm)
        hrel.dead.symm hrel.moved.symm hrel.used.symm hrel.acc.symm
    exact .done (heq ▸ hg)
  | @insert a U' ha ih =>
    obtain ⟨hdest, hpos_a, hnone_a, _⟩ := hrel.in_ex a (mem_insert_self a U')
    have hleg := hwf.legalExile a hdest
    have hex_en : exileEnabled B s (.exile a) := ⟨hleg.1, hleg.2, hdest, by simp [hpos_a]⟩
    refine .earlyExile a (Or.inl hall) hex_en (ih ?_ hall)
    refine ⟨hrel.dead, hrel.moved, hrel.used, hrel.acc, fun u hu => ?_, fun u hu => ?_⟩
    · have hua : u ≠ a := fun h => ha (h ▸ hu)
      obtain ⟨hd, hp, hn, hnot⟩ := hrel.in_ex u (mem_insert_of_mem hu)
      refine ⟨hd, by simp [exileApply, Function.update_of_ne hua, hp], hn, fun hm => hnot ?_⟩
      rcases mem_union.1 hm with h1 | h2
      · exact mem_union_left _ h1
      · exact mem_union_right _ (reservedRelayHexes_step_subset B hex_en h2)
    · by_cases hua : u = a
      · subst hua; simp [exileApply, hnone_a]
      · simp only [exileApply, Function.update_of_ne hua]
        exact hrel.out_ex u (by simp [hua, hu])

/-- Deferring all unneeded `earlyExile` steps (`orig u ∉ nonExileDests B ∪ R_ex(s)`) until `allDeadS B s`! -/
private theorem singleNReachGated_of_defer (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    {s₁ : ExileSt U E H} (hr : SingleNReach B s₁) :
    ∀ (U_ex : Finset U) (s : ExileSt U E H),
      ValidExileSt B s →
      (∀ u, B.dest u = none → (s.pos u).isSome → u ∉ s.moved ∧ u ∉ s.used) →
      DeferExilesRel B U_ex s s₁ →
      SingleNReachGated B s := by
  induction hr with
  | @done s₁ hg =>
    intro U_ex s _ _ hrel
    rcases hg with ⟨e, he, hnec⟩ | ⟨hpos, hkill⟩
    · exact .done (Or.inl ⟨e, hrel.dead ▸ he, hnec⟩)
    · exact singleNReachGated_finish_deferred B hwf U_ex hrel
        (fun e he => hrel.dead ▸ hkill e he) (Or.inr ⟨hpos, hkill⟩)
  | @move s₁ v d hdv hen _ ih =>
    intro U_ex s hval hclean hrel
    obtain ⟨⟨c, hp, hne⟩, hnm, hnu, hreach, hempty, hdw⟩ := hen
    have hv_notU : v ∉ U_ex := fun hm => by
      have := (hrel.in_ex v hm).1; simp [hdv] at this
    have hd_empty_s : ∀ w, s.pos w ≠ some d := by
      intro w hw
      by_cases hwU : w ∈ U_ex
      · obtain ⟨_, hpw, _, hnot⟩ := hrel.in_ex w hwU
        rw [hpw, Option.some.injEq] at hw
        exact hnot (mem_union_left _ (by simp [nonExileDests]; exact ⟨v, hw ▸ hdv⟩))
      · exact hempty w ((hrel.out_ex w hwU).trans hw)
    have hen_s : exileEnabled B s (.move v d) :=
      ⟨⟨c, (hrel.out_ex v hv_notU) ▸ hp, hne⟩, hrel.moved ▸ hnm, hrel.used ▸ hnu,
        hrel.dead ▸ hreach, hd_empty_s, hdw⟩
    refine .move v d hdv hen_s (ih U_ex (exileApply B s (.move v d))
      (validExileSt_step B hval hen_s) ?_ ?_)
    · intro u hdu hsome
      have huv : u ≠ v := by rintro rfl; simp [hdv] at hdu
      simp only [exileApply, Function.update_of_ne huv] at hsome
      obtain ⟨h1, h2⟩ := hclean u hdu hsome
      exact ⟨by simp [exileApply, huv, h1], h2⟩
    · refine ⟨hrel.dead, by simp [exileApply, hrel.moved], hrel.used, hrel.acc, fun u hu => ?_, fun u hu => ?_⟩
      · have huv : u ≠ v := fun h => hv_notU (h ▸ hu)
        obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu
        refine ⟨hd, by simp [exileApply, Function.update_of_ne huv, hpu],
          by simp [exileApply, Function.update_of_ne huv, hn], fun hm => hnot ?_⟩
        rcases mem_union.1 hm with h1 | h2
        · exact mem_union_left _ h1
        · exact mem_union_right _ (reservedRelayHexes_step_subset B hen_s h2)
      · by_cases huv : u = v
        · subst huv; simp [exileApply]
        · simp [exileApply, Function.update_of_ne huv, hrel.out_ex u hu]
  | @nonExileGroup s₁ t G hG _ ih =>
    intro U_ex s hval hclean hrel
    have hG_notU : ∀ u ∈ G, u ∉ U_ex := fun u huG huU => by
      have h1 := (hG.2.2.2.1 u huG).1; have h2 := (hrel.in_ex u huU).1; simp [h2] at h1
    have hsd : ∑ u ∈ G, posDmgS B s u t = ∑ u ∈ G, posDmgS B s₁ u t :=
      sum_congr rfl fun u hu => by simp [posDmgS, hrel.out_ex u (hG_notU u hu)]
    have hG_s : nonExileGroupOKS B s t G := by
      obtain ⟨hne, hnd, hk, hspec, hsum⟩ := hG
      refine ⟨hne, hrel.dead ▸ hnd, hk, fun u hu => ?_, by rw [hsd, ← hrel.acc]; exact hsum⟩
      obtain ⟨h1, ⟨h, hp, hd⟩, h3, h4⟩ := hspec u hu
      exact ⟨h1, ⟨h, (hrel.out_ex u (hG_notU u hu)) ▸ hp, hd⟩, hrel.used ▸ h3,
        fun d hdu hne' => hrel.moved ▸ h4 d hdu hne'⟩
    have hval' : ValidExileSt B (nonExileGroupApplyS B s t G) := by
      refine ⟨?_, hval.unmoved_at_orig, hval.nonExile_on_board, hval.pos_inj, ?_⟩
      · intro x hx
        simp only [nonExileGroupApplyS, hG_s.2.2.2.2, ite_true, mem_insert] at hx
        rcases hx with rfl | hx'
        · simp [killedSet, hG_s.2.2.1]
        · exact hval.dead_sub hx'
      · intro x hx
        simp only [nonExileGroupApplyS, hG_s.2.2.2.2, ite_true, mem_insert, not_or] at hx ⊢
        simp [Function.update_of_ne hx.1, hval.acc_lt_hp x hx.2]
    refine .nonExileGroup t G hG_s (ih U_ex (nonExileGroupApplyS B s t G) hval' ?_ ?_)
    · intro u hdu hsome
      have hu_notG : u ∉ G := fun huG => by have := (hG_s.2.2.2.1 u huG).1; simp [hdu] at this
      obtain ⟨h1, h2⟩ := hclean u hdu hsome
      exact ⟨h1, by simp [nonExileGroupApplyS, h2, hu_notG]⟩
    · refine ⟨by simp [nonExileGroupApplyS, hG.2.2.2.2, hG_s.2.2.2.2, hrel.dead], hrel.moved,
        by simp [nonExileGroupApplyS, hrel.used], by simp [nonExileGroupApplyS, hsd, hrel.acc],
        fun u hu => ?_, hrel.out_ex⟩
      obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu
      refine ⟨hd, hpu, hn, fun hm => hnot ?_⟩
      rcases mem_union.1 hm with h1 | h2
      · exact mem_union_left _ h1
      · exact mem_union_right _ (by
          simp only [reservedRelayHexes, mem_biUnion, mem_filter, mem_univ, true_and,
            activeCombatExiles, mem_sdiff] at h2 ⊢
          obtain ⟨z, ⟨hz1, hz2, hz3, hz4⟩, hz5, e', ⟨he1, he2⟩, he3⟩ := h2
          exact ⟨z, ⟨hz1, hz2, hz3, fun hm' => hz4 (mem_union_left _ hm')⟩, hz5, e',
            ⟨he1, fun hm' => he2 (by simp [nonExileGroupApplyS, hG_s.2.2.2.2, hm'])⟩, he3⟩)
  | @earlyExile s₁ w hen _ ih =>
    intro U_ex s hval hclean hrel
    have hw_notU : w ∉ U_ex := fun hm => by
      have h1 := (hrel.in_ex w hm).2.2.1; have h2 := hen.2.2.2; rw [h1] at h2; simp at h2
    have hpos_w_s : (s.pos w).isSome := (hrel.out_ex w hw_notU) ▸ hen.2.2.2
    have hen_s : exileEnabled B s (.exile w) := ⟨hen.1, hen.2.1, hen.2.2.1, hpos_w_s⟩
    by_cases hgate : allDeadS B s ∨ B.orig w ∈ nonExileDests B ∪ reservedRelayHexes B s
    · refine .earlyExile w hgate hen_s (ih U_ex (exileApply B s (.exile w))
        (validExileSt_step B hval hen_s) ?_ ?_)
      · intro u hdu hsome
        have huw : u ≠ w := by rintro rfl; simp [exileApply] at hsome
        simp only [exileApply, Function.update_of_ne huw] at hsome
        exact hclean u hdu hsome
      · refine ⟨hrel.dead, hrel.moved, hrel.used, hrel.acc, fun u hu => ?_, fun u hu => ?_⟩
        · have huw : u ≠ w := fun h => hw_notU (h ▸ hu)
          obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu
          refine ⟨hd, by simp [exileApply, Function.update_of_ne huw, hpu],
            by simp [exileApply, Function.update_of_ne huw, hn], fun hm => hnot ?_⟩
          rcases mem_union.1 hm with h1 | h2
          · exact mem_union_left _ h1
          · exact mem_union_right _ (reservedRelayHexes_step_subset B hen_s h2)
        · by_cases huw : u = w
          · subst huw; simp [exileApply]
          · simp [exileApply, Function.update_of_ne huw, hrel.out_ex u hu]
    · -- Unneeded `earlyExile w`: defer `w` by adding `w` to `U_ex` (0 steps in `s`)!
      have hwnot : B.orig w ∉ nonExileDests B ∪ reservedRelayHexes B s := fun hm => hgate (Or.inr hm)
      have hpw_orig : s.pos w = some (B.orig w) :=
        hval.unmoved_at_orig w (hclean w hen.2.2.1 hpos_w_s).1 hpos_w_s
      refine ih (insert w U_ex) s hval hclean ⟨hrel.dead, hrel.moved, hrel.used, hrel.acc, ?_, ?_⟩
      · intro u hu
        rcases mem_insert.1 hu with rfl | hu'
        · exact ⟨hen.2.2.1, hpw_orig, by simp [exileApply], hwnot⟩
        · have huw : u ≠ w := fun h => hw_notU (h ▸ hu')
          obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu'
          exact ⟨hd, hpu, by simp [exileApply, Function.update_of_ne huw, hn], hnot⟩
      · intro u hu
        simp only [mem_insert, not_or] at hu
        simp [exileApply, Function.update_of_ne hu.1, hrel.out_ex u hu.2]
  | @originStrikeExile s₁ w c e hall hnec hdw hpw hwnu hnd hk hdmg _ ih =>
    intro U_ex s hval hclean hrel
    have hw_notU : w ∉ U_ex := fun hm => by
      have := (hrel.in_ex w hm).2.2.1; rw [hpw] at this; cases this
    have hpw_s : s.pos w = some c := (hrel.out_ex w hw_notU) ▸ hpw
    have ha_s : exileEnabled B s (.atk w e) :=
      ⟨c, hpw_s, hrel.used ▸ hwnu, fun d hd _ => by simp [hdw] at hd, hrel.dead ▸ hnd, hk, hdmg⟩
    have hx_s : exileEnabled B (exileApply B s (.atk w e)) (.exile w) :=
      ⟨hall, hnec, hdw, by simp [exileApply, hpw_s]⟩
    have h2eq : exileApply B (exileApply B s (.atk w e)) (.exile w) = dpOriginStrikeApply B s w c e := by
      ext z <;> simp [exileApply, dpOriginStrikeApply, hpw_s]
    have hval' : ValidExileSt B (dpOriginStrikeApply B s w c e) := by
      rw [← h2eq]; exact validExileSt_step B (validExileSt_step B hval ha_s) hx_s
    refine .originStrikeExile w c e hall hnec hdw hpw_s (hrel.used ▸ hwnu) (hrel.dead ▸ hnd) hk hdmg
      (ih U_ex (dpOriginStrikeApply B s w c e) hval' ?_ ?_)
    · intro u hdu hsome
      have huw : u ≠ w := by rintro rfl; simp [dpOriginStrikeApply] at hsome
      simp only [dpOriginStrikeApply, Function.update_of_ne huw] at hsome
      obtain ⟨h1, h2⟩ := hclean u hdu hsome
      exact ⟨h1, by simp [dpOriginStrikeApply, huw, h2]⟩
    · refine ⟨by simp [dpOriginStrikeApply, hrel.acc, hrel.dead], hrel.moved,
        by simp [dpOriginStrikeApply, hrel.used], by simp [dpOriginStrikeApply, hrel.acc],
        fun u hu => ?_, fun u hu => ?_⟩
      · have huw : u ≠ w := fun h => hw_notU (h ▸ hu)
        obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu
        refine ⟨hd, by simp [dpOriginStrikeApply, Function.update_of_ne huw, hpu],
          by simp [dpOriginStrikeApply, Function.update_of_ne huw, hn], fun hm => hnot ?_⟩
        rcases mem_union.1 hm with h1 | h2
        · exact mem_union_left _ h1
        · rw [← h2eq] at h2
          exact mem_union_right _ ((reservedRelayHexes_step_subset B ha_s)
            (reservedRelayHexes_step_subset B hx_s h2))
      · by_cases huw : u = w
        · subst huw; simp [dpOriginStrikeApply]
        · simp [dpOriginStrikeApply, Function.update_of_ne huw, hrel.out_ex u hu]
  | @relayStrikeExile s₁ w c h e hall hnec hdw hpw hne hwnm hwnu hreach hempty hnd hk hdmg _ ih =>
    intro U_ex s hval hclean hrel
    have hw_notU : w ∉ U_ex := fun hm => by
      have := (hrel.in_ex w hm).2.2.1; rw [hpw] at this; cases this
    have hpw_s : s.pos w = some c := (hrel.out_ex w hw_notU) ▸ hpw
    have hh_in_R : h ∈ reservedRelayHexes B s := by
      simp only [reservedRelayHexes, mem_biUnion, mem_filter, mem_univ, true_and,
        activeCombatExiles, mem_sdiff]
      exact ⟨w, ⟨hdw, by simp [hpw_s], hrel.moved ▸ hwnm, hrel.used ▸ hwnu⟩,
        hwf.reachMono w h s.dead (killedSet B) hval.dead_sub (hrel.dead ▸ hreach),
        e, ⟨by simp [killedSet, hk], hrel.dead ▸ hnd⟩, hdmg⟩
    have hh_empty_s : ∀ z, s.pos z ≠ some h := by
      intro z hz
      by_cases hzU : z ∈ U_ex
      · obtain ⟨_, hpz, _, hnot⟩ := hrel.in_ex z hzU
        rw [hpz, Option.some.injEq] at hz
        exact hnot (mem_union_right _ (hz ▸ hh_in_R))
      · exact hempty z ((hrel.out_ex z hzU).trans hz)
    have hm_s : exileEnabled B s (.move w h) :=
      ⟨⟨c, hpw_s, hne⟩, hrel.moved ▸ hwnm, hrel.used ▸ hwnu, hrel.dead ▸ hreach, hh_empty_s,
        fun d hd => by simp [hdw] at hd⟩
    have ha_s : exileEnabled B (exileApply B s (.move w h)) (.atk w e) :=
      ⟨h, by simp [exileApply], hrel.used ▸ hwnu, fun d hd _ => by simp [hdw] at hd,
        hrel.dead ▸ hnd, hk, hdmg⟩
    have hx_s : exileEnabled B (exileApply B (exileApply B s (.move w h)) (.atk w e)) (.exile w) :=
      ⟨hall, hnec, hdw, by simp [exileApply]⟩
    have h3eq : exileApply₃ B s w h e = dpRelayStrikeApply B s w h e :=
      exileApply₃_eq_dpRelayStrikeApply B s w h e
    have hval' : ValidExileSt B (dpRelayStrikeApply B s w h e) := by
      rw [← h3eq]; exact validExileSt_step B (validExileSt_step B (validExileSt_step B hval hm_s) ha_s) hx_s
    refine .relayStrikeExile w c h e hall hnec hdw hpw_s hne (hrel.moved ▸ hwnm) (hrel.used ▸ hwnu)
      (hrel.dead ▸ hreach) hh_empty_s (hrel.dead ▸ hnd) hk hdmg
      (ih U_ex (dpRelayStrikeApply B s w h e) hval' ?_ ?_)
    · intro u hdu hsome
      have huw : u ≠ w := by rintro rfl; simp [dpRelayStrikeApply] at hsome
      simp only [dpRelayStrikeApply, Function.update_of_ne huw] at hsome
      obtain ⟨h1, h2⟩ := hclean u hdu hsome
      exact ⟨by simp [dpRelayStrikeApply, huw, h1], by simp [dpRelayStrikeApply, huw, h2]⟩
    · refine ⟨by simp [dpRelayStrikeApply, hrel.acc, hrel.dead],
        by simp [dpRelayStrikeApply, hrel.moved], by simp [dpRelayStrikeApply, hrel.used],
        by simp [dpRelayStrikeApply, hrel.acc], fun u hu => ?_, fun u hu => ?_⟩
      · have huw : u ≠ w := fun h => hw_notU (h ▸ hu)
        obtain ⟨hd, hpu, hn, hnot⟩ := hrel.in_ex u hu
        refine ⟨hd, by simp [dpRelayStrikeApply, Function.update_of_ne huw, hpu],
          by simp [dpRelayStrikeApply, Function.update_of_ne huw, hn], fun hm => hnot ?_⟩
        rcases mem_union.1 hm with h1 | h2
        · exact mem_union_left _ h1
        · rw [← h3eq] at h2
          exact mem_union_right _ (reservedRelayHexes_step_subset B hm_s
            (reservedRelayHexes_step_subset B ha_s (reservedRelayHexes_step_subset B hx_s h2)))
      · by_cases huw : u = w
        · subst huw; simp [dpRelayStrikeApply]
        · simp [dpRelayStrikeApply, Function.update_of_ne huw, hrel.out_ex u hu]

private theorem exists_minimalGroupS (B : ExileBoard U E H) {s : ExileSt U E H} {t : E}
    {G : Finset U} (hG : nonExileGroupOKS B s t G) (halive : s.acc t < B.hp t) :
    ∃ G0 ⊆ G, nonExileGroupOKS B s t G0 ∧ minimalGroupS B s t G0 := by
  induction G using Finset.strongInduction with
  | H G ih =>
    by_cases hmin : minimalGroupS B s t G
    · exact ⟨G, Subset.rfl, hG, hmin⟩
    · simp only [minimalGroupS, not_forall, not_lt] at hmin
      obtain ⟨u, hu, hle⟩ := hmin
      have hne : (G.erase u).Nonempty := by
        by_contra h0; rw [not_nonempty_iff_eq_empty] at h0
        rw [h0, sum_empty] at hle; omega
      obtain ⟨G0, hsub, hok, hm⟩ := ih (G.erase u) (erase_ssubset hu)
        ⟨hne, hG.2.1, hG.2.2.1, fun v hv => hG.2.2.2.1 v (mem_of_mem_erase hv), hle⟩
      exact ⟨G0, hsub.trans (erase_subset _ _), hok, hm⟩

private theorem exileBetterS_group (B : ExileBoard U E H) {s : ExileSt U E H} {t : E}
    {G0 G : Finset U} (hsub : G0 ⊆ G) (h0 : nonExileGroupOKS B s t G0) :
    ExileBetterS (nonExileGroupApplyS B s t G0) (nonExileGroupApplyS B s t G) := by
  have hle : ∑ u ∈ G0, posDmgS B s u t ≤ ∑ u ∈ G, posDmgS B s u t :=
    sum_le_sum_of_subset hsub
  have k0 : B.hp t ≤ s.acc t + ∑ u ∈ G0, posDmgS B s u t := h0.2.2.2.2
  have k1 : B.hp t ≤ s.acc t + ∑ u ∈ G, posDmgS B s u t := by omega
  refine ⟨by simp [nonExileGroupApplyS, k0, k1], rfl, fun _ _ => Iff.rfl, fun w _ hw => ?_, fun x hx => ?_⟩
  · simp only [nonExileGroupApplyS, mem_union] at hw ⊢
    rcases hw with h1 | h2
    · exact Or.inl h1
    · exact Or.inr (hsub h2)
  · simp only [nonExileGroupApplyS, k0, ite_true] at hx ⊢
    have hxt : x ≠ t := by rintro rfl; simp at hx
    simp [Function.update_of_ne hxt]

private theorem exileReach_of_betterS (B : ExileBoard U E H) {r r' : ExileSt U E H}
    (hb : ExileBetterS r r') (hr : ExileReach B r') : ExileReach B r := by
  induction hr generalizing r with
  | done hg =>
    refine .done ?_; unfold exileGoal at *; rw [hb.dead, hb.pos]; exact hg
  | step a ha _ ih =>
    cases a with
    | move u h =>
      obtain ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, hdw⟩ := ha
      have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
      have hen_r : exileEnabled B r (.move u h) :=
        ⟨⟨c, hb.pos.symm ▸ hpos, hne⟩, fun hm => hnm ((hb.moved u hsome).1 hm),
          fun hu => hnu (hb.used u hsome hu), hb.dead ▸ hreach, fun w => hb.pos.symm ▸ hempty w, hdw⟩
      refine .step (.move u h) hen_r (ih ?_)
      refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
      · intro w hw
        by_cases hwu : w = u
        · subst hwu; simp [exileApply]
        · simp only [exileApply, Function.update_of_ne hwu] at hw ⊢; simp [hwu, hb.moved w hw]
      · intro w hw hu'
        by_cases hwu : w = u
        · subst hwu; exact hb.used w hsome hu'
        · simp only [exileApply, Function.update_of_ne hwu] at hw; exact hb.used w hw hu'
    | atk u e =>
      obtain ⟨h, hpos, hnu, hmv, hnd, hk, hdmg⟩ := ha
      have hsome : (r.pos u).isSome := by rw [hb.pos, hpos]; rfl
      have hnd_r : e ∉ r.dead := hb.dead ▸ hnd
      have hacc_e : r.acc e = _ := hb.acc e hnd_r
      have hen_r : exileEnabled B r (.atk u e) :=
        ⟨h, hb.pos.symm ▸ hpos, fun hu => hnu (hb.used u hsome hu),
          fun d hd hne' => (hb.moved u hsome).2 (hmv d hd hne'), hnd_r, hk, hdmg⟩
      refine .step (.atk u e) hen_r (ih ?_)
      refine ⟨by simp [exileApply, hb.pos, hacc_e, hb.dead], hb.pos, hb.moved, ?_, ?_⟩
      · intro w hw hu'
        simp only [exileApply, mem_insert] at hu' ⊢
        rcases hu' with rfl | hu''
        · exact Or.inl rfl
        · exact Or.inr (hb.used w hw hu'')
      · intro x hx
        simp only [exileApply, hb.pos, hacc_e] at hx ⊢
        by_cases hxe : x = e
        · subst hxe; simp
        · have hx' : x ∉ r.dead := fun hm => hx (by split_ifs <;> simp [hm])
          simp [Function.update_of_ne hxe, hb.acc x hx']
    | exile u =>
      have hen_r : exileEnabled B r (.exile u) := ⟨ha.1, ha.2.1, ha.2.2.1, hb.pos.symm ▸ ha.2.2.2⟩
      refine .step (.exile u) hen_r (ih ?_)
      refine ⟨hb.dead, by simp [exileApply, hb.pos], ?_, ?_, fun e he => hb.acc e he⟩
      · intro w hw
        have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
        simp only [exileApply, Function.update_of_ne hwu] at hw; exact hb.moved w hw
      · intro w hw hu'
        have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hw
        simp only [exileApply, Function.update_of_ne hwu] at hw; exact hb.used w hw hu'

/-- Termination measure for `EagerDPExileReach`: every macro step strictly decreases it. -/
private def singleDPMeasure (B : ExileBoard U E H) (s : ExileSt U E H) : ℕ :=
  (univ.filter fun u => (s.pos u).isSome).card +
  (univ.filter fun u => u ∉ s.moved).card +
  (killedSet B \ s.dead).card

/-- Completeness of patched eager-close `EagerDPExileReach B relayPick` whenever
`Disjoint (nonExileDests B) (reservedRelayHexes B s)` and `RelayDmgUniform B`. -/
private theorem eagerDPExileReach_of_uncontested (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    (hunif : RelayDmgUniform B)
    (relayPick : U → ExileSt U E H → E → Option H) (hpick : ValidRelayPicker B relayPick)
    {s : ExileSt U E H} (hval : ValidExileSt B s)
    (hclean : ∀ u, B.dest u = none → (s.pos u).isSome → u ∉ s.moved ∧ u ∉ s.used)
    (huncont : Disjoint (nonExileDests B) (reservedRelayHexes B s))
    (hr : ExileReach B s) : EagerDPExileReach B relayPick s := by
  induction hm : singleDPMeasure B s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases hmv : ∃ v d, B.dest v = some d ∧ exileEnabled B s (.move v d)
    · obtain ⟨v, d, hdest, hen⟩ := hmv
      have hd_non : d ∈ nonExileDests B := by simp [nonExileDests]; exact ⟨v, hdest⟩
      have hd_notR : d ∉ reservedRelayHexes B s := Finset.disjoint_left.1 huncont hd_non
      have hr' := (uncontested_close_commutes B hwf hval hdest hen hd_notR).1 hr
      have hval' := validExileSt_step B hval hen
      have hclean' : ∀ u, B.dest u = none → ((exileApply B s (.move v d)).pos u).isSome →
          u ∉ (exileApply B s (.move v d)).moved ∧ u ∉ (exileApply B s (.move v d)).used := by
        intro u hdu hsome
        have huv : u ≠ v := by rintro rfl; simp [hdest] at hdu
        simp only [exileApply, Function.update_of_ne huv] at hsome
        obtain ⟨h1, h2⟩ := hclean u hdu hsome
        exact ⟨by simp [exileApply, huv, h1], h2⟩
      have huncont' : Disjoint (nonExileDests B) (reservedRelayHexes B (exileApply B s (.move v d))) :=
        huncont.mono_right (reservedRelayHexes_step_subset B hen)
      obtain ⟨⟨c, hpos, hne⟩, hnm, hnu, hreach, hempty, _⟩ := hen
      have hlt : singleDPMeasure B (exileApply B s (.move v d)) < n := by
        rw [← hm]; unfold singleDPMeasure
        have h1 : (univ.filter fun u => ((exileApply B s (.move v d)).pos u).isSome).card ≤
            (univ.filter fun u => (s.pos u).isSome).card :=
          card_filter_le_of_imp fun u hu => by
            by_cases huv : u = v
            · subst huv; simp [hpos]
            · simpa [exileApply, Function.update_of_ne huv] using hu
        have h2 : (univ.filter fun u => u ∉ (exileApply B s (.move v d)).moved).card <
            (univ.filter fun u => u ∉ s.moved).card :=
          card_filter_lt_of_imp (a := v) (fun u hu hm' => hu (by simp [exileApply, hm'])) hnm
            (by simp [exileApply])
        have h3 : (killedSet B \ (exileApply B s (.move v d)).dead).card =
            (killedSet B \ s.dead).card := rfl
        omega
      exact .closeMove v c d hdest hpos hne hnm hnu hreach hempty
        (ih _ hlt hval' hclean' huncont' hr' rfl)
    · have hnomv : ∀ v d, B.dest v = some d → ¬ exileEnabled B s (.move v d) :=
        fun v d hd hen => hmv ⟨v, d, hd, hen⟩
      have hng : SingleNReachGated B s :=
        singleNReachGated_of_defer B hwf (singleNReach_of_exileReach B hwf hr) ∅ s hval hclean
          ⟨rfl, rfl, rfl, rfl, fun _ hu => by simp at hu, fun _ _ => rfl⟩
      cases hng with
      | done hg => exact .done hg
      | move v d hdest hen _ => exact absurd hen (hnomv v d hdest)
      | nonExileGroup t G hG hr1 =>
        obtain ⟨G0, hsub, hG0, hmin0⟩ := exists_minimalGroupS B hG (hval.acc_lt_hp t hG.2.1)
        have hr0 : ExileReach B (nonExileGroupApplyS B s t G0) :=
          exileReach_of_betterS B (exileBetterS_group B hsub hG0) (exileReach_of_singleNReachGated B hr1)
        have hval0 : ValidExileSt B (nonExileGroupApplyS B s t G0) := by
          refine ⟨?_, hval.unmoved_at_orig, hval.nonExile_on_board, hval.pos_inj, ?_⟩
          · intro x hx
            simp only [nonExileGroupApplyS, hG0.2.2.2.2, ite_true, mem_insert] at hx
            rcases hx with rfl | hx'
            · simp [killedSet, hG0.2.2.1]
            · exact hval.dead_sub hx'
          · intro x hx
            simp only [nonExileGroupApplyS, hG0.2.2.2.2, ite_true, mem_insert, not_or] at hx ⊢
            simp [Function.update_of_ne hx.1, hval.acc_lt_hp x hx.2]
        have hclean0 : ∀ u, B.dest u = none → ((nonExileGroupApplyS B s t G0).pos u).isSome →
            u ∉ (nonExileGroupApplyS B s t G0).moved ∧ u ∉ (nonExileGroupApplyS B s t G0).used := by
          intro u hdu hsome
          have hu_notG0 : u ∉ G0 := fun hu => by have := (hG0.2.2.2.1 u hu).1; simp [hdu] at this
          obtain ⟨h1, h2⟩ := hclean u hdu hsome
          exact ⟨h1, by simp [nonExileGroupApplyS, h2, hu_notG0]⟩
        have huncont0 : Disjoint (nonExileDests B) (reservedRelayHexes B (nonExileGroupApplyS B s t G0)) := by
          refine huncont.mono_right fun h hh => ?_
          simp only [reservedRelayHexes, mem_biUnion, mem_filter, mem_univ, true_and,
            activeCombatExiles, mem_sdiff] at hh ⊢
          obtain ⟨z, ⟨hz1, hz2, hz3, hz4⟩, hz5, e', ⟨he1, he2⟩, he3⟩ := hh
          exact ⟨z, ⟨hz1, hz2, hz3, fun hm' => hz4 (mem_union_left _ hm')⟩, hz5, e',
            ⟨he1, fun hm' => he2 (by simp [nonExileGroupApplyS, hG0.2.2.2.2, hm'])⟩, he3⟩
        have hlt : singleDPMeasure B (nonExileGroupApplyS B s t G0) < n := by
          rw [← hm]; unfold singleDPMeasure
          have h1 : (univ.filter fun w => ((nonExileGroupApplyS B s t G0).pos w).isSome).card =
              (univ.filter fun w => (s.pos w).isSome).card := rfl
          have h2 : (univ.filter fun w => w ∉ (nonExileGroupApplyS B s t G0).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSet B \ (nonExileGroupApplyS B s t G0).dead).card <
              (killedSet B \ s.dead).card := by
            apply card_lt_card
            simp only [nonExileGroupApplyS, hG0.2.2.2.2, ite_true]
            refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
              simp only [mem_sdiff, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
              fun heq => by
                have ht : t ∈ killedSet B \ s.dead := mem_sdiff.2 ⟨by simp [killedSet, hG0.2.2.1], hG0.2.1⟩
                rw [← heq] at ht; simp at ht⟩
          omega
        exact .nonExileGroup t G0 hnomv hG0 hmin0 (ih _ hlt hval0 hclean0 huncont0 hr0 rfl)
      | earlyExile u hgate hen hr1 =>
        have hclean' : ∀ w, B.dest w = none → ((exileApply B s (.exile u)).pos w).isSome →
            w ∉ (exileApply B s (.exile u)).moved ∧ w ∉ (exileApply B s (.exile u)).used := by
          intro w hdw hsome
          have hwu : w ≠ u := by rintro rfl; simp [exileApply] at hsome
          simp only [exileApply, Function.update_of_ne hwu] at hsome
          exact hclean w hdw hsome
        have hlt : singleDPMeasure B (exileApply B s (.exile u)) < n := by
          rw [← hm]; unfold singleDPMeasure
          have h1 : (univ.filter fun w => ((exileApply B s (.exile u)).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [exileApply] at hw
              · simpa [exileApply, Function.update_of_ne hwu] using hw)
              hen.2.2.2 (by simp [exileApply])
          have h2 : (univ.filter fun w => w ∉ (exileApply B s (.exile u)).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSet B \ (exileApply B s (.exile u)).dead).card =
              (killedSet B \ s.dead).card := rfl
          omega
        exact .earlyExile u hnomv hgate hen.1 hen.2.1 hen.2.2.1 hen.2.2.2
          (ih _ hlt (validExileSt_step B hval hen) hclean'
            (huncont.mono_right (reservedRelayHexes_step_subset B hen))
            (exileReach_of_singleNReachGated B hr1) rfl)
      | originStrikeExile u c e hall hnec hdu hpos hnu hnd hk hdmg hr1 =>
        have ha_s : exileEnabled B s (.atk u e) :=
          ⟨c, hpos, hnu, fun d hd _ => by simp [hdu] at hd, hnd, hk, hdmg⟩
        have hx_s : exileEnabled B (exileApply B s (.atk u e)) (.exile u) :=
          ⟨hall, hnec, hdu, by simp [exileApply, hpos]⟩
        have h2eq : exileApply B (exileApply B s (.atk u e)) (.exile u) = dpOriginStrikeApply B s u c e := by
          ext z <;> simp [exileApply, dpOriginStrikeApply, hpos]
        have hval2 : ValidExileSt B (dpOriginStrikeApply B s u c e) := by
          rw [← h2eq]; exact validExileSt_step B (validExileSt_step B hval ha_s) hx_s
        have hclean2 : ∀ w, B.dest w = none → ((dpOriginStrikeApply B s u c e).pos w).isSome →
            w ∉ (dpOriginStrikeApply B s u c e).moved ∧ w ∉ (dpOriginStrikeApply B s u c e).used := by
          intro w hdw hsome
          have hwu : w ≠ u := by rintro rfl; simp [dpOriginStrikeApply] at hsome
          simp only [dpOriginStrikeApply, Function.update_of_ne hwu] at hsome
          obtain ⟨h1, h2⟩ := hclean w hdw hsome
          exact ⟨h1, by simp [dpOriginStrikeApply, hwu, h2]⟩
        have huncont2 : Disjoint (nonExileDests B) (reservedRelayHexes B (dpOriginStrikeApply B s u c e)) := by
          rw [← h2eq]
          exact huncont.mono_right ((reservedRelayHexes_step_subset B hx_s).trans
            (reservedRelayHexes_step_subset B ha_s))
        have hlt : singleDPMeasure B (dpOriginStrikeApply B s u c e) < n := by
          rw [← hm]; unfold singleDPMeasure
          have h1 : (univ.filter fun w => ((dpOriginStrikeApply B s u c e).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [dpOriginStrikeApply] at hw
              · simpa [dpOriginStrikeApply, Function.update_of_ne hwu] using hw)
              (by simp [hpos]) (by simp [dpOriginStrikeApply])
          have h2 : (univ.filter fun w => w ∉ (dpOriginStrikeApply B s u c e).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSet B \ (dpOriginStrikeApply B s u c e).dead).card ≤
              (killedSet B \ s.dead).card :=
            card_le_card fun x hx => by
              rw [mem_sdiff] at hx ⊢
              exact ⟨hx.1, fun hm' => hx.2 (by simp only [dpOriginStrikeApply]; split_ifs <;> simp [hm'])⟩
          omega
        exact .originStrikeExile u c e hnomv hall hnec hdu hpos hnu hnd hk hdmg
          (ih _ hlt hval2 hclean2 huncont2 (exileReach_of_singleNReachGated B hr1) rfl)
      | relayStrikeExile u c h e hall hnec hdu hpos hne hnm hnu hreach hempty hnd hk hdmg hr1 =>
        have hh_cand : h ∈ relayCand B s u e := by
          simp only [relayCand, mem_filter, mem_univ, true_and]
          exact ⟨⟨c, hpos, hne⟩, hreach, hempty, hdmg⟩
        have hpick_some : (relayPick u s e).isSome := (hpick u s e).2 ⟨h, hh_cand⟩
        rcases Option.isSome_iff_exists.1 hpick_some with ⟨h', hh'⟩
        have hh'_cand : h' ∈ relayCand B s u e := (hpick u s e).1 h' hh'
        -- Apply Theorem 2 (`single_target_relay_hex_irrelevant_of_uniform`) to switch `h` → canonical `h'`!
        have heq_relay : dpRelayStrikeApply B s u h e = dpRelayStrikeApply B s u h' e := by
          rw [← exileApply₃_eq_dpRelayStrikeApply, ← exileApply₃_eq_dpRelayStrikeApply]
          exact single_target_relay_hex_irrelevant_of_uniform B hunif hval hnm e hh_cand hh'_cand
        have hh'_spec := hh'_cand
        simp only [relayCand, mem_filter, mem_univ, true_and] at hh'_spec
        obtain ⟨⟨c', hpos', hne'⟩, hreach', hempty', hdmg'⟩ := hh'_spec
        have hcc : c' = c := by rw [hpos] at hpos'; cases hpos'; rfl
        subst hcc
        have hm_s : exileEnabled B s (.move u h') :=
          ⟨⟨c', hpos, hne'⟩, hnm, hnu, hreach', hempty', fun d hd => by simp [hdu] at hd⟩
        have ha_s : exileEnabled B (exileApply B s (.move u h')) (.atk u e) :=
          ⟨h', by simp [exileApply], hnu, fun d hd _ => by simp [hdu] at hd, hnd, hk, hdmg'⟩
        have hx_s : exileEnabled B (exileApply B (exileApply B s (.move u h')) (.atk u e)) (.exile u) :=
          ⟨hall, hnec, hdu, by simp [exileApply]⟩
        have h3eq : exileApply₃ B s u h' e = dpRelayStrikeApply B s u h' e :=
          exileApply₃_eq_dpRelayStrikeApply B s u h' e
        have hval3 : ValidExileSt B (dpRelayStrikeApply B s u h' e) := by
          rw [← h3eq]; exact validExileSt_step B (validExileSt_step B (validExileSt_step B hval hm_s) ha_s) hx_s
        have hclean3 : ∀ w, B.dest w = none → ((dpRelayStrikeApply B s u h' e).pos w).isSome →
            w ∉ (dpRelayStrikeApply B s u h' e).moved ∧ w ∉ (dpRelayStrikeApply B s u h' e).used := by
          intro w hdw hsome
          have hwu : w ≠ u := by rintro rfl; simp [dpRelayStrikeApply] at hsome
          simp only [dpRelayStrikeApply, Function.update_of_ne hwu] at hsome
          obtain ⟨h1, h2⟩ := hclean w hdw hsome
          exact ⟨by simp [dpRelayStrikeApply, hwu, h1], by simp [dpRelayStrikeApply, hwu, h2]⟩
        have huncont3 : Disjoint (nonExileDests B) (reservedRelayHexes B (dpRelayStrikeApply B s u h' e)) := by
          rw [← h3eq]
          exact huncont.mono_right ((reservedRelayHexes_step_subset B hx_s).trans
            ((reservedRelayHexes_step_subset B ha_s).trans (reservedRelayHexes_step_subset B hm_s)))
        have hlt : singleDPMeasure B (dpRelayStrikeApply B s u h' e) < n := by
          rw [← hm]; unfold singleDPMeasure
          have h1 : (univ.filter fun w => ((dpRelayStrikeApply B s u h' e).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [dpRelayStrikeApply] at hw
              · simpa [dpRelayStrikeApply, Function.update_of_ne hwu] using hw)
              (by simp [hpos]) (by simp [dpRelayStrikeApply])
          have h2 : (univ.filter fun w => w ∉ (dpRelayStrikeApply B s u h' e).moved).card ≤
              (univ.filter fun w => w ∉ s.moved).card :=
            card_filter_le_of_imp fun w hw hm' => hw (by simp [dpRelayStrikeApply, hm'])
          have h3 : (killedSet B \ (dpRelayStrikeApply B s u h' e).dead).card ≤
              (killedSet B \ s.dead).card :=
            card_le_card fun x hx => by
              rw [mem_sdiff] at hx ⊢
              exact ⟨hx.1, fun hm' => hx.2 (by simp only [dpRelayStrikeApply]; split_ifs <;> simp [hm'])⟩
          omega
        exact .relayStrikeExile u c' h' e hnomv hall hnec hdu hpos hnm hnu hh' hnd hk
          (ih _ hlt hval3 hclean3 huncont3 (heq_relay ▸ exileReach_of_singleNReachGated B hr1) rfl)

/-- **Theorem 3 (`can_prove_impossible_uncontested_exiles`)**:
On cycle-free single-shot declarations (`ExileBoard`, `multi_mask == 0`, uniform moved-strike damage
`RelayDmgUniform B`), whenever `nonExileDests B ∩ R_ex(exileStart B) = ∅` (disjoint), the patched
eager-close DP `EagerDPExileReach B relayPick` — using minimal non-exiled killing groups, a single
canonical relay picker `relayPick` per `(u, e)`, unblocked multi-exile leading blows even when
`pending = ∅`, and `earlyExile` gated strictly on `allDeadS B s ∨ B.orig u ∈ nonExileDests B ∪ R_ex(s)` —
is BOTH **sound AND complete** (as is `DPExileReach`).

*Rust `steps.rs:8660` note:* Soundly widening `can_prove_impossible` beyond `combat_exiles == 0` requires
ALL four conditions simultaneously: (1) `multi_mask == 0`, (2) cycle-free moves, (3) unblocked multi-exile
leading blows even when `pending == 0`, and (4) early non-attack exiles whenever `orig ∈ pending_dests ∪ R_ex(s)`. -/
theorem can_prove_impossible_uncontested_exiles (B : ExileBoard U E H) (hwf : BoardWellFormed B)
    (hunif : RelayDmgUniform B)
    (relayPick : U → ExileSt U E H → E → Option H) (hpick : ValidRelayPicker B relayPick)
    (huncont : Disjoint (nonExileDests B) (reservedRelayHexes B (exileStart B))) :
    (ExileReach B (exileStart B) ↔ EagerDPExileReach B relayPick (exileStart B)) ∧
    (ExileReach B (exileStart B) ↔ DPExileReach B (exileStart B)) := by
  have hclean0 : ∀ u, B.dest u = none → ((exileStart B).pos u).isSome →
      u ∉ (exileStart B).moved ∧ u ∉ (exileStart B).used := fun _ _ _ => ⟨by simp [exileStart], by simp [exileStart]⟩
  have h1 : ExileReach B (exileStart B) ↔ EagerDPExileReach B relayPick (exileStart B) :=
    ⟨eagerDPExileReach_of_uncontested B hwf hunif relayPick hpick (validExileSt_start B) hclean0 huncont,
     exileReach_of_eagerDPExileReach B hpick⟩
  refine ⟨h1, ⟨fun hr => dpExileReach_of_eagerDPExileReach B hpick (h1.1 hr),
    exileReach_of_dpExileReach B⟩⟩

end SingleShotExile

/-! ## Part 4: Multi-Attacker Board Setup & Theorem 4 (`independent_target_mrv_commutes`) -/

section MultiExileNarrow

open Minions.MultiDP

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H]
variable [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- Declared kill targets on `MultiExileBoard`. -/
def killedSetM (B : MultiExileBoard U E H) : Finset E :=
  univ.filter fun e => B.kill e = true

/-- Active (not yet moved, attacked, or exiled, with positive capacity) combat exiles on `MultiExileBoard`. -/
def activeCombatExilesM (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : Finset U :=
  univ.filter fun u =>
    B.dest u = none ∧ (s.pos u).isSome ∧ u ∉ s.moved ∧ u ∉ s.attacked ∧ 0 < s.remCap u

/-- Reserved combat-exile relay hexes `R_ex(s)` on `MultiExileBoard`:
hexes reachable (under relaxed reachability `killedSetM B`) by some active combat exile `u` from which
`u` can damage some still-alive declared target `t ∈ killedSetM B \ s.dead`. -/
def reservedRelayHexesM (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : Finset H :=
  (activeCombatExilesM B s).biUnion fun u =>
    univ.filter fun h =>
      B.reach u h (killedSetM B) = true ∧
      ∃ t ∈ killedSetM B \ s.dead, 0 < B.hitDmg u h t

/-- Standard Minions board well-formedness axioms for `MultiExileBoard`. -/
structure MultiBoardWellFormed (B : MultiExileBoard U E H) : Prop where
  reachMono : ∀ u h D D', D ⊆ D' → B.reach u h D = true → B.reach u h D' = true
  destInj : ∀ u w d, B.dest u = some d → B.dest w = some d → u = w
  legalExile : ∀ u, B.dest u = none → B.allowExile = true ∧ B.isNecro u = false

/-- Non-necro-kill complete declaration (`steps.rs:4564-4570` filter for `sat_complete_fallback`). -/
def NoNecroTargetM (B : MultiExileBoard U E H) : Prop :=
  ∀ e, B.kill e = true → B.necro e = false

/-- Reachable-state invariant on `MultiExileBoard`. -/
structure ValidMultiSt (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : Prop where
  dead_sub : s.dead ⊆ killedSetM B
  unmoved_at_orig : ∀ u, u ∉ s.moved → (s.pos u).isSome → s.pos u = some (B.orig u)
  nonExile_on_board : ∀ u d, B.dest u = some d → (s.pos u).isSome
  pos_inj : ∀ u w x, s.pos u = some x → s.pos w = some x → u = w
  acc_lt_hp : ∀ e, e ∉ s.dead → s.acc e < B.hp e

theorem validMultiSt_start (B : MultiExileBoard U E H) : ValidMultiSt B (multiExileStart B) where
  dead_sub := empty_subset _
  unmoved_at_orig _ _ _ := rfl
  nonExile_on_board _ _ _ := rfl
  pos_inj u w _ hu hw := by
    simp only [multiExileStart, Option.some.injEq] at hu hw
    exact B.orig_inj (hu.trans hw.symm)
  acc_lt_hp e _ := B.hp_pos e

theorem validMultiSt_step (B : MultiExileBoard U E H) {s : MultiExileSt U E H} (hs : ValidMultiSt B s)
    {a : MultiExileAct U E H} (ha : multiExileEnabled B s a) :
    ValidMultiSt B (multiExileApply B s a) := by
  cases a with
  | move u h =>
    obtain ⟨⟨c, hpos, _⟩, _, _, _, hempty, _⟩ := ha
    refine ⟨hs.dead_sub, ?_, ?_, ?_, hs.acc_lt_hp⟩
    · intro w hnm hsome
      have hwu : w ≠ u := fun h => hnm (by simp [multiExileApply, h])
      have hnm' : w ∉ s.moved := fun hm => hnm (by simp [multiExileApply, hm])
      simp only [multiExileApply, Function.update_of_ne hwu] at hsome ⊢
      exact hs.unmoved_at_orig w hnm' hsome
    · intro w d hd
      by_cases hwu : w = u
      · subst hwu; simp [multiExileApply]
      · simp only [multiExileApply, Function.update_of_ne hwu]
        exact hs.nonExile_on_board w d hd
    · intro w z x hw hz
      by_cases hwu : w = u <;> by_cases hzu : z = u
      · exact hwu.trans hzu.symm
      · subst hwu
        simp only [multiExileApply, Function.update_self, Option.some.injEq] at hw
        simp only [multiExileApply, Function.update_of_ne hzu] at hz
        subst hw
        exact absurd hz (hempty z)
      · subst hzu
        simp only [multiExileApply, Function.update_self, Option.some.injEq] at hz
        simp only [multiExileApply, Function.update_of_ne hwu] at hw
        subst hz
        exact absurd hw (hempty w)
      · simp only [multiExileApply, Function.update_of_ne hwu, Function.update_of_ne hzu] at hw hz
        exact hs.pos_inj w z x hw hz
  | atk u e =>
    obtain ⟨h, hpos, _, _, _, hkill, _⟩ := ha
    refine ⟨?_, hs.unmoved_at_orig, hs.nonExile_on_board, hs.pos_inj, ?_⟩
    · intro x hx
      simp only [multiExileApply] at hx
      split_ifs at hx
      · rcases mem_insert.1 hx with rfl | hx'
        · simp [killedSetM, hkill]
        · exact hs.dead_sub hx'
      · exact hs.dead_sub hx
    · intro x hx
      simp only [multiExileApply, hpos] at hx ⊢
      by_cases hxe : x = e
      · subst hxe
        simp only [Function.update_self]
        by_contra hge
        push Not at hge
        simp [hge] at hx
      · simp only [Function.update_of_ne hxe]
        have hx' : x ∉ s.dead := fun hm => hx (by split_ifs <;> simp [hm])
        exact hs.acc_lt_hp x hx'
  | exile u =>
    obtain ⟨_, _, hdest, _⟩ := ha
    refine ⟨hs.dead_sub, ?_, ?_, ?_, hs.acc_lt_hp⟩
    · intro w hnm hsome
      have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hsome
      simp only [multiExileApply, Function.update_of_ne hwu] at hsome ⊢
      exact hs.unmoved_at_orig w hnm hsome
    · intro w d hd
      have hwu : w ≠ u := by rintro rfl; simp [hdest] at hd
      simp only [multiExileApply, Function.update_of_ne hwu]
      exact hs.nonExile_on_board w d hd
    · intro w z x hw hz
      have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
      have hzu : z ≠ u := by rintro rfl; simp [multiExileApply] at hz
      simp only [multiExileApply, Function.update_of_ne hwu, Function.update_of_ne hzu] at hw hz
      exact hs.pos_inj w z x hw hz

theorem reservedRelayHexesM_step_subset (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    {a : MultiExileAct U E H} (ha : multiExileEnabled B s a) :
    reservedRelayHexesM B (multiExileApply B s a) ⊆ reservedRelayHexesM B s := by
  intro h hh
  simp only [reservedRelayHexesM, mem_biUnion, mem_filter, mem_univ, true_and,
    activeCombatExilesM, mem_sdiff] at hh ⊢
  obtain ⟨u, ⟨hdest, hsome, hnm, hna, hcap⟩, hreach, t, ⟨htk, htnd⟩, hdmg⟩ := hh
  refine ⟨u, ⟨hdest, ?_, ?_, ?_, ?_⟩, hreach, t, ⟨htk, ?_⟩, hdmg⟩
  · cases a with
    | move w x =>
      by_cases hwu : u = w
      · subst hwu; simp [multiExileApply] at hnm
      · simpa [multiExileApply, Function.update_of_ne hwu] using hsome
    | atk w e => exact hsome
    | exile w =>
      by_cases hwu : u = w
      · subst hwu; simp [multiExileApply] at hsome
      · simpa [multiExileApply, Function.update_of_ne hwu] using hsome
  · cases a with
    | move w x => exact fun hm => hnm (by simp [multiExileApply, hm])
    | atk w e => exact hnm
    | exile w => exact hnm
  · cases a with
    | move w x => exact hna
    | atk w e => exact fun ha' => hna (by simp [multiExileApply, ha'])
    | exile w => exact hna
  · cases a with
    | move w x => exact hcap
    | atk w e =>
      by_cases hwu : u = w
      · subst hwu; simp [multiExileApply] at hna
      · simpa [multiExileApply, Function.update_of_ne hwu] using hcap
    | exile w => exact hcap
  · cases a with
    | move w x => exact htnd
    | atk w e =>
      intro htd; apply htnd
      simp only [multiExileApply]
      split_ifs
      · exact mem_insert_of_mem htd
      · exact htd
    | exile w => exact htnd

/-- Monotonicity relation on `MultiExileSt`: same `dead` and `pos`; on all on-board units, identical
`moved`, fewer `attacked`, at least as much `remCap`; and identical `acc` on all living enemies. -/
structure MultiExileBetter (r r' : MultiExileSt U E H) : Prop where
  dead : r.dead = r'.dead
  pos : r.pos = r'.pos
  moved : ∀ u, (r.pos u).isSome → (u ∈ r.moved ↔ u ∈ r'.moved)
  attacked : ∀ u, (r.pos u).isSome → u ∈ r.attacked → u ∈ r'.attacked
  remCap : ∀ u, (r.pos u).isSome → r'.remCap u ≤ r.remCap u
  acc : ∀ e, e ∉ r.dead → r.acc e = r'.acc e

/-- Step-counted concrete reachability on `MultiExileBoard`. -/
inductive MultiExileReachN (B : MultiExileBoard U E H) : ℕ → MultiExileSt U E H → Prop
  | done {s} : multiExileGoal B s → MultiExileReachN B 0 s
  | step {n s} (a : MultiExileAct U E H) :
      multiExileEnabled B s a → MultiExileReachN B n (multiExileApply B s a) →
      MultiExileReachN B (n + 1) s

theorem multiExileReach_of_reachN (B : MultiExileBoard U E H) {n : ℕ} {s : MultiExileSt U E H}
    (h : MultiExileReachN B n s) : MultiExileReach B s := by
  induction h with
  | done hg => exact .done hg
  | step a ha _ ih => exact .step a ha ih

theorem exists_reachN_of_multiExileReach (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    (h : MultiExileReach B s) : ∃ n, MultiExileReachN B n s := by
  induction h with
  | done hg => exact ⟨0, .done hg⟩
  | step a ha _ ih => obtain ⟨n, hn⟩ := ih; exact ⟨n + 1, .step a ha hn⟩

theorem multiExileEnabled_of_better (B : MultiExileBoard U E H) {r r' : MultiExileSt U E H}
    (h : MultiExileBetter r r') {a : MultiExileAct U E H}
    (ha : multiExileEnabled B r' a) : multiExileEnabled B r a := by
  cases a with
  | move u x =>
    obtain ⟨⟨c, hpos, hne⟩, hnm, hna, hreach, hempty, hdest⟩ := ha
    have hsome : (r.pos u).isSome := by rw [h.pos, hpos]; rfl
    exact ⟨⟨c, h.pos.symm ▸ hpos, hne⟩, fun hm => hnm ((h.moved u hsome).1 hm),
      fun ha' => hna (h.attacked u hsome ha'), h.dead ▸ hreach, fun w => h.pos.symm ▸ hempty w, hdest⟩
  | atk u e =>
    obtain ⟨x, hpos, hcap, hmv, hnd, hk, hdmg⟩ := ha
    have hsome : (r.pos u).isSome := by rw [h.pos, hpos]; rfl
    exact ⟨x, h.pos.symm ▸ hpos, lt_of_lt_of_le hcap (h.remCap u hsome),
      fun d hd hne => (h.moved u hsome).2 (hmv d hd hne), h.dead ▸ hnd, hk, hdmg⟩
  | exile u =>
    obtain ⟨h1, h2, h3, h4⟩ := ha
    exact ⟨h1, h2, h3, h.pos.symm ▸ h4⟩

theorem multiExileBetter_apply (B : MultiExileBoard U E H) {r r' : MultiExileSt U E H}
    (h : MultiExileBetter r r') (a : MultiExileAct U E H)
    (ha : multiExileEnabled B r' a) :
    MultiExileBetter (multiExileApply B r a) (multiExileApply B r' a) := by
  cases a with
  | move u x =>
    refine ⟨h.dead, by simp [multiExileApply, h.pos], ?_, ?_, ?_, fun e he => h.acc e he⟩
    · intro w hw
      by_cases hwu : w = u
      · subst hwu; simp [multiExileApply]
      · simp only [multiExileApply, Function.update_of_ne hwu] at hw ⊢
        simp [hwu, h.moved w hw]
    · intro w hw ha'
      by_cases hwu : w = u
      · subst hwu
        obtain ⟨⟨c, hp, _⟩, _, _, _, _, _⟩ := ha
        exact h.attacked w (by rw [h.pos, hp]; rfl) ha'
      · simp only [multiExileApply, Function.update_of_ne hwu] at hw
        exact h.attacked w hw ha'
    · intro w hw
      by_cases hwu : w = u
      · subst hwu
        obtain ⟨⟨c, hp, _⟩, _, _, _, _, _⟩ := ha
        exact h.remCap w (by rw [h.pos, hp]; rfl)
      · simp only [multiExileApply, Function.update_of_ne hwu] at hw
        exact h.remCap w hw
  | exile u =>
    refine ⟨h.dead, by simp [multiExileApply, h.pos], ?_, ?_, ?_, fun e he => h.acc e he⟩
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
      simp only [multiExileApply, Function.update_of_ne hwu] at hw
      exact h.moved w hw
    · intro w hw ha'
      have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
      simp only [multiExileApply, Function.update_of_ne hwu] at hw
      exact h.attacked w hw ha'
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
      simp only [multiExileApply, Function.update_of_ne hwu] at hw
      exact h.remCap w hw
  | atk u e =>
    obtain ⟨x, hpos, _, _, hnd, _, _⟩ := ha
    have he : e ∉ r.dead := h.dead ▸ hnd
    have hacc := h.acc e he
    refine ⟨by simp [multiExileApply, h.pos, hacc, h.dead], h.pos, h.moved, ?_, ?_, ?_⟩
    · intro w hw ha'
      simp only [multiExileApply, mem_insert] at ha' ⊢
      rcases ha' with rfl | ha''
      · exact Or.inl rfl
      · exact Or.inr (h.attacked w hw ha'')
    · intro w hw
      by_cases hwu : w = u
      · subst hwu; simp only [multiExileApply, Function.update_self]
        have := h.remCap w hw; omega
      · simp only [multiExileApply, Function.update_of_ne hwu]
        exact h.remCap w hw
    · intro y hy
      simp only [multiExileApply, h.pos, hacc] at hy ⊢
      by_cases hye : y = e
      · subst hye; simp
      · have hy' : y ∉ r.dead := fun hm => hy (by split_ifs <;> simp [hm])
        simp [Function.update_of_ne hye, h.acc y hy']

theorem multiExileReachN_of_better (B : MultiExileBoard U E H) {n : ℕ} {r r' : MultiExileSt U E H}
    (h : MultiExileBetter r r') (hr : MultiExileReachN B n r') : MultiExileReachN B n r := by
  induction hr generalizing r with
  | done hg =>
    refine .done ?_
    unfold multiExileGoal at *
    rw [h.dead, h.pos]
    exact hg
  | step a ha _ ih =>
    exact .step a (multiExileEnabled_of_better B h ha) (ih (multiExileBetter_apply B h a ha))

theorem multiExileReach_of_better (B : MultiExileBoard U E H) {r r' : MultiExileSt U E H}
    (h : MultiExileBetter r r') (hr : MultiExileReach B r') : MultiExileReach B r := by
  obtain ⟨n, hn⟩ := exists_reachN_of_multiExileReach B hr
  exact multiExileReach_of_reachN B (multiExileReachN_of_better B h hn)

/-! ### Non-Exiled Multi-Attacker Killing Groups & Independent-Target MRV -/

/-- Hit damage of unit `u` against target `t` from its current hex in state `s` (0 if exiled). -/
def posHitDmg (B : MultiExileBoard U E H) (s : MultiExileSt U E H) (u : U) (t : E) : ℕ :=
  match s.pos u with
  | some h => B.hitDmg u h t
  | none => 0

/-- Total damage of a spend vector `spend : U → ℕ` on target `t` in state `s`. -/
def multiExileSpendDmg (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (t : E) (spend : U → ℕ) : ℕ :=
  ∑ u : U, spend u * posHitDmg B s u t

/-- Apply a killing group `spend : U → ℕ` to target `t` at once on `MultiExileBoard`. -/
def multiExileGroupApply (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (t : E) (spend : U → ℕ) : MultiExileSt U E H :=
  let a := s.acc t + multiExileSpendDmg B s t spend
  { s with
    attacked := s.attacked ∪ univ.filter (fun u => 0 < spend u)
    remCap := fun u => s.remCap u - spend u
    acc := Function.update s.acc t a
    dead := if B.hp t ≤ a then insert t s.dead else s.dead }

/-- Valid non-exiled killing group `spend : U → ℕ` for target `t` in state `s`. -/
def nonExileGroupOK (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (t : E) (spend : U → ℕ) : Prop :=
  (∃ u, 0 < spend u) ∧
  t ∉ s.dead ∧ B.kill t = true ∧
  (∀ u, 0 < spend u →
    (B.dest u).isSome ∧
    (∃ h, s.pos u = some h ∧ 0 < B.hitDmg u h t) ∧
    spend u ≤ s.remCap u ∧
    (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved)) ∧
  B.hp t ≤ s.acc t + multiExileSpendDmg B s t spend

/-- Minimal spend vector on `MultiExileBoard`: reducing any attacker's spend by 1 drops damage below `hp t`. -/
def minimalSpendM (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (t : E) (spend : U → ℕ) : Prop :=
  ∀ u, 0 < spend u → s.acc t + multiExileSpendDmg B s t spend - posHitDmg B s u t < B.hp t

private theorem multiExileSpendDmg_update_sub (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    {t : E} {spend : U → ℕ} {v : U} (hv : 0 < spend v) :
    multiExileSpendDmg B s t (Function.update spend v (spend v - 1)) + posHitDmg B s v t =
      multiExileSpendDmg B s t spend := by
  unfold multiExileSpendDmg
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update spend v (spend v - 1) x * posHitDmg B s x t =
      ∑ x ∈ univ.erase v, spend x * posHitDmg B s x t :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  have hmul : (spend v - 1) * posHitDmg B s v t + posHitDmg B s v t = spend v * posHitDmg B s v t := by
    rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hv) with ⟨k, hk⟩
    rw [hk, Nat.succ_sub_one, Nat.succ_mul]
  omega

private theorem multiExileSpendDmg_update_add (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    {t : E} {spend : U → ℕ} {v : U} :
    multiExileSpendDmg B s t (Function.update spend v (spend v + 1)) =
      multiExileSpendDmg B s t spend + posHitDmg B s v t := by
  unfold multiExileSpendDmg
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update spend v (spend v + 1) x * posHitDmg B s x t =
      ∑ x ∈ univ.erase v, spend x * posHitDmg B s x t :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self, Nat.add_mul, one_mul]
  omega

private theorem sum_update_sub_one {f : U → ℕ} {v : U} (hv : 0 < f v) :
    (∑ u : U, Function.update f v (f v - 1) u) + 1 = ∑ u : U, f u := by
  rw [← add_sum_erase univ _ (mem_univ v), ← add_sum_erase univ _ (mem_univ v)]
  have hrest : ∑ x ∈ univ.erase v, Function.update f v (f v - 1) x = ∑ x ∈ univ.erase v, f x :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  omega

/-- Soundness: any valid non-exiled killing group expands into atomic `.atk` steps. -/
theorem multiExileReach_of_nonExileGroup (B : MultiExileBoard U E H)
    {s : MultiExileSt U E H} {t : E} {spend : U → ℕ}
    (hG : nonExileGroupOK B s t spend)
    (hr : MultiExileReach B (multiExileGroupApply B s t spend)) :
    MultiExileReach B s := by
  induction hn : (∑ u : U, spend u) using Nat.strong_induction_on generalizing s spend with
  | _ n ih =>
    obtain ⟨⟨v, hv⟩, hnd, hkt, hspec, hsum⟩ := hG
    obtain ⟨hvdest, ⟨hvhex, hvpos, hvdmg⟩, hvcap, hvmv⟩ := hspec v hv
    have hvt : multiExileEnabled B s (.atk v t) :=
      ⟨hvhex, hvpos, lt_of_lt_of_le hv hvcap, hvmv, hnd, hkt, hvdmg⟩
    have hpos_dmg : posHitDmg B s v t = B.hitDmg v hvhex t := by simp [posHitDmg, hvpos]
    by_cases hk : B.hp t ≤ s.acc t + B.hitDmg v hvhex t
    · -- Single blow of `v` already kills `t`; stop early with a better state!
      refine .step (.atk v t) hvt (multiExileReach_of_better B ?_ hr)
      refine ⟨by simp [multiExileApply, multiExileGroupApply, hvpos, hk, hsum], rfl,
        fun _ _ => Iff.rfl, ?_, ?_, ?_⟩
      · intro u _ ha'
        simp only [multiExileApply, multiExileGroupApply, mem_insert, mem_union, mem_filter,
          mem_univ, true_and] at ha' ⊢
        rcases ha' with rfl | ha''
        · exact Or.inr hv
        · exact Or.inl ha''
      · intro u _
        by_cases huv : u = v
        · subst huv; simp only [multiExileApply, multiExileGroupApply, Function.update_self]; omega
        · simp only [multiExileApply, multiExileGroupApply, Function.update_of_ne huv]
          exact Nat.sub_le _ _
      · intro x hx
        simp only [multiExileApply, multiExileGroupApply, hvpos, hk, ite_true] at hx ⊢
        have hxt : x ≠ t := by rintro rfl; simp at hx
        simp [Function.update_of_ne hxt]
    · -- `v` hits once; the decremented spend vector finishes `t`
      let spend' := Function.update spend v (spend v - 1)
      have htot : (∑ u : U, spend' u) < n := by
        have := sum_update_sub_one hv; dsimp only [spend']; omega
      have hdmg' : multiExileSpendDmg B s t spend' + posHitDmg B s v t =
          multiExileSpendDmg B s t spend :=
        multiExileSpendDmg_update_sub B s hv
      have hpos_eq : (multiExileApply B s (.atk v t)).pos = s.pos := rfl
      have hsdmg_eq : multiExileSpendDmg B (multiExileApply B s (.atk v t)) t spend' =
          multiExileSpendDmg B s t spend' := by
        simp [multiExileSpendDmg, posHitDmg, hpos_eq]
      have hne' : ∃ u, 0 < spend' u := by
        by_contra h0
        push Not at h0
        have hzero : multiExileSpendDmg B s t spend' = 0 := by
          unfold multiExileSpendDmg
          exact sum_eq_zero fun x _ => by have := Nat.eq_zero_of_le_zero (h0 x); simp [this]
        omega
      refine .step (.atk v t) hvt (ih (∑ u : U, spend' u) htot ?_ ?_ rfl)
      · refine ⟨hne', by simp [multiExileApply, hvpos, hk, hnd], hkt, ?_, ?_⟩
        · intro u hu
          by_cases huv : u = v
          · subst huv
            simp only [spend', Function.update_self] at hu ⊢
            exact ⟨hvdest, ⟨hvhex, hvpos, hvdmg⟩, by simp [multiExileApply]; omega, hvmv⟩
          · simp only [spend', Function.update_of_ne huv] at hu ⊢
            obtain ⟨h1, h2, h3, h4⟩ := hspec u hu
            exact ⟨h1, h2, by simp [multiExileApply, Function.update_of_ne huv, h3], h4⟩
        · rw [hsdmg_eq]
          simp only [multiExileApply, hvpos, Function.update_self]
          omega
      · convert hr using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · simp only [multiExileGroupApply]
          rw [hsdmg_eq]
          simp only [multiExileApply, hvpos, hk, ite_false, Function.update_self]
          have heq : s.acc t + B.hitDmg v hvhex t + multiExileSpendDmg B s t spend' =
              s.acc t + multiExileSpendDmg B s t spend := by omega
          rw [heq]
        · ext u
          simp only [multiExileApply, multiExileGroupApply, mem_union, mem_insert, mem_filter,
            mem_univ, true_and]
          by_cases huv : u = v
          · subst huv; simp [spend', hv]
          · simp [spend', huv]
        · funext u
          by_cases huv : u = v
          · subst huv; simp only [multiExileApply, multiExileGroupApply, spend', Function.update_self]; omega
          · simp [multiExileApply, multiExileGroupApply, spend', Function.update_of_ne huv]
        · simp only [multiExileGroupApply]
          rw [hsdmg_eq]
          simp only [multiExileApply, hvpos, Function.update_self, Function.update_idem]
          have heq : s.acc t + B.hitDmg v hvhex t + multiExileSpendDmg B s t spend' =
              s.acc t + multiExileSpendDmg B s t spend := by omega
          rw [heq]

theorem exists_minimalSpendM (B : MultiExileBoard U E H) {s : MultiExileSt U E H} {t : E}
    {spend : U → ℕ} (hG : nonExileGroupOK B s t spend) (halive : s.acc t < B.hp t) :
    ∃ spend0, (∀ u, spend0 u ≤ spend u) ∧ nonExileGroupOK B s t spend0 ∧ minimalSpendM B s t spend0 := by
  induction hn : (∑ u : U, spend u) using Nat.strong_induction_on generalizing spend with
  | _ n ih =>
    by_cases hmin : minimalSpendM B s t spend
    · exact ⟨spend, fun _ => le_rfl, hG, hmin⟩
    · simp only [minimalSpendM, not_forall, not_lt] at hmin
      obtain ⟨v, hv, hle⟩ := hmin
      let spend' := Function.update spend v (spend v - 1)
      have htot : (∑ u : U, spend' u) < n := by
        have := sum_update_sub_one hv; dsimp only [spend']; omega
      have hdmg' := multiExileSpendDmg_update_sub B s (t := t) hv
      have hsum' : B.hp t ≤ s.acc t + multiExileSpendDmg B s t spend' := by
        dsimp only [spend'] at hdmg' ⊢; omega
      have hne' : ∃ u, 0 < spend' u := by
        by_contra h0
        push Not at h0
        have hzero : multiExileSpendDmg B s t spend' = 0 := by
          unfold multiExileSpendDmg
          exact sum_eq_zero fun x _ => by have := Nat.eq_zero_of_le_zero (h0 x); simp [this]
        omega
      have hG' : nonExileGroupOK B s t spend' := by
        obtain ⟨_, hnd, hkt, hspec, _⟩ := hG
        refine ⟨hne', hnd, hkt, ?_, hsum'⟩
        intro u hu
        by_cases huv : u = v
        · subst huv
          obtain ⟨h1, h2, h3, h4⟩ := hspec u hv
          exact ⟨h1, h2, by simp only [spend', Function.update_self]; omega, h4⟩
        · simp only [spend', Function.update_of_ne huv] at hu ⊢
          exact hspec u hu
      obtain ⟨spend0, hle0, hok0, hm0⟩ := ih (∑ u : U, spend' u) htot hG' rfl
      refine ⟨spend0, fun u => le_trans (hle0 u) ?_, hok0, hm0⟩
      by_cases huv : u = v
      · subst huv; simp [spend']
      · simp [spend', Function.update_of_ne huv]

theorem multiExileBetter_spend (B : MultiExileBoard U E H) {s : MultiExileSt U E H} {t : E}
    {spend0 spend : U → ℕ} (hle : ∀ u, spend0 u ≤ spend u) (h0 : nonExileGroupOK B s t spend0) :
    MultiExileBetter (multiExileGroupApply B s t spend0) (multiExileGroupApply B s t spend) := by
  have hdle : multiExileSpendDmg B s t spend0 ≤ multiExileSpendDmg B s t spend :=
    sum_le_sum fun u _ => Nat.mul_le_mul_right _ (hle u)
  have k0 : B.hp t ≤ s.acc t + multiExileSpendDmg B s t spend0 := h0.2.2.2.2
  have k1 : B.hp t ≤ s.acc t + multiExileSpendDmg B s t spend := by omega
  refine ⟨by simp [multiExileGroupApply, k0, k1], rfl, fun _ _ => Iff.rfl, ?_,
    fun u _ => Nat.sub_le_sub_left (hle u) _, ?_⟩
  · intro u _ ha'
    simp only [multiExileGroupApply, mem_union, mem_filter, mem_univ, true_and] at ha' ⊢
    rcases ha' with h1 | h2
    · exact Or.inl h1
    · exact Or.inr (lt_of_lt_of_le h2 (hle u))
  · intro x hx
    simp only [multiExileGroupApply, k0, ite_true] at hx ⊢
    have hxt : x ≠ t := by rintro rfl; simp at hx
    simp [Function.update_of_ne hxt]

/-- An alive target `t` is *independent* in state `s` (even when `pending ≠ ∅` and active combat exiles
remain!) if every unit capable of damaging `t` from any hex is a non-exiled unit already positioned at its
final declared destination (so no pending mover and no combat exile can hit `t`). -/
def IndependentTarget (B : MultiExileBoard U E H) (s : MultiExileSt U E H) (t : E) : Prop :=
  t ∉ s.dead ∧ B.kill t = true ∧
  ∀ u h, 0 < B.hitDmg u h t →
    (B.dest u).isSome ∧ s.pos u = B.dest u ∧
    (∀ d, B.dest u = some d → d ≠ B.orig u → u ∈ s.moved)

private theorem independentTarget_step_ne_dead (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    {t : E} (hind : IndependentTarget B s t) {a : MultiExileAct U E H}
    (ha : multiExileEnabled B s a) (hnd : t ∉ (multiExileApply B s a).dead) :
    IndependentTarget B (multiExileApply B s a) t := by
  refine ⟨hnd, hind.2.1, fun u h hdmg => ?_⟩
  obtain ⟨hdest, hpos, hmv⟩ := hind.2.2 u h hdmg
  cases a with
  | move w x =>
    have hwu : w ≠ u := by
      rintro rfl
      obtain ⟨⟨c, hpw, hne⟩, _, _, _, _, hwdest⟩ := ha
      cases hdw : B.dest w with
      | none => simp [hdw] at hdest
      | some d =>
        have hxd : x = d := hwdest d hdw
        rw [hdw, hpw, Option.some.injEq] at hpos
        exact hne (hxd.trans hpos.symm)
    exact ⟨hdest, by simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos],
      fun d hd hne => by simp [multiExileApply, hmv d hd hne]⟩
  | atk w e => exact ⟨hdest, hpos, hmv⟩
  | exile w =>
    have hwu : w ≠ u := by rintro rfl; simp [ha.2.2.1] at hdest
    exact ⟨hdest, by simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos], hmv⟩

private theorem extract_independent_target_spend (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) (hnn : NoNecroTargetM B)
    {s : MultiExileSt U E H} (hval : ValidMultiSt B s)
    {t : E} (hind : IndependentTarget B s t)
    (hr : MultiExileReach B s) :
    ∃ spend, nonExileGroupOK B s t spend ∧
      MultiExileReach B (multiExileGroupApply B s t spend) := by
  induction hr with
  | @done s hg =>
    rcases hg with ⟨e, he, hnec⟩ | ⟨_, hkill⟩
    · have hke : B.kill e = true := by simpa [killedSetM] using hval.dead_sub he
      have := hnn e hke
      simp [this] at hnec
    · exact absurd (hkill t hind.2.1) hind.1
  | @step s a ha hr_next ih =>
    have hval1 := validMultiSt_step B hval ha
    cases a with
    | atk u e =>
      have ha' := ha
      obtain ⟨h, hpos, hcap, hmv, hend, hekill, hdmg⟩ := ha'
      by_cases het : e = t
      · subst het
        by_cases hkill_now : B.hp e ≤ s.acc e + B.hitDmg u h e
        · -- `u`'s single blow already kills `e`!
          let sp : U → ℕ := Function.update (fun _ => 0) u 1
          have hsp_dmg : multiExileSpendDmg B s e sp = B.hitDmg u h e := by
            unfold multiExileSpendDmg sp
            rw [← add_sum_erase univ _ (mem_univ u)]
            have h0 : ∑ x ∈ univ.erase u, Function.update (fun _ => 0) u 1 x * posHitDmg B s x e = 0 :=
              sum_eq_zero fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
            rw [h0]; simp [posHitDmg, hpos]
          refine ⟨sp, ⟨⟨u, by simp [sp]⟩, hend, hekill, ?_, by omega⟩, ?_⟩
          · intro x hx
            by_cases hxu : x = u
            · subst hxu
              exact ⟨(hind.2.2 x h hdmg).1, ⟨h, hpos, hdmg⟩, by simp [sp]; exact hcap, hmv⟩
            · simp [sp, Function.update_of_ne hxu] at hx
          · convert hr_next using 1
            refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
            · simp [multiExileGroupApply, multiExileApply, hpos, hsp_dmg]
            · ext x; simp only [multiExileGroupApply, multiExileApply, mem_union, mem_insert,
                mem_filter, mem_univ, true_and]
              by_cases hxu : x = u
              · subst hxu; simp [sp]
              · simp [sp, hxu]
            · funext x
              by_cases hxu : x = u
              · subst hxu; simp [multiExileGroupApply, multiExileApply, sp]
              · simp [multiExileGroupApply, multiExileApply, sp, Function.update_of_ne hxu]
            · simp [multiExileGroupApply, multiExileApply, hpos, hsp_dmg]
        · -- `e` survives `u`'s blow; recurse and add `u` to the extracted spend!
          have hnd1 : e ∉ (multiExileApply B s (.atk u e)).dead := by
            simp [multiExileApply, hpos, hkill_now, hend]
          have hind1 := independentTarget_step_ne_dead B hind ha hnd1
          obtain ⟨sp1, hok1, hr1⟩ := ih hval1 hind1
          let sp : U → ℕ := Function.update sp1 u (sp1 u + 1)
          have hpos_eq : (multiExileApply B s (.atk u e)).pos = s.pos := rfl
          have hsd1 : multiExileSpendDmg B (multiExileApply B s (.atk u e)) e sp1 =
              multiExileSpendDmg B s e sp1 := by simp [multiExileSpendDmg, posHitDmg, hpos_eq]
          have hsd_add := multiExileSpendDmg_update_add B s (t := e) (spend := sp1) (v := u)
          have hpd : posHitDmg B s u e = B.hitDmg u h e := by simp [posHitDmg, hpos]
          have hsum1 := hok1.2.2.2.2
          rw [hsd1] at hsum1
          simp only [multiExileApply, hpos, Function.update_self] at hsum1
          have hsp_eq : multiExileSpendDmg B s e sp = multiExileSpendDmg B s e sp1 + B.hitDmg u h e := by
            dsimp only [sp]; rw [hsd_add, hpd]
          refine ⟨sp, ⟨⟨u, by simp [sp]⟩, hend, hekill, ?_, by omega⟩, ?_⟩
          · intro x hx
            by_cases hxu : x = u
            · subst hxu
              have hle1 : sp1 x ≤ s.remCap x - 1 := by
                by_cases h0 : 0 < sp1 x
                · have := (hok1.2.2.2.1 x h0).2.2.1
                  simpa [multiExileApply] using this
                · omega
              exact ⟨(hind.2.2 x h hdmg).1, ⟨h, hpos, hdmg⟩, by simp [sp]; omega, hmv⟩
            · simp only [sp, Function.update_of_ne hxu] at hx ⊢
              obtain ⟨h1, h2, h3, h4⟩ := hok1.2.2.2.1 x hx
              exact ⟨h1, h2, by simpa [multiExileApply, Function.update_of_ne hxu] using h3, h4⟩
          · convert hr1 using 1
            refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
            · simp only [multiExileGroupApply]
              rw [hsd1]
              simp only [multiExileApply, hpos, hkill_now, ite_false, Function.update_self]
              have heq : s.acc e + multiExileSpendDmg B s e sp =
                  s.acc e + B.hitDmg u h e + multiExileSpendDmg B s e sp1 := by omega
              rw [heq]
            · ext x
              simp only [multiExileGroupApply, multiExileApply, mem_union, mem_insert,
                mem_filter, mem_univ, true_and]
              by_cases hxu : x = u
              · subst hxu; simp [sp]
              · simp [sp, hxu]
            · funext x
              by_cases hxu : x = u
              · subst hxu; simp only [multiExileGroupApply, multiExileApply, sp, Function.update_self]; omega
              · simp [multiExileGroupApply, multiExileApply, sp, Function.update_of_ne hxu]
            · simp only [multiExileGroupApply]
              rw [hsd1]
              simp only [multiExileApply, hpos, Function.update_self, Function.update_idem]
              have heq : s.acc e + multiExileSpendDmg B s e sp =
                  s.acc e + B.hitDmg u h e + multiExileSpendDmg B s e sp1 := by omega
              rw [heq]
      · -- Attack on a different target `e ≠ t`: pull `t`'s spend BEFORE `.atk u e`!
        have hnd1 : t ∉ (multiExileApply B s (.atk u e)).dead := by
          simp only [multiExileApply]; split_ifs <;> simp [Ne.symm het, hind.1]
        have hind1 := independentTarget_step_ne_dead B hind ha hnd1
        obtain ⟨sp, hok1, hr1⟩ := ih hval1 hind1
        have hsd_eq : multiExileSpendDmg B (multiExileApply B s (.atk u e)) t sp =
            multiExileSpendDmg B s t sp := rfl
        have hacc_t : (multiExileApply B s (.atk u e)).acc t = s.acc t := by
          simp [multiExileApply, Function.update_of_ne (Ne.symm het)]
        have hok_s : nonExileGroupOK B s t sp := by
          obtain ⟨hne, _, _, hspec1, hsum1⟩ := hok1
          refine ⟨hne, hind.1, hind.2.1, fun x hx => ?_, by rw [hacc_t, hsd_eq] at hsum1; exact hsum1⟩
          obtain ⟨h1, h2, h3, h4⟩ := hspec1 x hx
          refine ⟨h1, h2, ?_, h4⟩
          by_cases hxu : x = u
          · subst hxu; simp only [multiExileApply, Function.update_self] at h3; omega
          · simpa [multiExileApply, Function.update_of_ne hxu] using h3
        refine ⟨sp, hok_s, ?_⟩
        have hcap_rem : 0 < s.remCap u - sp u := by
          by_cases h0 : 0 < sp u
          · have h3 := (hok1.2.2.2.1 u h0).2.2.1
            simp only [multiExileApply, Function.update_self] at h3
            omega
          · omega
        have hatk_en : multiExileEnabled B (multiExileGroupApply B s t sp) (.atk u e) :=
          ⟨h, hpos, hcap_rem, hmv,
            by simp only [multiExileGroupApply]; split_ifs <;> simp [het, hend],
            hekill, hdmg⟩
        refine .step (.atk u e) hatk_en ?_
        convert hr1 using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · simp only [multiExileGroupApply]
          rw [hsd_eq, hacc_t]
          simp only [multiExileApply, hpos, Function.update_of_ne het]
          have hk_t : B.hp t ≤ s.acc t + multiExileSpendDmg B s t sp := hok_s.2.2.2.2
          simp only [hk_t, ite_true]
          split_ifs <;> simp [insert_comm]
        · ext x; simp [multiExileApply, multiExileGroupApply, mem_union, mem_insert]
        · funext x
          by_cases hxu : x = u
          · subst hxu; simp only [multiExileApply, multiExileGroupApply, Function.update_self]; omega
          · simp [multiExileApply, multiExileGroupApply, Function.update_of_ne hxu]
        · simp only [multiExileGroupApply]
          rw [hsd_eq, hacc_t]
          simp only [multiExileApply, hpos, Function.update_of_ne het]
          exact (Function.update_comm het _ _ _).symm
    | move w x =>
      have ha' := ha
      obtain ⟨⟨c, hwpos, hxc⟩, hwnm, hwna, hwreach, hxempty, hwdest⟩ := ha'
      have hind1 := independentTarget_step_ne_dead B hind ha hind.1
      obtain ⟨sp, hok1, hr1⟩ := ih hval1 hind1
      -- `w` cannot have `0 < sp w` because `w` is a pending mover (not yet at `dest w`)!
      have hsp_w : sp w = 0 := by
        by_contra hne0
        have hpos_w : 0 < sp w := Nat.pos_of_ne_zero hne0
        obtain ⟨_, ⟨hwx, _, hwdmg⟩, _, _⟩ := hok1.2.2.2.1 w hpos_w
        obtain ⟨hwdest_some, hwpos_eq, _⟩ := hind.2.2 w hwx hwdmg
        cases hdw : B.dest w with
        | none => simp [hdw] at hwdest_some
        | some d =>
          have hxd : x = d := hwdest d hdw
          rw [hdw, hwpos, Option.some.injEq] at hwpos_eq
          exact hxc (hxd.trans hwpos_eq.symm)
      have hsd_eq : multiExileSpendDmg B (multiExileApply B s (.move w x)) t sp =
          multiExileSpendDmg B s t sp := by
        unfold multiExileSpendDmg
        refine sum_congr rfl fun u _ => ?_
        by_cases huw : u = w
        · subst huw; simp [hsp_w]
        · simp [posHitDmg, multiExileApply, Function.update_of_ne huw]
      have hok_s : nonExileGroupOK B s t sp := by
        obtain ⟨hne, _, _, hspec1, hsum1⟩ := hok1
        refine ⟨hne, hind.1, hind.2.1, fun u hu => ?_, hsd_eq ▸ hsum1⟩
        have huw : u ≠ w := by rintro rfl; omega
        obtain ⟨h1, ⟨huhex, hupos, hudmg⟩, h3, h4⟩ := hspec1 u hu
        refine ⟨h1, ⟨huhex, by simpa [multiExileApply, Function.update_of_ne huw] using hupos, hudmg⟩,
          h3, fun d hd hne' => (hind.2.2 u huhex hudmg).2.2 d hd hne'⟩
      refine ⟨sp, hok_s, ?_⟩
      have hmv_en : multiExileEnabled B (multiExileGroupApply B s t sp) (.move w x) := by
        refine ⟨⟨c, hwpos, hxc⟩, hwnm, ?_, ?_, hxempty, hwdest⟩
        · simp [multiExileGroupApply, hwna, hsp_w]
        · exact hwf.reachMono w x s.dead _ (by simp only [multiExileGroupApply]; split_ifs <;> simp [subset_insert]) hwreach
      refine .step (.move w x) hmv_en ?_
      convert hr1 using 1
      refine MultiExileSt.ext rfl ?_ rfl rfl rfl ?_
      · simp only [multiExileGroupApply]; rw [hsd_eq]; rfl
      · simp only [multiExileGroupApply]; rw [hsd_eq]; rfl
    | exile w =>
      have ha' := ha
      obtain ⟨hall, hnec, hdw, hsome⟩ := ha'
      have hind1 := independentTarget_step_ne_dead B hind ha hind.1
      obtain ⟨sp, hok1, hr1⟩ := ih hval1 hind1
      have hsp_w : sp w = 0 := by
        by_contra hne0
        have hpos_w : 0 < sp w := Nat.pos_of_ne_zero hne0
        have hdest_some := (hok1.2.2.2.1 w hpos_w).1
        simp [hdw] at hdest_some
      have hsd_eq : multiExileSpendDmg B (multiExileApply B s (.exile w)) t sp =
          multiExileSpendDmg B s t sp := by
        unfold multiExileSpendDmg
        refine sum_congr rfl fun u _ => ?_
        by_cases huw : u = w
        · subst huw; simp [hsp_w]
        · simp [posHitDmg, multiExileApply, Function.update_of_ne huw]
      have hok_s : nonExileGroupOK B s t sp := by
        obtain ⟨hne, _, _, hspec1, hsum1⟩ := hok1
        refine ⟨hne, hind.1, hind.2.1, fun u hu => ?_, hsd_eq ▸ hsum1⟩
        have huw : u ≠ w := by rintro rfl; omega
        obtain ⟨h1, ⟨huhex, hupos, hudmg⟩, h3, h4⟩ := hspec1 u hu
        exact ⟨h1, ⟨huhex, by simpa [multiExileApply, Function.update_of_ne huw] using hupos, hudmg⟩, h3, h4⟩
      refine ⟨sp, hok_s, ?_⟩
      have hex_en : multiExileEnabled B (multiExileGroupApply B s t sp) (.exile w) :=
        ⟨hall, hnec, hdw, hsome⟩
      refine .step (.exile w) hex_en ?_
      convert hr1 using 1
      refine MultiExileSt.ext rfl ?_ rfl rfl rfl ?_
      · simp only [multiExileGroupApply]; rw [hsd_eq]; rfl
      · simp only [multiExileGroupApply]; rw [hsd_eq]; rfl

/-- **Theorem 4 (`independent_target_mrv_commutes`)**:
Even when `pending ≠ ∅` and combat exiles remain, any alive declared target `t` whose eligible attackers
use no pending mover and no combat exile (`IndependentTarget B s t`) can be forced immediately via a
minimal killing group preserving realizability (`↔`)! -/
theorem independent_target_mrv_commutes (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) (hnn : NoNecroTargetM B)
    {s : MultiExileSt U E H} (hval : ValidMultiSt B s)
    {t : E} (hind : IndependentTarget B s t) :
    MultiExileReach B s ↔
    ∃ spend, nonExileGroupOK B s t spend ∧ minimalSpendM B s t spend ∧
      MultiExileReach B (multiExileGroupApply B s t spend) := by
  constructor
  · intro hr
    obtain ⟨spend, hok, hr1⟩ := extract_independent_target_spend B hwf hnn hval hind hr
    obtain ⟨spend0, hle, hok0, hmin0⟩ := exists_minimalSpendM B hok (hval.acc_lt_hp t hind.1)
    exact ⟨spend0, hok0, hmin0,
      multiExileReach_of_better B (multiExileBetter_spend B hle hok0) hr1⟩
  · rintro ⟨spend, hok, _, hr1⟩
    exact multiExileReach_of_nonExileGroup B hok hr1

/-! ## Part 5: Reserved-Hex Deferral + Cover-Signature + Leading-Blow DP (`reserved_close_dp_complete`) -/

/-- Simulation relation for uncontested close on `MultiExileBoard`. -/
private structure AheadAfterMoveM (B : MultiExileBoard U E H) (v : U) (h : H)
    (s s' : MultiExileSt U E H) : Prop where
  dead : s'.dead = s.dead
  acc : s'.acc = s.acc
  remCap_v : s'.remCap v = s.remCap v
  attacked_v : v ∈ s'.attacked ↔ v ∈ s.attacked
  dest_v : B.dest v = some h
  v_at_h : s'.pos v = some h
  v_moved : v ∈ s'.moved
  v_rel : (s.pos v = some h ∧ v ∈ s.moved) ∨ (v ∉ s.moved ∧ ∃ c, s.pos v = some c ∧ c ≠ h)
  other : ∀ u, u ≠ v →
    (s'.pos u = s.pos u ∧
      ((s.pos u).isSome →
        (u ∈ s'.moved ↔ u ∈ s.moved) ∧
        (u ∈ s'.attacked ↔ u ∈ s.attacked) ∧
        s'.remCap u = s.remCap u)) ∨
    (B.dest u = none ∧ s.pos u = some h ∧ u ∈ s.moved ∧ s'.pos u = none ∧
      (s.remCap u = 0 ∨ ∀ t ∈ killedSetM B \ s.dead, B.hitDmg u h t = 0))

private theorem aheadAfterMoveM_empty_ne (B : MultiExileBoard U E H) {v : U} {h : H}
    {s s' : MultiExileSt U E H} (hsim : AheadAfterMoveM B v h s s')
    {x : H} (hne : x ≠ h) (hempty : ∀ w, s.pos w ≠ some x) :
    ∀ w, s'.pos w ≠ some x := by
  intro w hw
  by_cases hwv : w = v
  · subst hwv; rw [hsim.v_at_h, Option.some.injEq] at hw; exact hne hw.symm
  · rcases hsim.other w hwv with ⟨hp, _⟩ | ⟨_, _, _, hnone, _⟩
    · exact hempty w (hp ▸ hw)
    · rw [hnone] at hw; cases hw

private theorem multiExileReach_of_aheadAfterMoveM (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) {v : U} {h : H} {s s' : MultiExileSt U E H}
    (hr : MultiExileReach B s) (hval : ValidMultiSt B s)
    (hnotR : h ∉ reservedRelayHexesM B s)
    (hsim : AheadAfterMoveM B v h s s') : MultiExileReach B s' := by
  induction hr generalizing s' with
  | @done s hg =>
    refine .done ?_
    rcases hg with ⟨e, he, hne⟩ | ⟨hpos, hkill⟩
    · exact Or.inl ⟨e, hsim.dead ▸ he, hne⟩
    · refine Or.inr ⟨fun u => ?_, fun e he => hsim.dead ▸ hkill e he⟩
      by_cases huv : u = v
      · subst huv; rw [hsim.v_at_h, hsim.dest_v]
      · rcases hsim.other u huv with ⟨hp, _⟩ | ⟨hd, _, _, hn, _⟩
        · rw [hp, hpos u]
        · rw [hn, hd]
  | @step s a ha _ ih =>
    have hval1 := validMultiSt_step B hval ha
    have hnotR1 : h ∉ reservedRelayHexesM B (multiExileApply B s a) :=
      fun hm => hnotR (reservedRelayHexesM_step_subset B ha hm)
    cases a with
    | move w x =>
      obtain ⟨⟨c, hwpos, hxc⟩, hwnm, hwna, hwreach, hxempty, hwdest⟩ := ha
      by_cases hwv : w = v
      · subst w
        have hxh : x = h := hwdest h hsim.dest_v
        subst x
        refine ih hval1 hnotR1 ⟨hsim.dead, hsim.acc, hsim.remCap_v, hsim.attacked_v,
          hsim.dest_v, hsim.v_at_h, hsim.v_moved,
          Or.inl ⟨by simp [multiExileApply], by simp [multiExileApply]⟩, ?_⟩
        intro u huv
        rcases hsim.other u huv with ⟨hp, hrest⟩ | ⟨hd, hp, hm, hn, h0⟩
        · left
          refine ⟨by simp [multiExileApply, Function.update_of_ne huv, hp], fun hsome => ?_⟩
          simp only [multiExileApply, Function.update_of_ne huv] at hsome
          obtain ⟨hm, ha', hrc⟩ := hrest hsome
          exact ⟨by simp [multiExileApply, huv, hm], ha', hrc⟩
        · right
          exact ⟨hd, by simp [multiExileApply, Function.update_of_ne huv, hp],
            by simp [multiExileApply, hm], hn, h0⟩
      · by_cases hxh : x = h
        · subst x
          have hw_exile : B.dest w = none := by
            cases hdw : B.dest w with
            | none => rfl
            | some d =>
              have hdh : h = d := hwdest d hdw
              subst d
              exact absurd (hwf.destInj w v h hdw hsim.dest_v) hwv
          have hw_pos' : s'.pos w = some c := by
            rcases hsim.other w hwv with ⟨hp, _⟩ | ⟨_, _, hwm, _, _⟩
            · rw [hp, hwpos]
            · exact absurd hwm hwnm
          have hw_inert : s.remCap w = 0 ∨ ∀ t ∈ killedSetM B \ s.dead, B.hitDmg w h t = 0 := by
            by_cases hcap0 : s.remCap w = 0
            · exact Or.inl hcap0
            · right
              intro t ht
              by_contra hne0
              have hdmg_pos : 0 < B.hitDmg w h t := Nat.pos_of_ne_zero hne0
              apply hnotR
              simp only [reservedRelayHexesM, mem_biUnion, mem_filter, mem_univ, true_and,
                activeCombatExilesM]
              exact ⟨w, ⟨hw_exile, by simp [hwpos], hwnm, hwna, Nat.pos_of_ne_zero hcap0⟩,
                hwf.reachMono w h s.dead (killedSetM B) hval.dead_sub hwreach, t, ht, hdmg_pos⟩
          have hleg := hwf.legalExile w hw_exile
          have hex_en : multiExileEnabled B s' (.exile w) :=
            ⟨hleg.1, hleg.2, hw_exile, by simp [hw_pos']⟩
          refine .step (.exile w) hex_en (ih hval1 hnotR1 ?_)
          refine ⟨hsim.dead, hsim.acc, hsim.remCap_v, hsim.attacked_v, hsim.dest_v,
            by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
            hsim.v_moved, ?_, ?_⟩
          · rcases hsim.v_rel with ⟨hp, hm⟩ | ⟨hnm, c', hp, hne'⟩
            · exact Or.inl ⟨by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hp],
                by simp [multiExileApply, hm]⟩
            · exact Or.inr ⟨by simp [multiExileApply, Ne.symm hwv, hnm], c',
                by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hp], hne'⟩
          · intro u huv
            by_cases huw : u = w
            · subst huw
              right
              exact ⟨hw_exile, by simp [multiExileApply], by simp [multiExileApply],
                by simp [multiExileApply], hw_inert⟩
            · rcases hsim.other u huv with ⟨hp, hrest⟩ | ⟨hd, hp, hm, hn, h0⟩
              · left
                refine ⟨by simp [multiExileApply, Function.update_of_ne huw, hp], fun hsome => ?_⟩
                simp only [multiExileApply, Function.update_of_ne huw] at hsome
                obtain ⟨hm, ha', hrc⟩ := hrest hsome
                exact ⟨by simp [multiExileApply, huw, hm], ha', hrc⟩
              · right
                exact ⟨hd, by simp [multiExileApply, Function.update_of_ne huw, hp],
                  by simp [multiExileApply, hm],
                  by simp [multiExileApply, Function.update_of_ne huw, hn], h0⟩
        · -- `w ≠ v`, `x ≠ h`
          have hw_br1 : s'.pos w = some c ∧ w ∉ s'.moved ∧ w ∉ s'.attacked := by
            rcases hsim.other w hwv with ⟨hp, hrest⟩ | ⟨_, _, hwm, _, _⟩
            · obtain ⟨hm, ha', _⟩ := hrest (by simp [hwpos])
              exact ⟨hp.trans hwpos, fun hm' => hwnm (hm.1 hm'), fun ha'' => hwna (ha'.1 ha'')⟩
            · exact absurd hwm hwnm
          have hmv_en : multiExileEnabled B s' (.move w x) :=
            ⟨⟨c, hw_br1.1, hxc⟩, hw_br1.2.1, hw_br1.2.2, hsim.dead ▸ hwreach,
              aheadAfterMoveM_empty_ne B hsim hxh hxempty, hwdest⟩
          refine .step (.move w x) hmv_en (ih hval1 hnotR1 ?_)
          refine ⟨hsim.dead, hsim.acc, hsim.remCap_v, hsim.attacked_v, hsim.dest_v,
            by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
            by simp [multiExileApply, hsim.v_moved], ?_, ?_⟩
          · rcases hsim.v_rel with ⟨hp, hm⟩ | ⟨hnm, c', hp, hne'⟩
            · exact Or.inl ⟨by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hp],
                by simp [multiExileApply, hm]⟩
            · exact Or.inr ⟨by simp [multiExileApply, Ne.symm hwv, hnm], c',
                by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hp], hne'⟩
          · intro u huv
            by_cases huw : u = w
            · subst huw
              left
              rcases hsim.other u huv with ⟨_, hrest⟩ | ⟨_, _, hwm, _, _⟩
              · obtain ⟨_, ha', hrc⟩ := hrest (by simp [hwpos])
                exact ⟨by simp [multiExileApply], fun _ => ⟨by simp [multiExileApply], ha', hrc⟩⟩
              · exact absurd hwm hwnm
            · rcases hsim.other u huv with ⟨hp, hrest⟩ | ⟨hd, hp, hm, hn, h0⟩
              · left
                refine ⟨by simp [multiExileApply, Function.update_of_ne huw, hp], fun hsome => ?_⟩
                simp only [multiExileApply, Function.update_of_ne huw] at hsome
                obtain ⟨hm, ha', hrc⟩ := hrest hsome
                exact ⟨by simp [multiExileApply, huw, hm], ha', hrc⟩
              · right
                exact ⟨hd, by simp [multiExileApply, Function.update_of_ne huw, hp],
                  by simp [multiExileApply, hm],
                  by simp [multiExileApply, Function.update_of_ne huw, hn], h0⟩
    | atk w e =>
      obtain ⟨hwx, hwpos, hwcap, hwm, hend, hekill, hwdmg⟩ := ha
      have hw_ok : s'.pos w = some hwx ∧ s'.remCap w = s.remCap w ∧
          (∀ d, B.dest w = some d → d ≠ B.orig w → w ∈ s'.moved) := by
        by_cases hwv : w = v
        · subst w
          rcases hsim.v_rel with ⟨hp, _⟩ | ⟨hnm, c, hp, hne'⟩
          · rw [hp] at hwpos; cases hwpos
            exact ⟨hsim.v_at_h, hsim.remCap_v, fun _ _ _ => hsim.v_moved⟩
          · have hc : c = B.orig v := by
              have h0 := hval.unmoved_at_orig v hnm (by simp [hp])
              rw [hp, Option.some.injEq] at h0; exact h0
            exact absurd (hwm h hsim.dest_v (hc ▸ hne'.symm)) hnm
        · rcases hsim.other w hwv with ⟨hp, hrest⟩ | ⟨_, hp, _, _, h0⟩
          · obtain ⟨hm, _, hrc⟩ := hrest (by simp [hwpos])
            exact ⟨hp.trans hwpos, hrc, fun d hd hne => hm.2 (hwm d hd hne)⟩
          · rw [hp] at hwpos; cases hwpos
            rcases h0 with hcap0 | hzero
            · omega
            · have hz := hzero e (mem_sdiff.2 ⟨by simp [killedSetM, hekill], hend⟩)
              omega
      have hatk_en : multiExileEnabled B s' (.atk w e) :=
        ⟨hwx, hw_ok.1, hw_ok.2.1 ▸ hwcap, hw_ok.2.2, hsim.dead ▸ hend, hekill, hwdmg⟩
      refine .step (.atk w e) hatk_en (ih hval1 hnotR1 ?_)
      have hpos_eq : s'.pos w = s.pos w := hw_ok.1.trans hwpos.symm
      refine ⟨by simp [multiExileApply, hpos_eq, hsim.acc, hsim.dead],
        by simp [multiExileApply, hpos_eq, hsim.acc],
        by
          by_cases hvw : v = w
          · subst hvw; simp [multiExileApply, hsim.remCap_v]
          · simp [multiExileApply, Function.update_of_ne hvw, hsim.remCap_v],
        by
          simp only [multiExileApply, mem_insert, hsim.attacked_v],
        hsim.dest_v, hsim.v_at_h, hsim.v_moved, hsim.v_rel, ?_⟩
      intro u huv
      rcases hsim.other u huv with ⟨hp, hrest⟩ | ⟨hd, hp, hm, hn, h0⟩
      · left
        refine ⟨hp, fun hsome => ?_⟩
        obtain ⟨hm, ha', hrc⟩ := hrest hsome
        refine ⟨hm, by simp [multiExileApply, ha'], ?_⟩
        by_cases huw : u = w
        · subst huw; simp [multiExileApply, hrc]
        · simp [multiExileApply, Function.update_of_ne huw, hrc]
      · right
        have huw : u ≠ w := by
          rintro rfl
          rcases h0 with hcap0 | hzero
          · omega
          · rw [hp] at hwpos; cases hwpos
            have hz := hzero e (mem_sdiff.2 ⟨by simp [killedSetM, hekill], hend⟩)
            omega
        refine ⟨hd, hp, hm, hn, ?_⟩
        rcases h0 with hcap0 | hzero
        · exact Or.inl (by simp [multiExileApply, Function.update_of_ne huw, hcap0])
        · right
          intro t ht
          rw [mem_sdiff] at ht
          apply hzero t (mem_sdiff.2 ⟨ht.1, fun htd => ht.2 ?_⟩)
          simp only [multiExileApply]; split_ifs
          · exact mem_insert_of_mem htd
          · exact htd
    | exile w =>
      obtain ⟨hall, hnec, hdest, hsome⟩ := ha
      have hwv : w ≠ v := by rintro rfl; simp [hsim.dest_v] at hdest
      rcases hsim.other w hwv with ⟨hp, _⟩ | ⟨_, _, _, hnone, _⟩
      · have hex_en : multiExileEnabled B s' (.exile w) := ⟨hall, hnec, hdest, hp ▸ hsome⟩
        refine .step (.exile w) hex_en (ih hval1 hnotR1 ?_)
        refine ⟨hsim.dead, hsim.acc, hsim.remCap_v, hsim.attacked_v, hsim.dest_v,
          by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hsim.v_at_h],
          hsim.v_moved, ?_, ?_⟩
        · rcases hsim.v_rel with ⟨hpv, hm⟩ | ⟨hnm, c', hpv, hne'⟩
          · exact Or.inl ⟨by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hpv], hm⟩
          · exact Or.inr ⟨hnm, c', by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hpv], hne'⟩
        · intro u huv
          by_cases huw : u = w
          · subst huw; left; exact ⟨by simp [multiExileApply], fun hs => by simp [multiExileApply] at hs⟩
          · rcases hsim.other u huv with ⟨hpu, hrest⟩ | ⟨hd, hpu, hm, hn, h0⟩
            · left
              refine ⟨by simp [multiExileApply, Function.update_of_ne huw, hpu], fun hs => ?_⟩
              simp only [multiExileApply, Function.update_of_ne huw] at hs
              exact hrest hs
            · right
              exact ⟨hd, by simp [multiExileApply, Function.update_of_ne huw, hpu], hm,
                by simp [multiExileApply, Function.update_of_ne huw, hn], h0⟩
      · refine ih hval1 hnotR1 ⟨hsim.dead, hsim.acc, hsim.remCap_v, hsim.attacked_v,
          hsim.dest_v, hsim.v_at_h, hsim.v_moved, ?_, ?_⟩
        · rcases hsim.v_rel with ⟨hpv, hm⟩ | ⟨hnm, c', hpv, hne'⟩
          · exact Or.inl ⟨by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hpv], hm⟩
          · exact Or.inr ⟨hnm, c', by simp [multiExileApply, Function.update_of_ne (Ne.symm hwv), hpv], hne'⟩
        · intro u huv
          by_cases huw : u = w
          · subst huw; left; exact ⟨by simp [multiExileApply, hnone], fun hs => by simp [multiExileApply] at hs⟩
          · rcases hsim.other u huv with ⟨hpu, hrest⟩ | ⟨hd, hpu, hm, hn, h0⟩
            · left
              refine ⟨by simp [multiExileApply, Function.update_of_ne huw, hpu], fun hs => ?_⟩
              simp only [multiExileApply, Function.update_of_ne huw] at hs
              exact hrest hs
            · right
              exact ⟨hd, by simp [multiExileApply, Function.update_of_ne huw, hpu], hm, hn, h0⟩

theorem uncontested_close_commutes_multi (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) {s : MultiExileSt U E H} (hval : ValidMultiSt B s)
    {v : U} {h : H} (hdest : B.dest v = some h)
    (hen : multiExileEnabled B s (.move v h))
    (hnotR : h ∉ reservedRelayHexesM B s) :
    MultiExileReach B s ↔ MultiExileReach B (multiExileApply B s (.move v h)) := by
  constructor
  · intro hr
    obtain ⟨⟨c, hpos, hne⟩, hnm, _, _, _, _⟩ := hen
    refine multiExileReach_of_aheadAfterMoveM B hwf (v := v) (h := h) hr hval hnotR ?_
    refine ⟨rfl, rfl, rfl, Iff.rfl, hdest, by simp [multiExileApply], by simp [multiExileApply],
      Or.inr ⟨hnm, c, hpos, hne.symm⟩, fun u huv => Or.inl ?_⟩
    exact ⟨by simp [multiExileApply, Function.update_of_ne huv],
      fun _ => ⟨by simp [multiExileApply, huv], Iff.rfl, rfl⟩⟩
  · intro hr'
    exact .step (.move v h) hen hr'

/-! ### Cover Signatures & Atomic Multi-Target Combat-Exile Bursts -/

/-- Cover signature of hex `h` for combat exile `u` in state `s`: the damage profile over all
currently alive declared targets `killedSetM B \ s.dead`. -/
def coverSig (B : MultiExileBoard U E H) (s : MultiExileSt U E H) (u : U) (h : H) : E → ℕ :=
  fun e => if e ∈ killedSetM B \ s.dead then B.hitDmg u h e else 0

/-- A cover-signature relay picker selects at most ONE canonical currently empty reachable relay hex `h`
per distinct cover signature `sig` (whenever at least one such hex exists). -/
def ValidSigPicker (B : MultiExileBoard U E H)
    (sigPick : U → MultiExileSt U E H → (E → ℕ) → Option H) : Prop :=
  ∀ u s sig,
    (∀ h, sigPick u s sig = some h →
      (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      B.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      coverSig B s u h = sig) ∧
    ((∃ h, (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      B.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      coverSig B s u h = sig) →
      (sigPick u s sig).isSome)

/-- Every `MultiExileBoard` admits a canonical valid cover-signature picker. -/
noncomputable def canonicalSigPicker (B : MultiExileBoard U E H) :
    U → MultiExileSt U E H → (E → ℕ) → Option H :=
  fun u s sig =>
    let P : H → Prop := fun h =>
      (∃ c, s.pos u = some c ∧ h ≠ c) ∧
      B.reach u h s.dead = true ∧
      (∀ w, s.pos w ≠ some h) ∧
      coverSig B s u h = sig
    if h : ∃ x, P x then some h.choose else none

theorem canonicalSigPicker_valid (B : MultiExileBoard U E H) :
    ValidSigPicker B (canonicalSigPicker B) := by
  intro u s sig
  unfold canonicalSigPicker
  dsimp only
  split_ifs with hex
  · refine ⟨fun h hh => ?_, fun _ => rfl⟩
    cases hh
    exact hex.choose_spec
  · refine ⟨fun h hh => (by cases hh), fun h' => absurd h' hex⟩

/-- Valid possibly-empty no-overkill blow vector `b : E → ℕ` for `u` attacking from hex `h`. -/
def BurstOK0 (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (u : U) (h : H) (b : E → ℕ) : Prop :=
  (∑ e : E, b e) ≤ s.remCap u ∧
  ∀ e, 0 < b e →
    e ∉ s.dead ∧ B.kill e = true ∧ 0 < B.hitDmg u h e ∧
    s.acc e + (b e - 1) * B.hitDmg u h e < B.hp e

/-- Valid non-empty no-overkill blow vector `b : E → ℕ` (handles both killing bursts and leading blows!). -/
def BurstOK (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (u : U) (h : H) (b : E → ℕ) : Prop :=
  (∃ e, 0 < b e) ∧ BurstOK0 B s u h b

/-- Net state after `u` fires `b e` blows on each target `e` from hex `h` (without moving or exiling). -/
def burstBodyApply (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (u : U) (h : H) (b : E → ℕ) : MultiExileSt U E H :=
  { s with
    attacked := if ∃ e, 0 < b e then insert u s.attacked else s.attacked
    remCap := Function.update s.remCap u (s.remCap u - ∑ e : E, b e)
    acc := fun e => s.acc e + b e * B.hitDmg u h e
    dead := s.dead ∪ univ.filter fun e => 0 < b e ∧ B.hp e ≤ s.acc e + b e * B.hitDmg u h e }

/-- Net state after combat exile `u` (optionally relaying to `h`) fires burst `b` from `h` and exiles. -/
def burstExileApply (B : MultiExileBoard U E H) (s : MultiExileSt U E H)
    (u : U) (h : H) (isRelay : Bool) (b : E → ℕ) : MultiExileSt U E H :=
  { burstBodyApply B s u h b with
    pos := Function.update s.pos u none
    moved := if isRelay then insert u s.moved else s.moved }

theorem burstExileApply_congr_coverSig (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    {u : U} {h₁ h₂ : H} {b : E → ℕ}
    (hsig : coverSig B s u h₁ = coverSig B s u h₂)
    (hb : BurstOK B s u h₁ b) :
    BurstOK B s u h₂ b ∧
    burstExileApply B s u h₁ true b = burstExileApply B s u h₂ true b := by
  have hdmg_eq : ∀ e, 0 < b e → B.hitDmg u h₁ e = B.hitDmg u h₂ e := by
    intro e he
    obtain ⟨hnd, hk, _, _⟩ := hb.2.2 e he
    have hmem : e ∈ killedSetM B \ s.dead := mem_sdiff.2 ⟨by simp [killedSetM, hk], hnd⟩
    have h0 := congrFun hsig e
    simpa [coverSig, hmem] using h0
  refine ⟨⟨hb.1, hb.2.1, fun e he => ?_⟩, ?_⟩
  · rw [← hdmg_eq e he]; exact hb.2.2 e he
  · refine MultiExileSt.ext rfl ?_ rfl rfl rfl ?_
    · ext e
      simp only [burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ, true_and]
      by_cases hbe : 0 < b e
      · rw [hdmg_eq e hbe]
      · simp [hbe]
    · funext e
      simp only [burstExileApply, burstBodyApply]
      by_cases hbe : 0 < b e
      · rw [hdmg_eq e hbe]
      · have hb0 : b e = 0 := by omega
        simp [hb0]

private theorem sum_update_sub_one_E {f : E → ℕ} {e : E} (he : 0 < f e) :
    (∑ x : E, Function.update f e (f e - 1) x) + 1 = ∑ x : E, f x := by
  rw [← add_sum_erase univ _ (mem_univ e), ← add_sum_erase univ _ (mem_univ e)]
  have hrest : ∑ x ∈ univ.erase e, Function.update f e (f e - 1) x = ∑ x ∈ univ.erase e, f x :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  omega

private theorem sum_update_add_one_E {f : E → ℕ} {e : E} :
    (∑ x : E, Function.update f e (f e + 1) x) = (∑ x : E, f x) + 1 := by
  rw [← add_sum_erase univ _ (mem_univ e), ← add_sum_erase univ _ (mem_univ e)]
  have hrest : ∑ x ∈ univ.erase e, Function.update f e (f e + 1) x = ∑ x ∈ univ.erase e, f x :=
    sum_congr rfl fun x hx => by simp [Function.update_of_ne (ne_of_mem_erase hx)]
  rw [hrest, Function.update_self]
  omega

private theorem validMultiSt_burstBody (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    {u : U} {h : H} {b : E → ℕ}
    (hval : ValidMultiSt B s) (hdest : B.dest u = none) (hpos : s.pos u = some h)
    (hb : BurstOK0 B s u h b) : ValidMultiSt B (burstBodyApply B s u h b) := by
  induction hn : (∑ e : E, b e) using Nat.strong_induction_on generalizing s b with
  | _ n ih =>
    by_cases hne : ∃ e, 0 < b e
    · obtain ⟨e, he⟩ := hne
      obtain ⟨hnd, hk, hdmg, hnoov⟩ := hb.2 e he
      have hcap_pos : 0 < s.remCap u := by
        have hle := single_le_sum (f := b) (fun _ _ => Nat.zero_le _) (mem_univ e)
        have := hb.1; omega
      have ha_en : multiExileEnabled B s (.atk u e) :=
        ⟨h, hpos, hcap_pos, fun d hd _ => by simp [hdest] at hd, hnd, hk, hdmg⟩
      let s1 := multiExileApply B s (.atk u e)
      let b1 := Function.update b e (b e - 1)
      have hsum1 : (∑ x : E, b1 x) + 1 = ∑ x : E, b x := sum_update_sub_one_E he
      have hlt : ∑ x : E, b1 x < n := by omega
      have hb1 : BurstOK0 B s1 u h b1 := by
        have hble := hb.1
        refine ⟨by simp [s1, multiExileApply]; omega, fun x hx => ?_⟩
        by_cases hxe : x = e
        · subst hxe
          simp only [b1, Function.update_self] at hx ⊢
          have hge2 : 2 ≤ b x := by omega
          have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x) := by
            have hle1 : 1 * B.hitDmg u h x ≤ (b x - 1) * B.hitDmg u h x :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          refine ⟨by simp [s1, multiExileApply, hpos, hnotkill, hnd], hk, hdmg, ?_⟩
          simp only [s1, multiExileApply, hpos, Function.update_self]
          have hmul : B.hitDmg u h x + (b x - 1 - 1) * B.hitDmg u h x = (b x - 1) * B.hitDmg u h x := by
            rcases Nat.exists_eq_succ_of_ne_zero (show b x - 1 ≠ 0 by omega) with ⟨k, hk'⟩
            rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
          omega
        · simp only [b1, Function.update_of_ne hxe] at hx ⊢
          obtain ⟨hxnd, hxk, hxd, hxno⟩ := hb.2 x hx
          refine ⟨?_, hxk, hxd, by simp [s1, multiExileApply, Function.update_of_ne hxe, hxno]⟩
          simp only [s1, multiExileApply]; split_ifs <;> simp [hxe, hxnd]
      have hstep_eq : burstBodyApply B s1 u h b1 = burstBodyApply B s u h b := by
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x
          simp only [burstBodyApply, s1, multiExileApply, hpos, mem_union, mem_filter, mem_univ, true_and]
          by_cases hxe : x = e
          · subst hxe
            simp only [b1, Function.update_self, Function.update_self]
            have hmul : s.acc x + B.hitDmg u h x + (b x - 1) * B.hitDmg u h x =
                s.acc x + b x * B.hitDmg u h x := by
              rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he) with ⟨k, hk'⟩
              rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
            rw [hmul]
            by_cases hb1e : 0 < b x - 1
            · have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x) := by
                have hle1 : 1 * B.hitDmg u h x ≤ (b x - 1) * B.hitDmg u h x :=
                  Nat.mul_le_mul_right _ (by omega)
                omega
              simp [hnotkill, hb1e, he]
            · have hbe1 : b x = 1 := by omega
              simp only [hbe1, one_mul, lt_self_iff_false, false_and, or_false]
              split_ifs <;> simp [hnd] <;> omega
          · simp only [b1, Function.update_of_ne hxe]
            split_ifs <;> simp [hxe]
        · ext w
          have hbe : ∃ x, 0 < b x := ⟨e, he⟩
          simp only [burstBodyApply, s1, multiExileApply, hbe, ite_true]
          split_ifs <;> simp
        · funext w
          by_cases hwu : w = u
          · subst hwu; simp only [burstBodyApply, s1, multiExileApply, Function.update_self]; omega
          · simp [burstBodyApply, s1, multiExileApply, Function.update_of_ne hwu]
        · funext x
          simp only [burstBodyApply, s1, multiExileApply, hpos]
          by_cases hxe : x = e
          · subst hxe
            simp only [b1, Function.update_self]
            rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he) with ⟨k, hk'⟩
            rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
          · simp [b1, Function.update_of_ne hxe]
      rw [← hstep_eq]
      exact ih (∑ x : E, b1 x) hlt (validMultiSt_step B hval ha_en) hpos hb1 rfl
    · have hb0 : ∀ x, b x = 0 := by
        intro x; by_contra hx0; exact hne ⟨x, Nat.pos_of_ne_zero hx0⟩
      have heq : burstBodyApply B s u h b = s := by
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x; simp [burstBodyApply, hb0]
        · simp [burstBodyApply, hne]
        · funext w
          have hsum0 : ∑ x : E, b x = 0 := sum_eq_zero fun x _ => hb0 x
          by_cases hwu : w = u
          · subst hwu; simp [burstBodyApply, hsum0]
          · simp [burstBodyApply, Function.update_of_ne hwu]
        · funext x; simp [burstBodyApply, hb0]
      rw [heq]; exact hval

private theorem multiExileReach_of_burstBody (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    {u : U} {h : H} {b : E → ℕ}
    (hdest : B.dest u = none) (hpos : s.pos u = some h) (hb : BurstOK0 B s u h b)
    (hr : MultiExileReach B (burstBodyApply B s u h b)) : MultiExileReach B s := by
  induction hn : (∑ e : E, b e) using Nat.strong_induction_on generalizing s b with
  | _ n ih =>
    by_cases hne : ∃ e, 0 < b e
    · obtain ⟨e, he⟩ := hne
      obtain ⟨hnd, hk, hdmg, hnoov⟩ := hb.2 e he
      have hcap_pos : 0 < s.remCap u := by
        have hle := single_le_sum (f := b) (fun _ _ => Nat.zero_le _) (mem_univ e)
        have := hb.1; omega
      have ha_en : multiExileEnabled B s (.atk u e) :=
        ⟨h, hpos, hcap_pos, fun d hd _ => by simp [hdest] at hd, hnd, hk, hdmg⟩
      let s1 := multiExileApply B s (.atk u e)
      let b1 := Function.update b e (b e - 1)
      have hsum1 : (∑ x : E, b1 x) + 1 = ∑ x : E, b x := sum_update_sub_one_E he
      have hlt : ∑ x : E, b1 x < n := by omega
      have hb1 : BurstOK0 B s1 u h b1 := by
        have hble := hb.1
        refine ⟨by simp [s1, multiExileApply]; omega, fun x hx => ?_⟩
        by_cases hxe : x = e
        · subst hxe
          simp only [b1, Function.update_self] at hx ⊢
          have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x) := by
            have hle1 : 1 * B.hitDmg u h x ≤ (b x - 1) * B.hitDmg u h x :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          refine ⟨by simp [s1, multiExileApply, hpos, hnotkill, hnd], hk, hdmg, ?_⟩
          simp only [s1, multiExileApply, hpos, Function.update_self]
          have hmul : B.hitDmg u h x + (b x - 1 - 1) * B.hitDmg u h x = (b x - 1) * B.hitDmg u h x := by
            rcases Nat.exists_eq_succ_of_ne_zero (show b x - 1 ≠ 0 by omega) with ⟨k, hk'⟩
            rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
          omega
        · simp only [b1, Function.update_of_ne hxe] at hx ⊢
          obtain ⟨hxnd, hxk, hxd, hxno⟩ := hb.2 x hx
          refine ⟨?_, hxk, hxd, by simp [s1, multiExileApply, Function.update_of_ne hxe, hxno]⟩
          simp only [s1, multiExileApply]; split_ifs <;> simp [hxe, hxnd]
      have hstep_eq : burstBodyApply B s1 u h b1 = burstBodyApply B s u h b := by
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x
          simp only [burstBodyApply, s1, multiExileApply, hpos, mem_union, mem_filter, mem_univ, true_and]
          by_cases hxe : x = e
          · subst hxe
            simp only [b1, Function.update_self]
            have hmul : s.acc x + B.hitDmg u h x + (b x - 1) * B.hitDmg u h x =
                s.acc x + b x * B.hitDmg u h x := by
              rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he) with ⟨k, hk'⟩
              rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
            rw [hmul]
            by_cases hb1e : 0 < b x - 1
            · have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x) := by
                have hle1 : 1 * B.hitDmg u h x ≤ (b x - 1) * B.hitDmg u h x :=
                  Nat.mul_le_mul_right _ (by omega)
                omega
              simp [hnotkill, hb1e, he]
            · have hbe1 : b x = 1 := by omega
              simp only [hbe1, one_mul, lt_self_iff_false, false_and, or_false]
              split_ifs <;> simp [hnd] <;> omega
          · simp only [b1, Function.update_of_ne hxe]
            split_ifs <;> simp [hxe]
        · ext w
          have hbe : ∃ x, 0 < b x := ⟨e, he⟩
          simp only [burstBodyApply, s1, multiExileApply, hbe, ite_true]
          split_ifs <;> simp
        · funext w
          by_cases hwu : w = u
          · subst hwu; simp only [burstBodyApply, s1, multiExileApply, Function.update_self]; omega
          · simp [burstBodyApply, s1, multiExileApply, Function.update_of_ne hwu]
        · funext x
          simp only [burstBodyApply, s1, multiExileApply, hpos]
          by_cases hxe : x = e
          · subst hxe
            simp only [b1, Function.update_self]
            rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt he) with ⟨k, hk'⟩
            rw [hk', Nat.succ_sub_one, Nat.succ_mul]; ring
          · simp [b1, Function.update_of_ne hxe]
      exact .step (.atk u e) ha_en (ih (∑ x : E, b1 x) hlt hpos hb1 (hstep_eq.symm ▸ hr) rfl)
    · have hb0 : ∀ x, b x = 0 := by
        intro x; by_contra hx0; exact hne ⟨x, Nat.pos_of_ne_zero hx0⟩
      have heq : burstBodyApply B s u h b = s := by
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x; simp [burstBodyApply, hb0]
        · simp [burstBodyApply, hne]
        · funext w
          have hsum0 : ∑ x : E, b x = 0 := sum_eq_zero fun x _ => hb0 x
          by_cases hwu : w = u
          · subst hwu; simp [burstBodyApply, hsum0]
          · simp [burstBodyApply, Function.update_of_ne hwu]
        · funext x; simp [burstBodyApply, hb0]
      exact heq ▸ hr

/-- Every remaining enabled non-exiled move has its destination in `R_ex(s)` (reserved/contested). -/
def NoUncontestedMoveM (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : Prop :=
  ∀ v d, B.dest v = some d → multiExileEnabled B s (.move v d) → d ∈ reservedRelayHexesM B s

/-- **Reserved-Hex + Cover-Signature + Multi-Exile Leading-Blow Pure DP (`ReservedDPReach`)**:
1. `uncontestedClose`: eagerly executes any enabled non-exiled move `.move v d` with `d ∉ R_ex(s)`.
2. `contestedClose`: once no uncontested moves remain, explicitly branches on contested moves `d ∈ R_ex(s)`.
3. `nonExileGroup`: fires non-exiled attackers only in `minimalSpendM` killing groups.
4. `exileEarly`: allows early exile of any combat exile (even when `pending = ∅`).
5. `exileOriginBurst`: atomic origin multi-target burst (killing or leading blows, even when `pending = ∅`) + exile.
6. `exileRelayBurst`: atomic relay multi-target burst picking ONLY ONE canonical empty reachable relay hex
   `sigPick u s sig = some h` per distinct cover signature `sig` (killing or leading blows, even when `pending = ∅`) + exile. -/
inductive ReservedDPReach (B : MultiExileBoard U E H)
    (sigPick : U → MultiExileSt U E H → (E → ℕ) → Option H) : MultiExileSt U E H → Prop
  | done {s} : multiExileGoal B s → ReservedDPReach B sigPick s
  | uncontestedClose {s} (v : U) (d : H) :
      B.dest v = some d → multiExileEnabled B s (.move v d) → d ∉ reservedRelayHexesM B s →
      ReservedDPReach B sigPick (multiExileApply B s (.move v d)) →
      ReservedDPReach B sigPick s
  | contestedClose {s} (v : U) (d : H) :
      NoUncontestedMoveM B s →
      B.dest v = some d → multiExileEnabled B s (.move v d) → d ∈ reservedRelayHexesM B s →
      ReservedDPReach B sigPick (multiExileApply B s (.move v d)) →
      ReservedDPReach B sigPick s
  | nonExileGroup {s} (t : E) (spend : U → ℕ) :
      NoUncontestedMoveM B s →
      nonExileGroupOK B s t spend → minimalSpendM B s t spend →
      ReservedDPReach B sigPick (multiExileGroupApply B s t spend) →
      ReservedDPReach B sigPick s
  | exileEarly {s} (u : U) :
      NoUncontestedMoveM B s →
      multiExileEnabled B s (.exile u) →
      ReservedDPReach B sigPick (multiExileApply B s (.exile u)) →
      ReservedDPReach B sigPick s
  | exileOriginBurst {s} (u : U) (c : H) (b : E → ℕ) :
      NoUncontestedMoveM B s →
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → BurstOK B s u c b →
      ReservedDPReach B sigPick (burstExileApply B s u c false b) →
      ReservedDPReach B sigPick s
  | exileRelayBurst {s} (u : U) (c h : H) (sig : E → ℕ) (b : E → ℕ) :
      NoUncontestedMoveM B s →
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → u ∉ s.moved → u ∉ s.attacked →
      sigPick u s sig = some h → BurstOK B s u h b →
      ReservedDPReach B sigPick (burstExileApply B s u h true b) →
      ReservedDPReach B sigPick s

/-- **Unconditional Soundness of `ReservedDPReach`**: every derivation expands into legal atomic steps. -/
theorem multiExileReach_of_reservedDPReach (B : MultiExileBoard U E H)
    {sigPick : U → MultiExileSt U E H → (E → ℕ) → Option H} (hpick : ValidSigPicker B sigPick)
    {s : MultiExileSt U E H} (h : ReservedDPReach B sigPick s) : MultiExileReach B s := by
  induction h with
  | done hg => exact .done hg
  | uncontestedClose v d _ hen _ _ ih => exact .step (.move v d) hen ih
  | contestedClose v d _ _ hen _ _ ih => exact .step (.move v d) hen ih
  | nonExileGroup t spend _ hok _ _ ih => exact multiExileReach_of_nonExileGroup B hok ih
  | exileEarly u _ hen _ ih => exact .step (.exile u) hen ih
  | @exileOriginBurst s u c b _ hall hnec hdest hpos hb _ ih =>
    have heq : multiExileApply B (burstBodyApply B s u c b) (.exile u) =
        burstExileApply B s u c false b := by
      ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply]
    have hex_en : multiExileEnabled B (burstBodyApply B s u c b) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [burstBodyApply, hpos]⟩
    exact multiExileReach_of_burstBody B hdest hpos hb.2 (.step (.exile u) hex_en (heq.symm ▸ ih))
  | @exileRelayBurst s u c h sig b _ hall hnec hdest hpos hnm hna hsp hb _ ih =>
    obtain ⟨⟨c', hpos', hne'⟩, hreach, hempty, _⟩ := (hpick u s sig).1 h hsp
    have hcc : c' = c := by rw [hpos] at hpos'; cases hpos'; rfl
    subst hcc
    have hm_en : multiExileEnabled B s (.move u h) :=
      ⟨⟨c', hpos, hne'⟩, hnm, hna, hreach, hempty, fun d hd => by simp [hdest] at hd⟩
    let s1 := multiExileApply B s (.move u h)
    have hb1 : BurstOK0 B s1 u h b := hb.2
    have hex_en : multiExileEnabled B (burstBodyApply B s1 u h b) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [burstBodyApply, s1, multiExileApply]⟩
    have heq : multiExileApply B (burstBodyApply B s1 u h b) (.exile u) =
        burstExileApply B s u h true b := by
      ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply, s1, Function.update_idem]
    exact .step (.move u h) hm_en
      (multiExileReach_of_burstBody B hdest (by simp [multiExileApply]) hb1
        (.step (.exile u) hex_en (heq.symm ▸ ih)))

/-- Pulling ALL remaining blows + exile of an immobile combat exile `u` (`u ∈ moved ∨ u ∈ attacked`)
to the front, preserving trace length `≤ n`! -/
private theorem pull_immobile_exile_burst (B : MultiExileBoard U E H) (hwf : MultiBoardWellFormed B)
    {u : U} {h : H} {n : ℕ} {s : MultiExileSt U E H}
    (hr : MultiExileReachN B n s) (hval : ValidMultiSt B s)
    (hdest : B.dest u = none) (hpos : s.pos u = some h) (himm : u ∈ s.moved ∨ u ∈ s.attacked) :
    ∃ b, BurstOK0 B s u h b ∧
      ∃ m ≤ n, MultiExileReachN B m (burstExileApply B s u h false b) := by
  induction hr with
  | @done s hg =>
    refine ⟨fun _ => 0, ⟨by simp, fun e he => by simp at he⟩, 0, le_rfl, .done ?_⟩
    rcases hg with ⟨e, he, hne⟩ | ⟨hp, _⟩
    · exact Or.inl ⟨e, by simp [burstExileApply, burstBodyApply, he], hne⟩
    · have := hp u; rw [hpos, hdest] at this; cases this
  | @step n s a ha hr_next ih =>
    have hval1 := validMultiSt_step B hval ha
    cases a with
    | exile w =>
      by_cases hwu : w = u
      · subst w
        refine ⟨fun _ => 0, ⟨by simp, fun e he => by simp at he⟩, n, Nat.le_succ n, ?_⟩
        convert hr_next using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x; simp [burstExileApply, burstBodyApply, multiExileApply]
        · simp [burstExileApply, burstBodyApply, multiExileApply]
        · funext x
          by_cases hxu : x = u
          · subst hxu; simp [burstExileApply, burstBodyApply, multiExileApply]
          · simp [burstExileApply, burstBodyApply, multiExileApply]
        · funext x; simp [burstExileApply, burstBodyApply, multiExileApply]
      · have hpos1 : (multiExileApply B s (.exile w)).pos u = some h := by
          simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos]
        obtain ⟨b, hb, m, hmle, hr1⟩ := ih hval1 hpos1 himm
        refine ⟨b, hb, m + 1, Nat.succ_le_succ hmle, ?_⟩
        obtain ⟨h1, h2, h3, h4⟩ := ha
        have hex_en : multiExileEnabled B (burstExileApply B s u h false b) (.exile w) :=
          ⟨h1, h2, h3, by simp [burstExileApply, Function.update_of_ne hwu, h4]⟩
        have hcomm : multiExileApply B (burstExileApply B s u h false b) (.exile w) =
            burstExileApply B (multiExileApply B s (.exile w)) u h false b := by
          refine MultiExileSt.ext ?_ rfl rfl rfl rfl rfl
          simp [multiExileApply, burstExileApply, Function.update_comm hwu]
        exact .step (.exile w) hex_en (hcomm ▸ hr1)
    | move w x =>
      have hwu : w ≠ u := by
        rintro rfl
        rcases himm with hm | ha'
        · exact ha.2.1 hm
        · exact ha.2.2.1 ha'
      have hpos1 : (multiExileApply B s (.move w x)).pos u = some h := by
        simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos]
      have himm1 : u ∈ (multiExileApply B s (.move w x)).moved ∨
          u ∈ (multiExileApply B s (.move w x)).attacked := by
        rcases himm with hm | ha'
        · exact Or.inl (by simp [multiExileApply, hm])
        · exact Or.inr ha'
      obtain ⟨b, hb, m, hmle, hr1⟩ := ih hval1 hpos1 himm1
      refine ⟨b, hb, m + 1, Nat.succ_le_succ hmle, ?_⟩
      obtain ⟨⟨c, hpw, hxc⟩, hwnm, hwna, hwreach, hxempty, hwdest⟩ := ha
      have hmv_en : multiExileEnabled B (burstExileApply B s u h false b) (.move w x) := by
        refine ⟨⟨c, by simp [burstExileApply, Function.update_of_ne hwu, hpw], hxc⟩, hwnm, ?_,
          hwf.reachMono w x s.dead _ subset_union_left hwreach, ?_, hwdest⟩
        · simp only [burstExileApply, burstBodyApply]
          split_ifs <;> simp [hwu, hwna]
        · intro z hz
          by_cases hzu : z = u
          · subst hzu; simp [burstExileApply] at hz
          · simp [burstExileApply, Function.update_of_ne hzu] at hz
            exact hxempty z hz
      have hcomm : multiExileApply B (burstExileApply B s u h false b) (.move w x) =
          burstExileApply B (multiExileApply B s (.move w x)) u h false b := by
        refine MultiExileSt.ext ?_ rfl rfl rfl rfl rfl
        simp [multiExileApply, burstExileApply, Function.update_comm hwu]
      exact .step (.move w x) hmv_en (hcomm ▸ hr1)
    | atk w e =>
      obtain ⟨hwx, hwpos, hwcap, hwm, hend, hekill, hwdmg⟩ := ha
      by_cases hwu : w = u
      · subst w
        rw [hpos, Option.some.injEq] at hwpos; subst hwpos
        obtain ⟨b1, hb1, m, hmle, hr1⟩ := ih hval1 hpos (Or.inr (by simp [multiExileApply]))
        let b : E → ℕ := Function.update b1 e (b1 e + 1)
        have hsum_add : (∑ x : E, b x) = (∑ x : E, b1 x) + 1 := sum_update_add_one_E
        have hcap1 : (∑ x : E, b1 x) ≤ s.remCap u - 1 := by simpa [multiExileApply] using hb1.1
        have hb : BurstOK0 B s u h b := by
          refine ⟨by omega, fun x hx => ?_⟩
          by_cases hxe : x = e
          · subst hxe
            refine ⟨hend, hekill, hwdmg, ?_⟩
            by_cases hb1x : 0 < b1 x
            · obtain ⟨_, _, _, hno1⟩ := hb1.2 x hb1x
              simp only [multiExileApply, hpos, Function.update_self] at hno1
              simp only [b, Function.update_self, Nat.add_sub_cancel]
              rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hb1x) with ⟨k, hk'⟩
              rw [hk', Nat.succ_sub_one] at hno1
              rw [hk', Nat.succ_mul]; omega
            · have hb10 : b1 x = 0 := by omega
              simp only [b, Function.update_self, hb10, zero_add, Nat.sub_self, zero_mul, add_zero]
              exact hval.acc_lt_hp x hend
          · simp only [b, Function.update_of_ne hxe] at hx ⊢
            obtain ⟨hxnd, hxk, hxd, hxno⟩ := hb1.2 x hx
            refine ⟨?_, hxk, hxd, by simpa [multiExileApply, Function.update_of_ne hxe] using hxno⟩
            intro hxm; apply hxnd
            simp only [multiExileApply]; split_ifs
            · exact mem_insert_of_mem hxm
            · exact hxm
        refine ⟨b, hb, m, Nat.le_trans hmle (Nat.le_succ n), ?_⟩
        convert hr1 using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x
          simp only [burstExileApply, burstBodyApply, multiExileApply, hpos, mem_union, mem_filter,
            mem_univ, true_and]
          by_cases hxe : x = e
          · subst hxe
            simp only [b, Function.update_self]
            have hmul : s.acc x + (b1 x + 1) * B.hitDmg u h x =
                s.acc x + B.hitDmg u h x + b1 x * B.hitDmg u h x := by ring
            rw [hmul]
            by_cases hb1x : 0 < b1 x
            · have hnd1 : x ∉ (multiExileApply B s (.atk u x)).dead := (hb1.2 x hb1x).1
              have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x) := by
                intro hk; apply hnd1; simp [multiExileApply, hpos, hk]
              simp [hnotkill, hb1x]
            · have hb10 : b1 x = 0 := by omega
              simp only [hb10, zero_add, zero_mul, add_zero, lt_self_iff_false, false_and,
                or_false]
              split_ifs <;> simp [hend] <;> omega
          · simp only [b, Function.update_of_ne hxe]
            split_ifs <;> simp [hxe]
        · ext z
          simp only [burstExileApply, burstBodyApply, multiExileApply]
          have hbe : ∃ x, 0 < b x := ⟨e, by simp [b]⟩
          simp only [hbe, ite_true]
          split_ifs <;> simp
        · funext z
          by_cases hzu : z = u
          · subst hzu
            simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self]
            omega
          · simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hzu]
        · funext x
          simp only [burstExileApply, burstBodyApply, multiExileApply, hpos]
          by_cases hxe : x = e
          · subst hxe; simp only [b, Function.update_self]; ring
          · simp [b, Function.update_of_ne hxe]
      · -- `w ≠ u` attacks `e`
        have himm1 : u ∈ (multiExileApply B s (.atk w e)).moved ∨
            u ∈ (multiExileApply B s (.atk w e)).attacked := by
          rcases himm with hm | ha'
          · exact Or.inl hm
          · exact Or.inr (by simp [multiExileApply, ha'])
        obtain ⟨b, hb1, m, hmle, hr1⟩ := ih hval1 hpos himm1
        have hb : BurstOK0 B s u h b := by
          refine ⟨by simpa [multiExileApply, Function.update_of_ne (Ne.symm hwu)] using hb1.1,
            fun x hx => ?_⟩
          obtain ⟨hxnd, hxk, hxd, hxno⟩ := hb1.2 x hx
          refine ⟨?_, hxk, hxd, ?_⟩
          · intro hxm; apply hxnd
            simp only [multiExileApply]; split_ifs
            · exact mem_insert_of_mem hxm
            · exact hxm
          · by_cases hxe : x = e
            · subst hxe
              simp only [multiExileApply, hwpos, Function.update_self] at hxno
              omega
            · simpa [multiExileApply, Function.update_of_ne hxe] using hxno
        by_cases hkill_u : 0 < b e ∧ B.hp e ≤ s.acc e + b e * B.hitDmg u h e
        · -- `u`'s burst alone kills `e` in `s`: skip `w`'s attack using `MultiExileBetter`!
          refine ⟨b, hb, m, Nat.le_trans hmle (Nat.le_succ n), ?_⟩
          have hnd1 : e ∉ (multiExileApply B s (.atk w e)).dead := (hb1.2 e hkill_u.1).1
          have hnotkill_w : ¬ (B.hp e ≤ s.acc e + B.hitDmg w hwx e) := by
            intro hk; apply hnd1; simp [multiExileApply, hwpos, hk]
          refine multiExileReachN_of_better B ?_ hr1
          refine ⟨?_, rfl, fun _ _ => Iff.rfl, ?_, ?_, ?_⟩
          · ext x
            simp only [burstExileApply, burstBodyApply, multiExileApply, hwpos, hnotkill_w,
              ite_false, mem_union, mem_filter, mem_univ, true_and]
            by_cases hxe : x = e
            · subst hxe
              have hk2 : B.hp x ≤ s.acc x + B.hitDmg w hwx x + b x * B.hitDmg u h x := by omega
              simp [Function.update_self, hkill_u.1, hkill_u.2, hk2]
            · simp [Function.update_of_ne hxe]
          · intro z _ hz
            by_cases hbe : ∃ e, 0 < b e
            · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_true, mem_insert] at hz ⊢
              tauto
            · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_false, mem_insert] at hz ⊢
              tauto
          · intro z _
            by_cases hzu : z = u
            · subst hzu
              simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self,
                Function.update_of_ne (Ne.symm hwu)]
              exact le_rfl
            · by_cases hzw : z = w
              · subst hzw
                simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self,
                  Function.update_of_ne hzu]
                exact Nat.sub_le _ _
              · simp [burstExileApply, burstBodyApply, multiExileApply,
                  Function.update_of_ne hzu, Function.update_of_ne hzw]
          · intro x hx
            have hxe : x ≠ e := by
              rintro rfl
              apply hx
              simp [burstExileApply, burstBodyApply, hkill_u.1, hkill_u.2]
            simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hxe]
        · -- `e` survives `u`'s burst in `s`: execute `.atk w e` after `u`'s burst!
          have hend' : e ∉ (burstExileApply B s u h false b).dead := by
            simp only [burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ, true_and,
              not_or]
            exact ⟨hend, hkill_u⟩
          have hatk_en : multiExileEnabled B (burstExileApply B s u h false b) (.atk w e) :=
            ⟨hwx, by simp [burstExileApply, Function.update_of_ne hwu, hwpos],
             by simp [burstExileApply, burstBodyApply, Function.update_of_ne hwu, hwcap],
             hwm, hend', hekill, hwdmg⟩
          refine ⟨b, hb, m + 1, Nat.succ_le_succ hmle, .step (.atk w e) hatk_en ?_⟩
          convert hr1 using 1
          refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
          · ext x
            simp only [multiExileApply, burstExileApply, burstBodyApply, hwpos,
              Function.update_of_ne hwu]
            by_cases hxe : x = e
            · subst hxe
              by_cases hbe0 : b x = 0
              · simp only [hbe0, zero_mul, add_zero, lt_self_iff_false, false_and, mem_union,
                  mem_filter, mem_univ, true_and, or_false]
                split_ifs <;> simp [hend]
                omega
              · have hbe : 0 < b x := Nat.pos_of_ne_zero hbe0
                have hnd1 : x ∉ (multiExileApply B s (.atk w x)).dead := (hb1.2 x hbe).1
                have hnotkill_w : ¬ (B.hp x ≤ s.acc x + B.hitDmg w hwx x) := by
                  intro hk; apply hnd1; simp [multiExileApply, hwpos, hk]
                have hnotkill_u : ¬ (B.hp x ≤ s.acc x + b x * B.hitDmg u h x) :=
                  fun hk => hkill_u ⟨hbe, hk⟩
                have hadd : s.acc x + b x * B.hitDmg u h x + B.hitDmg w hwx x =
                    s.acc x + B.hitDmg w hwx x + b x * B.hitDmg u h x := by ring
                simp only [hnotkill_w, ite_false, mem_union, mem_filter, mem_univ, true_and,
                  Function.update_self, hbe, hadd]
                split_ifs with hk1 <;> simp [hnotkill_u, hk1, hend]
            · simp only [mem_union, mem_filter, mem_univ, true_and, Function.update_of_ne hxe]
              split_ifs <;> simp [hxe]
          · ext z
            by_cases hbe : ∃ x, 0 < b x <;>
              simp [multiExileApply, burstExileApply, burstBodyApply, hbe, mem_insert, or_left_comm]
          · funext z
            by_cases hzu : z = u
            · subst hzu
              simp [multiExileApply, burstExileApply, burstBodyApply, Function.update_of_ne (Ne.symm hwu)]
            · by_cases hzw : z = w
              · subst hzw
                simp [multiExileApply, burstExileApply, burstBodyApply, Function.update_of_ne hzu]
              · simp [multiExileApply, burstExileApply, burstBodyApply,
                  Function.update_of_ne hzu, Function.update_of_ne hzw]
          · funext x
            simp only [multiExileApply, burstExileApply, burstBodyApply, hwpos,
              Function.update_of_ne hwu]
            by_cases hxe : x = e
            · subst hxe; simp only [Function.update_self]; ring
            · simp [Function.update_of_ne hxe]

/-- Intermediate normal form: non-exiled moves, early exiles, atomic combat-exile bursts, and
non-exiled killing groups (no partial non-exiled blows!). -/
private inductive ExileNReach (B : MultiExileBoard U E H) : MultiExileSt U E H → Prop
  | done {s} : multiExileGoal B s → ExileNReach B s
  | move {s} (v : U) (d : H) :
      B.dest v = some d → multiExileEnabled B s (.move v d) →
      ExileNReach B (multiExileApply B s (.move v d)) → ExileNReach B s
  | exileEarly {s} (u : U) :
      multiExileEnabled B s (.exile u) →
      ExileNReach B (multiExileApply B s (.exile u)) → ExileNReach B s
  | exileOriginBurst {s} (u : U) (c : H) (b : E → ℕ) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → BurstOK B s u c b →
      ExileNReach B (burstExileApply B s u c false b) → ExileNReach B s
  | exileRelayBurst {s} (u : U) (c h : H) (b : E → ℕ) :
      B.allowExile = true → B.isNecro u = false → B.dest u = none →
      s.pos u = some c → h ≠ c → u ∉ s.moved → u ∉ s.attacked →
      B.reach u h s.dead = true → (∀ w, s.pos w ≠ some h) → BurstOK B s u h b →
      ExileNReach B (burstExileApply B s u h true b) → ExileNReach B s
  | nonExileGroup {s} (t : E) (spend : U → ℕ) :
      nonExileGroupOK B s t spend →
      ExileNReach B (multiExileGroupApply B s t spend) → ExileNReach B s

private theorem multiExileReach_of_exileNReach (B : MultiExileBoard U E H) {s : MultiExileSt U E H}
    (h : ExileNReach B s) : MultiExileReach B s := by
  induction h with
  | done hg => exact .done hg
  | move v d _ hen _ ih => exact .step (.move v d) hen ih
  | exileEarly u hen _ ih => exact .step (.exile u) hen ih
  | @exileOriginBurst s u c b hall hnec hdest hpos hb _ ih =>
    have heq : multiExileApply B (burstBodyApply B s u c b) (.exile u) =
        burstExileApply B s u c false b := by
      ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply]
    have hex_en : multiExileEnabled B (burstBodyApply B s u c b) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [burstBodyApply, hpos]⟩
    exact multiExileReach_of_burstBody B hdest hpos hb.2 (.step (.exile u) hex_en (heq.symm ▸ ih))
  | @exileRelayBurst s u c h b hall hnec hdest hpos hne hnm hna hreach hempty hb _ ih =>
    have hm_en : multiExileEnabled B s (.move u h) :=
      ⟨⟨c, hpos, hne⟩, hnm, hna, hreach, hempty, fun d hd => by simp [hdest] at hd⟩
    let s1 := multiExileApply B s (.move u h)
    have hex_en : multiExileEnabled B (burstBodyApply B s1 u h b) (.exile u) :=
      ⟨hall, hnec, hdest, by simp [burstBodyApply, s1, multiExileApply]⟩
    have heq : multiExileApply B (burstBodyApply B s1 u h b) (.exile u) =
        burstExileApply B s u h true b := by
      ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply, s1, Function.update_idem]
    exact .step (.move u h) hm_en
      (multiExileReach_of_burstBody B hdest (by simp [multiExileApply]) hb.2
        (.step (.exile u) hex_en (heq.symm ▸ ih)))
  | nonExileGroup t spend hok _ ih => exact multiExileReach_of_nonExileGroup B hok ih

private theorem exileNReach_of_better (B : MultiExileBoard U E H) {r r' : MultiExileSt U E H}
    (h : MultiExileBetter r r') (hr : ExileNReach B r') : ExileNReach B r := by
  induction hr generalizing r with
  | done hg =>
    refine .done ?_
    unfold multiExileGoal at *; rw [h.dead, h.pos]; exact hg
  | move v d hdest hen _ ih =>
    exact .move v d hdest (multiExileEnabled_of_better B h hen)
      (ih (multiExileBetter_apply B h (.move v d) hen))
  | exileEarly u hen _ ih =>
    exact .exileEarly u (multiExileEnabled_of_better B h hen)
      (ih (multiExileBetter_apply B h (.exile u) hen))
  | @exileOriginBurst s' u c b hall hnec hdest hpos hb _ ih =>
    have hsome : (r.pos u).isSome := by rw [h.pos, hpos]; rfl
    have hb_r : BurstOK B r u c b := by
      refine ⟨hb.1, le_trans hb.2.1 (h.remCap u hsome), fun e he => ?_⟩
      obtain ⟨hnd, hk, hd, hno⟩ := hb.2.2 e he
      have hnd_r : e ∉ r.dead := h.dead ▸ hnd
      exact ⟨hnd_r, hk, hd, by rw [h.acc e hnd_r]; exact hno⟩
    refine .exileOriginBurst u c b hall hnec hdest (h.pos.symm ▸ hpos) hb_r (ih ?_)
    refine ⟨?_, by simp [burstExileApply, h.pos], ?_, ?_, ?_, ?_⟩
    · ext x
      simp only [burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ, true_and, h.dead]
      by_cases hxd : x ∈ s'.dead
      · simp [hxd]
      · have hxdr : x ∉ r.dead := h.dead ▸ hxd
        simp [hxd, h.acc x hxdr]
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      exact h.moved w hw
    · intro w hw ha'
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      simp only [burstExileApply, burstBodyApply] at ha' ⊢
      split_ifs at ha' ⊢
      · rcases mem_insert.1 ha' with rfl | ha''
        · exact absurd rfl hwu
        · exact mem_insert_of_mem (h.attacked w hw ha'')
      · exact h.attacked w hw ha'
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      simp only [burstExileApply, burstBodyApply, Function.update_of_ne hwu]
      exact h.remCap w hw
    · intro x hx
      have hxr : x ∉ r.dead := fun hm => hx (mem_union_left _ hm)
      simp [burstExileApply, burstBodyApply, h.acc x hxr]
  | @exileRelayBurst s' u c x b hall hnec hdest hpos hne hnm hna hreach hempty hb _ ih =>
    have hsome : (r.pos u).isSome := by rw [h.pos, hpos]; rfl
    have hb_r : BurstOK B r u x b := by
      refine ⟨hb.1, le_trans hb.2.1 (h.remCap u hsome), fun e he => ?_⟩
      obtain ⟨hnd, hk, hd, hno⟩ := hb.2.2 e he
      have hnd_r : e ∉ r.dead := h.dead ▸ hnd
      exact ⟨hnd_r, hk, hd, by rw [h.acc e hnd_r]; exact hno⟩
    refine .exileRelayBurst u c x b hall hnec hdest (h.pos.symm ▸ hpos) hne
      (fun hm => hnm ((h.moved u hsome).1 hm)) (fun ha' => hna (h.attacked u hsome ha'))
      (h.dead ▸ hreach) (fun w => h.pos.symm ▸ hempty w) hb_r (ih ?_)
    refine ⟨?_, by simp [burstExileApply, h.pos], ?_, ?_, ?_, ?_⟩
    · ext e
      simp only [burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ, true_and, h.dead]
      by_cases hed : e ∈ s'.dead
      · simp [hed]
      · have hedr : e ∉ r.dead := h.dead ▸ hed
        simp [hed, h.acc e hedr]
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      simp [burstExileApply, hwu, h.moved w hw]
    · intro w hw ha'
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      simp only [burstExileApply, burstBodyApply] at ha' ⊢
      split_ifs at ha' ⊢
      · rcases mem_insert.1 ha' with rfl | ha''
        · exact absurd rfl hwu
        · exact mem_insert_of_mem (h.attacked w hw ha'')
      · exact h.attacked w hw ha'
    · intro w hw
      have hwu : w ≠ u := by rintro rfl; simp [burstExileApply] at hw
      simp only [burstExileApply, Function.update_of_ne hwu] at hw
      simp only [burstExileApply, burstBodyApply, Function.update_of_ne hwu]
      exact h.remCap w hw
    · intro e he
      have her : e ∉ r.dead := fun hm => he (mem_union_left _ hm)
      simp [burstExileApply, burstBodyApply, h.acc e her]
  | @nonExileGroup s' t spend hok _ ih =>
    have hsd_eq : multiExileSpendDmg B r t spend = multiExileSpendDmg B s' t spend := by
      simp [multiExileSpendDmg, posHitDmg, h.pos]
    have hnd_r : t ∉ r.dead := h.dead ▸ hok.2.1
    have hacc_t : r.acc t = s'.acc t := h.acc t hnd_r
    have hok_r : nonExileGroupOK B r t spend := by
      obtain ⟨hne, _, hk, hspec, hsum⟩ := hok
      refine ⟨hne, hnd_r, hk, fun u hu => ?_, by rw [hacc_t, hsd_eq]; exact hsum⟩
      obtain ⟨hd, ⟨huhex, hupos, hudmg⟩, hcap, hmv⟩ := hspec u hu
      have hsome : (r.pos u).isSome := by rw [h.pos, hupos]; rfl
      exact ⟨hd, ⟨huhex, h.pos.symm ▸ hupos, hudmg⟩, le_trans hcap (h.remCap u hsome),
        fun d hdu hne' => (h.moved u hsome).2 (hmv d hdu hne')⟩
    refine .nonExileGroup t spend hok_r (ih ?_)
    have hk0 : B.hp t ≤ r.acc t + multiExileSpendDmg B r t spend := hok_r.2.2.2.2
    have hk1 : B.hp t ≤ s'.acc t + multiExileSpendDmg B s' t spend := hok.2.2.2.2
    refine ⟨by simp [multiExileGroupApply, hk0, hk1, h.dead], h.pos, h.moved, ?_, ?_, ?_⟩
    · intro w hw ha'
      simp only [multiExileGroupApply, mem_union, mem_filter, mem_univ, true_and] at ha' ⊢
      rcases ha' with h1 | h2
      · exact Or.inl (h.attacked w hw h1)
      · exact Or.inr h2
    · intro w hw
      exact Nat.sub_le_sub_right (h.remCap w hw) _
    · intro e he
      simp only [multiExileGroupApply, hk0, ite_true] at he ⊢
      have het : e ≠ t := by rintro rfl; simp at he
      have her : e ∉ r.dead := fun hm => he (mem_insert_of_mem hm)
      simp [Function.update_of_ne het, h.acc e her]

/-- Commuting a non-exiled partial blow `.atk u e` into `ExileNReach` (exact hex-aware multi-attacker
generalization of `MultiDP.multiNReach_of_partial`). -/
private theorem exileNReach_of_nonExilePartial (B : MultiExileBoard U E H)
    (_hwf : MultiBoardWellFormed B)
    {u : U} {h : H} {e : E} {s : MultiExileSt U E H}
    (hval : ValidMultiSt B s) (hdest_u : (B.dest u).isSome)
    (ha : multiExileEnabled B s (.atk u e)) (hpos_u : s.pos u = some h)
    (hsurv : ¬ (B.hp e ≤ s.acc e + B.hitDmg u h e))
    (hr : ExileNReach B (multiExileApply B s (.atk u e))) : ExileNReach B s := by
  generalize hs1 : multiExileApply B s (.atk u e) = s1 at hr
  induction hr generalizing s with
  | @done s1 hg =>
    subst hs1
    refine .done ?_
    unfold multiExileGoal at *
    simpa [multiExileApply, hpos_u, hsurv] using hg
  | @move s1 v d hdv hmv _ ih =>
    subst hs1
    have hvu : v ≠ u := by
      rintro rfl
      exact hmv.2.2.1 (by simp [multiExileApply])
    have hmv_s : multiExileEnabled B s (.move v d) := by
      obtain ⟨⟨c, hp, hne⟩, h1, h2, h3, h4, h5⟩ := hmv
      exact ⟨⟨c, hp, hne⟩, h1, fun ha' => h2 (by simp [multiExileApply, ha']),
        by simpa [multiExileApply, hpos_u, hsurv] using h3, h4, h5⟩
    have ha1 : multiExileEnabled B (multiExileApply B s (.move v d)) (.atk u e) := by
      obtain ⟨hx, hpu, hcap, hm, hnd, hk, hd⟩ := ha
      exact ⟨hx, by simp [multiExileApply, Function.update_of_ne (Ne.symm hvu), hpu], hcap,
        fun d' hd' hne' => by simp [multiExileApply, hm d' hd' hne'], hnd, hk, hd⟩
    have hcomm : multiExileApply B (multiExileApply B s (.move v d)) (.atk u e) =
        multiExileApply B (multiExileApply B s (.atk u e)) (.move v d) := by
      refine MultiExileSt.ext rfl ?_ rfl rfl rfl ?_
      · simp [multiExileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]
      · simp [multiExileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]
    exact .move v d hdv hmv_s
      (ih (validMultiSt_step B hval hmv_s) ha1
        (by simp [multiExileApply, Function.update_of_ne (Ne.symm hvu), hpos_u]) hsurv hcomm)
  | @exileEarly s1 w hex _ ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hex.2.2.1] at hdest_u
    have hex_s : multiExileEnabled B s (.exile w) := hex
    have ha1 : multiExileEnabled B (multiExileApply B s (.exile w)) (.atk u e) := by
      obtain ⟨hx, hpu, hcap, hm, hnd, hk, hd⟩ := ha
      exact ⟨hx, by simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpu], hcap,
        hm, hnd, hk, hd⟩
    have hcomm : multiExileApply B (multiExileApply B s (.exile w)) (.atk u e) =
        multiExileApply B (multiExileApply B s (.atk u e)) (.exile w) := by
      refine MultiExileSt.ext rfl ?_ rfl rfl rfl ?_
      · simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
      · simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
    exact .exileEarly w hex_s
      (ih (validMultiSt_step B hval hex_s) ha1
        (by simp [multiExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]) hsurv hcomm)
  | @exileOriginBurst s1 w c b hall hnec hdw hpw hb hr1 ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hdw] at hdest_u
    have hdead_eq : (multiExileApply B s (.atk u e)).dead = s.dead := by
      simp [multiExileApply, hpos_u, hsurv]
    have hb_s : BurstOK B s w c b := by
      refine ⟨hb.1, by simpa [multiExileApply, Function.update_of_ne hwu] using hb.2.1, fun x hx => ?_⟩
      obtain ⟨hnd, hk, hd, hno⟩ := hb.2.2 x hx
      refine ⟨hdead_eq ▸ hnd, hk, hd, ?_⟩
      by_cases hxe : x = e
      · subst hxe; simp only [multiExileApply, hpos_u, Function.update_self] at hno; omega
      · simpa [multiExileApply, Function.update_of_ne hxe] using hno
    refine .exileOriginBurst w c b hall hnec hdw hpw hb_s ?_
    by_cases hkill_w : 0 < b e ∧ B.hp e ≤ s.acc e + b e * B.hitDmg w c e
    · -- `w`'s burst kills `e` alone: drop `u`'s partial blow via `exileNReach_of_better`!
      refine exileNReach_of_better B ?_ hr1
      refine ⟨?_, rfl, fun _ _ => Iff.rfl, ?_, ?_, ?_⟩
      · ext x
        simp only [burstExileApply, burstBodyApply, multiExileApply, hpos_u, hsurv, ite_false,
          mem_union, mem_filter, mem_univ, true_and]
        by_cases hxe : x = e
        · subst hxe
          have hk2 : B.hp x ≤ s.acc x + B.hitDmg u h x + b x * B.hitDmg w c x := by omega
          simp [Function.update_self, hkill_w.1, hkill_w.2, hk2]
        · simp [Function.update_of_ne hxe]
      · intro z _ hz
        by_cases hbe : ∃ e, 0 < b e
        · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_true, mem_insert] at hz ⊢
          tauto
        · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_false, mem_insert] at hz ⊢
          tauto
      · intro z _
        by_cases hzw : z = w
        · subst hzw
          simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hwu]
        · by_cases hzu : z = u
          · subst hzu
            simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self,
              Function.update_of_ne hzw]
            exact Nat.sub_le _ _
          · simp [burstExileApply, burstBodyApply, multiExileApply,
              Function.update_of_ne hzw, Function.update_of_ne hzu]
      · intro x hx
        have hxe : x ≠ e := by rintro rfl; apply hx; simp [burstExileApply, burstBodyApply, hkill_w.1, hkill_w.2]
        simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hxe]
    · by_cases hkill_both : B.hp e ≤ s.acc e + b e * B.hitDmg w c e + B.hitDmg u h e
      · -- `e` survives `w`'s burst in `s`, then `u`'s single blow kills `e` (`nonExileGroup` of size 1)!
        obtain ⟨hx, hpu, hcap, hm, hnd, hk, hd⟩ := ha
        rw [hpos_u, Option.some.injEq] at hpu; subst hpu
        let s' := burstExileApply B s w c false b
        have hend' : e ∉ s'.dead := by
          simp only [s', burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ,
            true_and, not_or]
          exact ⟨hnd, hkill_w⟩
        have hpos_u' : s'.pos u = some h := by
          simp [s', burstExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
        let sp : U → ℕ := Function.update (fun _ => 0) u 1
        have hsp_dmg : multiExileSpendDmg B s' e sp = B.hitDmg u h e := by
          unfold multiExileSpendDmg sp
          rw [← add_sum_erase univ _ (mem_univ u)]
          have h0 : ∑ x ∈ univ.erase u, Function.update (fun _ => 0) u 1 x * posHitDmg B s' x e = 0 :=
            sum_eq_zero fun x hx' => by simp [Function.update_of_ne (ne_of_mem_erase hx')]
          rw [h0]; simp [posHitDmg, hpos_u']
        have hok_u : nonExileGroupOK B s' e sp := by
          refine ⟨⟨u, by simp [sp]⟩, hend', hk, fun x hx' => ?_, ?_⟩
          · by_cases hxu : x = u
            · subst hxu
              exact ⟨hdest_u, ⟨h, hpos_u', hd⟩,
                by simp [sp, s', burstExileApply, burstBodyApply, Function.update_of_ne (Ne.symm hwu)]; exact hcap,
                hm⟩
            · simp [sp, Function.update_of_ne hxu] at hx'
          · rw [hsp_dmg]; simp only [s', burstExileApply, burstBodyApply]; exact hkill_both
        refine .nonExileGroup e sp hok_u ?_
        have hbe_pos : 0 < b e := by
          by_contra h0; have hb0 : b e = 0 := by omega
          simp [hb0] at hkill_both; exact hsurv hkill_both
        convert hr1 using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext x
          simp only [multiExileGroupApply]
          rw [hsp_dmg]
          simp only [burstExileApply, burstBodyApply, multiExileApply,
            hpos_u, hsurv, ite_false, hkill_both, ite_true, mem_insert, mem_union,
            mem_filter, mem_univ, true_and]
          by_cases hxe : x = e
          · subst hxe
            have hk1 : B.hp x ≤ s.acc x + B.hitDmg u h x + b x * B.hitDmg w c x := by omega
            simp [Function.update_self, hbe_pos, hk1]
          · simp [hxe]
        · ext z
          simp only [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
            mem_union, mem_filter, mem_univ, true_and, hb.1, ite_true, mem_insert]
          by_cases hzu : z = u
          · subst hzu; simp [sp]
          · simp [sp, hzu]
        · funext z
          by_cases hzw : z = w
          · subst hzw
            simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
              sp, Function.update_of_ne hwu]
          · by_cases hzu : z = u
            · subst hzu
              simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
                sp, Function.update_of_ne hzw]
            · simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
                sp, Function.update_of_ne hzw, Function.update_of_ne hzu]
        · funext x
          simp only [multiExileGroupApply]
          rw [hsp_dmg]
          simp only [burstExileApply, burstBodyApply, multiExileApply, hpos_u]
          by_cases hxe : x = e
          · subst hxe; simp only [Function.update_self]; ring
          · simp [Function.update_of_ne hxe]
      · -- `e` survives BOTH `w`'s burst and `u`'s blow: commute `u`'s partial blow into `ih`!
        let s' := burstExileApply B s w c false b
        have hval_s' : ValidMultiSt B s' := by
          have hstep : multiExileApply B (burstBodyApply B s w c b) (.exile w) = s' :=
            MultiExileSt.ext rfl rfl rfl rfl rfl rfl
          rw [← hstep]
          have hpw_s : s.pos w = some c := hpw
          exact validMultiSt_step B (validMultiSt_burstBody B hval hdw hpw_s hb_s.2)
            ⟨hall, hnec, hdw, by simp [burstBodyApply, hpw_s]⟩
        obtain ⟨hx, hpu, hcap, hm, hnd, hk, hd⟩ := ha
        rw [hpos_u, Option.some.injEq] at hpu; subst hpu
        have hend' : e ∉ s'.dead := by
          simp only [s', burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ,
            true_and, not_or]
          exact ⟨hnd, hkill_w⟩
        have hpos_u' : s'.pos u = some h := by
          simp [s', burstExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
        have ha' : multiExileEnabled B s' (.atk u e) :=
          ⟨h, hpos_u',
           by simp [s', burstExileApply, burstBodyApply, Function.update_of_ne (Ne.symm hwu), hcap],
           hm, hend', hk, hd⟩
        have hcomm : multiExileApply B s' (.atk u e) =
            burstExileApply B (multiExileApply B s (.atk u e)) w c false b := by
          refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
          · ext x
            simp only [multiExileApply, hpos_u', hpos_u]
            simp only [s', burstExileApply, burstBodyApply, hsurv, ite_false, hkill_both,
              mem_union, mem_filter, mem_univ, true_and]
            by_cases hxe : x = e
            · subst hxe
              have hnot1 : ¬ (B.hp x ≤ s.acc x + B.hitDmg u h x + b x * B.hitDmg w c x) := by omega
              simp [Function.update_self, hnot1, hkill_w]
            · simp [Function.update_of_ne hxe]
          · ext z
            simp only [multiExileApply, s', burstExileApply, burstBodyApply, hb.1, ite_true,
              mem_insert]
            tauto
          · funext z
            by_cases hzw : z = w
            · subst hzw
              simp [multiExileApply, s', burstExileApply, burstBodyApply, Function.update_of_ne hwu]
            · by_cases hzu : z = u
              · subst hzu
                simp [multiExileApply, s', burstExileApply, burstBodyApply, Function.update_of_ne hzw]
              · simp [multiExileApply, s', burstExileApply, burstBodyApply,
                  Function.update_of_ne hzw, Function.update_of_ne hzu]
          · funext x
            simp only [multiExileApply, hpos_u', hpos_u]
            simp only [s', burstExileApply, burstBodyApply]
            by_cases hxe : x = e
            · subst hxe; simp only [Function.update_self]; ring
            · simp [Function.update_of_ne hxe]
        exact ih hval_s' ha' hpos_u' hkill_both hcomm
  | @exileRelayBurst s1 w c x b hall hnec hdw hpw hne hnm hna hreach hempty hb hr1 ih =>
    subst hs1
    have hwu : w ≠ u := by rintro rfl; simp [hdw] at hdest_u
    have hdead_eq : (multiExileApply B s (.atk u e)).dead = s.dead := by
      simp [multiExileApply, hpos_u, hsurv]
    have hb_s : BurstOK B s w x b := by
      refine ⟨hb.1, by simpa [multiExileApply, Function.update_of_ne hwu] using hb.2.1, fun y hy => ?_⟩
      obtain ⟨hnd, hk, hd, hno⟩ := hb.2.2 y hy
      refine ⟨hdead_eq ▸ hnd, hk, hd, ?_⟩
      by_cases hye : y = e
      · subst hye; simp only [multiExileApply, hpos_u, Function.update_self] at hno; omega
      · simpa [multiExileApply, Function.update_of_ne hye] using hno
    have hna_s : w ∉ s.attacked := fun hm => hna (by simp [multiExileApply, hm])
    refine .exileRelayBurst w c x b hall hnec hdw hpw hne hnm hna_s
      (hdead_eq ▸ hreach) hempty hb_s ?_
    by_cases hkill_w : 0 < b e ∧ B.hp e ≤ s.acc e + b e * B.hitDmg w x e
    · refine exileNReach_of_better B ?_ hr1
      refine ⟨?_, rfl, fun _ _ => Iff.rfl, ?_, ?_, ?_⟩
      · ext y
        simp only [burstExileApply, burstBodyApply, multiExileApply, hpos_u, hsurv, ite_false,
          mem_union, mem_filter, mem_univ, true_and]
        by_cases hye : y = e
        · subst hye
          have hk2 : B.hp y ≤ s.acc y + B.hitDmg u h y + b y * B.hitDmg w x y := by omega
          simp [Function.update_self, hkill_w.1, hkill_w.2, hk2]
        · simp [Function.update_of_ne hye]
      · intro z _ hz
        by_cases hbe : ∃ e, 0 < b e
        · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_true, mem_insert] at hz ⊢
          tauto
        · simp only [burstExileApply, burstBodyApply, multiExileApply, hbe, ite_false, mem_insert] at hz ⊢
          tauto
      · intro z _
        by_cases hzw : z = w
        · subst hzw
          simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hwu]
        · by_cases hzu : z = u
          · subst hzu
            simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self,
              Function.update_of_ne hzw]
            exact Nat.sub_le _ _
          · simp [burstExileApply, burstBodyApply, multiExileApply,
              Function.update_of_ne hzw, Function.update_of_ne hzu]
      · intro y hy
        have hye : y ≠ e := by rintro rfl; apply hy; simp [burstExileApply, burstBodyApply, hkill_w.1, hkill_w.2]
        simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hye]
    · by_cases hkill_both : B.hp e ≤ s.acc e + b e * B.hitDmg w x e + B.hitDmg u h e
      · obtain ⟨hx', hpu, hcap, hm, hnd, hk, hd⟩ := ha
        rw [hpos_u, Option.some.injEq] at hpu; subst hpu
        let s' := burstExileApply B s w x true b
        have hend' : e ∉ s'.dead := by
          simp only [s', burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ,
            true_and, not_or]
          exact ⟨hnd, hkill_w⟩
        have hpos_u' : s'.pos u = some h := by
          simp [s', burstExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
        let sp : U → ℕ := Function.update (fun _ => 0) u 1
        have hsp_dmg : multiExileSpendDmg B s' e sp = B.hitDmg u h e := by
          unfold multiExileSpendDmg sp
          rw [← add_sum_erase univ _ (mem_univ u)]
          have h0 : ∑ y ∈ univ.erase u, Function.update (fun _ => 0) u 1 y * posHitDmg B s' y e = 0 :=
            sum_eq_zero fun y hy' => by simp [Function.update_of_ne (ne_of_mem_erase hy')]
          rw [h0]; simp [posHitDmg, hpos_u']
        have hok_u : nonExileGroupOK B s' e sp := by
          refine ⟨⟨u, by simp [sp]⟩, hend', hk, fun y hy' => ?_, ?_⟩
          · by_cases hyu : y = u
            · subst hyu
              exact ⟨hdest_u, ⟨h, hpos_u', hd⟩,
                by simp [sp, s', burstExileApply, burstBodyApply, Function.update_of_ne (Ne.symm hwu)]; exact hcap,
                fun d hd' hne' => by simp [s', burstExileApply, hm d hd' hne']⟩
            · simp [sp, Function.update_of_ne hyu] at hy'
          · rw [hsp_dmg]; simp only [s', burstExileApply, burstBodyApply]; exact hkill_both
        refine .nonExileGroup e sp hok_u ?_
        have hbe_pos : 0 < b e := by
          by_contra h0; have hb0 : b e = 0 := by omega
          simp [hb0] at hkill_both; exact hsurv hkill_both
        convert hr1 using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · ext y
          simp only [multiExileGroupApply]
          rw [hsp_dmg]
          simp only [burstExileApply, burstBodyApply, multiExileApply,
            hpos_u, hsurv, ite_false, hkill_both, ite_true, mem_insert, mem_union,
            mem_filter, mem_univ, true_and]
          by_cases hye : y = e
          · subst hye
            have hk1 : B.hp y ≤ s.acc y + B.hitDmg u h y + b y * B.hitDmg w x y := by omega
            simp [Function.update_self, hbe_pos, hk1]
          · simp [hye]
        · ext z
          simp only [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
            mem_union, mem_filter, mem_univ, true_and, hb.1, ite_true, mem_insert]
          by_cases hzu : z = u
          · subst hzu; simp [sp]
          · simp [sp, hzu]
        · funext z
          by_cases hzw : z = w
          · subst hzw
            simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
              sp, Function.update_of_ne hwu]
          · by_cases hzu : z = u
            · subst hzu
              simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
                sp, Function.update_of_ne hzw]
            · simp [multiExileGroupApply, burstExileApply, burstBodyApply, multiExileApply,
                sp, Function.update_of_ne hzw, Function.update_of_ne hzu]
        · funext y
          simp only [multiExileGroupApply]
          rw [hsp_dmg]
          simp only [burstExileApply, burstBodyApply, multiExileApply, hpos_u]
          by_cases hye : y = e
          · subst hye; simp only [Function.update_self]; ring
          · simp [Function.update_of_ne hye]
      · let s' := burstExileApply B s w x true b
        have hval_s' : ValidMultiSt B s' := by
          have hm_en : multiExileEnabled B s (.move w x) :=
            ⟨⟨c, hpw, hne⟩, hnm, hna_s, hdead_eq ▸ hreach, hempty, fun d hd => by simp [hdw] at hd⟩
          let sm := multiExileApply B s (.move w x)
          have hstep : multiExileApply B (burstBodyApply B sm w x b) (.exile w) = s' :=
            MultiExileSt.ext (by simp [multiExileApply, sm, s', burstExileApply, burstBodyApply, Function.update_idem])
              rfl rfl rfl rfl rfl
          rw [← hstep]
          exact validMultiSt_step B
            (validMultiSt_burstBody B (validMultiSt_step B hval hm_en) hdw (by simp [multiExileApply]) hb_s.2)
            ⟨hall, hnec, hdw, by simp [burstBodyApply, multiExileApply]⟩
        obtain ⟨hx', hpu, hcap, hm, hnd, hk, hd⟩ := ha
        rw [hpos_u, Option.some.injEq] at hpu; subst hpu
        have hend' : e ∉ s'.dead := by
          simp only [s', burstExileApply, burstBodyApply, mem_union, mem_filter, mem_univ,
            true_and, not_or]
          exact ⟨hnd, hkill_w⟩
        have hpos_u' : s'.pos u = some h := by
          simp [s', burstExileApply, Function.update_of_ne (Ne.symm hwu), hpos_u]
        have ha' : multiExileEnabled B s' (.atk u e) :=
          ⟨h, hpos_u',
           by simp [s', burstExileApply, burstBodyApply, Function.update_of_ne (Ne.symm hwu), hcap],
           fun d hd' hne' => by simp [s', burstExileApply, hm d hd' hne'], hend', hk, hd⟩
        have hcomm : multiExileApply B s' (.atk u e) =
            burstExileApply B (multiExileApply B s (.atk u e)) w x true b := by
          refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
          · ext y
            simp only [multiExileApply, hpos_u', hpos_u]
            simp only [s', burstExileApply, burstBodyApply, hsurv, ite_false, hkill_both,
              mem_union, mem_filter, mem_univ, true_and]
            by_cases hye : y = e
            · subst hye
              have hnot1 : ¬ (B.hp y ≤ s.acc y + B.hitDmg u h y + b y * B.hitDmg w x y) := by omega
              simp [Function.update_self, hnot1, hkill_w]
            · simp [Function.update_of_ne hye]
          · ext z
            simp only [multiExileApply, s', burstExileApply, burstBodyApply, hb.1, ite_true,
              mem_insert]
            tauto
          · funext z
            by_cases hzw : z = w
            · subst hzw
              simp [multiExileApply, s', burstExileApply, burstBodyApply, Function.update_of_ne hwu]
            · by_cases hzu : z = u
              · subst hzu
                simp [multiExileApply, s', burstExileApply, burstBodyApply, Function.update_of_ne hzw]
              · simp [multiExileApply, s', burstExileApply, burstBodyApply,
                  Function.update_of_ne hzw, Function.update_of_ne hzu]
          · funext y
            simp only [multiExileApply, hpos_u', hpos_u]
            simp only [s', burstExileApply, burstBodyApply]
            by_cases hye : y = e
            · subst hye; simp only [Function.update_self]; ring
            · simp [Function.update_of_ne hye]
        exact ih hval_s' ha' hpos_u' hkill_both hcomm
  | @nonExileGroup s1 t spend hG hr1 ih =>
    subst hs1
    have hdead_eq : (multiExileApply B s (.atk u e)).dead = s.dead := by
      simp [multiExileApply, hpos_u, hsurv]
    have hsd_eq : multiExileSpendDmg B (multiExileApply B s (.atk u e)) t spend =
        multiExileSpendDmg B s t spend := rfl
    by_cases hte : t = e
    · subst hte
      obtain ⟨hx', hpu, hcap, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      let spend' : U → ℕ := Function.update spend u (spend u + 1)
      have hsd_add := multiExileSpendDmg_update_add B s (t := t) (spend := spend) (v := u)
      have hpd : posHitDmg B s u t = B.hitDmg u h t := by simp [posHitDmg, hpos_u]
      have hsum1 := hG.2.2.2.2
      rw [hsd_eq] at hsum1
      simp only [multiExileApply, hpos_u, Function.update_self] at hsum1
      have hsp_eq : multiExileSpendDmg B s t spend' = multiExileSpendDmg B s t spend + B.hitDmg u h t := by
        dsimp only [spend']; rw [hsd_add, hpd]
      refine .nonExileGroup t spend' ⟨⟨u, by simp [spend']⟩, hnd, hk, ?_, by omega⟩ ?_
      · intro x hx
        by_cases hxu : x = u
        · subst hxu
          have hle1 : spend x ≤ s.remCap x - 1 := by
            by_cases h0 : 0 < spend x
            · simpa [multiExileApply] using (hG.2.2.2.1 x h0).2.2.1
            · omega
          exact ⟨hdest_u, ⟨h, hpos_u, hd⟩, by simp [spend']; omega, hm⟩
        · simp only [spend', Function.update_of_ne hxu] at hx ⊢
          obtain ⟨h1, h2, h3, h4⟩ := hG.2.2.2.1 x hx
          exact ⟨h1, h2, by simpa [multiExileApply, Function.update_of_ne hxu] using h3, h4⟩
      · convert hr1 using 1
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · simp only [multiExileGroupApply]
          rw [hsd_eq]
          simp only [multiExileApply, hpos_u, hsurv, ite_false, Function.update_self]
          have heq : s.acc t + multiExileSpendDmg B s t spend' =
              s.acc t + B.hitDmg u h t + multiExileSpendDmg B s t spend := by omega
          rw [heq]
        · ext x
          simp only [multiExileGroupApply, multiExileApply, mem_union, mem_insert, mem_filter,
            mem_univ, true_and]
          by_cases hxu : x = u
          · subst hxu; simp [spend']
          · simp [spend', hxu]
        · funext x
          by_cases hxu : x = u
          · subst hxu; simp only [multiExileGroupApply, multiExileApply, spend', Function.update_self]; omega
          · simp [multiExileGroupApply, multiExileApply, spend', Function.update_of_ne hxu]
        · simp only [multiExileGroupApply]
          rw [hsd_eq]
          simp only [multiExileApply, hpos_u, Function.update_self, Function.update_idem]
          have heq : s.acc t + multiExileSpendDmg B s t spend' =
              s.acc t + B.hitDmg u h t + multiExileSpendDmg B s t spend := by omega
          rw [heq]
    · -- `t ≠ e`: `nonExileGroup t spend` goes first, `u`'s partial blow stays pending!
      have hacc_t : (multiExileApply B s (.atk u e)).acc t = s.acc t := by
        simp [multiExileApply, Function.update_of_ne hte]
      have hok_s : nonExileGroupOK B s t spend := by
        obtain ⟨hne, hnd1, hk1, hspec1, hsum1⟩ := hG
        refine ⟨hne, hdead_eq ▸ hnd1, hk1, fun x hx => ?_, by rw [hacc_t, hsd_eq] at hsum1; exact hsum1⟩
        obtain ⟨h1, h2, h3, h4⟩ := hspec1 x hx
        refine ⟨h1, h2, ?_, h4⟩
        by_cases hxu : x = u
        · subst hxu; simp only [multiExileApply, Function.update_self] at h3; omega
        · simpa [multiExileApply, Function.update_of_ne hxu] using h3
      refine .nonExileGroup t spend hok_s ?_
      let s' := multiExileGroupApply B s t spend
      have hval_s' : ValidMultiSt B s' := by
        refine ⟨?_, hval.unmoved_at_orig, hval.nonExile_on_board, hval.pos_inj, ?_⟩
        · intro x hx
          simp only [s', multiExileGroupApply, hok_s.2.2.2.2, ite_true, mem_insert] at hx
          rcases hx with rfl | hx'
          · simp [killedSetM, hok_s.2.2.1]
          · exact hval.dead_sub hx'
        · intro x hx
          simp only [s', multiExileGroupApply, hok_s.2.2.2.2, ite_true, mem_insert, not_or] at hx ⊢
          simp [Function.update_of_ne hx.1, hval.acc_lt_hp x hx.2]
      obtain ⟨hx', hpu, hcap, hm, hnd, hk, hd⟩ := ha
      rw [hpos_u, Option.some.injEq] at hpu; subst hpu
      have hcap_rem : 0 < s.remCap u - spend u := by
        by_cases h0 : 0 < spend u
        · have h3 := (hG.2.2.2.1 u h0).2.2.1
          simp only [multiExileApply, Function.update_self] at h3; omega
        · omega
      have ha' : multiExileEnabled B s' (.atk u e) :=
        ⟨h, hpos_u, hcap_rem, hm,
         by simp [s', multiExileGroupApply, hok_s.2.2.2.2, Ne.symm hte, hnd], hk, hd⟩
      have hsurv' : ¬ (B.hp e ≤ s'.acc e + B.hitDmg u h e) := by
        simpa [s', multiExileGroupApply, Function.update_of_ne (Ne.symm hte)] using hsurv
      have hcomm : multiExileApply B s' (.atk u e) =
          multiExileGroupApply B (multiExileApply B s (.atk u e)) t spend := by
        refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
        · simp only [multiExileGroupApply]
          rw [hsd_eq, hacc_t]
          simp only [multiExileApply, s', multiExileGroupApply, hpos_u, hsurv, ite_false,
            hok_s.2.2.2.2, ite_true, Function.update_of_ne (Ne.symm hte)]
        · ext x; simp [multiExileApply, s', multiExileGroupApply, mem_union, mem_insert]
        · funext x
          by_cases hxu : x = u
          · subst hxu; simp only [multiExileApply, s', multiExileGroupApply, Function.update_self]; omega
          · simp [multiExileApply, s', multiExileGroupApply, Function.update_of_ne hxu]
        · simp only [multiExileGroupApply]
          rw [hsd_eq, hacc_t]
          simp only [multiExileApply, s', multiExileGroupApply, hpos_u,
            Function.update_of_ne (Ne.symm hte)]
          exact (Function.update_comm (Ne.symm hte) _ _ _).symm
      exact ih hval_s' ha' hpos_u hsurv' hcomm

/-- Every legal `MultiExileReachN` collapses into `ExileNReach` (by strong induction on trace length `n`). -/
private theorem exileNReach_of_multiExileReachN (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) :
    ∀ n {s : MultiExileSt U E H}, ValidMultiSt B s → MultiExileReachN B n s → ExileNReach B s := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro s hval hr
    cases hr with
    | done hg => exact .done hg
    | @step k s a ha hr_next =>
      have hval1 := validMultiSt_step B hval ha
      cases a with
      | move u x =>
        cases hdu : B.dest u with
        | some d =>
          have hxd : x = d := ha.2.2.2.2.2 d hdu
          subst x
          exact .move u d hdu ha (ih k (Nat.lt_succ_self k) hval1 hr_next)
        | none =>
          have ha' := ha
          obtain ⟨⟨c, hpos, hne⟩, hnm, hna, hreach, hempty, _⟩ := ha'
          have hleg := hwf.legalExile u hdu
          obtain ⟨b, hb0, m, hmle, hr1⟩ := pull_immobile_exile_burst B hwf (u := u) (h := x)
            hr_next hval1 hdu (by simp [multiExileApply]) (Or.inl (by simp [multiExileApply]))
          by_cases hne_b : ∃ e, 0 < b e
          · -- Non-empty relay burst!
            have heq : burstExileApply B (multiExileApply B s (.move u x)) u x false b =
                burstExileApply B s u x true b :=
              MultiExileSt.ext (by simp [burstExileApply, multiExileApply, Function.update_idem])
                rfl rfl rfl rfl rfl
            rw [heq] at hr1
            have hval_after : ValidMultiSt B (burstExileApply B s u x true b) := by
              have hstep : multiExileApply B (burstBodyApply B (multiExileApply B s (.move u x)) u x b) (.exile u) =
                  burstExileApply B s u x true b :=
                MultiExileSt.ext (by simp [multiExileApply, burstExileApply, burstBodyApply, Function.update_idem])
                  rfl rfl rfl rfl rfl
              rw [← hstep]
              exact validMultiSt_step B
                (validMultiSt_burstBody B hval1 hdu (by simp [multiExileApply]) hb0)
                ⟨hleg.1, hleg.2, hdu, by simp [burstBodyApply, multiExileApply]⟩
            exact .exileRelayBurst u c x b hleg.1 hleg.2 hdu hpos hne hnm hna hreach hempty
              ⟨hne_b, hb0⟩ (ih m (Nat.lt_succ_of_le hmle) hval_after hr1)
          · -- Empty burst (`b = 0`): collapse to `exileEarly u`!
            have hb_zero : ∀ e, b e = 0 := fun e => by
              by_contra h0; exact hne_b ⟨e, Nat.pos_of_ne_zero h0⟩
            have hex_en : multiExileEnabled B s (.exile u) := ⟨hleg.1, hleg.2, hdu, by simp [hpos]⟩
            have hbet : MultiExileBetter (multiExileApply B s (.exile u))
                (burstExileApply B (multiExileApply B s (.move u x)) u x false b) := by
              refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
              · ext e; simp [multiExileApply, burstExileApply, burstBodyApply, hb_zero]
              · funext w; simp [multiExileApply, burstExileApply, Function.update_idem]
              · intro w hw
                have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
                simp [multiExileApply, burstExileApply, hwu]
              · intro w hw ha'
                simpa [multiExileApply, burstExileApply, burstBodyApply, hne_b] using ha'
              · intro w hw
                have hwu : w ≠ u := by rintro rfl; simp [multiExileApply] at hw
                simp [multiExileApply, burstExileApply, burstBodyApply, Function.update_of_ne hwu]
              · intro e _; simp [multiExileApply, burstExileApply, burstBodyApply, hb_zero]
            exact .exileEarly u hex_en
              (ih m (Nat.lt_succ_of_le hmle) (validMultiSt_step B hval hex_en)
                (multiExileReachN_of_better B hbet hr1))
      | exile u =>
        exact .exileEarly u ha (ih k (Nat.lt_succ_self k) hval1 hr_next)
      | atk u e =>
        have ha' := ha
        obtain ⟨c, hpos, hcap, hm, hnd, hk, hdmg⟩ := ha'
        cases hdu : B.dest u with
        | none =>
          -- Combat-exile origin attack: collapse all remaining blows from `c` + exile into `exileOriginBurst`!
          have hleg := hwf.legalExile u hdu
          obtain ⟨b1, hb1, m, hmle, hr1⟩ := pull_immobile_exile_burst B hwf (u := u) (h := c)
            hr_next hval1 hdu hpos (Or.inr (by simp [multiExileApply]))
          let b : E → ℕ := Function.update b1 e (b1 e + 1)
          have hsum_add : (∑ x : E, b x) = (∑ x : E, b1 x) + 1 := sum_update_add_one_E
          have hcap1 : (∑ x : E, b1 x) ≤ s.remCap u - 1 := by simpa [multiExileApply] using hb1.1
          have hb : BurstOK B s u c b := by
            refine ⟨⟨e, by simp [b]⟩, by omega, fun x hx => ?_⟩
            by_cases hxe : x = e
            · subst hxe
              refine ⟨hnd, hk, hdmg, ?_⟩
              by_cases hb1x : 0 < b1 x
              · obtain ⟨_, _, _, hno1⟩ := hb1.2 x hb1x
                simp only [multiExileApply, hpos, Function.update_self] at hno1
                simp only [b, Function.update_self, Nat.add_sub_cancel]
                rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hb1x) with ⟨j, hj⟩
                rw [hj, Nat.succ_sub_one] at hno1
                rw [hj, Nat.succ_mul]; omega
              · have hb10 : b1 x = 0 := by omega
                simp only [b, Function.update_self, hb10, zero_add, Nat.sub_self, zero_mul, add_zero]
                exact hval.acc_lt_hp x hnd
            · simp only [b, Function.update_of_ne hxe] at hx ⊢
              obtain ⟨hxnd, hxk, hxd, hxno⟩ := hb1.2 x hx
              refine ⟨?_, hxk, hxd, by simpa [multiExileApply, Function.update_of_ne hxe] using hxno⟩
              intro hxm; apply hxnd
              simp only [multiExileApply]; split_ifs
              · exact mem_insert_of_mem hxm
              · exact hxm
          have heq : burstExileApply B (multiExileApply B s (.atk u e)) u c false b1 =
              burstExileApply B s u c false b := by
            refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
            · ext x
              simp only [burstExileApply, burstBodyApply, multiExileApply, hpos, mem_union,
                mem_filter, mem_univ, true_and]
              by_cases hxe : x = e
              · subst hxe
                simp only [b, Function.update_self]
                have hmul : s.acc x + (b1 x + 1) * B.hitDmg u c x =
                    s.acc x + B.hitDmg u c x + b1 x * B.hitDmg u c x := by ring
                rw [hmul]
                by_cases hb1x : 0 < b1 x
                · have hnd1 : x ∉ (multiExileApply B s (.atk u x)).dead := (hb1.2 x hb1x).1
                  have hnotkill : ¬ (B.hp x ≤ s.acc x + B.hitDmg u c x) := by
                    intro hk'; apply hnd1; simp [multiExileApply, hpos, hk']
                  simp [hnotkill, hb1x]
                · have hb10 : b1 x = 0 := by omega
                  simp only [hb10, zero_add, zero_mul, add_zero, lt_self_iff_false,
                    false_and, or_false]
                  split_ifs <;> simp [hnd] <;> omega
              · simp only [b, Function.update_of_ne hxe]
                split_ifs <;> simp [hxe]
            · ext z
              simp only [burstExileApply, burstBodyApply, multiExileApply, hb.1, ite_true]
              split_ifs <;> simp
            · funext z
              by_cases hzu : z = u
              · subst hzu
                simp only [burstExileApply, burstBodyApply, multiExileApply, Function.update_self]
                omega
              · simp [burstExileApply, burstBodyApply, multiExileApply, Function.update_of_ne hzu]
            · funext x
              simp only [burstExileApply, burstBodyApply, multiExileApply, hpos]
              by_cases hxe : x = e
              · subst hxe; simp only [b, Function.update_self]; ring
              · simp [b, Function.update_of_ne hxe]
          rw [heq] at hr1
          have hval_after : ValidMultiSt B (burstExileApply B s u c false b) := by
            have hstep : multiExileApply B (burstBodyApply B s u c b) (.exile u) =
                burstExileApply B s u c false b := by
              ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply]
            rw [← hstep]
            exact validMultiSt_step B (validMultiSt_burstBody B hval hdu hpos hb.2)
              ⟨hleg.1, hleg.2, hdu, by simp [burstBodyApply, hpos]⟩
          exact .exileOriginBurst u c b hleg.1 hleg.2 hdu hpos hb
            (ih m (Nat.lt_succ_of_le hmle) hval_after hr1)
        | some d =>
          -- Non-exiled attack!
          have hr_n1 := ih k (Nat.lt_succ_self k) hval1 hr_next
          by_cases hkill_now : B.hp e ≤ s.acc e + B.hitDmg u c e
          · let sp : U → ℕ := Function.update (fun _ => 0) u 1
            have hsp_dmg : multiExileSpendDmg B s e sp = B.hitDmg u c e := by
              unfold multiExileSpendDmg sp
              rw [← add_sum_erase univ _ (mem_univ u)]
              have h0 : ∑ x ∈ univ.erase u, Function.update (fun _ => 0) u 1 x * posHitDmg B s x e = 0 :=
                sum_eq_zero fun x hx' => by simp [Function.update_of_ne (ne_of_mem_erase hx')]
              rw [h0]; simp [posHitDmg, hpos]
            have hok : nonExileGroupOK B s e sp := by
              refine ⟨⟨u, by simp [sp]⟩, hnd, hk, fun x hx => ?_, by omega⟩
              by_cases hxu : x = u
              · subst hxu; exact ⟨by simp [hdu], ⟨c, hpos, hdmg⟩, by simp [sp]; exact hcap, hm⟩
              · simp [sp, Function.update_of_ne hxu] at hx
            have heq : multiExileGroupApply B s e sp = multiExileApply B s (.atk u e) := by
              refine MultiExileSt.ext rfl ?_ rfl ?_ ?_ ?_
              · simp [multiExileGroupApply, multiExileApply, hpos, hsp_dmg]
              · ext x; simp only [multiExileGroupApply, multiExileApply, mem_union, mem_insert,
                  mem_filter, mem_univ, true_and]
                by_cases hxu : x = u
                · subst hxu; simp [sp]
                · simp [sp, hxu]
              · funext x
                by_cases hxu : x = u
                · subst hxu; simp [multiExileGroupApply, multiExileApply, sp]
                · simp [multiExileGroupApply, multiExileApply, sp, Function.update_of_ne hxu]
              · simp [multiExileGroupApply, multiExileApply, hpos, hsp_dmg]
            exact .nonExileGroup e sp hok (heq.symm ▸ hr_n1)
          · exact exileNReach_of_nonExilePartial B hwf hval (by simp [hdu]) ha hpos hkill_now hr_n1

/-- Termination measure for `ReservedDPReach`: every DP step strictly decreases it! -/
private def reservedMeasure (B : MultiExileBoard U E H) (s : MultiExileSt U E H) : ℕ :=
  (univ.filter fun u => (s.pos u).isSome).card +
  (univ.filter fun u => u ∉ s.moved).card +
  (killedSetM B \ s.dead).card

private theorem reservedDPReach_of_multiExileReach (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B)
    (sigPick : U → MultiExileSt U E H → (E → ℕ) → Option H) (hpick : ValidSigPicker B sigPick)
    {s : MultiExileSt U E H} (hval : ValidMultiSt B s) (hr : MultiExileReach B s) :
    ReservedDPReach B sigPick s := by
  induction hm : reservedMeasure B s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    by_cases huncont : ∃ v d, B.dest v = some d ∧ multiExileEnabled B s (.move v d) ∧
        d ∉ reservedRelayHexesM B s
    · obtain ⟨v, d, hdest, hen, hnotR⟩ := huncont
      have hr' := (uncontested_close_commutes_multi B hwf hval hdest hen hnotR).1 hr
      have hlt : reservedMeasure B (multiExileApply B s (.move v d)) < n := by
        rw [← hm]; unfold reservedMeasure
        obtain ⟨⟨c, hpos, _⟩, hnm, _, _, _, _⟩ := hen
        have h1 : (univ.filter fun u => ((multiExileApply B s (.move v d)).pos u).isSome).card ≤
            (univ.filter fun u => (s.pos u).isSome).card :=
          card_filter_le_of_imp fun u hu => by
            by_cases huv : u = v
            · subst huv; simp [hpos]
            · simpa [multiExileApply, Function.update_of_ne huv] using hu
        have h2 : (univ.filter fun u => u ∉ (multiExileApply B s (.move v d)).moved).card <
            (univ.filter fun u => u ∉ s.moved).card :=
          card_filter_lt_of_imp (a := v) (fun u hu hm' => hu (by simp [multiExileApply, hm']))
            hnm (by simp [multiExileApply])
        have h3 : (killedSetM B \ (multiExileApply B s (.move v d)).dead).card =
            (killedSetM B \ s.dead).card := rfl
        omega
      exact .uncontestedClose v d hdest hen hnotR (ih _ hlt (validMultiSt_step B hval hen) hr' rfl)
    · have hno_uncont : NoUncontestedMoveM B s := by
        intro v d hdest hen
        by_contra hnotR
        exact huncont ⟨v, d, hdest, hen, hnotR⟩
      obtain ⟨k, hk⟩ := exists_reachN_of_multiExileReach B hr
      cases exileNReach_of_multiExileReachN B hwf k hval hk with
      | done hg => exact .done hg
      | move v d hdest hen hr1 =>
        have hdR : d ∈ reservedRelayHexesM B s := hno_uncont v d hdest hen
        have hlt : reservedMeasure B (multiExileApply B s (.move v d)) < n := by
          rw [← hm]; unfold reservedMeasure
          obtain ⟨⟨c, hpos, _⟩, hnm, _, _, _, _⟩ := hen
          have h1 : (univ.filter fun u => ((multiExileApply B s (.move v d)).pos u).isSome).card ≤
              (univ.filter fun u => (s.pos u).isSome).card :=
            card_filter_le_of_imp fun u hu => by
              by_cases huv : u = v
              · subst huv; simp [hpos]
              · simpa [multiExileApply, Function.update_of_ne huv] using hu
          have h2 : (univ.filter fun u => u ∉ (multiExileApply B s (.move v d)).moved).card <
              (univ.filter fun u => u ∉ s.moved).card :=
            card_filter_lt_of_imp (a := v) (fun u hu hm' => hu (by simp [multiExileApply, hm']))
              hnm (by simp [multiExileApply])
          have h3 : (killedSetM B \ (multiExileApply B s (.move v d)).dead).card =
              (killedSetM B \ s.dead).card := rfl
          omega
        exact .contestedClose v d hno_uncont hdest hen hdR
          (ih _ hlt (validMultiSt_step B hval hen) (multiExileReach_of_exileNReach B hr1) rfl)
      | exileEarly u hen hr1 =>
        have hlt : reservedMeasure B (multiExileApply B s (.exile u)) < n := by
          rw [← hm]; unfold reservedMeasure
          have h1 : (univ.filter fun w => ((multiExileApply B s (.exile u)).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [multiExileApply] at hw
              · simpa [multiExileApply, Function.update_of_ne hwu] using hw)
              hen.2.2.2 (by simp [multiExileApply])
          have h2 : (univ.filter fun w => w ∉ (multiExileApply B s (.exile u)).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSetM B \ (multiExileApply B s (.exile u)).dead).card =
              (killedSetM B \ s.dead).card := rfl
          omega
        exact .exileEarly u hno_uncont hen
          (ih _ hlt (validMultiSt_step B hval hen) (multiExileReach_of_exileNReach B hr1) rfl)
      | exileOriginBurst u c b hall hnec hdest hpos hb hr1 =>
        have hval_after : ValidMultiSt B (burstExileApply B s u c false b) := by
          have hstep : multiExileApply B (burstBodyApply B s u c b) (.exile u) =
              burstExileApply B s u c false b := by
            ext z <;> simp [multiExileApply, burstExileApply, burstBodyApply]
          rw [← hstep]
          exact validMultiSt_step B (validMultiSt_burstBody B hval hdest hpos hb.2)
            ⟨hall, hnec, hdest, by simp [burstBodyApply, hpos]⟩
        have hlt : reservedMeasure B (burstExileApply B s u c false b) < n := by
          rw [← hm]; unfold reservedMeasure
          have h1 : (univ.filter fun w => ((burstExileApply B s u c false b).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [burstExileApply] at hw
              · simpa [burstExileApply, Function.update_of_ne hwu] using hw)
              (by simp [hpos]) (by simp [burstExileApply])
          have h2 : (univ.filter fun w => w ∉ (burstExileApply B s u c false b).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSetM B \ (burstExileApply B s u c false b).dead).card ≤
              (killedSetM B \ s.dead).card :=
            card_le_card fun e he => by
              rw [mem_sdiff] at he ⊢
              exact ⟨he.1, fun hm' => he.2 (mem_union_left _ hm')⟩
          omega
        exact .exileOriginBurst u c b hno_uncont hall hnec hdest hpos hb
          (ih _ hlt hval_after (multiExileReach_of_exileNReach B hr1) rfl)
      | exileRelayBurst u c h b hall hnec hdest hpos hne hnm hna hreach hempty hb hr1 =>
        let sig := coverSig B s u h
        have hex_pick : (sigPick u s sig).isSome :=
          (hpick u s sig).2 ⟨h, ⟨c, hpos, hne⟩, hreach, hempty, rfl⟩
        rcases Option.isSome_iff_exists.1 hex_pick with ⟨h', hh'⟩
        obtain ⟨⟨c', hpos', hne'⟩, hreach', hempty', hsig'⟩ := (hpick u s sig).1 h' hh'
        obtain ⟨hb', heq_burst⟩ := burstExileApply_congr_coverSig B hsig'.symm hb
        have hval_after : ValidMultiSt B (burstExileApply B s u h' true b) := by
          have hcc : c' = c := by rw [hpos] at hpos'; cases hpos'; rfl
          subst hcc
          have hm_en : multiExileEnabled B s (.move u h') :=
            ⟨⟨c', hpos, hne'⟩, hnm, hna, hreach', hempty', fun d hd => by simp [hdest] at hd⟩
          have hstep : multiExileApply B (burstBodyApply B (multiExileApply B s (.move u h')) u h' b) (.exile u) =
              burstExileApply B s u h' true b :=
            MultiExileSt.ext (by simp [multiExileApply, burstExileApply, burstBodyApply, Function.update_idem])
              rfl rfl rfl rfl rfl
          rw [← hstep]
          exact validMultiSt_step B
            (validMultiSt_burstBody B (validMultiSt_step B hval hm_en) hdest (by simp [multiExileApply]) hb'.2)
            ⟨hall, hnec, hdest, by simp [burstBodyApply, multiExileApply]⟩
        have hlt : reservedMeasure B (burstExileApply B s u h' true b) < n := by
          rw [← hm]; unfold reservedMeasure
          have h1 : (univ.filter fun w => ((burstExileApply B s u h' true b).pos w).isSome).card <
              (univ.filter fun w => (s.pos w).isSome).card :=
            card_filter_lt_of_imp (a := u) (fun w hw => by
              by_cases hwu : w = u
              · subst hwu; simp [burstExileApply] at hw
              · simpa [burstExileApply, Function.update_of_ne hwu] using hw)
              (by simp [hpos]) (by simp [burstExileApply])
          have h2 : (univ.filter fun w => w ∉ (burstExileApply B s u h' true b).moved).card ≤
              (univ.filter fun w => w ∉ s.moved).card :=
            card_filter_le_of_imp fun w hw hm' => hw (by simp [burstExileApply, hm'])
          have h3 : (killedSetM B \ (burstExileApply B s u h' true b).dead).card ≤
              (killedSetM B \ s.dead).card :=
            card_le_card fun e he => by
              rw [mem_sdiff] at he ⊢
              exact ⟨he.1, fun hm' => he.2 (mem_union_left _ hm')⟩
          omega
        exact .exileRelayBurst u c h' sig b hno_uncont hall hnec hdest hpos hnm hna hh' hb'
          (ih _ hlt hval_after (heq_burst ▸ multiExileReach_of_exileNReach B hr1) rfl)
      | nonExileGroup t spend hok hr1 =>
        obtain ⟨spend0, hle, hok0, hmin0⟩ := exists_minimalSpendM B hok (hval.acc_lt_hp t hok.2.1)
        have hr0 : MultiExileReach B (multiExileGroupApply B s t spend0) :=
          multiExileReach_of_better B (multiExileBetter_spend B hle hok0)
            (multiExileReach_of_exileNReach B hr1)
        have hval0 : ValidMultiSt B (multiExileGroupApply B s t spend0) := by
          refine ⟨?_, hval.unmoved_at_orig, hval.nonExile_on_board, hval.pos_inj, ?_⟩
          · intro x hx
            simp only [multiExileGroupApply, hok0.2.2.2.2, ite_true, mem_insert] at hx
            rcases hx with rfl | hx'
            · simp [killedSetM, hok0.2.2.1]
            · exact hval.dead_sub hx'
          · intro x hx
            simp only [multiExileGroupApply, hok0.2.2.2.2, ite_true, mem_insert, not_or] at hx ⊢
            simp [Function.update_of_ne hx.1, hval.acc_lt_hp x hx.2]
        have hlt : reservedMeasure B (multiExileGroupApply B s t spend0) < n := by
          rw [← hm]; unfold reservedMeasure
          have h1 : (univ.filter fun w => ((multiExileGroupApply B s t spend0).pos w).isSome).card =
              (univ.filter fun w => (s.pos w).isSome).card := rfl
          have h2 : (univ.filter fun w => w ∉ (multiExileGroupApply B s t spend0).moved).card =
              (univ.filter fun w => w ∉ s.moved).card := rfl
          have h3 : (killedSetM B \ (multiExileGroupApply B s t spend0).dead).card <
              (killedSetM B \ s.dead).card := by
            apply card_lt_card
            simp only [multiExileGroupApply, hok0.2.2.2.2, ite_true]
            refine Finset.ssubset_iff_subset_ne.2 ⟨fun x hx => by
              simp only [mem_sdiff, mem_insert, not_or] at hx ⊢; exact ⟨hx.1, hx.2.2⟩,
              fun heq => by
                have ht : t ∈ killedSetM B \ s.dead :=
                  mem_sdiff.2 ⟨by simp [killedSetM, hok0.2.2.1], hok0.2.1⟩
                rw [← heq] at ht; simp at ht⟩
          omega
        exact .nonExileGroup t spend0 hno_uncont hok0 hmin0 (ih _ hlt hval0 hr0 rfl)

/-- **Theorem 5 (`reserved_close_dp_complete`)**:
With reserved-hex deferral (`d ∈ R_ex(s)` branched explicitly while `d ∉ R_ex(s)` closes eagerly),
multi-exile cover-signature branching (`sigPick` choosing 1 canonical empty reachable hex per distinct
cover signature), and multi-exile leading blows (unblocked even when `pending = ∅`), pure DP
(`ReservedDPReach`) is BOTH **sound AND complete for ALL cycle-free non-necro-kill complete declarations**
(`MultiExileBoard`; declared movement cycles (`MinionsMove::Cycle` in `game.rs:1674, steps.rs:7972`) occupy
fixed hexes by `Legal.lean::committedStay_always_occupied`, hence are never usable as combat-exile relays)! -/
theorem reserved_close_dp_complete (B : MultiExileBoard U E H)
    (hwf : MultiBoardWellFormed B) (_hnn : NoNecroTargetM B)
    (sigPick : U → MultiExileSt U E H → (E → ℕ) → Option H)
    (hpick : ValidSigPicker B sigPick) :
    MultiExileReach B (multiExileStart B) ↔
    ReservedDPReach B sigPick (multiExileStart B) :=
  ⟨reservedDPReach_of_multiExileReach B hwf sigPick hpick (validMultiSt_start B),
   multiExileReach_of_reservedDPReach B hpick⟩

/-- **Exact `sat_fallback` Gap = `∅`**:
The set of realizable cycle-free non-necro-kill complete declarations (`MultiExileBoard`) missed by
`ReservedDPReach` is strictly empty! -/
theorem sat_fallback_gap_empty :
    { B : MultiExileBoard U E H |
      MultiBoardWellFormed B ∧ NoNecroTargetM B ∧
      MultiExileReach B (multiExileStart B) ∧
      ∃ sigPick, ValidSigPicker B sigPick ∧ ¬ ReservedDPReach B sigPick (multiExileStart B) } = ∅ := by
  ext B
  simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
  rintro ⟨hwf, hnn, hr, sigPick, hpick, hndp⟩
  exact hndp ((reserved_close_dp_complete B hwf hnn sigPick hpick).1 hr)

end MultiExileNarrow

/-! ## Part 6: Theorem 6 (`strict_necessity_witnesses`) — Tightness of the 3 Narrowing Refinements

We construct three minimal concrete finite witnesses proving that dropping ANY of the 3 refinements
causes genuine false negatives on realizable cycle-free non-necro-kill complete declarations (while
`ReservedDPReach` realizes all three):

1. **Gap A (`gapAContestedBoard`, 2 units, 1 enemy, 3 hexes)**: Contested relay hex `2 ∈ R_ex(start)` shared
   by combat exile `R` (`dest = none`) and non-exiled mover `P` (`dest = some 2`). Old eager `close()`
   moves `P → 2` immediately and enters an unrealizable state.
2. **Gap B (`gapBCoverSigBoard`, 2 units, 3 enemies, 4 hexes)**: Multi-attacker combat exile `R` (`cap = 2`,
   origin `0`) with two empty reachable relay hexes `1` (covering `{t0, t1}`) and `2` (covering `{t0, t2}`),
   plus staying non-exiled unit `S` at hex `3` covering `t1`. Both hex `1` and hex `2` have **equal cover
   count = 2** (exact tie `(1, false) == (1, false)` for `steps.rs:7788-7838` `exile_strike_hex_multi`!),
   yet distinct cover signatures (`{t0, t1}` vs `{t0, t2}`): picking hex `1` enters an unrealizable state
   (leaving `t2` unkillable), while hex `2` realizes the board.
3. **Gap C (`gapCExileChainBoard`, 2 units, 1 enemy, 2 hexes)**: 2-exile leading-blow chain with
   **`pending = ∅`** (zero non-exiled movers): `R1` at hex `0` (`dmg = 2`, immobile) must strike `E`
   (`hp = 4`) with a non-killing leading blow and exile so `R2` at hex `1` can relay onto hex `0` and
   finish `E`. Old DP skipping leading blows when `pending == 0` fails completely (and early exile without
   a leading blow is unrealizable).
-/

section TightnessWitnesses

open Minions.MultiDP

/-! ### Witness 1 (Gap A): Contested Relay Hex -/

def gapAContestedBoard : MultiExileBoard (Fin 2) (Fin 1) (Fin 3) where
  orig u := if u = 0 then 0 else 1
  orig_inj := by intro u v h; fin_cases u <;> fin_cases v <;> simp_all
  dest u := if u = 0 then none else some 2
  allowExile := true
  isNecro _ := false
  reach _ h _ := h == 2
  initCap _ := 1
  hitDmg _ h _ := if h = 2 then 2 else 0
  hp _ := 4
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

theorem gapA_wellFormed :
    MultiBoardWellFormed gapAContestedBoard ∧ NoNecroTargetM gapAContestedBoard := by
  refine ⟨⟨fun _ _ _ _ _ hr => hr, ?_, fun _ _ => ⟨rfl, rfl⟩⟩, fun _ _ => rfl⟩
  intro u w d hu hw
  fin_cases u <;> fin_cases w <;> simp [gapAContestedBoard] at hu hw ⊢

theorem gapA_hex2_contested :
    (2 : Fin 3) ∈ reservedRelayHexesM gapAContestedBoard (multiExileStart gapAContestedBoard) := by
  simp only [reservedRelayHexesM, mem_biUnion, mem_filter, mem_univ, true_and,
    activeCombatExilesM, mem_sdiff]
  refine ⟨0, ⟨rfl, rfl, by simp [multiExileStart], by simp [multiExileStart], by simp [multiExileStart, gapAContestedBoard]⟩,
    rfl, 0, ⟨by simp [killedSetM, gapAContestedBoard], by simp [multiExileStart]⟩, by simp [gapAContestedBoard]⟩

theorem gapA_eager_close_enabled :
    multiExileEnabled gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 1 2) := by
  refine ⟨⟨1, rfl, by decide⟩, by simp [multiExileStart], by simp [multiExileStart], rfl, ?_, ?_⟩
  · intro w; fin_cases w <;> simp [multiExileStart, gapAContestedBoard]
  · intro d hd; simp [gapAContestedBoard] at hd; exact hd

private def gapABlockedInv (s : MultiExileSt (Fin 2) (Fin 1) (Fin 3)) : Prop :=
  s.pos 1 = some 2 ∧ s.pos 0 ≠ some 2 ∧ (0 : Fin 1) ∉ s.dead ∧
    s.acc 0 + 2 * s.remCap 1 ≤ 2

private theorem gapA_not_reach_of_inv {s : MultiExileSt (Fin 2) (Fin 1) (Fin 3)}
    (hinv : gapABlockedInv s) : ¬ MultiExileReach gapAContestedBoard s := by
  intro hr
  induction hr with
  | @done s hg =>
    rcases hg with ⟨e, _, hne⟩ | ⟨_, hk⟩
    · simp [gapAContestedBoard] at hne
    · exact hinv.2.2.1 (hk 0 rfl)
  | @step s a ha _ ih =>
    obtain ⟨hp1, hp0, hnd, hacc⟩ := hinv
    cases a with
    | move u h =>
      obtain ⟨_, _, _, hreach, hempty, _⟩ := ha
      have hh2 : h = 2 := by simpa [gapAContestedBoard] using hreach
      subst hh2
      exact absurd hp1 (hempty 1)
    | exile u =>
      obtain ⟨_, _, hdest, _⟩ := ha
      have hu0 : u = 0 := by fin_cases u <;> simp [gapAContestedBoard] at hdest ⊢
      subst hu0
      exact ih ⟨by simp [multiExileApply, hp1], by simp [multiExileApply], hnd, hacc⟩
    | atk u e =>
      obtain ⟨h, hpos, hcap, _, _, _, hdmg⟩ := ha
      have he0 : e = 0 := by fin_cases e; rfl
      subst he0
      have hh2 : h = 2 := by by_contra hne; simp [gapAContestedBoard, hne] at hdmg
      subst hh2
      have hu1 : u = 1 := by fin_cases u; exact absurd hpos hp0; rfl
      subst hu1
      have hnotkill : ¬ (4 ≤ s.acc 0 + 2) := by omega
      refine ih ⟨hp1, hp0, ?_, ?_⟩
      · simp [multiExileApply, hp1, gapAContestedBoard, hnotkill, hnd]
      · simp only [multiExileApply, hp1, gapAContestedBoard, ite_true, Function.update_self]; omega

theorem gapA_eager_close_unrealizable :
    ¬ MultiExileReach gapAContestedBoard
      (multiExileApply gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 1 2)) := by
  apply gapA_not_reach_of_inv
  refine ⟨by simp [multiExileApply], by simp [multiExileApply, multiExileStart, gapAContestedBoard],
    by simp [multiExileApply, multiExileStart],
    by simp [multiExileApply, multiExileStart, gapAContestedBoard]⟩

theorem gapA_realizable :
    MultiExileReach gapAContestedBoard (multiExileStart gapAContestedBoard) := by
  have h1 : multiExileEnabled gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 0 2) :=
    ⟨⟨0, rfl, by decide⟩, by simp [multiExileStart], by simp [multiExileStart], rfl,
     fun w => by fin_cases w <;> simp [multiExileStart, gapAContestedBoard],
     fun d hd => by simp [gapAContestedBoard] at hd⟩
  refine .step (.move 0 2) h1 ?_
  let s1 := multiExileApply gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 0 2)
  have h2 : multiExileEnabled gapAContestedBoard s1 (.atk 0 0) :=
    ⟨2, by simp [s1, multiExileApply], by simp [s1, multiExileApply, multiExileStart, gapAContestedBoard],
     fun d hd => by simp [gapAContestedBoard] at hd, by simp [s1, multiExileApply, multiExileStart],
     rfl, by simp [gapAContestedBoard]⟩
  refine .step (.atk 0 0) h2 ?_
  let s2 := multiExileApply gapAContestedBoard s1 (.atk 0 0)
  have h3 : multiExileEnabled gapAContestedBoard s2 (.exile 0) :=
    ⟨rfl, rfl, rfl, by simp [s2, s1, multiExileApply]⟩
  refine .step (.exile 0) h3 ?_
  let s3 := multiExileApply gapAContestedBoard s2 (.exile 0)
  have h4 : multiExileEnabled gapAContestedBoard s3 (.move 1 2) :=
    ⟨⟨1, by simp [s3, s2, s1, multiExileApply, multiExileStart, gapAContestedBoard], by decide⟩,
     by simp [s3, s2, s1, multiExileApply, multiExileStart],
     by simp [s3, s2, s1, multiExileApply, multiExileStart], rfl,
     fun w => by fin_cases w <;> simp [s3, s2, s1, multiExileApply, multiExileStart, gapAContestedBoard],
     fun d hd => by simp [gapAContestedBoard] at hd; exact hd⟩
  refine .step (.move 1 2) h4 ?_
  let s4 := multiExileApply gapAContestedBoard s3 (.move 1 2)
  have h5 : multiExileEnabled gapAContestedBoard s4 (.atk 1 0) :=
    ⟨2, by simp [s4, multiExileApply],
     by simp [s4, s3, s2, s1, multiExileApply, multiExileStart, gapAContestedBoard],
     fun _ _ _ => by simp [s4, multiExileApply],
     by simp [s4, s3, s2, s1, multiExileApply, multiExileStart, gapAContestedBoard],
     rfl, by simp [gapAContestedBoard]⟩
  refine .step (.atk 1 0) h5 (.done (Or.inr ⟨?_, ?_⟩))
  · intro u; fin_cases u <;> simp [multiExileApply, multiExileStart, gapAContestedBoard]
  · intro e _; fin_cases e; simp [multiExileApply, multiExileStart, gapAContestedBoard]

/-! ### Witness 2 (Gap B): Multi-Exile Distinct Cover Signatures Tying `exile_strike_hex_multi` -/

/-- Minimal 2-unit, 3-enemy, 4-hex witness defeating `steps.rs:7788-7838` `exile_strike_hex_multi`:
* Unit `0` (`R`, combat-exiled multi-attacker, `cap = 2`, `dest = none`): starts at hex `0`, can relay to
  hex `1` (hitting `{t0, t1}`) or hex `2` (hitting `{t0, t2}`).
* Unit `1` (`S`, staying non-exiled unit, `cap = 1`, `orig = 3`, `dest = some 3`): hits ONLY `t1` from hex `3`.
* Targets `t0 (0), t1 (1), t2 (2)`: all `hp = 1`, `kill = true`, `necro = false`.
* Hexes `1` and `2` tie identically on `exile_strike_hex_multi`'s `(cover_count, h == orig)` heuristic
  (both cover `2` alive targets and neither is `orig`), so greedy selection keeps hex `1` and fails (`t2`
  becomes unkillable); cover-signature branching tries both `{t0, t1}` and `{t0, t2}` and succeeds via hex `2`! -/
def gapBCoverSigBoard : MultiExileBoard (Fin 2) (Fin 3) (Fin 4) where
  orig u := if u = 0 then 0 else 3
  orig_inj := by intro u v h; fin_cases u <;> fin_cases v <;> simp_all
  dest u := if u = 0 then none else some 3
  allowExile := true
  isNecro _ := false
  reach u h _ := u == 0 && (h == 1 || h == 2)
  initCap u := if u = 0 then 2 else 1
  hitDmg u h e :=
    if u = 0 ∧ h = 1 ∧ (e = 0 ∨ e = 1) then 1
    else if u = 0 ∧ h = 2 ∧ (e = 0 ∨ e = 2) then 1
    else if u = 1 ∧ h = 3 ∧ e = 1 then 1
    else 0
  hp _ := 1
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

theorem gapB_wellFormed :
    MultiBoardWellFormed gapBCoverSigBoard ∧ NoNecroTargetM gapBCoverSigBoard := by
  refine ⟨⟨fun _ _ _ _ _ hr => hr, ?_, fun _ _ => ⟨rfl, rfl⟩⟩, fun _ _ => rfl⟩
  intro u w d hu hw
  fin_cases u <;> fin_cases w <;> simp [gapBCoverSigBoard] at hu hw ⊢

/-- Hexes `1` and `2` have **equal cover count = 2** (exact tie for `exile_strike_hex_multi`!) yet
**distinct cover signatures** (`{t0, t1}` vs `{t0, t2}`). -/
theorem gapB_equal_coverCount_distinct_coverSigs :
    (univ.filter fun e => 0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 1 e).card =
      (univ.filter fun e => 0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 2 e).card ∧
    coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 1 ≠
      coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 2 := by
  constructor
  · have h1 : (univ.filter fun e : Fin 3 =>
        0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 1 e) = {0, 1} := by
      ext e; fin_cases e <;> simp [coverSig, killedSetM, multiExileStart, gapBCoverSigBoard]
    have h2 : (univ.filter fun e : Fin 3 =>
        0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 2 e) = {0, 2} := by
      ext e; fin_cases e <;> simp [coverSig, killedSetM, multiExileStart, gapBCoverSigBoard]
    rw [h1, h2]; decide
  · intro heq
    have h2 := congrFun heq 2
    simp [coverSig, killedSetM, multiExileStart, gapBCoverSigBoard] at h2

theorem gapB_greedy_hex1_enabled :
    multiExileEnabled gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 1) := by
  refine ⟨⟨0, rfl, by decide⟩, by simp [multiExileStart], by simp [multiExileStart], rfl, ?_, ?_⟩
  · intro w; fin_cases w <;> simp [multiExileStart, gapBCoverSigBoard]
  · intro d hd; simp [gapBCoverSigBoard] at hd

theorem gapB_greedy_hex1_unrealizable :
    ¬ MultiExileReach gapBCoverSigBoard
      (multiExileApply gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 1)) := by
  suffices ∀ s, MultiExileReach gapBCoverSigBoard s →
      (s.pos 0 ≠ some 2 ∧ (0 : Fin 2) ∈ s.moved ∧ (2 : Fin 3) ∉ s.dead) → False from
    fun hr => this _ hr ⟨by simp [multiExileApply], by simp [multiExileApply], by simp [multiExileApply, multiExileStart]⟩
  intro s hr
  induction hr with
  | done hg =>
    rintro ⟨_, _, hnd⟩
    rcases hg with ⟨e, _, hne⟩ | ⟨_, hk⟩
    · simp [gapBCoverSigBoard] at hne
    · exact hnd (hk 2 rfl)
  | @step s a ha _ ih =>
    rintro ⟨hp2, hm0, hnd⟩
    cases a with
    | move u h =>
      obtain ⟨_, hnm, _, hreach, _, _⟩ := ha
      rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
      · exact absurd hm0 hnm
      · simp [gapBCoverSigBoard] at hreach
    | exile u =>
      obtain ⟨_, _, hdest, _⟩ := ha
      rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
      · exact ih ⟨by simp [multiExileApply], hm0, hnd⟩
      · simp [gapBCoverSigBoard] at hdest
    | atk u e =>
      obtain ⟨h, hpos, _, _, _, _, hdmg⟩ := ha
      by_cases he2 : e = 2
      · subst he2
        rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
        · have hh2 : h = 2 := by by_contra hne; simp [gapBCoverSigBoard, hne] at hdmg
          exact absurd (hh2 ▸ hpos) hp2
        · simp [gapBCoverSigBoard] at hdmg
      · exact ih ⟨hp2, hm0, by simp only [multiExileApply]; split_ifs <;> simp [Ne.symm he2, hnd]⟩

theorem gapB_realizable :
    MultiExileReach gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) := by
  -- 1. R (0) moves to relay hex 2 (covering {t0, t2})
  have h1 : multiExileEnabled gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 2) :=
    ⟨⟨0, rfl, by decide⟩, by simp [multiExileStart], by simp [multiExileStart], rfl,
     fun w => by fin_cases w <;> simp [multiExileStart, gapBCoverSigBoard],
     fun d hd => by simp [gapBCoverSigBoard] at hd⟩
  refine .step (.move 0 2) h1 ?_
  let s1 := multiExileApply gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 2)
  -- 2. R (0) kills t0 (0) from hex 2
  have h2 : multiExileEnabled gapBCoverSigBoard s1 (.atk 0 0) :=
    ⟨2, by simp [s1, multiExileApply], by simp [s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     fun d hd => by simp [gapBCoverSigBoard] at hd, by simp [s1, multiExileApply, multiExileStart],
     rfl, by simp [gapBCoverSigBoard]⟩
  refine .step (.atk 0 0) h2 ?_
  let s2 := multiExileApply gapBCoverSigBoard s1 (.atk 0 0)
  -- 3. R (0) kills t2 (2) from hex 2
  have h3 : multiExileEnabled gapBCoverSigBoard s2 (.atk 0 2) :=
    ⟨2, by simp [s2, s1, multiExileApply],
     by simp [s2, s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     fun d hd => by simp [gapBCoverSigBoard] at hd,
     by simp [s2, s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     rfl, by simp [gapBCoverSigBoard]⟩
  refine .step (.atk 0 2) h3 ?_
  let s3 := multiExileApply gapBCoverSigBoard s2 (.atk 0 2)
  -- 4. R (0) exiles from hex 2
  have h4 : multiExileEnabled gapBCoverSigBoard s3 (.exile 0) :=
    ⟨rfl, rfl, rfl, by simp [s3, s2, s1, multiExileApply]⟩
  refine .step (.exile 0) h4 ?_
  let s4 := multiExileApply gapBCoverSigBoard s3 (.exile 0)
  -- 5. Staying unit S (1) kills t1 (1) from hex 3 -> goal reached!
  have h5 : multiExileEnabled gapBCoverSigBoard s4 (.atk 1 1) :=
    ⟨3, by simp [s4, s3, s2, s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     by simp [s4, s3, s2, s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     fun d hd hne => by simp [gapBCoverSigBoard] at hd; exact absurd hd.symm hne,
     by simp [s4, s3, s2, s1, multiExileApply, multiExileStart, gapBCoverSigBoard],
     rfl, by simp [gapBCoverSigBoard]⟩
  refine .step (.atk 1 1) h5 (.done (Or.inr ⟨?_, ?_⟩))
  · intro u; fin_cases u <;> simp [multiExileApply, multiExileStart, gapBCoverSigBoard]
  · intro e _; fin_cases e <;> simp [multiExileApply, multiExileStart, gapBCoverSigBoard]

/-! ### Witness 3 (Gap C): 2-Exile Leading-Blow Chain with `pending = ∅` -/

def gapCExileChainBoard : MultiExileBoard (Fin 2) (Fin 1) (Fin 2) where
  orig u := if u = 0 then 0 else 1
  orig_inj := by intro u v h; fin_cases u <;> fin_cases v <;> simp_all
  dest _ := none
  allowExile := true
  isNecro _ := false
  reach u h _ := u == 1 && h == 0
  initCap _ := 1
  hitDmg _ h _ := if h = 0 then 2 else 0
  hp _ := 4
  hp_pos _ := by norm_num
  kill _ := true
  necro _ := false

theorem gapC_wellFormed :
    MultiBoardWellFormed gapCExileChainBoard ∧ NoNecroTargetM gapCExileChainBoard :=
  ⟨⟨fun _ _ _ _ _ hr => hr, fun _ _ _ hu => by simp [gapCExileChainBoard] at hu,
    fun _ _ => ⟨rfl, rfl⟩⟩, fun _ _ => rfl⟩

/-- `pending = ∅` on `gapCExileChainBoard` (zero non-exiled units!). -/
theorem gapC_pending_empty : ∀ u d, gapCExileChainBoard.dest u ≠ some d := by
  intro u d hd; simp [gapCExileChainBoard] at hd

/-- Supply bound on `gapCExileChainBoard`: remaining HP on `E` can never exceed `2 * (onBoardCap 0 + onBoardCap 1)`. -/
private theorem gapC_supply_bound {s : MultiExileSt (Fin 2) (Fin 1) (Fin 2)}
    (hr : MultiExileReach gapCExileChainBoard s) :
    (if (0 : Fin 1) ∈ s.dead then 0 else 4 - s.acc 0) ≤
      (if (s.pos 0).isSome then 2 * s.remCap 0 else 0) +
      (if (s.pos 1).isSome then 2 * s.remCap 1 else 0) := by
  induction hr with
  | done hg =>
    rcases hg with ⟨e, _, hne⟩ | ⟨_, hk⟩
    · simp [gapCExileChainBoard] at hne
    · simp [hk 0 rfl]
  | @step s a ha _ ih =>
    cases a with
    | move u h =>
      obtain ⟨⟨c, hpos, _⟩, _, _, _, _, _⟩ := ha
      rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
      · have hne10 : (1 : Fin 2) ≠ 0 := by decide
        simp only [multiExileApply, Function.update_self, Function.update_of_ne hne10,
          Option.isSome_some, ite_true] at ih
        simp only [hpos, Option.isSome_some, ite_true]
        exact ih
      · have hne01 : (0 : Fin 2) ≠ 1 := by decide
        simp only [multiExileApply, Function.update_self, Function.update_of_ne hne01,
          Option.isSome_some, ite_true] at ih
        simp only [hpos, Option.isSome_some, ite_true]
        exact ih
    | exile u =>
      rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
      · have hne10 : (1 : Fin 2) ≠ 0 := by decide
        simp only [multiExileApply, Function.update_self, Function.update_of_ne hne10,
          Option.isSome_none, Bool.false_eq_true, ite_false, zero_add] at ih
        exact le_trans ih (Nat.le_add_left _ _)
      · have hne01 : (0 : Fin 2) ≠ 1 := by decide
        simp only [multiExileApply, Function.update_self, Function.update_of_ne hne01,
          Option.isSome_none, Bool.false_eq_true, ite_false, add_zero] at ih
        exact le_trans ih (Nat.le_add_right _ _)
    | atk u e =>
      obtain ⟨h, hpos, hcap, _, hnd, _, hdmg⟩ := ha
      have he0 : e = 0 := by fin_cases e; rfl
      subst he0
      have hh0 : h = 0 := by by_contra hne; simp [gapCExileChainBoard, hne] at hdmg
      subst hh0
      simp only [multiExileApply, hpos, gapCExileChainBoard, ite_true, Function.update_self] at ih
      simp only [hnd, ite_false]
      have hstep : 4 - s.acc 0 ≤
          (if (0 : Fin 1) ∈ (if 4 ≤ s.acc 0 + 2 then insert (0 : Fin 1) s.dead else s.dead)
            then 0 else 4 - (s.acc 0 + 2)) + 2 := by
        by_cases h4 : 4 ≤ s.acc 0 + 2
        · simp only [h4, ite_true, mem_insert, true_or]; omega
        · simp only [h4, ite_false, hnd]; omega
      rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
      · have hne10 : (1 : Fin 2) ≠ 0 := by decide
        simp only [hpos, Option.isSome_some, ite_true, Function.update_self,
          Function.update_of_ne hne10] at ih ⊢
        omega
      · have hne01 : (0 : Fin 2) ≠ 1 := by decide
        simp only [hpos, Option.isSome_some, ite_true, Function.update_self,
          Function.update_of_ne hne01] at ih ⊢
        omega

theorem gapC_no_move_or_kill_or_early_exile_at_start :
    (∀ u h, ¬ multiExileEnabled gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.move u h)) ∧
    (∀ u e, multiExileEnabled gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk u e) →
      (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk u e)).dead = ∅) ∧
    (¬ MultiExileReach gapCExileChainBoard
      (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.exile 0))) ∧
    (¬ MultiExileReach gapCExileChainBoard
      (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.exile 1))) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro u h ha
    obtain ⟨_, _, _, hreach, hempty, _⟩ := ha
    fin_cases u <;> fin_cases h <;> simp [gapCExileChainBoard] at hreach
    exact hempty 0 rfl
  · intro u e ha
    obtain ⟨h, hpos, _, _, _, _, hdmg⟩ := ha
    have he0 : e = 0 := by fin_cases e; rfl
    subst he0
    rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
    · simp [multiExileStart, gapCExileChainBoard] at hpos
      subst hpos; simp [multiExileApply, multiExileStart, gapCExileChainBoard]
    · simp [multiExileStart, gapCExileChainBoard] at hpos
      subst hpos; simp [gapCExileChainBoard] at hdmg
  · intro hr
    have h := gapC_supply_bound hr
    simp [multiExileApply, multiExileStart, gapCExileChainBoard] at h
  · intro hr
    have h := gapC_supply_bound hr
    simp [multiExileApply, multiExileStart, gapCExileChainBoard] at h

theorem gapC_realizable :
    MultiExileReach gapCExileChainBoard (multiExileStart gapCExileChainBoard) := by
  -- 1. R1 (0) deals leading blow (2 < 4) from origin hex 0
  have h1 : multiExileEnabled gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk 0 0) :=
    ⟨0, rfl, by simp [multiExileStart, gapCExileChainBoard],
     fun d hd => by simp [gapCExileChainBoard] at hd, by simp [multiExileStart], rfl,
     by simp [gapCExileChainBoard]⟩
  refine .step (.atk 0 0) h1 ?_
  let s1 := multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk 0 0)
  -- 2. R1 (0) exiles from hex 0, vacating hex 0 for R2
  have h2 : multiExileEnabled gapCExileChainBoard s1 (.exile 0) :=
    ⟨rfl, rfl, rfl, by simp [s1, multiExileApply, multiExileStart]⟩
  refine .step (.exile 0) h2 ?_
  let s2 := multiExileApply gapCExileChainBoard s1 (.exile 0)
  -- 3. R2 (1) relays 1 → 0
  have h3 : multiExileEnabled gapCExileChainBoard s2 (.move 1 0) :=
    ⟨⟨1, by simp [s2, s1, multiExileApply, multiExileStart, gapCExileChainBoard], by decide⟩,
     by simp [s2, s1, multiExileApply, multiExileStart],
     by simp [s2, s1, multiExileApply, multiExileStart], rfl,
     fun w => by fin_cases w <;> simp [s2, s1, multiExileApply, multiExileStart, gapCExileChainBoard],
     fun d hd => by simp [gapCExileChainBoard] at hd⟩
  refine .step (.move 1 0) h3 ?_
  let s3 := multiExileApply gapCExileChainBoard s2 (.move 1 0)
  -- 4. R2 (1) finishes E (0) from hex 0 (acc = 4 >= 4 -> E dies!)
  have h4 : multiExileEnabled gapCExileChainBoard s3 (.atk 1 0) :=
    ⟨0, by simp [s3, multiExileApply],
     by simp [s3, s2, s1, multiExileApply, multiExileStart, gapCExileChainBoard],
     fun d hd => by simp [gapCExileChainBoard] at hd,
     by simp [s3, s2, s1, multiExileApply, multiExileStart, gapCExileChainBoard],
     rfl, by simp [gapCExileChainBoard]⟩
  refine .step (.atk 1 0) h4 ?_
  let s4 := multiExileApply gapCExileChainBoard s3 (.atk 1 0)
  -- 5. R2 (1) exiles from hex 0 -> goal reached!
  have h5 : multiExileEnabled gapCExileChainBoard s4 (.exile 1) :=
    ⟨rfl, rfl, rfl, by simp [s4, s3, multiExileApply]⟩
  refine .step (.exile 1) h5 (.done (Or.inr ⟨?_, ?_⟩))
  · intro u; fin_cases u <;> simp [multiExileApply, gapCExileChainBoard]
  · intro e _; fin_cases e; simp [multiExileApply, multiExileStart, gapCExileChainBoard]

/-- **Theorem 6 (`strict_necessity_witnesses`)**:
Minimal concrete finite witnesses proving that ALL THREE narrowing refinements are strictly necessary
(dropping any one produces a genuine false negative on a realizable non-necro-kill complete declaration,
whereas `ReservedDPReach` solves all three):
1. **Gap A (`gapAContestedBoard`)**: Contested relay hex `2 ∈ R_ex(start)` — eager `close()` fails.
2. **Gap B (`gapBCoverSigBoard`)**: Distinct cover signatures on hexes `1` and `2` — single-hex greedy
   relay fails.
3. **Gap C (`gapCExileChainBoard`)**: 2-exile leading-blow chain with `pending = ∅` — skipping leading
   blows when `pending = ∅` fails (no move, no 1-step kill, and no early exile without leading blow works). -/
theorem strict_necessity_witnesses :
    -- Gap A (contested relay hex)
    (MultiExileReach gapAContestedBoard (multiExileStart gapAContestedBoard) ∧
      (∀ sigPick, ValidSigPicker gapAContestedBoard sigPick →
        ReservedDPReach gapAContestedBoard sigPick (multiExileStart gapAContestedBoard)) ∧
      (2 : Fin 3) ∈ reservedRelayHexesM gapAContestedBoard (multiExileStart gapAContestedBoard) ∧
      multiExileEnabled gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 1 2) ∧
      ¬ MultiExileReach gapAContestedBoard
        (multiExileApply gapAContestedBoard (multiExileStart gapAContestedBoard) (.move 1 2))) ∧
    -- Gap B (multi-exile distinct cover signatures tying `exile_strike_hex_multi`!)
    (MultiExileReach gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) ∧
      (∀ sigPick, ValidSigPicker gapBCoverSigBoard sigPick →
        ReservedDPReach gapBCoverSigBoard sigPick (multiExileStart gapBCoverSigBoard)) ∧
      (univ.filter fun e => 0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 1 e).card =
        (univ.filter fun e => 0 < coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 2 e).card ∧
      coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 1 ≠
        coverSig gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) 0 2 ∧
      multiExileEnabled gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 1) ∧
      ¬ MultiExileReach gapBCoverSigBoard
        (multiExileApply gapBCoverSigBoard (multiExileStart gapBCoverSigBoard) (.move 0 1))) ∧
    -- Gap C (2-exile leading-blow chain with `pending = ∅`)
    (MultiExileReach gapCExileChainBoard (multiExileStart gapCExileChainBoard) ∧
      (∀ sigPick, ValidSigPicker gapCExileChainBoard sigPick →
        ReservedDPReach gapCExileChainBoard sigPick (multiExileStart gapCExileChainBoard)) ∧
      (∀ u d, gapCExileChainBoard.dest u ≠ some d) ∧
      (∀ u h, ¬ multiExileEnabled gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.move u h)) ∧
      (∀ u e, multiExileEnabled gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk u e) →
        (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.atk u e)).dead = ∅) ∧
      ¬ MultiExileReach gapCExileChainBoard
        (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.exile 0)) ∧
      ¬ MultiExileReach gapCExileChainBoard
        (multiExileApply gapCExileChainBoard (multiExileStart gapCExileChainBoard) (.exile 1))) := by
  refine ⟨⟨gapA_realizable,
      fun sp hp => (reserved_close_dp_complete gapAContestedBoard gapA_wellFormed.1 gapA_wellFormed.2 sp hp).1 gapA_realizable,
      gapA_hex2_contested, gapA_eager_close_enabled, gapA_eager_close_unrealizable⟩,
    ⟨gapB_realizable,
      fun sp hp => (reserved_close_dp_complete gapBCoverSigBoard gapB_wellFormed.1 gapB_wellFormed.2 sp hp).1 gapB_realizable,
      gapB_equal_coverCount_distinct_coverSigs.1, gapB_equal_coverCount_distinct_coverSigs.2,
      gapB_greedy_hex1_enabled, gapB_greedy_hex1_unrealizable⟩,
    ⟨gapC_realizable,
      fun sp hp => (reserved_close_dp_complete gapCExileChainBoard gapC_wellFormed.1 gapC_wellFormed.2 sp hp).1 gapC_realizable,
      gapC_pending_empty, gapC_no_move_or_kill_or_early_exile_at_start.1,
      gapC_no_move_or_kill_or_early_exile_at_start.2.1,
      gapC_no_move_or_kill_or_early_exile_at_start.2.2.1,
      gapC_no_move_or_kill_or_early_exile_at_start.2.2.2⟩⟩

end TightnessWitnesses

end Minions.RealizerNarrow

