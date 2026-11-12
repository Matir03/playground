import Mathlib

/-!
# The three-verdict legality decision on lattice nodes (`legal.rs`, 2026-11-12)

A lattice node commits some enemies to be removed (killed or unsummoned) or to stay, and some friends to end on
given hexes; the rest is open. `legal::decide` accepts (an action list replayed through the game rules: sound by
`certCheck_sound` in `Contract.lean`), rejects, or leaves the node undecided. This file is about the rejections and
the running time.

## The relaxation

Rejections are sound if they only use facts true of every legal turn. We model a legal turn by what it *must*
contain -- a `Run`:

* the removed enemies `R`, each at some time `rank`;
* for every friend at most one attack (`atk u = some (h, e)`: from hex `h`, on the removed enemy `e`), the hexes of
  different attackers distinct (an attacker stands on its hex for the rest of the turn: a unit never moves after
  attacking), and no attacker on a hex another friend is committed to end on;
* every attacker's hex reachable once the enemies removed *before* its target are gone (`opens`, monotone: more dead
  enemies never close a path; a living enemy on the hex itself must be among them);
* every removed enemy receives at least `need e` from its attackers (`dmg u h e`: the damage `u` deals `e` from `h` --
  0 out of range, for a lumbering unit away from its origin, or for a committed friend away from its committed hex;
  an unsummon of a non-persistent unit counts as `need e`);
* no enemy committed to stay is removed, every enemy committed to be removed is, and every committed friend can reach
  its hex once `R` is gone.

Every legal turn that does not end by killing the enemy necromancer gives a `Run` (drop the attacks on enemies that
survive; they only use up attackers). Everything below quantifies over `Run`s, so it holds for every such turn.
What a `Run` leaves out -- the order of moves, friends occupying hexes, the exact path chosen -- is what makes the
decision incomplete: `legal::decide` is undecided exactly when these relaxations pass and its construction fails
(`Undecided` below).
-/

namespace Minions.Legal

open Finset

variable {U E H : Type} [Fintype U] [Fintype E] [Fintype H] [DecidableEq U] [DecidableEq E] [DecidableEq H]

/-- A lattice node's commitments, in a fixed turn start. -/
structure Geo (U E H : Type) [Fintype U] [Fintype E] [Fintype H] [DecidableEq U] [DecidableEq E] [DecidableEq H] where
  /-- Damage friend `u` deals enemy `e` attacking from hex `h` (0 if it cannot). -/
  dmg : U → H → E → ℕ
  /-- What removing `e` takes. -/
  need : E → ℕ
  /-- Friend `u` can stand on hex `h` once the enemies `D` are gone. -/
  opens : U → H → Finset E → Bool
  opens_mono : ∀ u h D D', D ⊆ D' → opens u h D = true → opens u h D' = true
  /-- Committed to stay. -/
  stay : E → Bool
  /-- Committed to be removed. -/
  remove : E → Bool
  /-- A friend's committed final hex. -/
  dest : U → Option H

variable (G : Geo U E H)

/-- What friend `u` contributes to enemy `e` under the attack map `atk`. -/
def dealt (atk : U → Option (H × E)) (u : U) (e : E) : ℕ :=
  match atk u with
  | some (h, e') => if e' = e then G.dmg u h e else 0
  | none => 0

/-- What every legal turn (not ending by a necromancer kill) contains. -/
structure Run where
  R : Finset E
  rank : E → ℕ
  atk : U → Option (H × E)
  hex_inj : ∀ u v h e e', atk u = some (h, e) → atk v = some (h, e') → u = v
  atk_ok : ∀ u h e, atk u = some (h, e) → e ∈ R ∧ G.opens u h (R.filter fun x => rank x < rank e) = true
  atk_dest : ∀ u v h e, atk u = some (h, e) → G.dest v = some h → v = u
  dmg_ok : ∀ e ∈ R, G.need e ≤ ∑ u, dealt G atk u e
  stay_ok : ∀ e ∈ R, G.stay e = false
  remove_ok : ∀ e, G.remove e = true → e ∈ R
  dest_ok : ∀ u h, G.dest u = some h → G.opens u h R = true
  /-- Where every friend ends the turn: distinct hexes, each reachable with `R` gone (a friend that stays ends on its
  own hex, which always opens), an attacker where it attacked from, a committed friend on its hex. -/
  fin : U → H
  fin_inj : Function.Injective fin
  fin_opens : ∀ u, G.opens u (fin u) R = true
  fin_atk : ∀ u h e, atk u = some (h, e) → fin u = h
  fin_dest : ∀ u h, G.dest u = some h → fin u = h

/-- The node has a legal completion (in the relaxed sense). -/
def Feasible : Prop := Nonempty (Run G)

/-! ## Layers -/

/-- The most friend `u` can deal `e` from hex `h` with the enemies `D` gone. -/
def best (D : Finset E) (e : E) (h : H) : ℕ := univ.sup fun u => if G.opens u h D = true then G.dmg u h e else 0

/-- One round of the layer computation (`legal::layers`): add every enemy not committed to stay whose neighbouring
hexes, each with its best attacker, could deal what it needs once `D` is gone. -/
def step (D : Finset E) : Finset E :=
  D ∪ univ.filter fun e => G.stay e = false ∧ G.need e ≤ ∑ h, best G D e h

/-- The layers so far after `k` rounds. -/
def iter : ℕ → Finset E
  | 0 => ∅
  | k + 1 => step G (iter k)

theorem best_mono {D D' : Finset E} (hD : D ⊆ D') (e : E) (h : H) : best G D e h ≤ best G D' e h := by
  unfold best
  apply Finset.sup_le
  intro u _
  by_cases ho : G.opens u h D = true
  · have := G.opens_mono u h D D' hD ho
    calc (if G.opens u h D = true then G.dmg u h e else 0) = G.dmg u h e := by simp [ho]
      _ = (if G.opens u h D' = true then G.dmg u h e else 0) := by simp [this]
      _ ≤ _ := Finset.le_sup (f := fun u => if G.opens u h D' = true then G.dmg u h e else 0) (mem_univ u)
  · simp [ho]

theorem subset_step (D : Finset E) : D ⊆ step G D := subset_union_left

theorem step_mono {D D' : Finset E} (hD : D ⊆ D') : step G D ⊆ step G D' := by
  intro e he
  unfold step at he ⊢
  rcases mem_union.1 he with h | h
  · exact mem_union_left _ (hD h)
  · simp only [mem_filter, mem_univ, true_and] at h
    refine mem_union_right _ ?_
    simp only [mem_filter, mem_univ, true_and]
    exact ⟨h.1, h.2.trans (sum_le_sum fun x _ => best_mono G hD e x)⟩

theorem iter_succ_sub (k : ℕ) : iter G k ⊆ iter G (k + 1) := subset_step G _

theorem iter_mono {j k : ℕ} (h : j ≤ k) : iter G j ⊆ iter G k := by
  induction h with
  | refl => exact Subset.rfl
  | step _ ih => exact ih.trans (iter_succ_sub G _)

theorem iter_stable {k : ℕ} (hk : iter G (k + 1) = iter G k) : ∀ j, k ≤ j → iter G j = iter G k := by
  intro j hj
  induction hj with
  | refl => rfl
  | step _ ih => show step G (iter G _) = _; rw [ih]; exact hk

/-- While the rounds keep adding enemies, after `m` rounds at least `m` are in. -/
theorem card_iter_ge (m : ℕ) (h : ∀ k < m, iter G (k + 1) ≠ iter G k) : m ≤ (iter G m).card := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    have hm := ih fun k hk => h k (Nat.lt_succ_of_lt hk)
    have hss : iter G m ⊂ iter G (m + 1) :=
      ssubset_of_subset_of_ne (iter_succ_sub G m) (fun he => h m (Nat.lt_succ_self m) he.symm)
    have := card_lt_card hss
    omega

/-- **The layers are done after `|E|` rounds** (`legal::layers` stops at the first round adding nothing, so it runs
at most `|E| + 1` rounds). -/
theorem iter_card_fixed : step G (iter G (Fintype.card E)) = iter G (Fintype.card E) := by
  by_contra hne
  have hall : ∀ k < Fintype.card E + 1, iter G (k + 1) ≠ iter G k := by
    intro k hk heq
    have h1 := iter_stable G heq (Fintype.card E + 1) (by omega)
    have h2 := iter_stable G heq (Fintype.card E) (by omega)
    exact hne (by rw [show step G (iter G (Fintype.card E)) = iter G (Fintype.card E + 1) from rfl, h1, h2])
  have := card_iter_ge G (Fintype.card E + 1) hall
  have := card_le_univ (iter G (Fintype.card E + 1))
  omega

/-- The layered enemies: everything the layer computation can ever remove. -/
def lfp : Finset E := iter G (Fintype.card E)

theorem lfp_step : step G (lfp G) = lfp G := iter_card_fixed G

theorem stay_not_lfp_aux (k : ℕ) : ∀ e ∈ iter G k, G.stay e = false := by
  induction k with
  | zero => simp [iter]
  | succ k ih =>
    intro e he
    rcases mem_union.1 he with h | h
    · exact ih e h
    · simp only [mem_filter, mem_univ, true_and] at h
      exact h.1

/-! ## Soundness of the rejections -/

variable {G}

/-- A friend's contribution is at most what its hex allows with the enemies gone that its target's turn had gone. -/
theorem dealt_le_best (r : Run G) {u : U} {h : H} {e : E} (ha : r.atk u = some (h, e))
    {D : Finset E} (hD : r.R.filter (fun x => r.rank x < r.rank e) ⊆ D) : G.dmg u h e ≤ best G D e h := by
  have hop := G.opens_mono u h _ D hD (r.atk_ok u h e ha).2
  calc G.dmg u h e = (if G.opens u h D = true then G.dmg u h e else 0) := by simp [hop]
    _ ≤ best G D e h := Finset.le_sup (f := fun u => if G.opens u h D = true then G.dmg u h e else 0) (mem_univ u)

/-- The attackers of `e` (with positive damage). -/
def attackers (r : Run G) (e : E) : Finset U :=
  univ.filter fun u => ∃ h, r.atk u = some (h, e) ∧ 0 < G.dmg u h e

/-- The hex an attacker attacks from. -/
def hexOf (r : Run G) (u : U) : Option H := (r.atk u).map Prod.fst

theorem sum_dealt_eq (r : Run G) (e : E) :
    ∑ u, dealt G r.atk u e = ∑ u ∈ attackers r e, dealt G r.atk u e := by
  symm
  apply sum_subset (subset_univ _)
  intro u _ hu
  unfold dealt
  cases ha : r.atk u with
  | none => rfl
  | some p =>
    obtain ⟨h, e'⟩ := p
    by_cases he : e' = e
    · subst he
      simp only [attackers, mem_filter, mem_univ, true_and, not_exists, not_and] at hu
      have := hu h ha
      simp
      omega
    · simp [he]

/-- The hex of each attacker of `e`, as a total function on `attackers r e`. -/
theorem attackers_hex (r : Run G) {e : E} {u : U} (hu : u ∈ attackers r e) :
    ∃ h, r.atk u = some (h, e) ∧ 0 < G.dmg u h e := by
  simpa [attackers] using hu

/-- **Layers are sound** (`Reason::Unremovable`): every removed enemy of every run is layered. -/
theorem mem_lfp (r : Run G) : ∀ e ∈ r.R, e ∈ lfp G := by
  -- strong induction on the removal time
  suffices H : ∀ n, ∀ e ∈ r.R, r.rank e = n → e ∈ lfp G from fun e he => H _ e he rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro e he hn
    have hbefore : r.R.filter (fun x => r.rank x < r.rank e) ⊆ lfp G := by
      intro x hx
      rw [mem_filter] at hx
      exact ih (r.rank x) (hn ▸ hx.2) x hx.1 rfl
    -- the attackers' hexes are distinct, so their damage is at most the per-hex bests summed
    have hneed : G.need e ≤ ∑ h, best G (lfp G) e h := by
      have hd := r.dmg_ok e he
      rw [sum_dealt_eq] at hd
      rcases (attackers r e).eq_empty_or_nonempty with h0 | ⟨u0, hu0⟩
      · rw [h0, sum_empty] at hd
        omega
      obtain ⟨h0, _, _⟩ := attackers_hex r hu0
      classical
      let hx : U → H := fun u => match r.atk u with | some (h, _) => h | none => h0
      have hinj : Set.InjOn hx (attackers r e) := by
        intro u hu v hv huv
        obtain ⟨h1, ha1, _⟩ := attackers_hex r hu
        obtain ⟨h2, ha2, _⟩ := attackers_hex r hv
        simp only [hx, ha1, ha2] at huv
        subst huv
        exact r.hex_inj u v h1 e e ha1 ha2
      have hle : ∑ u ∈ attackers r e, dealt G r.atk u e ≤ ∑ u ∈ attackers r e, best G (lfp G) e (hx u) := by
        apply sum_le_sum
        intro u hu
        obtain ⟨h, ha, _⟩ := attackers_hex r hu
        have : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
        rw [this]
        simp only [hx, ha]
        exact dealt_le_best r ha hbefore
      have himg : ∑ u ∈ attackers r e, best G (lfp G) e (hx u) =
          ∑ h ∈ (attackers r e).image hx, best G (lfp G) e h :=
        (sum_image fun u hu v hv h => hinj hu hv h).symm
      have hsub : ∑ h ∈ (attackers r e).image hx, best G (lfp G) e h ≤ ∑ h, best G (lfp G) e h :=
        sum_le_sum_of_subset (subset_univ _)
      omega
    rw [← lfp_step]
    exact mem_union_right _ (by simp [r.stay_ok e he, hneed])

/-- **Committed movers** (`Reason::MoverUnreachable`): a committed friend's hex opens with the layered enemies gone. -/
theorem dest_opens_lfp (r : Run G) {u : U} {h : H} (hd : G.dest u = some h) : G.opens u h (lfp G) = true :=
  G.opens_mono u h _ _ (fun e he => mem_lfp r e he) (r.dest_ok u h hd)

/-- So a node with a committed removal outside the layers, or a committed friend whose hex stays closed even with
every layered enemy gone, has no legal completion. -/
theorem infeasible_of_unlayered {e : E} (hr : G.remove e = true) (he : e ∉ lfp G) : ¬ Feasible G :=
  fun ⟨r⟩ => he (mem_lfp r e (r.remove_ok e hr))

theorem infeasible_of_closed {u : U} {h : H} (hd : G.dest u = some h) (hc : G.opens u h (lfp G) = false) :
    ¬ Feasible G := fun ⟨r⟩ => by simp [dest_opens_lfp r hd] at hc

/-! ## Slot bounds: attackers, hexes and damage

Restricted to what a run's attacks can use: hexes opened by the layered enemies, not committed to another friend. -/

variable (G) in
/-- Friend `u` may attack `e` from `h` in the relaxation (`legal::relaxed_slots`). -/
def slot (u : U) (h : H) (e : E) : Prop :=
  G.opens u h (lfp G) = true ∧ (∀ v, G.dest v = some h → v = u) ∧ 0 < G.dmg u h e

instance (u : U) (h : H) (e : E) : Decidable (slot G u h e) := by unfold slot; infer_instance

variable (G) in
/-- The most friend `u` can deal `e` through some slot. -/
def bestU (e : E) (u : U) : ℕ := univ.sup fun h => if slot G u h e then G.dmg u h e else 0

theorem atk_slot (r : Run G) {u : U} {h : H} {e : E} (ha : r.atk u = some (h, e)) (hd : 0 < G.dmg u h e) :
    slot G u h e := by
  refine ⟨G.opens_mono u h _ _ ?_ (r.atk_ok u h e ha).2, fun v hv => r.atk_dest u v h e ha hv, hd⟩
  intro x hx
  exact mem_lfp r x (mem_filter.1 hx).1

theorem dmg_le_bestU (r : Run G) {u : U} {h : H} {e : E} (ha : r.atk u = some (h, e)) :
    G.dmg u h e ≤ bestU G e u := by
  rcases Nat.eq_zero_or_pos (G.dmg u h e) with h0 | hd
  · omega
  have hs := atk_slot r ha hd
  calc G.dmg u h e = (if slot G u h e then G.dmg u h e else 0) := by simp [hs]
    _ ≤ bestU G e u := Finset.le_sup (f := fun h => if slot G u h e then G.dmg u h e else 0) (mem_univ h)

theorem need_le_attackers (r : Run G) {e : E} (he : e ∈ r.R) :
    G.need e ≤ ∑ u ∈ attackers r e, bestU G e u := by
  have hd := r.dmg_ok e he
  rw [sum_dealt_eq] at hd
  refine hd.trans (sum_le_sum fun u hu => ?_)
  obtain ⟨h, ha, _⟩ := attackers_hex r hu
  have : dealt G r.atk u e = G.dmg u h e := by simp [dealt, ha]
  rw [this]
  exact dmg_le_bestU r ha

theorem attackers_disjoint (r : Run G) {e e' : E} (hne : e ≠ e') : Disjoint (attackers r e) (attackers r e') := by
  rw [Finset.disjoint_left]
  intro u hu hu'
  obtain ⟨h, ha, _⟩ := attackers_hex r hu
  obtain ⟨h', ha', _⟩ := attackers_hex r hu'
  rw [ha] at ha'
  exact hne (Prod.mk.inj (Option.some.inj ha')).2

/-- **The cover certificate** (`Reason::Deficient`, from the max flow's minimum cut): if `m e` is at most the size of
every set of friends whose best damages reach `need e` (the fewest attackers `e` needs), and the friends `A` and
hexes `B` meet every slot of the targets `T`, then every run removing `T` has `∑_{e ∈ T} m e ≤ |A| + |B|`. A node
whose committed (or implied) removals `T` violate this has no legal completion. -/
theorem cover_bound (r : Run G) {T : Finset E} (hT : T ⊆ r.R) (m : E → ℕ)
    (hm : ∀ e ∈ T, ∀ S : Finset U, G.need e ≤ ∑ u ∈ S, bestU G e u → m e ≤ S.card)
    (A : Finset U) (B : Finset H) (hcov : ∀ e ∈ T, ∀ u h, slot G u h e → u ∈ A ∨ h ∈ B) :
    ∑ e ∈ T, m e ≤ A.card + B.card := by
  classical
  let W := T.biUnion (attackers r)
  have h1 : ∑ e ∈ T, m e ≤ W.card := by
    rw [card_biUnion (fun e _ e' _ hne => attackers_disjoint r hne)]
    exact sum_le_sum fun e he => hm e he _ (need_le_attackers r (hT he))
  -- the attackers outside `A` stand on distinct hexes of `B`
  have h2 : (W.filter fun u => u ∉ A).card ≤ B.card := by
    rcases (W.filter fun u => u ∉ A).eq_empty_or_nonempty with h0 | ⟨u0, hu0⟩
    · rw [h0]; exact Nat.zero_le _
    obtain ⟨e0, -, hu0e⟩ := mem_biUnion.1 (mem_filter.1 hu0).1
    obtain ⟨h0, -, -⟩ := attackers_hex r hu0e
    let hx : U → H := fun u => match r.atk u with | some (h, _) => h | none => h0
    apply card_le_card_of_injOn hx
    · intro u hu
      rw [coe_filter] at hu
      obtain ⟨hw, hnA⟩ := hu
      obtain ⟨e, he, hue⟩ := mem_biUnion.1 hw
      obtain ⟨h, ha, hd⟩ := attackers_hex r hue
      have hs := atk_slot r ha hd
      have : hx u = h := by simp only [hx, ha]
      rw [this]
      exact ((hcov e he u h hs).resolve_left hnA)
    · intro u hu v hv huv
      rw [coe_filter] at hu hv
      obtain ⟨e, -, hue⟩ := mem_biUnion.1 hu.1
      obtain ⟨e', -, hve⟩ := mem_biUnion.1 hv.1
      obtain ⟨h, ha, -⟩ := attackers_hex r hue
      obtain ⟨h', ha', -⟩ := attackers_hex r hve
      simp only [hx, ha, ha'] at huv
      subst huv
      exact r.hex_inj u v h e e' ha ha'
  have h3 : (W.filter fun u => u ∈ A).card ≤ A.card := card_le_card (fun u hu => (mem_filter.1 hu).2)
  have h4 := card_filter_add_card_filter_not (s := W) (fun u => u ∈ A)
  omega

/-- **The damage bound** (`Reason::Hall`): the targets `T` need at most what the friends could deal them, each
friend once at its best into `T`. -/
theorem hall_bound (r : Run G) {T : Finset E} (hT : T ⊆ r.R) :
    ∑ e ∈ T, G.need e ≤ ∑ u, T.sup fun e => bestU G e u := by
  calc ∑ e ∈ T, G.need e ≤ ∑ e ∈ T, ∑ u, dealt G r.atk u e := sum_le_sum fun e he => r.dmg_ok e (hT he)
    _ = ∑ u, ∑ e ∈ T, dealt G r.atk u e := sum_comm
    _ ≤ ∑ u, T.sup fun e => bestU G e u := by
      apply sum_le_sum
      intro u _
      unfold dealt
      cases ha : r.atk u with
      | none => simp
      | some p =>
        obtain ⟨h, e0⟩ := p
        simp only
        rw [sum_ite_eq]
        split_ifs with h0
        · exact (dmg_le_bestU r ha).trans (Finset.le_sup (f := fun e => bestU G e u) h0)
        · exact Nat.zero_le _

/-! ## Implied removals -/

/-- The node with `x` also committed to stay. -/
def Geo.withStay (G : Geo U E H) (x : E) : Geo U E H := { G with stay := fun e => if e = x then true else G.stay e }

/-- A run that leaves `x` standing is a run of the node with `x` committed to stay. -/
def Run.toStay (r : Run G) {x : E} (hx : x ∉ r.R) : Run (G.withStay x) where
  R := r.R
  rank := r.rank
  atk := r.atk
  hex_inj := r.hex_inj
  atk_ok := r.atk_ok
  atk_dest := r.atk_dest
  dmg_ok := r.dmg_ok
  stay_ok e he := by
    have hne : e ≠ x := fun h => hx (h ▸ he)
    simp [Geo.withStay, hne, r.stay_ok e he]
  remove_ok := r.remove_ok
  dest_ok := r.dest_ok
  fin := r.fin
  fin_inj := r.fin_inj
  fin_opens := r.fin_opens
  fin_atk := r.fin_atk
  fin_dest := r.fin_dest

/-- **Implied by layers** (`legal::implied_reject`): if with `x` made to stay some removed enemy `e` falls out of
the layers, every run removes `x`. -/
theorem implied_of_layers (r : Run G) {x e : E} (he : e ∈ r.R) (hout : e ∉ lfp (G.withStay x)) : x ∈ r.R := by
  by_contra hx
  exact hout (mem_lfp (r.toStay hx) e he)

/-- **Implied by a committed mover**: `x` lies in every set of layered enemies that opens the mover's hex. -/
theorem implied_of_mover (r : Run G) {u : U} {h : H} {x : E} (hd : G.dest u = some h)
    (hall : ∀ D ⊆ lfp G, G.opens u h D = true → x ∈ D) : x ∈ r.R :=
  hall r.R (fun e he => mem_lfp r e he) (r.dest_ok u h hd)

/-! ## The relaxed assignment (`legal::relaxed_assignment`) -/

variable (G) in
/-- What the bounded search looks for: each friend at most one target of `T` through a slot, distinct hexes, every
target of `T` receiving what it needs; and every friend a distinct final hex it can reach with the layered enemies
gone, not another friend's committed hex (its own if committed), an attacker's where it attacks from (the leaf's
bipartite matching). -/
structure Assign (T : Finset E) where
  atk : U → Option (H × E)
  hex_inj : ∀ u v h e e', atk u = some (h, e) → atk v = some (h, e') → u = v
  slot_ok : ∀ u h e, atk u = some (h, e) → e ∈ T ∧ slot G u h e
  enough : ∀ e ∈ T, G.need e ≤ ∑ u, dealt G atk u e
  fin : U → H
  fin_inj : Function.Injective fin
  fin_ok : ∀ u, G.opens u (fin u) (lfp G) = true ∧ ∀ v, G.dest v = some (fin u) → v = u
  fin_atk : ∀ u h e, atk u = some (h, e) → fin u = h

/-- Every run restricts to an assignment for any set of enemies it removes: so when the search shows there is none
for the committed and implied removals, the node has no legal completion. -/
def Run.assign (r : Run G) {T : Finset E} (hT : T ⊆ r.R) : Assign G T where
  atk u := match r.atk u with
    | some (h, e) => if e ∈ T ∧ 0 < G.dmg u h e then some (h, e) else none
    | none => none
  hex_inj u v h e e' hu hv := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      cases hb : r.atk v with
      | none => simp [hb] at hv
      | some q =>
        obtain ⟨h1, e1⟩ := p
        obtain ⟨h2, e2⟩ := q
        simp only [ha, hb] at hu hv
        split_ifs at hu hv
        simp only [Option.some.injEq, Prod.mk.injEq] at hu hv
        obtain ⟨rfl, rfl⟩ := hu
        obtain ⟨rfl, rfl⟩ := hv
        exact r.hex_inj u v _ _ _ ha hb
  slot_ok u h e hu := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      obtain ⟨h1, e1⟩ := p
      simp only [ha] at hu
      split_ifs at hu with hc
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      exact ⟨hc.1, atk_slot r ha hc.2⟩
  enough e he := by
    refine (r.dmg_ok e (hT he)).trans (sum_le_sum fun u _ => ?_)
    unfold dealt
    cases ha : r.atk u with
    | none => simp
    | some p =>
      obtain ⟨h1, e1⟩ := p
      by_cases hc : e1 ∈ T ∧ 0 < G.dmg u h1 e1
      · simp [hc, ha]
      · by_cases he1 : e1 = e
        · subst he1
          have : G.dmg u h1 e1 = 0 := by
            by_contra h0
            exact hc ⟨he, Nat.pos_of_ne_zero h0⟩
          simp [this, ha]
        · simp [he1, ha]
  fin := r.fin
  fin_inj := r.fin_inj
  fin_ok u := by
    refine ⟨G.opens_mono u _ _ _ (fun e he => mem_lfp r e he) (r.fin_opens u), fun v hv => ?_⟩
    exact r.fin_inj ((r.fin_dest v _ hv).trans rfl)
  fin_atk u h e hu := by
    cases ha : r.atk u with
    | none => simp [ha] at hu
    | some p =>
      obtain ⟨h1, e1⟩ := p
      simp only [ha] at hu
      split_ifs at hu
      simp only [Option.some.injEq, Prod.mk.injEq] at hu
      obtain ⟨rfl, rfl⟩ := hu
      exact r.fin_atk u _ _ ha

theorem infeasible_of_no_assign {T : Finset E} (hT : ∀ r : Run G, T ⊆ r.R) (h : IsEmpty (Assign G T)) :
    ¬ Feasible G := fun ⟨r⟩ => h.false (r.assign (hT r))

/-! ## Running time

`legal::decide` is a fixed composition of loops, each bounded by the board: `N` hexes (`N = n²` on an `n × n` board),
`F ≤ N` friends, `E ≤ N` enemies, and constants of the code -- `PATHS` (states of the ≤ 3-step path search from one
hex), `DESTS` (hexes within 3), and the search budgets. The cost terms below count basic steps of each loop nest
(one term per function of `legal.rs`, same bounds); `decideCost_le` shows the total is at most `K · (N + 1)^5`, so
`O(n^10)` -- polynomial in the side length whatever the position.

Where each loop bound comes from:
* `Root::new` (once per turn start): per friend a depth-≤ 3 path search (`PATHS` states, 6 neighbours, at most
  `PATHS` minimal blocker sets each), then a scan of the hexes;
* `layers`: at most `E + 1` rounds (`iter_card_fixed`: a round that adds nothing ends it), each scanning every enemy's
  6 hexes, every friend there and its blocker sets;
* `reaches` / `acyclic_with`: a search over (event, crossed-a-hard-edge) states, each scanning its edge list;
* `construct` (two target orders, and once more for a necromancer kill): `assign` makes at most `ASSIGN_BUDGET` group
  choices in all (each target enters the work list once, so the recursion is at most `E` deep), each recomputing the
  remaining targets' slots and trying at most `GROUP_NODES` groups; the step-aside chains are breadth-first searches
  (each friend enqueued once); `schedule` runs at most `2F + 1` rounds (each but the last moves a friend, rotates a
  cycle of at most `MAX_CYCLE`, or completes a target's blows) of at most `F` single moves each;
* `deficiency`: augmenting-path max flow, at most `F + 1` augmenting searches over the network (each carries a
  unit out of the source), then the cover certificate read off the minimum cut and checked (`cover_bound`), then the
  damage bound over pairs of targets;
* `implied_reject`: each enemy enters its work list once and tests at most `E` candidates with one layer computation
  each; then `relaxed_assignment`, at most `RELAXED_BUDGET` search nodes. -/

def PATHS : ℕ := 258
def DESTS : ℕ := 37
def ASSIGN_BUDGET : ℕ := 48
def GROUP_NODES : ℕ := 256
def RELAXED_BUDGET : ℕ := 4096
def MAX_CYCLE : ℕ := 16

section cost

variable (N F E : ℕ)

def rootCost : ℕ := N + F * (PATHS * 6 * PATHS + N)
def layersCost : ℕ := (E + 1) * (E * (6 * F * PATHS))
def reachCost : ℕ := 2 * (E + F) * (E + F + 1)
/-- `slots_for`, one target: the removed set, then every (friend, hex, blocker set) with up to two acyclicity
searches per event its move waits for (a path has at most 3 blockers, plus one occupant). -/
def slotsCost : ℕ := E + 6 * F * PATHS * (10 * reachCost F E + 1)
/-- `assign` in all: at most `ASSIGN_BUDGET + 1` calls, each recomputing the slots of the remaining targets, building
at most `GROUP_NODES` candidate groups, and copying the draft (its event graph). -/
def assignCost : ℕ := (ASSIGN_BUDGET + 1) * (E * slotsCost F E + GROUP_NODES * 6 * F + (E + F) * (E + F + 1))
/-- The step-aside chains: per displaced friend a breadth-first search over friends and their hexes. -/
def stepAsideCost : ℕ := F * (F * DESTS * (PATHS + 5 * reachCost F E))
/-- `schedule`: every round but the last moves a friend or completes a target. -/
def scheduleCost : ℕ := (F + E + 1) * (F * F * N + F * MAX_CYCLE * F + E * F * N)
/-- `construct`: two target orders, each the committed movers' blockers, `assign`, the step-aside and `schedule`. -/
def constructCost : ℕ := 2 * (F * PATHS + assignCost F E + stepAsideCost F E + scheduleCost N F E)
/-- `deficiency`: the targets' slots and per-friend bests, at most `F + 1` augmenting searches over the network (each
carries a unit out of the source, whose edges hold one per friend), the cover certificate, the damage bound over
pairs of targets. -/
def flowCost : ℕ :=
  E * (6 * F * PATHS + 6 * F * F) + (F + 2) * ((2 + F + 2 * N + E) + (7 * F + 6 * N + 6 * E)) + E * E * F * F
/-- `implied_reject`: each enemy enters the work list once, gathers its candidates, and tests each with one layer
computation. -/
def impliedCost : ℕ := E * (6 * F * PATHS + E * layersCost F E)
/-- `relaxed_assignment`: the targets' slots and the friends' final-hex lists, then at most `RELAXED_BUDGET` search
nodes (a node: a slot choice, or one friend's augmenting search in a leaf's matching, over its hexes and the friends
holding them). -/
def relaxedCost : ℕ := E * 6 * F * PATHS + F * DESTS * (PATHS + F) + RELAXED_BUDGET * (6 * F + DESTS * F + 1)

/-- One decision, after the turn start's `Root`: the layers, the cheap checks, `construct` (twice when the enemy
necromancer may be killed instead), then the rejections that only run when it fails. -/
def decideCost : ℕ :=
  layersCost F E + F * N + 2 * constructCost N F E + 2 * flowCost N F E + impliedCost F E + relaxedCost F E

end cost

/-- Each term is monotone in the sizes. -/
theorem decideCost_mono {N F E M : ℕ} (hN : N ≤ M) (hF : F ≤ M) (hE : E ≤ M) :
    decideCost N F E ≤ decideCost M M M := by
  simp only [decideCost, layersCost, constructCost, assignCost, slotsCost, reachCost, stepAsideCost, scheduleCost,
    flowCost, impliedCost, relaxedCost]
  gcongr

theorem pow_le_pow5 {M j : ℕ} (hM : 1 ≤ M) (hj : j ≤ 5) : M ^ j ≤ M ^ 5 := Nat.pow_le_pow_right hM hj

/-- **The decision is polynomial**: at most `K · M^5` steps when the board has at most `M - 1` hexes. -/
theorem decideCost_le {N F E : ℕ} (hF : F ≤ N) (hE : E ≤ N) :
    decideCost N F E ≤ 10 ^ 12 * (N + 1) ^ 5 := by
  set M := N + 1 with hMdef
  have hM : 1 ≤ M := by omega
  refine (decideCost_mono (M := M) (by omega) (by omega) (by omega)).trans ?_
  have h1 : M ^ 1 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h2 : M ^ 2 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h3 : M ^ 3 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h4 : M ^ 4 ≤ M ^ 5 := pow_le_pow5 hM (by norm_num)
  have h0 : 1 ≤ M ^ 5 := Nat.one_le_pow _ _ hM
  simp only [decideCost, layersCost, constructCost, assignCost, slotsCost, reachCost, stepAsideCost, scheduleCost,
    flowCost, impliedCost, relaxedCost, PATHS, DESTS, ASSIGN_BUDGET, GROUP_NODES, RELAXED_BUDGET, MAX_CYCLE]
  ring_nf
  nlinarith [h0, h1, h2, h3, h4]

/-- On an `n × n` board: `O(n^10)`. -/
theorem decideCost_board {n F E : ℕ} (hF : F ≤ n * n) (hE : E ≤ n * n) :
    decideCost (n * n) F E ≤ 10 ^ 12 * (n * n + 1) ^ 5 :=
  decideCost_le hF hE

/-- The turn start's precomputation, shared by all of a turn's decisions. -/
theorem rootCost_le {N F : ℕ} (hF : F ≤ N) : rootCost N F ≤ 400000 * (N + 1) ^ 2 := by
  unfold rootCost PATHS
  have : F * (258 * 6 * 258 + N) ≤ (N + 1) * (258 * 6 * 258 + (N + 1)) := by gcongr <;> omega
  nlinarith [this, Nat.zero_le N]

end Minions.Legal
