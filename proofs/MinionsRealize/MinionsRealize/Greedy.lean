import MinionsRealize.Model

/-!
# The greedy realizer is incomplete

`realize_sequential` (steps.rs), which `attack_part_fast` tries after the all-at-once realizer, plays every
possible move, then removes one declared target (the first in a rotated order that its current attackers can
finish, using attackers in order of damage, highest first, until the target falls), and repeats. It is tried
with each declared target first.

Below, three units and two declared kills that the greedy rejects for every rotation, although they are
realizable: the greedy spends the strong unit on the first target, and the second target then lacks damage.
-/

namespace Minions

/-- `realize_sequential` on the model with units and targets `Fin n`, `Fin m` (lowest index first, like the
engine's cell scan): `rot` rotates which target is tried first. -/
def greedy {n m : ℕ} (I : Inst (Fin n) (Fin m)) (rot : ℕ) : Bool :=
  let units := List.finRange n
  let targets := (List.finRange m).rotate rot
  -- every possible move, until none is
  let closeMoves : St (Fin n) (Fin m) → St (Fin n) (Fin m) := fun s =>
    (List.range (n + 1)).foldl
      (fun s _ => units.foldl (fun s u => if enabled I s (.move u) then apply I s (.move u) else s) s) s
  -- one target removed, if any can be
  let oneKill : St (Fin n) (Fin m) → Option (St (Fin n) (Fin m)) := fun s =>
    targets.findSome? fun t =>
      if t ∈ s.dead ∨ I.kill t = false then none
      else
        -- by damage, highest first; ties keep the cell order (a stable sort, as in the engine)
        let atk := (units.filter fun u => enabled I s (.atk u t)).insertionSort
          fun a b => I.dmg b t ≤ I.dmg a t
        let need := I.hp t - s.acc t
        -- the shortest prefix that reaches `need`
        let pick := atk.foldl (fun (acc : ℕ × St (Fin n) (Fin m)) u =>
          if need ≤ acc.1 then acc else (acc.1 + I.dmg u t, apply I acc.2 (.atk u t))) (0, s)
        if need ≤ pick.1 then some pick.2 else none
  let rec loop : ℕ → St (Fin n) (Fin m) → St (Fin n) (Fin m)
    | 0, s => s
    | k + 1, s =>
      let s := closeMoves s
      match oneKill s with
      | some s' => loop k s'
      | none => s
  decide (goal I (closeMoves (loop (m + 1) start)))

/-- The counterexample. Units: `0` (strong, stays), `1` (weak, stays), `2` (must move through target `0`'s
hex, then attacks target `1`). Target `0` needs 1 damage, target `1` needs 3. -/
def cx : Inst (Fin 3) (Fin 2) where
  mover u := u = 2
  dmg u e := match u.val, e.val with
    | 0, _ => 2
    | 1, 0 => 1
    | 2, 1 => 1
    | _, _ => 0
  hp e := if e = 0 then 1 else 3
  hp_pos e := by split_ifs <;> norm_num
  kill _ := true
  necro _ := false
  canMove u D _ := u = 2 ∧ (0 : Fin 2) ∈ D
  canMove_mono := by
    intro u D D' M M' hD _ h
    simp only [decide_eq_true_eq] at h ⊢
    exact ⟨h.1, hD h.2⟩

/-- The greedy fails with either target first. -/
theorem greedy_fails : greedy cx 0 = false ∧ greedy cx 1 = false := by decide +kernel

/-- Yet the declaration is realizable: unit 1 removes target 0, unit 2 moves, units 0 and 2 remove target 1. -/
theorem cx_realizable : Realizable cx := by
  refine Reach.step (.atk 1 0) (by decide) ?_
  refine Reach.step (.move 2) (by decide) ?_
  refine Reach.step (.atk 0 1) (by decide) ?_
  refine Reach.step (.atk 2 1) (by decide) ?_
  exact Reach.done (by decide)

/-- **The greedy realizer is not complete**: some realizable complete declaration is rejected for every
choice of first target. -/
theorem greedy_incomplete :
    ∃ I : Inst (Fin 3) (Fin 2), Realizable I ∧ ∀ r < 2, greedy I r = false :=
  ⟨cx, cx_realizable, by
    intro r hr
    interval_cases r
    · exact greedy_fails.1
    · exact greedy_fails.2⟩

end Minions
