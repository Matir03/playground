//! Attacker→target assignment: the one genuinely combinatorial part of
//! realization.
//!
//! Given fixed positions and a set of enemies declared dead, choose disjoint
//! groups of attackers so each declared target takes at least its remaining
//! health. That is bin covering with assignment restrictions, so there is no
//! known polynomial algorithm — but the instances here are tiny and structured,
//! so a complete search is affordable *as a fallback*.
//!
//! Three tiers, cheapest first:
//!
//! 1. **Greedy**, most-constrained target first. Handles essentially everything:
//!    measured within `2.4e-6` of optimal over 133M kills.
//! 2. **Deficiency certificate** ([`hall_violation`]). If some set of targets
//!    demands more health than the attackers reaching it can possibly deal, the
//!    declaration is *provably* unrealizable and dropping it is correct rather
//!    than a guess.
//! 3. **Complete search** ([`solve`]). Exhaustive over minimal sufficient
//!    subsets, so it returns either an assignment or a proof that none exists.
//!    Bounded by a node budget; exceeding it yields [`Assignment::Unknown`],
//!    which is reported rather than silently treated as infeasible.
//!
//! Deliberately independent of hex geometry and of one-attack-per-unit:
//! adjacency is an arbitrary relation and attackers carry an attack count, so
//! range > 1 and multi-attack units (`flurry`, `k*`) are solved cleanly via a
//! hybrid discrete + exact polynomial max-flow solver.

use std::cmp::Reverse;
use std::collections::VecDeque;

/// One enemy declared dead.
#[derive(Clone, Debug)]
pub struct Target {
    /// Board cell, for reporting back.
    pub cell: u8,
    /// Damage still needed to kill it.
    pub need: u32,
    /// Indices into the attacker list that can reach it, with the damage each
    /// would deal *to this target* (unsummon is target-dependent).
    pub reach: Vec<(usize, u32)>,
}

/// One of our units that still has an attack.
#[derive(Clone, Copy, Debug)]
pub struct Attacker {
    pub cell: u8,
    /// Attacks remaining. 1 for every unit in the simplified game; the search
    /// handles more so multi-attack units need no special case.
    pub attacks: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Assignment {
    /// Attacker indices per target, parallel to the target list.
    Found(Vec<Vec<usize>>),
    /// Proven: no assignment kills every declared target.
    Infeasible,
    /// Search budget exhausted — neither found nor disproven.
    Unknown,
}

/// A subset of targets that provably cannot all be killed, if one exists among
/// the cheap witnesses we check.
///
/// The condition is a deficiency (Hall-type) bound: if the targets in `S` demand
/// more total health than *every* attacker reaching any of them could deal, then
/// `S` is unsatisfiable and so is any superset. Checking all subsets is
/// exponential, so we check the two that matter in practice — singletons, and
/// whole connected components — which together catch the overwhelming majority
/// of genuinely impossible declarations.
pub fn hall_violation(targets: &[Target], attackers: &[Attacker]) -> Option<Vec<usize>> {
    // Singletons: a target no reachable set of attackers can finish.
    for (i, t) in targets.iter().enumerate() {
        let supply: u32 = t
            .reach
            .iter()
            .map(|&(a, d)| d * attackers[a].attacks as u32)
            .sum();
        if supply < t.need {
            return Some(vec![i]);
        }
    }
    // Components: the shared attacker pool cannot cover the shared demand.
    for comp in components(targets, attackers) {
        let demand: u32 = comp.targets.iter().map(|&i| targets[i].need).sum();
        // Best case for the defence: every attacker deals its maximum over the
        // targets it can reach, and does so `attacks` times.
        let mut supply = 0u32;
        for &a in &comp.attackers {
            let best = comp
                .targets
                .iter()
                .flat_map(|&t| targets[t].reach.iter())
                .filter(|&&(ai, _)| ai == a)
                .map(|&(_, d)| d)
                .max()
                .unwrap_or(0);
            supply += best * attackers[a].attacks as u32;
        }
        if supply < demand {
            return Some(comp.targets);
        }
    }
    None
}

/// Whether [`hall_violation`] finds a violation, without building its
/// witness: union-find on the stack, demand and supply summed per component.
/// The exact search's dead-end test calls it at every node.
pub fn hall_violated(targets: &[Target], attackers: &[Attacker]) -> bool {
    const MAX: usize = 128;
    let (n_a, n_t) = (attackers.len(), targets.len());
    if n_a + n_t > MAX {
        return hall_violation(targets, attackers).is_some();
    }
    // Singletons, as in `hall_violation`.
    for t in targets {
        let supply: u32 = t
            .reach
            .iter()
            .map(|&(a, d)| d * attackers[a].attacks as u32)
            .sum();
        if supply < t.need {
            return true;
        }
    }
    let mut parent = [0u8; MAX];
    for (i, p) in parent.iter_mut().enumerate().take(n_a + n_t) {
        *p = i as u8;
    }
    fn find(p: &mut [u8; MAX], mut x: usize) -> usize {
        while p[x] as usize != x {
            p[x] = p[p[x] as usize];
            x = p[x] as usize;
        }
        x
    }
    // Each attacker's best damage over the targets it reaches.
    let mut best = [0u32; MAX];
    for (ti, t) in targets.iter().enumerate() {
        for &(a, d) in &t.reach {
            best[a] = best[a].max(d);
            let (ra, rt) = (find(&mut parent, a), find(&mut parent, n_a + ti));
            if ra != rt {
                parent[ra] = rt as u8;
            }
        }
    }
    let (mut demand, mut supply) = ([0u32; MAX], [0u32; MAX]);
    for (ti, t) in targets.iter().enumerate() {
        demand[find(&mut parent, n_a + ti)] += t.need;
    }
    for (a, at) in attackers.iter().enumerate() {
        supply[find(&mut parent, a)] += best[a] * at.attacks as u32;
    }
    (0..n_a + n_t).any(|r| demand[r] > 0 && supply[r] < demand[r])
}

struct Component {
    targets: Vec<usize>,
    attackers: Vec<usize>,
}

/// Split the instance into independent pieces. Targets interact only through
/// shared attackers, so components can be solved separately — which is what
/// keeps the complete search affordable, since components are almost always
/// two to five units wide.
fn components(targets: &[Target], attackers: &[Attacker]) -> Vec<Component> {
    let n_a = attackers.len();
    let mut parent: Vec<usize> = (0..n_a + targets.len()).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        if p[x] != x {
            let r = find(p, p[x]);
            p[x] = r;
        }
        p[x]
    }
    for (ti, t) in targets.iter().enumerate() {
        for &(a, _) in &t.reach {
            let (ra, rt) = (find(&mut parent, a), find(&mut parent, n_a + ti));
            if ra != rt {
                parent[ra] = rt;
            }
        }
    }
    // Components in order of their first target (the HashMap this replaced
    // hashed every target, and its order changed from run to run).
    let mut slot = vec![usize::MAX; parent.len()];
    let mut out: Vec<Component> = Vec::new();
    for ti in 0..targets.len() {
        let r = find(&mut parent, n_a + ti);
        if slot[r] == usize::MAX {
            slot[r] = out.len();
            out.push(Component {
                targets: vec![],
                attackers: vec![],
            });
        }
        out[slot[r]].targets.push(ti);
    }
    for ai in 0..n_a {
        let r = find(&mut parent, ai);
        if slot[r] != usize::MAX {
            out[slot[r]].attackers.push(ai);
        }
    }
    out
}

/// Widest reachable set we will enumerate exhaustively. Beyond this the search
/// cannot claim completeness, so [`solve`] refuses to run rather than risk a
/// false proof of infeasibility. Range 1 caps `reach` at 6, so this only bites
/// for the range > 1 generalisation.
pub const MAX_ENUMERABLE_REACH: usize = 20;

/// Minimal subsets of `t.reach` whose damage meets `need`. Minimal only: a
/// superset never helps and only widens the search.
///
/// Callers must have checked `reach.len() <= MAX_ENUMERABLE_REACH`; otherwise
/// this would silently drop candidates and a failed search would look like a
/// proof of impossibility.
fn sufficient_subsets(t: &Target, capacity: &[u8]) -> Vec<Vec<usize>> {
    let reach: Vec<(usize, u32)> = t
        .reach
        .iter()
        .copied()
        .filter(|&(a, d)| capacity[a] > 0 && d > 0)
        .collect();
    debug_assert!(reach.len() <= MAX_ENUMERABLE_REACH);
    let n = reach.len();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for mask in 1u32..(1 << n) {
        let dmg: u32 = (0..n)
            .filter(|b| mask & (1 << b) != 0)
            .map(|b| reach[b].1)
            .sum();
        if dmg < t.need {
            continue;
        }
        // Minimality: dropping any member must break it.
        let minimal = (0..n)
            .filter(|b| mask & (1 << b) != 0)
            .all(|b| dmg - reach[b].1 < t.need);
        if minimal {
            out.push(
                (0..n)
                    .filter(|b| mask & (1 << b) != 0)
                    .map(|b| reach[b].0)
                    .collect(),
            );
        }
    }
    // Fewest units spent first: keeps attackers free for later targets and finds
    // a solution earlier when one exists.
    out.sort_by_key(|s| s.len());
    out
}

/// Greedy plan, most-constrained target first: the fast tier.
///
/// `None` for a target means greedy could not finish it — which is a cue to
/// escalate, *not* evidence that it is impossible. Candidates are taken in the
/// order `reach` was built, so callers control preference (we put units with no
/// pending move first, since spending their attack costs nothing).
pub fn greedy(targets: &[Target], attackers: &[Attacker]) -> Vec<Option<Vec<usize>>> {
    let mut capacity: Vec<u8> = attackers.iter().map(|a| a.attacks).collect();
    let mut plan: Vec<Option<Vec<usize>>> = vec![None; targets.len()];
    loop {
        // Fewest available finishers first: a target with one way to die is
        // served before one with five, so a shared attacker is not squandered.
        // (count and sum without collecting: this loop runs per target per pick, in every realization)
        let mut best: Option<(usize, usize)> = None;
        for (i, t) in targets.iter().enumerate() {
            if plan[i].is_some() {
                continue;
            }
            let (mut n, mut sum) = (0usize, 0u32);
            for &(a, d) in &t.reach {
                if capacity[a] > 0 && d > 0 {
                    n += 1;
                    sum += d * u32::from(capacity[a]);
                }
            }
            if sum < t.need {
                continue;
            }
            if best.is_none_or(|(bn, _)| n < bn) {
                best = Some((n, i));
            }
        }
        let Some((_, i)) = best else { break };
        let t = &targets[i];
        let mut order: Vec<(usize, u32)> = t
            .reach
            .iter()
            .copied()
            .filter(|&(a, d)| capacity[a] > 0 && d > 0)
            .collect();
        // Biggest hitters first (tie-breaking deterministically by attacker index so
        // `realize(s, realize(s, spec).spec)` is idempotent), then drop any
        // redundant hits so fewest units / least overkill are spent.
        order.sort_by_key(|&(a, d)| (Reverse(d), a));
        let mut chosen: Vec<(usize, u32)> = Vec::new();
        let mut acc = 0u32;
        for (a, d) in order {
            if acc >= t.need {
                break;
            }
            let rem = t.need - acc;
            let take = rem.div_ceil(d).min(u32::from(capacity[a])) as usize;
            acc += d * take as u32;
            for _ in 0..take {
                chosen.push((a, d));
            }
        }
        let mut k = 0;
        while k < chosen.len() {
            if acc - chosen[k].1 >= t.need {
                acc -= chosen[k].1;
                chosen.remove(k);
            } else {
                k += 1;
            }
        }
        let mut out = Vec::with_capacity(chosen.len());
        for (a, _) in chosen {
            capacity[a] -= 1;
            out.push(a);
        }
        plan[i] = Some(out);
    }
    plan
}

/// Complete search: an assignment, or a proof there is none.
///
/// Uses the fast discrete subset search when every attacker has `attacks <= 1`,
/// and a hybrid discrete + exact polynomial max-flow (Dinic) solver when
/// multi-attackers (`flurry` / `k*` with `d == 1`, `attacks > 1`) are present.
pub fn solve(targets: &[Target], attackers: &[Attacker], budget: u64) -> Assignment {
    if targets.is_empty() {
        return Assignment::Found(Vec::new());
    }
    if hall_violation(targets, attackers).is_some() {
        return Assignment::Infeasible;
    }
    let has_multi = attackers.iter().any(|a| a.attacks > 1);
    if !has_multi {
        // Completeness precondition: every target's option set must be enumerable,
        // or an exhausted search would be a *false* proof of infeasibility.
        if targets.iter().any(|t| t.reach.len() > MAX_ENUMERABLE_REACH) {
            return Assignment::Unknown;
        }
        let mut capacity: Vec<u8> = attackers.iter().map(|a| a.attacks).collect();
        let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); targets.len()];
        let mut done = vec![false; targets.len()];
        let mut nodes = 0u64;
        return match search(
            targets,
            &mut capacity,
            &mut chosen,
            &mut done,
            &mut nodes,
            budget,
        ) {
            Some(true) => Assignment::Found(chosen),
            Some(false) => Assignment::Infeasible,
            None => Assignment::Unknown,
        };
    }

    // Solve each connected component independently with the hybrid discrete + max-flow solver.
    let mut full_chosen: Vec<Vec<usize>> = vec![Vec::new(); targets.len()];
    let mut nodes = 0u64;
    let mut any_unknown = false;
    for comp in components(targets, attackers) {
        match solve_component_hybrid(&comp, targets, attackers, &mut nodes, budget) {
            Some(Some(comp_plan)) => {
                for (local_ti, &global_ti) in comp.targets.iter().enumerate() {
                    full_chosen[global_ti] = comp_plan[local_ti].clone();
                }
            }
            Some(None) => return Assignment::Infeasible,
            None => any_unknown = true,
        }
    }
    if any_unknown {
        Assignment::Unknown
    } else {
        Assignment::Found(full_chosen)
    }
}

/// Residual edge for Dinic max-flow.
#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: u32,
}

struct Dinic {
    adj: Vec<Vec<FlowEdge>>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Self {
            adj: vec![Vec::new(); n],
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, cap: u32) -> (usize, usize) {
        let idx = self.adj[from].len();
        let rev = self.adj[to].len();
        self.adj[from].push(FlowEdge { to, rev, cap });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: idx,
            cap: 0,
        });
        (from, idx)
    }

    fn max_flow(&mut self, src: usize, sink: usize) -> u32 {
        let n = self.adj.len();
        let mut level = vec![usize::MAX; n];
        let mut queue = VecDeque::with_capacity(n);
        let mut total = 0u32;
        loop {
            level.fill(usize::MAX);
            level[src] = 0;
            queue.clear();
            queue.push_back(src);
            while let Some(u) = queue.pop_front() {
                for e in &self.adj[u] {
                    if e.cap > 0 && level[e.to] == usize::MAX {
                        level[e.to] = level[u] + 1;
                        queue.push_back(e.to);
                    }
                }
            }
            if level[sink] == usize::MAX {
                break;
            }
            let mut it = vec![0usize; n];
            loop {
                let pushed = self.dfs(src, sink, u32::MAX, &level, &mut it);
                if pushed == 0 {
                    break;
                }
                total += pushed;
            }
        }
        total
    }

    fn dfs(
        &mut self,
        u: usize,
        sink: usize,
        pushed: u32,
        level: &[usize],
        it: &mut [usize],
    ) -> u32 {
        if u == sink || pushed == 0 {
            return pushed;
        }
        while it[u] < self.adj[u].len() {
            let idx = it[u];
            let e = self.adj[u][idx];
            if e.cap > 0 && level[e.to] == level[u] + 1 {
                let tr = self.dfs(e.to, sink, pushed.min(e.cap), level, it);
                if tr > 0 {
                    self.adj[u][idx].cap -= tr;
                    let rev = self.adj[u][idx].rev;
                    self.adj[e.to][rev].cap += tr;
                    return tr;
                }
            }
            it[u] += 1;
        }
        0
    }
}

struct HybridCtx {
    nt: usize,
    /// Unit-divisible attackers (`d == 1`, `attacks > 1`): `(global_a, cap, reachable_local_targets)`.
    unit_atk: Vec<(usize, u32, Vec<usize>)>,
    /// Per-target total unit-divisible supply.
    unit_supply_to: Vec<u32>,
    total_unit_cap: u32,
    /// Discrete attackers: `(global_a, attacks, max_d, Vec<(local_ti, d)>)`.
    disc_atk: Vec<(usize, u8, u32, Vec<(usize, u32)>)>,
}

impl HybridCtx {
    /// Solve residual `rem_need` using only `unit_atk` via exact polynomial max-flow.
    /// Returns `Some(Vec<(global_a, local_ti, flow)>)` iff every `rem_need[ti]` is met.
    fn solve_unit_flow(&self, rem_need: &[u32]) -> Option<Vec<(usize, usize, u32)>> {
        let total_demand: u32 = rem_need.iter().sum();
        if total_demand == 0 {
            return Some(Vec::new());
        }
        if total_demand > self.total_unit_cap {
            return None;
        }
        for ti in 0..self.nt {
            if rem_need[ti] > self.unit_supply_to[ti] {
                return None;
            }
        }
        let nu = self.unit_atk.len();
        let src = 0usize;
        let sink = 1 + nu + self.nt;
        let mut dinic = Dinic::new(sink + 1);
        let mut edge_handles: Vec<(usize, usize, usize, usize, u32)> = Vec::new();
        for (ui, &(global_a, cap, ref tgts)) in self.unit_atk.iter().enumerate() {
            let u_node = 1 + ui;
            dinic.add_edge(src, u_node, cap);
            for &ti in tgts {
                let need = rem_need[ti];
                if need > 0 {
                    let edge_cap = cap.min(need);
                    let (from_n, idx) = dinic.add_edge(u_node, 1 + nu + ti, edge_cap);
                    edge_handles.push((global_a, ti, from_n, idx, edge_cap));
                }
            }
        }
        for (ti, &need) in rem_need.iter().enumerate() {
            if need > 0 {
                dinic.add_edge(1 + nu + ti, sink, need);
            }
        }
        if dinic.max_flow(src, sink) < total_demand {
            return None;
        }
        let mut out = Vec::new();
        for (global_a, ti, from_n, idx, orig_cap) in edge_handles {
            let used = orig_cap - dinic.adj[from_n][idx].cap;
            if used > 0 {
                out.push((global_a, ti, used));
            }
        }
        Some(out)
    }

    /// Branch on discrete attackers; check exact max-flow over `unit_atk` for residual demand.
    /// Returns `Some(Some(plan))` if solved, `Some(None)` if proven infeasible, `None` if budget hit.
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        &self,
        di: usize,
        rem_cap_di: u8,
        min_edge: usize,
        rem_need: &mut [u32],
        disc_chosen: &mut [Vec<usize>],
        nodes: &mut u64,
        budget: u64,
    ) -> Option<Option<Vec<Vec<usize>>>> {
        *nodes += 1;
        if *nodes > budget {
            return None;
        }
        if let Some(flow_edges) = self.solve_unit_flow(rem_need) {
            let mut plan = disc_chosen.to_vec();
            for (global_a, ti, used) in flow_edges {
                for _ in 0..used {
                    plan[ti].push(global_a);
                }
            }
            return Some(Some(plan));
        }
        if di >= self.disc_atk.len() {
            return Some(None);
        }

        // Upper-bound feasibility pruning over remaining discrete + unit supply.
        let mut rem_disc_to = vec![0u32; self.nt];
        let mut rem_disc_total = 0u32;
        for (k, &(_, cap_k, max_d, ref edges)) in self.disc_atk.iter().enumerate().skip(di) {
            let eff_cap = u32::from(if k == di { rem_cap_di } else { cap_k });
            if eff_cap == 0 {
                continue;
            }
            rem_disc_total += max_d * eff_cap;
            let start_e = if k == di { min_edge } else { 0 };
            for &(ti, d) in &edges[start_e..] {
                rem_disc_to[ti] += d * eff_cap;
            }
        }
        let total_rem: u32 = rem_need.iter().sum();
        if total_rem > rem_disc_total + self.total_unit_cap {
            return Some(None);
        }
        for ti in 0..self.nt {
            if rem_need[ti] > rem_disc_to[ti] + self.unit_supply_to[ti] {
                return Some(None);
            }
        }

        let (global_a, _, _, ref edges) = self.disc_atk[di];
        let mut active: Vec<(usize, usize, u32)> = edges
            .iter()
            .enumerate()
            .skip(min_edge)
            .filter(|&(_, &(ti, _))| rem_need[ti] > 0)
            .map(|(ei, &(ti, d))| (ei, ti, d))
            .collect();
        if active.is_empty() {
            let next_cap = self.disc_atk.get(di + 1).map_or(0, |x| x.1);
            return self.dfs(di + 1, next_cap, 0, rem_need, disc_chosen, nodes, budget);
        }
        // Serve targets with largest unmet need first.
        active.sort_by_key(|&(_, ti, d)| (Reverse(rem_need[ti]), Reverse(d)));

        let mut exhausted = true;
        for (ei, ti, d) in active {
            let prev = rem_need[ti];
            rem_need[ti] = prev.saturating_sub(d);
            disc_chosen[ti].push(global_a);
            let res = if rem_cap_di > 1 {
                self.dfs(di, rem_cap_di - 1, ei, rem_need, disc_chosen, nodes, budget)
            } else {
                let next_cap = self.disc_atk.get(di + 1).map_or(0, |x| x.1);
                self.dfs(di + 1, next_cap, 0, rem_need, disc_chosen, nodes, budget)
            };
            disc_chosen[ti].pop();
            rem_need[ti] = prev;
            match res {
                Some(Some(plan)) => return Some(Some(plan)),
                Some(None) => {}
                None => exhausted = false,
            }
        }
        if exhausted {
            Some(None)
        } else {
            None
        }
    }
}

/// Solve one connected component using exact hybrid discrete + max-flow search.
/// Returns `Some(Some(plan))` (found), `Some(None)` (infeasible), or `None` (budget hit).
fn solve_component_hybrid(
    comp: &Component,
    targets: &[Target],
    attackers: &[Attacker],
    nodes: &mut u64,
    budget: u64,
) -> Option<Option<Vec<Vec<usize>>>> {
    let nt = comp.targets.len();
    let mut unit_atk: Vec<(usize, u32, Vec<usize>)> = Vec::new();
    let mut unit_supply_to = vec![0u32; nt];
    let mut total_unit_cap = 0u32;
    let mut disc_atk: Vec<(usize, u8, u32, Vec<(usize, u32)>)> = Vec::new();

    for &global_a in &comp.attackers {
        let cap = attackers[global_a].attacks;
        if cap == 0 {
            continue;
        }
        let mut edges: Vec<(usize, u32)> = Vec::new();
        let mut max_d = 0u32;
        for (local_ti, &global_ti) in comp.targets.iter().enumerate() {
            for &(a, d) in &targets[global_ti].reach {
                if a == global_a && d > 0 {
                    edges.push((local_ti, d));
                    max_d = max_d.max(d);
                }
            }
        }
        if edges.is_empty() {
            continue;
        }
        if cap > 1 && max_d == 1 {
            let cap_u32 = u32::from(cap);
            total_unit_cap += cap_u32;
            let mut tgts = Vec::with_capacity(edges.len());
            for (local_ti, _) in edges {
                unit_supply_to[local_ti] += cap_u32;
                tgts.push(local_ti);
            }
            unit_atk.push((global_a, cap_u32, tgts));
        } else {
            disc_atk.push((global_a, cap, max_d, edges));
        }
    }

    // Most-constrained discrete attackers first (fewest target choices, then biggest hit).
    disc_atk.sort_by_key(|x| (x.3.len(), Reverse(x.2)));

    let ctx = HybridCtx {
        nt,
        unit_atk,
        unit_supply_to,
        total_unit_cap,
        disc_atk,
    };
    let mut rem_need: Vec<u32> = comp.targets.iter().map(|&ti| targets[ti].need).collect();
    let mut disc_chosen: Vec<Vec<usize>> = vec![Vec::new(); nt];
    let first_cap = ctx.disc_atk.first().map_or(0, |x| x.1);
    ctx.dfs(0, first_cap, 0, &mut rem_need, &mut disc_chosen, nodes, budget)
}

/// `Some(true)` solved, `Some(false)` proven impossible, `None` out of budget.
fn search(
    targets: &[Target],
    capacity: &mut Vec<u8>,
    chosen: &mut Vec<Vec<usize>>,
    done: &mut Vec<bool>,
    nodes: &mut u64,
    budget: u64,
) -> Option<bool> {
    *nodes += 1;
    if *nodes > budget {
        return None;
    }
    // Most-constrained target first: the one with fewest ways left to die. If any
    // has none, this branch is dead immediately.
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    for (i, t) in targets.iter().enumerate() {
        if done[i] {
            continue;
        }
        let opts = sufficient_subsets(t, capacity);
        if opts.is_empty() {
            return Some(false);
        }
        if best.as_ref().is_none_or(|(_, b)| opts.len() < b.len()) {
            best = Some((i, opts));
        }
    }
    let Some((i, options)) = best else {
        return Some(true);
    };

    let mut exhausted = true;
    for opt in options {
        for &a in &opt {
            capacity[a] -= 1;
        }
        chosen[i] = opt.clone();
        done[i] = true;
        match search(targets, capacity, chosen, done, nodes, budget) {
            Some(true) => return Some(true),
            // A budget stop means this branch is unresolved, so the whole call
            // can no longer claim to have proven anything.
            None => exhausted = false,
            Some(false) => {}
        }
        done[i] = false;
        chosen[i].clear();
        for &a in &opt {
            capacity[a] += 1;
        }
    }
    if exhausted {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The allocation-free check agrees with the witness-building one.
    #[test]
    fn hall_violated_matches_hall_violation() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut hits = 0;
        for _ in 0..20_000 {
            let n_a = rng.gen_range(0..8);
            let attackers: Vec<Attacker> = (0..n_a)
                .map(|i| Attacker {
                    cell: i as u8,
                    attacks: rng.gen_range(1..3),
                })
                .collect();
            let mut targets = Vec::new();
            for i in 0..rng.gen_range(0..6) {
                let mut reach = Vec::new();
                for a in 0..n_a {
                    if rng.gen_bool(0.35) {
                        reach.push((a, rng.gen_range(0..3)));
                    }
                }
                targets.push(Target {
                    cell: i as u8,
                    need: rng.gen_range(0..5),
                    reach,
                });
            }
            let want = hall_violation(&targets, &attackers).is_some();
            hits += usize::from(want);
            assert_eq!(hall_violated(&targets, &attackers), want);
        }
        assert!(hits > 1000, "too few violations to mean anything: {hits}");
    }

    fn t(cell: u8, need: u32, reach: &[(usize, u32)]) -> Target {
        Target {
            cell,
            need,
            reach: reach.to_vec(),
        }
    }
    fn a(n: usize) -> Vec<Attacker> {
        (0..n)
            .map(|i| Attacker {
                cell: i as u8,
                attacks: 1,
            })
            .collect()
    }

    #[test]
    fn a_single_sufficient_attacker_is_found() {
        let r = solve(&[t(0, 4, &[(0, 5)])], &a(1), 1000);
        assert_eq!(r, Assignment::Found(vec![vec![0]]));
    }

    #[test]
    fn insufficient_damage_is_proven_impossible() {
        // 3 damage against 4 health, and nothing else in range.
        let r = solve(&[t(0, 4, &[(0, 3)])], &a(1), 1000);
        assert_eq!(r, Assignment::Infeasible);
        assert_eq!(hall_violation(&[t(0, 4, &[(0, 3)])], &a(1)), Some(vec![0]));
    }

    #[test]
    fn damage_is_pooled_across_attackers() {
        // 3 + 1 kills a ghost; neither alone does.
        let r = solve(&[t(0, 4, &[(0, 3), (1, 1)])], &a(2), 1000);
        match r {
            Assignment::Found(v) => {
                let mut s = v[0].clone();
                s.sort();
                assert_eq!(s, vec![0, 1]);
            }
            other => panic!("expected a pooled kill, got {other:?}"),
        }
    }

    #[test]
    fn contention_is_resolved_where_greedy_could_fail() {
        // Two ghosts (health 4). Attacker 0 deals 5 and reaches both; 1 and 2
        // deal 3 and 1 and reach only the second. Spending the 5 on the second
        // target strands the first — the search must give the 5 to target 0.
        let targets = vec![t(10, 4, &[(0, 5)]), t(11, 4, &[(0, 5), (1, 3), (2, 1)])];
        match solve(&targets, &a(3), 10_000) {
            Assignment::Found(v) => {
                assert_eq!(
                    v[0],
                    vec![0],
                    "the only attacker for target 0 must go there"
                );
                let mut s = v[1].clone();
                s.sort();
                assert_eq!(s, vec![1, 2]);
            }
            other => panic!("expected a solution, got {other:?}"),
        }
    }

    #[test]
    fn shared_scarcity_is_proven_impossible() {
        // Two targets needing 4 each, one attacker dealing 5 reaching both:
        // total supply 5 < demand 8.
        let targets = vec![t(10, 4, &[(0, 5)]), t(11, 4, &[(0, 5)])];
        assert_eq!(solve(&targets, &a(1), 10_000), Assignment::Infeasible);
        assert!(hall_violation(&targets, &a(1)).is_some());
    }

    #[test]
    fn multi_attack_units_split_across_targets() {
        // One unit with three 1-damage attacks covers three 1-health targets —
        // the generalisation the simplified game does not yet exercise.
        let targets = vec![
            t(10, 1, &[(0, 1)]),
            t(11, 1, &[(0, 1)]),
            t(12, 1, &[(0, 1)]),
        ];
        let atk = vec![Attacker {
            cell: 0,
            attacks: 3,
        }];
        match solve(&targets, &atk, 10_000) {
            Assignment::Found(v) => assert_eq!(v, vec![vec![0], vec![0], vec![0]]),
            other => panic!("expected the multi-attacker to cover all three, got {other:?}"),
        }
        // With only two attacks it is provably impossible.
        let atk = vec![Attacker {
            cell: 0,
            attacks: 2,
        }];
        assert_eq!(solve(&targets, &atk, 10_000), Assignment::Infeasible);
    }

    #[test]
    fn independent_components_do_not_interact() {
        let targets = vec![t(10, 1, &[(0, 1)]), t(50, 1, &[(1, 1)])];
        let comps = components(&targets, &a(2));
        assert_eq!(
            comps.len(),
            2,
            "disjoint targets should not share a component"
        );
        assert!(matches!(solve(&targets, &a(2), 1000), Assignment::Found(_)));
    }

    #[test]
    fn a_tiny_budget_reports_unknown_rather_than_guessing() {
        // Wide contention with a budget of one node: the search must admit it
        // does not know, never claim infeasibility.
        // Feasible (demand 6, supply 8) so the deficiency check passes, but the
        // search space is wide enough that one node cannot settle it.
        let reach: Vec<(usize, u32)> = (0..8).map(|k| (k, 1u32)).collect();
        let targets: Vec<Target> = (0..3).map(|i| t(i, 2, &reach)).collect();
        assert_eq!(solve(&targets, &a(8), 1), Assignment::Unknown);
        // With room to search it is solvable, so "unknown" really was ignorance.
        assert!(matches!(
            solve(&targets, &a(8), 100_000),
            Assignment::Found(_)
        ));
    }

    #[test]
    fn an_unenumerable_reach_refuses_to_claim_a_proof() {
        // More reachable attackers than we can enumerate: the honest answer is
        // Unknown, never Infeasible.
        let reach: Vec<(usize, u32)> = (0..MAX_ENUMERABLE_REACH + 1).map(|k| (k, 1u32)).collect();
        let targets = vec![t(0, 99, &reach)];
        assert_eq!(
            solve(&targets, &a(MAX_ENUMERABLE_REACH + 1), 100_000),
            Assignment::Infeasible,
            "the deficiency bound still applies and is sound"
        );
        let targets = vec![t(0, 2, &reach)];
        assert_eq!(
            solve(&targets, &a(MAX_ENUMERABLE_REACH + 1), 100_000),
            Assignment::Unknown
        );
    }

    #[test]
    fn minimal_subsets_exclude_wasteful_supersets() {
        let target = t(0, 2, &[(0, 1), (1, 1), (2, 3)]);
        let subs = sufficient_subsets(&target, &[1, 1, 1]);
        assert!(subs.contains(&vec![2]), "the single 3 suffices");
        assert!(subs.contains(&vec![0, 1]), "so does 1+1");
        assert!(
            !subs.iter().any(|s| s.len() == 3),
            "using all three is never minimal: {subs:?}"
        );
    }

    #[test]
    fn hybrid_max_flow_flurry_and_multi_unsummon_splits() {
        // 1. Pure multi-attacker max-flow contention:
        //    a0 (cap 4) reaches t0(3) and t1(2); a1 (cap 4) reaches t1(2) and t2(3).
        //    Exact split: a0 -> 3 on t0 + 1 on t1; a1 -> 1 on t1 + 3 on t2.
        let targets = vec![
            t(10, 3, &[(0, 1)]),
            t(11, 2, &[(0, 1), (1, 1)]),
            t(12, 3, &[(1, 1)]),
        ];
        let atk = vec![
            Attacker { cell: 0, attacks: 4 },
            Attacker { cell: 1, attacks: 4 },
        ];
        match solve(&targets, &atk, 10_000) {
            Assignment::Found(plan) => {
                assert_eq!(plan[0].len(), 3);
                assert_eq!(plan[1].len(), 2);
                assert_eq!(plan[2].len(), 3);
                let u0 = plan.iter().flatten().filter(|&&x| x == 0).count();
                let u1 = plan.iter().flatten().filter(|&&x| x == 1).count();
                assert_eq!(u0, 4);
                assert_eq!(u1, 4);
            }
            other => panic!("expected hybrid max-flow solution, got {other:?}"),
        }
        // Increasing t1's need to 3 makes demand 9 > supply 8 -> provably Infeasible.
        let targets_bad = vec![
            t(10, 3, &[(0, 1)]),
            t(11, 3, &[(0, 1), (1, 1)]),
            t(12, 3, &[(1, 1)]),
        ];
        assert_eq!(solve(&targets_bad, &atk, 10_000), Assignment::Infeasible);

        // 2. Hybrid discrete + flurry:
        //    a0 (discrete 3) reaches t0(5) and t1(3);
        //    a1 (flurry 5, d=1) reaches t0(5) and t2(3);
        //    a2 (discrete 3) reaches t1(3).
        //    a0 MUST hit t0 so a1 can split 2->t0 and 3->t2, while a2 hits t1!
        let h_targets = vec![
            t(20, 5, &[(0, 3), (1, 1)]),
            t(21, 3, &[(0, 3), (2, 3)]),
            t(22, 3, &[(1, 1)]),
        ];
        let h_atk = vec![
            Attacker { cell: 0, attacks: 1 },
            Attacker { cell: 1, attacks: 5 },
            Attacker { cell: 2, attacks: 1 },
        ];
        match solve(&h_targets, &h_atk, 10_000) {
            Assignment::Found(plan) => {
                assert!(plan[0].contains(&0));
                assert_eq!(plan[0].iter().filter(|&&x| x == 1).count(), 2);
                assert_eq!(plan[1], vec![2]);
                assert_eq!(plan[2], vec![1, 1, 1]);
            }
            other => panic!("expected hybrid discrete+flurry solution, got {other:?}"),
        }

        // 3. Multi-unsummon (**) hitting a 2-HP persistent target twice in both greedy and solve.
        let p_targets = vec![t(30, 2, &[(0, 1)])];
        let p_atk = vec![Attacker { cell: 0, attacks: 2 }];
        let g = greedy(&p_targets, &p_atk);
        assert_eq!(g, vec![Some(vec![0, 0])]);
        assert_eq!(
            solve(&p_targets, &p_atk, 1000),
            Assignment::Found(vec![vec![0, 0]])
        );
    }
}
