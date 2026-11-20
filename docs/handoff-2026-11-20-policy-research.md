# Handoff — Minions policy-target research (2026-11-15 → 11-20)

Covers commits `9b7b5bc..89f4dde` plus this document. Lineage: `lattice537` (7×7), net **gen 1356**. The 10×10
cycle (`data/models/minions/board10`) is **STOPPED** for research (user, 11-17) — do not restart it.
Running notes: `data/models/minions/lattice537/overnight.md`. Memory index: `~/.claude/projects/-home-matir-playground/memory/MEMORY.md`.

## 0. State at handoff (read first)

- **Nothing is running.** The Windows host crashed (Kernel-Power 41, unclean reboot) at **11-19 19:24**, ~9 min into
  the last replication arm. It followed ~90 min of `dxg: dxgkio_query_adapter_info / dxgkio_escape: Ioctl failed: -22`
  in `dmesg` (nvidia-smi hung; compute kept working) — likely the same NVIDIA/WSL driver trouble as earlier crashes
  (see memory `wsl_crashes.md`). Run `scripts/wsl-crashcheck.sh` after any VM death.
- **Incomplete:** `policy/verdict_rep.sh` (seed-702 replication of the deep verdicts). Arms p16, p16wopt, p16fv,
  p16mut50 have `run2/DONE`; **p16fvmut50/run2 is partial (135 searches, no DONE)**. The judge step never ran.
  `policy/tput_queue.sh` (mutant throughput / GPU saturation) never ran.
- **Resume:** `rm -rf data/models/minions/lattice537/policy/repeat_deep_v_p16fvmut50/run2` then
  `setsid nohup bash scripts/minions/lattice537/policy/verdict_rep.sh > …/policy/verdict_rep.log 2>&1 < /dev/null &`
  (it skips finished arms), then `tput_queue.sh` (it waits for verdict_rep). ~1.5 h + ~1 h.
- **Always arm a completion waiter** (Bash `run_in_background`: `until grep -q "^done" LOG || ! ps -eo args | grep -q
  "^bash QUEUE"; do sleep 30; done; tail LOG`). The GPU sat idle 3 times (11, 2.5, 13 h) because nothing woke the agent
  when a queue ended; the user called this out explicitly. Cron jobs are session-only and die with the session.
- Uncommitted before this doc: `tput_queue.sh` (nvidia-smi sampler gets `timeout -k 5 20`) — committed with this file.

## 1. Closed earlier in the conversation

- **Tier-2 CPU optimisation goal — CLOSED** at 3.013G instructions on `legal_lattice_bench` (from 8.17G); deployed
  everywhere as `9b7b5bc` prod (old binaries `*.pre-t2opt`). Details: memory `minions_t2_cpu.md`.
- **Cache locality A/B:** census made opt-in (`LATTICE_EXP_CENSUS=1`) and per-thread `LatBufs` vector pools
  (`1c597e7`); production A/B inconclusive (run-to-run noise ~10–17%), not deployed. LNode `repr(C)` reorder was worse.
- **Lean legality proofs — CLOSED** (`685ad43`, `proofs/MinionsRealize/README.md`): algorithm correctness only, no
  Rust↔Lean correspondence (user).
- **Test fix** `dfff016`: `STEPS_DISPROVE` defaults to `STEPS_DP_REALIZE`.
- Deep-only lattice-gen runs printed 10^15% thread shares; fixed (`ab7f7bb`).

## 2. Policy distillation study (user: "distil deep tree policies into t1 and t2 … see if heads sharpen")

`python/minions_policy_distill.py` — frozen trunk, frozen t2 BN (`freeze_bn`), trains on deep-game data:
- Tier 1: energy head E (softmax CE vs visit shares), plus extra `XHead` (no BN): **C** "top-centred" energy
  (target log share − log top share) and **R** "log-prob" energy (target log share) — user's requested extra heads.
- Tier 2: child prior per node (prior CE vs kid visits, t2b records) + **R node** = prior from the root
  (MSE vs log of the record's root share; needs `lattice-gen --deep-t2-backfill N`, which writes t2b with n = root share).
- Flags: `--target visits|visits1`, `--min-group-visits` (default 8000 — **too high for wopt data, use 1000**),
  `--init DIR` + `--eval-only` (read a trained head out on other held-out data). Outputs curve.jsonl, t2.pt, xhead.pt.
- Data generation: `scripts/minions/lattice537/policy/deep_t2.sh` (env B / OUT / EXTRA): 7 deep workers × 32k,
  keep-tree, hold 1.5 h + train 5 h.

Results (held-out; "excess" = CE − target entropy):

| data | t1 E excess start→best | t1 top-1 | t1 entropy (target) | t2 prior excess | t2 top-1 |
|---|---|---|---|---|---|
| old p=16 (`pdistill/visits`) | 1.96 → 1.55 (ep 8; overfits after) | 11.4 → ~13% | 6.73 → 5.8 (4.56) | 0.25 → 0.17 | 0.67 → 0.75 |
| p16wopt (`pdistill/wopt_visits`) | 1.65 → 1.39 (plateau ep 4) | 13.8 → ~17% | 6.22 → 5.5 (4.34) | 0.265 → 0.192 | 0.73 → 0.76 |

Cross-eval (`cross_eval.sh`, t1 excess): on wopt hold base 1.650 / p16-trained 1.609 / wopt-trained 1.399; on p16 hold
1.956 / 1.576 / 1.738. The wopt head keeps ~55% of its gain on the other data, the p16 head ~16% → p16 heads learn
search-specific structure. Tier-2 priors transfer fully both ways (backup choice irrelevant to t2).
Heads sharpen, but plateau by epoch ~4–8 far above target entropy — consistent with noisy targets.
Not done: self-play strength of distilled heads (user: not needed yet).

## 3. Are 32k deep targets winner's-cursed? (user question)

Harness `policy/repeat_deep.sh`: two independent 32k searches (seeds 701/702) of the same pool positions.
Env: `BP` backup p, `EXTRA` flags, `RBIN`, `TAG`, `PWC` widening c, `RUNS`, `WORKERS`, `INFL`. Essentials learnt the hard
way: 8 trees max (a 32k tree + lattices ≈ 1.4 GB), `LATGEN_FIRST_TURN_ONLY=1` (one searched turn per game; hooked in
`finish_turn_inner`, the production continuation), and unset the production tier-1 request holds
(`LATTICE_T1_ALL/MIN/WAIT_US/...`, 5× slower otherwise). Analysis `policy/analysis/repeat_groups.py`.

| arm | same top | own top share | other's share on it | kept | root kids | root evidence |
|---|---|---|---|---|---|---|
| p16 (current deep targets) | 26.0% ±2.9 | 0.27 | 0.10 | 0.37 | 1357 | 32000 |
| p1 + wopt | 34.5 ±2.4 | 0.20 | 0.10 | 0.47 | 534 | 1889 |
| p16 + wopt | 34.1 ±2.3 | 0.34 | 0.15 | 0.46 | 579 | 2452 |
| p16 wopt pw_c 4 | 42.2 ±2.3 | 0.61 | 0.30 | 0.49 | 257 | 6412 |
| p16 wopt pw_c 1 | 62.0 ±2.5 | 0.67 | 0.47 | 0.71 | 111 | 13528 |
| p16 ww 0.25 | 33.7 ±3.0 | 0.56 | 0.22 | 0.39 | 892 | 8000 |
| p16 ww 0.1 | 33.1 ±2.9 | 0.62 | 0.25 | 0.41 | 681 | 3202 |
| p1 ww 0.25 | 33.5 ±3.4 | 0.28 | 0.13 | 0.46 | 934 | 8000 |

Findings: p=16 targets are mostly search-specific (winner's curse; counting widenings as visits is most of it).
Caveats: with `--widen-option` the 32k budget counts widenings, so roots get only ~2–6k proper visits.
**Replicability ≠ quality**: pw_c 1 replicates best because it barely explores (91% of kids found by both = it echoes
the tier-2 net) — and the verdicts (§5) show it picks worst. Deep data was regenerated at p16wopt
(`policy/deept2_wopt/{hold,train}`, 1944 + 6263 turns).

## 4. New tier-1 search options (all default off; t1x match keys in brackets)

- `lattice-gen --widen-option` [`wopt`] — existing `T1Params::widen_option` (10-23 design) now reachable from self-play.
- `--widen-weight W` [`ww`] (`7edc31a`) — flat fractional widening: sample counts W visits of evidence
  (`T1Node::short`, `ne() = n − short`) in means, power-mean/shrink weights, PW, PUCT and targets. **Caveat:** in this
  tree every iteration ends in a widening (a leaf with n=1 always widens), so W rescales everything uniformly — it acts
  as a PW/c_puct change, NOT the user's idea. Kept for the record.
- `--frac-visits 1|2 --frac-temp T` [`fv`, `ftemp`] (`e7c8ccb`, fix `cca48bb`) — **the user's design**: a widening is
  visited at once but its sample counts f = min(1, π′(c)·n_parent) visits; on every later visit through the parent f is
  raised (`raise_fracs`, deltas carried to all ancestors) until 1. Evidence drives values, weights and targets; PUCT and
  PW keep raw counts. π′: 1 = PUCT prior (near-uniform in production → inert), **2 = softmax(energy/T)** from the energy
  head. Bug fixed in cca48bb: energies were only requested under `energy_prior` (`T1Params::wants_energy()` now).
  Verified active: root evidence median 87% of visits.
  User's clarification still open: their idea presumes visits that land on existing leaves without widening; today none do.
- `--mutant-p P` [`mut`] (`6fcfcd7`) — user's single-commitment mutants: a widening starts at the lattice node one
  commitment short of a child's turn (child by the reuse Thompson draw, `Key::without(v)`, `reach_prepared`, 4 tries);
  `t2_take` keeps the child out. Cheap descents → meant to saturate the GPU with value calls (throughput untested).
- Tests: `tier1_widen_weight`, `tier1_frac_visits`, `tier1_mutants` (22 tier-1 tests pass).
- `LATGEN_FIRST_TURN_ONLY=1` also writes `out/first_turns.jsonl`: position hex, the played (temp1-drawn) turn and the
  search's own choice (`best`: most evidence) with post-position hexes, n/ne/v, root_n/ne/v.

Staged binaries (7×7, `data/models/minions/lattice537/policy/`): `minions-engine.mut` = superset at `cca48bb`
(older: `.wopt`, `.ww`, `.ft`, `.fv`). Nothing deployed to the cycle; deploys are the user's call.

## 5. Deep verdicts — quality of each search's own choice (user's x-vs-y disputed method)

`policy/verdict_queue3.sh` (one 32k run per arm, same pool) → `verdict.sh`: `analysis/verdict_pool.py` (common
positions, distinct differing `best` posts → posts.bin) → `lattice-pick` judge (production spec
`pw=16/0.5:quickp:t1x=bp=inf,rp=0.25,rl=2,take=1:vprior=100:gen1356`, checkpoints 4k/16k) → `analysis/verdict_an.py`
(pick value = 1 − judge root value; mean, regret, pairwise). Round 1: 179 common positions, 177 disputed, 1037 posts.

| arm (16k judge) | mean | regret |
|---|---|---|
| **fv2 + mutant 0.5** | **0.653** | **0.034** |
| mutant 0.5 | 0.644 | 0.044 |
| p16 wopt | 0.643 | 0.045 |
| fv2 (T 1) | 0.638 | 0.050 |
| fv2 (T 0.5) | 0.637 | 0.051 |
| ww 0.25 | 0.636 | 0.052 |
| p16 | 0.634 | 0.054 |
| mutant 0.25 | 0.629 | 0.059 |
| p16 wopt pw_c 1 | 0.584 | 0.103 |

fv2+mut50 − p16 = +0.020 ± 0.008, − wopt +0.010 ± 0.006; pw_c 1 − p16 = −0.049 ± 0.012. At the 4k judge p16 led
(0.605) → judge noise matters, and with 36 pairs the leader needs replication — that is `verdict_rep.sh` (seed 702,
judge 4k/16k/32k), interrupted by the crash (§0).

## 6. Suggested next steps (in order)

1. Finish `verdict_rep.sh`; if fv2+mut50 still leads, it is the candidate deep-target search.
2. `tput_queue.sh`: searches/10 min and GPU busy for p16 / mut50 / fv2+mut50 at 16 vs 64 in flight (user's
   saturation goal; memory `feedback_gpu_saturation.md`).
3. Regenerate deep data with the winner (`deep_t2.sh` with `B=…mut OUT=deept2_X EXTRA="…"`) and distill
   (`--min-group-visits 1000`); compare curves and cross-eval against p16 / p16wopt.
4. Ideas raised but not built: π′ from the distilled energy head (`pdistill/wopt_visits`) instead of gen 1356's;
   a widening rule that sometimes revisits existing leaves so fractional evidence can discriminate (user's original
   framing); self-play strength of distilled heads only when the user asks.

## 7. Standing constraints (from the user / memory)

Commit directly to main with `-F` message files, ending with the Co-Authored-By and Claude-Session lines; never commit
`target-*`; never `git stash`. No rustfmt on the big engine files (patch with asserted-count Python replaces). Launch
long jobs with `setsid nohup … < /dev/null &`; never `pgrep -f`/`pkill -f` — find pids with `ps -eo pid,args | awk`
on exact fields and kill in a separate command. Source `scripts/ort-env.sh`. One GPU job at a time; RAM < ~24 GB
(memguard in scripts); keep ≥ 100 GB free on C:. Use `nvidia-smi.exe`, not WSL `nvidia-smi`; report P8 / low power
limits, don't change them. Never restart gpuwatch. Research phase: no cycle restarts; recommendations first, honest
numbers, no stall questions — pick, start, report, and keep the GPU busy.
