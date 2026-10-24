# Minions run scripts

Cycle drivers, eval and experiment scripts for the Minions runs, by lineage
(`lattice537/`, `steps/`, `lattice/`). Their data (nets, self-play data, logs,
matches) lives under the gitignored `data/models/minions/<lineage>/`, and
each script there is a symlink back to its copy here, so the commands and
paths the scripts use (e.g. `bash data/models/minions/lattice537/start_cycle.sh`)
keep working. Scripts run from the repo root.

`lattice537/` (the active lineage):
- `start_cycle.sh` — the recipe (env flags) and the launcher; `cycle.sh` is the
  generate / train / gate loop, launched through the data dir's link so its
  command line stays `bash data/models/minions/lattice537/cycle.sh`.
- `gate.sh`, `chunked_match.py` — gates and matches (chunked so they never
  start beside the learner).
- `cycle_pw` — the self-play widening (written by `apply_sweep.sh`).
- `deep/`, `exp/` and the `*_ab/`, `*_sweep/` folders — experiments; their
  outputs stay in the matching data folders.
