# Pre-Spell `gen 760` Champion & Solver Checkpoint

Before simplifying the solver to drop `allow_exile` and legacy pre-spell solver flags, the last full pre-spell-compatible solver revision was archived alongside the frozen pre-spell `board10` champion (`gen 760`).

- **Frozen Champion Weights:** `data/models/minions/board10/nets/gen760` (copied pointer in `data/models/minions/board10/nets/gen760/SOLVER_CHECKPOINT.md`)
- **Annotated Git Tag:** `pre-spell-gen760-checkpoint`
- **Commit SHA:** `3a6b646d521f9261e9675958959bacf554e68e77`
- **Tests at Checkpoint:** `910/910` `--release --features board10 --lib` (default & `LATTICE_EVICT=3`), `1,020/1,020` Wave-6 diff parity.

## Restoring / Evaluating `gen 760`
```bash
git worktree add /tmp/minions-gen760 pre-spell-gen760-checkpoint
cd /tmp/minions-gen760
cargo build --release -p minions-engine --features board10,cuda
```
Point the built binary at `data/models/minions/board10/nets/gen760` (monolithic `tier1.onnx` + `tier2.onnx` + `tier2_energy.onnx`, spells disabled).
