#!/bin/bash
# Disk cleanup before a vhdx compaction (2026-11-04, user request). Removes obsolete data only; nets, logs, results,
# the cycle's data/, deep/run32k*, nnue8's newest rows (energy5, slot2) and target/ + target-ts2/ stay.
# Run without arguments for a dry run (sizes), with --yes to delete.
cd /home/matir/playground
L=data/models/minions/lattice537; D=data/models/minions
paths=(
  # old replay buffers / snapshots of the sampled-AZ lineage (Sept; its champion net live/best stays)
  $D/buffer_archive $D/buffer_pre_refine_gen361 $D/live/buffer $D/live/snapshots
  # Sept NNUE distillation positions (the student nets stay)
  data/minions_nnue/positions data/minions_nnue/labelled
  # superseded NNUE training rows (rows_energy5 / rows_slot2 stay)
  $L/nnue8/rows_energy.bin $L/nnue8/rows_energy.bin.prior $L/nnue8/rows_energy.bin.trunk
  $L/nnue8/rows_energy2.bin $L/nnue8/rows_energy2.bin.prior $L/nnue8/rows_energy2.bin.trunk
  $L/nnue8/rows_energy3.bin $L/nnue8/rows_energy3.bin.prior $L/nnue8/rows_energy3.bin.trunk
  $L/nnue8/rows_energy4.bin $L/nnue8/rows_energy4.bin.prior $L/nnue8/rows_energy4.bin.trunk
  $L/nnue8/rows_slot.bin $L/nnue8/rows_slot.bin.prior $L/nnue8/rows_slot.bin.trunk $L/nnue8/rows_slot.exp
  $L/nnue8/rows_t1leaf.bin
  # build caches no longer used (rebuildable)
  target-dev target-fp target-mi target-ts
)
# training chunks of concluded experiments (their nets, logs and match results stay)
chunk_dirs=($L/xchain $L/xchain2 $L/chainexp $L/vchain $L/archive_t2_from_t1 $L/distill2 $L/distill_lv $L/teacher_lv)
tot=0
gb() { awk -v b="$1" 'BEGIN {printf "%6.1f GB", b / 1e9}'; }
for p in "${paths[@]}"; do [ -e "$p" ] && { s=$(du -sxb "$p" | cut -f1); tot=$((tot + s)); echo "$(gb $s)  $p"; }; done
cs=$(find "${chunk_dirs[@]}" -name 'chunk_*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
tot=$((tot + cs)); echo "$(gb $cs)  chunk_*.bin under ${chunk_dirs[*]}"
echo "total $(gb $tot)"
if [ "$1" = "--yes" ]; then
  for p in "${paths[@]}"; do rm -rf "$p"; done
  find "${chunk_dirs[@]}" -name 'chunk_*.bin' -delete
  df -h / | tail -1
  echo "Then compact from Windows (WSL shut down): wsl --shutdown; diskpart: select vdisk file=<ext4.vhdx>; compact vdisk"
else
  echo "dry run; rerun with --yes to delete"
fi
