#!/bin/bash
# Run from the wICE checkout. A single dependent job writes the batch-wide comparison and winning GIF.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
batch=$(sbatch --parsable --job-name=stage5-vision --cpus-per-task=5 --array=0-2%2 \
    cluster/train_cpu.slurm --study stage5-vision)
echo "Training array: $batch"
sbatch --job-name=stage5-best --dependency="afterok:${batch%%;*}" --kill-on-invalid-dep=yes \
    --cpus-per-task=1 --time=00:30:00 cluster/train_cpu.slurm --best-replay stage5-vision
echo "After both jobs: runs/studies/stage5-vision/episode_best.gif and comparison.md"
