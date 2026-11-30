#!/bin/bash
# FedSynQ-only K-ensemble sweep for 8x8 FrozenLake. Companion to
# k_sweep_8x8.slurm for when you've already run mepi_equal and memq and
# only need to refresh FedSynQ (e.g. after the Algorithm-1 port of
# FedSynQ_shared in algorithms.py -- now delegates to FedSynQ).
#
# sweep_run_k_ensemble.py writes one JSON per (algo, K, seed) under
# k_sweep_outputs/8x8/<algo>_k<K>_seed<seed>.json. With --algo fedsynq
# only fedsynq_k*_seed*.json files are touched; mepi/mepi_equal/memq
# records stay on disk untouched. --overwrite is set so the existing
# fedsynq records (from the pre-fix broken FedSynQ_shared body) are
# replaced in place.
#
# Array shape: 10 seeds, 1 algo = 10 tasks. Same --k-grid 2,3,4,5,6,8 /
# --steps 500 as k_sweep_8x8.slurm, so the refreshed FedSynQ series
# re-slots cleanly into plot_k_ensemble*.py's existing figure. Reuses
# the cached k_sweep_outputs/8x8/coverage_ranking_sweep.json if it's
# already on disk from k_sweep_8x8.slurm's earlier run (ranking is
# per-map, not per-algo); otherwise one of the tasks rebuilds it.
#
# --time: slowest FedSynQ (algo, seed) pair at --k-grid 2,3,4,5,6,8 was
# ~18 min in the old round-robin body; the Algorithm-1-port body does
# K cousin-style planner passes per episode (closer to MEMQ's ~45 min
# worst case) instead of 1 real-env rollout per episode. Budgeted
# conservatively at 1:00:00; tighten after sacct -j <jobid> reports
# actual per-task wall time.
#
# BEFORE running: `mkdir -p logs`. Fill in --account/--partition.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --array=0-9
#SBATCH --job-name=k_sweep_8x8_fedsynq
#SBATCH --output=logs/k_sweep_8x8_fedsynq-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEED=$SLURM_ARRAY_TASK_ID

python sweep_run_k_ensemble.py --map 8x8 --seed "$SEED" --algo fedsynq \
    --k-grid 2,3,4,5,6,8 --steps 500 --overwrite
