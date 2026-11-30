#!/bin/bash
# FedSynQ-only K-ensemble sweep for 12x12 FrozenLake. Companion to
# k_sweep_12x12.slurm for when you've already run mepi_equal and memq
# and only need to refresh FedSynQ (e.g. after the Algorithm-1 port of
# FedSynQ_shared in algorithms.py -- now delegates to FedSynQ).
#
# sweep_run_k_ensemble.py writes one JSON per (algo, K, seed) under
# k_sweep_outputs/12x12/<algo>_k<K>_seed<seed>.json. With --algo fedsynq
# only fedsynq_k*_seed*.json files are touched; mepi/mepi_equal/memq
# records stay on disk untouched. --overwrite is set so the existing
# fedsynq records (from the pre-fix broken FedSynQ_shared body) are
# replaced in place.
#
# Array shape: 20 seeds, 1 algo = 20 tasks. Same --k-grid 2,3,4,5,6,8 /
# --steps 500 as k_sweep_12x12.slurm, so the refreshed FedSynQ series
# re-slots cleanly into plot_k_ensemble*.py's existing figure. Reuses
# the cached k_sweep_outputs/12x12/coverage_ranking_sweep.json if it's
# already on disk from k_sweep_12x12.slurm's earlier run (ranking is
# per-map, not per-algo); otherwise one of the tasks rebuilds it.
#
# --time: slowest FedSynQ (algo, seed) pair at --k-grid 2,3,4,5,6,8 was
# ~2h in the old round-robin body estimate from k_sweep_12x12.slurm's
# own comment (steps=1336); the Algorithm-1-port body uses the base
# FEDSYNQ_HPARAMS steps=500 default per agent, which scales with K
# (K cousin-style planner passes per episode) -- closer to MEMQ's
# ~2h worst case than to FedSynQ's old ~2h. Budgeted at 2:30:00 with
# margin; tighten after sacct -j <jobid> reports actual per-task time.
#
# NOTE: if you want to probe τ (12x12's BEST_CFGS fedsynq τ=1 is a
# placeholder from the old broken sweep; see k_sweep_ext_12x12_fedsynq_
# tau11.slurm's comment), add --fedsynq-tau N here and change the
# --out-tag so probe records sit beside the baseline rather than
# overwriting it.
#
# BEFORE running: `mkdir -p logs`. Fill in --account/--partition.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2:30:00
#SBATCH --array=0-19
#SBATCH --job-name=k_sweep_12x12_fedsynq
#SBATCH --output=logs/k_sweep_12x12_fedsynq-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEED=$SLURM_ARRAY_TASK_ID

python sweep_run_k_ensemble.py --map 12x12 --seed "$SEED" --algo fedsynq \
    --k-grid 2,3,4,5,6,8 --steps 500 --overwrite
