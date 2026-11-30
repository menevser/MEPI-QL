#!/bin/bash
# FedSynQ-only K-ensemble sweep for Taxi-v4. Companion to
# k_sweep_taxi.slurm for when you've already run mepi_equal and memq
# and only need to refresh FedSynQ (e.g. after the Algorithm-1 port of
# FedSynQ_shared in algorithms.py -- now delegates to FedSynQ).
#
# sweep_run_k_ensemble.py writes one JSON per (algo, K, seed) under
# k_sweep_outputs/taxi/<algo>_k<K>_seed<seed>.json. With --algo fedsynq
# only fedsynq_k*_seed*.json files are touched; mepi/mepi_equal/memq
# records stay on disk untouched. --overwrite is set so the existing
# fedsynq records (from the pre-fix broken FedSynQ_shared body) are
# replaced in place.
#
# Array shape: 20 seeds, 1 algo = 20 tasks. Same --k-grid 2,3,4,5,6,8 /
# --steps 500 / --episodes 5000 as k_sweep_taxi.slurm, so the refreshed
# FedSynQ series re-slots cleanly into plot_k_ensemble*.py's existing
# figure. Reuses the cached k_sweep_outputs/taxi/coverage_ranking_
# sweep.json if it's already on disk from k_sweep_taxi.slurm's earlier
# run (ranking is per-map, not per-algo); otherwise one of the tasks
# rebuilds it.
#
# --time: k_sweep_taxi.slurm budgets 14:00:00 for its worst-single-pair
# case (MEPI K=8 at steps=500, episodes=5000). FedSynQ at the same
# per-pair budget is similar in cost per the comment in k_sweep_12x12.
# slurm (K cousin-style planner passes per episode under the Algorithm-1
# port). Budgeted 10:00:00 with margin; tighten after sacct -j <jobid>
# reports actual per-task time.
#
# BEFORE running: `mkdir -p logs`. Fill in --account/--partition.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --array=0-19
#SBATCH --job-name=k_sweep_taxi_fedsynq
#SBATCH --output=logs/k_sweep_taxi_fedsynq-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEED=$SLURM_ARRAY_TASK_ID

python sweep_run_k_ensemble.py --map taxi --seed "$SEED" --algo fedsynq \
    --k-grid 2,3,4,5,6,8 --steps 500 --episodes 5000 --overwrite
