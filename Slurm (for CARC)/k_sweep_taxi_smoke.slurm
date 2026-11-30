#!/bin/bash
# Smoke-sized K-sweep (Q-error vs K) for Taxi-v4. Three algos now:
# mepi_equal, memq, fedsynq -- the full paper-plot set. MEMQ is
# accepted as-is (its K-trend is structurally flat under Bellman
# weighting + saturating P^k cousins, not a bug to chase; see
# sweep_run_k_ensemble.py's "K-SCALING CAVEATS" block). Expected
# shapes: FedSynQ_distributed strictly monotone down in K (sigma/sqrt(K)
# on independent trajectories), MEPI continues to improve past MEMQ's
# plateau in the matched range, MEMQ roughly flat.
#
# WHAT'S "SMOKE" ABOUT THIS
# -------------------------
# Compared with k_sweep_taxi.slurm's production budget, only episodes
# (5000 -> 2000) and the per-task runtime budget are reduced; steps,
# cousin-mode, and the resolved BEST_CFGS block all stay identical to
# the production run so a smoke result and a production result read
# the same curve shape on the same axes. 2000 episodes is the lower
# end of the smoke range because Taxi's learning curves have been
# observed to be substantially steady by that point (dense reward
# structure converges faster than FrozenLake's sparse-goal setup, so
# the K-trend emerges sooner).
#
# K-GRID CHANGE from the earlier smoke: now 1,2,3,4,5,6 instead of
# 2,3,4,5,6,8. K=1 added as the single-cousin baseline (learner + one
# cousin at the smallest degree); K=8 dropped since the saturation
# story past K=6 is covered by previous sweeps and isn't the current
# question.
#
# OUTPUTS are written under k_sweep_outputs_smoke/ (NOT
# k_sweep_outputs/), so smoke records do not collide with any
# production records already on disk. Plot the smoke curve with:
#     python plot_k_ensemble.py --map taxi \
#         --outdir k_sweep_outputs_smoke \
#         --plot-subdir taxi_smoke
#
# ARRAY LAYOUT: 30 seeds x 3 algos (mepi_equal, memq, fedsynq) = 90 tasks.
#   SEED     = SLURM_ARRAY_TASK_ID % 30     -> 0..29
#   ALGO_IDX = SLURM_ARRAY_TASK_ID / 30     -> 0 (mepi_equal), 1 (memq), 2 (fedsynq)
#
# --time: production k_sweep_taxi.slurm budgets 14h/task at 5000 ep,
# K-grid 2,3,4,5,6,8 (sum=28 cousin passes). This smoke runs at
# 2000 ep (0.4x) with K-grid 1,2,3,4,5,6 (sum=21, ~0.75x fewer
# cousin passes), so per-task runtime scales roughly 0.4*0.75 = 0.3x
# -> ~4.2h worst case. MEPI's heavier per-step cousin planning
# (make_dynamic_mepi_model vs make_static_memq_model) pushes
# mepi_equal tasks higher; 6h is a comfortable margin above all
# three. Trim after sacct -j <jobid> reports actuals.
#
# BEFORE running:
#   1. `mkdir -p logs` in this directory (sbatch drops the output file
#      silently if logs/ doesn't exist when the job starts -- same as
#      every other k_sweep_*.slurm in this repo).
#   2. Fill in --account/--partition for your allocation.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --array=0-89
#SBATCH --job-name=k_sweep_taxi_smoke
#SBATCH --output=logs/k_sweep_taxi_smoke-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ALGOS=(mepi_equal memq fedsynq)
SEED=$(( SLURM_ARRAY_TASK_ID % 30 ))
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 30 ))
ALGO=${ALGOS[$ALGO_IDX]}

python sweep_run_k_ensemble.py --map taxi --seed "$SEED" --algo "$ALGO" \
    --k-grid 1,2,3,4,5,6 --steps 500 --episodes 2000 \
    --outdir k_sweep_outputs_smoke
