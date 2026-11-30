#!/bin/bash
# K-ensemble sweep (Q-error vs K) for FrozenLake 12x12, all 4 algos x 10 seeds.
#
# Arrays over (seed, algo) pairs (40 tasks), same layout as k_sweep_8x8.slurm.
# Uses --k-grid 2,3,4,5,6,8 so the MEMQ/FedSynQ plateau (predicted past
# K=3-4 by P^k saturation) is visible AND MEPI's continued-improvement
# regime is captured in the same figure. Benchmarked directly on 12x12's
# real MEMQ_BEST_CFG (steps=1336): 3.573e-5 s per planning step per
# cousin. K-grid sum = 2+3+4+5+6+8 = 28 cousins (vs 9 for the old 2,3,4
# grid -- 3.1x more work). At SWEEP_EPISODES=8000 that extrapolates to
# MEPI/mepi_equal (steps=1977) ~3 h worst case per (algo, seed);
# MEMQ/FedSynQ (steps=1336) ~2 h. --time set with margin above that
# 3 h bound.
#
# For MEPI's extended curve past MEMQ's K=3 breaking point (a separate,
# MEPI-only finding, not a MEMQ comparison -- see sweep_run_k_ensemble.py's
# module docstring), run separately, e.g.:
#   sbatch --array=0-19 --time=2:00:00 --job-name=k_sweep_12x12_mepi_ext \
#     --wrap='ALGOS=(mepi mepi_equal); SEED=$((SLURM_ARRAY_TASK_ID % 10)); \
#     ALGO=${ALGOS[$((SLURM_ARRAY_TASK_ID / 10))]}; \
#     python sweep_run_k_ensemble.py --map 12x12 --seed "$SEED" --algo "$ALGO" \
#     --k-grid 2,3,4,6,9,16'
#
# BEFORE running: `mkdir -p logs` in this directory (see k_sweep_8x8.slurm's
# identical note -- sbatch drops the output file silently if logs/ doesn't
# exist when the job starts).
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --array=0-59
#SBATCH --job-name=k_sweep_12x12
#SBATCH --output=logs/k_sweep_12x12-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# "mepi" (adaptive / agreement-weighted) is dropped from the K-sweep:
# it's no longer plotted (plot_k_ensemble*.py's ALGO_ORDER omits it),
# so running it on the cluster was pure waste. "mepi_equal" is the
# paper's single MEPI curve. Array shrinks from 0-39 (10 seeds x 4
# algos) to 0-29 (10 seeds x 3 algos) -- 25% cluster time saved.
ALGOS=(mepi_equal memq fedsynq)
SEED=$(( SLURM_ARRAY_TASK_ID % 20 ))
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 20 ))
ALGO=${ALGOS[$ALGO_IDX]}

python sweep_run_k_ensemble.py --map 12x12 --seed "$SEED" --algo "$ALGO" --k-grid 2,3,4,5,6,8 --steps 500
