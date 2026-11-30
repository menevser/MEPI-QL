#!/bin/bash
# K-ensemble sweep (Q-error vs K) for Taxi-v4, 3 algos x 20 seeds.
#
# Arrays over (seed, algo) pairs (60 tasks), same layout as
# k_sweep_12x12.slurm. ALGOS=(mepi_equal memq fedsynq) -- the adaptive
# "mepi" variant is no longer plotted (see PR #65/#66) so it is
# skipped here too. Uses --k-grid 2,3,4,5,6,8 --steps 500
# --episodes 5000: the extended K-grid captures both the MEMQ/FedSynQ
# plateau past K=3-4 and MEPI's continued improvement regime;
# --episodes 5000 is a trade-off between cluster time and letting the
# learner finish propagating value on Taxi. Benchmarked against taxi's
# real MEPI config (steps=1513): ~2.16e-4 s per planning step per
# cousin. K-grid sum=2+3+4+5+6+8=28 cousins at 5000 episodes gives
# roughly 28 * 5000 * 1513 * 2.16e-4 s ~= 46000 s ~= 12.7 h per
# MEPI (algo, seed) worst case; MEMQ/FedSynQ (steps=919) ~8 h.
# --time budgeted at 14 hours with margin.
#
# For MEPI's extended curve past MEMQ's K=3 breaking point (a separate,
# MEPI-only finding, not a MEMQ comparison -- see sweep_run_k_ensemble.py's
# module docstring), run separately, e.g.:
#   sbatch --array=0-19 --time=1:15:00 --job-name=k_sweep_taxi_mepi_ext \
#     --wrap='ALGOS=(mepi mepi_equal); SEED=$((SLURM_ARRAY_TASK_ID % 10)); \
#     ALGO=${ALGOS[$((SLURM_ARRAY_TASK_ID / 10))]}; \
#     python sweep_run_k_ensemble.py --map taxi --seed "$SEED" --algo "$ALGO" \
#     --k-grid 2,3,4,6,9,16'
#
# BEFORE running: `mkdir -p logs` in this directory (see k_sweep_8x8.slurm's
# identical note).
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=14:00:00
#SBATCH --array=0-59
#SBATCH --job-name=k_sweep_taxi
#SBATCH --output=logs/k_sweep_taxi-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ALGOS=(mepi_equal memq fedsynq)
SEED=$(( SLURM_ARRAY_TASK_ID % 20 ))
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 20 ))
ALGO=${ALGOS[$ALGO_IDX]}

python sweep_run_k_ensemble.py --map taxi --seed "$SEED" --algo "$ALGO" --k-grid 2,3,4,5,6,8 --steps 500 --episodes 5000
