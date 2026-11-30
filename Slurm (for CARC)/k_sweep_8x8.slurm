#!/bin/bash
# K-ensemble sweep (Q-error vs K) for FrozenLake 8x8, all 4 algos x 10 seeds.
#
# Arrays over (seed, algo) pairs, not just seeds -- 40 tasks instead of 10,
# so wall-clock is bounded by the slowest single (algo, seed) pair instead
# of the serial sum across all 4 algos. Uses --k-grid 2,3,4,5,6,8 so the
# MEMQ/FedSynQ plateau (predicted past K=3-4 on 8x8 by P^k saturation,
# see sweep_run_k_ensemble.py's module docstring) is clearly visible AND
# MEPI's continued-improvement regime is captured in the same figure.
# Per-cousin-step rate benchmarked directly on 8x8's real MEMQ_BEST_CFG
# (steps=1656): 2.615e-5 s per planning step per cousin. K-grid sum = 2+3
# +4+5+6+8 = 28 cousins (vs 9 for the old 2,3,4 grid -- 3.1x more
# work). At SWEEP_EPISODES=3500 that extrapolates to MEMQ (steps=1656)
# ~45 min worst case per (algo, seed); MEPI/mepi_equal (steps=445)
# ~12 min; FedSynQ (steps=674) ~18 min. --time set with margin above
# the 45 min bound. Each task also pays a one-time ~10-15s coverage-ranking cost on
# its first run for a given map (cached to
# k_sweep_outputs/<map>/coverage_ranking.json after); with 40 tasks
# starting concurrently, several will redundantly recompute it before the
# cache file exists -- harmless (the write is atomic, so no corruption
# risk), just a few redundant CPU-seconds.
#
# For MEPI's extended curve past MEMQ's K=3 breaking point (a separate,
# MEPI-only finding, not a MEMQ comparison -- see module docstring), run
# separately, e.g.:
#   sbatch --array=0-19 --time=0:30:00 --job-name=k_sweep_8x8_mepi_ext \
#     --wrap='ALGOS=(mepi mepi_equal); SEED=$((SLURM_ARRAY_TASK_ID % 10)); \
#     ALGO=${ALGOS[$((SLURM_ARRAY_TASK_ID / 10))]}; \
#     python sweep_run_k_ensemble.py --map 8x8 --seed "$SEED" --algo "$ALGO" \
#     --k-grid 2,3,4,6,9,16'
#
# task_id -> seed = task_id % 10, algo = ALGOS[task_id / 10]
#
# BEFORE running: `mkdir -p logs` in this directory -- sbatch opens
# --output's path when the job STARTS, so if logs/ doesn't exist yet the
# job produces no output file at all (this bit us before: see the
# sweep_common.py/logs/ diagnosis earlier in this session).
#
# Fill in --account/--partition for your allocation (see grid.slurm for
# this repo's existing example) -- left unset here since it's
# cluster/allocation-specific and I don't know your current one.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --array=0-29
#SBATCH --job-name=k_sweep_8x8
#SBATCH --output=logs/k_sweep_8x8-%A_%a.out

module purge
module load usc
module load python

# Keep numpy's BLAS backend single-threaded -- see run_sim_carc.slurm's
# identical comment: cpus-per-task=1 only reserves one core, and BLAS
# defaulting to more threads than that is wasted contention on a shared
# node running many array tasks at once. sweep_run_k_ensemble.py also sets
# these itself (os.environ.setdefault, so an explicit export here still
# wins) as a second line of defense for direct/non-sbatch invocations.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# "mepi" (adaptive / agreement-weighted) is dropped from the K-sweep:
# it's no longer plotted (plot_k_ensemble*.py's ALGO_ORDER omits it),
# so running it on the cluster was pure waste. "mepi_equal" is the
# paper's single MEPI curve. Array shrinks from 0-39 (10 seeds x 4
# algos) to 0-29 (10 seeds x 3 algos) -- 25% cluster time saved.
ALGOS=(mepi_equal memq fedsynq)
SEED=$(( SLURM_ARRAY_TASK_ID % 10 ))
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 10 ))
ALGO=${ALGOS[$ALGO_IDX]}

python sweep_run_k_ensemble.py --map 8x8 --seed "$SEED" --algo "$ALGO" --k-grid 2,3,4,5,6,8 --steps 500
