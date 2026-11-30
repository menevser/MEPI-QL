#!/bin/bash
# N=500-seed MEPI-avg add-on for 8x8 FrozenLake: runs MEPI with
# weighting_mode="equal" (Theorem 1's uniform-weighting version) and
# merges MEPI_avg_data into each existing sim_outputs/sim_8x8_{seed}.npz.
# run_sim_carc_add_mepi_avg.py reads SLURM_ARRAY_TASK_ID as its seed --
# this file is just the sbatch wrapper. See that script's module
# docstring for what gets merged and why.
#
# BEFORE running: `mkdir -p logs`, and confirm sim_outputs/sim_8x8_*.npz
# from the main production run are already in place -- this script
# REFUSES to run for a seed whose npz is missing rather than silently
# creating a partial file.
#
# --time: a single MEPI call at 8x8's EPISODES=3500 ran in ~2 min during
# the main run_sim_carc.py production (combo_sweep_finalize_8x8.slurm's
# own timing comment). This script runs ONLY MEPI (equal weights), so
# per-task wall time should be comfortably under 20 min including
# compute_optimal_q_table() and npz read/merge. Budgeted at 0:30:00 with
# real margin -- check sacct after the first few array tasks finish and
# tighten for any re-run.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --array=0-99
#SBATCH --job-name=run_sim_8x8_mepi_avg
#SBATCH --output=logs/run_sim_8x8_mepi_avg-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_carc_add_mepi_avg.py
