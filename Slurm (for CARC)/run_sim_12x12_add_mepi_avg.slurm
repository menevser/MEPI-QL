#!/bin/bash
# N=500-seed MEPI-avg add-on for 12x12 FrozenLake: runs MEPI with
# weighting_mode="equal" (Theorem 1's uniform-weighting version) and
# merges MEPI_avg_data into each existing sim_outputs/sim_12x12_{seed}.npz.
# run_sim_12x12_add_mepi_avg.py reads SLURM_ARRAY_TASK_ID as its seed --
# this file is just the sbatch wrapper. See that script's module
# docstring for what gets merged and why.
#
# BEFORE running: `mkdir -p logs`, and confirm sim_outputs/sim_12x12_*.npz
# from the main production run are already in place -- this script
# REFUSES to run for a seed whose npz is missing rather than silently
# creating a partial file.
#
# --time: a single MEPI call at 12x12's SWEEP_EPISODES=8000 ran in ~7 min
# during the main run_sim_12x12.py production (one of six training passes
# per seed; the whole 6-pass script was budgeted at 3h per task). This
# script runs ONLY MEPI (equal weights), so per-task wall time should be
# comfortably under 30 min including build_map_context()/Q_opt and the
# npz read/merge. Budgeted at 0:45:00 with real margin -- check sacct
# after the first few array tasks finish and tighten for any re-run.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --array=0-99
#SBATCH --job-name=run_sim_12x12_mepi_avg
#SBATCH --output=logs/run_sim_12x12_mepi_avg-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_12x12_add_mepi_avg.py
