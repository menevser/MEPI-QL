#!/bin/bash
# Final N=500-seed production run for Taxi-v4 (is_rainy + fickle_passenger):
# MEMQ/MEPI/FedSynQ best K=3 configs (run_sim_taxi.py's own j_vals/k_vals --
# see that script's module docstring for where they came from). Also trains
# QL for reference. run_sim_taxi.py already reads SLURM_ARRAY_TASK_ID as its
# seed and writes one sim_outputs/sim_taxi_{seed}.npz per task, so no script
# changes are needed -- this file is just the sbatch wrapper.
#
# BEFORE running: `mkdir -p logs`, and clear out any stale sim_outputs/
# sim_taxi_*.npz from earlier sanity/smoke-test runs so plot_taxi.py doesn't
# average a handful of pre-fix seeds in with the real 500.
#
# --time: run_sim_taxi.py's production EPISODES is now 15000 (bumped
# from 5000 to match EPISODES_BY_MAP["taxi"]=15000 in
# sweep_run_k_ensemble.py). The old 5000-ep baseline was ~27 min per
# K=3 algorithm; at 15000 (3x) that's ~80 min per algorithm, and this
# script runs QL + MEPI + MEMQ + FedSynQ sequentially, so a single
# task is ~4-5h plus the one-time compute_optimal_q_table() cost. Set
# with real margin. Check actual per-task wall time (sacct -j <jobid>)
# after the array starts and tighten for any re-run.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --array=0-199
#SBATCH --job-name=run_sim_taxi
#SBATCH --output=logs/run_sim_taxi-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_taxi.py
