#!/bin/bash
# Re-run ONLY FedSynQ on top of an existing N=500-seed 12x12 FrozenLake
# production set. Mirrors run_sim_12x12.slurm (same array shape, same
# env/module setup), but calls run_sim_12x12_add_fedsynq.py -- which
# requires an existing sim_outputs/sim_12x12_{seed}.npz produced by
# run_sim_12x12.py / run_sim_12x12.slurm and merges both
# FedSynQ_baseline_data AND FedSynQ_best_data into it in place (every
# other key preserved).
#
# Use this after a change to FedSynQ (e.g. the Algorithm-1 port of
# FedSynQ_shared, which now delegates to FedSynQ) to refresh only the two
# FedSynQ series without re-paying for QL / MEMQ_baseline / MEMQ_best /
# MEPI_best. Overwrite is atomic (read-all-then-np.savez), so a task
# that crashes partway leaves the npz unmodified.
#
# BEFORE running: `mkdir -p logs`. Verify sim_outputs/sim_12x12_*.npz
# already exist for the seeds in the array range (0..499); the script
# raises FileNotFoundError on a missing seed rather than silently
# creating a partial file.
#
# --time: two FedSynQ ensemble passes per task at SWEEP_EPISODES=8000,
# K=3, steps=500, buffer_update_rate=25, plus compute_optimal_q_table +
# the model-estimation warm-up. run_sim_12x12.slurm's 3:00:00 covers
# 6 training passes (QL + 2 MEMQ + 1 MEPI + 2 FedSynQ); 2 FedSynQ passes
# alone is roughly 1/3 of that. Budgeted 1:00:00 with headroom; tighten
# after sacct -j <jobid> reports actual per-task wall time.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --array=0-499
#SBATCH --job-name=add_fedsynq_12x12
#SBATCH --output=logs/add_fedsynq_12x12-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_12x12_add_fedsynq.py
