#!/bin/bash
# Re-run ONLY FedSynQ on top of an existing N=200-seed Taxi-v4 production
# set. Mirrors run_sim_taxi.slurm (same array shape, same env/module
# setup), but calls run_sim_taxi_add_fedsynq.py -- which requires an
# existing sim_outputs/<RUN_TAG>/sim_taxi_{seed}.npz produced by
# run_sim_taxi.py / run_sim_taxi.slurm and merges FedSynQ_data into it
# in place (every other key preserved).
#
# Use this after a change to FedSynQ (e.g. the Algorithm-1 port of
# FedSynQ_shared, which now delegates to FedSynQ) to refresh only the
# FedSynQ series without re-paying for QL / MEMQ / MEPI. Overwrite is
# atomic (read-all-then-np.savez), so a task that crashes partway
# leaves the npz unmodified.
#
# BEFORE running: `mkdir -p logs`. Verify sim_outputs/<RUN_TAG>/
# sim_taxi_*.npz already exist for the seeds in the array range (0..199);
# the script raises FileNotFoundError on a missing seed rather than
# silently creating a partial file.
#
# RUN_TAG selection: run_sim_taxi.py / run_sim_taxi.slurm write to
# sim_outputs/<RUN_TAG>/, where RUN_TAG defaults to "const05" (set via
# the sbatch --export line, same as run_sim_taxi.slurm). Pass a
# different one to re-run FedSynQ for a different RUN_TAG batch:
#   sbatch --export=ALL,RUN_TAG=const05 --array=0-199 multi_run_add_fedsynq_taxi.slurm
#   sbatch --export=ALL,RUN_TAG=j256   --array=0-199 multi_run_add_fedsynq_taxi.slurm
#   sbatch --export=ALL,RUN_TAG=decay  --array=0-199 multi_run_add_fedsynq_taxi.slurm
# PLAN_ALPHA/PLAN_DECAY/TAXI_FICKLE are also carried through when exported
# (same semantics as run_sim_taxi.slurm) so the FedSynQ re-run's planner
# settings match the batch it's being merged into.
#
# --time: one FedSynQ ensemble pass per task at EPISODES=15000, K=3,
# steps=500, buffer_update_rate=25, plus compute_optimal_q_table (non-
# trivial for Taxi's 500 states) + the model-estimation warm-up.
# run_sim_taxi.slurm's 8:00:00 covers 4 training passes (QL + MEPI +
# MEMQ + FedSynQ); one FedSynQ pass alone is roughly 1/4 of that.
# Budgeted 2:30:00 with headroom; tighten after sacct -j <jobid>
# reports actual per-task wall time.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2:30:00
#SBATCH --array=0-199
#SBATCH --job-name=add_fedsynq_taxi
#SBATCH --output=logs/add_fedsynq_taxi-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_taxi_add_fedsynq.py
