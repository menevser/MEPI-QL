#!/bin/bash
# Re-run ONLY FedSynQ on top of an existing N=500-seed 8x8 FrozenLake
# production set. Mirrors run_sim_carc.slurm (same array shape, same
# env/module setup), but calls run_sim_carc_add_fedsynq.py -- which
# requires an existing sim_outputs/sim_8x8_{seed}.npz produced by
# run_sim_carc.py / run_sim_carc.slurm and merges FedSynQ_best_data into
# it in place (every other key preserved).
#
# Use this after a change to FedSynQ (e.g. the Algorithm-1 port of
# FedSynQ_shared, which now delegates to FedSynQ) to refresh only the
# FedSynQ series without re-paying for QL / MEMQ / MEPI. The 500 output
# files are untouched except for FedSynQ_best_data, which run_sim_carc_
# add_fedsynq.py overwrites atomically (read-all-then-np.savez), so a
# task that crashes partway leaves the npz unmodified.
#
# BEFORE running: `mkdir -p logs`. Verify sim_outputs/sim_8x8_*.npz
# already exist for the seeds in the array range (0..499); the script
# raises FileNotFoundError on a missing seed rather than silently
# creating a partial file.
#
# --time: FedSynQ at FEDSYNQ_BEST_CFG (steps=674, buffer_update_rate=27,
# K=len(k_vals)=2, tau=11, EPISODES=3500) is a single ensemble pass per
# task plus compute_optimal_q_table + the model-estimation warm-up.
# Budgeted at 0:25:00 -- about 1/2 of run_sim_carc.slurm's 0:45:00
# (which trains all three algorithms sequentially); tighten after
# sacct -j <jobid> reports actual per-task wall time.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:25:00
#SBATCH --array=0-499
#SBATCH --job-name=add_fedsynq_8x8
#SBATCH --output=logs/add_fedsynq_8x8-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_carc_add_fedsynq.py
