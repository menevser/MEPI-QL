#!/bin/bash
# Final N=500-seed production run for 12x12 FrozenLake: MEMQ/MEPI/FedSynQ
# best K=3 configs (run_sim_12x12.py's MEMQ_BEST_CFG/MEPI_BEST_CFG/
# FEDSYNQ_BEST_CFG -- see that script's own docstring for where the cousin
# indices came from). run_sim_12x12.py already reads SLURM_ARRAY_TASK_ID as
# its seed and writes one sim_outputs/sim_12x12_{seed}.npz per task, so no
# script changes are needed -- this file is just the sbatch wrapper.
#
# NOTE: unlike run_sim_carc.py (8x8, which only trains the 3 "best" configs),
# run_sim_12x12.py ALSO trains QL, MEMQ_BASELINE_CFG, and
# FEDSYNQ_BASELINE_CFG for reference/sanity checking -- 6 total training
# passes per seed instead of 3. plot_carc.py's 12x12 entry only plots the 3
# "best" series, so the baseline runs are pure overhead for the final plot.
# If cluster time is tight at N=500, consider commenting out the baseline
# calls (data_memq_baseline/data_fedsynq_baseline) and QL in
# run_sim_12x12.py before running this -- not done here since that changes
# the script's behavior beyond just wrapping it.
#
# BEFORE running: `mkdir -p logs`, and clear out any stale sim_outputs/
# sim_12x12_*.npz from earlier sanity/smoke-test runs so plot_carc.py
# doesn't average a handful of pre-fix seeds in with the real 500.
#
# --time: MEMQ_BEST_CFG's own K=3 finalize run took ~7.1 min at this
# script's SWEEP_EPISODES=8000 (combo_sweep_finalize_12x12.slurm's own
# comment); this script trains 6 passes sequentially (QL + 5 ensemble
# configs) at that same episode budget, plus N_EVAL_ROLLOUTS=30 (vs the
# sweep's default 10) -- budgeted generously for the first full-scale run.
# Check actual per-task wall time (sacct -j <jobid>) after the array starts
# and tighten this (or trim the baseline runs per the note above) for any
# re-run.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --array=0-499
#SBATCH --job-name=run_sim_12x12
#SBATCH --output=logs/run_sim_12x12-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_12x12.py
