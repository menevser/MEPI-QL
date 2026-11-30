#!/bin/bash
# Final N=500-seed production run for 8x8 FrozenLake: MEMQ/MEPI/FedSynQ, all
# three in their sweep-tuned best K=3 configs (run_sim_carc.py's
# MEMQ_BEST_CFG/MEPI_BEST_CFG/FEDSYNQ_BEST_CFG -- see that script's own
# docstring for where the cousin indices came from). run_sim_carc.py already
# reads SLURM_ARRAY_TASK_ID as its seed and writes one
# sim_outputs/sim_8x8_{seed}.npz per task, so no script changes are needed --
# this file is just the sbatch wrapper.
#
# BEFORE running: `mkdir -p logs`, and clear out any stale sim_outputs/
# sim_8x8_*.npz from earlier sanity/smoke-test runs so plot_carc.py doesn't
# average a handful of pre-fix seeds in with the real 500.
#
# --time: MEMQ_BEST_CFG/MEPI_BEST_CFG's own K=3 finalize run took ~2.3 min
# at this script's EPISODES=3500 (combo_sweep_finalize_8x8.slurm's own
# comment); this script trains all 3 algorithms (MEMQ, MEPI, FedSynQ)
# sequentially at K=3 plus N_EVAL_ROLLOUTS=30 (vs the sweep's default 10) --
# budgeted generously since this is the first time this script has been run
# at full N=500 scale. Check actual per-task wall time (sacct -j <jobid>)
# after the array starts and tighten this for any re-run.
#
# Fill in --account/--partition for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --array=0-499
#SBATCH --job-name=run_sim_8x8
#SBATCH --output=logs/run_sim_8x8-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 run_sim_carc.py
