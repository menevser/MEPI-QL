#!/bin/bash
# Smoke-sized K-sweep (Q-error vs K) for DeepSea N=20 (Osband et al.
# 2020 / bsuite). Three algos: mepi_equal, memq, fedsynq -- the same
# paper-plot 3-algo set now in the 12x12 and taxi smokes.
#
# WHY DEEPSEA
# -----------
# DeepSea N=20 is deliberately a hard-exploration triangular MDP:
# uniform-random policy reaches the +1 goal corner with probability
# 2^-N (~10^-6 at N=20). A lone Q-learner structurally never sees
# the reward signal without ensemble-assisted exploration -- exactly
# the regime where FedSynQ_distributed's K parallel trajectories
# and MEPI's policy-induced cousin planning should pull ahead of a
# single-agent baseline. The K-trend that reads as flat on 12x12
# (small, well-explored by a single epsilon-greedy agent at 5000 ep)
# should separate crisply here.
#
# STATE-SPACE COST
# ----------------
# At N=20: nominal |S| = 401 (401 = 20^2 + 1 terminal), REACHABLE
# (s,a) ~ 420 pairs (20 * 21 / 2 = 210 triangular cells x 2 actions),
# |A| = 2. Smaller reachable pool than 12x12 (~450) or taxi (~2400),
# so the coverage floor that pinned earlier smokes' L2 panels should
# be much weaker here. Episode length is EXACTLY N=20 steps by
# construction (one row per step), so 5000 ep = 100K env steps --
# fewer than taxi's 2000 ep * ~200 steps = 400K at the same episode
# count.
#
# OUTPUTS go to k_sweep_outputs_smoke/deepsea/, same convention as
# the other smokes. Plot with:
#     python plot_k_ensemble.py --map deepsea \
#         --outdir k_sweep_outputs_smoke \
#         --plot-subdir deepsea_smoke
#     python plot_k_ensemble_qinf.py --map deepsea \
#         --outdir k_sweep_outputs_smoke \
#         --plot-subdir deepsea_smoke
#
# BEST_CFGS['deepsea'] is a placeholder copied from taxi's tuned
# values (steps bumped down 1500 -> 1000 since DeepSea episodes are
# short). Treat results as "which curve shape does the paper story
# favour" rather than "final paper numbers" until a deepsea-specific
# cousin/beta/tau sweep is run.
#
# ARRAY LAYOUT: 30 seeds x 3 algos (mepi_equal, memq, fedsynq) = 90 tasks.
#   SEED     = SLURM_ARRAY_TASK_ID % 30     -> 0..29
#   ALGO_IDX = SLURM_ARRAY_TASK_ID / 30     -> 0 (mepi_equal), 1 (memq), 2 (fedsynq)
#
# --time: local benchmark (seed 0, K=4, 1000 ep, 300 steps) ran end-
# to-end in 5.5 s including initial-model estimation. Scaling to the
# slurm's 5000 ep / 500 steps / K-grid 1..6 (sum=21 cousin passes):
# ~5.5 * 5 * 1.67 * 21/4 = ~240 s/task on FedSynQ_distributed.
# MEPI/MEMQ with Bellman weighting add a few per-step ops; still
# well under 10 min per task. 1h is generous; tighten after
# sacct -j <jobid> reports actuals.
#
# BEFORE running:
#   1. `mkdir -p logs`
#   2. Fill in --account/--partition for your allocation.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --array=0-89
#SBATCH --job-name=k_sweep_deepsea_smoke
#SBATCH --output=logs/k_sweep_deepsea_smoke-%A_%a.out

module purge
module load usc
module load python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ALGOS=(mepi_equal memq fedsynq)
SEED=$(( SLURM_ARRAY_TASK_ID % 30 ))
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 30 ))
ALGO=${ALGOS[$ALGO_IDX]}

python sweep_run_k_ensemble.py --map deepsea --seed "$SEED" --algo "$ALGO" \
    --k-grid 1,2,3,4,5,6 --steps 500 --episodes 5000 \
    --outdir k_sweep_outputs_smoke
