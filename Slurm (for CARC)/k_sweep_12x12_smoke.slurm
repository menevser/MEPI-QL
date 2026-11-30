#!/bin/bash
# Smoke-sized K-sweep (Q-error vs K) for FrozenLake 12x12. Three algos
# now: mepi_equal, memq, fedsynq -- the full paper-plot set. MEMQ is
# accepted as-is (its K-trend is structurally flat under Bellman
# weighting + saturating P^k cousins, not a bug to chase; see
# sweep_run_k_ensemble.py's "K-SCALING CAVEATS" block). Expected
# shapes: FedSynQ_distributed strictly monotone down in K (sigma/sqrt(K)
# on independent trajectories), MEPI continues to improve past MEMQ's
# plateau in the matched range, MEMQ roughly flat.
#
# WHAT'S "SMOKE" ABOUT THIS
# -------------------------
# Compared with k_sweep_12x12.slurm's production budget, only episodes
# (8000 -> 5000) and the per-task runtime budget are reduced; steps,
# cousin-mode, and the resolved BEST_CFGS block all stay identical to
# the production run so a smoke result and a production result read
# the same curve shape on the same axes. 5000 episodes is the second
# bump (1500 -> 3000 -> 5000) -- at 1500 the L2 panel was pinned by
# unvisited-cell error floor, at 3000 that floor started to lift but
# per-algo K-separation was still shallow, 5000 should give MEPI room
# to show continued-improvement past where MEMQ plateaus.
#
# K-GRID CHANGE from the earlier smoke: now 1,2,3,4,5,6 instead of
# 2,3,4,5,6,8. K=1 is the single-cousin baseline (learner + one
# cousin at the smallest degree); K=8 dropped since the saturation
# story past K=6 is already covered by prior sweeps and isn't the
# current question. 21 cousin planning passes per task (1+2+3+4+5+6)
# vs. the earlier 28 (2+3+4+5+6+8) -- ~25% less cousin-planning work
# per task.
#
# OUTPUTS are written under k_sweep_outputs_smoke/ (NOT
# k_sweep_outputs/), so smoke records do not collide with any
# production records already on disk. Plot the smoke curve with:
#     python plot_k_ensemble.py --map 12x12 \
#         --outdir k_sweep_outputs_smoke \
#         --plot-subdir 12x12_smoke
#
# ARRAY LAYOUT: 30 seeds x 3 algos (mepi_equal, memq, fedsynq) = 90 tasks.
#   SEED     = SLURM_ARRAY_TASK_ID % 30     -> 0..29
#   ALGO_IDX = SLURM_ARRAY_TASK_ID / 30     -> 0 (mepi_equal), 1 (memq), 2 (fedsynq)
#
# --time: at the 5000-ep budget (1.67x the prior 3000-ep smoke), per-
# task runtime scales roughly linearly with episodes. The 3000-ep
# version landed MEMQ/FedSynQ_distributed around ~20 min/task (local
# bench: ~85s per K=4 run at 3000 ep / 500 steps); at 5000 ep that
# extrapolates to ~33 min/task, and MEPI's heavier per-step cousin
# planning (make_dynamic_mepi_model vs make_static_memq_model) pushes
# it higher. 3:30 is a comfortable margin above all three; tighten
# after sacct -j <jobid>.
#
# BEFORE running:
#   1. `mkdir -p logs` in this directory (sbatch drops the output file
#      silently if logs/ doesn't exist when the job starts -- same as
#      every other k_sweep_*.slurm in this repo).
#   2. Fill in --account/--partition for your allocation.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=3:30:00
#SBATCH --array=0-89
#SBATCH --job-name=k_sweep_12x12_smoke
#SBATCH --output=logs/k_sweep_12x12_smoke-%A_%a.out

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

python sweep_run_k_ensemble.py --map 12x12 --seed "$SEED" --algo "$ALGO" \
    --k-grid 1,2,3,4,5,6 --steps 500 --episodes 5000 \
    --outdir k_sweep_outputs_smoke
