"""12x12: a step between 10x10 (already validated, MEPI > MEMQ > QL) and 16x16 (needs much heavier machinery -- see run_sim_16x16.py's docstring)."""
import os
import numpy as np
from algorithms import Q_learning, MEMQ, MEPI, FedSynQ, FedSynQ_shared
from sweep_run_k_ensemble import build_map_context
from pathlib import Path

SWEEP_EPISODES = 8000
EVAL_EVERY = 25

MEMQ_BASELINE_CFG = dict(

    k_vals=np.array([3, 4, 5]),
    beta=1.0,
    u=0.5,
    steps=500,
    buffer_update_rate=25,
    weighting_mode="agreement",
)

FEDSYNQ_BASELINE_CFG = dict(

    k_vals=np.array([3, 4, 5]),
    tau=1,
    steps=500,
    buffer_update_rate=25,
)

N_EVAL_ROLLOUTS = 30

MEMQ_BEST_CFG = dict(

    k_vals=np.array([3, 4, 5]),
    beta=1.0,
    u=0.7,
    steps=500,
    buffer_update_rate=25,
    weighting_mode="agreement",
)

MEPI_BEST_CFG = dict(

    j_vals=np.array([2, 5, 6]),
    tau=1.0,
    beta=1.0,
    u=0.7,
    steps=500,
    buffer_update_rate=25,

    weighting_mode="equal",
)

FEDSYNQ_BEST_CFG = dict(

    k_vals=np.array([2, 3, 5]),
    tau=1,
    steps=500,
    buffer_update_rate=25,
)

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"
OUTDIR.mkdir(parents=True, exist_ok=True)

seed = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

env, Q_opt, make_params, gamma = build_map_context("12x12", SWEEP_EPISODES,
                                                    max_episode_steps=400)
params = make_params(seed)
print("12x12 environment is set and q* is found")

common = dict(env=env, params=params, q_star=Q_opt, episodes=SWEEP_EPISODES,
              eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS)

data_ql = Q_learning(**common)
print("Q-learning done")

data_memq_baseline = MEMQ(**common, **MEMQ_BASELINE_CFG)
print("MEMQ (literature baseline) done")

data_memq_best = MEMQ(**common, **MEMQ_BEST_CFG)
print("MEMQ (sweep best) done")

data_mepi_best = MEPI(**common, **MEPI_BEST_CFG)
print("MEPI (sweep best) done")

data_fedsynq_baseline = FedSynQ_shared(
    **common,
    k_vals=FEDSYNQ_BASELINE_CFG["k_vals"], tau=FEDSYNQ_BASELINE_CFG["tau"],
)
print("FedSynQ (literature baseline) done")

data_fedsynq_best = FedSynQ_shared(
    **common,
    k_vals=FEDSYNQ_BEST_CFG["k_vals"], tau=FEDSYNQ_BEST_CFG["tau"],
)
print("FedSynQ (sweep best) done")

np.savez(
    OUTDIR / f"sim_12x12_{seed}.npz",
    QL_data=data_ql,
    MEMQ_baseline_data=data_memq_baseline,
    MEMQ_best_data=data_memq_best,
    MEPI_best_data=data_mepi_best,
    FedSynQ_baseline_data=data_fedsynq_baseline,
    FedSynQ_best_data=data_fedsynq_best,
)
