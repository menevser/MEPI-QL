"""sweep_common.py (this script's old dependency for MEMQ_BASELINE_CFG, SWEEP_EPISODES, EVAL_EVERY) is missing from the repo -- SWEEP_EPISODES/ EVAL_EVERY are now inlined below (same values: 3500/25, matching sweep_run_k_ensemble.py's EPISODES_BY_MAP["8x8"]/EVAL_EVERY, which cite the same source)."""
import os
import numpy as np
from algorithms import Q_learning, MEMQ, MEPI, FedSynQ, FedSynQ_shared
from environment_config import make_frozenlake_env, Params, compute_optimal_q_table
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"
OUTDIR.mkdir(parents=True, exist_ok=True)

env = make_frozenlake_env()

seed = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

SWEEP_EPISODES = 3500
EVAL_EVERY = 25
EPISODES = SWEEP_EPISODES

N_EVAL_ROLLOUTS = 30

MEMQ_BEST_CFG = dict(

    k_vals=np.array([2, 3, 4]),
    beta=1.0,
    u=0.7,
    steps=500,
    buffer_update_rate=25,
    weighting_mode="agreement",
)

MEPI_BEST_CFG = dict(

    j_vals=np.array([2, 4, 5]),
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

params = Params(env=env)
params.seed = seed
Q_opt = compute_optimal_q_table(env, gamma=params.gamma)
print("environment is set and q* is found")

common = dict(env=env, params=params, q_star=Q_opt, episodes=EPISODES,
              eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS)

data_memq_best = MEMQ(**common, **MEMQ_BEST_CFG)
print("MEMQ (sweep best) done")

data_mepi_best = MEPI(**common, **MEPI_BEST_CFG)
print("MEPI (sweep best) done")

data_fedsynq_best = FedSynQ_shared(
    **common,
    k_vals=FEDSYNQ_BEST_CFG["k_vals"], tau=FEDSYNQ_BEST_CFG["tau"],
)
print("FedSynQ (sweep best) done")

np.savez(
    OUTDIR / f"sim_8x8_{seed}.npz",

    MEMQ_best_data=data_memq_best,
    MEPI_best_data=data_mepi_best,
    FedSynQ_best_data=data_fedsynq_best,
)
