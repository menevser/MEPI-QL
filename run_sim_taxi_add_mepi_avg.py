"""run_sim_taxi_add_mepi_avg.py"""
import os
import sys
import numpy as np
from algorithms import MEPI
from environment_config import make_taxi_env, Params, compute_optimal_q_table
from pathlib import Path

EPISODES = int(os.environ.get("TAXI_EPISODES", 15000))
EVAL_EVERY = 25
PLAN_ALPHA = float(os.environ.get("PLAN_ALPHA", 0.05))
PLAN_DECAY = float(os.environ.get("PLAN_DECAY", 0.0))
PLAN = dict(plan_alpha=PLAN_ALPHA, plan_alpha_decay=PLAN_DECAY)
MEPI_JVALS = np.array([int(x) for x in os.environ.get("MEPI_JVALS", "2-3-4").split("-")])
RUN_TAG = os.environ.get("RUN_TAG", "const05")

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs" / RUN_TAG

MEPI_AVG_CFG = dict(
    j_vals=MEPI_JVALS,
    buffer_update_rate=22,
    beta=6.13610236463724,
    u=0.5952062960718549,
    steps=1513,
    weighting_mode="equal",
)

env = make_taxi_env(
    is_rainy=True,
    fickle_passenger=bool(int(os.environ.get("TAXI_FICKLE", 0))),
)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_taxi_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_taxi.py for seed "
        f"{seed} first (this script only adds MEPI_avg to an existing "
        "file, it doesn't create the other series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

params = Params(env=env)

params.gamma = 0.99
params.epsilon_decay = (params.epsilon_min / params.epsilon_0) ** (1.0 / (0.9 * EPISODES))

params.seed = seed

Q_opt = compute_optimal_q_table(env, gamma=params.gamma)
print(f"[seed {seed}] Taxi environment is set and q* is found")

data_mepi_avg = MEPI(
    env=env, params=params, q_star=Q_opt, episodes=EPISODES,
    eval_every=EVAL_EVERY,
    **MEPI_AVG_CFG,
    **PLAN,
)
print(f"[seed {seed}] MEPI (equal weights) done")

existing["MEPI_avg_data"] = data_mepi_avg
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged MEPI_avg_data into {npz_path} "
      f"(keys now: {sorted(existing.keys())})")
