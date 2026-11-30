"""QL vs MEMQ vs MEPI on Taxi-v4 (Dietterich 2000; is_rainy/fickle_passenger per gymnasium's own Section-7.1-aligned stochastic variants) -- picked after FrozenLake (all sizes) and the wireless-bandit environments failed to show a persistent MEPI > MEMQ separation."""
import os
import numpy as np
from algorithms import *
from environment_config import make_taxi_env, Params, compute_optimal_q_table
import models
from pathlib import Path

EPISODES = int(os.environ.get("TAXI_EPISODES", 15000))

PLAN_ALPHA = float(os.environ.get("PLAN_ALPHA", 0.05))
PLAN_DECAY = float(os.environ.get("PLAN_DECAY", 0.0))
PLAN = dict(plan_alpha=PLAN_ALPHA, plan_alpha_decay=PLAN_DECAY)

MEPI_JVALS = np.array([int(x) for x in os.environ.get("MEPI_JVALS", "2-3-4").split("-")])
MEPI_WEIGHTING = os.environ.get("MEPI_WEIGHTING", "equal")
RUN_TAG = os.environ.get("RUN_TAG", "const05")

env = make_taxi_env(is_rainy=True, fickle_passenger=bool(int(os.environ.get("TAXI_FICKLE", 0))))
params = Params(env=env)

params.gamma = 0.99

params.epsilon_decay = (params.epsilon_min / params.epsilon_0) ** (1.0 / (0.9 * EPISODES))

EVAL_EVERY = 25

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs" / RUN_TAG
OUTDIR.mkdir(parents=True, exist_ok=True)

seed = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

params.seed = seed

Q_opt = compute_optimal_q_table(env, gamma=params.gamma)

print("Taxi environment is set and q* is found")

data_ql = Q_learning(env=env,
                     params=params,
                     q_star=Q_opt,
                     episodes=EPISODES,
                     eval_every=EVAL_EVERY)

print("Q-learning done")

data_mepi = MEPI(env=env, params=params, q_star=Q_opt, episodes=EPISODES,
         buffer_update_rate=22, j_vals=MEPI_JVALS,
         beta=6.13610236463724, u=0.5952062960718549, steps=1513,
         weighting_mode=MEPI_WEIGHTING,
         eval_every=EVAL_EVERY, **PLAN)

print("MEPI done")

data_memq = MEMQ(env=env, params=params, q_star=Q_opt, episodes=EPISODES,
         buffer_update_rate=32, k_vals=np.array([2, 3, 4]),
         beta=3.1806366897098224, u=0.7787220735185043, steps=919,
         weighting_mode="agreement",
         eval_every=EVAL_EVERY, **PLAN)

print("MEMQ done")

data_fedsynq = FedSynQ_shared(
    env=env, params=params, q_star=Q_opt, episodes=EPISODES,
    k_vals=np.array([2, 4, 5]),
    tau=1, eval_every=EVAL_EVERY,
)

print("FedSynQ done")

np.savez(
    OUTDIR / f"sim_taxi_{seed}.npz",
    QL_data=data_ql,
    MEMQ_data=data_memq,
    MEPI_data=data_mepi,
    FedSynQ_data=data_fedsynq
)
