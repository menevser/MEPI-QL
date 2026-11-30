"""run_sim_taxi_add_fedsynq.py"""
import os
import sys
import numpy as np
from algorithms import FedSynQ_shared
from environment_config import make_taxi_env, Params, compute_optimal_q_table
from pathlib import Path

EPISODES = int(os.environ.get("TAXI_EPISODES", 15000))
PLAN_ALPHA = float(os.environ.get("PLAN_ALPHA", 0.05))
PLAN_DECAY = float(os.environ.get("PLAN_DECAY", 0.0))
RUN_TAG = os.environ.get("RUN_TAG", "const05")
TAXI_FICKLE = bool(int(os.environ.get("TAXI_FICKLE", 0)))

FEDSYNQ_KVALS = np.array([2, 4, 5])
FEDSYNQ_TAU = 1

FEDSYNQ_STEPS = 500
FEDSYNQ_BUFFER_UPDATE_RATE = 25
EVAL_EVERY = 25

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs" / RUN_TAG

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_taxi_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_taxi.py for seed {seed} "
        f"(RUN_TAG={RUN_TAG}) first (this script only adds FedSynQ to an "
        "existing file, it doesn't create QL/MEMQ/MEPI's series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

env = make_taxi_env(is_rainy=True, fickle_passenger=TAXI_FICKLE)
params = Params(env=env)
params.gamma = 0.99
params.epsilon_decay = (params.epsilon_min / params.epsilon_0) ** (1.0 / (0.9 * EPISODES))
params.seed = seed
Q_opt = compute_optimal_q_table(env, gamma=params.gamma)
print(f"[seed {seed}] taxi environment is set and q* is found "
      f"(RUN_TAG={RUN_TAG}, EPISODES={EPISODES}, fickle={TAXI_FICKLE})")

data_fedsynq = FedSynQ_shared(
    env=env, params=params, q_star=Q_opt, episodes=EPISODES,
    k_vals=FEDSYNQ_KVALS, tau=FEDSYNQ_TAU,
    steps=FEDSYNQ_STEPS, buffer_update_rate=FEDSYNQ_BUFFER_UPDATE_RATE,
    plan_alpha=PLAN_ALPHA, plan_alpha_decay=PLAN_DECAY,
    eval_every=EVAL_EVERY,
)
print(f"[seed {seed}] FedSynQ done")

existing["FedSynQ_data"] = data_fedsynq
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged FedSynQ_data into {npz_path} "
      f"(keys now: {sorted(existing.keys())})")
