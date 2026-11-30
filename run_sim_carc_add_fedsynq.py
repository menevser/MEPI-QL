"""run_sim_carc_add_fedsynq.py"""
import os
import sys
import numpy as np
from algorithms import FedSynQ_shared
from environment_config import make_frozenlake_env, Params, compute_optimal_q_table

SWEEP_EPISODES = 3500
EVAL_EVERY = 25
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"

FEDSYNQ_BEST_CFG = dict(
    k_vals=np.array([2, 3]),
    tau=11,
    steps=674,
    buffer_update_rate=27,
)

EPISODES = SWEEP_EPISODES
N_EVAL_ROLLOUTS = 30

env = make_frozenlake_env()

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_8x8_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_carc.py for seed {seed} "
        "first (this script only adds FedSynQ to an existing file, it "
        "doesn't create QL/MEMQ/MEPI's series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

params = Params(env=env)
params.seed = seed
Q_opt = compute_optimal_q_table(env, gamma=params.gamma)
print(f"[seed {seed}] environment is set and q* is found")

data_fedsynq_best = FedSynQ_shared(
    env=env, params=params, q_star=Q_opt, episodes=EPISODES,
    eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS,
    k_vals=FEDSYNQ_BEST_CFG["k_vals"], tau=FEDSYNQ_BEST_CFG["tau"],
    steps=FEDSYNQ_BEST_CFG["steps"],
    buffer_update_rate=FEDSYNQ_BEST_CFG["buffer_update_rate"],
)
print(f"[seed {seed}] FedSynQ (sweep best) done")

existing["FedSynQ_best_data"] = data_fedsynq_best
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged FedSynQ_best_data into {npz_path} "
      f"(keys now: {sorted(existing.keys())})")
