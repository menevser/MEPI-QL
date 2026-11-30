"""run_sim_12x12_add_fedsynq.py"""
import os
import sys
import numpy as np
from algorithms import FedSynQ_shared

from sweep_run_k_ensemble import build_map_context
from pathlib import Path

SWEEP_EPISODES = 8000
EVAL_EVERY = 25

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"

FEDSYNQ_BASELINE_CFG = dict(
    k_vals=np.array([3, 4, 5]),
    tau=1,
    steps=500,
    buffer_update_rate=25,
)
FEDSYNQ_BEST_CFG = dict(
    k_vals=np.array([2, 3, 5]),
    tau=1,
    steps=500,
    buffer_update_rate=25,
)

N_EVAL_ROLLOUTS = 30

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_12x12_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_12x12.py for seed {seed} "
        "first (this script only adds FedSynQ to an existing file, it "
        "doesn't create QL/MEMQ/MEPI's series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

env, Q_opt, make_params, gamma = build_map_context("12x12", SWEEP_EPISODES,
                                                    max_episode_steps=400)
params = make_params(seed)
print(f"[seed {seed}] 12x12 environment is set and q* is found")

common = dict(env=env, params=params, q_star=Q_opt, episodes=SWEEP_EPISODES,
              eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS)

data_fedsynq_baseline = FedSynQ_shared(
    **common,
    k_vals=FEDSYNQ_BASELINE_CFG["k_vals"], tau=FEDSYNQ_BASELINE_CFG["tau"],
    steps=FEDSYNQ_BASELINE_CFG["steps"],
    buffer_update_rate=FEDSYNQ_BASELINE_CFG["buffer_update_rate"],
)
print(f"[seed {seed}] FedSynQ (literature baseline) done")

data_fedsynq_best = FedSynQ_shared(
    **common,
    k_vals=FEDSYNQ_BEST_CFG["k_vals"], tau=FEDSYNQ_BEST_CFG["tau"],
    steps=FEDSYNQ_BEST_CFG["steps"],
    buffer_update_rate=FEDSYNQ_BEST_CFG["buffer_update_rate"],
)
print(f"[seed {seed}] FedSynQ (sweep best) done")

existing["FedSynQ_baseline_data"] = data_fedsynq_baseline
existing["FedSynQ_best_data"] = data_fedsynq_best
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged FedSynQ_baseline_data / FedSynQ_best_data into "
      f"{npz_path} (keys now: {sorted(existing.keys())})")
