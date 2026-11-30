"""run_sim_12x12_add_mepi_avg.py"""
import os
import sys
import numpy as np
from algorithms import MEPI
from sweep_run_k_ensemble import build_map_context
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"

SWEEP_EPISODES = 8000
EVAL_EVERY = 25
N_EVAL_ROLLOUTS = 30

MEPI_AVG_CFG = dict(
    j_vals=np.array([2, 5, 6]),
    tau=1.0,
    beta=1.0,
    u=0.7,
    steps=500,
    buffer_update_rate=25,
    weighting_mode="equal",
)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_12x12_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_12x12.py for seed "
        f"{seed} first (this script only adds MEPI_avg to an existing "
        "file, it doesn't create the other series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

env, Q_opt, make_params, gamma = build_map_context("12x12", SWEEP_EPISODES)
params = make_params(seed)
print(f"[seed {seed}] 12x12 environment is set and q* is found")

data_mepi_avg = MEPI(
    env=env, params=params, q_star=Q_opt, episodes=SWEEP_EPISODES,
    eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS,
    **MEPI_AVG_CFG,
)
print(f"[seed {seed}] MEPI (equal weights) done")

existing["MEPI_avg_data"] = data_mepi_avg
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged MEPI_avg_data into {npz_path} "
      f"(keys now: {sorted(existing.keys())})")
