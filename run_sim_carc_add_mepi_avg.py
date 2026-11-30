"""run_sim_carc_add_mepi_avg.py"""
import os
import sys
import numpy as np
from algorithms import MEPI
from environment_config import make_frozenlake_env, Params, compute_optimal_q_table
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "sim_outputs"

SWEEP_EPISODES = 3500
EVAL_EVERY = 25
EPISODES = SWEEP_EPISODES
N_EVAL_ROLLOUTS = 30

MEPI_AVG_CFG = dict(
    j_vals=np.array([2, 4, 5]),
    tau=1.0,
    beta=1.0,
    u=0.7,
    steps=500,
    buffer_update_rate=25,
    weighting_mode="equal",
)

env = make_frozenlake_env()

seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
np.random.seed(seed)

npz_path = OUTDIR / f"sim_8x8_{seed}.npz"
if not npz_path.exists():
    raise FileNotFoundError(
        f"{npz_path} doesn't exist yet -- run run_sim_carc.py for seed {seed} "
        "first (this script only adds MEPI_avg to an existing file, it "
        "doesn't create the MEMQ/MEPI/FedSynQ series from scratch)."
    )

existing = dict(np.load(npz_path, allow_pickle=True))

params = Params(env=env)
params.seed = seed
Q_opt = compute_optimal_q_table(env, gamma=params.gamma)
print(f"[seed {seed}] environment is set and q* is found")

data_mepi_avg = MEPI(
    env=env, params=params, q_star=Q_opt, episodes=EPISODES,
    eval_every=EVAL_EVERY, n_eval_rollouts=N_EVAL_ROLLOUTS,
    **MEPI_AVG_CFG,
)
print(f"[seed {seed}] MEPI (equal weights) done")

existing["MEPI_avg_data"] = data_mepi_avg
np.savez(npz_path, **existing)
print(f"[seed {seed}] merged MEPI_avg_data into {npz_path} "
      f"(keys now: {sorted(existing.keys())})")
