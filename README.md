# MEPI-post-icassp

Empirical comparison of **MEPI**, **MEMQ**, and **FedSynQ** on three tabular
environments: FrozenLake 8x8, FrozenLake 12x12, and Taxi-v4.

## Install
```bash
pip install numpy gymnasium tqdm matplotlib
```

## Layout
- `algorithms.py`, `models.py` — the three algorithms and shared utilities.
- `environment_config.py`, `deepsea_env.py` — env factories (FrozenLake, Taxi, DeepSea).
- `run_sim_carc.py`, `run_sim_12x12.py`, `run_sim_taxi.py` — fixed-K runs, one per map.
- `*_add_fedsynq.py`, `*_add_mepi_avg.py` — add FedSynQ / MEPI-avg curves to an existing run.
- `sweep_run_k_ensemble.py` — Q-error vs K sweep (all algos, many seeds).
- `plot_k_ensemble.py`, `plot_k_ensemble_qinf.py` — plot sweep outputs.
- `theory/` — figures for the theorem and assumptions.

## Running

**Fixed K, one map:**
```bash
python run_sim_carc.py      # FrozenLake 8x8
python run_sim_12x12.py     # FrozenLake 12x12
python run_sim_taxi.py      # Taxi-v4
```

**Q-error vs K (one seed, one algo):**
```bash
python sweep_run_k_ensemble.py --map 12x12 --algo mepi --seed 0 --k-grid 2,3,4,5,6,8
```
`--map` is one of `8x8`, `12x12`, `taxi`, `deepsea`;
`--algo` is one of `mepi`, `mepi_equal`, `memq`, `fedsynq` (or `all`).

**Plot the sweep:**
```bash
python plot_k_ensemble.py --map 12x12
```

## Slurm
The `.slurm` files wrap the same commands as job arrays for a cluster; the
`_smoke` variants are short runs for sanity checks. Submit with
`sbatch k_sweep_12x12.slurm`, etc.

