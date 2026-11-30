"""sweep_run_k_ensemble.py"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from algorithms import MEPI, MEMQ, FedSynQ, FedSynQ_distributed, FedSynQ_shared, MEMQ_iid
from environment_config import (
    make_frozenlake_env, make_taxi_env, make_deepsea_env, Params,
    compute_optimal_q_table, wrap_with_bfs_shaping,
)
from models import estimate_initial_model, select_best_cousins, select_best_mepi_cousins, reachable_state_mask
from record_version import RECORD_VERSION, record_is_current

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "k_sweep_outputs"

MAPS = ("8x8", "12x12", "20x20", "taxi", "deepsea")

EPISODES_BY_MAP = {"8x8": 3500, "12x12": 8000, "20x20": 15000, "taxi": 15000,

                   "deepsea": 5000}

CANDIDATE_MAX_BY_MAP = {"8x8": 16, "12x12": 25, "20x20": 40, "taxi": 32,

                        "deepsea": 20}

EVAL_EVERY = 25

FINAL_WINDOW = 300

_BEST_CFG_DEFAULTS = {
    "8x8": dict(
        mepi=dict(j_vals=[2, 4, 5], tau=0.5,
                  beta=2.0, u=0.5, steps=1000,
                  buffer_update_rate=25, weighting_mode="bellman"),
        memq=dict(k_vals=[2, 3, 4], beta=2.0,
                  u=0.5, steps=1000, buffer_update_rate=25,
                  weighting_mode="bellman"),
        fedsynq=dict(k_vals=[2, 3, 5], tau=11, steps=1000, buffer_update_rate=25),
    ),
    "12x12": dict(
        mepi=dict(j_vals=[2, 5, 6], tau=0.5,
                  beta=2.0, u=0.5, steps=1500,
                  buffer_update_rate=50, weighting_mode="bellman"),
        memq=dict(k_vals=[3, 4, 5], beta=2.0,
                  u=0.5, steps=1500, buffer_update_rate=50,
                  weighting_mode="bellman"),
        fedsynq=dict(k_vals=[2, 3, 5], tau=1, steps=1500, buffer_update_rate=50),
    ),
    "20x20": dict(
        mepi=dict(j_vals=[2, 3, 4], tau=0.5,
                  beta=2.0, u=0.5, steps=2000,
                  buffer_update_rate=100, weighting_mode="bellman"),
        memq=dict(k_vals=[2, 3, 4], beta=2.0,
                  u=0.5, steps=2000, buffer_update_rate=100,
                  weighting_mode="bellman"),
        fedsynq=dict(k_vals=[2, 3, 4], tau=11, steps=2000, buffer_update_rate=100),
    ),
    "taxi": dict(

        mepi=dict(j_vals=[2, 3, 4], tau=0.5,
                  beta=2.0, u=0.5, steps=1500,
                  buffer_update_rate=100, weighting_mode="bellman"),
        memq=dict(k_vals=[2, 3, 4], beta=2.0,
                  u=0.5, steps=1500, buffer_update_rate=100,
                  weighting_mode="bellman"),
        fedsynq=dict(k_vals=[2, 4, 5], tau=1, steps=1500, buffer_update_rate=100),
    ),

    "deepsea": dict(
        mepi=dict(j_vals=[2, 3, 4], tau=0.5,
                  beta=2.0, u=0.5, steps=1000,
                  buffer_update_rate=50, weighting_mode="bellman"),
        memq=dict(k_vals=[2, 3, 4], beta=2.0,
                  u=0.5, steps=1000, buffer_update_rate=50,
                  weighting_mode="bellman"),
        fedsynq=dict(k_vals=[2, 3, 4], tau=1, steps=1000, buffer_update_rate=50),
    ),
}

def _apply_sweep_winners(map_name, cfg):
    """Return a copy of `cfg` with the two step-1 sweep winners overlaid: - combo_sweep_<map>/winners.json's K=3 combo for each of memq, mepi, fedsynq is written into cfg[algo]["k_vals"] (or "j_vals" for mepi)."""
    cfg = {algo: dict(acfg) for algo, acfg in cfg.items()}

    cp = BASE / f"combo_sweep_{map_name}" / "winners.json"
    if cp.exists():
        try:
            with open(cp) as f:
                w = json.load(f)
        except Exception as e:
            print(f"[{map_name}] WARN: could not read {cp}: {e}; "
                  f"keeping pre-overlay cousin degrees")
            w = {}
        for algo in ("memq", "mepi", "fedsynq"):
            entry = w.get(algo, {}).get("3")
            if not entry:
                continue
            combo = entry.get("combo")
            if not combo:
                continue
            key = "j_vals" if algo == "mepi" else "k_vals"
            new_deg = sorted(int(x) for x in combo)
            old_deg = list(cfg[algo].get(key, []))
            cfg[algo][key] = new_deg
            if new_deg != old_deg:
                print(f"[{map_name}] overlay cousin degrees: "
                      f"{algo} {key} {old_deg} -> {new_deg}")

    bp = BASE / f"mepi_beta_tau_{map_name}" / "winners.json"
    if bp.exists():
        try:
            with open(bp) as f:
                b = json.load(f)
            best = b.get("best") or {}
            new_beta = best.get("beta")
            new_tau = best.get("tau")
            old_beta = cfg["mepi"].get("beta")
            old_tau = cfg["mepi"].get("tau")
            if new_beta is not None:
                cfg["mepi"]["beta"] = float(new_beta)
            if new_tau is not None:
                cfg["mepi"]["tau"] = float(new_tau)
            if new_beta is not None and float(new_beta) != old_beta:
                print(f"[{map_name}] overlay mepi beta: "
                      f"{old_beta} -> {cfg['mepi']['beta']}")
            if new_tau is not None and float(new_tau) != old_tau:
                print(f"[{map_name}] overlay mepi tau: "
                      f"{old_tau} -> {cfg['mepi']['tau']}")
        except Exception as e:
            print(f"[{map_name}] WARN: could not read {bp}: {e}; "
                  f"keeping pre-overlay MEPI beta/tau")

    return cfg

BEST_CFGS = {m: _apply_sweep_winners(m, _BEST_CFG_DEFAULTS[m]) for m in MAPS}

ALGOS = ("mepi", "mepi_equal", "memq", "fedsynq",
         "fedsynq_dist", "fedsynq_shared", "memq_iid")

COVERAGE_SEED = 12345

def rank_cousins(map_name, env, gamma, cfgs_for_map, Q_opt, candidate_min,
                  candidate_max, n_trials, coverage_seed=COVERAGE_SEED,
                  cousin_mode="sweep"):
    """Once per map: build an ordering of candidate cousin indices [candidate_min..candidate_max] whose prefixes drive which cousins sweep_run_k_ensemble.py uses at each K."""
    nS, nA = env.observation_space.n, env.action_space.n
    initial_model_steps = int(round(156.25 * nS * nA))
    print(f"[{map_name}] estimating model for coverage ranking "
          f"({initial_model_steps} steps, seed={coverage_seed})...")
    P, R, T_map = estimate_initial_model(env, total_steps=initial_model_steps,
                                          seed=coverage_seed)

    candidates = list(range(candidate_min, candidate_max + 1))

    memq_steps = cfgs_for_map["memq"]["steps"]
    _, memq_var = select_best_cousins(P, R, T_map, candidates, K=len(candidates),
                                       gamma=gamma, steps=memq_steps,
                                       n_trials=n_trials, seed=coverage_seed)
    if cousin_mode == "ascending":
        memq_ranked = sorted(candidates)
    else:
        memq_ranked = _apply_sweep_k3_winner(
            map_name=map_name, algo="memq", base_ordering=sorted(candidates))

    mepi_cfg = cfgs_for_map["mepi"]
    _, mepi_var = select_best_mepi_cousins(P, R, T_map, Q_opt, candidates,
                                            K=len(candidates), gamma=gamma,
                                            tau=mepi_cfg["tau"], steps=mepi_cfg["steps"],
                                            n_trials=n_trials, seed=coverage_seed)
    if cousin_mode == "ascending":
        mepi_ranked = sorted(candidates)
    else:
        mepi_ranked = _apply_sweep_k3_winner(
            map_name=map_name, algo="mepi", base_ordering=sorted(candidates))

    if cousin_mode == "ascending":
        fedsynq_ranked = sorted(candidates)
    else:
        fedsynq_ranked = _apply_sweep_k3_winner(
            map_name=map_name, algo="fedsynq", base_ordering=sorted(candidates))

    print(f"[{map_name}] cousin ordering (cousin_mode={cousin_mode!r}; "
          f"'ascending' = plain nested prefix starting at candidate_min, "
          f"'sweep' = K=3 winner from combo_sweep_<map>/winners.json first "
          f"if it exists else plain ascending):")
    print(f"  memq    [:8]: {memq_ranked[:8]}")
    print(f"  mepi    [:8]: {mepi_ranked[:8]}")
    print(f"  fedsynq [:8]: {fedsynq_ranked[:8]}")

    rankings = {"mepi": mepi_ranked, "mepi_equal": mepi_ranked,
                "memq": memq_ranked, "fedsynq": fedsynq_ranked}
    info = {
        "candidate_min": candidate_min, "candidate_max": candidate_max,
        "n_trials": n_trials, "coverage_seed": coverage_seed,
        "memq_ranked": memq_ranked, "memq_var_scores": memq_var,
        "mepi_ranked": mepi_ranked, "mepi_var_scores": mepi_var,
        "fedsynq_ranked": fedsynq_ranked,
    }
    return rankings, info

def _apply_sweep_k3_winner(map_name, algo, base_ordering):
    """If combo_sweep_<map>/winners.json has a K=3 winner for `algo`, return that winner sorted + all remaining `base_ordering` entries in order; else return `base_ordering` unchanged."""
    winners_path = BASE / f"combo_sweep_{map_name}" / "winners.json"
    if not winners_path.exists():
        return list(base_ordering)
    try:
        with open(winners_path) as f:
            w = json.load(f)
        k3_combo = w.get(algo, {}).get("3", {}).get("combo")
    except Exception as e:
        print(f"[{map_name}] WARN: could not read {winners_path}: {e}; "
              f"falling back to base ordering for {algo}")
        return list(base_ordering)
    if not k3_combo:
        return list(base_ordering)
    k3_combo = sorted(int(x) for x in k3_combo)
    tail = [c for c in base_ordering if c not in k3_combo]
    extended = k3_combo + tail
    print(f"[{map_name}] {algo}: K=3 winner {k3_combo} promoted to front "
          f"of ordering (K>=4 picks the tail by coverage ascending)")
    return extended

DEFAULT_MAX_EPISODE_STEPS = {"12x12": 400}

def build_map_context(map_name, episodes, max_episode_steps=None, taxi_fickle=False):
    """Returns (env, Q_opt, make_params, gamma)."""
    if max_episode_steps is None:
        max_episode_steps = DEFAULT_MAX_EPISODE_STEPS.get(map_name)
    if map_name == "8x8":
        env = make_frozenlake_env(map_name="8x8", max_episode_steps=max_episode_steps)
        gamma = 0.90
    elif map_name == "12x12":

        env = make_frozenlake_env(map_name="12x12", reward_schedule=(1, -0.01, 0),
                                    max_episode_steps=max_episode_steps)
        gamma = 0.99
    elif map_name == "20x20":

        env = make_frozenlake_env(map_name="20x20", reward_schedule=(1, -0.01, 0),
                                    frozen_prob=0.95)
        gamma = 0.99
        env = wrap_with_bfs_shaping(env, gamma=gamma, scale=1.0)
    elif map_name == "taxi":

        env = make_taxi_env(is_rainy=True, fickle_passenger=bool(taxi_fickle))
        gamma = 0.99
    elif map_name == "deepsea":

        env = make_deepsea_env(size=20, seed=0)
        gamma = 0.99
    else:
        raise ValueError(f"map_name must be one of {MAPS}, got {map_name!r}")

    print(f"[{map_name}] computing Q* via value iteration...")
    Q_opt = compute_optimal_q_table(env, gamma=gamma)
    print(f"[{map_name}] Q* ready ({env.observation_space.n} states, "
          f"{env.action_space.n} actions)")

    def make_params(seed):
        p = Params(env=env)
        p.gamma = gamma
        p.seed = seed
        if map_name == "taxi":

            p.epsilon_decay = (p.epsilon_min / p.epsilon_0) ** (1.0 / (0.9 * episodes))
        if map_name == "deepsea":

            p.epsilon_decay = (p.epsilon_min / p.epsilon_0) ** (1.0 / (0.9 * episodes))
        return p

    return env, Q_opt, make_params, gamma

def _atomic_write_json(path, obj):
    """Write via a same-directory temp file + os.replace so a reader never sees a partially-written file -- matters here because multiple SLURM array tasks can race to write coverage_ranking.json on first..."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise

def _error_info(Q, Q_opt, mask, visits, top=5):
    """Error of one Q-table on reachable non-terminal states: RMSE, mean signed error, and the (s, a) pairs with the largest |Q - Q*| together with the base learner's visit count there."""
    D = np.asarray(Q - Q_opt, dtype=float)
    Dm = D[mask]
    absD = np.abs(D)
    absD[~mask] = -1.0
    order = np.argsort(absD.ravel())[::-1][:top]
    pairs = []
    for flat in order:
        st, ac = np.unravel_index(flat, D.shape)
        pairs.append({"s": int(st), "a": int(ac), "err": float(D[st, ac]),
                      "q_star": float(Q_opt[st, ac]), "visits": int(visits[st, ac])})
    return {"rmse": float(np.sqrt(np.mean(Dm ** 2))), "linf": float(np.abs(Dm).max()),
            "mean_signed": float(Dm.mean()), "worst": pairs}

def diagnose_final(history, env, Q_opt):
    """Per-member diagnostics at the LAST episode (unlike the final_* metrics, which average the last FINAL_WINDOW episodes): error of the ensemble and of every member, where each one's largest errors sit, and how often the base learner visited those pairs."""
    d = history.get("final_diag")
    if d is None:
        return None
    mask = reachable_state_mask(env)
    visits = np.asarray(d["visits"])
    out = {"ensemble": _error_info(d["ens"], Q_opt, mask, visits),
           "members": {name: _error_info(Q, Q_opt, mask, visits, top=1)
                       for name, Q in d["members"].items()},
           "visits_reachable_min": int(visits[mask].min()),
           "visits_reachable_median": float(np.median(visits[mask])),
           "n_pairs_never_visited": int((visits[mask] == 0).sum())}
    return out

def summarize_final(history, algo, K, map_name, seed, window, cousin_vals):
    def tail_mean(key):
        arr = np.asarray(history.get(key, []), dtype=float)
        w = min(window, len(arr))
        return float(np.mean(arr[-w:])) if w > 0 else float("nan")

    regret = history.get("policy_regret", [])
    return {
        "record_version": RECORD_VERSION,
        "algo": algo,
        "k": int(K),
        "map": map_name,
        "seed": int(seed),
        "cousin_vals": [int(v) for v in cousin_vals],
        "final_exact_value_mean": tail_mean("exact_value"),
        "final_reward_mean": tail_mean("episode_reward"),
        "final_qdist_mean": tail_mean("q_distance"),
        "final_qdist_inf_mean": tail_mean("q_distance_inf"),

        "final_qdist_top5_mean": tail_mean("q_distance_top5"),
        "final_qdist_top10_mean": tail_mean("q_distance_top10"),
        "final_ape_mean": tail_mean("ape"),
        "final_regret_total": float(regret[-1]) if len(regret) else float("nan"),
    }

def run_one(algo, K, env, Q_opt, make_params, seed, episodes, initial_model_steps,
            map_name, cfgs_for_map, rankings):

    cfg_algo = {"mepi_equal": "mepi",
                 "fedsynq_dist": "fedsynq",
                 "fedsynq_shared": "fedsynq",
                 "memq_iid": "memq"}.get(algo, algo)
    cfg = cfgs_for_map[cfg_algo]
    params = make_params(seed)
    common = dict(env=env, params=params, q_star=Q_opt, episodes=episodes,
                  eval_every=EVAL_EVERY, initial_model_steps=initial_model_steps)

    cousin_vals = sorted(rankings[algo if algo in rankings else cfg_algo][:K])

    if algo in ("mepi", "mepi_equal"):
        kwargs = dict(cfg)
        kwargs["j_vals"] = np.array(cousin_vals)
        if algo == "mepi_equal":
            kwargs["weighting_mode"] = "equal"
        history = MEPI(**common, **kwargs)
    elif algo == "memq":
        kwargs = dict(cfg)
        kwargs["k_vals"] = np.array(cousin_vals)
        history = MEMQ(**common, **kwargs)
    elif algo == "fedsynq":

        history = FedSynQ_distributed(
            env=common["env"], params=common["params"],
            episodes=common["episodes"], eval_every=common["eval_every"],
            q_star=common["q_star"],
            k_vals=np.array(cousin_vals),
            tau=cfg.get("tau", 1),
        )
    elif algo == "fedsynq_shared":

        history = FedSynQ_shared(
            env=common["env"], params=common["params"],
            episodes=common["episodes"], eval_every=common["eval_every"],
            q_star=common["q_star"],
            k_vals=np.array(cousin_vals),
            tau=cfg.get("tau", 1),
        )
    elif algo == "fedsynq_legacy":

        kwargs = dict(cfg)
        kwargs["k_vals"] = np.array(cousin_vals)
        history = FedSynQ(**common, **kwargs)
    elif algo == "fedsynq_dist":

        history = FedSynQ_distributed(
            env=common["env"], params=common["params"],
            episodes=common["episodes"], eval_every=common["eval_every"],
            q_star=common["q_star"],
            k_vals=np.array(cousin_vals),
            tau=cfg.get("tau", 1),
        )
    elif algo == "memq_iid":

        k_fixed = int(cfg.get("iid_k", 2))
        iid_cousin_vals = [k_fixed] * K
        kwargs = dict(cfg)
        kwargs.pop("iid_k", None)

        kwargs["weighting_mode"] = "equal"
        kwargs["k_vals"] = np.array(iid_cousin_vals)
        history = MEMQ_iid(**common, **kwargs)

        cousin_vals = iid_cousin_vals
    else:
        raise ValueError(algo)

    record = summarize_final(history, algo, K, map_name, seed, FINAL_WINDOW, cousin_vals)

    record["config"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                        for k, v in cfg.items() if k not in ("j_vals", "k_vals")}
    if algo in ("mepi_equal", "memq_iid"):
        record["config"]["weighting_mode"] = "equal"
    record["episodes"] = int(episodes)
    record["diag"] = diagnose_final(history, env, Q_opt)
    return record

def parse_algo_list(s):
    if s == "all":
        return list(ALGOS)
    algos = [a.strip() for a in s.split(",")]
    bad = [a for a in algos if a not in ALGOS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown algo(s) {bad}, must be from {ALGOS}")
    return algos

def parse_int_list(s):
    return [int(x) for x in s.split(",")]

def _show_config_and_exit(args):
    """Audit --show-config: resolve BEST_CFGS[map] with overlays and CLI overrides applied, print cousin degrees per (algo, K) and all other hparams, say which winners.json files on disk were picked up, and return."""
    map_name = args.map
    episodes = args.episodes or EPISODES_BY_MAP[map_name]
    candidate_max = (args.candidate_max if args.candidate_max is not None
                     else CANDIDATE_MAX_BY_MAP[map_name])
    k_grid = args.k_grid
    algos_to_run = args.algo if args.algo != "all" else list(ALGOS)

    print(f"\n=== sweep_run_k_ensemble.py --show-config for map={map_name} ===")
    print(f"  episodes            = {episodes}")
    print(f"  k_grid              = {k_grid}")
    print(f"  algos               = {algos_to_run}")
    print(f"  candidate_min..max  = {args.candidate_min}..{candidate_max}")

    cp = BASE / f"combo_sweep_{map_name}" / "winners.json"
    bp = BASE / f"mepi_beta_tau_{map_name}" / "winners.json"
    print(f"\n  combo_sweep_{map_name}/winners.json      "
          f"{'FOUND' if cp.exists() else 'absent'}  "
          f"({cp if cp.exists() else '-- using _BEST_CFG_DEFAULTS'})")
    print(f"  mepi_beta_tau_{map_name}/winners.json   "
          f"{'FOUND' if bp.exists() else 'absent'}  "
          f"({bp if bp.exists() else '-- using _BEST_CFG_DEFAULTS beta/tau'})")

    cfgs_for_map = dict(BEST_CFGS[map_name])
    if args.fedsynq_tau is not None:
        cfgs_for_map["fedsynq"] = dict(cfgs_for_map["fedsynq"], tau=args.fedsynq_tau)
    if args.mepi_tau is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], tau=args.mepi_tau)
    if args.mepi_beta is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], beta=args.mepi_beta)
    if args.mepi_weighting_mode is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"],
                                     weighting_mode=args.mepi_weighting_mode)

    print(f"\n  resolved BEST_CFGS[{map_name!r}] (after overlay + CLI overrides):")
    for algo in ("memq", "mepi", "fedsynq"):
        c = cfgs_for_map.get(algo, {})
        key = "j_vals" if algo == "mepi" else "k_vals"
        deg_src = sorted(c.get(key, []))
        print(f"    {algo:8s} {key}={deg_src}  "
              f"weighting={c.get('weighting_mode', 'equal (built-in)')}  "
              f"beta={c.get('beta', '-')}  tau={c.get('tau', '-')}  "
              f"u={c.get('u', '-')}  steps={c.get('steps')}  "
              f"buf={c.get('buffer_update_rate')}")

    print(f"\n  cousin degrees per K in the sweep's k_grid "
          f"(cousin_mode={args.cousin_mode!r}):")
    if args.cousin_mode == "ascending":
        print(f"    plain ascending-index nested prefix starting at "
              f"candidate_min={args.candidate_min}:")
        pool = list(range(args.candidate_min, candidate_max + 1))
        for algo in algos_to_run:
            print(f"    {algo:12s}  ", end="")
            cells = []
            for K in k_grid:
                combo = sorted(pool[:K])
                cells.append(f"K={K}:{combo}")
            print("  ".join(cells))
    elif cp.exists():
        print(f"    K=1..3 are the sweep's own K={{1,2,3}} winners from "
              f"combo_sweep_{map_name}/winners.json; K>=4 is K=3 winner "
              f"+ ascending-index tail (see rank_cousins())")
        with open(cp) as f:
            w = json.load(f)
        for algo in algos_to_run:
            win_algo = w.get(algo.replace("mepi_equal", "mepi"), {})
            print(f"    {algo:12s}  ", end="")
            cells = []
            for K in k_grid:
                combo = win_algo.get(str(K), {}).get("combo")
                if combo:
                    cells.append(f"K={K}:{sorted(int(x) for x in combo)}")
                else:
                    cells.append(f"K={K}:<extension-tail from K=3 winner>")
            print("  ".join(cells))
    else:
        print(f"    (no winners.json -- K=2,3,4,... will each be the "
              f"ascending prefix of the candidate pool starting at "
              f"{args.candidate_min})")

    out_root = Path(args.outdir) if args.outdir else OUTDIR
    print(f"\n  final run output: {out_root / map_name}/<algo>_k<K>_seed<seed>"
          f"{'_' + args.out_tag if args.out_tag else ''}.json  (overwrites="
          f"{args.overwrite}, force-rerank={args.force_rerank})")
    print(f"=== end --show-config (no sweep run) ===\n")

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", required=True, choices=MAPS)
    parser.add_argument("--algo", type=parse_algo_list, default="all",
                         help="comma-separated subset of %s, or 'all' (default)" % (ALGOS,))
    parser.add_argument("--k-grid", type=parse_int_list, default="2,3,4",
                         help="comma-separated ensemble sizes K to sweep. Default "
                              "2,3,4 is the MATCHED range for a fair MEMQ-vs-MEPI "
                              "comparison (K=1 removed: it's a trivial baseline "
                              "that's just the learner plus one cousin at degree 2, "
                              "and dropping it also closes the long-standing "
                              "ambiguity between K=1 (one cousin) and k=1 (a "
                              "degenerate identity-map kernel degree) that the "
                              "'1' in both labels used to hide). For an MEPI-only "
                              "extended curve past the matched range, pass "
                              "--algo mepi,mepi_equal with a larger grid, e.g. "
                              "2,3,4,6,9,16")
    parser.add_argument("--candidate-min", type=int, default=2,
                         help="smallest candidate cousin index to rank (default 2 -- "
                              "index 1 is degenerate for MEMQ/FedSynQ's static model, "
                              "see module docstring)")
    parser.add_argument("--candidate-max", type=int, default=None,
                         help="largest candidate cousin index to rank "
                              "(default: CANDIDATE_MAX_BY_MAP[map] -- e.g. 16 for "
                              "8x8, tied to that map's real diameter/K-grid max, "
                              "not an arbitrary constant)")
    parser.add_argument("--coverage-trials", type=int, default=4,
                         help="planning trials per candidate when scoring the coverage "
                              "ranking's variance (select_best_cousins'/"
                              "select_best_mepi_cousins' own n_trials default is 4)")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, default=None,
                             help="single seed (default: $SLURM_ARRAY_TASK_ID or 0)")
    seed_group.add_argument("--seeds", type=int, default=None,
                             help="loop seeds range(--seed-start, --seed-start + N) "
                                  "in this one process")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=None,
                         help="override this map's default sweep-episode budget "
                              "(useful for a quick smoke test)")
    parser.add_argument("--initial-model-steps", type=int, default=None,
                         help="override the initial-model-estimation step count "
                              "(default: algorithms.py's own formula)")
    parser.add_argument("--overwrite", action="store_true",
                         help="recompute and overwrite per-(algo, K, seed) record files "
                              "that already exist. Does NOT touch coverage_ranking.json -- "
                              "use --force-rerank for that. This separation prevents the "
                              "'I reranked but the SLURM reverted it' trap where an "
                              "--overwrite rerun silently rebuilt the ranking from scratch "
                              "and wiped any rerank_mepi_k1.py edits.")
    parser.add_argument("--force-rerank", action="store_true",
                         help="Recompute coverage_ranking.json even if it exists on disk. "
                              "Independent of --overwrite. Use when the environment, cousin "
                              "candidate range, or coverage_trials setup has changed; do NOT "
                              "use after rerank_mepi_k1.py because this will wipe the manual "
                              "edit.")
    parser.add_argument("--fedsynq-tau", type=int, default=None,
                         help="Override BEST_CFGS[map]['fedsynq']['tau'] for this run only. "
                              "Output records get a _tau<N> filename suffix so they don't "
                              "overwrite the base run's τ. Useful for the τ probe on 12x12 "
                              "whose stored value τ=1 is a placeholder (see BEST_CFGS' own "
                              "comment). Only affects fedsynq; mepi/mepi_equal/memq ignore it.")
    parser.add_argument("--mepi-tau", type=float, default=None,
                         help="Override BEST_CFGS[map]['mepi']['tau'] for this run only. "
                              "Output records get a _mepitau<N> filename suffix so probe runs "
                              "coexist with the baseline. Only affects mepi/mepi_equal.")
    parser.add_argument("--mepi-beta", type=float, default=None,
                         help="Override BEST_CFGS[map]['mepi']['beta'] for this run only. "
                              "models.py:ensemble() previously ignored beta under agreement "
                              "mode (hardcoded AGREEMENT_BETA=1.0), silently blocking map-"
                              "specific sweep-tuned betas like Taxi's beta=6.14 from reaching "
                              "the ensemble weighting. That hardcoding was removed; the beta "
                              "arg now flows through, and this flag lets you test "
                              "map-specific betas without editing BEST_CFGS. Output records "
                              "get a _mepibeta<N> filename suffix. Only affects mepi/mepi_equal.")
    parser.add_argument("--mepi-weighting-mode", choices=["agreement", "consensus", "equal"],
                         default=None,
                         help="Override BEST_CFGS[map]['mepi']['weighting_mode']. 'consensus' "
                              "weights by agreement with the ensemble's own majority vote "
                              "(mepi-new's Taxi winner); 'agreement' anchors on the base "
                              "learner (good for sparse-reward maps where the learner is weak). "
                              "Output records get a _mepimode<mode> filename suffix. Only "
                              "affects mepi (mepi_equal ignores weighting_mode).")
    parser.add_argument("--cousin-mode", choices=["sweep", "ascending"], default="sweep",
                         help="How cousin degrees are chosen for each K. "
                              "'sweep' (default): K=1..3 use combo_sweep_<map>/"
                              "winners.json's own K=1,2,3 winners (which can be "
                              "non-nested, e.g. K=2 might be [2,4] and K=3 might "
                              "be [2,3,5] -- a different ensemble at each K rather "
                              "than one with one more cousin). 'ascending': ignore "
                              "winners.json; each K uses the ascending-index "
                              "prefix of the candidate pool, so K=1=[2], K=2=[2,3], "
                              "K=3=[2,3,4], K=4=[2,3,4,5], ... -- a nested, growing "
                              "ensemble. Use 'ascending' when the goal is to test "
                              "Theorem 1's sigma/sqrt(K) variance reduction (which "
                              "requires each K to add a cousin to the K-1 "
                              "ensemble, not switch to a different combo).")
    parser.add_argument("--outdir", type=str, default=None,
                         help="Override the output directory root (default: "
                              "'k_sweep_outputs' sibling of this script). Per-map "
                              "subdirectory is appended automatically. Useful when "
                              "running an experiment with --cousin-mode ascending "
                              "and wanting to keep both results separate from the "
                              "sweep-winners-based k_sweep_outputs/ -- pass e.g. "
                              "'k_sweep_outputs_nested' so files land in "
                              "k_sweep_outputs_nested/<map>/.")
    parser.add_argument("--out-tag", type=str, default=None,
                         help="Free-form tag appended to all output record filenames as a "
                              "suffix (e.g. 'matchmepinew' -> mepi_k3_seed0_matchmepinew.json). "
                              "Lets a rerun under different BEST_CFGS defaults coexist with "
                              "the previously-stored baseline records without --overwrite. "
                              "Independent of the per-override suffixes (_mepibeta<N> etc), "
                              "which get added on top when their CLI flags are also set.")
    parser.add_argument("--max-episode-steps", type=int, default=None,
                         help="Override FrozenLake's per-episode step cap (8x8/12x12 "
                              "only). Default: DEFAULT_MAX_EPISODE_STEPS[map] (400 for "
                              "12x12), else gymnasium's registered 100-step limit. Use "
                              "a separate --outdir: records from different caps are "
                              "not comparable.")
    parser.add_argument("--steps", type=int, default=None,
                         help="Override the per-episode cousin planning steps "
                              "(BEST_CFGS[map][algo]['steps']) for every algo in "
                              "this run. Use a separate --outdir.")
    parser.add_argument("--plan-sampling", "--mepi-plan-sampling", dest="mepi_plan_sampling", choices=["trajectory", "uniform"], default=None,
                         help="Cousin planning backups for every algorithm: 'uniform' "
                              "(the algorithms' default) samples (s,a) pairs uniformly, "
                              "'trajectory' follows one epsilon-greedy trajectory inside "
                              "the model (see models.M_based_single).")
    parser.add_argument("--plan-alpha", "--mepi-plan-alpha", dest="mepi_plan_alpha", type=str, default=None,
                         help="Cousin planning step size for every algorithm (the "
                              "algorithms' default is 0.05): a number, or 'decay' to use "
                              "the learner's own decaying learning rate.")
    parser.add_argument("--mepi-policy-source", choices=["ensemble", "learner"], default=None,
                         help="Which Q-table MEPI's cousin policy is read from: the "
                              "previous ensemble (default, the paper's pi^e_t) or the "
                              "base learner only. mepi/mepi_equal only.")
    parser.add_argument("--taxi-fickle", action="store_true",
                         help="Taxi only: turn fickle_passenger back on. Off by default "
                              "because the destination change is not in env.unwrapped.P, "
                              "so Q* would be computed for a different MDP than the one "
                              "being sampled (see build_map_context).")
    parser.add_argument("--mepi-cousin-model", choices=["elementwise", "jstep", "eq3"], default=None,
                         help="MEPI cousin construction (mepi/mepi_equal only). "
                              "'jstep' (MEPI's default, the paper's kernel) = models.make_jstep_policy_model: take a, follow "
                              "the ensemble policy for j-1 steps, j-step rewards, "
                              "discount gamma^j. 'elementwise' = models.make_dynamic_mepi_model "
                              "(the earlier code; not the paper's kernel). 'eq3' = the same composed kernel as jstep "
                              "with one-step reward and gamma. Use a separate --outdir.")
    parser.add_argument("--show-config", action="store_true",
                         help="Resolve BEST_CFGS[map] with all overlays and CLI "
                              "overrides applied, print cousin degrees per (algo, K) "
                              "and all other hparams the actual run would use, and "
                              "exit without running anything. Use this before kicking "
                              "off a long K-sweep to confirm which winners.json files "
                              "were picked up and what degrees each K will actually "
                              "use. Also prints which combo_sweep_<map>/ and "
                              "mepi_beta_tau_<map>/ winners.json files exist on disk.")
    args = parser.parse_args()

    if args.show_config:
        _show_config_and_exit(args)
        return

    if args.seeds is not None:
        seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))]

    map_name = args.map
    episodes = args.episodes or EPISODES_BY_MAP[map_name]
    candidate_max = args.candidate_max if args.candidate_max is not None else CANDIDATE_MAX_BY_MAP[map_name]
    cfgs_for_map = BEST_CFGS[map_name]
    if (args.fedsynq_tau is not None or args.mepi_tau is not None
            or args.mepi_beta is not None or args.mepi_weighting_mode is not None):

        cfgs_for_map = dict(cfgs_for_map)
    if args.fedsynq_tau is not None:
        cfgs_for_map["fedsynq"] = dict(cfgs_for_map["fedsynq"], tau=args.fedsynq_tau)
        print(f"[{map_name}] overriding fedsynq tau: "
              f"{BEST_CFGS[map_name]['fedsynq']['tau']} -> {args.fedsynq_tau}")
    if args.mepi_tau is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], tau=args.mepi_tau)
        print(f"[{map_name}] overriding mepi tau: "
              f"{BEST_CFGS[map_name]['mepi']['tau']} -> {args.mepi_tau}")
    if args.mepi_beta is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], beta=args.mepi_beta)
        print(f"[{map_name}] overriding mepi beta: "
              f"{BEST_CFGS[map_name]['mepi']['beta']} -> {args.mepi_beta}")
    if args.mepi_weighting_mode is not None:
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"],
                                     weighting_mode=args.mepi_weighting_mode)
        print(f"[{map_name}] overriding mepi weighting_mode: "
              f"{BEST_CFGS[map_name]['mepi']['weighting_mode']} -> {args.mepi_weighting_mode}")

    if args.mepi_cousin_model is not None:
        cfgs_for_map = dict(cfgs_for_map)
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], cousin_model=args.mepi_cousin_model)
        print(f"[{map_name}] MEPI cousin model -> {args.mepi_cousin_model}")
    if args.mepi_policy_source is not None:
        cfgs_for_map = dict(cfgs_for_map)
        cfgs_for_map["mepi"] = dict(cfgs_for_map["mepi"], policy_source=args.mepi_policy_source)
        print(f"[{map_name}] MEPI cousin policy source -> {args.mepi_policy_source}")
    if args.mepi_plan_sampling is not None:
        cfgs_for_map = {a: dict(c, plan_sampling=args.mepi_plan_sampling) for a, c in cfgs_for_map.items()}
        print(f"[{map_name}] planning sampling (all algos) -> {args.mepi_plan_sampling}")
    if args.mepi_plan_alpha is not None:
        pa = None if args.mepi_plan_alpha == "decay" else float(args.mepi_plan_alpha)
        cfgs_for_map = {a: dict(c, plan_alpha=pa) for a, c in cfgs_for_map.items()}
        print(f"[{map_name}] planning alpha (all algos) -> {args.mepi_plan_alpha}")
    if args.steps is not None:
        cfgs_for_map = {a: dict(c, steps=args.steps) for a, c in cfgs_for_map.items()}
        print(f"[{map_name}] overriding cousin planning steps -> {args.steps}")

    outdir_root = Path(args.outdir) if args.outdir else OUTDIR
    outdir = outdir_root / map_name
    outdir.mkdir(parents=True, exist_ok=True)

    env, Q_opt, make_params, gamma = build_map_context(
        map_name, episodes, max_episode_steps=args.max_episode_steps,
        taxi_fickle=args.taxi_fickle)

    ranking_path = outdir / f"coverage_ranking_{args.cousin_mode}.json"
    if ranking_path.exists() and not args.force_rerank:
        print(f"[{map_name}] reusing cached coverage ranking "
              f"(cousin_mode={args.cousin_mode}): {ranking_path}")
        with open(ranking_path) as f:
            cached = json.load(f)
        fedsynq_ranked = cached.get("fedsynq_ranked", cached["memq_ranked"])
        rankings = {"mepi": cached["mepi_ranked"], "mepi_equal": cached["mepi_ranked"],
                    "memq": cached["memq_ranked"], "fedsynq": fedsynq_ranked}
    else:
        rankings, info = rank_cousins(map_name, env, gamma, cfgs_for_map, Q_opt,
                                       args.candidate_min, candidate_max,
                                       args.coverage_trials,
                                       cousin_mode=args.cousin_mode)
        _atomic_write_json(ranking_path, info)
        print(f"[{map_name}] coverage ranking written to {ranking_path}")

    n_total = len(args.algo) * len(args.k_grid) * len(seeds)
    n_done = 0
    for seed in seeds:
        for algo in args.algo:
            for K in args.k_grid:

                tag_parts = []
                if algo == "fedsynq" and args.fedsynq_tau is not None:
                    tag_parts.append(f"tau{args.fedsynq_tau}")
                if algo in ("mepi", "mepi_equal") and args.mepi_tau is not None:

                    tag_parts.append(f"mepitau{args.mepi_tau}".replace(".", "p"))
                if algo in ("mepi", "mepi_equal") and args.mepi_beta is not None:
                    tag_parts.append(f"mepibeta{args.mepi_beta}".replace(".", "p"))
                if algo == "mepi" and args.mepi_weighting_mode is not None:
                    tag_parts.append(f"mepimode{args.mepi_weighting_mode}")
                if args.out_tag is not None:
                    tag_parts.append(args.out_tag)
                tag_tag = ("_" + "_".join(tag_parts)) if tag_parts else ""
                out_path = outdir / f"{algo}_k{K}_seed{seed}{tag_tag}.json"
                n_done += 1
                if out_path.exists() and not args.overwrite:
                    try:
                        with open(out_path) as f:
                            current = record_is_current(json.load(f))
                    except Exception:
                        current = False
                    if current:
                        print(f"[{n_done}/{n_total}] skip (exists): {out_path.name}")
                        continue
                    print(f"[{n_done}/{n_total}] {out_path.name} is from an older "
                          f"record version (not comparable) -- recomputing")
                print(f"[{n_done}/{n_total}] {map_name} {algo} K={K} seed={seed} "
                      f"({episodes} episodes){' [' + ','.join(tag_parts) + ']' if tag_parts else ''}...")
                record = run_one(algo, K, env, Q_opt, make_params, seed, episodes,
                                  args.initial_model_steps, map_name, cfgs_for_map,
                                  rankings)
                _atomic_write_json(out_path, record)
                print(f"    -> {record}")

    print(f"\nAll records written to {outdir}")

if __name__ == "__main__":
    main()
