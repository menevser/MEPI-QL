import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from results import (
    get_style, _style_grid, _style_legend, _save_figure,
    _apply_logy_decade_ticks, IEEE_SQUARE,
)

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "k_sweep_outputs"
PLOTDIR = BASE / "plots_k_sweep"

METRICS = [

    ("final_qdist_mean",       r"$||Q^e_T - Q^\star||_{2}$"),
    ("final_ape_mean",         "Average Policy Error"),

]

ALGO_LABEL = {
    "mepi_equal": "MEPI",
    "memq":       "MEMQ",
    "fedsynq":    "FedSynQ",
}

ALGO_STYLE_IDX = {"mepi_equal": 6, "memq": 0, "fedsynq": 2}

ALGO_ORDER = ("memq", "fedsynq", "mepi_equal")

def load_results(map_name, outdir_root=None):
    d = (Path(outdir_root) if outdir_root else OUTDIR) / map_name
    if not d.exists():
        raise FileNotFoundError(
            f"No results in {d}. Run sweep_run_k_ensemble.py --map {map_name} first.")
    recs = {"mepi_equal": {}, "memq": {}, "fedsynq": {}}
    for f in sorted(d.glob("*.json")):
        if f.name.startswith("coverage_ranking"):

            continue
        r = json.load(open(f))
        algo, k = r["algo"], r["k"]

        if algo not in recs:
            continue
        recs[algo].setdefault(k, []).append(r)
    for algo in recs:
        if not recs[algo]:
            print(f"[warn] no {algo} results found in {d}")
    return recs

def mean_sem(recs_by_k, metric):
    """k values (sorted), mean, raw-std arrays for one algo/metric."""
    ks = sorted(recs_by_k.keys())
    means, stds, ns = [], [], []
    for k in ks:
        vals = np.array([r[metric] for r in recs_by_k[k]], dtype=float)
        means.append(vals.mean())
        stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        ns.append(len(vals))
    return np.array(ks), np.array(means), np.array(stds), ns

def _plot_series(ax, ks, means, stds, label, style_idx,
                  linestyle_override=None, marker_override=None):
    st = get_style(style_idx)

    ax.plot(ks, means, linewidth=2.2, label=label, color=st["color"],
             linestyle=linestyle_override or st["linestyle"],
             marker=marker_override or st["marker"], markersize=7,
             markerfacecolor="none", markeredgewidth=1.2)

    lower = np.maximum(means - stds, 1e-10)
    upper = means + stds

    ax.fill_between(ks, lower, upper, color=st["color"], alpha=0.10, linewidth=0)

def _finish_axes(ax, ylabel, ks_all):
    ax.set_xlabel("Ensemble size $K$")
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    _apply_logy_decade_ticks(ax)
    _style_grid(ax, logy=True)

    ax.set_xticks(ks_all)
    ax.set_xticklabels([str(k) for k in ks_all])
    ax.minorticks_off()
    lgd = ax.legend(loc="upper right", frameon=True)
    _style_legend(lgd)

def main(map_name, outdir_root=None, plot_subdir=None):
    recs = load_results(map_name, outdir_root=outdir_root)
    outdir = PLOTDIR / (plot_subdir or map_name)
    outdir.mkdir(parents=True, exist_ok=True)

    for metric, ylabel in METRICS:
        per_algo = {}
        for algo in ALGO_ORDER:
            if not recs.get(algo):
                continue
            ks, means, sems, ns = mean_sem(recs[algo], metric)
            if len(ks) == 0:
                continue
            per_algo[algo] = (ks, means, sems, ns)

        if per_algo:
            fig, ax = plt.subplots(figsize=IEEE_SQUARE)
            ks_all = sorted({int(k) for ks, *_ in per_algo.values() for k in ks})
            for algo in ALGO_ORDER:
                if algo not in per_algo:
                    continue
                ks, means, sems, ns = per_algo[algo]
                _plot_series(ax, ks, means, sems, ALGO_LABEL[algo], ALGO_STYLE_IDX[algo])
            _finish_axes(ax, ylabel, ks_all)
            fig.tight_layout(pad=0.4)
            _save_figure(outdir / f"{metric}_combined")
            plt.close(fig)

    print(f"\nAll plots written to {outdir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, choices=["8x8", "12x12", "taxi", "deepsea"])
    parser.add_argument("--outdir", type=str, default=None,
                         help="Override the input directory root (default: "
                              "'k_sweep_outputs'). Per-map subdir is appended. "
                              "Use when sweep_run_k_ensemble.py was run with "
                              "--outdir <same path>, e.g. --outdir "
                              "k_sweep_outputs_nested to plot the ascending-"
                              "cousin-mode results produced separately from "
                              "the sweep-winners-based ones.")
    parser.add_argument("--plot-subdir", type=str, default=None,
                         help="Override the per-map output-plot subdirectory "
                              "name (default: the map name itself, so plots "
                              "land in plots_k_sweep/<map>/). Pass e.g. "
                              "'8x8_nested' to keep nested-cousin plots "
                              "separate from the sweep-winners-based ones.")
    args = parser.parse_args()
    main(args.map, outdir_root=args.outdir, plot_subdir=args.plot_subdir)
