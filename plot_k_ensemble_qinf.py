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

METRIC_SPECS = {
    "inf":   ("final_qdist_inf_mean",   r"$\|Q_T^e - Q^\star\|_\infty$"),
    "l2":    ("final_qdist_mean",       r"$\|Q_T^e - Q^\star\|_2$"),
    "top5":  ("final_qdist_top5_mean",  r"$\|Q_T^e - Q^\star\|_\infty\ (\mathrm{Top\ 5})$"),
    "top10": ("final_qdist_top10_mean", r"$\|Q_T^e - Q^\star\|_\infty\ (\mathrm{Top\ 10})$"),
}
ALGO_LABEL = {
    "memq":       "MEMQ",
    "fedsynq":    "FedSynQ",
    "mepi_equal": "MEPI",
}

ALGO_STYLE_IDX = {"mepi_equal": 6, "memq": 0, "fedsynq": 2}

REQUIRED_ALGOS = ("memq", "fedsynq", "mepi_equal")

def load_results(map_name, algos, outdir_root=None):
    d = (Path(outdir_root) if outdir_root else OUTDIR) / map_name
    if not d.exists():
        raise FileNotFoundError(
            f"No results in {d}. Run sweep_run_k_ensemble.py --map {map_name} "
            f"--algo all first.")
    recs = {a: {} for a in algos}
    for f in sorted(d.glob("*.json")):
        if f.name.startswith("coverage_ranking"):

            continue
        r = json.load(open(f))
        algo = r["algo"]
        if algo not in recs:
            continue
        recs[algo].setdefault(r["k"], []).append(r)
    return recs

def mean_std(recs_by_k, metric):
    """k values (sorted), mean, std arrays -- see module docstring for why this is std, not plot_k_ensemble.mean_sem's SEM."""
    ks = sorted(recs_by_k.keys())
    means, stds, ns = [], [], []
    for k in ks:
        vals = np.array([r[metric] for r in recs_by_k[k]], dtype=float)
        means.append(vals.mean())
        stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        ns.append(len(vals))
    return np.array(ks), np.array(means), np.array(stds), ns

def _plot_series(ax, ks, means, stds, ns, label, style_idx,
                  linestyle_override=None, marker_override=None, show_ci=True):
    st = get_style(style_idx)
    linestyle = linestyle_override or st["linestyle"]
    marker = marker_override or st["marker"]

    ax.plot(ks, means, linewidth=2.2, label=label, color=st["color"],
             linestyle=linestyle, marker=marker, markersize=7,
             markerfacecolor="none", markeredgewidth=1.2)

    if show_ci and ns:

        stds_arr = np.asarray(stds, dtype=float)
        lower = np.maximum(means - stds_arr, 1e-10)
        upper = means + stds_arr
        ax.fill_between(ks, lower, upper, color=st["color"], alpha=0.10, linewidth=0)

def main(map_name, with_adaptive_mepi, bias_floor, metric, kmax, no_ci,
         outdir_root=None, plot_subdir=None):

    del with_adaptive_mepi
    metric_key, ylabel = METRIC_SPECS[metric]
    algos = list(REQUIRED_ALGOS)
    recs = load_results(map_name, algos, outdir_root=outdir_root)
    for algo in REQUIRED_ALGOS:
        if not recs.get(algo):
            data_root = (Path(outdir_root) if outdir_root else OUTDIR) / map_name
            raise FileNotFoundError(
                f"No '{algo}' results for map={map_name} in {data_root} -- "
                f"run: python sweep_run_k_ensemble.py --map {map_name} --algo all")

    outdir = PLOTDIR / (plot_subdir or map_name)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=IEEE_SQUARE)
    show_ci = not no_ci
    for algo in algos:
        ks, means, stds, ns = mean_std(recs[algo], metric_key)
        if kmax is not None:
            mask = ks <= kmax
            ks, means, stds = ks[mask], means[mask], stds[mask]
            ns = [n for k, n in zip(mask, ns) if k]
        if len(ks) == 0:
            print(f"[warn] no {algo} data points for map={map_name}, skipping its curve")
            continue
        _plot_series(ax, ks, means, stds, ns, ALGO_LABEL[algo], ALGO_STYLE_IDX[algo],
                     show_ci=show_ci)

    if bias_floor is not None:
        ax.axhline(bias_floor, color="0.35", linestyle=":", linewidth=1.5,
                    label=rf"est. bias floor $\lambda$ ({bias_floor:.3g})")

    ax.set_xlabel("Ensemble size $K$")
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    _apply_logy_decade_ticks(ax)
    _style_grid(ax, logy=True, logx=False)
    all_ks = sorted({k for a in algos for k in recs.get(a, {})
                       if kmax is None or k <= kmax})
    ax.set_xticks(all_ks)
    ax.set_xticklabels([str(k) for k in all_ks])
    ax.minorticks_off()

    lgd = ax.legend(loc="upper right", frameon=True)
    _style_legend(lgd)
    fig.tight_layout(pad=0.4)

    kmax_tag = f"_kmax{kmax}" if kmax is not None else ""
    _save_figure(outdir / f"{metric_key}_vs_k{kmax_tag}")
    plt.close(fig)
    print(f"\nPlot written to {outdir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, choices=["8x8", "12x12", "taxi", "deepsea"])
    parser.add_argument("--with-adaptive-mepi", action="store_true",
                         help="Overlay the already-validated adaptive "
                              "(agreement-weighted) MEPI run as a dashed line.")
    parser.add_argument("--bias-floor", type=float, default=None,
                         help="Draw a dashed horizontal line at this "
                              "empirical bias-floor (lambda) estimate. Not "
                              "computed automatically -- see module docstring.")
    parser.add_argument("--metric", choices=["inf", "l2", "top5", "top10"], default="inf",
                         help="'inf' (default) = sup-norm, what Theorem 1 "
                              "bounds but noisier -- and on short budgets / "
                              "sparse-coverage maps it is often pinned by "
                              "one uncovered (s,a) pair where Q stays at 0, "
                              "which masks any K-scaling. 'l2' = RMSE-"
                              "normalized, averaged over every (s,a) pair -- "
                              "lower variance, useful to check whether an "
                              "'inf' K-trend is real or sup-norm noise. "
                              "'top5' / 'top10' = mean of the top-k entries "
                              "of |Q-Q*|, a trimmed L_inf that still measures "
                              "the near-worst-case tail but averages over k "
                              "outliers instead of being dominated by one -- "
                              "responsive to the sigma/sqrt(K) variance "
                              "reduction where single-max L_inf is pinned. "
                              "Replots from the same JSON records either way, "
                              "no rerun needed.")
    parser.add_argument("--kmax", type=int, default=None,
                         help="Cap the plotted K at this value. Bozkus & Mitra's "
                              "own tuned range for |S|<=1000 is K in {2,3} "
                              "(Table II), i.e. --kmax 3 produces the 'in-range' "
                              "figure where MEMQ/FedSynQ are inside their "
                              "documented regime. Omit to plot every K present "
                              "in the JSON records (the 'extended' figure that "
                              "shows MEPI's continued scaling and MEMQ's plateau).")
    parser.add_argument("--no-ci", action="store_true",
                         help="Drop the 95%% CI band (mean +/- 1.96*std/sqrt(n)) "
                              "and go back to lines-only. The band is on by "
                              "default so 'flat within noise' is visually "
                              "distinguishable from 'genuinely decreasing' -- "
                              "see module docstring.")
    parser.add_argument("--outdir", type=str, default=None,
                         help="Override the input directory root (default: "
                              "'k_sweep_outputs'). Per-map subdir is appended. "
                              "Use with sweep_run_k_ensemble.py's own "
                              "--outdir to keep nested-cousin-mode results "
                              "separate from sweep-winners-based ones.")
    parser.add_argument("--plot-subdir", type=str, default=None,
                         help="Override the per-map output-plot subdirectory "
                              "name (default: the map name). Pass e.g. "
                              "'8x8_nested' to keep nested-cousin plots "
                              "separate.")
    args = parser.parse_args()
    main(args.map, args.with_adaptive_mepi, args.bias_floor, args.metric,
         args.kmax, True, outdir_root=args.outdir,
         plot_subdir=args.plot_subdir)
