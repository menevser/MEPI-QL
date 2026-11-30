import numpy as np
import glob
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.ticker as ticker

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.linewidth": 0.9,
    "lines.linewidth": 2.2,
    "legend.fontsize": 12,
    "legend.title_fontsize": 12,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "0.3",
    "legend.fancybox": False,
    "legend.markerscale": 1.0,
    "legend.handlelength": 2.2,
    "legend.handletextpad": 0.5,
    "legend.borderpad": 0.4,
    "legend.labelspacing": 0.35,
    "legend.borderaxespad": 0.5,
    "savefig.dpi": 400,
    "figure.figsize": (5.0, 4.0),
})

IEEE_SQUARE = (5.0, 4.0)

JOURNAL_STYLE = [
    {"color": "#3F72AF", "linestyle": "--",  "marker": "o"},
    {"color": "#A05195", "linestyle": "-", "marker": "s"},
    {"color": "#2D6A4F", "linestyle": "-.", "marker": "^"},
    {"color": "#CA9161", "linestyle": "--", "marker": "P"},
    {"color": "#D55E00", "linestyle": ":",  "marker": "v"},
    {"color": "#CC78BC", "linestyle": "-",  "marker": "D"},
    {"color": "#8E2A3B", "linestyle": "-", "marker": "D"},
    {"color": "#56B4E9", "linestyle": ":",  "marker": "*"},
]

def get_style(i):
    return JOURNAL_STYLE[i % len(JOURNAL_STYLE)]

def _style_grid(ax, logy, logx=False):

    ax.minorticks_on()
    ax.grid(True, which="major", color="0.65", linestyle="--", linewidth=0.5, alpha=0.2)

    ax.tick_params(which="minor", left=logy, bottom=logx)

def _style_legend(lgd):
    lgd.get_frame().set_linewidth(0.8)

class _CleanLogFormatter(ticker.Formatter):
    """Plain-decimal labels on a log axis across the normal plotting range."""

    _PLAIN_MIN = 1e-3
    _PLAIN_MAX = 1e4

    def __call__(self, x, pos=None):
        if x is None or x <= 0 or not np.isfinite(x):
            return ""
        if self._PLAIN_MIN <= x <= self._PLAIN_MAX:

            if x >= 1 and float(x).is_integer():
                return f"{int(round(x))}"
            return f"{x:g}"
        exp = np.log10(x)
        if abs(exp - round(exp)) < 1e-9:
            return rf"$10^{{{int(round(exp))}}}$"
        return f"{x:g}"

def _apply_logy_decade_ticks(ax):

    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.yaxis.set_minor_locator(
        ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100)
    )
    ax.yaxis.set_major_formatter(_CleanLogFormatter())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())

def _apply_logx_decade_ticks(ax):
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.xaxis.set_minor_locator(
        ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100)
    )
    ax.xaxis.set_major_formatter(_CleanLogFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

def _save_figure(outpath):
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.savefig(outpath.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote:", str(outpath.with_suffix(".png")), "and", str(outpath.with_suffix(".pdf")))

def _as_1d(x):
    if x is None:
        return None
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.array([float(arr)])
    if arr.ndim == 1:
        return arr

    if arr.ndim == 2:
        return arr.mean(axis=1)
    if arr.ndim == 3:
        return arr.mean(axis=(0, 2))
    raise ValueError(f"Unsupported metric shape: {arr.shape}")

def _smooth(y, win):
    y = np.asarray(y, dtype=float)
    if win is None or win <= 1 or y.size < 3:
        return y
    w = int(max(1, round(win)))
    if w % 2 == 0:
        w += 1
    pad = w // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kern = np.ones(w, dtype=float) / w
    return np.convolve(ypad, kern, mode="valid")

def _align_len(arrs, start_ep=0, episode_limit=None):
    lens = [len(a) for a in arrs if a is not None and len(a) > 0]
    if not lens:
        return 0
    L = min(lens)
    if episode_limit is not None:
        L = min(L, int(episode_limit))
    L = max(0, L - int(start_ep))
    return L

def average_data_dict(data_dicts, keys=None, episode_limit=None,
                       nanmean_keys=("time_to_gift", "steps_to_goal")):
    """Average a list of per-seed history dicts (as returned by algorithms.Q_learning/MEMQ/MEPI) into one dict of per-episode mean/std/n, suitable for plot_metric_overlay/plot_all_metrics' "<key>_std"+"<k..."""
    if keys is None:
        keys = sorted(set().union(*[set(d.keys()) for d in data_dicts]))

    avg = {}
    for k in keys:

        raw = [d[k] for d in data_dicts if k in d]
        if not raw:
            continue
        if any(isinstance(v, dict) for v in raw):
            continue
        try:
            series = [np.asarray(v, dtype=float) for v in raw]
        except (TypeError, ValueError):

            continue
        if any(s.ndim == 0 for s in series):
            continue
        if not series:
            continue

        L = min(len(a) for a in series)
        if episode_limit is not None:
            L = min(L, int(episode_limit))

        stack = np.stack([a[:L] for a in series], axis=0)
        num_runs = stack.shape[0]

        if k in nanmean_keys:
            avg[k] = np.nanmean(stack, axis=0)
            avg[k + "_std"] = np.nanstd(stack, axis=0)
        else:
            avg[k] = np.mean(stack, axis=0)
            avg[k + "_std"] = np.std(stack, axis=0)

        avg[k + "_n"] = num_runs

    return avg

def load_run_npz(npz_path, data_keys=("QL_data", "MEMQ_data", "MEPI_data")):
    """Load one seed's saved history dicts (np.savez(..., **{key: dict})) for each name in data_keys, in order."""
    d = np.load(npz_path, allow_pickle=True)
    return tuple(d[k].item() for k in data_keys)

def build_avg_data_from_folder(folder, pattern, data_keys=("QL_data", "MEMQ_data", "MEPI_data"),
                                episode_limit=None,
                                nanmean_keys=("time_to_gift", "steps_to_goal")):
    """Glob every seed's npz in `folder` matching `pattern`, load each of data_keys from it, and average across seeds."""
    files = sorted(glob.glob(str(Path(folder) / pattern)))
    if not files:
        raise FileNotFoundError(f"No files found: {Path(folder) / pattern}")

    runs = {k: [] for k in data_keys}
    for f in files:
        loaded = load_run_npz(f, data_keys)
        for k, data in zip(data_keys, loaded):
            runs[k].append(data)

    avgs = tuple(
        average_data_dict(runs[k], episode_limit=episode_limit, nanmean_keys=nanmean_keys)
        for k in data_keys
    )
    return avgs + (files,)

def plot_metric_overlay(
    data_list, labels, key, ylabel, outpath,
    start_ep=0, episode_limit=None, smooth=False, smooth_win=50,
    logy=True, logx=False, use_markers=True, ylim=None, show=False,
    band="std", band_alpha=0.10, band_floor=1e-10,
    legend_loc="best", style_indices=None,
):
    series = []
    for d in data_list:
        series.append(_as_1d(d.get(key, None)) if d else None)

    arrays = [s for s in series if s is not None and len(s) > 0]
    if not arrays: return

    L = _align_len(arrays, start_ep=start_ep, episode_limit=episode_limit)
    plt.figure(figsize=IEEE_SQUARE)

    def _mark_indices(n_pts):
        if not use_markers or n_pts <= 1:
            return None
        n_marks = 7
        if logx:
            x_lo = max(1, int(start_ep) + 1)
            x_hi = max(x_lo + 1, int(start_ep) + n_pts)
            x_marks = np.logspace(np.log10(x_lo), np.log10(x_hi), n_marks)
            idx = np.unique(np.clip(
                (x_marks - int(start_ep)).round().astype(int) - 1,
                0, n_pts - 1,
            ))
            return list(idx)
        return max(1, n_pts // n_marks)

    for i, (lab, arr) in enumerate(zip(labels, series)):
        if arr is None or len(arr) == 0: continue

        y = arr[int(start_ep):int(start_ep) + L]
        if logy:
            y = np.maximum(y, 1e-10)

        current_dict = data_list[i]
        y_std = _as_1d(current_dict.get(key + "_std", None))
        if y_std is not None:
            y_std = y_std[int(start_ep):int(start_ep) + L]
            n_runs = current_dict.get(key + "_n", 1) or 1

            if band == "std":
                y_err = y_std
            elif band == "sem":
                y_err = y_std / np.sqrt(n_runs)
            elif band == "ci95":
                y_err = 1.96 * y_std / np.sqrt(n_runs)
            else:
                raise ValueError(f"Unknown band mode: {band!r}")

        if smooth:
            y = _smooth(y, smooth_win)
            if y_std is not None: y_err = _smooth(y_err, smooth_win)

        x = np.arange(int(start_ep), int(start_ep) + len(y))
        if logx:

            x = np.maximum(x, 1)

        st = get_style(style_indices[i] if style_indices is not None else i)
        plt.plot(x, y, linewidth=2.2, label=lab,
                 color=st["color"], linestyle=st["linestyle"],
                 marker=(st["marker"] if use_markers else None),
                 markersize=(7 if use_markers else 0),
                 markevery=_mark_indices(len(y)),
                 markerfacecolor="none", markeredgewidth=1.2)

        if y_std is not None:
            lower = y - y_err
            upper = y + y_err
            if logy:

                lower = np.maximum(lower, band_floor)
            plt.fill_between(x, lower, upper, color=st["color"],
                             alpha=band_alpha, linewidth=0)

    ax = plt.gca()
    plt.xlabel("Episode")
    plt.ylabel(ylabel)

    if logy:
        plt.yscale("log")
        _apply_logy_decade_ticks(ax)

    if logx:
        plt.xscale("log")
        _apply_logx_decade_ticks(ax)

    _style_grid(ax, logy, logx)

    lgd = plt.legend(loc=legend_loc, frameon=True)
    _style_legend(lgd)
    if ylim: plt.ylim(*ylim)

    plt.tight_layout(pad=0.4)
    _save_figure(outpath)
    if show:
        plt.show()
    plt.close()

def plot_all_metrics(
    data_list,
    labels,
    outdir="plots",
    start_ep=0,
    episode_limit=10000,
    smooth_win=50,
    use_markers=True,
    show=False,
    band="std",
    band_alpha=0.10,
    style_indices=None,
):
    """Creates one plot per metric, overlaying all datasets provided in data_list."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("exact_value",      r"$V^{\pi_t}(s_0)$",         True, False, False, "lower right"),
        ("episode_reward",   r"$r(t)$ (mean)",            True, False, False, "lower right"),
        ("policy_regret",    "Cumulative Regret",         True, False, False, "upper left"),
        ("q_distance",       r"$\|Q_e^t - Q^\star\|_{2}$", True, True,  True,  "upper right"),
        ("ape",              "Average Policy Error",      True, True,  True,  "upper right"),
    ]

    for key, ylabel, do_smooth, logy, logx, legend_loc in metrics:
        plot_metric_overlay(
            data_list=data_list,
            labels=labels,
            key=key,
            ylabel=ylabel,
            outpath=outdir / f"{key}.png",
            start_ep=start_ep,
            episode_limit=episode_limit,
            smooth=do_smooth,
            smooth_win=smooth_win,
            logy=logy,
            logx=logx,
            use_markers=use_markers,
            show=show,
            band=band,
            band_alpha=band_alpha,
            legend_loc=legend_loc,
            style_indices=style_indices,
        )

        weight_datasets = [
        (label, data)
        for data, label in zip(data_list, labels)
        if data is not None and "weights" in data and len(data["weights"]) > 0
    ]
    if weight_datasets:
        _plot_weights(
            weight_datasets,
            outpath=outdir / "weights_all.png",
            start_ep=start_ep,
            episode_limit=episode_limit,
            smooth_win=smooth_win,
            show=show,
        )

def _safe_filename(s):
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(s))

def _plot_weights(datasets, outpath, start_ep=0, episode_limit=None,
                  smooth_win=50, show=False):
    """datasets: iterable of (label, data) pairs, e.g. [('QL', avg_ql), ('MEMQ', avg_memq), ('MEPI', avg_mepi)]"""

    if isinstance(datasets, dict) and "weights" in datasets:
        raise TypeError("Pass datasets as [(label, data), ...]")

    plt.figure(figsize=(8, 8))
    ax = plt.gca()

    weight_linestyles = ['-', '--', ':', '-.']
    xmin, xmax = None, None
    k=0
    for algo_idx, (label, data) in enumerate(datasets):
        W = np.asarray(data["weights"], dtype=float)
        if W.ndim == 1:
            W = W[:, None]
        weight_style = weight_linestyles[k]
        k+=1
        L = _align_len([W], start_ep=start_ep, episode_limit=episode_limit)
        if L <= 0:
            continue
        W = W[int(start_ep):int(start_ep) + L]
        x = np.arange(int(start_ep), int(start_ep) + L)
        xmin = x[0]  if xmin is None else min(xmin, x[0])
        xmax = x[-1] if xmax is None else max(xmax, x[-1])

        st = get_style(algo_idx)
        weight_markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
        for i in range(W.shape[1]):
            color = get_style(i)["color"]
            y = _smooth(W[:, i], smooth_win)
            mk = weight_markers[i % len(weight_markers)]
            ax.plot(x, y,
                    linewidth=2,
                    label=f"{label}: w[{i}]",
                    color=color,
                    linestyle=weight_style,
                    marker=None,
                    markevery=max(1, len(y) // 12),
                    markersize=9,
                    markerfacecolor="none",
                    markeredgewidth=1.6)

    ax.set_xlabel("Update Index")
    ax.set_ylabel("Weight")
    _style_grid(ax, logy=False)

    n_curves = sum(np.asarray(d["weights"]).reshape(len(d["weights"]), -1).shape[1]
                   for _, d in datasets)
    ncol = min(3, max(1, n_curves // 4))
    lgd = ax.legend(loc="best", frameon=True, ncol=ncol, fontsize=9)
    _style_legend(lgd)

    plt.tight_layout()
    _save_figure(outpath)
    if show:
        plt.show()
    plt.close()

def plot_scientific_convergence(avg_ql, avg_memq, avg_mepi, key="q_dist", smooth_win=50,
                                 outpath=None, show=False,
                                 band="std", band_alpha=0.20, band_floor=1e-10):
    plt.figure(figsize=(7,6))

    for i, (label, data) in enumerate([('QL', avg_ql), ('MEMQ', avg_memq), ('MEPI', avg_mepi)]):
        y_raw = data[key]
        y = _smooth(y_raw, smooth_win)

        n_runs = data.get(f"{key}_n", 1) or 1
        std_raw = data.get(f"{key}_std", np.zeros_like(y_raw))
        if band == "std":
            err_raw = std_raw
        elif band == "sem":
            err_raw = std_raw / np.sqrt(n_runs)
        elif band == "ci95":
            err_raw = 1.96 * std_raw / np.sqrt(n_runs)
        else:
            raise ValueError(f"Unknown band mode: {band!r}")
        err = _smooth(err_raw, smooth_win)

        x = np.arange(len(y))
        st = get_style(i)

        plt.plot(x, y,
                 label=label,
                 color=st["color"],
                 linestyle=st["linestyle"],
                 marker=st["marker"],
                 markevery=max(1, len(y) // 10),
                 markersize=10,
                 markerfacecolor="none",
                 markeredgewidth=1.4,
                 linewidth=4.0)

        plt.fill_between(x, np.maximum(y - err, band_floor), y + err,
                         color=st["color"], alpha=band_alpha, linewidth=0)

    ax = plt.gca()
    plt.yscale('log')
    plt.xlabel("Episodes")
    plt.ylabel(f"{key} (Smoothed, Log Scale)")
    lgd = plt.legend(frameon=True, loc='best')
    _style_legend(lgd)
    _apply_logy_decade_ticks(ax)
    _style_grid(ax, logy=True)

    plt.tight_layout()
    if outpath:
        _save_figure(outpath)
    if show:
        plt.show()
    plt.close()
