"""diag_memq_k_sweep.py --------------------"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

def load(outdir, map_name):
    """Return {K: [record, ...]} grouped by the K stored in each record."""
    d = Path(outdir) / map_name
    per_k = defaultdict(list)
    for f in sorted(d.glob("memq_k*_seed*.json")):
        with open(f) as fh:
            r = json.load(fh)
        if r.get("algo") != "memq":
            continue
        per_k[int(r["k"])].append(r)
    return per_k

def summarize(per_k):
    print(f"{'K':>3}  {'n':>3}  "
          f"{'ens RMSE':>12}  {'learner':>10}  "
          f"{'best cousin':>14}  {'mean cousin':>14}  "
          f"{'cousin indices':<24}  "
          f"{'weighting':<10}  {'beta':>5}")
    for K in sorted(per_k):
        recs = per_k[K]
        ens = np.array([r["final_qdist_mean"] for r in recs])

        learner = np.array([r["diag"]["members"]["learner"]["rmse"]
                             for r in recs if r.get("diag")])
        cousin_rmses = defaultdict(list)
        for r in recs:
            d = r.get("diag") or {}
            for name, info in (d.get("members") or {}).items():
                if name == "learner":
                    continue
                cousin_rmses[name].append(info["rmse"])
        cousin_mean = {n: float(np.mean(v)) for n, v in cousin_rmses.items()}
        best = min(cousin_mean.values()) if cousin_mean else float("nan")
        mean_c = float(np.mean(list(cousin_mean.values()))) if cousin_mean else float("nan")

        cfgs = {(r["config"].get("weighting_mode", "?"),
                 r["config"].get("beta", "?")) for r in recs}
        cfg_str = ", ".join(f"{w}/beta={b}" for w, b in sorted(cfgs))
        wmode = sorted({w for w, _ in cfgs})
        bval = sorted({b for _, b in cfgs})

        cousins_str = ",".join(sorted(cousin_rmses, key=lambda n: int(n.split("k")[-1])))
        print(f"{K:>3}  {len(recs):>3}  "
              f"{ens.mean():>8.3f}±{ens.std(ddof=1) if len(ens)>1 else 0:.3f}  "
              f"{learner.mean():>10.3f}  "
              f"{best:>14.3f}  {mean_c:>14.3f}  "
              f"{cousins_str:<24}  "
              f"{','.join(map(str,wmode)):<10}  {','.join(map(str,bval)):>5}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--outdir", default="k_sweep_outputs_smoke",
                   help="Root dir; per-map subdir is appended. Default "
                        "matches k_sweep_<map>_smoke.slurm.")
    args = p.parse_args()
    per_k = load(args.outdir, args.map)
    if not per_k:
        print(f"[warn] no memq_k*_seed*.json under {args.outdir}/{args.map}")
        return
    summarize(per_k)

if __name__ == "__main__":
    main()
