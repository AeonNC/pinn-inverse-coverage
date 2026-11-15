"""Summarise follow-up runs. python analyze_followups.py  -> results/summary_followups.csv + figure"""
import os
import json

import numpy as np
import pandas as pd

import problem_a as pa

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
KT = pa.K_TRUE
WRONG_BRANCH = 0.2          # |k_hat - k_true| above this = converged to another solution branch

# Original pilot (report sec. 3.1), R = 50, for the reproduction check
PILOT = {("H", "classical_wald"): 0.96, ("H", "classical_profile"): 0.96,
         ("H", "pairs_boot8"): 0.90, ("H", "deep_ens8"): 0.16,
         ("N", "classical_wald"): 0.94, ("N", "classical_profile"): 0.98,
         ("N", "pairs_boot8"): 0.84}


def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def add_laplace(df):
    try:
        import laplace
        laplace.laplace_interval_k(np.eye(2), 0.7, 8, 0.01, 1.0)
    except NotImplementedError:
        print("Laplace: laplace_interval_k not implemented yet -> skipped")
        return df
    rows = []
    for cell in df.cell.unique():
        path = os.path.join(OUT, f"{cell}_point_fits.jsonl")
        for line in open(path):
            rec = json.loads(line)
            lo, hi = laplace.evaluate(rec)
            rows.append(dict(cell=cell, rep=rec["rep"], method="laplace_k",
                             k_hat=rec["p_hat"][-1], lo=lo, hi=hi))
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def summarise(df):
    out = []
    for (cell, m), g in df.groupby(["cell", "method"], sort=False):
        wrong = (np.abs(g.k_hat - KT) > WRONG_BRANCH)
        gi = g[g.lo.notna()]
        cov_n = int(((gi.lo <= KT) & (KT <= gi.hi)).sum())
        lo, hi = wilson(cov_n, len(gi))
        ok = g[~wrong]
        out.append(dict(
            cell=cell, method=m, R=len(g),
            coverage=cov_n / len(gi) if len(gi) else np.nan, cov_lo=lo, cov_hi=hi,
            median_width=float((gi.hi - gi.lo).median()) if len(gi) else np.nan,
            rmse_all=float(np.sqrt(np.mean((g.k_hat - KT) ** 2))),
            n_wrong_branch=int(wrong.sum()),
            rmse_excl_wrong=float(np.sqrt(np.mean((ok.k_hat - KT) ** 2))),
            sd_k=float(ok.k_hat.std(ddof=1)),
            pilot_R50_coverage=PILOT.get((cell, m), np.nan)))
    return pd.DataFrame(out)


def timing_table():
    rows = []
    for cell in ["H", "N"]:
        p = os.path.join(OUT, f"{cell}_point_fits.jsonl")
        if not os.path.exists(p):
            continue
        t = pd.DataFrame([json.loads(l)["timing"] for l in open(p)])
        rows.append(t.mean().rename(cell))
    return pd.DataFrame(rows)


def figure(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = s[s.coverage.notna()]
    order = list(dict.fromkeys(s.method))           # one shared y position per method
    pos = {m: i for i, m in enumerate(order)}
    fig, axes = plt.subplots(1, s.cell.nunique(), figsize=(11, 4.2), sharey=True, squeeze=False)
    for ax, (cell, g) in zip(axes[0], s.groupby("cell", sort=False)):
        y = g.method.map(pos).values
        ax.errorbar(g.coverage, y, xerr=[g.coverage - g.cov_lo, g.cov_hi - g.coverage],
                    fmt="o", color="#2b5d8a", capsize=3)
        ax.axvline(0.95, color="#c0392b", ls="--", lw=1)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        sig = {"H": 0.05, "N": 0.10}[cell]
        ax.set_title(f"sigma = {sig}, 8 sensors, R = {int(g.R.iloc[0])}")
        ax.set_xlabel("empirical coverage of true k (95% nominal)")
        ax.set_xlim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_coverage_followups.png"), dpi=150)


if __name__ == "__main__":
    frames = [pd.read_csv(os.path.join(OUT, f"{c}_rows.csv"))
              for c in ["H", "N"] if os.path.exists(os.path.join(OUT, f"{c}_rows.csv"))
              and os.path.getsize(os.path.join(OUT, f"{c}_rows.csv")) > 60]
    df = add_laplace(pd.concat(frames, ignore_index=True))
    s = summarise(df)
    s.to_csv(os.path.join(OUT, "summary_followups.csv"), index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(s.round(4).to_string(index=False))
    t = timing_table()
    t.to_csv(os.path.join(OUT, "timing_followups.csv"))
    print("\nmean seconds per replicate:\n", t.round(2))
    figure(s)
