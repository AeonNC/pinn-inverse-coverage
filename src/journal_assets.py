"""Extra analyses for the journal version, computed only from saved result files (no new runs).

Outputs (../journal/): jnumbers.tex (macros), tab_is.tex (interval scores),
tab_dof.tex (effective degrees of freedom), fig_pareto.pdf/.png (cost vs coverage).
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

import pinn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "journal")
os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
TAU = "1e-08"
M = {}


def jl(n):
    return [json.loads(l) for l in open(os.path.join(RES, n))]


def iscore(lo, hi, truth):
    """Mean interval score (Gneiting & Raftery 2007) at level 1-ALPHA; lower is better."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    s = (hi - lo) + (2 / ALPHA) * (lo - truth) * (truth < lo) + (2 / ALPHA) * (truth - hi) * (truth > hi)
    return float(np.mean(s))


def cov(lo, hi, t):
    return float(np.mean((np.asarray(lo) <= t) & (t <= np.asarray(hi))))


TB = pd.read_csv(os.path.join(RES, "timing_bench.csv")).set_index(["problem", "method"]).sec.to_dict()
rows = []  # (setting, method, coverage, IS, IS/IS_classical, seconds)

# ---------------- Problem A -------------------------------------------------------------
K = 0.7
for cell, lab in (("H", "A, $\\sigma{=}0.05$"), ("N", "A, $\\sigma{=}0.10$")):
    df = pd.read_csv(os.path.join(RES, f"{cell}_rows.csv"))
    ints = {}
    for key, name in (("classical_wald", "Classical Wald"), ("deep_ens8", "Deep ensemble (8)"), ("pairs_boot8", "Pairs bootstrap (8)"),
                      ("pairs_boot32", "Pairs bootstrap (32)"), ("resid_boot32", "Residual bootstrap (32)")):
        d = df[df.method == key].sort_values("rep")
        if len(d):
            ints[name] = (d.lo.values, d.hi.values)
    if cell == "H":
        pb = sorted(jl("rev_pb32.jsonl"), key=lambda r: r["rep"])
        ints["Pairs bootstrap (32)"] = (np.array([r["sd"][1] for r in pb]), np.array([r["sd"][2] for r in pb]))
    L = sorted(jl(f"laplaceA_{cell}.jsonl"), key=lambda r: r["rep"])
    q = stats.t.ppf(0.975, 7)
    k1 = np.array([r["wp1"]["k"] for r in L]); s1 = np.array([r["wp1"][f"se_marg_{TAU}"] for r in L])
    kc = np.array([r["cont"]["k"] for r in L])
    ints["Laplace marg., $w_p{=}1$"] = (k1 - q * s1, k1 + q * s1)
    for sk, nm in (("se_cond", "Cont. + Laplace cond."), (f"se_marg_{TAU}", "Cont. + Laplace marg.")):
        se = np.array([r["cont"][sk] for r in L]); ints[nm] = (kc - q * se, kc + q * se)
    secs = {"Classical Wald": TB[("A", "classical")], "Deep ensemble (8)": TB[("A", "deep8")], "Pairs bootstrap (8)": TB[("A", "pairs8")],
            "Pairs bootstrap (32)": TB[("A", "pairs32")], "Residual bootstrap (32)": TB[("A", "resid32")],
            "Laplace marg., $w_p{=}1$": TB[("A", "point")] + np.mean([r["t_lap1"] for r in L]),
            "Cont. + Laplace cond.": TB[("A", "cont_route")], "Cont. + Laplace marg.": TB[("A", "cont_route")]}
    ref = iscore(*ints["Classical Wald"], K)
    for nm, (lo, hi) in ints.items():
        rows.append((lab, nm, cov(lo, hi, K), iscore(lo, hi, K), iscore(lo, hi, K) / ref, secs[nm]))

# ---------------- Problem C -------------------------------------------------------------
DT = 0.05
for c, m, lab in (("C3", 3, "C, $3{\\times}3$"), ("C6", 6, "C, $6{\\times}6$")):
    rs = sorted(jl(f"bc_{c}.jsonl"), key=lambda r: r["rep"]); q = stats.t.ppf(0.975, m * m - 1)
    kc = np.array([r["cont"]["k"] for r in rs])
    ints = {"Classical Wald": (np.array([r["cl_wald"][0] for r in rs]), np.array([r["cl_wald"][1] for r in rs])),
            "Deep ensemble (8)": (np.array([r["deep8"][1] for r in rs]), np.array([r["deep8"][2] for r in rs])),
            "Pairs bootstrap (8)": (np.array([r["pairs8"][1] for r in rs]), np.array([r["pairs8"][2] for r in rs]))}
    for sk, nm in (("se_cond", "Cont. + Laplace cond."), (f"se_marg_{TAU}", "Cont. + Laplace marg.")):
        se = np.array([r["cont"][sk] for r in rs]); ints[nm] = (kc - q * se, kc + q * se)
    secs = {"Classical Wald": TB[(c, "classical")], "Deep ensemble (8)": TB[(c, "deep8")], "Pairs bootstrap (8)": TB[(c, "pairs8")],
            "Cont. + Laplace cond.": TB[(c, "cont_route")], "Cont. + Laplace marg.": TB[(c, "cont_route")]}
    ref = iscore(*ints["Classical Wald"], DT)
    for nm, (lo, hi) in ints.items():
        rows.append((lab, nm, cov(lo, hi, DT), iscore(lo, hi, DT), iscore(lo, hi, DT) / ref, secs[nm]))

# ---------------- Problem B (identifiable sum) ---------------------------------------
for c, lab in (("B8", "B ($a{+}b$), $n{=}8$"), ("B32", "B ($a{+}b$), $n{=}32$")):
    rs = jl(f"bc_{c}.jsonl"); S = 1.5
    ints = {"Classical Wald": (np.array([r["cl_wald"][0] for r in rs]), np.array([r["cl_wald"][1] for r in rs])),
            "Deep ensemble (8)": (np.array([r["deep8"]["s"][1] for r in rs]), np.array([r["deep8"]["s"][2] for r in rs])),
            "Pairs bootstrap (8)": (np.array([r["pairs8"]["s"][1] for r in rs]), np.array([r["pairs8"]["s"][2] for r in rs]))}
    ref = iscore(*ints["Classical Wald"], S)
    for nm, (lo, hi) in ints.items():
        rows.append((lab, nm, cov(lo, hi, S), iscore(lo, hi, S), iscore(lo, hi, S) / ref, np.nan))

IS = pd.DataFrame(rows, columns=["setting", "method", "coverage", "IS", "IS_rel", "sec"])
IS.to_csv(os.path.join(RES, "interval_scores.csv"), index=False)
with open(os.path.join(OUT, "tab_is.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llccc}\n\\toprule\nSetting & Interval & Coverage & IS & IS / IS$_\\mathrm{cl}$\\\\\n\\midrule\n")
    prev = None
    for r in rows:
        if prev is not None and r[0] != prev:
            fh.write("\\midrule\n")
        fh.write(f"{r[0] if r[0] != prev else ''} & {r[1]} & {r[2]:.2f} & {r[3]:.3g} & {r[4]:.2f}\\\\\n"); prev = r[0]
    fh.write("\\bottomrule\n\\end{tabular}\n")
nonclass = IS[IS.method != "Classical Wald"]
M["isBest"] = f"{nonclass.IS_rel.min():.2f}"
M["isWorst"] = f"{nonclass.IS_rel.max():.0f}"
SA = "A, $\\sigma{=}0.05$"
M["isDeepA"] = f"{IS[(IS.setting == SA) & (IS.method == 'Deep ensemble (8)')].IS_rel.iloc[0]:.0f}"
M["nBeatCl"] = str(int((nonclass.IS_rel < 1).sum()))
M["nNonCl"] = str(len(nonclass))
best = nonclass.loc[nonclass.IS_rel.idxmin()]
M["isBestWhat"] = f"{best.method.replace('$w_p{=}1$', '$w_p{=}1$')} ({best.setting})"

# ---------------- effective degrees of freedom of the data fit --------------------------------
def dof_rows():
    out = []
    for cell, sig, n in (("H", 0.05, 8), ("N", 0.10, 8)):
        fits = jl(f"{cell}_point_fits.jsonl")
        rss_p = []
        for rec in fits:
            xo, yo, p = (np.array(rec[k]) for k in ("xo", "yo", "p_hat"))
            _, e = pinn.InverseProblem(xo, yo).parts(p); rss_p.append(np.sum(e ** 2))
        cl = json.load(open(os.path.join(RES, f"classical_resrms_{cell}.json")))
        rss_c = [n * v ** 2 for v in cl.values()]
        out.append((f"A, $\\sigma{{=}}{sig:.2f}$, $n{{=}}{n}$", n, n - np.mean(rss_c) / sig ** 2, n - np.mean(rss_p) / sig ** 2))
    T = jl("rev_T.jsonl"); n = 32; sig = 0.05
    rss_p = [n * r["pinn_res_rms"] ** 2 for r in T]; rss_c = [(n - 1) * r["classical_sigma_hat"] ** 2 for r in T]
    out.append(("A, $\\sigma{=}0.05$, $n{=}32$", n, n - np.mean(rss_c) / sig ** 2, n - np.mean(rss_p) / sig ** 2))
    return out


D = dof_rows()
with open(os.path.join(OUT, "tab_dof.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\nSetting & $n$ & $\\mathrm{df}_\\mathrm{eff}$, classical & $\\mathrm{df}_\\mathrm{eff}$, PINN\\\\\n\\midrule\n")
    for lab, n, dc, dp in D:
        fh.write(f"{lab} & {n} & {dc:.1f} & {dp:.1f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
M["dofClLo"], M["dofPinnLo"] = f"{D[0][2]:.1f}", f"{D[0][3]:.1f}"
M["dofClHi"], M["dofPinnHi"] = f"{D[1][2]:.1f}", f"{D[1][3]:.1f}"
M["dofClT"], M["dofPinnT"] = f"{D[2][2]:.1f}", f"{D[2][3]:.1f}"
M["dofFracLo"] = f"{D[0][3] / 8:.2f}"; M["dofFracT"] = f"{D[2][3] / 32:.2f}"

# ---------------- cost vs coverage figure -----------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
marks = {"Classical Wald": ("o", "#2f6f9f"), "Deep ensemble (8)": ("v", "#c0392b"), "Pairs bootstrap (8)": ("s", "#e67e22"),
         "Pairs bootstrap (32)": ("D", "#8e44ad"), "Residual bootstrap (32)": ("^", "#16a085"),
         "Laplace marg., $w_p{=}1$": ("P", "#7f8c8d"), "Cont. + Laplace cond.": ("x", "#34495e"), "Cont. + Laplace marg.": ("*", "#d35400")}
for ax, (setting, title) in zip(axes, (("A, $\\sigma{=}0.05$", "Problem A, $\\sigma=0.05$, 8 sensors"), ("C, $3{\\times}3$", "Problem C, $3\\times3$ sensors"))):
    sub = IS[IS.setting == setting]
    for _, r in sub.iterrows():
        mk, col = marks[r.method]
        ax.scatter(r.sec, r.coverage, marker=mk, color=col, s=36, label=r.method.replace("$w_p{=}1$", "$w_p$=1"), zorder=3)
    ax.axhline(0.95, ls="--", lw=0.8, color="#222222")
    ax.set_xscale("log"); ax.set_xlabel("seconds per replicate (one CPU core)"); ax.set_title(title)
axes[0].set_ylabel("coverage of the true parameter"); axes[0].set_ylim(-0.05, 1.05)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.16, 1, 1))
fig.savefig(os.path.join(OUT, "fig_pareto.pdf")); fig.savefig(os.path.join(OUT, "fig_pareto.png"), dpi=300)

with open(os.path.join(OUT, "jnumbers.tex"), "w") as fh:
    for k, v in sorted(M.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(IS.to_string()); print(D); print(M)
