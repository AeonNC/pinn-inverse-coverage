"""Journal-version tables added on 18 Nov 2026, computed only from saved result files (no new runs).

Outputs (../journal/):
  tab_T32.tex     Problem A with 32 sensors (sigma 0.05): coverage, width ratio, interval-score ratio, RMSE  (Table 5)
  tab_verdict.tex Calibration verdict for every interval and setting                                       (Table 12)
  synthesis.csv   One row per (PINN interval, setting) cell: coverage, Wilson CI, width ratio, verdict
  jtables.tex     Synthesis numbers as LaTeX macros (calibrated count, Spearman rho, narrower-than-classical count)
Verdict: C = Wilson 95% CI of coverage contains 0.95; U = CI entirely below 0.95; O = CI entirely above 0.95.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "journal")
os.makedirs(OUT, exist_ok=True)
K, TAU, ALPHA, NOM = 0.7, "1e-08", 0.05, 0.95


def jl(n):
    return sorted((json.loads(l) for l in open(os.path.join(RES, n))), key=lambda r: r["rep"])


def wilson(hits, n, z=1.96):
    p = hits / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summ(lo, hi, truth, est=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hit = (lo <= truth) & (truth <= hi)
    a, b = wilson(hit.sum(), len(lo))
    s = (hi - lo) + (2 / ALPHA) * (lo - truth) * (truth < lo) + (2 / ALPHA) * (truth - hi) * (truth > hi)
    out = dict(cov=hit.mean(), lo=a, hi=b, width=float(np.median(hi - lo)), IS=float(np.mean(s)))
    if est is not None:
        out["rmse"] = float(np.sqrt(np.mean((np.asarray(est) - truth) ** 2)))
    return out


def verdict(s):
    return "C" if s["lo"] <= NOM <= s["hi"] else ("U" if s["hi"] < NOM else "O")


# ---------------- Table 5: Problem A, 32 sensors ----------------------------------------
T = jl("rev_T.jsonl"); LT = jl("laplaceA_T.jsonl"); q32 = stats.t.ppf(0.975, 31)
w = np.array([r["wald"] for r in T]); rb = np.array([r["resid32"] for r in T])
kc = np.array([r["cont"]["k"] for r in LT]); se = np.array([r["cont"][f"se_marg_{TAU}"] for r in LT])
T5 = {"Classical Wald": summ(w[:, 0], w[:, 1], K, [r["classical_k"] for r in T]),
      "Residual bootstrap ($M{=}32$)": summ(rb[:, 1], rb[:, 2], K, rb[:, 0]),
      "Cont.\\ + Laplace marg.": summ(kc - q32 * se, kc + q32 * se, K, kc)}
ref = T5["Classical Wald"]
with open(os.path.join(OUT, "tab_T32.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\nMethod & Coverage [CI] & $W/W_\\mathrm{cl}$ & IS/IS$_\\mathrm{cl}$ & RMSE\\\\\n\\midrule\n")
    for nm, s in T5.items():
        fh.write(f"{nm} & {s['cov']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] & {s['width'] / ref['width']:.2f} & "
                 f"{s['IS'] / ref['IS']:.2f} & {s['rmse']:.4f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- Synthesis over all (PINN interval, setting) cells -----------------------
cells = []  # (setting, interval, summary, classical summary)
SP = pd.read_csv(os.path.join(RES, "summary_paper.csv"))
NAME = {"Deep ensemble ($M{=}8$)": "Deep ensemble (8)", "Pairs bootstrap ($M{=}8$)": "Pairs bootstrap (8)",
        "Pairs bootstrap ($M{=}32$)": "Pairs bootstrap (32)", "Residual bootstrap ($M{=}32$)": "Residual bootstrap (32)",
        "Laplace cond., $w_p{=}1$": "Laplace cond., $w_p{=}1$", "Laplace marg., $w_p{=}1$": "Laplace marg., $w_p{=}1$",
        "Cont.\\ + Laplace cond.": "Cont. + Laplace cond.", "Cont.\\ + Laplace marg.": "Cont. + Laplace marg."}
SET = {("A", "H"): "A, 0.05, 8", ("A", "N"): "A, 0.10, 8", ("C", "C3"): "C, 3x3", ("C", "C6"): "C, 6x6"}
for (p, c), lab in SET.items():
    d = SP[(SP.problem == p) & (SP.cell == c)]
    cl = d[d.method == "Classical Wald"].iloc[0]
    for _, r in d[~d.method.str.startswith("Classical")].iterrows():
        cells.append((lab, NAME[r.method], dict(cov=r["cov"], lo=r["lo"], hi=r["hi"], width=r["width"]), dict(cov=cl["cov"], lo=cl["lo"], hi=cl["hi"], width=cl["width"])))
for nm, s in T5.items():
    if nm != "Classical Wald":
        cells.append(("A, 0.05, 32", NAME[nm], s, ref))
for c, lab in (("B8", "B, n=8"), ("B32", "B, n=32")):
    rs = jl(f"bc_{c}.jsonl"); S = 1.5
    cp = np.array([r["cl_profile"] for r in rs]); scl = summ(cp[:, 0], cp[:, 1], S)
    for m, nm in (("deep8", "Deep ensemble (8)"), ("pairs8", "Pairs bootstrap (8)")):
        x = np.array([r[m]["s"] for r in rs])
        cells.append((lab, nm, summ(x[:, 1], x[:, 2], S), scl))

SYN = pd.DataFrame([dict(setting=a, interval=b, coverage=s["cov"], ci_lo=s["lo"], ci_hi=s["hi"],
                         width_ratio=s["width"] / cl["width"], verdict=verdict(s)) for a, b, s, cl in cells])
SYN.to_csv(os.path.join(OUT, "synthesis.csv"), index=False)
rho = stats.spearmanr(SYN["coverage"], SYN.width_ratio).statistic
narrow = SYN[SYN.width_ratio < 1]
M = {"synN": len(SYN), "synCal": int((SYN.verdict == "C").sum()), "synRho": f"{rho:.2f}",
     "synNarrow": len(narrow), "synNarrowU": int((narrow.verdict == "U").sum())}
with open(os.path.join(OUT, "jtables.tex"), "w") as fh:
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------- Table 12: verdict grid --------------------------------------------------
cols = ["A, 0.05, 8", "A, 0.10, 8", "A, 0.05, 32", "C, 3x3", "C, 6x6", "B, n=8", "B, n=32"]
clrow = {a: cl for a, _, _, cl in cells}
order = ["Deep ensemble (8)", "Pairs bootstrap (8)", "Pairs bootstrap (32)", "Residual bootstrap (32)", "Laplace cond., $w_p{=}1$",
         "Laplace marg., $w_p{=}1$", "Cont. + Laplace cond.", "Cont. + Laplace marg."]
with open(os.path.join(OUT, "tab_verdict.tex"), "w") as fh:
    fh.write("\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\nInterval & " + " & ".join(cols) + "\\\\\n\\midrule\n")
    fh.write("Classical (Wald or profile) & " + " & ".join(f"{clrow[c]['cov']:.2f} {verdict(clrow[c])}" for c in cols) + "\\\\\n")
    for nm in order:
        row = []
        for c in cols:
            x = SYN[(SYN.setting == c) & (SYN.interval == nm)]
            row.append(f"{x["coverage"].iloc[0]:.2f} {x.verdict.iloc[0]}" if len(x) else "--")
        fh.write(f"{nm} & " + " & ".join(row) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

print(M)
