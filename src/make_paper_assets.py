"""Every number, table and figure in the revised conference paper, from the result files.

python make_paper_assets.py  ->  ../paper/{numbers.tex, tab_A.tex, tab_B.tex, tab_C.tex, tab_abl.tex,
                                 fig_coverage.pdf, fig_mechanisms.pdf, fig_tau.pdf}, ../results/summary_paper.csv
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

import problem_a as pa
import classical as cl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PAP = os.path.join(HERE, "..", "paper")
os.makedirs(PAP, exist_ok=True)
TAU = 1e-8          # main eigenvalue cutoff for the marginal Laplace interval
TAUS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12]
M = {}              # LaTeX macros


def jl(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def wilson(c, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = c / n; d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, m - h), min(1.0, m + h)


def summ(lo, hi, truth, est=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hit = (lo <= truth) & (truth <= hi); n = len(lo)
    a, b = wilson(hit.sum(), n)
    out = dict(R=n, cov=hit.mean() if n else np.nan, lo=a, hi=b, width=float(np.median(hi - lo)) if n else np.nan)
    if est is not None:
        e = np.asarray(est, float) - truth
        out.update(rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)), sd=float(np.std(e, ddof=1)))
    return out


def tq(n, level=0.95):
    return stats.t.ppf(0.5 + level / 2, n - 1)


def f2(x):
    return f"{x:.2f}"


def mac(name, val):
    M[name] = val


rows = []
TBP = os.path.join(RES, "timing_bench.csv")
TB = pd.read_csv(TBP).set_index(["problem", "method"]).sec.to_dict() if os.path.exists(TBP) else {}


def TBs(problem, method, default):
    """Clean single-process timing if benchmarked, else the in-run timing."""
    return float(TB.get((problem, method), default))


def add(problem, cell, method, s, sec=np.nan, ref_width=np.nan):
    s = dict(s); s.update(problem=problem, cell=cell, method=method, sec=sec,
                          ratio=s.get("width", np.nan) / ref_width if ref_width == ref_width else np.nan)
    rows.append(s)
    return s


# ======================================================================= Problem A
K = pa.K_TRUE
cellA = {"H": (0.05, 8), "N": (0.10, 8)}
A = {}
for c, (sig, n) in cellA.items():
    df = pd.read_csv(os.path.join(RES, f"{c}_rows.csv"))
    fits = {r["rep"]: r for r in jl(f"{c}_point_fits.jsonl")}
    tim = pd.DataFrame([r["timing"] for r in fits.values()]).mean()
    g = {m: d.sort_values("rep") for m, d in df.groupby("method")}
    clw = g["classical_wald"]
    ref = summ(clw.lo, clw.hi, K, clw.k_hat)
    tcl = TBs("A", "classical", tim["classical"])
    A[c] = {"classical_wald": add("A", c, "Classical Wald", ref, tcl, ref["width"])}
    p = g["classical_profile"]
    A[c]["classical_profile"] = add("A", c, "Classical profile", summ(p.lo, p.hi, K, p.k_hat), tcl, ref["width"])
    for key, lab, tk in [("deep_ens8", "Deep ensemble ($M{=}8$)", "deep8"), ("pairs_boot8", "Pairs bootstrap ($M{=}8$)", "pairs8"),
                         ("pairs_boot32", "Pairs bootstrap ($M{=}32$)", "pairs32"), ("resid_boot32", "Residual bootstrap ($M{=}32$)", "resid32")]:
        if key in g:
            d = g[key]
            A[c][key] = add("A", c, lab, summ(d.lo, d.hi, K, d.k_hat), TBs("A", tk, tim.get(tk, np.nan)), ref["width"])
    pt = g["pinn_point"]
    A[c]["point_rmse"] = float(np.sqrt(np.mean((pt.k_hat - K) ** 2)))
    A[c]["t_point"] = TBs("A", "point", tim["point"])
    for key in ("pinn_sigma_aware", "pinn_phys_heavy"):
        if key in g:
            A[c][key + "_rmse"] = float(np.sqrt(np.mean((g[key].k_hat - K) ** 2)))
    # residual RMS: PINN point fit vs classical (classical refit, cached)
    cache = os.path.join(RES, f"classical_resrms_{c}.json")
    if not os.path.exists(cache):
        out = {}
        for r, rec in fits.items():
            xo, yo = np.array(rec["xo"]), np.array(rec["yo"])
            f = cl.fit(xo, yo); out[r] = float(f["sigma_hat"] * np.sqrt((len(xo) - 1) / len(xo)))
        json.dump(out, open(cache, "w"))
    clres = json.load(open(cache))
    import pinn
    pres = []
    for r, rec in fits.items():
        xo, yo, ph = (np.array(rec[k]) for k in ("xo", "yo", "p_hat"))
        _, e = pinn.InverseProblem(xo, yo).parts(ph); pres.append(np.sqrt(np.mean(e ** 2)))
    A[c]["res_pinn"] = float(np.median(pres)); A[c]["res_cl"] = float(np.median(list(clres.values())))
    # Laplace (w_p = 1 and continuation)
    L = sorted(jl(f"laplaceA_{c}.jsonl"), key=lambda r: r["rep"])
    if L:
        q = tq(n)
        for lab, key, part, se_key in [("Laplace cond., $w_p{=}1$", "lap1c", "wp1", "se_cond"),
                                       ("Laplace marg., $w_p{=}1$", "lap1m", "wp1", f"se_marg_{TAU:g}"),
                                       ("Cont.\\ + Laplace cond.", "contc", "cont", "se_cond"),
                                       ("Cont.\\ + Laplace marg.", "contm", "cont", f"se_marg_{TAU:g}")]:
            k = np.array([r[part]["k"] for r in L]); se = np.array([r[part][se_key] for r in L])
            sec = (TBs("A", "point", tim["point"]) + np.mean([r["t_lap1"] for r in L])) if part == "wp1" else \
                TBs("A", "cont_route", tim["point"] + np.mean([r["t_cont_total"] for r in L]))
            A[c][key] = add("A", c, lab, summ(k - q * se, k + q * se, K, k), sec, ref["width"])
        se_true = np.array([r["wp1_truesig"][f"se_marg_{TAU:g}"] for r in L])
        A[c]["lap1m_truesig_width"] = float(np.median(2 * tq(n) * se_true))
        kc = np.array([r["cont"]["k"] for r in L])
        A[c]["cont_wrong"] = int(np.sum(np.abs(kc - K) > 0.2))
        A[c]["cont_rmse"] = float(np.sqrt(np.mean((kc - K) ** 2)))
        A[c]["cont_res"] = float(np.median([r["cont"]["data_rms"] for r in L]))
        A[c]["tau_cov"] = [float(np.mean(np.abs(kc - K) <= q * np.array([r["cont"][f"se_marg_{t:g}"] for r in L]))) for t in TAUS]
        A[c]["L"] = L

# pairs32 at sigma = 0.05 (revision run on cell-H data)
pb = sorted(jl("rev_pb32.jsonl"), key=lambda r: r["rep"])
if pb:
    sd = np.array([r["sd"] for r in pb])
    A["H"]["pairs_boot32"] = add("A", "H", "Pairs bootstrap ($M{=}32$)", summ(sd[:, 1], sd[:, 2], K, sd[:, 0]),
                                 TBs("A", "pairs32", np.mean([r["sec"] for r in pb])), A["H"]["classical_wald"]["width"])

# physics-heavy cold start: wrong branches and the data-misfit gap (R1.2)
ph = pd.DataFrame(jl("rev_ph.jsonl"))
if len(ph):
    bad = ph.data_rms > 0.2
    wrong = (ph.k_hat - K).abs() > 0.2
    mac("nWrongPH", str(int(wrong.sum()))); mac("nFailPH", str(int(bad.sum())))
    mac("nUnconvPH", str(int((bad & ~wrong).sum())))
    mac("kWrongLo", f2(ph.k_hat[wrong].min())); mac("kWrongHi", f2(ph.k_hat[wrong].max()))
    mac("rmsGoodMax", f"{ph.data_rms[~bad].max():.3f}"); mac("rmsBadMin", f"{ph.data_rms[bad].min():.2f}")
    mac("rmsGoodMed", f"{ph.data_rms[~bad].median():.3f}")
    thr = 0.05 * np.sqrt(stats.chi2.ppf(0.999, 8) / 8)
    flag = ph.data_rms > thr
    mac("chiThr", f"{thr:.3f}"); mac("chiFlag", str(int(flag.sum()))); mac("chiFalse", str(int((flag & ~bad).sum())))
    mac("rmsePHright", f"{np.sqrt(np.mean((ph.k_hat[~bad] - K) ** 2)):.4f}")
    PH = ph

# tolerance sweep (R2.2)
tol = jl("rev_tol.jsonl")
if tol:
    for name in ("loose", "mid", "tight"):
        a = np.array([r[name] for r in tol])
        s = summ(a[:, 1], a[:, 2], K, a[:, 0])
        mac(f"tolW{name}", f"{s['width']:.1e}".replace("e-0", "\\times10^{-") + "}")
        mac(f"tolC{name}", f2(s["cov"]))
    mac("tolR", str(len(tol)))

# 32 sensors (R2.3)
T = sorted(jl("rev_T.jsonl"), key=lambda r: r["rep"])
if T:
    w = np.array([r["wald"] for r in T]); kcl = np.array([r["classical_k"] for r in T])
    sT = summ(w[:, 0], w[:, 1], K, kcl)
    rb = np.array([r["resid32"] for r in T]); sR = summ(rb[:, 1], rb[:, 2], K, rb[:, 0])
    resP = np.median([r["pinn_res_rms"] for r in T])
    resC = np.median([r["classical_sigma_hat"] * np.sqrt(31 / 32) for r in T])
    mac("TclW", f2(sT["cov"])); mac("TresCov", f2(sR["cov"])); mac("TresLo", f2(sR["lo"])); mac("TresHi", f2(sR["hi"]))
    mac("TrmsPinn", f"{resP:.3f}"); mac("TrmsCl", f"{resC:.3f}"); mac("TrmsRatio", f2(resP / resC))
    mac("TwRatio", f2(sR["width"] / sT["width"]))
    LT = sorted(jl("laplaceA_T.jsonl"), key=lambda r: r["rep"])
    if LT:
        k = np.array([r["cont"]["k"] for r in LT]); se = np.array([r["cont"][f"se_marg_{TAU:g}"] for r in LT])
        sL = summ(k - tq(32) * se, k + tq(32) * se, K, k)
        mac("TcontM", f2(sL["cov"])); mac("TcontMratio", f2(sL["width"] / sT["width"]))

# ======================================================================= Problem B
B = {}
for c in ("B8", "B32"):
    rs = jl(f"bc_{c}.jsonl")
    if not rs:
        continue
    S = 1.5
    cw = np.array([r["cl_profile"] for r in rs]); s_hat = np.array([r["cl_s"] for r in rs])
    d = {"cl_s": summ(cw[:, 0], cw[:, 1], S, s_hat)}
    ca = np.array([r["cl_a"] for r in rs]); d["cl_a"] = summ(ca[:, 0], ca[:, 1], 0.5)
    for m in ("deep8", "pairs8"):
        for par, tr in (("s", S), ("a", 0.5), ("b", 1.0)):
            e = np.array([r[m][par] for r in rs]); d[f"{m}_{par}"] = summ(e[:, 1], e[:, 2], tr, e[:, 0])
        d[f"{m}_ameans"] = np.array([r[m]["a"][0] for r in rs]); d[f"{m}_bmeans"] = np.array([r[m]["b"][0] for r in rs])
    B[c] = d

# ======================================================================= Problem C
C = {}
DT = 0.05
for c, m in (("C3", 3), ("C6", 6)):
    rs = sorted(jl(f"bc_{c}.jsonl"), key=lambda r: r["rep"])
    if not rs:
        continue
    n = m * m; q = tq(n)
    w = np.array([r["cl_wald"] for r in rs]); Dc = np.array([r["cl_D"] for r in rs])
    tcl = TBs(c, "classical", np.mean([r["t_classical"] for r in rs]))
    ref = summ(w[:, 0], w[:, 1], DT, Dc)
    d = {"cl": add("C", c, "Classical Wald", ref, tcl, ref["width"])}
    pr = np.array([r["cl_profile"] for r in rs]); d["clp"] = add("C", c, "Classical profile", summ(pr[:, 0], pr[:, 1], DT, Dc), tcl, ref["width"])
    for key, lab, tk in (("deep8", "Deep ensemble ($M{=}8$)", "t_deep8"), ("pairs8", "Pairs bootstrap ($M{=}8$)", "t_pairs8")):
        e = np.array([r[key] for r in rs]); d[key] = add("C", c, lab, summ(e[:, 1], e[:, 2], DT, e[:, 0]), TBs(c, key, np.mean([r[tk] for r in rs])), ref["width"])
    kc = np.array([r["cont"]["k"] for r in rs])
    tr_ = TBs(c, "cont_route", np.mean([r["t_point"] + r["t_cont"] for r in rs]))
    for key, lab, sk in (("contc", "Cont.\\ + Laplace cond.", "se_cond"), ("contm", "Cont.\\ + Laplace marg.", f"se_marg_{TAU:g}")):
        se = np.array([r["cont"][sk] for r in rs]); d[key] = add("C", c, lab, summ(kc - q * se, kc + q * se, DT, kc), tr_, ref["width"])
    pt = np.array([r["point"] for r in rs])
    d["pt"] = summ(pt, pt, DT, pt); d["cont"] = summ(kc, kc, DT, kc); d["clD"] = ref
    d["tau_cov"] = [float(np.mean(np.abs(kc - DT) <= q * np.array([r["cont"][f"se_marg_{t:g}"] for r in rs]))) for t in TAUS]
    d["tau_ratio"] = [float(np.median(np.array([r["cont"][f"se_marg_{t:g}"] for r in rs]) / np.array([r["cl_se"] for r in rs]))) for t in TAUS]
    d["n_neg_rel"] = None
    d["t_cl"] = tcl; d["t_route"] = tr_; d["rs"] = rs
    C[c] = d

# ablation (R2.1): C3 data
CA = sorted(jl("bc_CA.jsonl"), key=lambda r: r["rep"])
ABL = {}
if CA and "C3" in C:
    for v in ("H40", "col1024"):
        k = np.array([r[v]["k"] for r in CA]); pt_ = np.array([r[v]["point"] for r in CA])
        ABL[v] = dict(bias=float(k.mean() - DT), se_bias=float(k.std(ddof=1) / np.sqrt(len(k))), R=len(k),
                      point_bias=float(pt_.mean() - DT), sec=float(np.mean([r[v]["sec"] for r in CA])))

# ======================================================================= macros
def cov_macros(prefix, s):
    mac(prefix, f2(s["cov"])); mac(prefix + "L", f2(s["lo"])); mac(prefix + "U", f2(s["hi"]))


for c, tag in (("H", "Lo"), ("N", "Hi")):
    a = A[c]
    for key, mname in (("classical_wald", "ClW"), ("deep_ens8", "Deep"), ("pairs_boot8", "PbE"), ("pairs_boot32", "PbTT"),
                       ("resid_boot32", "Res"), ("lap1c", "LapC"), ("lap1m", "LapM"), ("contc", "ContC"), ("contm", "ContM")):
        if key in a:
            cov_macros("cov" + mname + tag, a[key])
            mac("w" + mname + tag, f"{a[key]['width']:.3f}" if a[key]["width"] >= 1e-3 else f"{a[key]['width']:.1e}")
            mac("r" + mname + tag, f2(a[key]["ratio"]))
    mac("tCl" + tag, f2(a["classical_wald"]["sec"]))
    mac("rmsePt" + tag, f"{a['point_rmse']:.4f}"); mac("rmseCl" + tag, f"{a['classical_wald']['rmse']:.4f}")
    mac("rmsPinn" + tag, f"{a['res_pinn']:.3f}"); mac("rmsCl" + tag, f"{a['res_cl']:.3f}"); mac("rmsRatio" + tag, f2(a["res_pinn"] / a["res_cl"]))
    if "contm" in a:
        mac("wrongCont" + tag, str(a["cont_wrong"])); mac("rmseCont" + tag, f"{a['cont_rmse']:.4f}"); mac("rmsCont" + tag, f"{a['cont_res']:.3f}")
        mac("tRecipe" + tag, f"{a['contm']['sec']:.1f}"); mac("ratioRecipe" + tag, f"{a['contm']['sec'] / a['classical_wald']['sec']:.0f}")
        mac("wLapTrue" + tag, f"{a['lap1m_truesig_width']:.3f}")
        mac("tauCovMin" + tag, f2(min(a["tau_cov"]))); mac("tauCovMax" + tag, f2(max(a["tau_cov"])))
    if "pairs_boot32" in a:
        mac("tPbTT" + tag, f"{a['pairs_boot32']['sec']:.0f}"); mac("ratioPbTT" + tag, f"{a['pairs_boot32']['sec'] / a['classical_wald']['sec']:.0f}")
if "pinn_sigma_aware_rmse" in A["H"]:
    mac("rmseSaLo", f"{A['H']['pinn_sigma_aware_rmse']:.4f}")

if B:
    for c, tag in (("B8", "E"), ("B32", "TT")):
        if c not in B:
            continue
        b = B[c]
        mac("BCls" + tag, f2(b["cl_s"]["cov"])); mac("BDeeps" + tag, f2(b["deep8_s"]["cov"])); mac("BPbs" + tag, f2(b["pairs8_s"]["cov"]))
        mac("BwDeeps" + tag, f"{b['deep8_s']['width']:.1e}"); mac("BwCla" + tag, f2(b["cl_a"]["width"]))
        mac("BwDeepa" + tag, f2(b["deep8_a"]["width"])); mac("BwPba" + tag, f2(b["pairs8_a"]["width"]))
        mac("BDeepa" + tag, f2(b["deep8_a"]["cov"])); mac("BPba" + tag, f2(b["pairs8_a"]["cov"]))
    allm = np.concatenate([B[c][f"deep8_{p}means"] for c in B for p in ("a", "b")])
    mac("BmeanLo", f2(np.percentile(allm, 5))); mac("BmeanHi", f2(np.percentile(allm, 95)))

for c, tag in (("C3", "Sp"), ("C6", "De")):
    if c not in C:
        continue
    d = C[c]
    for key, mname in (("cl", "ClW"), ("deep8", "Deep"), ("pairs8", "Pb"), ("contc", "LapC"), ("contm", "LapM")):
        cov_macros("C" + mname + tag, d[key]); mac("Cw" + mname + tag, f"{d[key]['width']:.4f}"); mac("Cr" + mname + tag, f2(d[key]["ratio"]))
    mac("CtCl" + tag, f2(d["t_cl"])); mac("CratioRecipe" + tag, f"{d['t_route'] / d['t_cl']:.0f}")
    mac("CbiasCont" + tag, f"{d['cont']['bias']:.4f}"); mac("CbiaszCont" + tag, f2(abs(d["cont"]["bias"]) / d["clD"]["sd"]))
    mac("CbiasPt" + tag, f"{d['pt']['bias']:.4f}")
    mac("CtauCovMin" + tag, f2(min(d["tau_cov"]))); mac("CtauCovMax" + tag, f2(max(d["tau_cov"])))
for v, tag in (("H40", "Hf"), ("col1024", "Col")):
    if v in ABL:
        mac("Abias" + tag, f"{ABL[v]['bias']:.4f}"); mac("Abiasz" + tag, f2(abs(ABL[v]["bias"]) / C["C3"]["clD"]["sd"]))
        mac("AbiasSE" + tag, f"{ABL[v]['se_bias']:.4f}")

# cost ratios used in the abstract
if "contm" in A["H"] and "pairs_boot32" in A["N"]:
    mac("ratioAmin", str(min(int(M["ratioRecipeLo"]), int(M["ratioRecipeHi"]))))
    mac("ratioAmax", str(max(int(M.get("ratioPbTTLo", 0)), int(M["ratioPbTTHi"]))))
if C:
    rr = [int(M["CratioRecipe" + t]) for t in ("Sp", "De") if "CratioRecipe" + t in M]
    mac("ratioCmin", str(min(rr))); mac("ratioCmax", str(max(rr)))

with open(os.path.join(PAP, "numbers.tex"), "w") as fh:
    for k, v in sorted(M.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
pd.DataFrame([{k: v for k, v in r.items()} for r in rows]).to_csv(os.path.join(RES, "summary_paper.csv"), index=False)


# ======================================================================= tables
def cell(s):
    return f"{s['cov']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def ratio(s):
    return f"{s['ratio']:.2f}" if s["ratio"] >= 0.01 else f"{s['ratio']:.0e}".replace("e-0", "e-")


order = [("classical_wald", "Classical Wald"), ("classical_profile", "Classical profile"), ("deep_ens8", "Deep ensemble ($M{=}8$)"),
         ("pairs_boot8", "Pairs bootstrap ($M{=}8$)"), ("pairs_boot32", "Pairs bootstrap ($M{=}32$)"),
         ("resid_boot32", "Residual bootstrap ($M{=}32$)"), ("lap1c", "Laplace cond., $w_p{=}1$"), ("lap1m", "Laplace marg., $w_p{=}1$"),
         ("contc", "Cont.\\ + Laplace cond."), ("contm", "Cont.\\ + Laplace marg.")]
with open(os.path.join(PAP, "tab_A.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{$\\sigma=0.05$} & \\multicolumn{3}{c}{$\\sigma=0.10$}\\\\\n"
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMethod & Coverage [CI] & W/W$_\\mathrm{cl}$ & s & Coverage [CI] & W/W$_\\mathrm{cl}$ & s\\\\\n\\midrule\n")
    for key, lab in order:
        parts = []
        for c in ("H", "N"):
            s = A[c].get(key)
            parts += [cell(s), ratio(s), f"{s['sec']:.1f}"] if s else ["--", "--", "--"]
        fh.write(lab + " & " + " & ".join(parts) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

if B:
    with open(os.path.join(PAP, "tab_B.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{$a+b$} & \\multicolumn{2}{c}{$a$}\\\\\n"
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nMethod, $n$ & Cov. & Width & Cov. & Width\\\\\n\\midrule\n")
        for c, nn in (("B8", 8), ("B32", 32)):
            if c not in B:
                continue
            b = B[c]
            fh.write(f"Classical profile, {nn} & {b['cl_s']['cov']:.2f} & {b['cl_s']['width']:.3f} & {b['cl_a']['cov']:.2f} & {b['cl_a']['width']:.2f}\\\\\n")
            fh.write(f"Deep ensemble, {nn} & {b['deep8_s']['cov']:.2f} & {b['deep8_s']['width']:.1e} & {b['deep8_a']['cov']:.2f} & {b['deep8_a']['width']:.2f}\\\\\n")
            fh.write(f"Pairs bootstrap, {nn} & {b['pairs8_s']['cov']:.2f} & {b['pairs8_s']['width']:.3f} & {b['pairs8_a']['cov']:.2f} & {b['pairs8_a']['width']:.2f}\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

if C:
    with open(os.path.join(PAP, "tab_C.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{$3{\\times}3$} & \\multicolumn{2}{c}{$6{\\times}6$}\\\\\n"
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nMethod & Coverage [CI] & W/W$_\\mathrm{cl}$ & Coverage [CI] & W/W$_\\mathrm{cl}$\\\\\n\\midrule\n")
        for key, lab in (("cl", "Classical Wald"), ("clp", "Classical profile"), ("deep8", "Deep ensemble ($M{=}8$)"), ("pairs8", "Pairs bootstrap ($M{=}8$)"),
                         ("contc", "Cont.\\ + Laplace cond."), ("contm", "Cont.\\ + Laplace marg.")):
            parts = []
            for c in ("C3", "C6"):
                s = C.get(c, {}).get(key)
                parts += [cell(s), ratio(s)] if s else ["--", "--"]
            fh.write(lab + " & " + " & ".join(parts) + "\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

if ABL:
    with open(os.path.join(PAP, "tab_abl.tex"), "w") as fh:
        sd = C["C3"]["clD"]["sd"]; rs3 = C["C3"]["rs"]; k3 = np.array([r["cont"]["k"] for r in rs3])
        fh.write("\\begin{tabular}{lcc}\n\\toprule\nPINN ($3{\\times}3$ sensors, $R{=}50$) & Bias after cont.\\ (s.d.) & Bias at $w_p{=}1$\\\\\n\\midrule\n")
        fh.write(f"$2{{\\times}}20$, 256 coll. & {k3.mean() - DT:+.4f} ({abs(k3.mean() - DT) / sd:.2f}) & {C['C3']['pt']['bias']:+.4f}\\\\\n")
        for v, lab in (("H40", "$2{\\times}40$, 256 coll."), ("col1024", "$2{\\times}20$, 1024 coll.")):
            a = ABL[v]
            pb_ = 0.0 if abs(a['point_bias']) < 5e-5 else a['point_bias']
            fh.write(f"{lab} & {a['bias']:+.4f} ({abs(a['bias']) / sd:.2f}) & {pb_:+.4f}\\\\\n")
        fh.write(f"\\midrule\nStd.\\ error of a bias & \\multicolumn{{2}}{{c}}{{$\\approx${k3.std(ddof=1) / np.sqrt(len(k3)):.4f}}}\\\\\n\\bottomrule\n\\end{{tabular}}\n")


# ======================================================================= point-estimate table (added for 6-page version)
pt_rows = []
for c, lab in (("H", "A, $\\sigma{=}0.05$"), ("N", "A, $\\sigma{=}0.10$")):
    df = pd.read_csv(os.path.join(RES, f"{c}_rows.csv"))
    names = [("classical_wald", "Classical LS"), ("pinn_point", "PINN ($w_p{=}1$)"), ("pinn_sigma_aware", "PINN ($w_d{=}1/\\sigma^2$)"),
             ("pairs_boot8", "Pairs boot.\\ mean ($M{=}8$)"), ("resid_boot32", "Resid.\\ boot.\\ mean ($M{=}32$)")]
    for key, nm in names:
        x = df[df.method == key].k_hat
        if len(x):
            pt_rows.append((lab, nm, float(np.sqrt(np.mean((x - K) ** 2))), float(x.mean() - K)))
    if "L" in A[c]:
        kc_ = np.array([r["cont"]["k"] for r in A[c]["L"]])
        pt_rows.append((lab, "PINN, continuation", float(np.sqrt(np.mean((kc_ - K) ** 2))), float(kc_.mean() - K)))
for c, m in (("C3", 3), ("C6", 6)):
    if c in C:
        rs = C[c]["rs"]; lab = f"C, ${m}{{\\times}}{m}$"
        for nm, v in (("Classical LS", [r["cl_D"] for r in rs]), ("PINN ($w_p{=}1$)", [r["point"] for r in rs]),
                      ("PINN, continuation", [r["cont"]["k"] for r in rs]), ("Pairs boot.\\ mean ($M{=}8$)", [r["pairs8"][0] for r in rs])):
            v = np.asarray(v); pt_rows.append((lab, nm, float(np.sqrt(np.mean((v - DT) ** 2))), float(v.mean() - DT)))
with open(os.path.join(PAP, "tab_point.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llcc}\n\\toprule\nSetting & Estimator & RMSE & Bias\\\\\n\\midrule\n")
    prev = None
    for lab, nm, rmse, bias in pt_rows:
        if prev is not None and lab != prev:
            fh.write("\\addlinespace\n")
        b_ = 0.0 if abs(bias) < 5e-5 else bias
        fh.write(f"{lab if lab != prev else ''} & {nm} & {rmse:.4f} & {b_:+.4f}\\\\\n"); prev = lab
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ======================================================================= calibration at several levels (R1.5)
LEVELS = [0.68, 0.90, 0.95, 0.99]
cal_rows = []
def cal_wald(lo, hi, est, truth, n):
    se = (np.asarray(hi) - np.asarray(lo)) / (2 * tq(n)); e = np.abs(np.asarray(est) - truth)
    return [float(np.mean(e <= tq(n, L) * se)) for L in LEVELS]
for c, lab in (("H", "A, $\\sigma{=}0.05$"), ("N", "A, $\\sigma{=}0.10$")):
    df = pd.read_csv(os.path.join(RES, f"{c}_rows.csv")); w = df[df.method == "classical_wald"].sort_values("rep")
    cal_rows.append((lab, "Classical Wald", cal_wald(w.lo, w.hi, w.k_hat, K, 8)))
    if "L" in A[c]:
        L = A[c]["L"]; k = np.array([r["cont"]["k"] for r in L]); se = np.array([r["cont"][f"se_marg_{TAU:g}"] for r in L])
        cal_rows.append((lab, "Cont.\\ + Laplace marg.", [float(np.mean(np.abs(k - K) <= tq(8, Lv) * se)) for Lv in LEVELS]))
for c, m in (("C3", 3), ("C6", 6)):
    if c in C:
        rs = C[c]["rs"]; n = m * m; lab = f"C, ${m}{{\\times}}{m}$"
        e = np.abs(np.array([r["cl_D"] for r in rs]) - DT); se = np.array([r["cl_se"] for r in rs])
        cal_rows.append((lab, "Classical Wald", [float(np.mean(e <= tq(n, Lv) * se)) for Lv in LEVELS]))
        k = np.array([r["cont"]["k"] for r in rs]); se = np.array([r["cont"][f"se_marg_{TAU:g}"] for r in rs])
        cal_rows.append((lab, "Cont.\\ + Laplace marg.", [float(np.mean(np.abs(k - DT) <= tq(n, Lv) * se)) for Lv in LEVELS]))
with open(os.path.join(PAP, "tab_cal.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llcccc}\n\\toprule\nSetting & Interval & 0.68 & 0.90 & 0.95 & 0.99\\\\\n\\midrule\n")
    for lab, meth, v in cal_rows:
        fh.write(f"{lab} & {meth} & " + " & ".join(f"{x:.2f}" for x in v) + "\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ======================================================================= figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})  # TrueType: IEEE PDF eXpress rejects Type 3
INK, MUTED, BAD, GOOD = "#222222", "#888888", "#c0392b", "#2f6f9f"

# Fig 1: coverage (with Wilson CI) and width ratio, problems A and C
panels = [("A, $\\sigma{=}0.05$", A["H"]), ("A, $\\sigma{=}0.10$", A["N"])] + [(f"C, ${m}{{\\times}}{m}$", C[c]) for c, m in (("C3", 3), ("C6", 6)) if c in C]
labels = {"classical_wald": "Classical Wald", "cl": "Classical Wald", "deep_ens8": "Deep ens. 8", "deep8": "Deep ens. 8",
          "pairs_boot8": "Pairs boot. 8", "pairs8": "Pairs boot. 8", "pairs_boot32": "Pairs boot. 32",
          "resid_boot32": "Resid. boot. 32", "lap1m": "Laplace marg. $w_p{=}1$", "contc": "Cont. + Lap. cond.", "contm": "Cont. + Lap. marg."}
fig, axes = plt.subplots(2, len(panels), figsize=(7.16, 4.0), sharey="row")
for j, (title, d) in enumerate(panels):
    keys = [k for k in labels if k in d and isinstance(d[k], dict) and "cov" in d[k]]
    y = np.arange(len(keys))
    for i, k in enumerate(keys):
        s = d[k]; ok = s["lo"] <= 0.95 <= s["hi"]
        axes[0, j].errorbar(i, s["cov"], yerr=[[max(0, s["cov"] - s["lo"])], [max(0, s["hi"] - s["cov"])]], fmt="o", ms=3.5,
                            color=GOOD if ok else BAD, ecolor=MUTED, capsize=1.5)
        axes[1, j].bar(i, max(s["ratio"], 1e-4), color=GOOD if ok else BAD, width=0.6)
    axes[0, j].axhline(0.95, ls="--", lw=0.8, color=INK); axes[0, j].set_title(title)
    axes[1, j].axhline(1.0, ls="--", lw=0.8, color=INK); axes[1, j].set_yscale("log")
    for ax in axes[:, j]:
        ax.set_xticks(y); ax.set_xticklabels([])
    axes[1, j].set_xticklabels([labels[k] for k in keys], rotation=60, ha="right", fontsize=7.5)
axes[0, 0].set_ylabel("Coverage of truth"); axes[1, 0].set_ylabel("Width / classical width")
axes[0, 0].set_ylim(-0.05, 1.05)
fig.tight_layout(); fig.savefig(os.path.join(PAP, "fig_coverage.pdf")); fig.savefig(os.path.join(RES, "fig_coverage.png"), dpi=200)

# Fig 2: mechanisms: (a) residual RMS; (b) data RMS vs k_hat for cold-start w_p=100
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.0))
fitsH = jl("H_point_fits.jsonl")
import pinn
pres = []
for rec in fitsH:
    xo, yo, ph_ = (np.array(rec[k]) for k in ("xo", "yo", "p_hat"))
    _, e = pinn.InverseProblem(xo, yo).parts(ph_); pres.append(np.sqrt(np.mean(e ** 2)))
clr = list(json.load(open(os.path.join(RES, "classical_resrms_H.json"))).values())
ax[0].hist(clr, bins=15, alpha=0.7, color=MUTED, label="classical"); ax[0].hist(pres, bins=15, alpha=0.8, color=BAD, label="PINN")
ax[0].axvline(0.05, ls=":", color=INK); ax[0].set_xlabel("residual RMS"); ax[0].legend(frameon=False, fontsize=7.5); ax[0].set_title("(a)")
if len(ph):
    bad = ph.data_rms > 0.2
    ax[1].scatter(ph.k_hat[~bad], ph.data_rms[~bad], s=6, color=GOOD)
    ax[1].scatter(ph.k_hat[bad], ph.data_rms[bad], s=6, color=BAD)
    ax[1].axhline(float(M["chiThr"]), ls="--", lw=0.8, color=INK); ax[1].set_yscale("log")
    ax[1].set_xlabel("$\\hat k$"); ax[1].set_ylabel("data RMS"); ax[1].set_title("(b)")
fig.tight_layout(); fig.savefig(os.path.join(PAP, "fig_mechanisms.pdf"))

# Fig 3: coverage of the continuation + marginal Laplace interval vs eigenvalue cutoff
fig, ax = plt.subplots(figsize=(3.5, 2.2))
series = [("A, $\\sigma{=}0.05$", A["H"].get("tau_cov")), ("A, $\\sigma{=}0.10$", A["N"].get("tau_cov"))]
series += [(f"C, ${m}{{\\times}}{m}$", C[c]["tau_cov"]) for c, m in (("C3", 3), ("C6", 6)) if c in C]
mk = ["o", "s", "^", "v", "D", "x"]
for i, (lab, cv) in enumerate(series):
    if cv:
        ax.plot(TAUS, cv, marker=mk[i % len(mk)], ms=3, lw=1, label=lab)
ax.set_xscale("log"); ax.invert_xaxis(); ax.axhline(0.95, ls="--", lw=0.8, color=INK)
ax.set_xlabel("eigenvalue cutoff $\\tau$ (relative)"); ax.set_ylabel("coverage"); ax.legend(frameon=False, fontsize=7.5, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(PAP, "fig_tau.pdf"))

# Fig 4: (a) Problem B ensemble members in the (a, b) plane; (b) tolerance sweep
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.0))
rsB = jl("bc_B8.jsonl")
if rsB:
    raw = np.array([m for r in rsB for m in r["deep8"]["raw"]])
    ax[0].scatter(raw[:, 0], raw[:, 1], s=4, color=BAD, alpha=0.5, label="ensemble members")
    gg = np.linspace(0, 1.5, 10); ax[0].plot(gg, 1.5 - gg, ls="--", lw=0.8, color=INK, label="$a+b=1.5$")
    ax[0].plot([0.5], [1.0], marker="*", ms=8, color=GOOD, ls="none", label="truth")
    ax[0].set_xlabel("$\\hat a$"); ax[0].set_ylabel("$\\hat b$"); ax[0].set_title("(a)"); ax[0].legend(frameon=False, fontsize=7, loc="upper right")
if tol:
    wcl = A["H"]["classical_wald"]["width"]
    labs = [("loose", "$10^{-5}$"), ("mid", "$10^{-8}$"), ("tight", "$10^{-11}$")]
    ww = [np.median([r[n][2] - r[n][1] for r in tol]) for n, _ in labs]
    ax[1].bar(range(3), ww, color=BAD, width=0.6); ax[1].axhline(wcl, ls="--", lw=0.8, color=INK)
    ax[1].text(0.0, wcl * 1.3, "classical width", fontsize=7)
    ax[1].set_yscale("log"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([l for _, l in labs])
    ax[1].set_xlabel("L-BFGS $g_\\mathrm{tol}$"); ax[1].set_ylabel("ensemble width"); ax[1].set_title("(b)")
fig.tight_layout(); fig.savefig(os.path.join(PAP, "fig_extra.pdf"))

print(f"{len(M)} macros; tables and figures written to {PAP}")
