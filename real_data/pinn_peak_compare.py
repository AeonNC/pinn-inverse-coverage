"""PINN 60-d windows: ROI series (earlier) vs peak-area series. Coverage of the DDEP reference by 95% intervals (reference sd added in quadrature for the Gaussian-type ones)."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import windows2 as W2
out = {}
for rec in ['co60_tracked', 'co60_fixed', 'co60_peak', 'mn54_tracked', 'mn54_fixed', 'mn54_peak']:
    d = json.load(open(HERE / ('window_pinn2_%s_60.json' % rec))); lam, sd = W2.ref(rec, 'primary'); N = len(d)
    pt = np.array([w['point'] for w in d]); rel = 100 * (pt / lam - 1)
    def cov(lo, hi): return int(sum(l <= lam <= h for l, h in zip(lo, hi)))
    ens = np.array([w['deep8']['sd'] for w in d]); bp = [w['blockpairs']['interval'] for w in d]
    sec = np.array([w['lap']['se_cond'] for w in d]); sem = np.array([w['lap']['se_marg_1e-08'] for w in d])
    out[rec] = dict(N=N, point_rel_pct_median=float(np.median(rel)), point_rel_pct_min=float(rel.min()), point_rel_pct_max=float(rel.max()),
        cover_deep8=cov(pt - 1.96*np.hypot(ens, sd), pt + 1.96*np.hypot(ens, sd)), cover_bootstrap=cov([b[0] for b in bp], [b[1] for b in bp]),
        cover_lap_cond=cov(pt - 1.96*np.hypot(sec, sd), pt + 1.96*np.hypot(sec, sd)), cover_lap_marg=cov(pt - 1.96*np.hypot(sem, sd), pt + 1.96*np.hypot(sem, sd)),
        median_halfwidth_bootstrap_pct=float(np.median([100*(b[1]-b[0])/2/lam for b in bp])))
    print(rec, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[rec].items()})
json.dump(out, open(HERE / 'pinn_peak_compare.json', 'w'), indent=1)
