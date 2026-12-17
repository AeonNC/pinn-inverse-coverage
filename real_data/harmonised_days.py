"""Sensitivity: one day-selection rule for every record: keep a day only if it holds >= 75% of its nominal number of intervals
(72 x 20 min for Tl-204/Sr-90 GM; 48 x 30 min for NaI spectra). Main analysis is unchanged; this is a check.
Compare with the rule each record used: Tl-204 all days, Sr-90 >=36 of 72, Mn-54 peak all 518 days, Co-60 peak all 548 days."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import windows as W, windows2 as W2, c14_env_analysis as CE
R = W.records(extra=True)
def raw(path):
    r = np.array([[float(v) for v in q.split(',')] for q in open(path).read().strip().split(';')]); return r
out = {}
def nval(name):
    if name == 'tl204': r = raw(HERE/'tl204'/'daily_raw.txt'); return r[:,1], 72
    if name == 'sr90': r = raw(HERE/'sr90'/'daily_sr90.txt'); return r[:,1], 72
    if name == 'co60_peak': r = raw(HERE/'co60'/'daily_co60_peakfit.txt'); return r[:,1], 48
    if name == 'mn54_peak': r = raw(HERE/'mn54'/'daily_mn54_peakfit.txt'); return r[:,1], 48
for name in ['tl204', 'sr90', 'co60_peak', 'mn54_peak']:
    t, y, mod, YEAR, t0, ev = R[name]; n, nom = nval(name)
    lam_ref, sd = W2.ref(name, 'primary')
    base = CE.exp_fit(t, y)
    print(name, 'records', len(t), 'rows', len(n), 'n range', n.min(), n.max())
    out[name] = dict(n_main=len(t), lam_main=base['lam'], z_main=(base['lam']-lam_ref)/np.hypot(base['se_hac'], sd))
    if len(n) != len(t):   # series already filtered (Sr-90): align by rule on raw table
        k = n >= 36; keep = (n[k] / nom) >= 0.75
        # raw days kept by main rule are n>=36; harmonised subset of those:
        idx = np.where(keep)[0]
    else:
        idx = np.where(n / nom >= 0.75)[0]
    t2, y2 = t[idx], y[idx]; f = CE.exp_fit(t2, y2)
    out[name].update(n_harm=int(len(t2)), lam_harm=f['lam'], z_harm=float((f['lam']-lam_ref)/np.hypot(f['se_hac'], sd)),
                     diff_main_pct=100*(base['lam']/lam_ref-1), diff_harm_pct=100*(f['lam']/lam_ref-1))
    print(' ', {k: round(v, 5) if isinstance(v, float) else v for k, v in out[name].items()})
json.dump(out, open(HERE / 'harmonised_days.json', 'w'), indent=1)
