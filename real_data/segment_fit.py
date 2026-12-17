"""Common-lambda exponential fit with a free level in each segment (a level step at every documented outage / setting change).

    y(t) = A_s exp(-lam t)   for t in segment s,   one lam for the whole record.

A_s are profiled out in closed form, lam by 1-D minimisation; Wald interval uses t_{n-S-1}.
Segment boundaries are NOT fitted: they are fixed from the Goddard et al. (2020) data descriptor (DOI 10.1016/j.dib.2020.105828)
or from the gaps in the daily files, before looking at any estimate.

Usage: python segment_fit.py      -> writes segment_fit.json next to this file
"""
import sys, json, numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from scipy import stats
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'tl204'), str(HERE / 'sr90'), str(HERE / 'mn54'), str(HERE / 'common')]
import problem_d as TL, problem_sr as SR, problem_mn as MN

EPOCH = datetime(1970, 1, 1)
def epoch_days(dt): return (dt - EPOCH).total_seconds() / 86400.0


def seg_fit(t, y, bounds, level=0.95):
    """bounds: sorted t-values (years) at which a new level starts."""
    sid = np.searchsorted(np.asarray(bounds), t, side='right')
    segs = np.unique(sid); S = len(segs); n = len(t)
    def levels(l):
        e = np.exp(-l * t); A = np.zeros(S)
        for i, s in enumerate(segs):
            m = sid == s; A[i] = np.sum(e[m] * y[m]) / np.sum(e[m] ** 2)
        return A, e
    def sse(l):
        A, e = levels(l); return float(sum(np.sum((y[sid == s] - A[i] * e[sid == s]) ** 2) for i, s in enumerate(segs)))
    r = minimize_scalar(sse, bounds=(-0.5, 5.0), method='bounded', options={'xatol': 1e-12})
    lam = r.x; A, e = levels(lam); smin = r.fun
    J = np.zeros((n, S + 1))
    for i, s in enumerate(segs):
        m = sid == s; J[m, i] = e[m]; J[m, S] = -A[i] * t[m] * e[m]
    s2 = smin / (n - S - 1); cov = np.linalg.inv(J.T @ J) * s2; se = float(np.sqrt(cov[S, S]))
    tq = stats.t.ppf(0.5 + level / 2, n - S - 1)
    # level steps between consecutive segments, both fits extrapolated to the boundary
    steps = []
    for i in range(S - 1):
        b = bounds[i]; steps.append(float(A[i + 1] / A[i] - 1))
    return dict(lam=float(lam), se=se, wald=(float(lam - tq * se), float(lam + tq * se)), S=S, n=n,
                n_per_seg=[int(np.sum(sid == s)) for s in segs], steps_pct=[100 * x for x in steps], sse=float(smin), s2=float(s2))


def gaps(tm, min_gap=1.5):
    d = np.diff(tm); return [(float(tm[i]), float(tm[i + 1])) for i in np.where(d > min_gap)[0]]


def run():
    out = {}
    # ---- Tl-204: boundaries at the middle of each gap in the daily file (documented outages Dec 27-29 2015, Jan 19-20 2016, Feb 1-17 2016)
    t, y, n, sd = TL.load()
    tm = t * TL.YEAR + TL.T0_DAY
    g = gaps(tm); b = [((a + c) / 2 - TL.T0_DAY) / TL.YEAR for a, c in g]
    out['tl204'] = dict(gaps_epoch_days=g, gap_dates=[[(EPOCH + timedelta(days=a)).strftime('%Y-%m-%d %H:%M'), (EPOCH + timedelta(days=c)).strftime('%Y-%m-%d %H:%M')] for a, c in g],
                        single=TL.classical_fit(t, y)['lam'], lam_ref=TL.LAM_REF, seg=seg_fit(t, y, b))
    # ---- Sr-90: one outage Dec 27-29 2015; t0 = first record 2015-03-29 14:35:54 (tm = days since t0)
    t, y, n, sd = SR.load()
    t0 = datetime(2015, 3, 29, 14, 35, 54)
    b = [((datetime(2015, 12, 28, 12, 0, 0) - t0).total_seconds() / 86400) / SR.YEAR]
    out['sr90'] = dict(single=SR.classical_fit(t, y)['lam'], lam_ref=SR.LAM_REF, seg=seg_fit(t, y, b))
    # ---- Mn-54: flat-top setting changed 3 May 2015 10:49:18 (data descriptor); t0 = first spectrum 2014-11-30 13:56:04
    t, y, n, sd = MN.load()
    t0 = datetime(2014, 11, 30, 13, 56, 4)
    bm = ((datetime(2015, 5, 3, 10, 49, 18) - t0).total_seconds() / 86400) / MN.YEAR
    out['mn54'] = dict(single=MN.classical_fit(t, y)['lam'], lam_ref=MN.LAM_REF, flat_top_change_day=bm * MN.YEAR, seg=seg_fit(t, y, [bm]))
    return out


if __name__ == '__main__':
    o = run()
    for k, v in o.items():
        s = v['seg']; ok = s['wald'][0] <= v['lam_ref'] <= s['wald'][1]
        print('%-6s single lam %.5f | segmented lam %.5f se %.5f 95%% (%.5f, %.5f) | ref %.5f inside: %s | S=%d steps%% %s'
              % (k, v['single'], s['lam'], s['se'], s['wald'][0], s['wald'][1], v['lam_ref'], ok, s['S'], ['%.2f' % x for x in s['steps_pct']]))
    if 'tl204' in o: print('Tl gaps:', o['tl204']['gap_dates'])
    json.dump(o, open(HERE / 'segment_fit.json', 'w'), indent=1)
