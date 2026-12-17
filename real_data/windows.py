"""Windowed coverage on real records (protocol: PROTOCOL_real_only.md).

For each record variant and each window length L (days): cut the record into non-overlapping windows of L days starting at the first day,
keep windows with >= 0.8 L daily values, fit y = A exp(-lam t) in each window and test whether the independent reference lam_ref lies in the 95% interval.
Methods: 'wald' (t_{n-2}), 'profile' (F), 'seg' (Wald with a free level at every documented event inside the window, only if >= 10 days on each side).
Nothing is dropped inside a window; the day rules of each record's loader apply unchanged.

Usage: python windows.py            -> windows.json
"""
import sys, json, numpy as np
from pathlib import Path
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / d) for d in ('tl204', 'sr90', 'mn54', 'co60', 'common')] + [str(HERE)]
import problem_d as TL, problem_sr as SR, problem_mn as MN, problem_co as CO
from segment_fit import seg_fit

LS = (60, 120, 180)
EVENTS = json.load(open(HERE / 'events.json'))       # event times in days after the record's own day-0 convention


def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def records(extra=False):
    out = {}
    t, y, n, sd = TL.load(); out['tl204'] = (t, y, TL, TL.YEAR, TL.T0_DAY, EVENTS['tl204'])
    t, y, n, sd = SR.load(); out['sr90'] = (t, y, SR, SR.YEAR, 0.0, EVENTS['sr90'])
    t, y, n, sd = MN.load(); out['mn54_fixed'] = (t, y, MN, MN.YEAR, 0.0, EVENTS['mn54'])
    tm = MN.load(str(HERE / 'mn54' / 'daily_mn54_tracked.txt')) if (HERE / 'mn54' / 'daily_mn54_tracked.txt').exists() else None
    if tm is not None: out['mn54_tracked'] = (tm[0], tm[1], MN, MN.YEAR, 0.0, EVENTS['mn54'])
    t, y, n, sd = CO.load(); out['co60_tracked'] = (t, y, CO, CO.YEAR, 0.0, EVENTS['co60'])
    t, y, n, sd = CO.load(str(HERE / 'co60' / 'daily_co60_fixed.txt')); out['co60_fixed'] = (t, y, CO, CO.YEAR, 0.0, EVENTS['co60'])
    if extra:    # peak-area series of the NaI spectra (second pass); events: only those supported by the fitted line positions / rates
        import numpy as _np
        YEAR_ = CO.YEAR
        r = _np.array([[float(v) for v in q.split(',')] for q in open(HERE / 'co60' / 'daily_co60_peakfit.txt').read().strip().split(';')])
        out['co60_peak'] = (r[:, 3] / YEAR_, (r[:, 4] + r[:, 5]) / (1800.0 * r[:, 1]), CO, YEAR_, 0.0, [])
        r = _np.array([[float(v) for v in q.split(',')] for q in open(HERE / 'mn54' / 'daily_mn54_peakfit.txt').read().strip().split(';')])
        out['mn54_peak'] = (r[:, 4] / MN.YEAR, r[:, 5] / (1800.0 * r[:, 1]), MN, MN.YEAR, 0.0, [EVENTS['mn54'][0]])
    return out


def window_fits(t, y, mod, year, t0, events, L):
    d = (t * year + t0)                      # days in the record's own convention
    first = d.min(); res = []
    nwin = int((d.max() - first) // L) + 1
    for w in range(nwin):
        m = (d >= first + w * L) & (d < first + (w + 1) * L)
        if m.sum() < 0.8 * L: continue
        tw, yw = t[m], y[m]
        f = mod.classical_fit(tw, yw)
        rec = dict(w=w, n=int(m.sum()), lam=float(f['lam']), se=float(f['se']), wald=[float(v) for v in f['wald']], profile=[float(v) for v in f['profile']])
        ev = [e for e in events if d[m].min() + 10 < e < d[m].max() - 10]
        if ev:
            s = seg_fit(tw, yw, [(e - t0) / year for e in ev]); rec['seg'] = dict(lam=s['lam'], se=s['se'], wald=s['wald'], S=s['S'])
        else:
            rec['seg'] = dict(lam=rec['lam'], se=rec['se'], wald=rec['wald'], S=1)
        res.append(rec)
    return res


def summarise(res, lam_ref):
    out = {}
    for meth, get in (('wald', lambda r: r['wald']), ('profile', lambda r: r['profile']), ('seg', lambda r: r['seg']['wald'])):
        k = sum(1 for r in res if get(r)[0] <= lam_ref <= get(r)[1]); n = len(res)
        out[meth] = dict(k=k, n=n, cover=(k / n if n else None), wilson=wilson(k, n), median_width=float(np.median([get(r)[1] - get(r)[0] for r in res])) if n else None)
    z = [(r['lam'] - lam_ref) / r['se'] for r in res]
    out['z_mean'] = float(np.mean(z)) if z else None; out['z_sd'] = float(np.std(z, ddof=1)) if len(z) > 1 else None
    out['rel_bias_pct'] = float(100 * np.mean([(r['lam'] - lam_ref) / lam_ref for r in res])) if res else None
    return out


if __name__ == '__main__':
    R = records(); out = {}
    for name, (t, y, mod, year, t0, ev) in R.items():
        out[name] = dict(lam_ref=float(mod.LAM_REF))
        for L in LS:
            res = window_fits(t, y, mod, year, t0, ev, L)
            out[name][str(L)] = dict(windows=res, summary=summarise(res, mod.LAM_REF))
            s = out[name][str(L)]['summary']
            print('%-13s L=%3d  windows %2d | wald %s %s | profile %s | seg %s | z mean %s sd %s | bias %s%%' % (
                name, L, s['wald']['n'], '%d/%d' % (s['wald']['k'], s['wald']['n']), ['%.2f' % x for x in s['wald']['wilson']],
                '%d/%d' % (s['profile']['k'], s['profile']['n']), '%d/%d' % (s['seg']['k'], s['seg']['n']),
                '%.2f' % s['z_mean'] if s['z_mean'] is not None else '-', '%.2f' % s['z_sd'] if s['z_sd'] is not None else '-',
                '%.1f' % s['rel_bias_pct'] if s['rel_bias_pct'] is not None else '-'))
    json.dump(out, open(HERE / 'windows.json', 'w'), indent=1)
