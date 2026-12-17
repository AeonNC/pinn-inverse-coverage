"""C-14 no-decay control and environmental covariates (real data only; Goddard et al. 2020, Mendeley Data 10.17632/tfcc3jk869.1).

Inputs (daily files made in the browser from the raw Mendeley files, hashes in MANIFEST.json):
  c14/daily_c14.txt   'day,n,sum_counts,mean_time' (24-h blocks from the first record, 12/11/2014 15:57:54; ~32.8-min intervals)
  env/daily_env.txt   'epochday,n,T_C,RH_pct,P_mbar' (10-min logger, calendar day as written)
  tl204, sr90, mn54 (fixed, tracked), co60 (fixed, tracked) daily files -> same record loaders as windows.py
Part A: C-14 is a pure beta emitter with T1/2 ~ 5.7e3 y (reference value NOT re-fetched for this file; irrelevant at this precision: expected
        change over the 2-y record is 0.024 %).  Any decline fitted to it is a measurement-chain effect.
Part B: relation between the environment and (i) the daily rate after removing the decay with the REFERENCE lambda (low-frequency drift) and
        (ii) its high-pass part (30-day centred running median removed), and (iii) the NaI line centroid (high and low frequency).
        Regression slopes with Newey-West (Bartlett, bandwidth floor(4 (n/100)^(2/9))) standard errors.  Nothing is tuned to a result.
Usage: python c14_env_analysis.py  -> c14_env.json, RESULTS_c14_env.md
"""
import sys, json, numpy as np
from pathlib import Path
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import windows as W
import windows2 as W2

EPOCH_C14 = 16415 + (15 * 3600 + 57 * 60 + 54) / 86400      # first C-14 stop time, epoch day
EPOCH_SR = 16523 + (14 * 3600 + 35 * 60 + 54) / 86400
EPOCH_MN = 16404 + (13 * 3600 + 56 * 60 + 4) / 86400
EPOCH_CO = 16405 + (13 * 3600 + 44 * 60 + 37) / 86400
YEAR = 365.25


def env_daily():
    rows = np.array([[float(v) for v in r.split(',')] for r in open(HERE / 'env' / 'daily_env.txt').read().strip().split(';')])
    return rows[:, 0], rows[:, 1], rows[:, 2:5]          # epoch day, n, (T, RH, P)


def env_at(tepoch, minn=100):
    """daily env interpolated linearly at epoch-day times; NaN where the nearest logged day is > 1.5 d away or the day has < minn readings."""
    d, n, X = env_daily(); keep = n >= minn; d, X = d[keep] + 0.5, X[keep]
    out = np.full((len(tepoch), 3), np.nan)
    for j in range(3):
        out[:, j] = np.interp(tepoch, d, X[:, j])
    idx = np.searchsorted(d, tepoch); idx = np.clip(idx, 1, len(d) - 1)
    dist = np.minimum(np.abs(tepoch - d[idx - 1]), np.abs(d[idx] - tepoch))
    out[dist > 1.5] = np.nan
    return out


def hac(X, r, bw):
    """OLS with Newey-West covariance; X includes the intercept."""
    n, k = X.shape; B = np.linalg.inv(X.T @ X); b = B @ X.T @ r
    e = r - X @ b; S = X * e[:, None]; Om = S.T @ S
    for l in range(1, bw + 1):
        w = 1 - l / (bw + 1); G = S[l:].T @ S[:-l]; Om += w * (G + G.T)
    C = B @ Om @ B * n / (n - k)
    return b, np.sqrt(np.diag(C)), e


def bwidth(n): return int(np.floor(4 * (n / 100.0) ** (2 / 9)))


def runmed(x, w=30):
    out = np.empty_like(x); h = w // 2
    for i in range(len(x)):
        lo, hi = max(0, i - h), min(len(x), i + h + 1); out[i] = np.median(x[lo:hi])
    return out


def regress(y, X, names):
    """y on standardised covariates X (n,3); returns slopes per 1 sd, HAC se, t, R^2 of the joint model and of each single covariate."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1); y, X = y[m], X[m]
    n = len(y); sd = X.std(axis=0, ddof=1); Z = (X - X.mean(axis=0)) / sd
    D = np.column_stack([np.ones(n), Z]); bw = bwidth(n)
    b, se, e = hac(D, y, bw); r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    out = dict(n=int(n), bw=bw, R2_joint=float(r2), joint={}, single={})
    for j, nm in enumerate(names):
        out['joint'][nm] = dict(slope_per_sd=float(b[j + 1]), se=float(se[j + 1]), t=float(b[j + 1] / se[j + 1]), sd=float(sd[j]))
        d1 = np.column_stack([np.ones(n), Z[:, j]]); b1, s1, e1 = hac(d1, y, bw)
        out['single'][nm] = dict(slope_per_sd=float(b1[1]), se=float(s1[1]), t=float(b1[1] / s1[1]), R2=float(1 - e1 @ e1 / ((y - y.mean()) @ (y - y.mean()))))
    return out


def corr_pairs(X, names):
    m = np.all(np.isfinite(X), axis=1); X = X[m]
    C = np.corrcoef(X.T); return {f'{names[i]}~{names[j]}': float(C[i, j]) for i in range(3) for j in range(i + 1, 3)}


def load_c14():
    rows = np.array([[float(v) for v in r.split(',')] for r in open(HERE / 'c14' / 'daily_c14.txt').read().strip().split(';')])
    day, n, s, tm = rows.T
    keep = n >= 0.8 * 44
    return day[keep], n[keep], s[keep], tm[keep], int(len(day))


def exp_fit(t, y, bw=None):
    lam = W2.nls(t, y, lo=-0.5, hi=6.0); A = W2.fitA(t, y, lam); bw = bw or bwidth(len(y))
    se_h, r = W2.hac_se(t, y, lam, bw)
    J = W2.jac(t, A, lam); s2 = float(r @ r) / (len(y) - 2); se_o = float(np.sqrt(np.linalg.inv(J.T @ J)[1, 1] * s2))
    lg, sg, rho = W2.ar1_gls(t, y, lam)
    return dict(lam=float(lam), A=float(A), se_ols=se_o, se_hac=float(se_h), lam_gls=lg, se_gls=sg, rho=float(rho), n=int(len(y)), bw=bw, rel_change_total=float(1 - np.exp(-lam * (t.max() - t.min()))))


def main():
    out = {}
    # ---------- Part A: C-14 control ----------
    day, n, s, tm, ndays_all = load_c14()
    y = s / n; t = tm / YEAR
    LAM_REF_C14 = np.log(2) / 5700.0                  # per year; value of T1/2 not re-fetched (see docstring)
    full = exp_fit(t, y); full['lam_ref'] = LAM_REF_C14
    full['z_hac'] = (full['lam'] - LAM_REF_C14) / full['se_hac']; full['z_ols'] = (full['lam'] - LAM_REF_C14) / full['se_ols']
    full['days_used'] = int(len(y)); full['days_dropped'] = int(ndays_all - len(y)); full['span_days'] = float(tm.max() - tm.min())
    full['first_last_rate'] = [float(y[0]), float(y[-1])]
    # segmented: allow a free level at the large gaps of the record (>= 5 d without a retained day)
    gaps = np.where(np.diff(tm) > 5)[0]
    full['gaps_after_day'] = [[float(tm[i]), float(tm[i + 1])] for i in gaps]
    out['c14_full'] = full
    # linear-in-time alternative to see whether the drift is exponential
    p = np.polyfit(t, y, 1); r = y - np.polyval(p, t); out['c14_linear'] = dict(slope_per_year=float(p[0]), rel_per_year=float(p[0] / y.mean()), rms_resid=float(r.std(ddof=2)))
    # windows
    W_out = {}
    for L in (60, 120, 180):
        zs = []; lams = []
        first = tm.min(); nw = int((tm.max() - first) // L) + 1
        for w in range(nw):
            m = (tm >= first + w * L) & (tm < first + (w + 1) * L)
            if m.sum() < 0.8 * L: continue
            tw, yw = t[m], y[m]
            try:
                lam = W2.nls(tw, yw, lo=-8, hi=8); bw = bwidth(len(yw)); se, _ = W2.hac_se(tw, yw, lam, bw)
            except Exception:
                continue
            zs.append((lam - LAM_REF_C14) / se); lams.append(lam)
        zs = np.array(zs); W_out[str(L)] = dict(n=int(len(zs)), z_median=float(np.median(zs)) if len(zs) else None, frac_abs_z_gt2=float(np.mean(np.abs(zs) > 1.96)) if len(zs) else None,
                                              lam_median=float(np.median(lams)) if len(zs) else None, lam_iqr=[float(np.percentile(lams, 25)), float(np.percentile(lams, 75))] if len(zs) else None)
    out['c14_windows'] = W_out
    # Poisson noise on the daily sum for scale
    out['c14_poisson_rel_sd_per_day'] = float(np.median(1 / np.sqrt(s)))
    out['c14_rel_resid_sd_after_fit'] = float(np.std((y - full['A'] * np.exp(-full['lam'] * t)) / y, ddof=2))

    # ---------- Part B: environment ----------
    names = ['T', 'RH', 'P']
    envout = {}
    E = env_at(EPOCH_C14 + tm); envout['c14'] = env_block(t, y, E, LAM_REF_C14, names, tm)
    R = W.records()
    epoch0 = {'tl204': 0.0, 'sr90': EPOCH_SR, 'mn54_fixed': EPOCH_MN, 'mn54_tracked': EPOCH_MN, 'co60_tracked': EPOCH_CO, 'co60_fixed': EPOCH_CO}
    for name, (tt, yy, mod, year, t0, ev) in R.items():
        lam_ref, _ = W2.ref(name, 'primary')
        if name == 'tl204': tep = tt * year + t0                        # t0 = epoch day 16523 of the record's own convention
        else: tep = epoch0[name] + tt * year
        Ee = env_at(tep)
        envout[name] = env_block(tt, yy, Ee, lam_ref, names, tt * year)
    # centroid drift (tracked files carry the mean stored-scale centroid in column 7)
    for name, fn, e0, line in (('mn54', 'mn54/daily_mn54_tracked.txt', EPOCH_MN, 834.848), ('co60', 'co60/daily_co60_tracked.txt', EPOCH_CO, 1332.492)):
        rows = np.array([[float(v) for v in r.split(',')] for r in open(HERE / fn).read().strip().split(';')])
        tmm = rows[:, 5]; cen = rows[:, 6]; Ee = env_at(e0 + tmm)
        rel = (cen - line) / line * 100                                  # per cent offset of the stored-scale centroid
        hp = rel - runmed(rel); lp = runmed(rel)
        envout[name + '_centroid'] = dict(raw=regress(rel, Ee, names), highpass=regress(hp, Ee - np.array([runmed(Ee[:, j]) for j in range(3)]).T, names),
                                          rel_drift_total_pct=float(rel[-1] - rel[0]), corr_env=corr_pairs(Ee, names))
    out['env'] = envout
    json.dump(out, open(HERE / 'c14_env.json', 'w'), indent=1)
    write_md(out)
    return out


def env_block(t, y, E, lam_ref, names, tdays):
    """residuals with the reference decay removed (A fitted): (a) relative low-frequency drift, (b) high-pass part."""
    A = W2.fitA(t, y, lam_ref); rel = (y / (A * np.exp(-lam_ref * t)) - 1) * 100       # per cent
    hp = rel - runmed(rel)
    Ehp = E - np.array([runmed(np.where(np.isfinite(E[:, j]), E[:, j], np.nanmean(E[:, j]))) for j in range(3)]).T
    m = np.all(np.isfinite(E), axis=1)
    return dict(n_env_days=int(m.sum()), raw_drift=regress(rel, E, names), highpass=regress(hp, Ehp, names), corr_env=corr_pairs(E, names),
                sd_rel_pct=float(np.nanstd(rel[m])), sd_hp_pct=float(np.nanstd(hp[m])))


def write_md(o):
    f = o['c14_full']; L = ['# C-14 no-decay control and environmental covariates (real data only)', '',
        'Generated by `c14_env_analysis.py`; numbers below are copied from `c14_env.json`.', '',
        '## A. C-14 control', '',
        f"- days used {f['days_used']} (dropped {f['days_dropped']} with fewer than 35 of 44 intervals); span {f['span_days']:.0f} d; daily rate {f['first_last_rate'][0]:.4g} -> {f['first_last_rate'][1]:.4g} counts per interval.",
        f"- fitted lambda {f['lam']:.5f} /y (OLS se {f['se_ols']:.5f}, HAC se {f['se_hac']:.5f}); GLS-AR(1) {f['lam_gls']:.5f} (se {f['se_gls']:.5f}, rho {f['rho']:.3f}); reference {f['lam_ref']:.2e} /y; z_HAC {f['z_hac']:.1f}, z_OLS {f['z_ols']:.1f}.",
        f"- apparent total decline over the record {100*f['rel_change_total']:.2f} % (true expected: {100*(1-np.exp(-f['lam_ref']*f['span_days']/YEAR)):.3f} %).",
        f"- linear alternative: {100*o['c14_linear']['rel_per_year']:.2f} % per year; residual rms after the exponential {100*o['c14_rel_resid_sd_after_fit']:.3f} % vs Poisson {100*o['c14_poisson_rel_sd_per_day']:.4f} % per day.", '',
        '| L (d) | windows | median z (HAC) | share with abs z > 1.96 | median lambda | IQR |', '|---|---|---|---|---|---|']
    for k, v in o['c14_windows'].items():
        L.append(f"| {k} | {v['n']} | {v['z_median']:.1f} | {v['frac_abs_z_gt2']:.2f} | {v['lam_median']:.4f} | {v['lam_iqr'][0]:.4f} to {v['lam_iqr'][1]:.4f} |")
    L += ['', '## B. Environment', '', 'Slopes are per one standard deviation of the covariate, in per cent of the daily rate (HAC se).  Joint model = T, RH, P together.', '']
    for k, v in o['env'].items():
        if k.endswith('_centroid'):
            L.append(f"### {k} (centroid offset, %)");
        else:
            L.append(f"### {k}: {v['n_env_days']} days with environment; sd of drift {v['sd_rel_pct']:.3f} %, of high-pass part {v['sd_hp_pct']:.3f} %")
        for part in ('raw_drift', 'highpass') if not k.endswith('_centroid') else ('raw', 'highpass'):
            r = v[part]; L.append(f"- {part}: n {r['n']}, R2(joint) {r['R2_joint']:.3f}; " + '; '.join(f"{nm}: {d['slope_per_sd']:+.4f} (t {d['t']:+.1f})" for nm, d in r['joint'].items()))
        L.append('')
    open(HERE / 'RESULTS_c14_env.md', 'w').write('\n'.join(L))


if __name__ == '__main__':
    main()
