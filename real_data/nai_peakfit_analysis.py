"""Peak-fit reduction vs ROI reductions, recorded dead time, and gain/offset from fitted line positions -- real data only.
Inputs (made from the raw spectra by nai/nai_peakfit.js, hashes in MANIFEST.json):
  co60/daily_co60_peakfit.txt 'day,n,dead,tm,A1,A2,mu1,mu2,S_win2,S_win3'   rows joined by ';'  (A1,A2 areas of 1173/1332 keV, main window ch 690-960;
                              S_win2/S_win3 = A1+A2 for windows ch 700-950 / 650-1000; dead = mean DeadTime field of the day's spectra as written)
  mn54/daily_mn54_peakfit.txt 'day,n,real,dead,tm,A,mu,A_win2,A_win3,slope,offset' (A main window ch 470-650; win2 440-680; win3 400-720; real = sum RealTime, s)
n = spectra per day, LiveTime = 1800 s each (checked: equals 1800 n on every day).  Rate = area / (1800 n)  (counts per live second).
DeadTime field: written as a percent ('9.24%') in the first part of each record and as a plain fraction (0.0353) later; the switch is at day 365 (Co) and
  day 402 (Mn).  For Mn the dead fraction is therefore taken from RealTime/LiveTime (dead = 1 - live/real), not from the field.  For Co the field is used
  with fraction values x100.
Outputs: nai_peakfit.json, RESULTS_nai_peakfit.md
Usage:  python nai_peakfit_analysis.py
"""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import windows as W
import windows2 as W2
import c14_env_analysis as CE

YEAR = 365.24219878
LINES = (1173.228, 1332.492)


def rows(path):
    return np.array([[float(v) for v in r.split(',')] for r in open(HERE / path).read().strip().split(';')])


def load_co():
    r = rows('co60/daily_co60_peakfit.txt')
    return dict(day=r[:, 0], n=r[:, 1], dead=r[:, 2], tm=r[:, 3], A1=r[:, 4], A2=r[:, 5], m1=r[:, 6], m2=r[:, 7], S2=r[:, 8], S3=r[:, 9], live=1800.0 * r[:, 1])


def load_mn():
    r = rows('mn54/daily_mn54_peakfit.txt')
    return dict(day=r[:, 0], n=r[:, 1], real=r[:, 2], dead=r[:, 3], tm=r[:, 4], A=r[:, 5], mu=r[:, 6], A2=r[:, 7], A3=r[:, 8], sl=r[:, 9], of=r[:, 10], live=1800.0 * r[:, 1])


def fit_summary(t, y, lam_ref, sd_ref):
    f = CE.exp_fit(t, y); st = lambda se: float(np.hypot(se, sd_ref))
    return dict(lam=f['lam'], se_ols=f['se_ols'], se_hac=f['se_hac'], lam_gls=f['lam_gls'], se_gls=f['se_gls'], rho=f['rho'], n=f['n'],
                diff_pct=float(100 * (f['lam'] - lam_ref) / lam_ref), z_hac=float((f['lam'] - lam_ref) / st(f['se_hac'])),
                z_gls=float((f['lam_gls'] - lam_ref) / st(f['se_gls'])), z_ols=float((f['lam'] - lam_ref) / st(f['se_ols'])))


def windows_z(tm, t, y, lam_ref, sd_ref, L):
    zs = []; first = tm.min(); nw = int((tm.max() - first) // L) + 1
    for w in range(nw):
        m = (tm >= first + w * L) & (tm < first + (w + 1) * L)
        if m.sum() < 0.8 * L: continue
        tw, yw = t[m] - t[m].min(), y[m]; lam = W2.nls(tw, yw); bw = CE.bwidth(len(yw)); se, _ = W2.hac_se(tw, yw, lam, bw)
        zs.append((lam - lam_ref) / np.hypot(se, sd_ref))
    zs = np.array(zs)
    return dict(n=int(len(zs)), z_median=float(np.median(zs)), z_min=float(zs.min()), z_max=float(zs.max()), frac_abs_gt2=float(np.mean(np.abs(zs) > 1.96)))


def step_test(day, rate, day0, half=15):
    m = np.abs(day - day0) <= half; x = day[m] - day0; ly = np.log(rate[m]); X = np.c_[np.ones_like(x), x, x ** 2, (x > 0).astype(float)]
    b = np.linalg.lstsq(X, ly, rcond=None)[0]; r = ly - X @ b; se = np.sqrt(np.linalg.inv(X.T @ X)[3, 3] * (r @ r) / (len(x) - 4))
    return dict(step_pct=float(100 * b[3]), se_pct=float(100 * se))


def block(name, tm, series, roi, lam_ref, sd_ref, Ls=(60, 120, 180), YEAR=YEAR):
    """series: {label: daily rate}; roi: {label: (t, y)} the earlier reductions"""
    t = tm / YEAR; out = dict(fits={}, windows={})
    for k, y in series.items():
        out['fits'][k] = fit_summary(t, y, lam_ref, sd_ref)
        out['windows'][k] = {str(L): windows_z(tm, t, y, lam_ref, sd_ref, L) for L in Ls}
    for k, (tt, yy) in roi.items():
        out['fits']['roi_' + k] = fit_summary(tt, yy, lam_ref, sd_ref)
        out['windows']['roi_' + k] = {str(L): windows_z(tt * YEAR, tt, yy, lam_ref, sd_ref, L) for L in Ls}
    return out


def main():
    R = W.records(); out = {}
    # ---------------- Co-60
    lam_ref, sd_ref = W2.ref('co60_tracked', 'primary'); c = load_co()
    ser = {'area_main': (c['A1'] + c['A2']) / c['live'], 'area_win2': c['S2'] / c['live'], 'area_win3': c['S3'] / c['live'],
           'area_1173_only': c['A1'] / c['live'], 'area_1332_only': c['A2'] / c['live']}
    # dead fraction with the unit switch handled (field < 0.2 is a fraction), transition days dropped for the dead-time regressions
    dead = np.where(c['dead'] < 0.2, 100 * c['dead'], c['dead']) / 100.0
    trans = np.isin(c['day'], [364, 401, 455, 516]); out['co'] = block('co', c['tm'], ser, {'co60_tracked': (R['co60_tracked'][0], R['co60_tracked'][1]), 'co60_fixed': (R['co60_fixed'][0], R['co60_fixed'][1])}, lam_ref, sd_ref)
    out['co']['lam_ref'] = float(lam_ref)
    # sensitivity: rate WITHOUT live-time correction (counts per real second); real = live/(1-dead), dead as above
    real = c['live'] / (1 - dead); y0 = (c['A1'] + c['A2']) / real
    out['co']['dead_sensitivity_uncorrected'] = fit_summary(c['tm'] / YEAR, y0, lam_ref, sd_ref)
    out['co']['dead_pct_first_last'] = [float(100 * dead[0]), float(100 * dead[-1])]
    rate = ser['area_main']; good = ~trans
    b = np.polyfit(rate[good], dead[good], 1); out['co']['dead_vs_rate'] = dict(slope_s_per_cps=float(b[0]), intercept=float(b[1]), r=float(np.corrcoef(rate[good], dead[good])[0, 1]))
    fd = CE.exp_fit(c['tm'][good] / YEAR, dead[good]); out['co']['lam_of_dead_fraction'] = dict(lam=fd['lam'], se_hac=fd['se_hac'])
    out['co']['unit_switch_day'] = 365
    out['co']['rate_steps_at_field_switch'] = {nm: step_test(c['day'], rate, d0) for nm, d0 in (('d365', 364.5), ('d401', 400.5), ('d456', 455.5), ('d516', 516.5))}
    out['co']['rate_step_at_stored_cal_change_d71'] = step_test(c['day'], rate, 70.5)
    # line-position gain and offset
    gain = (LINES[1] - LINES[0]) / (c['m2'] - c['m1']); off = LINES[0] - gain * c['m1']
    stored_pre = c['day'] < 71
    out['co']['gain'] = dict(gain_first=float(gain[0]), gain_last=float(gain[-1]), gain_change_pct=float(100 * (gain[-1] / gain[0] - 1)),
                             mu1_change_pct=float(100 * (c['m1'][-1] / c['m1'][0] - 1)), mu2_change_pct=float(100 * (c['m2'][-1] / c['m2'][0] - 1)),
                             offset_keV_range=[float(off.min()), float(off.max())], mu2_over_mu1_range=[float((c['m2'] / c['m1']).min()), float((c['m2'] / c['m1']).max())],
                             m1_step_day70_71=float(c['m1'][71] - c['m1'][70]))
    # ---------------- Mn-54
    lam_ref_m, sd_ref_m = W2.ref('mn54_tracked', 'primary'); m = load_mn()
    ser_m = {'area_main': m['A'] / m['live'], 'area_win2': m['A2'] / m['live'], 'area_win3': m['A3'] / m['live']}
    out['mn'] = block('mn', m['tm'], ser_m, {'mn54_tracked': (R['mn54_tracked'][0], R['mn54_tracked'][1]), 'mn54_fixed': (R['mn54_fixed'][0], R['mn54_fixed'][1])}, lam_ref_m, sd_ref_m, YEAR=365.25)
    out['mn']['lam_ref'] = float(lam_ref_m)
    deadm = 1 - m['live'] / m['real']
    out['mn']['dead_pct_first_last'] = [float(100 * deadm[0]), float(100 * deadm[-1])]
    y0m = m['A'] / m['real']; out['mn']['dead_sensitivity_uncorrected'] = fit_summary(m['tm'] / 365.25, y0m, lam_ref_m, sd_ref_m)
    fdm = CE.exp_fit(m['tm'] / 365.25, deadm); out['mn']['lam_of_dead_fraction'] = dict(lam=fdm['lam'], se_hac=fdm['se_hac'])
    out['mn']['field_vs_real_check'] = dict(day0_field=float(m['dead'][0]), day0_from_real=float(100 * deadm[0]), day517_field=float(m['dead'][-1]), day517_from_real=float(100 * deadm[-1]))
    out['mn']['rate_step_at_field_switch_d402'] = step_test(m['day'], ser_m['area_main'], 401.5)
    # centroid steps (channel units): day 153->154, and stored slope changes at day 182/183 and 365
    mu = m['mu']; out['mn']['centroid'] = dict(first=float(mu[0]), last=float(mu[-1]), step_153_154=float(mu[154] - mu[153]), step_pct=float(100 * (mu[154] / mu[153] - 1)),
                                               stored_slope_values=sorted(set(float(v) for v in m['sl'])))
    out['mn']['rate_step_at_stored_cal_change_d182_5'] = step_test(m['day'], ser_m['area_main'], 182.5)
    out['mn']['rate_step_at_centroid_jump_d154'] = step_test(m['day'], ser_m['area_main'], 153.5)
    # sensitivity: a step at day 154 (centroid jump) allowed in the main series: y = A exp(-lam t) (1 + s H(day>=154))
    from scipy import optimize
    tt = m['tm'] / 365.25; yy = ser_m['area_main']; H = (m['day'] >= 154).astype(float)
    def res(p): return (yy - p[0] * np.exp(-p[1] * tt) * (1 + p[2] * H)) / yy.mean()
    p = optimize.least_squares(res, [yy[0], 0.8, 0.0], x_scale=[yy[0], 0.1, 0.01]).x
    out['mn']['step154_sensitivity'] = dict(lam=float(p[1]), diff_pct=float(100 * (p[1] - lam_ref_m) / lam_ref_m), step_pct=float(100 * p[2]))
    # segmented fit of the main series with breaks at centroid jump (day 154) and at the field switch
    json.dump(out, open(HERE / 'nai_peakfit.json', 'w'), indent=1)
    lines = ['# NaI(Tl) peak-fit reduction, recorded dead time and gain (generated by nai_peakfit_analysis.py)\n',
             'Rate = fitted peak area / live seconds. Reference = DDEP/LNHB (refs.json). z uses HAC se + reference uncertainty. diff = (lam_hat - lam_ref)/lam_ref.\n',
             '| record | reduction | lam_hat /y | diff % | z HAC | z GLS | rho | windows 60/120/180 d: median z (all |z|>1.96?) |', '|---|---|---|---|---|---|---|---|']
    for rec in ('co', 'mn'):
        for k, f in out[rec]['fits'].items():
            w = out[rec]['windows'][k]
            ws = ' / '.join(f"{w[L]['z_median']:.1f} ({'yes' if w[L]['frac_abs_gt2'] == 1 else f'{w[L]['frac_abs_gt2']:.2f}'})" for L in ('60', '120', '180'))
            lines.append(f"| {rec} | {k} | {f['lam']:.5f} | {f['diff_pct']:+.2f} | {f['z_hac']:.1f} | {f['z_gls']:.1f} | {f['rho']:.2f} | {ws} |")
    open(HERE / 'RESULTS_nai_peakfit.md', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines)); print(json.dumps({k: out[k][x] for k in ('co', 'mn') for x in out[k] if x not in ('fits', 'windows')}, indent=1))
    return out


if __name__ == '__main__':
    main()
