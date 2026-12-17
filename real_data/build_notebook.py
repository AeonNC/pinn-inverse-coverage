import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# Interval constructions for a decay constant on real records: a diagnostic analysis
Complete, re-runnable analysis for the real-data-only note. It uses only the daily files committed in this folder (real data from Goddard et al., *Data in Brief* 31 (2020) 105828, Mendeley Data DOI 10.17632/tfcc3jk869.1, CC BY 4.0). No synthetic data are used anywhere.

What it does, in order: check file hashes; list records and reference values; show the gain drift in the NaI spectra; fit every record and every window with independent-error and dependence-aware intervals; estimate excess variance between windows; run a dead-time what-if; state what each window could detect; read the PINN window runs; list every analysis choice made after seeing data.

Limits that apply to every number below: the reference decay constant comes from an evaluated half-life table, not from an exactly known truth; windows of one record are dependent and the three window lengths are nested, so counts of covered windows are descriptive only; the raw spectra and count files are not stored here (the reductions were run once in a browser and their output hashes are recorded in `MANIFEST.json`).""")
code("""import sys, json, hashlib, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path('.').resolve()
assert (HERE / 'windows2.py').exists(), 'run this notebook from the real_data folder'
sys.path[:0] = [str(HERE)]
import windows as W, windows2 as W2, deadtime_profile as DT
np.set_printoptions(precision=4, suppress=True)""")
md("## 1. Provenance: hashes of the committed daily files")
code("""man = json.load(open('MANIFEST.json'))
for f, v in man.items():
    if f.startswith('_') or 'sha256' not in v or not f.endswith('.txt'): continue
    ok = hashlib.sha256(open(f, 'rb').read()).hexdigest() == v['sha256']
    print('%-32s %s' % (f, 'OK' if ok else 'MISMATCH'))""")
md("## 2. Records and reference values\nPrimary reference: DDEP/LNHB recommended half-lives (one evaluator for all four nuclides). Sensitivity: the first-round values (sources of two of them could not be verified). The reference uncertainty is added to every standard error.")
code("""R = W.records()
print('%-13s %5s %10s %10s %9s | %10s' % ('record', 'days', 'lam_ref', 'sd_ref', 'T1/2', 'lam_sens'))
for k, (t, y, mod, year, t0, ev) in R.items():
    l, s = W2.ref(k, 'primary'); ls, _ = W2.ref(k, 'sens')
    print('%-13s %5d %10.5f %10.5f %8.3fy | %10.5f' % (k, len(t), l, s, np.log(2)/l, ls))""")
md("## 3. Gain drift in the NaI spectra (why a fixed energy window fakes a decay)\nMean centroid of the calibration line per day, on the stored energy scale.")
code("""fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for a, f, line, ttl in ((ax[0], 'co60/daily_co60_tracked.txt', 1332.492, 'Co-60 (1332.5 keV line)'), (ax[1], 'mn54/daily_mn54_tracked.txt', 834.848, 'Mn-54 (834.8 keV line)')):
    r = np.array([[float(v) for v in s.split(',')] for s in open(f).read().strip().split(';')])
    a.plot(r[:, 5], r[:, 6], '.', ms=3); a.axhline(line, color='k', lw=.8); a.set_xlabel('day'); a.set_ylabel('apparent centroid (keV)'); a.set_title(ttl, fontsize=9)
plt.tight_layout(); plt.savefig('fig_gain_drift.png', dpi=160); plt.show()""")
md("""## 4. Fits with independent-error and dependence-aware intervals
For every full record and every non-overlapping window (60, 120, 180 days; a window needs at least 0.8 L daily values): OLS Wald, Newey-West HAC sandwich (Bartlett kernel, automatic bandwidth), Prais-Winsten AR(1) GLS, and a residual moving-block bootstrap. `z` is `(lam_hat - lam_ref)/sqrt(se^2 + sd_ref^2)`. Intervals use a t quantile with n-2 degrees of freedom for OLS, HAC and GLS; for HAC and GLS that is liberal, which only makes the misses below look smaller.""")
code("""import importlib; importlib.reload(W2)
W2.main()""")
code("""res = json.load(open('windows2.json'))
names = list(res); spans = ['60', '120', '180']
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, nm in enumerate(names):
    for j, sp in enumerate(spans):
        z = [r['primary']['hac']['z'] for r in res[nm][sp]]
        ax.plot([i + (j - 1) * .22] * len(z), z, 'o', ms=4, color='C%d' % j, label=('L=%s d' % sp) if i == 0 else None)
for nm_i, nm in enumerate(names): ax.plot(nm_i, res[nm]['full'][0]['primary']['hac']['z'], 'k_', ms=14)
ax.axhspan(-2, 2, color='g', alpha=.12); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, fontsize=8)
ax.set_yscale('symlog', linthresh=2); ax.set_ylabel('z (HAC), reference uncertainty included'); ax.legend(fontsize=7); ax.set_title('Distance of each estimate from the reference; black bar = full record', fontsize=9)
plt.tight_layout(); plt.savefig('fig_z_hac.png', dpi=160); plt.show()""")
md("## 5. Excess variance between windows (random-effects, DerSimonian-Laird, 60-day windows)\n`Q` far above `N-1` means the between-window scatter is larger than the HAC standard errors allow; `tau` is the extra standard deviation in percent of the reference.")
code("""for nm in names:
    rows = res[nm]['60']; lam = np.array([r['lam'] for r in rows]); se = np.array([r['se_hac'] for r in rows]); l0 = rows[0]['primary']['lam_ref']
    w = 1 / se**2; mu = (w * lam).sum() / w.sum(); Q = (w * (lam - mu)**2).sum()
    tau2 = max(0, (Q - (len(rows) - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    print('%-13s N=%d  Q=%8.1f (N-1=%d)  tau=%6.2f%% of ref   mean z %6.1f  sd z %5.1f' % (nm, len(rows), Q, len(rows) - 1, 100*np.sqrt(tau2)/l0, np.mean([r['primary']['hac']['z'] for r in rows]), np.std([r['primary']['hac']['z'] for r in rows], ddof=1)))""")
md("## 6. Sensitivity to where the window grid starts\nShift the first window by 0, L/3 and 2L/3 days (60-day windows). Block-bootstrap size is small here (B=50), only HAC z is shown.")
code("""rng = np.random.default_rng(1); out = {}
for nm, (t, y, mod, year, t0, ev) in R.items():
    d = t * year + t0; L = 60
    for sh in (0, 20, 40):
        zs = []
        for w in range(int((d.max() - d.min() - sh) // L) + 1):
            lo = d.min() + sh + w * L; m = (d >= lo) & (d < lo + L)
            if m.sum() < 0.8 * L: continue
            o = W2.one(t[m] - t[m].min(), y[m], nm, rng, B=50); zs.append(o['primary']['hac']['z'])
        out[(nm, sh)] = zs
for nm in names: print('%-13s' % nm, '  '.join('shift %2d: N=%d median z %6.1f' % (sh, len(out[(nm, sh)]), np.median(out[(nm, sh)])) for sh in (0, 20, 40)))""")
md("## 7. Dead-time what-if for the Geiger-Mueller records\nNon-paralyzable correction with nominal 1200 s intervals (the daily files carry no interval durations). This shows what the data can separate; it is not a measured correction because the tube dead time is not in the deposit as read.")
code("""dt = DT.run()
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for a, nm in zip(ax, ('tl204', 'sr90')):
    p = dt[nm]['profile']; a.plot([q['tau_us'] for q in p], [q['lam'] for q in p], 'o-', ms=3); a.axhline(W2.ref(nm, 'primary')[0], color='r', lw=.8)
    a2 = a.twinx(); a2.plot([q['tau_us'] for q in p], [q['sse'] for q in p], 'g--'); a.set_title(nm + ': lam_hat (blue), reference (red), SSE (green)', fontsize=8); a.set_xlabel('assumed dead time (us)')
plt.tight_layout(); plt.savefig('fig_deadtime.png', dpi=160); plt.show()""")
md("## 8. What each 60-day window could detect\nSmallest true bias detectable with 80% power at 5% two-sided, about 2.8 HAC standard errors, as a percentage of the reference; and the decline expected over the window.")
code("""for nm in names:
    rows = res[nm]['60']; l0 = rows[0]['primary']['lam_ref']
    mde = np.median([2.8 * r['se_hac'] / l0 * 100 for r in rows]); yr = W2.YEAR_OF[W2.KEY[nm]]
    print('%-13s median detectable bias %7.1f%% of lam_ref   expected decline in 60 d: %5.2f%%' % (nm, mde, 100 * (1 - np.exp(-l0 * 60 / yr))))""")
md("""## 9. PINN columns (rebuilt)
Window runs were produced by `window_pinn2.py` (60-day windows): record-specific seeds, convergence diagnostics saved, pairs bootstrap resampling blocks of consecutive days (B=40, centred on the point estimate, t quantile), deep ensemble of 8 members. Set `RERUN = True` to regenerate (about 15 minutes on two cores).""")
code("""import subprocess, glob
RERUN = False
if RERUN:
    for r in W.records(): subprocess.run([sys.executable, 'window_pinn2.py', r, '40'], check=True)
tot = dict(n=0, b=0)
print('%-13s %3s %12s %14s %14s %14s %9s' % ('record', 'N', 'max|PINN-LS|/se', 'deep8 sd/se_hac', 'blockpairs sd/se_hac', 'k/N blockpairs', 'k/N HAC'))
for nm in names:
    P = json.load(open('window_pinn2_%s_60.json' % nm)); Wd = {r['w']: r for r in res[nm]['60']}
    dif, r1, r2, k, kh = [], [], [], 0, 0
    for p in P:
        w = Wd[p['w']]; l0 = w['primary']['lam_ref']; s0 = w['primary']['sd_ref']
        dif.append(abs(p['point'] - w['lam']) / w['se_ols']); r1.append(p['deep8']['sd'] / w['se_hac']); r2.append(p['blockpairs']['sd'] / w['se_hac'])
        lo, hi = p['blockpairs']['interval']; sd_tot = np.sqrt(p['blockpairs']['sd']**2 + s0**2); k += abs(p['point'] - l0) <= (hi - lo) / 2 / p['blockpairs']['sd'] * sd_tot; kh += w['primary']['hac']['cover']
    print('%-13s %3d %12.3f %14.1e %14.2f %14s %9s' % (nm, len(P), max(dif), np.median(r1), np.median(r2), '%d/%d' % (k, len(P)), '%d/%d' % (kh, len(P))))
print('Laplace keys stored per window:', list(json.load(open('window_pinn2_%s_60.json' % names[0]))[0]['lap'].keys())[:5], '...')""")
md("""## 10. Analysis choices made after data were seen (forking paths)
| # | Choice | When decided | Effect |
|---|---|---|---|
| 1 | Co-60 region of interest 1000-1400 keV instead of 1100-1400 keV | after seeing spectra, before any Co-60 decay fit (Amendment 1) | the first ROI sat on the Compton edge |
| 2 | Peak-tracked energy scale for the NaI records | after seeing Co-60 drift, before Co-60 fits (Amendment 1) | removes most of the fixed-window bias |
| 3 | Mn-54 tracked variant | after the first Mn-54 result existed | sensitivity only |
| 4 | Level step at day 71 (Co-60) and at the Mn-54 calibration change (day 182.5) | after seeing Co-60 results | the Co-60 full-record result moves from +5.2% to +0.3% with this step; it is one of the largest day-to-day jumps, so treat as tuned |
| 5 | Co-60 PINN range for lambda (0.03, 0.5) replacing a copied Mn value (0.3, 1.5) | after the first Co-60 PINN run was prepared | corrects a copying error |
| 6 | Sr-90 days with fewer than 36 intervals dropped; Tl-204 partial days kept; Mn-54 day 336 dropped | before windows were analysed; rules differ between records | not harmonised yet |
| 7 | Event times for segmented levels from gaps in the daily files and stored-calibration changes | after seeing data | documented in `events.json` and `segment_fit.json` |
| 8 | Window lengths 60/120/180 d, grid anchored at the first day, 0.8 L rule | before windows were run | Section 6 checks the anchor |
| 9 | Reference: DDEP primary, first-round values as sensitivity | decided after the editor review | first-round values for Tl-204 and Co-60 had no verified source |
Nothing was registered with an outside body before the data were analysed; the words "pre-registered" must not be used.""")
md("""## 11. Checks added in the second pass (17 Dec 2026)
Raw-to-daily verification, C-14 no-decay control, environment regressions, peak-area reduction of the NaI spectra, recorded dead time and line-position gain. All from files in this folder; the peak-fit tables were made in a browser from the raw files (not stored).""")
code("""print(open('RESULTS_c14_env.md').read()[:3500])""")
code("""print(open('RESULTS_nai_peakfit.md').read())
d = json.load(open('nai_peakfit.json'))
for rec in ('co', 'mn'):
    print(rec, {k: v for k, v in d[rec].items() if k not in ('fits', 'windows')})""")
md("""Reading of Section 11: (i) the peak-area reduction does not remove the Co-60 discrepancy (+6.0 to +8.5% by window; +5.2% from the 1173 keV line alone and +12.0% from the 1332 keV line alone); (ii) for Mn-54 it gives +2.6 to +2.9% against +2.4% (tracked ROI) and +1.8% (fixed ROI); (iii) the recorded dead fraction is 1.9% (Co-60) and 9.2% (Mn-54) at the start, and leaving the live-time correction out moves Co-60 to +6.7% and Mn-54 to -4.0%; (iv) the fitted line positions show no step at the stored-calibration changes used as level-step events in Section 10 (rate steps +0.05 +- 0.03% Co-60 day 71, -0.02 +- 0.008% Mn-54 day 182.5), but Mn-54 shows a 1% centroid jump at day 154 that no header records; (v) the C-14 control, which should be flat, shows an apparent decay of 0.023 per year.""")
md("""## 12. Third pass: the five open items (17 Dec 2026)
(1) level steps on the peak-area series, (2) PINN windows on the peak-area series, (3-4) a dead-time / pile-up what-if, (5) one day-selection rule for every record (sensitivity only).""")
code("""for f in ('segment_peak.json', 'kappa_whatif.json', 'harmonised_days.json', 'pinn_peak_compare.json'):
    print(f); print(json.dumps(json.load(open(f)), indent=1)[:2500])""")
md("""Reading of Section 12: (1) with the peak-area series the day-71 step moves Co-60 from +8.5% to +7.4% (not to +0.3%), and the Mn-54 steps give +2.0% to +2.3%, so the earlier +0.3% depended on the ROI reduction; (2) PINN 60-day windows on peak areas: the 95% bootstrap interval contains the reference in 0 of 9 Co-60 windows and 2 of 8 Mn-54 windows, deep-ensemble and conditional-Laplace intervals in none (reference sd added); (3) a loss proportional to the dead fraction would need kappa = -1.21 (Co-60) and -0.43 (Mn-54) to reach the reference, so dead time or pile-up does not explain Co-60 and the Mn-54 sign cannot be settled without an independent dead-time measurement; (4) one day rule (>= 75% of nominal intervals) changes Tl-204 -6.09% to -6.17%, Mn-54 +2.64% to +2.48%, Co-60 and Sr-90 not at all.""")
code("""print('Notebook finished.')""")
nb['cells'] = C; nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'real_only_analysis.ipynb')
