"""What-if: an extra rate loss proportional to the MCA dead fraction d (pile-up, mis-timed dead time): y_corr = y/(1-kappa*d).
Reports kappa needed to bring the fitted lambda to the DDEP reference, and whether that kappa is physically plausible (kappa=1 would mean dead time counted twice)."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import nai_peakfit_analysis as A, c14_env_analysis as CE, windows2 as W2
from scipy.optimize import brentq
out = {}
for nm, loader, key in [('co60', A.load_co, 'co60_peak'), ('mn54', A.load_mn, 'mn54_peak')]:
    m = loader(); lam_ref, sd = W2.ref(key, 'primary')
    yr = 365.24219878 if nm == 'co60' else 365.25
    t = m['tm'] / yr
    if nm == 'co60': y = (m['A1'] + m['A2']) / (1800.0 * m['n']); d = m['dead']
    else: y = m['A'] / (1800.0 * m['n']); d = m['dead']
    d = np.asarray(d, float)
    if nm == 'mn54': d = 1 - 1800.0 * m['n'] / m['real']
    else: d = d / 100  # loader returns Co dead fraction in percent
    f = lambda k: CE.exp_fit(t, y / (1 - k * d))['lam'] - lam_ref
    ks = np.linspace(-20, 20, 81); v = [f(k) for k in ks]
    try: kk = brentq(f, -20, 20)
    except Exception as e: kk = None
    out[nm] = dict(lam_kappa0=f(0) + lam_ref, kappa_needed=kk, d_first=float(d[:5].mean()), d_last=float(d[-5:].mean()))
    print(nm, out[nm])
json.dump(out, open(HERE / 'kappa_whatif.json', 'w'), indent=1)
