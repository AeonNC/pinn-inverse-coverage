"""What-if dead-time analysis for the GM records (non-paralyzable model, nominal 1200 s per interval; the daily files carry no interval durations).
r = m/(1 - m tau) with m = counts per interval / 1200 s.  For each tau on a grid: refit lam on the corrected daily means.
Reports lam_hat(tau), the SSE profile over tau (with lam, A free), and the tau that would make lam_hat equal the reference.
This shows what the data can and cannot separate; it is NOT a measured dead-time correction (tube dead time not in the deposit as read)."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'tl204'), str(HERE / 'sr90'), str(HERE / 'common')]
import problem_d as TL, problem_sr as SR, windows2 as W2

def profile(mod, rec, taus):
    t, y, n, sd = mod.load(); m = y / 1200.0; out = []
    for tau in taus:
        if np.any(m * tau >= 1): out.append(None); continue
        yc = m / (1 - m * tau) * 1200.0; lam = W2.nls(t, yc); A = W2.fitA(t, yc, lam)
        sse = float(np.sum((yc - A * np.exp(-lam * t)) ** 2)); out.append(dict(tau_us=tau * 1e6, lam=float(lam), sse=sse, rel_to_ref_pct=float(100 * (lam / W2.ref(rec, 'primary')[0] - 1))))
    return out, float(np.mean(m))

def run():
    taus = np.arange(0, 801e-6, 25e-6); res = {}
    for nm, mod in (('tl204', TL), ('sr90', SR)):
        pr, mean_rate = profile(mod, nm, taus); ok = [p for p in pr if p]
        lam_ref = W2.ref(nm, 'primary')[0]
        # tau that reproduces the reference (linear interpolation on the grid)
        l = np.array([p['lam'] for p in ok]); tt = np.array([p['tau_us'] for p in ok])
        hit = None
        if (l.min() - lam_ref) * (l.max() - lam_ref) < 0: hit = float(np.interp(lam_ref, l, tt) if l[0] < l[-1] else np.interp(lam_ref, l[::-1], tt[::-1]))
        s = np.array([p['sse'] for p in ok]); res[nm] = dict(mean_rate_cps=mean_rate, profile=ok, tau_to_match_ref_us=hit, sse_min_tau_us=float(tt[int(np.argmin(s))]),
                                                         sse_rel_range=float((s.max() - s.min()) / s.min()))
        print(nm, 'mean rate %.1f cps' % mean_rate, '| tau matching reference (us):', hit, '| SSE minimum at tau (us):', res[nm]['sse_min_tau_us'], '| (max-min)/min SSE: %.3g' % res[nm]['sse_rel_range'])
    json.dump(res, open(HERE / 'deadtime_profile.json', 'w'), indent=1); return res

if __name__ == '__main__': run()
