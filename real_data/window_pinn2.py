"""Rebuilt PINN columns for the 60-day windows (Amendment 2): record-specific seeds, convergence diagnostics saved,
pairs *block* bootstrap (B resamples of blocks of consecutive days, centred on the point estimate, t_{B-1} quantile),
deep ensemble of M=8 reported with its sd next to the HAC se (an interval for the optimiser, not for the data).
Usage: python window_pinn2.py RECORD [B]"""
import sys, json, time, warnings, zlib, numpy as np
from pathlib import Path
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / d) for d in ('common', 'tl204', 'sr90', 'mn54', 'co60')]
warnings.filterwarnings("ignore")
import net, laplace as lp
import windows as W, windows2 as W2

def run(name, B=40, L=60, only=None, outfile=None):
    R = W.records(extra=True); t, y, mod, year, t0, ev = R[name]; d = t * year + t0; first = d.min()
    nwin = int((d.max() - first) // L) + 1; out = []; seed0 = zlib.crc32(name.encode())
    for w in range(nwin):
        m = (d >= first + w * L) & (d < first + (w + 1) * L)
        if m.sum() < 0.8 * L: continue
        if only is not None and w not in only: continue
        tw = t[m] - t[m].min(); yw = y[m]; yn = yw / yw[:3].mean(); n = len(tw); span = float(tw.max()) * 1.02
        bw = max(1, int(np.floor(4 * (n / 100) ** (2 / 9)))); b = max(5, 2 * bw)
        mk = lambda **kw: mod.InverseProblem(tw, yn, t_end=span, **kw)
        rng = np.random.default_rng(np.random.SeedSequence([seed0, w, L])); T = time.time()
        prob = mk(); p_hat, f_hat = net.train(prob, rng=np.random.default_rng(rng.integers(1 << 31)))
        r, e = prob.parts(p_hat); rec = dict(w=w, n=n, point=float(p_hat[-1]), loss=float(f_hat), data_rms=float(np.sqrt(np.mean(e ** 2))), phys_rms=float(np.sqrt(np.mean(r ** 2))))
        ks = []; fl = []
        for i in range(8):
            p, fv = net.train(prob, rng=np.random.default_rng(rng.integers(1 << 31))); ks.append(float(p[-1])); fl.append(float(fv))
        rec['deep8'] = dict(mean=float(np.mean(ks)), sd=float(np.std(ks, ddof=1)), max_loss=float(max(fl)))
        bs = np.random.default_rng(np.random.SeedSequence([seed0, w, L, 1])); ks = []
        nb = int(np.ceil(n / b))
        for i in range(B):
            st = bs.integers(0, n - b + 1, nb); idx = np.concatenate([np.arange(s, s + b) for s in st])[:n]
            wt = np.bincount(idx, minlength=n).astype(float)
            p, _ = net.train(mk(obs_weights=wt), rng=np.random.default_rng(rng.integers(1 << 31)), p0=p_hat, lbfgs_iter=1000)
            ks.append(float(p[-1]))
        sd = float(np.std(ks, ddof=1)); q = stats.t.ppf(0.975, B - 1)
        rec['blockpairs'] = dict(sd=sd, interval=[rec['point'] - q * sd, rec['point'] + q * sd], B=B, block=b)
        try:
            f = net.loss_grad_fn(prob); Hs = lp.hessian(lambda q_: f(q_)[1], p_hat); dd = lp.laplace_se(Hs, -1, n, float(np.sum(e ** 2)), prob.w_d)
            rec['lap'] = {k: (float(v) if not isinstance(v, int) else v) for k, v in dd.items()}
        except Exception as ex:
            rec['lap'] = dict(error=str(ex))
        rec['sec'] = time.time() - T; out.append(rec); print(name, w, rec['point'], rec['deep8']['sd'], sd, '%.0fs' % rec['sec'], flush=True)
        json.dump(out, open(outfile or (HERE / ('window_pinn2_%s_%d.json' % (name, L))), 'w'), indent=1)

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
