"""PINN constructions on the same windows as windows.py (protocol: PROTOCOL_real_only.md).
Per window: time shifted to start at 0, y divided by the mean of its first three daily values, collocation on [0, window span];
deep ensemble (8), pairs bootstrap (8) and marginal Laplace (w_p = 1), exactly as in the full-record scripts.
Usage: python window_pinn.py RECORD L   (writes window_pinn_<RECORD>_<L>.json)"""
import sys, json, time, warnings, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE / d) for d in ('common', 'tl204', 'sr90', 'mn54', 'co60')]
warnings.filterwarnings("ignore")
import net, laplace as lp
import windows as W
Z = 1.96

def ens(v):
    v = np.asarray(v); m, s = v.mean(), v.std(ddof=1); return [float(m), float(m - Z * s), float(m + Z * s)]

def run(name, L, which=None):
    R = W.records(); t, y, mod, year, t0, ev = R[name]
    d = t * year + t0; first = d.min(); nwin = int((d.max() - first) // L) + 1; out = []
    for w in range(nwin):
        if which is not None and w not in which: continue
        m = (d >= first + w * L) & (d < first + (w + 1) * L)
        if m.sum() < 0.8 * L: continue
        tw = t[m] - t[m].min(); yw = y[m]; yn = yw / yw[:3].mean(); span = float(tw.max()) * 1.02
        mk = lambda **kw: mod.InverseProblem(tw, yn, t_end=span, **kw)
        rng = np.random.default_rng(np.random.SeedSequence([20261219, 7, w, L]))
        T = time.time(); prob = mk()
        p_hat, _ = net.train(prob, rng=np.random.default_rng(rng.integers(1 << 31)), adam_steps=2000, lbfgs_iter=2000)
        rec = dict(w=w, n=int(m.sum()), point=float(p_hat[-1]))
        ks = []
        for i in range(8):
            p, _ = net.train(prob, rng=np.random.default_rng(rng.integers(1 << 31)), adam_steps=2000, lbfgs_iter=2000); ks.append(float(p[-1]))
        rec['deep8'] = ens(ks)
        ks = []; bs = np.random.default_rng(np.random.SeedSequence([20261219, 8, w, L]))
        for i in range(8):
            wt = np.bincount(bs.integers(0, len(tw), len(tw)), minlength=len(tw))
            p, _ = net.train(mk(obs_weights=wt), rng=np.random.default_rng(rng.integers(1 << 31)), adam_steps=2000, lbfgs_iter=2000); ks.append(float(p[-1]))
        rec['pairs8'] = ens(ks)
        try:
            f = net.loss_grad_fn(prob); r, e = prob.parts(p_hat); Hs = lp.hessian(lambda q: f(q)[1], p_hat)
            dd = lp.laplace_se(Hs, -1, len(tw), float(np.sum(e ** 2)), prob.w_d)
            rec['lap'] = dict(lam=float(p_hat[-1]), **{k: (float(v) if not isinstance(v, int) else v) for k, v in dd.items()})
        except Exception as ex:
            rec['lap'] = dict(error=str(ex))
        rec['sec'] = time.time() - T; out.append(rec); print(name, L, w, rec['point'], rec['deep8'], rec['pairs8'], '%.0fs' % rec['sec'], flush=True)
    json.dump(out, open(HERE / ('window_pinn_%s_%d.json' % (name, L)), 'w'), indent=1)

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
