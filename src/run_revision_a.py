"""Revision experiments for Problem A (peer-review simulation, 15 Nov 2026).

Modes (python run_revision_a.py <mode>, WORKERS env = processes):
  ph    cell H data, cold-start physics-heavy fit (w_p=100), seeds identical to
        run_followups.py -> checks reproduction and records data/residual RMS
        (needed for the wrong-branch gap, review item R1.2)
  pb32  cell H data (sigma=0.05), pairs bootstrap M=32 (R=100)
  tol   cell H data, R=50: deep ensemble M=8 at three L-BFGS stopping tolerances
        (review item R2.2: ensemble width should shrink as tolerance tightens)
  T     new cell: sigma=0.05, 32 sensors, R=100: classical, PINN point,
        residual bootstrap M=32 (review item R2.3)
Each replicate appends one JSON line to results/rev_<mode>.jsonl (resumable).
"""
import os
import sys
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

import problem_a as pa
import pinn
import classical as cl

warnings.filterwarnings("ignore")
SEED = 20261115
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
Z = 1.96

# (ftol, gtol, maxiter); the last is the setting used in all main runs
TOLS = {"loose": (1e-8, 1e-5, 2000), "mid": (1e-11, 1e-8, 2000), "tight": (1e-15, 1e-11, 2000)}


def cell_h_data(rep):
    """Exactly the RNG sequence of run_followups.replicate for cell H (id=1)."""
    ss = np.random.SeedSequence([SEED, 1, rep])
    rngs = [np.random.default_rng(s) for s in ss.spawn(6)]
    xo, yo = pa.make_data(8, 0.05, rngs[0])
    return ss, rngs, xo, yo


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def ens(ks):
    ks = np.asarray(ks); m, s = ks.mean(), ks.std(ddof=1)
    return float(m), float(m - Z * s), float(m + Z * s)


def lbfgs_tol(prob, p, ftol, gtol, maxiter):
    r = minimize(prob.loss_grad, p, jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": ftol, "gtol": gtol, "maxcor": 30})
    return r.x


def job(args):
    mode, rep = args
    out = {"rep": rep}
    if mode == "ph":
        ss, rngs, xo, yo = cell_h_data(rep)
        ss.spawn(1)  # sigma_aware consumed the next child in run_followups
        pr = pinn.InverseProblem(xo, yo, w_p=100.0)
        t = time.time()
        p, _ = pinn.train(pr, rng=np.random.default_rng(ss.spawn(1)[0]))
        r, e = pr.parts(p)
        out.update(k_hat=float(p[-1]), data_rms=rms(e), phys_rms=rms(r), sec=time.time() - t)
    elif mode == "pb32":
        _, _, xo, yo = cell_h_data(rep)
        sub = [np.random.default_rng(s) for s in np.random.SeedSequence([SEED, 11, rep]).spawn(2)]
        boot, init = sub
        n = len(xo); ks = []; t = time.time()
        for _ in range(32):
            w = np.bincount(boot.integers(0, n, n), minlength=n)
            ks.append(pinn.train(pinn.InverseProblem(xo, yo, obs_weights=w), rng=init)[0][-1])
        out.update(ks=[float(k) for k in ks], sd=ens(ks), pct=[float(np.mean(ks))] + list(map(float, np.percentile(ks, [2.5, 97.5]))),
                   sec=time.time() - t)
    elif mode == "tol":
        _, _, xo, yo = cell_h_data(rep)
        prob = pinn.InverseProblem(xo, yo)
        init = np.random.default_rng(np.random.SeedSequence([SEED, 12, rep]))
        starts = [pinn.adam(prob, pinn.init_params(init)) for _ in range(8)]  # same Adam starts for all tolerances
        for name, (ft, gt, mi) in TOLS.items():
            ks = [lbfgs_tol(prob, p0, ft, gt, mi)[-1] for p0 in starts]
            out[name] = ens(ks)
    elif mode == "T":
        ss = np.random.SeedSequence([SEED, 3, rep])
        data_rng, init_rng, boot_rng = [np.random.default_rng(s) for s in ss.spawn(3)]
        xo, yo = pa.make_data(32, 0.05, data_rng); n = len(xo)
        t = time.time(); f = cl.fit(xo, yo); out["t_classical"] = time.time() - t
        out.update(classical_k=float(f["k_hat"]), wald=list(map(float, f["wald"])), profile=list(map(float, f["profile"])),
                   classical_sigma_hat=float(f["sigma_hat"]))
        prob = pinn.InverseProblem(xo, yo)
        t = time.time(); p_hat, _ = pinn.train(prob, rng=init_rng); out["t_point"] = time.time() - t
        fitted = prob.u(p_hat, xo); res = yo - fitted
        out.update(pinn_k=float(p_hat[-1]), pinn_res_rms=rms(res), xo=xo.tolist(), yo=yo.tolist(), p_hat=p_hat.tolist())
        res = (res - res.mean()) * np.sqrt(n / (n - 1))
        t = time.time(); ks = []
        for _ in range(32):
            ystar = fitted + boot_rng.choice(res, n, replace=True)
            ks.append(pinn.train(pinn.InverseProblem(xo, ystar), p0=p_hat)[0][-1])
        out.update(resid32=ens(ks), resid32_pct=[float(np.mean(ks))] + list(map(float, np.percentile(ks, [2.5, 97.5]))),
                   t_resid32=time.time() - t)
    return out


R = {"ph": 100, "pb32": 100, "tol": 50, "T": 100}


def main(mode):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"rev_{mode}.jsonl")
    done = {json.loads(l)["rep"] for l in open(path)} if os.path.exists(path) else set()
    todo = [(mode, r) for r in range(R[mode]) if r not in done]
    t0 = time.time()
    with open(path, "a") as f, Pool(int(os.environ.get("WORKERS", 2))) as pool:
        for i, o in enumerate(pool.imap_unordered(job, todo), 1):
            f.write(json.dumps(o) + "\n"); f.flush()
            print(f"[{mode}] {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
