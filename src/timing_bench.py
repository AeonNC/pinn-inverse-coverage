"""Clean single-process timings (idle machine), used for every cost ratio in the paper.

Problem A: first 3 cell-H datasets; Problem C: first 3 C3 and C6 datasets.
Writes results/timing_bench.csv (mean seconds per replicate per method).
"""
import os
import time
import json
import warnings

import numpy as np
import pandas as pd

import pinn
import classical as cl
import laplace as lp
import net
import problem_c as pc
from run_revision_a import cell_h_data
from run_bc import c_data

warnings.filterwarnings("ignore")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
NREP = 3
rows = []


def tm(f):
    t = time.time(); out = f(); return time.time() - t, out


for rep in range(NREP):
    _, rngs, xo, yo = cell_h_data(rep)
    rng = np.random.default_rng(1000 + rep)
    n = len(xo)
    prob = pinn.InverseProblem(xo, yo)
    t, _ = tm(lambda: cl.fit(xo, yo)); rows.append(("A", "classical", t))
    t, (p, _) = tm(lambda: pinn.train(prob, rng=rng)); rows.append(("A", "point", t))
    t_fit = t

    def cont_route():
        pr = pinn.InverseProblem(xo, yo, w_p=100.0)
        p100, _ = pinn.lbfgs(pr, p, maxiter=2000)
        H = lp.hessian(lambda q: pr.loss_grad(q)[1], p100)
        _, e = pr.parts(p100)
        return lp.laplace_se(H, -1, n, float(np.sum(e ** 2)))
    t, _ = tm(cont_route); rows.append(("A", "cont_route", t_fit + t))
    t, _ = tm(lambda: [pinn.train(prob, rng=rng) for _ in range(8)]); rows.append(("A", "deep8", t))

    def pairs(M):
        for _ in range(M):
            w = np.bincount(rng.integers(0, n, n), minlength=n)
            pinn.train(pinn.InverseProblem(xo, yo, obs_weights=w), rng=rng)
    t, _ = tm(lambda: pairs(8)); rows.append(("A", "pairs8", t))
    t, _ = tm(lambda: pairs(32)); rows.append(("A", "pairs32", t))

    def resid():
        fitted = prob.u(p, xo); r = yo - fitted; r = (r - r.mean()) * np.sqrt(n / (n - 1))
        for _ in range(32):
            pinn.train(pinn.InverseProblem(xo, fitted + rng.choice(r, n)), p0=p)
    t, _ = tm(resid); rows.append(("A", "resid32", t_fit + t))
    print("A", rep, flush=True)

for cid, m, tag in ((31, 3, "C3"), (32, 6, "C6")):
    for rep in range(NREP):
        _, (x, t_, y) = c_data(cid, m, rep)
        rng = np.random.default_rng(2000 + rep); n = len(y)
        prob = pc.InverseProblem(x, t_, y)
        t, _ = tm(lambda: pc.classical_fit(x, t_, y)); rows.append((tag, "classical", t))
        t, (p, _) = tm(lambda: net.train(prob, rng=rng)); rows.append((tag, "point", t)); t_fit = t

        def cont_route():
            pr = pc.InverseProblem(x, t_, y, w_p=100.0); f = net.loss_grad_fn(pr)
            p100, _ = net.lbfgs(f, p, 2000)
            H = lp.hessian(lambda q: f(q)[1], p100); _, e = pr.parts(p100)
            return lp.laplace_se(H, -1, n, float(np.sum(e ** 2)))
        t, _ = tm(cont_route); rows.append((tag, "cont_route", t_fit + t))
        t, _ = tm(lambda: [net.train(prob, rng=rng) for _ in range(8)]); rows.append((tag, "deep8", t))

        def pairs8():
            for _ in range(8):
                w = np.bincount(rng.integers(0, n, n), minlength=n)
                net.train(pc.InverseProblem(x, t_, y, obs_weights=w), rng=rng)
        t, _ = tm(pairs8); rows.append((tag, "pairs8", t))
        print(tag, rep, flush=True)

df = pd.DataFrame(rows, columns=["problem", "method", "sec"])
df.groupby(["problem", "method"]).sec.mean().reset_index().to_csv(os.path.join(RES, "timing_bench.csv"), index=False)
print(df.groupby(["problem", "method"]).sec.mean())
