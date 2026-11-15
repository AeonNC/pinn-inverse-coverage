"""Laplace intervals and continuation for Problem A, post hoc from saved point fits.

For each replicate of cells H (sigma=0.05), N (sigma=0.10) [results/<cell>_point_fits.jsonl]
and T (32 sensors) [results/rev_T.jsonl]:
  * Laplace at w_p = 1 (sigma_hat from PINN residuals, and with the true sigma)
  * continuation: L-BFGS re-optimisation of the saved fit at w_p = 100, then Laplace
Writes results/laplaceA_<cell>.jsonl.  Usage: python run_laplace_a.py H|N|T
"""
import os
import sys
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

import pinn
import laplace as lp

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SIG = {"H": 0.05, "N": 0.10, "T": 0.05}


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def job(args):
    cell, rec = args
    xo, yo, p = (np.array(rec[k]) for k in ("xo", "yo", "p_hat"))
    n = len(xo); out = {"rep": rec["rep"]}
    pr1 = pinn.InverseProblem(xo, yo)
    t = time.time()
    H1 = lp.hessian(lambda q: pr1.loss_grad(q)[1], p)
    _, e = pr1.parts(p); sse = float(np.sum(e ** 2))
    out["wp1"] = lp.laplace_se(H1, -1, n, sse)
    out["wp1_truesig"] = lp.laplace_se(H1, -1, n, sse, sigma2=SIG[cell] ** 2)
    out["wp1"].update(k=float(p[-1]), res_rms=rms(e))
    out["t_lap1"] = time.time() - t
    t = time.time()
    pr = pinn.InverseProblem(xo, yo, w_p=100.0)
    p100, _ = pinn.lbfgs(pr, p, maxiter=2000)
    t_cont = time.time() - t
    H = lp.hessian(lambda q: pr.loss_grad(q)[1], p100)
    r, e = pr.parts(p100)
    out["cont"] = lp.laplace_se(H, -1, n, float(np.sum(e ** 2)))
    out["cont"].update(k=float(p100[-1]), data_rms=rms(e), phys_rms=rms(r),
                       grad_norm=float(np.linalg.norm(pr.loss_grad(p100)[1])))
    out["t_cont_opt"] = t_cont; out["t_cont_total"] = time.time() - t
    return out


def main(cell):
    src = os.path.join(OUT, f"{cell}_point_fits.jsonl" if cell in "HN" else "rev_T.jsonl")
    recs = [json.loads(l) for l in open(src)]
    path = os.path.join(OUT, f"laplaceA_{cell}.jsonl")
    done = {json.loads(l)["rep"] for l in open(path)} if os.path.exists(path) else set()
    todo = [(cell, r) for r in recs if r["rep"] not in done]
    t0 = time.time()
    with open(path, "a") as fh, Pool(int(os.environ.get("WORKERS", 1))) as pool:
        for i, o in enumerate(pool.imap_unordered(job, todo), 1):
            fh.write(json.dumps(o) + "\n"); fh.flush()
            print(f"[lapA {cell}] {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
