"""Follow-ups 1, 2, 5 from the pilot report (Problem A only).

Cell H  (sigma=0.05, 8 sensors, R=100): reproduction check + follow-up 1 + 5
    classical Wald/profile, PINN point (w_p=w_d=1), sigma-aware (w_d=1/sigma^2),
    physics-heavy (w_p=100), deep ensemble M=8, pairs bootstrap M=8,
    residual bootstrap M=32 (warm start)
Cell N  (sigma=0.10, 8 sensors, R=100): follow-up 2
    classical, PINN point, pairs bootstrap M=8 and M=32, residual bootstrap M=32

Usage: python run_followups.py [H|N|smoke]   (WORKERS env var = processes)
Rows are appended per replicate to results/<cell>_rows.csv, so partial runs are usable.
"""
import os
import sys
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

import problem_a as pa
import pinn
import classical as cl

warnings.filterwarnings("ignore")
SEED = 20261115
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
Z = 1.96

CELLS = {
    "H": dict(id=1, sigma=0.05, n_obs=8, R=100,
              methods=["classical", "point", "sigma_aware", "phys_heavy", "deep8", "pairs8", "resid32"]),
    "N": dict(id=2, sigma=0.10, n_obs=8, R=100,
              methods=["classical", "point", "pairs8", "pairs32", "resid32"]),
    "smoke": dict(id=9, sigma=0.05, n_obs=8, R=2,
                  methods=["classical", "point", "sigma_aware", "phys_heavy", "deep8", "pairs8", "resid32"]),
}


def ens_interval(ks):
    ks = np.asarray(ks)
    m, s = ks.mean(), ks.std(ddof=1)
    return m, m - Z * s, m + Z * s


def replicate(args):
    cell_name, rep = args
    c = CELLS[cell_name]
    ss = np.random.SeedSequence([SEED, c["id"], rep])
    data_rng, *sub = [np.random.default_rng(s) for s in ss.spawn(6)]
    init_rng, boot_rng, init_rng2, init_rng3, init_rng4 = sub
    xo, yo = pa.make_data(c["n_obs"], c["sigma"], data_rng)
    n = len(xo)
    rows, timing = [], {}

    def add(method, k_hat, lo=np.nan, hi=np.nan):
        rows.append(dict(cell=cell_name, rep=rep, method=method, k_hat=k_hat, lo=lo, hi=hi))

    m = c["methods"]
    if "classical" in m:
        t = time.time(); f = cl.fit(xo, yo); timing["classical"] = time.time() - t
        add("classical_wald", f["k_hat"], *f["wald"])
        add("classical_profile", f["k_hat"], *f["profile"])

    prob = pinn.InverseProblem(xo, yo)
    t = time.time(); p_hat, loss_hat = pinn.train(prob, rng=init_rng); timing["point"] = time.time() - t
    add("pinn_point", p_hat[-1])

    if "sigma_aware" in m:
        pr = pinn.InverseProblem(xo, yo, w_d=1.0 / c["sigma"] ** 2)
        p, _ = pinn.train(pr, rng=np.random.default_rng(ss.spawn(1)[0]))
        add("pinn_sigma_aware", p[-1])
    if "phys_heavy" in m:
        pr = pinn.InverseProblem(xo, yo, w_p=100.0)
        p, _ = pinn.train(pr, rng=np.random.default_rng(ss.spawn(1)[0]))
        add("pinn_phys_heavy", p[-1])

    if "deep8" in m:
        t = time.time()
        ks = [pinn.train(prob, rng=init_rng2)[0][-1] for _ in range(8)]
        timing["deep8"] = time.time() - t
        add("deep_ens8", *ens_interval(ks))

    def pairs(M, rng_init):
        ks = []
        for _ in range(M):
            idx = boot_rng.integers(0, n, n)
            w = np.bincount(idx, minlength=n)
            pr = pinn.InverseProblem(xo, yo, obs_weights=w)
            ks.append(pinn.train(pr, rng=rng_init)[0][-1])
        return ks

    if "pairs8" in m:
        t = time.time(); ks = pairs(8, init_rng3); timing["pairs8"] = time.time() - t
        add("pairs_boot8", *ens_interval(ks))
    if "pairs32" in m:
        t = time.time(); ks = pairs(32, init_rng4); timing["pairs32"] = time.time() - t
        add("pairs_boot32", *ens_interval(ks))
        add("pairs_boot32_pct", np.mean(ks), *np.percentile(ks, [2.5, 97.5]))

    if "resid32" in m:
        t = time.time()
        fitted = prob.u(p_hat, xo)
        res = yo - fitted
        res = (res - res.mean()) * np.sqrt(n / (n - 1))
        ks = []
        for _ in range(32):
            ystar = fitted + boot_rng.choice(res, n, replace=True)
            pr = pinn.InverseProblem(xo, ystar)
            ks.append(pinn.train(pr, p0=p_hat)[0][-1])
        timing["resid32"] = time.time() - t
        add("resid_boot32", *ens_interval(ks))
        add("resid_boot32_pct", np.mean(ks), *np.percentile(ks, [2.5, 97.5]))

    extra = dict(rep=rep, xo=xo.tolist(), yo=yo.tolist(), p_hat=p_hat.tolist(),
                 loss_hat=float(loss_hat), timing=timing)
    return rows, extra


def main(cell_name):
    import csv
    os.makedirs(OUT, exist_ok=True)
    c = CELLS[cell_name]
    rows_path = os.path.join(OUT, f"{cell_name}_rows.csv")
    extra_path = os.path.join(OUT, f"{cell_name}_point_fits.jsonl")
    done = set()
    if os.path.exists(extra_path):
        done = {json.loads(l)["rep"] for l in open(extra_path)}
    todo = [(cell_name, r) for r in range(c["R"]) if r not in done]
    workers = int(os.environ.get("WORKERS", os.cpu_count() or 1))
    fields = ["cell", "rep", "method", "k_hat", "lo", "hi"]
    new_file = not os.path.exists(rows_path)
    t0 = time.time()
    with open(rows_path, "a", newline="") as fr, open(extra_path, "a") as fe, Pool(workers) as pool:
        w = csv.DictWriter(fr, fieldnames=fields)
        if new_file:
            w.writeheader()
        for i, (rows, extra) in enumerate(pool.imap_unordered(replicate, todo), 1):
            w.writerows(rows); fr.flush()
            fe.write(json.dumps(extra) + "\n"); fe.flush()
            print(f"[{cell_name}] {i}/{len(todo)} reps  {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(seed=SEED, cell=cell_name, **{k: v for k, v in c.items()},
                   pinn=dict(H=pinn.H, n_col=100, adam_steps=2000, lbfgs_iter=2000,
                             k_init=[0.1, 1.5]),
                   classical=dict(ngrid=cl.NGRID, k_grid=[float(cl.K_GRID[0]), float(cl.K_GRID[-1]), len(cl.K_GRID)])),
              open(os.path.join(OUT, f"config_{cell_name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
