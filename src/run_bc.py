"""Problems B and C (rebuilt 15 Nov 2026) + the Problem C bias ablation (review item R2.1).

Modes: B8, B32 (Problem B, n = 8 / 32 obs, sigma = 0.02, R = 50)
       C3, C6  (Problem C, 3x3 / 6x6 sensors, sigma = 0.05, R = 50)
       CA      (ablation on the C3 datasets: bias after continuation (no Laplace) with
                'H40' = 2x40 network, 256 collocation; 'col1024' = 2x20, 1024 collocation)
python run_bc.py <mode>   ->  results/bc_<mode>.jsonl (one line per replicate, resumable)
"""
import os
import sys
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

import net
import laplace as lp
import problem_b as pb
import problem_c as pc

warnings.filterwarnings("ignore")
SEED = 20261115
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
Z = 1.96
CELLS = {"B8": (21, 8), "B32": (22, 32), "C3": (31, 3), "C6": (32, 6), "CA": (31, 3)}
R = int(os.environ.get("RREP", 50))


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def ens(v):
    v = np.asarray(v); m, s = v.mean(), v.std(ddof=1)
    return [float(m), float(m - Z * s), float(m + Z * s)]


def c_data(cell_id, m, rep):
    ss = np.random.SeedSequence([SEED, cell_id, rep])
    rngs = [np.random.default_rng(s) for s in ss.spawn(5)]
    return rngs, pc.make_data(m, 0.05, rngs[0])


def continuation_laplace(make_prob, p_hat, n_obs, laplace=True):
    """Re-optimise a w_p = 1 fit at w_p = 100 (L-BFGS), then Laplace at that point."""
    pr = make_prob(100.0)
    f = net.loss_grad_fn(pr)
    p100, _ = net.lbfgs(f, p_hat, 2000)
    r, e = pr.parts(p100)
    d = {}
    if laplace:
        Hs = lp.hessian(lambda q: f(q)[1], p100)
        d = lp.laplace_se(Hs, -1, n_obs, float(np.sum(e ** 2)), pr.w_d)
    d.update(k=float(p100[-1]), data_rms=rms(e), phys_rms=rms(r), grad_norm=float(np.linalg.norm(f(p100)[1])))
    return d


def job(args):
    mode, rep = args
    cid, m = CELLS[mode]
    out = {"rep": rep}
    if mode.startswith("B"):
        ss = np.random.SeedSequence([SEED, cid, rep])
        data_rng, init, init2, init3, boot = [np.random.default_rng(s) for s in ss.spawn(5)]
        t, y = pb.make_data(m, 0.02, data_rng)
        tt = time.time(); f = pb.classical_fit(t, y); out["t_classical"] = time.time() - tt
        out.update(cl_s=float(f["s_hat"]), cl_wald=list(map(float, f["wald"])), cl_profile=list(map(float, f["profile"])),
                   cl_a=list(map(float, f["a_interval"])))
        tr = lambda pr, rng: net.train(pr, rng=rng, adam_steps=1000, lbfgs_iter=1000)[0]
        tt = time.time(); p = tr(pb.InverseProblem(t, y), init); out["t_point"] = time.time() - tt
        out["point"] = [float(p[-2]), float(p[-1])]
        for name, rng_i, pairs in (("deep8", init2, False), ("pairs8", init3, True)):
            ab = []
            for _ in range(8):
                w = np.bincount(boot.integers(0, m, m), minlength=m) if pairs else None
                q = tr(pb.InverseProblem(t, y, obs_weights=w), rng_i); ab.append((q[-2], q[-1]))
            ab = np.array(ab)
            out[name] = {"a": ens(ab[:, 0]), "b": ens(ab[:, 1]), "s": ens(ab.sum(1)), "raw": ab.tolist()}
        return out

    rngs, (x, t, y) = c_data(cid, m, rep)
    data_rng, init, init2, init3, boot = rngs
    n = len(y)
    if mode == "CA":
        ia = np.random.SeedSequence([SEED, 33, rep]).spawn(2)
        for name, H, ncol, s in (("H40", 40, 256, ia[0]), ("col1024", 20, 1024, ia[1])):
            tt = time.time()
            p, _ = net.train(pc.InverseProblem(x, t, y, H=H, n_col=ncol), rng=np.random.default_rng(s))
            d = continuation_laplace(lambda wp: pc.InverseProblem(x, t, y, H=H, n_col=ncol, w_p=wp), p, n, laplace=False)
            d.update(point=float(p[-1]), sec=time.time() - tt)
            out[name] = d
        return out

    tt = time.time(); f = pc.classical_fit(x, t, y); out["t_classical"] = time.time() - tt
    out.update(cl_D=float(f["k_hat"]), cl_se=float(f["se"]), cl_wald=list(map(float, f["wald"])),
               cl_profile=list(map(float, f["profile"])), cl_sigma=float(f["sigma_hat"]))
    prob = pc.InverseProblem(x, t, y)
    tt = time.time(); p_hat, _ = net.train(prob, rng=init); out["t_point"] = time.time() - tt
    r, e = prob.parts(p_hat)
    out.update(point=float(p_hat[-1]), point_res_rms=rms(e), p_hat=p_hat.tolist())
    tt = time.time()
    out["cont"] = continuation_laplace(lambda wp: pc.InverseProblem(x, t, y, w_p=wp), p_hat, n)
    out["t_cont"] = time.time() - tt
    tt = time.time()
    out["deep8"] = ens([net.train(prob, rng=init2)[0][-1] for _ in range(8)]); out["t_deep8"] = time.time() - tt
    tt = time.time(); ks = []
    for _ in range(8):
        w = np.bincount(boot.integers(0, n, n), minlength=n)
        ks.append(net.train(pc.InverseProblem(x, t, y, obs_weights=w), rng=init3)[0][-1])
    out["pairs8"] = ens(ks); out["t_pairs8"] = time.time() - tt
    return out


def main(mode):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"bc_{mode}.jsonl")
    done = {json.loads(l)["rep"] for l in open(path)} if os.path.exists(path) else set()
    todo = [(mode, r) for r in range(R) if r not in done]
    t0 = time.time()
    with open(path, "a") as fh, Pool(int(os.environ.get("WORKERS", 2))) as pool:
        for i, o in enumerate(pool.imap_unordered(job, todo), 1):
            fh.write(json.dumps(o) + "\n"); fh.flush()
            print(f"[{mode}] {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
