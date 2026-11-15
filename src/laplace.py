"""Laplace intervals for a physical parameter from one trained PINN (all problems).

Definition used in the paper (review item R1.1):
  * Hs = exact Hessian of the training loss L(p) at the trained p, by central
    differences of the analytic/autodiff gradient (step 1e-5), symmetrised.
  * The data part of L is w_d * SSE / n, and the Gaussian NLL is SSE / (2 sigma^2),
    so L is rescaled by n / (2 w_d sigma_hat^2), with sigma_hat^2 = SSE_PINN / (n - 1).
    The physics term is rescaled by the same factor; it has no likelihood reading,
    which is why the result depends on w_p.
  * conditional variance: 1 / Hn[i, i]  (all network weights held fixed)
  * marginal variance:   [Hn^+]_ii, eigen-pseudo-inverse that discards eigenvalues
    <= tau * lambda_max, which also discards every negative eigenvalue. There is no
    natural cutoff (the spectrum has no gap), so se is stored for tau = 1e-4 ... 1e-12
    and coverage is reported as a function of tau.
  * interval: estimate +- t_{n-1, 0.975} * se.
Standard errors are stored, so intervals at any nominal level can be rebuilt.
"""
import numpy as np

TAUS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12)


def hessian(fgrad, p, h=1e-5):
    P = len(p); Hs = np.empty((P, P)); e = np.zeros(P)
    for i in range(P):
        e[i] = h
        Hs[:, i] = (fgrad(p + e) - fgrad(p - e)) / (2 * h)
        e[i] = 0.0
    return 0.5 * (Hs + Hs.T)


def laplace_se(Hs, idx, n_obs, sse, w_d=1.0, sigma2=None):
    """Return dict: se_cond, se_marg[tau], n_neg (negative eigenvalues), sigma2 used."""
    s2 = sse / (n_obs - 1) if sigma2 is None else sigma2
    Hn = Hs * n_obs / (2.0 * w_d * s2)
    lam, Q = np.linalg.eigh(Hn)
    out = {"se_cond": float(1.0 / np.sqrt(Hn[idx, idx])) if Hn[idx, idx] > 0 else float("nan"),
           "n_neg": int(np.sum(lam < 0)), "sigma2": float(s2)}
    for tau in TAUS:
        keep = lam > tau * lam.max()
        out[f"se_marg_{tau:g}"] = float(np.sqrt(np.sum(Q[idx, keep] ** 2 / lam[keep])))
    return out


def laplace_interval_k(Hs, k_hat, n_obs, sse_data, w_d, level=0.95, kind="marg", tau=1e-8):
    """Interval for the last parameter (Problem A layout: k is last)."""
    from scipy import stats
    d = laplace_se(Hs, -1, n_obs, sse_data, w_d)
    se = d["se_cond"] if kind == "cond" else d[f"se_marg_{tau:g}"]
    q = stats.t.ppf(0.5 + level / 2, n_obs - 1)
    return k_hat - q * se, k_hat + q * se
