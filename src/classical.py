"""Classical inverse solve for Problem A: FD solver (Newton) + least squares on k.

The BVP beta*u'' + k tanh(u) = f has several solution branches (the linearised
operator is indefinite for beta = 0.01), so the forward map is defined by
branch continuation:
  1. coarse global grid over k (offset, does not contain the truth), Newton
     started from the data-free linear lift; pick the best-fitting k0;
  2. local refinement around k0, every solve warm-started from the k0 branch
     solution (continuation), so all local evaluations stay on one branch.
Intervals: Wald with t_{n-1} quantile; profile likelihood with F_{1,n-1}
threshold. sigma is estimated from residuals (not assumed known).
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar, brentq
from scipy import stats

import problem_a as pa

NGRID = 401
XG = np.linspace(-pa.L, pa.L, NGRID)
HG = XG[1] - XG[0]
FG = pa.forcing(XG[1:-1])
_LAP = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(NGRID - 2, NGRID - 2), format="csc") / HG ** 2
_BC = np.zeros(NGRID - 2); _BC[0] = pa.UL / HG ** 2; _BC[-1] = pa.UR / HG ** 2
U_LIFT = pa.lift(XG[1:-1])
K_GRID = 0.05 + 0.0373 * np.arange(80)          # 0.05 ... 3.0, offset from 0.7


def newton(k, u0, tol=1e-12, maxit=60):
    u = u0.copy()
    for _ in range(maxit):
        F = pa.BETA * (_LAP @ u + _BC) + k * np.tanh(u) - FG
        J = pa.BETA * _LAP + sparse.diags(k * (1 - np.tanh(u) ** 2), format="csc")
        du = spsolve(J, -F)
        u += du
        if np.max(np.abs(du)) < tol:
            return u, True
    return u, False


def spline(u):
    return CubicSpline(XG, np.concatenate([[pa.UL], u, [pa.UR]]))


class BranchModel:
    """Forward map k -> u(x_obs) on one solution branch, via small continuation steps."""

    def __init__(self, k0, u0, xo, dk_max=0.005):
        self.ks = [k0]; self.us = [u0]; self.xo = xo; self.dk = dk_max

    def __call__(self, k):
        i = int(np.argmin(np.abs(np.array(self.ks) - k)))
        kc, u = self.ks[i], self.us[i]
        nstep = max(1, int(np.ceil(abs(k - kc) / self.dk)))
        for kk in np.linspace(kc, k, nstep + 1)[1:]:
            u, ok = newton(kk, u)
        self.ks.append(k); self.us.append(u)
        return spline(u)(self.xo)


def fit(xo, yo, level=0.95):
    n = len(xo)
    # stage 1: global coarse search
    best = (np.inf, None, None)
    for k in K_GRID:
        u, ok = newton(k, U_LIFT)
        if not ok:
            continue
        s = float(np.sum((spline(u)(xo) - yo) ** 2))
        if s < best[0]:
            best = (s, k, u)
    _, k0, u0 = best
    model = BranchModel(k0, u0, xo)
    sse = lambda k: float(np.sum((model(k) - yo) ** 2))
    # stage 2: local refinement on the k0 branch
    r = minimize_scalar(sse, bounds=(k0 - 0.0373, k0 + 0.0373), method="bounded",
                        options={"xatol": 1e-10})
    k_hat, s_min = r.x, r.fun
    s2 = s_min / (n - 1)
    h = 1e-5
    J = (model(k_hat + h) - model(k_hat - h)) / (2 * h)
    se = np.sqrt(s2 / np.sum(J ** 2))
    tq = stats.t.ppf(0.5 + level / 2, n - 1)
    wald = (k_hat - tq * se, k_hat + tq * se)
    thr = s_min * (1 + stats.f.ppf(level, 1, n - 1) / (n - 1))
    g = lambda k: sse(k) - thr
    step = max(2 * tq * se, 1e-4)
    lo_b, hi_b = k_hat - step, k_hat + step
    while g(lo_b) < 0:
        lo_b -= step
    while g(hi_b) < 0:
        hi_b += step
    prof = (brentq(g, lo_b, k_hat, xtol=1e-12), brentq(g, k_hat, hi_b, xtol=1e-12))
    return {"k_hat": k_hat, "wald": wald, "profile": prof, "sigma_hat": np.sqrt(s2), "k0": k0}
