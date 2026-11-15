"""Problem B (non-identifiable): u' = -(a+b) u, u(0) = 1, t in [0, 2]; a = 0.5, b = 1.0.
Only s = a + b is identifiable.

PINN (hard IC): u = 1 + t N(t);  u' = N + t N_t;  r = u' + (a+b) u.
Classical: exact solution exp(-s t), least squares on s, Wald and profile intervals;
for a (and b) the honest interval under a, b >= 0 is [0, upper profile limit of s].
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar, brentq

import net

A_TRUE, B_TRUE = 0.5, 1.0
S_TRUE = A_TRUE + B_TRUE
T_END = 2.0


def sensors(n):
    return np.linspace(0, T_END, n + 1)[1:]


def make_data(n, sigma, rng):
    t = sensors(n)
    return t, np.exp(-S_TRUE * t) + sigma * rng.standard_normal(n)


class InverseProblem:
    phys_ranges = [(0.1, 1.5), (0.1, 1.5)]

    def __init__(self, to, yo, H=20, n_col=50, w_p=1.0, w_d=1.0, obs_weights=None):
        self.net = net.MLP(["t"], H=H, n_phys=2)
        self.tc = np.linspace(0, T_END, n_col + 1)[1:]
        self.to, self.yo = np.asarray(to, float), np.asarray(yo, float)
        self.ow = np.ones_like(self.to) if obs_weights is None else np.asarray(obs_weights, float)
        self.w_p, self.w_d = w_p, w_d

    def residuals(self, leaves, phys):
        a, b = phys
        t = self.tc[:, None]
        c = self.net.forward(leaves, {"t": t})
        u = 1.0 + t * c["N"]
        r = (c["N"] + t * c["N_t"]) + (a + b) * u
        o = self.net.forward(leaves, {"t": self.to[:, None]})
        e = (1.0 + self.to[:, None] * o["N"]) - self.yo[:, None]
        return r, e

    def loss(self, leaves, phys):
        r, e = self.residuals(leaves, phys)
        return self.w_p * (r * r).mean() + self.w_d * ((e * e) * self.ow[:, None]).sum() * (1.0 / self.ow.sum())

    def parts(self, p):
        leaves, phys = self.net.leaves(p)
        r, e = self.residuals(leaves, phys)
        return r.val.ravel(), e.val.ravel()


def classical_fit(t, y, level=0.95):
    n = len(y)
    sse = lambda s: float(np.sum((np.exp(-s * t) - y) ** 2))
    r = minimize_scalar(sse, bounds=(0.01, 10), method="bounded", options={"xatol": 1e-12})
    sh, smin = r.x, r.fun
    s2 = smin / (n - 1)
    J = -t * np.exp(-sh * t)
    se = np.sqrt(s2 / np.sum(J ** 2))
    tq = stats.t.ppf(0.5 + level / 2, n - 1)
    thr = smin * (1 + stats.f.ppf(level, 1, n - 1) / (n - 1))
    g = lambda s: sse(s) - thr
    step = 2 * tq * se
    lo, hi = sh - step, sh + step
    while g(lo) < 0:
        lo -= step
    while g(hi) < 0:
        hi += step
    prof = (brentq(g, lo, sh, xtol=1e-12), brentq(g, sh, hi, xtol=1e-12))
    return {"s_hat": sh, "wald": (sh - tq * se, sh + tq * se), "profile": prof,
            "a_interval": (0.0, prof[1])}
