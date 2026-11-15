"""Problem C: u_t = D u_xx on x in [0,1], t in [0,1]; u(x,0) = sin(pi x) + 0.5 sin(3 pi x);
u(0,t) = u(1,t) = 0; true D = 0.05.

PINN (hard IC/BC):  u = u0(x) + t * x(1-x) * N(x, t)
  u_t  = x(1-x) (N + t N_t)
  u_xx = u0''(x) + t (-2 N + 2(1-2x) N_x + x(1-x) N_xx)
Classical: Crank-Nicolson (51 points, 120 steps) inside a bounded scalar least-squares
search on D; Wald (t_{n-1}) and profile (F_{1,n-1}) intervals, sigma from residuals.
"""
import numpy as np
from scipy import sparse, stats
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar, brentq

import net
from ad import V

D_TRUE = 0.05
PI = np.pi


def u0(x):
    return np.sin(PI * x) + 0.5 * np.sin(3 * PI * x)


def u0_xx(x):
    return -PI ** 2 * np.sin(PI * x) - 4.5 * PI ** 2 * np.sin(3 * PI * x)


def u_true(x, t, D=D_TRUE):
    return np.exp(-D * PI ** 2 * t) * np.sin(PI * x) + 0.5 * np.exp(-9 * D * PI ** 2 * t) * np.sin(3 * PI * x)


def sensors(m):
    """m x m space-time sensors: interior x, times in (0, 1]."""
    xs = np.linspace(0, 1, m + 2)[1:-1]; ts = np.linspace(0, 1, m + 1)[1:]
    X, T = np.meshgrid(xs, ts, indexing="ij")
    return X.ravel(), T.ravel()


def make_data(m, sigma, rng):
    x, t = sensors(m)
    return x, t, u_true(x, t) + sigma * rng.standard_normal(x.size)


def collocation(n_col):
    m = int(round(np.sqrt(n_col)))
    xs = np.linspace(0, 1, m + 2)[1:-1]; ts = np.linspace(0, 1, m + 1)[1:]
    X, T = np.meshgrid(xs, ts, indexing="ij")
    return X.ravel(), T.ravel()


class InverseProblem:
    phys_ranges = [(0.01, 0.1)]

    def __init__(self, xo, to, yo, H=20, n_col=256, w_p=1.0, w_d=1.0, obs_weights=None):
        self.net = net.MLP(["x", "t"], H=H, n_phys=1)
        self.xc, self.tc = collocation(n_col)
        self.xo, self.to, self.yo = (np.asarray(a, float) for a in (xo, to, yo))
        self.ow = np.ones_like(self.xo) if obs_weights is None else np.asarray(obs_weights, float)
        self.w_p, self.w_d = w_p, w_d
        self.Xc = {"x": self.xc[:, None], "t": self.tc[:, None]}
        self.Xo = {"x": self.xo[:, None], "t": self.to[:, None]}
        self.Bc = (self.xc * (1 - self.xc))[:, None]
        self.u0c, self.u0xxc = u0(self.xc)[:, None], u0_xx(self.xc)[:, None]
        self.dBc = (1 - 2 * self.xc)[:, None]
        self.Bo = (self.xo * (1 - self.xo))[:, None]
        self.u0o = u0(self.xo)[:, None]

    def residuals(self, leaves, phys):
        (D,) = phys
        c = self.net.forward(leaves, self.Xc)
        t = self.tc[:, None]
        ut = self.Bc * (c["N"] + t * c["N_t"])
        uxx = self.u0xxc + t * (-2.0 * c["N"] + 2.0 * self.dBc * c["N_x"] + self.Bc * c["N_xx"])
        r = ut - D * uxx
        o = self.net.forward(leaves, self.Xo)
        uo = self.u0o + self.to[:, None] * self.Bo * o["N"]
        e = uo - self.yo[:, None]
        return r, e

    def loss(self, leaves, phys):
        r, e = self.residuals(leaves, phys)
        wsum = self.ow.sum()
        return self.w_p * (r * r).mean() + self.w_d * ((e * e) * self.ow[:, None]).sum() * (1.0 / wsum)

    def parts(self, p):
        leaves, phys = self.net.leaves(p)
        r, e = self.residuals(leaves, phys)
        return r.val.ravel(), e.val.ravel()


# ---------------- classical ----------------
NX, NT = 51, 120
XG = np.linspace(0, 1, NX); HX = XG[1] - XG[0]; DT = 1.0 / NT
_LAP = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(NX - 2, NX - 2), format="csc") / HX ** 2
_I = sparse.identity(NX - 2, format="csc")


def cn_solve(D):
    """Crank-Nicolson solution on the grid, shape (NT+1, NX) (rows = time levels)."""
    A = splu((_I - 0.5 * DT * D * _LAP).tocsc()); B = (_I + 0.5 * DT * D * _LAP)
    u = u0(XG[1:-1]); U = [u]
    for _ in range(NT):
        u = A.solve(B @ u); U.append(u)
    U = np.array(U)
    return np.hstack([np.zeros((NT + 1, 1)), U, np.zeros((NT + 1, 1))])


def cn_at(D, x, t):
    U = cn_solve(D)
    it = np.rint(t / DT).astype(int)
    assert np.allclose(it * DT, t), "sensor times must lie on the time grid"
    out = np.empty(x.size)
    for j in np.unique(it):
        sel = it == j
        out[sel] = CubicSpline(XG, U[j])(x[sel])
    return out


def classical_fit(x, t, y, level=0.95):
    n = len(y)
    sse = lambda D: float(np.sum((cn_at(D, x, t) - y) ** 2))
    r = minimize_scalar(sse, bounds=(0.001, 0.5), method="bounded", options={"xatol": 1e-10})
    Dh, smin = r.x, r.fun
    s2 = smin / (n - 1)
    h = 1e-6
    J = (cn_at(Dh + h, x, t) - cn_at(Dh - h, x, t)) / (2 * h)
    se = np.sqrt(s2 / np.sum(J ** 2))
    tq = stats.t.ppf(0.5 + level / 2, n - 1)
    thr = smin * (1 + stats.f.ppf(level, 1, n - 1) / (n - 1))
    g = lambda D: sse(D) - thr
    step = max(2 * tq * se, 1e-5)
    lo, hi = Dh - step, Dh + step
    while g(lo) < 0:
        lo -= step
    while g(hi) < 0:
        hi += step
    prof = (brentq(g, max(lo, 1e-6), Dh, xtol=1e-12), brentq(g, Dh, hi, xtol=1e-12))
    return {"k_hat": Dh, "se": se, "wald": (Dh - tq * se, Dh + tq * se), "profile": prof, "sigma_hat": np.sqrt(s2)}
