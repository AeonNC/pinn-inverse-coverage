"""Problem D (REAL data): Co-60 NaI 1173+1332-keV net count rate, u' = -lambda u, u(0)=c.
Data: Goddard et al., Data in Brief 31 (2020) 105828, Mendeley Data DOI 10.17632/tfcc3jk869.1, CC BY 4.0,
file NaI_Co-60_1Dec2014to1June2016.csv (196,366,168 bytes; SHA-256 aef9aab28205835d1630815c336a175aa07c94075e74e18932728b095bf0873a).
NaI(Tl) gamma spectra reduced to a daily net 1173+1332-keV rate by nai/nai_reduce.js (daily_co60_tracked.txt, daily_co60_fixed.txt).
Independent reference: T1/2 = 1925.23(27) d (IAEA-CRP-XG activation-product table, 1 y = 365.24219878 d); lambda_ref = ln2/T1/2 per year.
"""
import os
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar, brentq
import net

T_HALF, T_HALF_SD = 1925.23/365.24219878, 0.27/365.24219878
LAM_REF = np.log(2) / T_HALF
LAM_REF_SD = LAM_REF * T_HALF_SD / T_HALF
YEAR = 365.24219878
T0_DAY = 0.0


def load(path=None, k=400.0 / 300.0):
    """daily net 1173+1332-keV ROI count rate (cps): (ROI - k*sidebands)/livetime, k = 400/300 (default)."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'daily_co60_tracked.txt')
    rows = np.array([[float(v) for v in r.split(',')] for r in open(path).read().strip().split(';')])
    day, n, live, roi, sb, tm = rows.T[:6]
    y = (roi - k * sb) / live                       # counts per live second
    sd_poisson = np.sqrt(roi + k * k * sb) / live
    t = tm / YEAR
    return t, y, n, sd_poisson


class InverseProblem:
    """u = c (1 + t N(t)), residual u' + lam u; phys = [c, lam] (lam last)."""
    phys_ranges = [(0.9, 1.1), (0.03, 0.5)]

    def __init__(self, to, yo, H=20, n_col=100, w_p=1.0, w_d=1.0, obs_weights=None, t_end=1.51):
        self.net = net.MLP(["t"], H=H, n_phys=2)
        self.tc = np.linspace(0, t_end, n_col + 1)[1:]
        self.to, self.yo = np.asarray(to, float), np.asarray(yo, float)
        self.ow = np.ones_like(self.to) if obs_weights is None else np.asarray(obs_weights, float)
        self.w_p, self.w_d = w_p, w_d

    def residuals(self, leaves, phys):
        c, lam = phys
        t = self.tc[:, None]
        o = self.net.forward(leaves, {"t": t})
        u = c * (1.0 + t * o["N"])
        up = c * (o["N"] + t * o["N_t"])
        r = up + lam * u
        d = self.net.forward(leaves, {"t": self.to[:, None]})
        e = c * (1.0 + self.to[:, None] * d["N"]) - self.yo[:, None]
        return r, e

    def loss(self, leaves, phys):
        r, e = self.residuals(leaves, phys)
        return self.w_p * (r * r).mean() + self.w_d * ((e * e) * self.ow[:, None]).sum() * (1.0 / self.ow.sum())

    def parts(self, p):
        leaves, phys = self.net.leaves(p)
        r, e = self.residuals(leaves, phys)
        return r.val.ravel(), e.val.ravel()


def classical_fit(t, y, level=0.95, w=None):
    """y = A exp(-lam t). A profiled out (closed form). Wald (t_{n-2}) and profile (F_{1,n-2}) intervals.
    w: None -> ordinary LS with sigma-hat from residuals; else weights 1/sd^2 (Poisson)."""
    n = len(y); W = np.ones(n) if w is None else w
    def Aof(l):
        e = np.exp(-l * t); return np.sum(W * e * y) / np.sum(W * e * e)
    sse = lambda l: float(np.sum(W * (y - Aof(l) * np.exp(-l * t)) ** 2))
    r = minimize_scalar(sse, bounds=(-0.3, 5.0), method="bounded", options={"xatol": 1e-12})
    lh, smin = r.x, r.fun
    A = Aof(lh)
    s2 = smin / (n - 2)
    e = np.exp(-lh * t)
    J = np.column_stack([e, -A * t * e])
    cov = np.linalg.inv(J.T @ (W[:, None] * J)) * s2
    se = float(np.sqrt(cov[1, 1]))
    tq = stats.t.ppf(0.5 + level / 2, n - 2)
    thr = smin * (1 + stats.f.ppf(level, 1, n - 2) / (n - 2))
    g = lambda l: sse(l) - thr
    step = 2 * tq * se
    lo, hi = lh - step, lh + step
    while g(lo) < 0: lo -= step
    while g(hi) < 0: hi += step
    prof = (brentq(g, lo, lh, xtol=1e-13), brentq(g, lh, hi, xtol=1e-13))
    return dict(lam=lh, A=A, se=se, wald=(lh - tq * se, lh + tq * se), profile=prof, s2=s2, sse=smin)
