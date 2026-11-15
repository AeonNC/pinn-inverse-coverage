"""Inverse PINN for Problem A in pure NumPy with hand-derived gradients.

u(x) = g(x) + D(x) N(x),  D = L^2 - x^2  (hard Dirichlet BCs)
Loss = w_p * mean_c (beta u'' + k tanh u - f)^2 + w_d * mean_o (u - y)^2
Parameter vector: [W1(H), b1(H), W2(H*H), b2(H), w3(H), b3(1), k(1)].
"""
import numpy as np
from scipy.optimize import minimize

import problem_a as pa

H = 20


def n_params():
    return H + H + H * H + H + H + 1 + 1


def unpack(p):
    i = 0
    W1 = p[i:i + H]; i += H
    b1 = p[i:i + H]; i += H
    W2 = p[i:i + H * H].reshape(H, H); i += H * H
    b2 = p[i:i + H]; i += H
    w3 = p[i:i + H]; i += H
    b3 = p[i]; i += 1
    k = p[i]
    return W1, b1, W2, b2, w3, b3, k


def init_params(rng, k_lo=0.1, k_hi=1.5):
    W1 = rng.standard_normal(H) * np.sqrt(2.0 / (1 + H))
    W2 = rng.standard_normal((H, H)) * np.sqrt(2.0 / (2 * H))
    w3 = rng.standard_normal(H) * np.sqrt(2.0 / (H + 1))
    k = rng.uniform(k_lo, k_hi)
    return np.concatenate([W1, np.zeros(H), W2.ravel(), np.zeros(H), w3, [0.0], [k]])


def _forward(p, x):
    W1, b1, W2, b2, w3, b3, k = unpack(p)
    z1 = x[:, None] * W1 + b1
    h1 = np.tanh(z1); s1 = 1 - h1 ** 2
    h1p = s1 * W1
    h1pp = -2 * h1 * s1 * W1 ** 2
    z2 = h1 @ W2.T + b2
    z2p = h1p @ W2.T
    z2pp = h1pp @ W2.T
    h2 = np.tanh(z2); s2 = 1 - h2 ** 2
    h2p = s2 * z2p
    h2pp = s2 * z2pp - 2 * h2 * s2 * z2p ** 2
    N = h2 @ w3 + b3
    Np = h2p @ w3
    Npp = h2pp @ w3
    cache = (x, W1, W2, w3, h1, s1, h1p, h1pp, z2p, z2pp, h2, s2, h2p, h2pp)
    return N, Np, Npp, k, cache


def _backward(cache, gN, gNp, gNpp):
    x, W1, W2, w3, h1, s1, h1p, h1pp, z2p, z2pp, h2, s2, h2p, h2pp = cache
    gw3 = h2.T @ gN + h2p.T @ gNp + h2pp.T @ gNpp
    gb3 = gN.sum()
    gh2 = gN[:, None] * w3
    gh2p = gNp[:, None] * w3
    gh2pp = gNpp[:, None] * w3
    g_h2tot = (gh2 + gh2p * (-2 * h2 * z2p)
               + gh2pp * (-2 * h2 * z2pp - 2 * z2p ** 2 * (s2 - 2 * h2 ** 2)))
    g_z2 = g_h2tot * s2
    g_z2p = gh2p * s2 + gh2pp * (-4 * h2 * s2 * z2p)
    g_z2pp = gh2pp * s2
    gW2 = g_z2.T @ h1 + g_z2p.T @ h1p + g_z2pp.T @ h1pp
    gb2 = g_z2.sum(0)
    g_h1 = g_z2 @ W2
    g_h1p = g_z2p @ W2
    g_h1pp = g_z2pp @ W2
    g_h1tot = (g_h1 + g_h1p * (-2 * h1 * W1)
               + g_h1pp * (-2 * W1 ** 2 * (s1 - 2 * h1 ** 2)))
    g_z1 = g_h1tot * s1
    gW1 = (g_z1 * x[:, None]).sum(0) + (g_h1p * s1).sum(0) + (g_h1pp * (-4 * h1 * s1 * W1)).sum(0)
    gb1 = g_z1.sum(0)
    return gW1, gb1, gW2, gb2, gw3, gb3


class InverseProblem:
    """Holds data + collocation; gives loss and gradient for a flat parameter vector."""

    def __init__(self, xo, yo, n_col=100, w_p=1.0, w_d=1.0, obs_weights=None):
        self.xc = pa.collocation(n_col)
        self.fc = pa.forcing(self.xc)
        self.xo = np.asarray(xo, float)
        self.yo = np.asarray(yo, float)
        # obs_weights lets the pairs bootstrap reuse fixed sensor arrays with multiplicities
        self.ow = np.ones_like(self.xo) if obs_weights is None else np.asarray(obs_weights, float)
        self.w_p, self.w_d = w_p, w_d
        self.x = np.concatenate([self.xc, self.xo])
        self.nc = len(self.xc)
        self.D = pa.L ** 2 - self.x ** 2
        self.g = pa.lift(self.x)

    def u(self, p, x):
        N, _, _, _, _ = _forward(p, np.asarray(x, float))
        return pa.lift(x) + (pa.L ** 2 - x ** 2) * N

    def parts(self, p):
        N, Np, Npp, k, _ = _forward(p, self.x)
        u = self.g + self.D * N
        nc = self.nc
        uc = u[:nc]; xc = self.xc
        uxx = -2 * N[:nc] - 4 * xc * Np[:nc] + self.D[:nc] * Npp[:nc]
        r = pa.BETA * uxx + k * np.tanh(uc) - self.fc
        e = u[nc:] - self.yo
        return r, e

    def loss_grad(self, p):
        N, Np, Npp, k, cache = _forward(p, self.x)
        nc = self.nc
        u = self.g + self.D * N
        uc = u[:nc]; xc = self.xc; Dc = self.D[:nc]
        uxx = -2 * N[:nc] - 4 * xc * Np[:nc] + Dc * Npp[:nc]
        th = np.tanh(uc)
        r = pa.BETA * uxx + k * th - self.fc
        e = u[nc:] - self.yo
        wsum = self.ow.sum()
        loss = self.w_p * np.mean(r ** 2) + self.w_d * np.sum(self.ow * e ** 2) / wsum
        gr = 2 * self.w_p * r / nc
        ge = 2 * self.w_d * self.ow * e / wsum
        gk = np.sum(gr * th)
        gN = np.zeros_like(N); gNp = np.zeros_like(N); gNpp = np.zeros_like(N)
        gN[:nc] = gr * (pa.BETA * -2 + k * (1 - th ** 2) * Dc)
        gNp[:nc] = gr * pa.BETA * (-4 * xc)
        gNpp[:nc] = gr * pa.BETA * Dc
        gN[nc:] = ge * self.D[nc:]
        gW1, gb1, gW2, gb2, gw3, gb3 = _backward(cache, gN, gNp, gNpp)
        grad = np.concatenate([gW1, gb1, gW2.ravel(), gb2, gw3, [gb3], [gk]])
        return loss, grad


def adam(prob, p, steps=2000, lr=5e-3, lr_end=5e-4):
    m = np.zeros_like(p); v = np.zeros_like(p)
    b1, b2, eps = 0.9, 0.999, 1e-8
    decay = (lr_end / lr) ** (1.0 / max(steps, 1))
    a = lr
    for t in range(1, steps + 1):
        _, g = prob.loss_grad(p)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        p = p - a * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        a *= decay
    return p


def lbfgs(prob, p, maxiter=2000):
    res = minimize(prob.loss_grad, p, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 2 * maxiter,
                            "ftol": 1e-15, "gtol": 1e-11, "maxcor": 30})
    return res.x, res.fun


def train(prob, rng=None, p0=None, adam_steps=2000, lbfgs_iter=2000):
    """Cold start (rng given) or warm start (p0 given, Adam skipped)."""
    if p0 is None:
        p = init_params(rng)
        p = adam(prob, p, steps=adam_steps)
    else:
        p = p0.copy()
    p, f = lbfgs(prob, p, maxiter=lbfgs_iter)
    return p, f
