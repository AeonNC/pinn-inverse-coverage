"""Generic 2-hidden-layer tanh MLP N(inputs) that also returns input derivatives,
built on ad.py, plus the shared training loop (Adam -> L-BFGS) used by Problems B and C.

Channels: N, N_<in> for every input, and N_xx for the input named 'x' (if present).
Flat parameter layout: [W1_<in> (H) per input, b1 (H), W2 (H*H), b2 (H), w3 (H), b3 (1)]
followed by the problem's physical parameters (n_phys values).
"""
import numpy as np
from scipy.optimize import minimize

from ad import V


class MLP:
    def __init__(self, inputs, H=20, n_phys=1):
        self.inputs, self.H, self.n_phys = list(inputs), H, n_phys
        d = len(self.inputs)
        self.shapes = [(1, H)] * d + [(1, H), (H, H), (1, H), (H, 1), (1, 1)]
        self.n_net = sum(int(np.prod(s)) for s in self.shapes)
        self.n_params = self.n_net + n_phys

    def init(self, rng, phys_ranges):
        H, d = self.H, len(self.inputs)
        parts = [rng.standard_normal(H) * np.sqrt(2.0 / (d + H)) for _ in range(d)]
        parts += [np.zeros(H), rng.standard_normal(H * H) * np.sqrt(1.0 / H), np.zeros(H),
                  rng.standard_normal(H) * np.sqrt(2.0 / (H + 1)), [0.0]]
        parts += [[rng.uniform(lo, hi)] for lo, hi in phys_ranges]
        return np.concatenate([np.ravel(q) for q in parts])

    def leaves(self, p):
        out, i = [], 0
        for s in self.shapes:
            m = int(np.prod(s)); out.append(V(p[i:i + m].reshape(s))); i += m
        phys = [V(p[i + j]) for j in range(self.n_phys)]
        return out, phys

    def forward(self, leaves, X):
        """X: dict input name -> (n,1) array. Returns dict of channel name -> V of shape (n,1)."""
        d = len(self.inputs)
        W1 = dict(zip(self.inputs, leaves[:d]))
        b1, W2, b2, w3, b3 = leaves[d:]
        z = b1
        for name in self.inputs:
            z = z + V(X[name]) * W1[name]
        h = z.tanh(); s = 1.0 - h * h
        hd = {name: s * W1[name] for name in self.inputs}
        has_x = "x" in self.inputs
        if has_x:
            hxx = -2.0 * h * s * W1["x"] * W1["x"]
        z2 = h @ W2 + b2
        z2d = {name: hd[name] @ W2 for name in self.inputs}
        h2 = z2.tanh(); s2 = 1.0 - h2 * h2
        out = {"N": h2 @ w3 + b3}
        for name in self.inputs:
            out["N_" + name] = (s2 * z2d[name]) @ w3
        if has_x:
            z2xx = hxx @ W2
            out["N_xx"] = (s2 * z2xx - 2.0 * h2 * s2 * z2d["x"] * z2d["x"]) @ w3
        return out


def loss_grad_fn(prob):
    """prob.loss(p_leaves, phys) -> scalar V.  Returns f(p) -> (loss, grad)."""
    def f(p):
        leaves, phys = prob.net.leaves(p)
        L = prob.loss(leaves, phys)
        L.backward()
        g = [lv.grad.ravel() if lv.grad is not None else np.zeros(lv.val.size) for lv in leaves + phys]
        return float(L.val), np.concatenate(g)
    return f


def adam(f, p, steps, lr=5e-3, lr_end=5e-4):
    m = np.zeros_like(p); v = np.zeros_like(p)
    decay = (lr_end / lr) ** (1.0 / max(steps, 1)); a = lr
    for t in range(1, steps + 1):
        _, g = f(p)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        p = p - a * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        a *= decay
    return p


def lbfgs(f, p, maxiter, ftol=1e-15, gtol=1e-11):
    r = minimize(f, p, jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": ftol, "gtol": gtol, "maxcor": 30})
    return r.x, r.fun


def train(prob, rng=None, p0=None, adam_steps=2000, lbfgs_iter=2000):
    f = loss_grad_fn(prob)
    if p0 is None:
        p = adam(f, prob.net.init(rng, prob.phys_ranges), adam_steps)
    else:
        p = p0.copy()
    return lbfgs(f, p, lbfgs_iter)
